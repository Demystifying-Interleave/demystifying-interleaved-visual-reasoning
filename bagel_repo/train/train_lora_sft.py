"""
LoRA SFT for BAGEL on interleaved visual reasoning data.
Single-GPU, no FSDP, no EMA. Fits in 80GB H100.
"""
import functools
import gc
import os
import sys
import yaml
from time import time

import torch
import wandb
from torch.utils.data import DataLoader
from transformers import HfArgumentParser, set_seed
from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup
from peft import LoraConfig, inject_adapter_in_model

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset_base import DataConfig, PackedDataset, collate_wrapper
from data.data_utils import add_special_tokens
from modeling.autoencoder import load_ae
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM,
    SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from train.pretrain_unified_navit import (
    ModelArguments, DataArguments, TrainingArguments,
    count_parameters, create_logger
)


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Force single-GPU settings
    torch.distributed.init_process_group(backend="nccl")
    rank = torch.distributed.get_rank()
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    logger = create_logger(training_args.results_dir, rank)
    seed = training_args.global_seed
    set_seed(seed)

    # wandb
    if rank == 0:
        wandb.login()
        wandb.init(
            project=training_args.wandb_project,
            name=training_args.wandb_name,
            config={**vars(model_args), **vars(data_args), **vars(training_args), "method": "lora"},
        )

    # Load model (same as pretrain_unified_navit.py)
    llm_config = Qwen2Config.from_json_file(
        os.path.join(model_args.model_path, "llm_config.json")
    )
    llm_config.layer_module = model_args.layer_module
    llm_config.qk_norm = model_args.llm_qk_norm
    llm_config.tie_word_embeddings = model_args.tie_word_embeddings
    llm_config.freeze_und = training_args.freeze_und
    language_model = Qwen2ForCausalLM(llm_config)
    if training_args.copy_init_moe:
        language_model.init_moe()

    vit_model = None
    vit_config = None
    if training_args.visual_und:
        vit_config = SiglipVisionConfig.from_json_file(
            os.path.join(model_args.model_path, "vit_config.json")
        )
        vit_config.num_hidden_layers = vit_config.num_hidden_layers + 1 + model_args.vit_select_layer
        vit_config.rope = model_args.vit_rope
        vit_model = SiglipVisionModel(vit_config)

    vae_model = None
    vae_config = None
    if training_args.visual_gen:
        vae_model, vae_config = load_ae(
            local_path=os.path.join(model_args.model_path, "ae.safetensors")
        )

    config = BagelConfig(
        visual_gen=training_args.visual_gen,
        visual_und=training_args.visual_und,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        latent_patch_size=model_args.latent_patch_size,
        max_latent_size=model_args.max_latent_size,
        vit_max_num_patch_per_side=model_args.vit_max_num_patch_per_side,
        connector_act=model_args.connector_act,
        interpolate_pos=model_args.interpolate_pos,
        timestep_shift=training_args.timestep_shift,
    )
    model = Bagel(language_model, vit_model, config)

    if training_args.visual_und:
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    # Load pretrained weights
    logger.info("Loading pretrained weights...")
    from safetensors.torch import load_file
    ckpt_path = os.path.join(model_args.model_path, "ema.safetensors")
    if os.path.exists(ckpt_path):
        state_dict = load_file(ckpt_path)
    else:
        # Sharded safetensors: load all shards
        import json, glob
        index_path = os.path.join(model_args.model_path, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path) as f:
                index = json.load(f)
            shard_files = set(index["weight_map"].values())
            state_dict = {}
            for shard in shard_files:
                shard_path = os.path.join(model_args.model_path, shard)
                state_dict.update(load_file(shard_path))
        else:
            raise FileNotFoundError(f"No checkpoint found in {model_args.model_path}")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logger.info(f"Loaded weights: {len(missing)} missing, {len(unexpected)} unexpected")
    del state_dict
    gc.collect()

    # Tokenizer
    tokenizer = Qwen2Tokenizer.from_pretrained(model_args.model_path)
    tokenizer, new_token_ids, num_new_tokens = add_special_tokens(tokenizer)
    if num_new_tokens > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
        model.config.llm_config.vocab_size = len(tokenizer)
        model.language_model.config.vocab_size = len(tokenizer)

    # Freeze everything
    for param in model.parameters():
        param.requires_grad = False
    if vae_model is not None:
        for param in vae_model.parameters():
            param.requires_grad = False

    # Apply LoRA using inject_adapter_in_model (no PeftModel wrapper,
    # preserves BAGEL's attribute access: model.language_model.model.embed_tokens)
    from peft import inject_adapter_in_model
    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    inject_adapter_in_model(lora_config, model.language_model, adapter_name="default")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"LoRA trainable: {trainable/1e6:.1f}M / {total/1e9:.2f}B total ({100*trainable/total:.2f}%)")

    if rank == 0:
        logger.info(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M")

    # Move to GPU in bf16
    model = model.to(device=device, dtype=torch.bfloat16)
    if vae_model is not None:
        vae_model = vae_model.to(device=device, dtype=torch.bfloat16)
    model.train()

    # Gradient checkpointing (skip if not supported by custom Qwen2)
    try:
        model.language_model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled")
    except (ValueError, AttributeError):
        logger.info("Gradient checkpointing not supported, skipping")

    # Collect LoRA params for optimizer
    lora_params = [p for p in model.parameters() if p.requires_grad]
    logger.info(f"LoRA param groups: {len(lora_params)} tensors")
    optimizer = torch.optim.AdamW(lora_params, lr=training_args.lr, weight_decay=0)
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=training_args.warmup_steps,
        num_training_steps=training_args.total_steps,
        min_lr=1e-7,
    )

    # Dataset
    with open(data_args.dataset_config_file, "r") as f:
        dataset_meta = yaml.safe_load(f)
    dataset_config = DataConfig(grouped_datasets=dataset_meta)
    if training_args.visual_und:
        dataset_config.vit_patch_size = model_args.vit_patch_size
        dataset_config.max_num_patch_per_side = model_args.vit_max_num_patch_per_side
    if training_args.visual_gen:
        vae_image_downsample = model_args.latent_patch_size * vae_config.downsample
        dataset_config.vae_image_downsample = vae_image_downsample
        dataset_config.max_latent_size = model_args.max_latent_size
        dataset_config.text_cond_dropout_prob = model_args.text_cond_dropout_prob
        dataset_config.vae_cond_dropout_prob = model_args.vae_cond_dropout_prob
        dataset_config.vit_cond_dropout_prob = model_args.vit_cond_dropout_prob

    train_dataset = PackedDataset(
        dataset_config,
        tokenizer=tokenizer,
        special_tokens=new_token_ids,
        local_rank=rank,
        world_size=1,
        num_workers=data_args.num_workers,
        expected_num_tokens=training_args.expected_num_tokens,
        max_num_tokens_per_sample=data_args.max_num_tokens_per_sample,
        max_num_tokens=data_args.max_num_tokens,
        max_buffer_size=data_args.max_buffer_size,
        prefer_buffer_before=data_args.prefer_buffer_before,
        interpolate_pos=model_args.interpolate_pos,
        use_flex=training_args.use_flex,
    )
    train_dataset.set_epoch(data_args.data_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        num_workers=data_args.num_workers,
        pin_memory=True,
        collate_fn=collate_wrapper(),
        drop_last=True,
    )

    # Training loop
    logger.info(f"Starting LoRA SFT training for {training_args.total_steps} steps...")
    save_dir = os.path.join(training_args.results_dir, "lora_checkpoints")
    os.makedirs(save_dir, exist_ok=True)

    train_step = 0
    running_mse = 0.0
    running_ce = 0.0
    log_count = 0
    t0 = time()

    for batch in train_loader:
        if train_step >= training_args.total_steps:
            break

        data = batch.cuda(device).to_dict()
        data.pop('batch_data_indexes', None)
        ce_loss_weights = data.pop('ce_loss_weights', None)

        # Forward
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            if training_args.visual_gen:
                with torch.no_grad():
                    data['padded_latent'] = vae_model.encode(data.pop('padded_images'))
            try:
                outputs = model(**data)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    logger.error(f"OOM at step {train_step}: {e}")
                    torch.cuda.empty_cache()
                    optimizer.zero_grad()
                    continue
                raise
            except TypeError as e:
                logger.warning(f"Skipping batch at step {train_step}: {e}")
                optimizer.zero_grad()
                continue

        # Compute losses (following pretrain_unified_navit.py)
        loss = 0.0
        ce_loss_val = 0.0
        mse_loss_val = 0.0

        ce = outputs["ce"]
        if ce is not None:
            ce = ce.sum() / max(len(data.get('ce_loss_indexes', [])), 1)
            ce_loss_val = ce.detach().item()
            loss = loss + training_args.ce_weight * ce

        if training_args.visual_gen:
            mse = outputs["mse"]
            if mse is not None:
                mse = mse.mean(dim=-1).sum() / max(len(data.get('mse_loss_indexes', [])), 1)
                mse_loss_val = mse.detach().item()
                loss = loss + training_args.mse_weight * mse

        if isinstance(loss, float) and loss == 0.0:
            continue

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, training_args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        running_ce += ce_loss_val
        running_mse += mse_loss_val
        log_count += 1
        train_step += 1

        # Logging
        if train_step % training_args.log_every == 0:
            dt = time() - t0
            avg_ce = running_ce / max(log_count, 1)
            avg_mse = running_mse / max(log_count, 1)
            lr = scheduler.get_last_lr()[0]
            logger.info(
                f"(step={train_step:07d}) "
                f"ce: {avg_ce:.4f}, mse: {avg_mse:.4f}, "
                f"lr: {lr:.2e}, steps/s: {log_count/dt:.2f}"
            )
            if rank == 0:
                wandb.log({
                    "train/ce_loss": avg_ce,
                    "train/mse_loss": avg_mse,
                    "train/lr": lr,
                    "train/step": train_step,
                }, step=train_step)
            running_ce = 0.0
            running_mse = 0.0
            log_count = 0
            t0 = time()

        # Save
        if train_step % training_args.save_every == 0 and rank == 0:
            ckpt_dir = os.path.join(save_dir, f"step_{train_step}")
            os.makedirs(ckpt_dir, exist_ok=True)
            # Save only LoRA weights
            lora_state = {k: v for k, v in model.language_model.state_dict().items() if "lora_" in k}
            torch.save(lora_state, os.path.join(ckpt_dir, "lora_weights.pt"))
            logger.info(f"Saved LoRA checkpoint to {ckpt_dir}")

    # Final save
    if rank == 0:
        final_dir = os.path.join(save_dir, "final")
        model.language_model.save_pretrained(final_dir)
        logger.info(f"Saved final LoRA checkpoint to {final_dir}")
        wandb.finish()

    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
