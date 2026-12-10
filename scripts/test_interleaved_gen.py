"""Test interleaved text+image generation with LoRA fine-tuned BAGEL.

Pipeline: problem_image → question → generate(thought) → generate(reasoning_image) → generate(answer)
"""
import gc
import os
import sys

import torch
torch.backends.cudnn.enabled = False  # workaround for cuDNN 9.19 + CUDA 12.4 mismatch
from copy import deepcopy
from PIL import Image

repo_root = os.environ.get(
    "ULX_BAGEL_REPO",
    "./bagel_repo",
)
sys.path.insert(0, repo_root)

from data.data_utils import add_special_tokens, pil_img2rgb
from data.transforms import ImageTransform
from modeling.autoencoder import load_ae
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM,
    SiglipVisionConfig, SiglipVisionModel,
)
from modeling.bagel.qwen2_navit import NaiveCache
from modeling.qwen2 import Qwen2Tokenizer
from inferencer import InterleaveInferencer as _BaseInferencer
from safetensors.torch import load_file

MODEL_PATH = "./checkpoints/BAGEL-7B-MoT"
LORA_PATH = "./results/interleaved_reasoning_sft/lora_checkpoints/step_5000"
OUTPUT_DIR = "./experiments/interleaved_lora_test"


class DeviceAwareInferencer(_BaseInferencer):
    """InterleaveInferencer with proper device handling."""

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _to_device(self, d):
        dev = self.device
        return {k: v.to(dev) if torch.is_tensor(v) else v for k, v in d.items()}

    def _device_token_ids(self):
        dev = self.device
        return {k: v.to(dev) if torch.is_tensor(v) else v for k, v in self.new_token_ids.items()}

    @torch.no_grad()
    def update_context_text(self, text, gen_context):
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        gi, kv_lens, ropes = self.model.prepare_prompts(
            curr_kvlens=kv_lens, curr_rope=ropes,
            prompts=[text], tokenizer=self.tokenizer,
            new_token_ids=self._device_token_ids(),
        )
        gi = self._to_device(gi)
        past_key_values = self.model.forward_cache_update_text(past_key_values, **gi)
        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values
        return gen_context

    @torch.no_grad()
    def update_context_image(self, image, gen_context, vae=True, vit=True):
        assert vae or vit
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        dev_ids = self._device_token_ids()

        if vae:
            gi, kv_lens, ropes = self.model.prepare_vae_images(
                curr_kvlens=kv_lens, curr_rope=ropes,
                images=[image], transforms=self.vae_transform,
                new_token_ids=dev_ids,
            )
            gi = self._to_device(gi)
            past_key_values = self.model.forward_cache_update_vae(
                self.vae_model, past_key_values, **gi
            )
        if vit:
            gi, kv_lens, ropes = self.model.prepare_vit_images(
                curr_kvlens=kv_lens, curr_rope=ropes,
                images=[image], transforms=self.vit_transform,
                new_token_ids=dev_ids,
            )
            gi = self._to_device(gi)
            past_key_values = self.model.forward_cache_update_vit(
                past_key_values, **gi
            )

        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values
        return gen_context

    @torch.no_grad()
    def gen_text(self, gen_context, max_length=500, do_sample=True, temperature=1.0):
        gen_context = deepcopy(gen_context)
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        dev_ids = self._device_token_ids()
        gi = self.model.prepare_start_tokens(kv_lens, ropes, dev_ids)
        gi = self._to_device(gi)
        unpacked = self.model.generate_text(
            past_key_values=past_key_values,
            max_length=max_length, do_sample=do_sample,
            temperature=temperature,
            end_token_id=dev_ids['eos_token_id'], **gi,
        )
        out = self.tokenizer.decode(unpacked[:, 0])
        if os.environ.get("ULX_DEBUG_RAW_TEXT"):
            print(f"\n[DEBUG raw decoded (len={len(out)})]:\n{out!r}\n", flush=True)
        try:
            out = out.split('<|im_end|>')[0].split('<|im_start|>')[1]
        except IndexError:
            pass
        return out

    @torch.no_grad()
    def gen_image(self, image_shape, gen_context, cfg_text_precontext=None,
                  cfg_img_precontext=None, cfg_text_scale=4.0, cfg_img_scale=1.5,
                  cfg_interval=(0.4, 1.0), cfg_renorm_min=0.0, cfg_renorm_type="global",
                  num_timesteps=50, timestep_shift=3.0, enable_taylorseer=False):
        """Override to move all tensors to device."""
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        dev_ids = self._device_token_ids()

        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=kv_lens, curr_rope=ropes,
            image_sizes=[image_shape], new_token_ids=dev_ids,
        )
        generation_input = self._to_device(generation_input)

        cfg_text_past_key_values = cfg_text_precontext['past_key_values']
        kv_lens_cfg = cfg_text_precontext['kv_lens']
        ropes_cfg = cfg_text_precontext['ropes']
        gi_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg, curr_rope=ropes_cfg,
            image_sizes=[image_shape],
        )
        gi_cfg_text = self._to_device(gi_cfg_text)

        cfg_img_past_key_values = cfg_img_precontext['past_key_values']
        kv_lens_cfg = cfg_img_precontext['kv_lens']
        ropes_cfg = cfg_img_precontext['ropes']
        gi_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg, curr_rope=ropes_cfg,
            image_sizes=[image_shape],
        )
        gi_cfg_img = self._to_device(gi_cfg_img)

        unpacked_latent = self.model.generate_image(
            past_key_values=past_key_values,
            cfg_text_past_key_values=cfg_text_past_key_values,
            cfg_img_past_key_values=cfg_img_past_key_values,
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale, cfg_img_scale=cfg_img_scale,
            cfg_interval=cfg_interval, cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type, timestep_shift=timestep_shift,
            **generation_input,
            cfg_text_packed_position_ids=gi_cfg_text['cfg_packed_position_ids'],
            cfg_text_packed_query_indexes=gi_cfg_text['cfg_packed_query_indexes'],
            cfg_text_key_values_lens=gi_cfg_text['cfg_key_values_lens'],
            cfg_text_packed_key_value_indexes=gi_cfg_text['cfg_packed_key_value_indexes'],
            cfg_img_packed_position_ids=gi_cfg_img['cfg_packed_position_ids'],
            cfg_img_packed_query_indexes=gi_cfg_img['cfg_packed_query_indexes'],
            cfg_img_key_values_lens=gi_cfg_img['cfg_key_values_lens'],
            cfg_img_packed_key_value_indexes=gi_cfg_img['cfg_packed_key_value_indexes'],
            enable_taylorseer=enable_taylorseer,
        )
        image = self.decode_image(unpacked_latent[0], image_shape)
        return image

    @torch.no_grad()
    def gen_raw_latent(self, image_shape, gen_context, cfg_text_precontext=None,
                       cfg_img_precontext=None, cfg_text_scale=4.0, cfg_img_scale=1.5,
                       cfg_interval=(0.4, 1.0), cfg_renorm_min=0.0, cfg_renorm_type="global",
                       num_timesteps=50, timestep_shift=3.0, enable_taylorseer=False):
        """Like gen_image but returns raw unpacked latent[0] without VAE decode."""
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        dev_ids = self._device_token_ids()

        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=kv_lens, curr_rope=ropes,
            image_sizes=[image_shape], new_token_ids=dev_ids,
        )
        generation_input = self._to_device(generation_input)

        gi_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=cfg_text_precontext['kv_lens'],
            curr_rope=cfg_text_precontext['ropes'],
            image_sizes=[image_shape],
        )
        gi_cfg_text = self._to_device(gi_cfg_text)

        gi_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=cfg_img_precontext['kv_lens'],
            curr_rope=cfg_img_precontext['ropes'],
            image_sizes=[image_shape],
        )
        gi_cfg_img = self._to_device(gi_cfg_img)

        unpacked_latent = self.model.generate_image(
            past_key_values=past_key_values,
            cfg_text_past_key_values=cfg_text_precontext['past_key_values'],
            cfg_img_past_key_values=cfg_img_precontext['past_key_values'],
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale, cfg_img_scale=cfg_img_scale,
            cfg_interval=cfg_interval, cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type, timestep_shift=timestep_shift,
            **generation_input,
            cfg_text_packed_position_ids=gi_cfg_text['cfg_packed_position_ids'],
            cfg_text_packed_query_indexes=gi_cfg_text['cfg_packed_query_indexes'],
            cfg_text_key_values_lens=gi_cfg_text['cfg_key_values_lens'],
            cfg_text_packed_key_value_indexes=gi_cfg_text['cfg_packed_key_value_indexes'],
            cfg_img_packed_position_ids=gi_cfg_img['cfg_packed_position_ids'],
            cfg_img_packed_query_indexes=gi_cfg_img['cfg_packed_query_indexes'],
            cfg_img_key_values_lens=gi_cfg_img['cfg_key_values_lens'],
            cfg_img_packed_key_value_indexes=gi_cfg_img['cfg_packed_key_value_indexes'],
            enable_taylorseer=enable_taylorseer,
        )
        return unpacked_latent[0]

    @torch.no_grad()
    def _feed_raw_latent(self, raw_latent, image_shape, gen_context):
        """Latent path: project denoised latent into KV cache via vae2llm.

        Standard counterpart: update_context_image() in inferencer.py, which runs
        forward_cache_update_vae + forward_cache_update_vit on a decoded pixel image.
        See docs/standard_vs_latent.md.
        """
        model = self.model
        dev = self.device
        dev_ids = self._device_token_ids()

        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']

        H, W = image_shape
        ds = model.latent_downsample
        h, w = H // ds, W // ds
        n_latent = h * w
        curr_kvlen = kv_lens[0]
        curr_pos = ropes[0]

        curr = 0
        packed_kv_idx = list(range(curr_kvlen)); curr = curr_kvlen
        text_ids = [dev_ids['start_of_image']]
        text_indexes = [0]
        packed_indexes = [curr]; curr += 1
        _curr = 1
        vae_token_indexes = list(range(_curr, _curr + n_latent))
        packed_indexes.extend(range(curr, curr + n_latent)); curr += n_latent
        _curr += n_latent
        text_ids.append(dev_ids['end_of_image'])
        text_indexes.append(_curr)
        packed_indexes.append(curr); curr += 1
        _curr += 1
        seqlen = n_latent + 2
        position_ids = [curr_pos] * seqlen
        vae_pos_ids = model.get_flattened_position_ids(
            H, W, ds, max_num_patches_per_side=model.max_latent_size)

        text_ids_t = torch.tensor(
            [t if isinstance(t, int) else t.item() for t in text_ids],
            dtype=torch.long, device=dev)
        text_embedding = model.language_model.model.embed_tokens(text_ids_t)
        packed_seq = text_embedding.new_zeros((seqlen, model.hidden_size))
        packed_seq[torch.tensor(text_indexes, device=dev)] = text_embedding

        packed_pos_embed = model.latent_pos_embed(
            torch.tensor(vae_pos_ids, dtype=torch.long, device=dev))
        packed_timestep_embeds = model.time_embedder(
            torch.tensor([0], device=dev))
        latent_proj = model.vae2llm(raw_latent) + packed_timestep_embeds + packed_pos_embed
        if latent_proj.dtype != packed_seq.dtype:
            latent_proj = latent_proj.to(packed_seq.dtype)
        packed_seq[torch.tensor(vae_token_indexes, device=dev)] = latent_proj

        extra_inputs = {}
        if model.use_moe:
            extra_inputs = {
                "mode": "gen",
                "packed_vae_token_indexes": torch.tensor(
                    vae_token_indexes, device=dev, dtype=torch.long),
                "packed_text_indexes": torch.tensor(
                    text_indexes, device=dev, dtype=torch.long),
            }

        output = model.language_model.forward_inference(
            packed_query_sequence=packed_seq,
            query_lens=torch.tensor([seqlen], dtype=torch.int, device=dev),
            packed_query_position_ids=torch.tensor(
                position_ids, dtype=torch.long, device=dev),
            packed_query_indexes=torch.tensor(
                packed_indexes, dtype=torch.long, device=dev),
            past_key_values=past_key_values,
            packed_key_value_indexes=torch.tensor(
                packed_kv_idx, dtype=torch.long, device=dev),
            key_values_lens=torch.tensor(
                [curr_kvlen], dtype=torch.int, device=dev),
            update_past_key_values=True,
            is_causal=False,
            **extra_inputs,
        )

        return {
            'past_key_values': output.past_key_values,
            'kv_lens': [curr_kvlen + seqlen],
            'ropes': [curr_pos + 1],
        }


def build_model(use_lora=True):
    device = torch.device("cuda:0")

    llm_config = Qwen2Config.from_json_file(os.path.join(MODEL_PATH, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"
    llm_config.freeze_und = False

    lm = Qwen2ForCausalLM(llm_config)
    lm.init_moe()

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(MODEL_PATH, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers -= 1
    vm = SiglipVisionModel(vit_config)

    vae_model, vae_config = load_ae(local_path=os.path.join(MODEL_PATH, "ae.safetensors"))

    config = BagelConfig(
        visual_gen=True, visual_und=True,
        llm_config=llm_config, vit_config=vit_config, vae_config=vae_config,
        latent_patch_size=2, max_latent_size=64,
        vit_max_num_patch_per_side=70, connector_act="gelu_pytorch_tanh",
    )
    model = Bagel(lm, vm, config)
    model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    sd = load_file(os.path.join(MODEL_PATH, "ema.safetensors"))
    miss, unex = model.load_state_dict(sd, strict=False)
    print(f"Base load: miss={len(miss)} unex={len(unex)}")
    del sd; gc.collect()

    tokenizer = Qwen2Tokenizer.from_pretrained(MODEL_PATH)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    if use_lora:
        from peft import LoraConfig, inject_adapter_in_model
        lora_config = LoraConfig(
            r=32, lora_alpha=64,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.0, bias="none",
        )
        inject_adapter_in_model(lora_config, model.language_model, adapter_name="default")
        lw = torch.load(os.path.join(LORA_PATH, "lora_weights.pt"), map_location="cpu")
        miss2, _ = model.language_model.load_state_dict(lw, strict=False)
        lora_miss = [k for k in miss2 if "lora" in k]
        print(f"LoRA: {len(lw)} tensors, lora-miss={len(lora_miss)}")

    model = model.to(device=device, dtype=torch.bfloat16).eval()
    vae_model = vae_model.to(device=device, dtype=torch.bfloat16).eval()

    vae_transform = ImageTransform(1024, 512, 16)
    vit_transform = ImageTransform(980, 224, 14)

    inferencer = DeviceAwareInferencer(
        model=model, vae_model=vae_model, tokenizer=tokenizer,
        vae_transform=vae_transform, vit_transform=vit_transform,
        new_token_ids=new_token_ids,
    )
    return inferencer


def run_interleaved(inferencer, problem_image, question, output_prefix, num_images=1):
    """
    Full interleaved generation:
      input_image → question → text(thought) → gen_image(reasoning) → text(answer)
    """
    print(f"\n  Question: {question[:100]}")

    with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
        gen_context = inferencer.init_gen_context()
        cfg_img_context = deepcopy(gen_context)

        # 1) Feed problem image (ViT only, matching training: need_vae=False, need_vit=True)
        resized_vit = inferencer.vit_transform.resize_transform(pil_img2rgb(problem_image))
        gen_context = inferencer.update_context_image(resized_vit, gen_context, vae=False, vit=True)
        # For image generation shape, use vae_transform
        resized_vae = inferencer.vae_transform.resize_transform(pil_img2rgb(problem_image))
        image_shape = resized_vae.size[::-1]

        # 2) Feed question text
        cfg_text_context = deepcopy(gen_context)
        gen_context = inferencer.update_context_text(question, gen_context)
        cfg_img_context = inferencer.update_context_text(question, cfg_img_context)

        outputs = []

        for step in range(num_images):
            # 3) Generate text (thought / reasoning)
            text_ctx = deepcopy(gen_context)
            thought = inferencer.gen_text(
                text_ctx, do_sample=False, temperature=0.3, max_length=300,
            )
            print(f"  [Step {step+1}] Text: {thought[:200]}...")
            outputs.append(("text", thought))

            # Update context with generated text
            cfg_text_context = deepcopy(gen_context)
            gen_context = inferencer.update_context_text(thought, gen_context)
            cfg_img_context = inferencer.update_context_text(thought, cfg_img_context)

            # 4) Generate reasoning image
            try:
                gen_img = inferencer.gen_image(
                    image_shape, gen_context,
                    cfg_text_precontext=cfg_text_context,
                    cfg_img_precontext=cfg_img_context,
                    cfg_text_scale=4.0, cfg_img_scale=1.5,
                    cfg_interval=[0.4, 1.0], timestep_shift=3.0,
                    num_timesteps=50, cfg_renorm_min=1.0,
                    cfg_renorm_type="global",
                )
                img_path = f"{output_prefix}_step{step+1}.png"
                gen_img.save(img_path)
                print(f"  [Step {step+1}] Image saved: {img_path} ({gen_img.size})")
                outputs.append(("image", img_path))

                # Feed generated image back into context
                resized_gen = inferencer.vae_transform.resize_transform(pil_img2rgb(gen_img))
                gen_context = inferencer.update_context_image(resized_gen, gen_context, vae=True)
                cfg_text_context = deepcopy(gen_context)
            except Exception as e:
                print(f"  [Step {step+1}] Image gen ERROR: {e}")
                import traceback; traceback.print_exc()
                outputs.append(("image_error", str(e)))

        # 5) Final text (answer)
        final_ctx = deepcopy(gen_context)
        final_text = inferencer.gen_text(
            final_ctx, do_sample=False, temperature=0.3, max_length=200,
        )
        print(f"  [Final] Text: {final_text[:300]}")
        outputs.append(("text", final_text))

    return outputs


def main():
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Build model with LoRA
    print("Building model with LoRA...")
    inferencer = build_model(use_lora=True)
    print("Model ready.\n")

    # Load test data
    from datasets import load_from_disk
    ds = load_from_disk(
        "./datasets/thinkmorph/spatial_navigation"
    )["train"]

    for idx in [42, 100, 200]:
        sample = ds[idx]
        print(f"\n{'='*60}")
        print(f"Sample {idx} | GT answer: {sample['answer']}")
        print(f"{'='*60}")

        prefix = os.path.join(OUTPUT_DIR, f"sample_{idx}")
        outputs = run_interleaved(
            inferencer,
            problem_image=sample["problem_image_0"],
            question=sample["question"],
            output_prefix=prefix,
            num_images=1,
        )

    print(f"\nAll outputs saved to {OUTPUT_DIR}")
    print("Done!")


if __name__ == "__main__":
    main()
