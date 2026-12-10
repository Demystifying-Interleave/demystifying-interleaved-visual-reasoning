#!/bin/bash
# 10-example overfit sanity check (plan §5.4). Single-node, 4 GPUs, ZeRO-2.
set -e
export CUDA_DEVICE_MAX_CONNECTIONS=1
export MASTER_ADDR=127.0.0.1

LUMM_ROOT=${LUMM_ROOT:?source remote/env.sh first}
cd $LUMM_ROOT/third_party/vila-u

CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3} $LUMM_ROOT/envs/vilau/bin/torchrun --nnodes=1 --nproc_per_node=${NPROC:-4} --master_port=25011 \
    vila_u/train/train_mem.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path $LUMM_ROOT/models/vila-u-7b-256 \
    --version v1 \
    --data_mixture thinkmorph_cot_overfit10 \
    --chunk_sampler False \
    --mm_projector mlp2x_gelu \
    --tune_mm_projector True \
    --tune_language_model True \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end True \
    --mm_use_vi_start_end True \
    --mm_use_im_patch_token False \
    --image_aspect_ratio resize \
    --bf16 True \
    --output_dir $LUMM_ROOT/unified_latent_x/runs/vilau_overfit10/ckpt \
    --num_train_epochs 50 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy "no" \
    --save_strategy "no" \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.0 \
    --lr_scheduler_type "constant" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 2 \
    --lazy_preprocess True \
    --report_to none \
    --max_grad_norm 1.0
