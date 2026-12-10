#!/bin/bash
# Real (non-overfit) SFT run on the full ~24.9K ThinkMorph-CoT dataset.
# v2 (2026-11): new server layout under $LUMM_ROOT; 5 epochs instead of 2 (the
# 2026-07 run's 388 steps never trained the RQ-code image loss -- see
# unified_latent_x/docs/sft_diagnostic_vilau_showo2.md).
# v3 (2026-11-22): MAX_LEN 3072 (2048 truncated ~5% of jigsaw examples before <answer>),
# reasoning-image target resized like the input (LUMM_VILAU_GEN_RESIZE, interleave_dataset.py),
# val loss on thinkmorph_cot_val every SAVE_STEPS, all checkpoints kept (SAVE_LIMIT).
set -e
export CUDA_DEVICE_MAX_CONNECTIONS=1
export LUMM_VILAU_GEN_RESIZE=${LUMM_VILAU_GEN_RESIZE:-1}
export MASTER_ADDR=127.0.0.1

LUMM_ROOT=${LUMM_ROOT:?source remote/env.sh first}
cd $LUMM_ROOT/third_party/vila-u

CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7} $LUMM_ROOT/envs/vilau/bin/torchrun --nnodes=1 --nproc_per_node=${NPROC:-8} --master_port=25012 \
    vila_u/train/train_mem.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path $LUMM_ROOT/models/vila-u-7b-256 \
    --version v1 \
    --data_mixture ${DATA_MIX:-thinkmorph_cot} \
    --eval_data_mixture ${EVAL_DATA_MIX:-thinkmorph_cot_val} \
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
    --output_dir ${OUTPUT_DIR:-$LUMM_ROOT/unified_latent_x/runs/vilau_sft_v3/ckpt} \
    --num_train_epochs ${EPOCHS:-5} \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps ${ACCUM:-8} \
    --evaluation_strategy "steps" \
    --eval_steps ${EVAL_STEPS:-${SAVE_STEPS:-100}} \
    --save_strategy "steps" \
    --save_steps ${SAVE_STEPS:-100} \
    --save_total_limit ${SAVE_LIMIT:-5} \
    --learning_rate ${LR:-2e-5} \
    --weight_decay 0. \
    --warmup_ratio 0.05 \
    --lr_scheduler_type "cosine" \
    --logging_steps ${LOG_STEPS:-10} \
    --tf32 True \
    --model_max_length ${MAX_LEN:-3072} \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to none \
    --max_grad_norm 1.0
