#!/bin/bash
# Training ablations on Bagel with ThinkMorph's own trainer: $LUMM_ROOT/third_party/ThinkMorph_train
# = upstream ThinkMorph (patches/ThinkMorph/BASE_COMMIT.txt) + the patches/ThinkMorph overlay.
#
# Flags are the released scripts/train_thinkmorph.sh verbatim (lr 1e-5, constant schedule = trainer
# default, 2000 warmup, max_num_tokens 32768 = expected_num_tokens default, vit/text cond dropout 0,
# vae cond dropout 0.3 default, mse/ce weight 1, ema 0.9999, finetune from Bagel's EMA, 8000 steps), on
# 2 nodes x 8 GPUs as in the paper (B.7: 16 GPUs), HYBRID_SHARD with num_shard 8 (default).
# The released script omits --resume_model_only, so it would look for model.safetensors in the Bagel
# HF dir (only ema.safetensors exists); TRAIN.md's fine-tuning recipe passes --resume-model-only True
# --finetune-from-ema True, which is what we do (start = Bagel EMA weights, fresh optimizer, step 0).
#
#   bash scripts/train/train_tm_ablation.sh <variant> [STEPS=8000]
#     variant: interleaved_full (T1 on all 24,990 items: reproduces ThinkMorph-7B)
#              noimg_full       (T6: the same rows minus the reasoning image; see prep_thinkmorph_train.py)
#              noimgclean_full  (T6': T6 with t0/t1 rewritten as one pure-text CoT, no drawing talk)
#              interleaved | readonly | blackimg | meanimg | answer | text  (held-out-split variants)
#   Env: TOKENS (packed tokens per GPU, default 32768; noimg uses a smaller budget so that a step holds
#        as many samples as ThinkMorph's, see docs/tm_noimg_training.md), SAVE_EVERY (2000),
#        NPROC (GPUs per node, 8), PET_NNODES / PET_NODE_RANK / MASTER_ADDR / MASTER_PORT (set by the platform).
# Checkpoints: $LUMM_ROOT/checkpoints/tm_ablation/<variant>/<step>/{model,ema}.safetensors
# Logs: $LUMM_RUN_DIR (runs/<exp>/): log.txt from the trainer (rank 0), node<k>.log per node, wandb offline.
set -euo pipefail
VARIANT=$1; STEPS=${2:-8000}
NPROC=${NPROC:-8}; NNODES=${PET_NNODES:-1}; NODE_RANK=${PET_NODE_RANK:-0}
# HYBRID_SHARD mesh = (num_replicate, num_shard) must cover all ranks; the trainer default num_replicate=1 only fits
# one node (2 nodes: ranks 8-15 fall outside the mesh -> IndexError in FSDP init). Shard within a node, replicate across.
TM="$LUMM_ROOT/third_party/ThinkMorph_train"
MODEL="$LUMM_MODELS/BAGEL-7B-MoT"
CKPT="$LUMM_ROOT/checkpoints/tm_ablation/$VARIANT"
RES="${LUMM_RUN_DIR:-$LUMM_ROOT/unified_latent_x/runs/tm_ablation_$VARIANT}"
mkdir -p "$CKPT" "$RES"
GEN=True; TOKENS=${TOKENS:-32768}; EXTRA=()
case "$VARIANT" in
    interleaved_full|noimg_full|noimgclean_full) export LUMM_TM_TRAIN="$LUMM_DATA/thinkmorph_train_full" ;;
    interleaved|readonly|blackimg|meanimg) ;;
    answer|text) GEN=False; TOKENS=${TOKENS_TEXT:-10240} ;;
    *) echo "unknown variant $VARIANT"; exit 1 ;;
esac
# Packing thresholds scale with the budget (upstream: expected = max = 32768, prefer_buffer_before 16384).
PREFER=$(( TOKENS / 2 ))
cd "$TM"
export WANDB_MODE=offline WANDB_DIR="$RES" PYTHONUNBUFFERED=1 PYTHONPATH="$TM${PYTHONPATH:+:$PYTHONPATH}"  # train/*.py imports data.*, modeling.*
# DataLoader workers pass tensors over AF_UNIX sockets created in $TMPDIR; remote/env.sh points it at
# $LUMM_ROOT/cache/tmp, which exceeds the 107-byte socket path limit (workers die, rank 0 hangs at step 0).
export TMPDIR=/tmp
echo "== $(date '+%F %T') node $NODE_RANK/$NNODES variant=$VARIANT steps=$STEPS tokens=$TOKENS prefer=$PREFER gen=$GEN"
echo "== LUMM_TM_TRAIN=${LUMM_TM_TRAIN:-default} master=${MASTER_ADDR:-127.0.0.1}:${MASTER_PORT:-29517}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
torchrun --nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$NPROC" \
  --master_addr="${MASTER_ADDR:-127.0.0.1}" --master_port="${MASTER_PORT:-29517}" \
  train/pretrain_unified_navit.py \
  --dataset_config_file "./data/configs/tm_${VARIANT}.yaml" \
  --model_path "$MODEL" \
  --layer_module Qwen2MoTDecoderLayer \
  --finetune_from_hf True \
  --auto_resume True \
  --resume_from "$MODEL" \
  --resume_model_only True \
  --finetune_from_ema True \
  --results_dir "$RES" \
  --checkpoint_dir "$CKPT" \
  --lr 1e-5 \
  --num_worker 4 \
  --max_latent_size 64 \
  --max_num_tokens "$TOKENS" \
  --expected_num_tokens "$TOKENS" \
  --prefer_buffer_before "$PREFER" \
  --vit_cond_dropout_prob 0 \
  --text_cond_dropout_prob 0 \
  --mse_weight 1 \
  --ce_weight 1 \
  --visual_gen "$GEN" \
  --num_shard "${NUM_SHARD:-$NPROC}" \
  --num_replicate $(( NNODES * NPROC / ${NUM_SHARD:-$NPROC} )) \
  --total_steps "$STEPS" \
  --save_every "${SAVE_EVERY:-2000}" \
  --log_every 1 \
  --wandb_offline True \
  --wandb_name "tm_ablation_$VARIANT" "${EXTRA[@]}"
