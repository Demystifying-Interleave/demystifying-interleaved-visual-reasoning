#!/bin/bash
# Multi-image-FIX re-run of the 06-2x Bagel/ThinkMorph big table on the 4 affected
# benchmarks (BLINK, BLINK_Jigsaw, VSP_maze, SAT_circular fed only their first image;
# see eval_common.py MULTI_IMAGE). Same flags as the original rows:
#   direct   = --direct --no-think                         (eval_fast_*direct*)
#   standard = --enable-taylorseer, 25 steps                (eval_fast_standard_20260621_204855)
#   latent   = --enable-taylorseer, 25 steps, --latent      (eval_fast_latent_20260622_154624)
# Output: results/bagelfix_<model>_<mode>/ (old dirs kept). Resumable (per-idx).
#
# Usage: bash scripts/run_bagelfix_sweep.sh "0 1 2 3" PROCS_PER_GPU thinkmorph:standard bagel:direct ...
set -uo pipefail
export LUMM_MULTI_IMAGE=1

GPUS=($1); PROCS=$2; shift 2
REPO=$(cd "$(dirname "$0")/.." && pwd)
N=$(( ${#GPUS[@]} * PROCS ))
# Small benches first so partial results are inspectable early; BENCHES="..." overrides.
DATASETS=(${BENCHES:-SAT_circular BLINK_Jigsaw VSP_maze_task_main_original BLINK})

for ph in "$@"; do
    MODEL="${ph%%:*}"; MODE="${ph##*:}"
    case "$MODEL" in
        thinkmorph) CKPT="$LUMM_MODELS/ThinkMorph-7B" ;;
        bagel)      CKPT="$LUMM_MODELS/BAGEL-7B-MoT" ;;
        *) echo "unknown model $MODEL"; exit 1 ;;
    esac
    case "$MODE" in
        direct)   FLAGS=(--direct --no-think) ;;
        standard) FLAGS=(--enable-taylorseer) ;;
        latent)   FLAGS=(--enable-taylorseer --latent) ;;
        *) echo "unknown mode $MODE"; exit 1 ;;
    esac
    OUT="$REPO/results/bagelfix_${MODEL}_${MODE}"
    mkdir -p "$OUT"
    echo "=== $(date '+%F %T') PHASE $MODEL mode=$MODE gpus=${GPUS[*]} x$PROCS -> $OUT ==="
    PIDS=(); W=0
    for g in "${GPUS[@]}"; do
        for _ in $(seq "$PROCS"); do
            THINKMORPH_CHECKPOINT="$CKPT" CUDA_VISIBLE_DEVICES="$g" python3 "$REPO/scripts/eval_thinkmorph_fast.py" \
                --datasets "${DATASETS[@]}" --output-dir "$OUT" \
                --num-workers "$N" --worker-id "$W" \
                --num-timesteps 25 --max-think-tokens 4096 "${FLAGS[@]}" \
                >> "$OUT/worker_$W.log" 2>&1 &
            PIDS+=($!); W=$((W + 1))
        done
    done
    FAIL=0
    for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
    if [[ $FAIL -ne 0 ]]; then
        echo "=== $(date '+%F %T') PHASE $MODEL $MODE: some worker FAILED (see $OUT/worker_*.log); continuing ==="
    else
        echo "=== $(date '+%F %T') PHASE $MODEL $MODE done ==="
    fi
done
echo "=== $(date '+%F %T') BAGELFIX SWEEP COMPLETE ==="
