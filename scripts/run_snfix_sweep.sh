#!/bin/bash
# Multi-image-FIX re-run of the 4 affected benchmarks (see eval_common.py
# MULTI_IMAGE note): BLINK, BLINK_Jigsaw, VSP_maze, SAT_circular were evaluated
# with only their first image fed to the model. This sweep re-runs just those
# with LUMM_MULTI_IMAGE=1 into results/snfix_<tag>_<mode>/ (old sn_* dirs kept).
#
# Usage: bash scripts/run_snfix_sweep.sh "0 1" "U1-8B-MoT-SFT:direct" "U1-8B-MoT-SFT:standard" ...
# Optional env: OUT_SUFFIX (appended to the output dir), EVAL_EXTRA (extra eval args).
set -uo pipefail
export LUMM_MULTI_IMAGE=1

GPUS=($1); shift
REPO=$(cd "$(dirname "$0")/.." && pwd)
PROCS=${PROCS:-1}   # procs per GPU
N=$(( ${#GPUS[@]} * PROCS ))
# Small benches first so partial results are inspectable early.
DATASETS=(SAT_circular BLINK_Jigsaw VSP_maze_task_main_original BLINK)

for ph in "$@"; do
    CKPT="${ph%%:*}"; MODE="${ph##*:}"
    TAG=$(echo "$CKPT" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9')
    OUT="$REPO/results/snfix_${TAG}_${MODE}${OUT_SUFFIX:-}"
    mkdir -p "$OUT"
    echo "=== $(date '+%F %T') PHASE $CKPT mode=$MODE gpus=${GPUS[*]} -> $OUT ==="
    PIDS=(); W=0
    for g in "${GPUS[@]}"; do
        for _ in $(seq "$PROCS"); do
            CUDA_VISIBLE_DEVICES="$g" python3 "$REPO/scripts/eval_sensenova_fast.py" \
                --model-path "$LUMM_MODELS/SenseNova-$CKPT" \
                --datasets "${DATASETS[@]}" \
                --output-dir "$OUT" --mode "$MODE" \
                --num-workers "$N" --worker-id "$W" ${EVAL_EXTRA:-} \
                >> "$OUT/worker_$W.log" 2>&1 &
            PIDS+=($!); W=$((W + 1))
        done
    done
    FAIL=0
    for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
    if [[ $FAIL -ne 0 ]]; then
        echo "=== $(date '+%F %T') PHASE $CKPT $MODE: some worker FAILED (see $OUT/worker_*.log); continuing ==="
    else
        echo "=== $(date '+%F %T') PHASE $CKPT $MODE done ==="
    fi
done
echo "=== $(date '+%F %T') SNFIX SWEEP COMPLETE ==="
