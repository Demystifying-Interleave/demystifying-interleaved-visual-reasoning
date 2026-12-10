#!/bin/bash
# SenseNova-U1 zero-shot sweep: sequential (ckpt × mode) phases, each sharded
# across the given GPUs. Designed to run inside run.sh (env.sh + sensenova venv
# already sourced, $LUMM_MODELS set).
#
# Usage: bash scripts/run_sensenova_sweep.sh "0 1 2" "U1-8B-MoT-SFT:standard" "U1-8B-MoT-SFT:latent" ...
# Phase = <ckpt-dir-suffix>:<mode>, ckpt dir = $LUMM_MODELS/SenseNova-<suffix>.
# Output: results/sn_<tag>_<mode>/ — per-item JSONL, resume-safe (re-running a
# phase skips done idxs).
# Optional env: OUT_SUFFIX (appended to the output dir), EVAL_EXTRA (extra eval args).
set -uo pipefail

GPUS=($1); shift
REPO=$(cd "$(dirname "$0")/.." && pwd)
PROCS=${PROCS:-1}   # procs per GPU
N=$(( ${#GPUS[@]} * PROCS ))
# Small benches first so partial results are inspectable early; BENCHES="..." overrides.
DATASETS=(${BENCHES:-VStarBench MMVP SAT_circular VisPuzzle ChartQA_h_bar ChartQA_v_bar
          BLINK_Jigsaw VSP_maze_task_main_original CV-Bench-3D CV-Bench-2D BLINK})

for ph in "$@"; do
    CKPT="${ph%%:*}"; MODE="${ph##*:}"
    TAG=$(echo "$CKPT" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9')
    OUT="$REPO/results/sn_${TAG}_${MODE}${OUT_SUFFIX:-}"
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
echo "=== $(date '+%F %T') SWEEP COMPLETE ==="
