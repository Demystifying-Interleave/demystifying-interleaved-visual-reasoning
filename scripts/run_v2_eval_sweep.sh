#!/bin/bash
# v2 SFT-checkpoint eval sweep: sequential modes, each sharded across the given
# GPUs. Designed to run inside run.sh (env.sh + the model's venv sourced).
#
# Usage: bash scripts/run_v2_eval_sweep.sh <eval_script.py> <tag> "0 1" standard latent direct
# Output: results/v2_<tag>_<mode>/ — per-item JSONL, resume-safe across worker-count
# changes (eval_common.load_done_idxs scans all worker files).
# Env: PROCS=<procs per GPU> (default 1); BENCHES="..." overrides the benchmark list;
# LUMM_MULTI_IMAGE=1 writes to results/v2fix_<tag>_<mode>/ instead (multi-image loader fix).
# MAX_ITEMS=<n> caps items per worker (sampled check: every N-th item of the benchmark, N = workers).
# EXTRA_ARGS="..." is appended to every worker's command line (e.g. --model-path ... --pad-images).
set -uo pipefail

SCRIPT=$1; TAG=$2; GPUS=($3); shift 3
REPO=$(cd "$(dirname "$0")/.." && pwd)
PROCS=${PROCS:-1}
N=$(( ${#GPUS[@]} * PROCS ))
PREFIX=v2; [[ "${LUMM_MULTI_IMAGE:-0}" == 1 ]] && PREFIX=v2fix
DATASETS=(${BENCHES:-VStarBench MMVP SAT_circular VisPuzzle ChartQA_h_bar ChartQA_v_bar
          BLINK_Jigsaw VSP_maze_task_main_original CV-Bench-3D CV-Bench-2D BLINK})

for MODE in "$@"; do
    case $MODE in
        standard) FLAG="" ;;
        latent)   FLAG="--latent" ;;
        direct)   FLAG="--direct" ;;
        # directfa = direct + a forced <answer> tag when the model did not write one. A
        # separate mode name, not a flag on `direct`, so the finished direct/ dirs stay
        # reproducible and the two protocols can be reported side by side (2026-11-26).
        directfa) FLAG="--direct --force-answer" ;;
        # fb* = B0 oracle-feedback intervention (2026-11-28): standard pathway, per-row
        # seeded, with the fed-back thinking image substituted per feedback_source.py.
        # Box-dependent sources need the GT box file (default scripts/data/vstar_boxes.json,
        # VStarBench only — run with BENCHES=VStarBench).
        fbgen)       FLAG="--feedback-source gen" ;;
        fbannot)     FLAG="--feedback-source annot" ;;
        fbcrop)      FLAG="--feedback-source crop" ;;
        fbrandannot) FLAG="--feedback-source randannot" ;;
        fbrandcrop)  FLAG="--feedback-source randcrop" ;;
        *) echo "unknown mode $MODE"; exit 1 ;;
    esac
    OUT="$REPO/results/${PREFIX}_${TAG}_${MODE}"
    mkdir -p "$OUT"
    echo "=== $(date '+%F %T') PHASE $TAG mode=$MODE gpus=${GPUS[*]} x$PROCS -> $OUT ==="
    PIDS=(); W=0
    for g in "${GPUS[@]}"; do
        for _ in $(seq "$PROCS"); do
            CUDA_VISIBLE_DEVICES="$g" \
            PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
            python3 "$REPO/scripts/$SCRIPT" \
                --datasets "${DATASETS[@]}" \
                --output-dir "$OUT" $FLAG \
                --num-workers "$N" --worker-id "$W" \
                --save-images-dir "$OUT/samples" --save-images-n 4 \
                ${MAX_ITEMS:+--max-items "$MAX_ITEMS"} ${EXTRA_ARGS:-} \
                >> "$OUT/worker_$W.log" 2>&1 &
            PIDS+=($!); W=$((W + 1))
        done
    done
    FAIL=0
    for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
    if [[ $FAIL -ne 0 ]]; then
        echo "=== $(date '+%F %T') PHASE $TAG $MODE: some worker FAILED (see $OUT/worker_*.log); continuing ==="
    else
        echo "=== $(date '+%F %T') PHASE $TAG $MODE done ==="
    fi
done
echo "=== $(date '+%F %T') V2 SWEEP $TAG COMPLETE ==="
