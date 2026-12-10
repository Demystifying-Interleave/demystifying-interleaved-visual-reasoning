#!/bin/bash
# Inference-time intervention sweep (bagel_intervene.py / sn_intervene.py): trace all benchmarks, then replay.
# Resume-safe at both stages (per-item trace files; per-(idx,cond) replay rows).
#
# Usage: bash scripts/demystify/run_intervene.sh <thinkmorph|bagel|sn_u1sft|sn_u15|sn_u1base|sn_u1il> "0 1 2 3" PROCS_PER_GPU [stage...]
# Env:   BENCHES="..." (default: 11 eval benchmarks), CONDS="..." (default: all), MAXN=300,
#        OUTDIR=... (default results/demystify; output goes to $OUTDIR/<model>/), LOG_SUFFIX (per-lane log names)
#        INTERVENE_ARGS="..." extra flags for the python script (e.g. --retry-failed for sn_intervene trace)
set -uo pipefail
export LUMM_MULTI_IMAGE=1

MODEL=$1; GPUS=($2); PROCS=$3; shift 3
STAGES=("${@:-trace replay}"); STAGES=(${STAGES[*]})
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SCRIPT=bagel_intervene.py; EXTRA=()
case "$MODEL" in
    thinkmorph) export THINKMORPH_CHECKPOINT="$LUMM_MODELS/ThinkMorph-7B" ;;
    bagel)      export THINKMORPH_CHECKPOINT="$LUMM_MODELS/BAGEL-7B-MoT" ;;
    sn_u1sft)   SCRIPT=sn_intervene.py; EXTRA=(--model-path "$LUMM_MODELS/SenseNova-U1-8B-MoT-SFT") ;;
    sn_u15)     SCRIPT=sn_intervene.py; EXTRA=(--model-path "$LUMM_MODELS/SenseNova-U1.5-8B-MoT") ;;
    sn_u1base)  SCRIPT=sn_intervene.py; EXTRA=(--model-path "$LUMM_MODELS/SenseNova-U1-8B-MoT") ;;
    sn_u1il)    SCRIPT=sn_intervene.py; EXTRA=(--model-path "$LUMM_MODELS/SenseNova-U1-8B-MoT-Interleaved") ;;
    *) echo "unknown model $MODEL"; exit 1 ;;
esac
BENCHES=(${BENCHES:-VSP_maze_task_main_original BLINK_Jigsaw VStarBench VisPuzzle ChartQA_h_bar ChartQA_v_bar
         SAT_circular MMVP CV-Bench-2D CV-Bench-3D BLINK})
OUT="${OUTDIR:-$REPO/results/demystify}/$MODEL"
N=$(( ${#GPUS[@]} * PROCS ))
mkdir -p "$OUT"

for STAGE in "${STAGES[@]}"; do
    echo "=== $(date '+%F %T') $MODEL stage=$STAGE gpus=${GPUS[*]} x$PROCS benches=${BENCHES[*]} ==="
    PIDS=(); W=0
    for g in "${GPUS[@]}"; do
        for _ in $(seq "$PROCS"); do
            CUDA_VISIBLE_DEVICES="$g" python3 "$REPO/scripts/demystify/$SCRIPT" "${EXTRA[@]}" \
                --stage "$STAGE" --benchmarks "${BENCHES[@]}" --out "$OUT" \
                --max-per-bench "${MAXN:-300}" ${CONDS:+--conds $CONDS} \
                --num-workers "$N" --worker-id "$W" ${INTERVENE_ARGS:-} \
                >> "$OUT/${STAGE}_worker_$W${LOG_SUFFIX:-}.log" 2>&1 &
            PIDS+=($!); W=$((W + 1))
        done
    done
    FAIL=0
    for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
    echo "=== $(date '+%F %T') $MODEL stage=$STAGE $([[ $FAIL -eq 0 ]] && echo done || echo 'some worker FAILED') ==="
done
echo "=== $(date '+%F %T') INTERVENE $MODEL COMPLETE ==="
