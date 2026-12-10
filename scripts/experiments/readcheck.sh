#!/bin/bash
# Readability check (issues #2 / #3, decided 2026-11-18): can the model read our oracle renderings at all?
# Direct mode (Stage-1 direct settings), all images fed (LUMM_MULTI_IMAGE=1), with the oracle image of
# scripts/demystify/gt_images.py added as an extra INPUT image (--hint KIND) on the maze (both prompts),
# BLINK_Jigsaw and VStarBench. KIND "none" = the same run without the extra image (paired control, same harness).
#   bash scripts/experiments/readcheck.sh tm|sn <ckpt dir under $LUMM_MODELS> "<kinds>" [PROCS]
#   kinds: none gt gt_wrong gt_crop gt_randcrop  (gt_crop / gt_randcrop exist for VStar only; others are skipped)
# -> results/readcheck_<tag>_<kind>/  (resume-safe; score with scripts/demystify/readcheck_score.py)
set -uo pipefail
KIND=$1; CKPT=$2; KINDS=$3; PROCS=${4:-1}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
TAG=$(echo "$CKPT" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9')
BENCH=(VSP_maze_trainfmt VSP_maze_task_main_original BLINK_Jigsaw VStarBench)
NG=$(nvidia-smi -L | wc -l); N=$((NG * PROCS))
export LUMM_MULTI_IMAGE=1 TOKENIZERS_PARALLELISM=false
[[ -e $LMUData/VSP_maze_trainfmt.tsv ]] || python3 scripts/tm_maze_trainfmt.py build "$LMUData"
case $KIND in
  tm) PY=$LUMM_ROOT/envs/bagel/bin/python; export THINKMORPH_CHECKPOINT=$LUMM_MODELS/$CKPT
      ARGS=(scripts/eval_thinkmorph_fast.py --direct --no-think --num-timesteps 25 --max-think-tokens 4096) ;;
  sn) PY=$LUMM_ROOT/envs/sensenova/bin/python
      ARGS=(scripts/eval_sensenova_fast.py --model-path "$LUMM_MODELS/$CKPT" --mode direct --img-cap-policy conclude) ;;
  *) echo "kind must be tm or sn"; exit 1 ;;
esac
for K in $KINDS; do
    OUT="$REPO/results/readcheck_${TAG}_$K"; mkdir -p "$OUT"
    H=(); [[ $K != none ]] && H=(--hint "$K")
    echo "=== $(date '+%F %T') $CKPT readcheck $K -> $OUT ($N workers)"
    W=0; PIDS=()
    for g in $(seq 0 $((NG - 1))); do for _ in $(seq "$PROCS"); do
        CUDA_VISIBLE_DEVICES=$g "$PY" "${ARGS[@]}" "${H[@]}" --datasets "${BENCH[@]}" --output-dir "$OUT" \
            --num-workers "$N" --worker-id "$W" >> "$OUT/worker_$W.log" 2>&1 &
        PIDS+=($!); W=$((W + 1))
    done; done
    for p in "${PIDS[@]}"; do wait "$p"; done
done
echo "=== $(date '+%F %T') READCHECK $CKPT COMPLETE ==="
