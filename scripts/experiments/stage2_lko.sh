#!/bin/bash
# Issue #4 C: layer-window knockout on ThinkMorph-7B, replayed on the hub's reference traces (results/stage2_hub).
# The intermediate image (all its rows, or only its ViT / VAE rows) is hidden from 4-layer windows 0-3 ... 24-27
# (bagel_intervene.py lko* conditions); gen is replayed in the same run for the paired baseline.
# Maze: whole image + ViT-only + VAE-only windows; SAT_circular (control, "slot not content"): whole image.
#   bash scripts/experiments/stage2_lko.sh [PROCS=2]   -> results/stage2_lko/thinkmorph/<bench>/replay_worker*.jsonl
set -uo pipefail
PROCS=${1:-2}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
NG=$(nvidia-smi -L | wc -l); GPUS=$(seq -s ' ' 0 $((NG - 1)))
OUT=$REPO/results/stage2_lko
for b in VSP_maze_task_main_original SAT_circular; do
    mkdir -p "$OUT/thinkmorph/$b"
    [[ -e $OUT/thinkmorph/$b/trace ]] || ln -s "$REPO/results/stage2_hub/thinkmorph/$b/trace" "$OUT/thinkmorph/$b/trace"
done
W=""; for s in 0 4 8 12 16 20 24; do W="$W $s-$((s + 4))"; done
ALL=$(for w in $W; do echo -n "lko$w "; done)
SPLIT=$(for w in $W; do echo -n "lkovit$w lkovae$w "; done)
OUTDIR=$OUT BENCHES=VSP_maze_task_main_original CONDS="gen $ALL $SPLIT" \
    bash scripts/demystify/run_intervene.sh thinkmorph "$GPUS" "$PROCS" replay
OUTDIR=$OUT BENCHES=SAT_circular CONDS="gen $ALL" \
    bash scripts/demystify/run_intervene.sh thinkmorph "$GPUS" "$PROCS" replay
echo "=== $(date '+%F %T') STAGE2 LKO COMPLETE ==="
