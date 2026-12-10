#!/bin/bash
# Issue #4 B / D / E on ThinkMorph-7B, on the hub's reference traces (results/stage2_hub; same items as Stage 2).
#   states  (D, E) token-mean hidden states of the intermediate image's VAE / ViT rows at every layer, gen + latent
#   attn    (B)    attention mass of every decoded token on input image / pre-image text / image VAE / image ViT /
#                  post-image text, per layer and head; gen, latent, black
#   replay  (D)    amean{s}: the image's states replaced by the dataset mean (other item parity, from the states files)
#                  at layers >= s; maze also ViT-only / VAE-only; SAT_circular and ChartQA_v_bar ("slot, not content")
#                  with knockout in the same run; gen replayed for the paired baseline
#   bash scripts/experiments/stage2_mech.sh [PROCS=2]   -> results/stage2_mech/thinkmorph/<bench>/{states/,attn_worker*,replay_worker*}
set -uo pipefail
PROCS=${1:-2}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
NG=$(nvidia-smi -L | wc -l); GPUS=$(seq -s ' ' 0 $((NG - 1)))
OUT=$REPO/results/stage2_mech
MAZE=VSP_maze_task_main_original
SLOT="SAT_circular ChartQA_v_bar"
ALLB="$MAZE $SLOT BLINK_Jigsaw VStarBench VisPuzzle"
for b in $ALLB; do
    mkdir -p "$OUT/thinkmorph/$b"
    [[ -e $OUT/thinkmorph/$b/trace ]] || ln -s "$REPO/results/stage2_hub/thinkmorph/$b/trace" "$OUT/thinkmorph/$b/trace"
done
run() { OUTDIR=$OUT BENCHES="$1" CONDS="$2" bash scripts/demystify/run_intervene.sh thinkmorph "$GPUS" "$PROCS" "$3"; }
run "$ALLB" "" states
run "$ALLB" "" attn
S="0 4 8 12 16 20 24"
run "$MAZE" "gen $(for s in $S; do echo -n "amean$s ameanvit$s ameanvae$s "; done)" replay
run "$SLOT" "gen knockout $(for s in $S; do echo -n "amean$s "; done)" replay
echo "=== $(date '+%F %T') STAGE2 MECH COMPLETE ==="
