#!/bin/bash
# Issue #7 control sets (HallusionBench, MathVerse_TD; family "control" in scripts/analyze_ext.py) for one model,
# all three modes, into the model's existing extended-benchmark dirs (results/ext_<tag>_<mode>/).
#   bash scripts/experiments/ext_controls.sh tm|sn <ckpt dir name>
set -uo pipefail
cd "$(dirname "$0")/.."
until [[ -s $LMUData/HallusionBench.tsv && -s $LMUData/MathVerse_TD.tsv ]]; do sleep 60; done
G=$(seq -s ' ' 0 $(( $(nvidia-smi -L | wc -l) - 1 )))
for m in direct standard latent; do BENCHES="HallusionBench MathVerse_TD" bash scripts/experiments/ext_eval.sh "$1" "$2" $m "$G"; done
echo "=== $(date '+%F %T') EXT CONTROLS $2 COMPLETE ==="
