#!/bin/bash
# Re-run, with a larger image budget, only the SenseNova items that used up the old one
# (user 2026-11-10: max_images 3 -> 8, conclude at the new cap as a backstop; on h200 like the
# originals). Decoding is greedy with a per-item seed, so items that stopped below the old cap
# are unchanged under a larger one and are not re-run. Output: <dir>_img8/ holding only the
# re-run items; score with aggregate_sn.py <dir>+<dir>_img8 (overlay replaces those idx).
#
# Usage (inside run.sh, sensenova env):
#   bash scripts/sn_capped_rerun.sh "0 2" 1 results/sn_u18bmotsft_standard results/snfix_u18bmotsft_latent ...
# snfix_* dirs get LUMM_MULTI_IMAGE=1. Resume-safe.
set -uo pipefail
GPUS=($1); PROCS=$2; shift 2
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
N=$(( ${#GPUS[@]} * PROCS ))
OLD_CAP=3; NEW_CAP=8

for BASE in "$@"; do
    BASE=${BASE%/}; OUT="${BASE}_img${NEW_CAP}"; mkdir -p "$OUT"
    case "$(basename "$BASE")" in snfix_*) export LUMM_MULTI_IMAGE=1 ;; *) unset LUMM_MULTI_IMAGE ;; esac
    MODE=${BASE##*_}
    read -r CKPT DATASETS < <(python3 - "$BASE" "$OUT/idx.json" "$OLD_CAP" <<'EOF'
import glob, json, sys
sys.path.insert(0, "scripts")
import aggregate_sn as A
base, out, cap = sys.argv[1], sys.argv[2], int(sys.argv[3])
recs = A.load_records(base)
idx = {b: sorted(i for i, r in by.items() if "error" not in r and (r.get("images_generated") or 0) >= cap)
       for b, by in recs.items()}
# sn_* dirs: the 4 multi-image benches there are the old first-image-only runs, superseded by snfix_*
MULTI = {"BLINK", "BLINK_Jigsaw", "SAT_circular", A.MAZE}
idx = {b: v for b, v in idx.items() if v and not (base.split("/")[-1].startswith("sn_") and b in MULTI)}
json.dump(idx, open(out, "w"))
ckpt = json.load(open(sorted(glob.glob(f"{base}/*_summary.json"))[0]))["model_path"]
print(ckpt, " ".join(idx), file=sys.stdout)
print(f"[capped] {base}: " + ", ".join(f"{b}={len(v)}" for b, v in idx.items()), file=sys.stderr)
EOF
)
    [[ -z "${DATASETS:-}" ]] && { echo "=== $BASE: nothing at the cap, skip"; continue; }
    echo "=== $(date '+%F %T') CAPPED RERUN $BASE mode=$MODE -> $OUT ==="
    PIDS=(); W=0
    for g in "${GPUS[@]}"; do
        for _ in $(seq "$PROCS"); do
            CUDA_VISIBLE_DEVICES="$g" python3 "$REPO/scripts/eval_sensenova_fast.py" \
                --model-path "$CKPT" --datasets $DATASETS --output-dir "$OUT" --mode "$MODE" \
                --max-images "$NEW_CAP" --img-cap-policy conclude --idx-file "$OUT/idx.json" \
                --num-workers "$N" --worker-id "$W" >> "$OUT/worker_$W.log" 2>&1 &
            PIDS+=($!); W=$((W + 1))
        done
    done
    for pid in "${PIDS[@]}"; do wait "$pid"; done
    echo "=== $(date '+%F %T') $OUT done ==="
done
echo "=== $(date '+%F %T') CAPPED RERUN COMPLETE ==="
