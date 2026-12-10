#!/bin/bash
# Extended benchmarks (scripts/data/build_bench_tsv.py, every LMUData TSV with an answer_type column) for one
# (model, mode), one worker per GPU, resume-safe. Runs inside a job (remote/tmux_wrap.sh has sourced env.sh).
#   bash scripts/experiments/ext_eval.sh tm|sn|vilau|showo2 <ckpt dir name> direct|standard|latent|textcot "<gpus>" [SAMPLE]
# Modes and decoding = the frozen Stage-1 protocol (docs/eval_setup_v3.md, scripts/experiments/queue_tm_eval.sh, scripts/experiments/queue_sn.sh):
#     standard = thinking image rendered to pixels and re-encoded; latent = generation-side representation fed back;
#     direct = no thinking image (control); textcot (tm only) = no image, but a written CoT inside <think> first.
#     tm: ThinkMorph / Bagel family (envs/bagel, eval_thinkmorph_fast.py, 25 timesteps, 4096 think tokens;
#         latent = --latent, direct = --direct --no-think)
#     sn: SenseNova-U1 family (envs/sensenova, eval_sensenova_fast.py; standard/latent --max-images 8, every mode
#         --img-cap-policy conclude)
#   -> results/ext_<ckpt tag>_<mode>[_s<SAMPLE>]/ ; score with scripts/score_ext_bench.py
# Env: BENCHES="A B ..." (or A,B,...) restricts the benchmarks; EXT_TAG sets a tag for nested checkpoint paths;
#      EXT_PROCS=k runs k workers per GPU (default 1);
#      EXT_NW=<total workers> EXT_W0=<first worker id> shard one (model, mode) over several jobs (e.g. 24 one-GPU jobs:
#      EXT_NW=24 EXT_W0=0..23); default = this job's workers only. Retry items that ran out of memory on 48 GB
#      (load_done_idxs re-runs OOM rows) on an H200 (80 GB H100s are not enough for SenseNova STARE_3d_va): EXT_NW=1 EXT_W0=99
#      BENCHES=STARE_3d_va (own worker file).
#      EXT_WSTEP=s numbers the workers W0, W0+s, W0+2s, ... (re-run the items of one failed worker k of n over m GPUs:
#      EXT_NW=n*m EXT_W0=k EXT_WSTEP=n).
# The body is one function, parsed in full before it runs: editing this file under a running job is safe.
main() {
set -uo pipefail
KIND=$1; CKPT=$2; MODE=$3; GPUS=($4); SAMPLE=${5:-0}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PROCS=${EXT_PROCS:-1}
TAG=${EXT_TAG:-$(echo "$CKPT" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9')}
OUT="$REPO/results/ext_${TAG}_${MODE}$([[ $SAMPLE != 0 ]] && echo "_s$SAMPLE")"; mkdir -p "$OUT"
if [[ -n "${BENCHES:-}" ]]; then B=(${BENCHES//,/ }); else
mapfile -t B < <(python3 - <<'PY'
import glob, os
for f in sorted(glob.glob(os.path.join(os.environ["LMUData"], "*.tsv"))):
    with open(f) as h:
        if "answer_type" in h.readline().split("\t"):
            print(os.path.basename(f)[:-4])
PY
); fi
case $KIND in
  tm) PY=$LUMM_ROOT/envs/bagel/bin/python; export THINKMORPH_CHECKPOINT=$LUMM_MODELS/$CKPT
      ARGS=(scripts/eval_thinkmorph_fast.py --num-timesteps 25 --max-think-tokens 4096)
      case $MODE in direct) ARGS+=(--direct --no-think) ;; latent) ARGS+=(--latent) ;; standard) ;;
          textcot) ARGS+=(--text-cot) ;;  # understanding path, written CoT in <think>, no image
          *) echo "unknown mode $MODE"; exit 1 ;; esac ;;
  sn) PY=$LUMM_ROOT/envs/sensenova/bin/python
      ARGS=(scripts/eval_sensenova_fast.py --model-path "$LUMM_MODELS/$CKPT" --mode "$MODE" --img-cap-policy conclude)
      [[ $MODE != direct ]] && ARGS+=(--max-images 8) ;;
  vilau|showo2)
      PY=$LUMM_ROOT/envs/$KIND/bin/python
      ARGS=("scripts/eval_${KIND}_fast.py" --model-path "$LUMM_MODELS/$CKPT")
      [[ $KIND == showo2 ]] && ARGS+=(--pad-images)
      case $MODE in
          direct) ARGS+=(--direct); [[ $KIND == vilau ]] && ARGS+=(--force-answer) ;;
          latent) ARGS+=(--latent) ;;
          standard) ;;
          *) echo "unknown mode $MODE"; exit 1 ;;
      esac ;;
  *) echo "kind must be tm, sn, vilau or showo2"; exit 1 ;;
esac
[[ $SAMPLE != 0 ]] && ARGS+=(--sample-n "$SAMPLE")
N=${EXT_NW:-$(( ${#GPUS[@]} * PROCS ))}
echo "== $(date '+%F %T') $KIND $CKPT $MODE gpus=${GPUS[*]} x$PROCS workers ${EXT_W0:-0}+ of $N, ${#B[@]} benches -> $OUT"
PIDS=(); W=${EXT_W0:-0}
for g in "${GPUS[@]}"; do for _ in $(seq "$PROCS"); do
    CUDA_VISIBLE_DEVICES=$g "$PY" "${ARGS[@]}" --datasets "${B[@]}" --output-dir "$OUT" \
        --num-workers "$N" --worker-id "$W" >> "$OUT/worker_$W.log" 2>&1 &
    PIDS+=($!); W=$((W + ${EXT_WSTEP:-1}))
done; done
FAIL=0; for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
TB=$(for w in $(seq "${EXT_W0:-0}" "${EXT_WSTEP:-1}" $((W - 1))); do cat "$OUT/worker_$w.log"; done | grep -c Traceback)
echo "== $(date '+%F %T') $KIND $CKPT $MODE done (worker failure: $FAIL, tracebacks: $TB)"
return "$FAIL"
}
main "$@"; exit $?
