#!/bin/bash
# ThinkMorph with the paper's own evaluation code, unchanged (VLMEvalKit_Thinkmorph @ cddb6a3, linked from the
# ThinkMorph README; model config "thinkmorph": think, interleaved, T=0.3, 4096 think tokens, 50 diffusion
# steps, no TaylorSeer, batch 8, seed 42). Purpose: align our ThinkMorph numbers with the paper (user 2026-11-19).
# Only change to the kit: vlmeval/api/gpt.py (patches/VLMEvalKit_Thinkmorph_upstream) -- never log the judge key,
# accept CommonStack 'ak-' keys. Judge = GPT-5 through CommonStack (OpenAI-compatible); the key is read from
# /root/.commonstack.env (OPENAI_API_KEY=...), written by the user, never stored in this repo.
#   ./run.sh vast2 tm_official --env vlmeval_tm -- bash scripts/tm_official_eval.sh infer|eval|all [GPUS]
set -uo pipefail
MODE=${1:-infer}; NPROC=${2:-4}
CODE=$(cd "$(dirname "$0")/.." && pwd)
KIT="$LUMM_ROOT/third_party/VLMEvalKit_Thinkmorph_upstream"
OUT="$CODE/results/tm_official"
DATA="$LUMM_ROOT/data/LMUData_official"   # separate root: the kit re-downloads TSVs whose md5 differs (BLINK)
BENCHES=(VSP_maze_task_main_original VisPuzzle ChartQA_h_bar ChartQA_v_bar VStarBench BLINK_Jigsaw MMVP BLINK
         SAT_circular CV-Bench-2D CV-Bench-3D)
[[ -n ${TM_BENCHES:-} ]] && read -ra BENCHES <<< "$TM_BENCHES"   # e.g. TM_BENCHES=VSP_maze_trainfmt
mkdir -p "$OUT" "$DATA"
cp "$CODE/patches/VLMEvalKit_Thinkmorph_upstream/gpt.py" "$KIT/vlmeval/api/gpt.py"
# gpt_key_set() only accepts 'sk-' keys; with a CommonStack 'ak-' key every MCQ benchmark silently fell back
# to exact matching (2026-11-20). Accept any non-empty key, as in the gpt.py patch.
sed -i "s/return isinstance(openai_key, str) and openai_key.startswith('sk-')/return isinstance(openai_key, str) and len(openai_key) > 0/" \
    "$KIT/vlmeval/smp/vlm.py"
grep -q "and len(openai_key) > 0" "$KIT/vlmeval/smp/vlm.py" || { echo "gpt_key_set patch failed"; exit 1; }
# Reuse our copies; the kit verifies md5 and re-downloads on mismatch, writing IN PLACE. Real copies, never
# hardlinks: a hardlink let the BLINK re-download overwrite data/LMUData/BLINK.tsv (2026-11-20).
for b in "${BENCHES[@]}"; do
    [[ -e $DATA/$b.tsv ]] || cp "$LUMM_ROOT/data/LMUData/$b.tsv" "$DATA/$b.tsv" 2>/dev/null || true
done
# Our training-format maze variant (scripts/tm_maze_trainfmt.py): register its name on the kit's VSP class
# (same prompt splitting and scorer; no md5, local TSV only). Not used by the unchanged 11-benchmark run.
if [[ " ${BENCHES[*]} " == *" VSP_maze_trainfmt "* ]]; then
    [[ -e $DATA/VSP_maze_trainfmt.tsv ]] || python "$CODE/scripts/tm_maze_trainfmt.py" build "$DATA"
    grep -q "'VSP_maze_trainfmt'" "$KIT/vlmeval/dataset/image_vqa.py" || sed -i \
        "s|^\(        'VSP_maze_task_main_original': 'https://huggingface.co/datasets/luckychao/vlmevalkit_tsv/resolve/main/VSP_maze_task_main_original.tsv',\)$|\1\n        'VSP_maze_trainfmt': 'local-only',|" \
        "$KIT/vlmeval/dataset/image_vqa.py"
    grep -q "'VSP_maze_trainfmt'" "$KIT/vlmeval/dataset/image_vqa.py" || { echo "failed to register VSP_maze_trainfmt"; exit 1; }
fi
cd "$KIT"
mkdir -p ThinkMorph && ln -sfn "$LUMM_MODELS/ThinkMorph-7B" ThinkMorph/ThinkMorph-7B  # config: model_path="ThinkMorph/ThinkMorph-7B"
export LMUData="$DATA"
if [[ -f /root/.commonstack.env ]]; then
    set -a; source /root/.commonstack.env; set +a
    export OPENAI_API_BASE=https://api.commonstack.ai/v1/chat/completions
    export LOCAL_LLM=${JUDGE_MODEL:-openai/gpt-5}   # build_judge: LOCAL_LLM overrides the model id sent
fi
[[ $MODE != infer && -z ${OPENAI_API_KEY:-} ]] && { echo "no judge key (/root/.commonstack.env) for mode $MODE"; exit 1; }
REUSE=(); [[ $MODE == eval ]] && REUSE=(--reuse --api-nproc "${API_NPROC:-16}")  # eval: score the latest predictions
echo "== $(date '+%F %T') mode=$MODE nproc=$NPROC kit=$(cat UPSTREAM_COMMIT.txt) judge=${LOCAL_LLM:-none}"
python -m torch.distributed.run --nnodes 1 --node_rank 0 --nproc_per_node "$NPROC" --master_port 20345 run.py \
    --data "${BENCHES[@]}" --model thinkmorph --judge gpt-5 --work-dir "$OUT" --mode "$MODE" "${REUSE[@]}"
