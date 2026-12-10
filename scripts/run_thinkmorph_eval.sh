#!/bin/bash
# Run the ThinkMorph paper-eval suite from VLMEvalKit_Thinkmorph against the
# local ThinkMorph-7B checkpoint.
#
# Usage:
#   bash scripts/run_thinkmorph_eval.sh                 # all 9 paper benchmarks
#   bash scripts/run_thinkmorph_eval.sh VSP_maze_task_main_original  # subset
#
# Set OPENAI_API_KEY beforehand if benchmarks need a judge.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EVALKIT="${REPO_ROOT}/VLMEvalKit_Thinkmorph"
CKPT_DIR="${THINKMORPH_CHECKPOINT:-${REPO_ROOT}/checkpoints/ThinkMorph-7B}"

if [[ ! -d "${CKPT_DIR}" ]]; then
    echo "Checkpoint not found at ${CKPT_DIR}" >&2
    exit 1
fi

export THINKMORPH_CHECKPOINT="${CKPT_DIR}"
export PYTHONPATH="${EVALKIT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

DEFAULT_DATA=(
    VSP_maze_task_main_original
    VisPuzzle
    ChartQA_h_bar
    ChartQA_v_bar
    VStarBench
    BLINK_Jigsaw
    MMVP
    BLINK
    SAT_circular
    CV-Bench-2D
    CV-Bench-3D
)

if [[ $# -gt 0 ]]; then
    DATA_LIST=("$@")
else
    DATA_LIST=("${DEFAULT_DATA[@]}")
fi

WORK_DIR="${REPO_ROOT}/results/thinkmorph_eval_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${WORK_DIR}"

NPROC="${NPROC_PER_NODE:-1}"

cd "${EVALKIT}"
if [[ "${NPROC}" -gt 1 ]]; then
    torchrun \
        --nnodes 1 --node_rank 0 \
        --nproc_per_node "${NPROC}" \
        --master_port "${MASTER_PORT:-20345}" \
        run.py \
        --data "${DATA_LIST[@]}" \
        --model thinkmorph \
        --judge "${JUDGE:-gpt-5}" \
        --work-dir "${WORK_DIR}"
else
    python run.py \
        --data "${DATA_LIST[@]}" \
        --model thinkmorph \
        --judge "${JUDGE:-gpt-5}" \
        --work-dir "${WORK_DIR}"
fi

echo "Done. Results in ${WORK_DIR}"
