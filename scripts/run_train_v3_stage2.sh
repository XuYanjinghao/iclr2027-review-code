#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:256}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-configs/train/v3_stage2_latent_flow_repa.yaml}"
if [[ -z "${LATENT_STATS_PATH:-}" ]]; then
    LATENT_STATS_PATH="$("${PYTHON_BIN}" -c '
import sys
from train.common.config import load_config
cfg = load_config(sys.argv[1])
print(cfg["model"]["latent_codec"]["statistics_path"])
' "${CONFIG_PATH}")"
fi

if [[ "${COMPUTE_LATENT_STATS:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
    LATENT_STATS_PATH="$("${PYTHON_BIN}" -u scripts/compute_v3_action_latent_stats.py \
        --config "${CONFIG_PATH}" --output "${LATENT_STATS_PATH}" \
        --versioned-output --print-output-path)"
    "${PYTHON_BIN}" -u scripts/compute_v3_action_latent_stats.py \
        --config "${CONFIG_PATH}" \
        --output "${LATENT_STATS_PATH}" \
        --device "${LATENT_STATS_DEVICE:-cuda}" \
        --num-workers "${LATENT_STATS_WORKERS:-8}" \
        --batch-size "${LATENT_STATS_BATCH_SIZE:-512}"
fi

if [[ ! -s "${LATENT_STATS_PATH}" ]]; then
    echo "Missing required V3 latent statistics: ${LATENT_STATS_PATH}" >&2
    echo "Run with COMPUTE_LATENT_STATS=1, or invoke scripts/compute_v3_action_latent_stats.py first." >&2
    exit 2
fi

CMD=(
    "${PYTHON_BIN}" -u -m train.train
    --config "${CONFIG_PATH}"
    --latent_stats_path "${LATENT_STATS_PATH}"
)
if [[ -n "${OUTPUT_DIR:-}" ]]; then CMD+=(--output_dir "${OUTPUT_DIR}"); fi
if [[ -n "${CHECKPOINT_DIR:-}" ]]; then CMD+=(--checkpoint_dir "${CHECKPOINT_DIR}"); fi
if [[ -n "${LOG_DIR:-}" ]]; then CMD+=(--log_dir "${LOG_DIR}"); fi
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then CMD+=(--resume "${RESUME_CHECKPOINT}"); fi
if [[ "${USE_WANDB:-1}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
    CMD+=(--use_wandb)
else
    CMD+=(--no-wandb)
fi

printf 'V3 Stage-2 command:'; printf ' %q' "${CMD[@]}"; printf '\n'
"${CMD[@]}"
