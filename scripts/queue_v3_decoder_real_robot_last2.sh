#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/path/to/conda/envs/dex_env/bin/python}"
CONFIG_PATH="${CONFIG_PATH:-configs/train/v3_stage1_action_decoder_real_robot_last2.yaml}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
MAX_USED_MIB="${MAX_USED_MIB:-10000}"
POLL_SECONDS="${POLL_SECONDS:-60}"

echo "[$(date --iso-8601=seconds)] validated real-robot decoder job queued"
echo "config=${CONFIG_PATH} cuda=${CUDA_DEVICE} start_when_used_mib<=${MAX_USED_MIB}"

while true; do
    used_mib="$(nvidia-smi --id="${CUDA_DEVICE}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
    if [[ "${used_mib}" =~ ^[0-9]+$ ]] && (( used_mib <= MAX_USED_MIB )); then
        break
    fi
    echo "[$(date --iso-8601=seconds)] GPU ${CUDA_DEVICE} busy: ${used_mib} MiB; waiting ${POLL_SECONDS}s"
    sleep "${POLL_SECONDS}"
done

run_tag="v3_action_decoder_real_robot_last2_$(date +%Y%m%d_%H%M%S)"
echo "[$(date --iso-8601=seconds)] GPU ${CUDA_DEVICE} is available; starting ${run_tag}"

exec env \
    LD_LIBRARY_PATH="$(dirname "${PYTHON_BIN}")/../lib" \
    PYTHON_BIN="${PYTHON_BIN}" \
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" \
    CONFIG_PATH="${CONFIG_PATH}" \
    RUN_TAG="${run_tag}" \
    WANDB_RUN_NAME="${run_tag}" \
    WANDB_INIT_TIMEOUT=300 \
    USE_WANDB=1 \
    bash scripts/one_click_train_v3_decoder.sh
