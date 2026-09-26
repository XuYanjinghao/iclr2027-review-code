#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SESSION_NAME="${SESSION_NAME:-v3_decoder_large}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
PYTHON_BIN="${PYTHON_BIN:-/path/to/conda/envs/dex_env/bin/python}"
PYTHON_ENV_DIR="$(cd "$(dirname "${PYTHON_BIN}")/.." && pwd)"
CLEAN_LD_LIBRARY_PATH="${CLEAN_LD_LIBRARY_PATH:-${PYTHON_ENV_DIR}/lib}"
CONFIG_PATH="${CONFIG_PATH:-configs/train/v3_stage1_action_decoder_large.yaml}"
TRAIN_SCRIPT="scripts/one_click_train_v3_decoder.sh"

cd "${PROJECT_ROOT}"

[[ -x "${PYTHON_BIN}" ]] || {
    echo "Python executable does not exist: ${PYTHON_BIN}" >&2
    exit 2
}
[[ -f "${CONFIG_PATH}" ]] || {
    echo "Decoder config does not exist: ${CONFIG_PATH}" >&2
    exit 2
}
[[ -f "${TRAIN_SCRIPT}" ]] || {
    echo "Training launcher does not exist: ${TRAIN_SCRIPT}" >&2
    exit 2
}
command -v tmux >/dev/null 2>&1 || {
    echo "tmux is not installed or is not on PATH" >&2
    exit 2
}

echo "Checking CUDA ${CUDA_DEVICE} with a clean Conda library path..."
env LD_LIBRARY_PATH="${CLEAN_LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    raise SystemExit(
        "CUDA is unavailable after clearing LD_LIBRARY_PATH; "
        "the existing tmux session was left untouched"
    )
print(f"CUDA ready: {torch.cuda.get_device_name(0)}")
PY

if tmux has-session -t "=${SESSION_NAME}" 2>/dev/null; then
    echo "Stopping stale tmux session: ${SESSION_NAME}"
    tmux send-keys -t "=${SESSION_NAME}" C-c
    tmux kill-session -t "=${SESSION_NAME}"
fi

TMUX_COMMAND="env LD_LIBRARY_PATH=${CLEAN_LD_LIBRARY_PATH} CONFIG_PATH=${CONFIG_PATH} PYTHON_BIN=${PYTHON_BIN} CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} bash ${TRAIN_SCRIPT}; rc=\$?; echo \"Training process exited with code \$rc\"; exec bash"

tmux new-session \
    -d \
    -s "${SESSION_NAME}" \
    -c "${PROJECT_ROOT}" \
    "${TMUX_COMMAND}"

echo "Started tmux session: ${SESSION_NAME}"
echo "Attach with: tmux attach -t ${SESSION_NAME}"
