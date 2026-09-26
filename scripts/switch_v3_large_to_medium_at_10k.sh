#!/usr/bin/env bash
set -Eeuo pipefail

# Wait for the current Large run's step-10000 checkpoint, stop that exact tmux
# session, and start the ~2x-Base Medium action-tower ablation on the same GPU.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

LARGE_SESSION="${LARGE_SESSION:-v3_siglip_human3000_large}"
MEDIUM_SESSION="${MEDIUM_SESSION:-v3_siglip_human3000_medium}"
LARGE_RUN_TAG="${LARGE_RUN_TAG:-v3_stage1_action_representation_siglip_only_large_20260919_101537}"
LARGE_CHECKPOINT_DIR="${LARGE_CHECKPOINT_DIR:-checkpoints/v3_stage1_action_representation_siglip_only_large/${LARGE_RUN_TAG}}"
TARGET_CHECKPOINT="${TARGET_CHECKPOINT:-${LARGE_CHECKPOINT_DIR}/checkpoint_step_10000.pth}"
MEDIUM_CONFIG="${MEDIUM_CONFIG:-configs/train/v3_stage1_action_representation_siglip_only_medium.yaml}"
POLL_SECONDS="${POLL_SECONDS:-10}"
STOP_TIMEOUT_SECONDS="${STOP_TIMEOUT_SECONDS:-180}"
STARTUP_TIMEOUT_SECONDS="${STARTUP_TIMEOUT_SECONDS:-900}"
PYTHON_BIN="${PYTHON_BIN:-/path/to/conda/envs/dex_env/bin/python}"
CONDA_ENV="${CONDA_ENV:-/path/to/conda/envs/dex_env}"

STATUS_DIR="logs/v3_stage1_action_representation_siglip_only_medium"
STATUS_LOG="${STATUS_DIR}/switch_from_large_at_10k.status.log"
LOCK_FILE="${STATUS_DIR}/switch_from_large_at_10k.lock"
mkdir -p "${STATUS_DIR}"
exec >>"${STATUS_LOG}" 2>&1
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    echo "[$(date --iso-8601=seconds)] ERROR another switch watcher already holds ${LOCK_FILE}"
    exit 1
fi

log() {
    echo "[$(date --iso-8601=seconds)] $*"
}

fail() {
    log "ERROR $*"
    exit 1
}

validate_target_checkpoint() {
    LD_PRELOAD="${CONDA_ENV}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}" \
        "${PYTHON_BIN}" - "${TARGET_CHECKPOINT}" <<'PY'
import sys
import torch

path = sys.argv[1]
checkpoint = torch.load(path, map_location="cpu", mmap=True)
step = int(checkpoint.get("global_step", checkpoint.get("steps", -1)))
if step != 10000:
    raise SystemExit(f"expected global_step=10000, got {step}")
print(f"validated checkpoint global_step={step}: {path}")
PY
}

[[ -f "${MEDIUM_CONFIG}" ]] || fail "medium config not found: ${MEDIUM_CONFIG}"
command -v tmux >/dev/null 2>&1 || fail "tmux is not installed"

log "WATCHING Large session=${LARGE_SESSION} target=${TARGET_CHECKPOINT}"
while [[ ! -s "${TARGET_CHECKPOINT}" ]]; do
    if ! tmux has-session -t "${LARGE_SESSION}" 2>/dev/null; then
        fail "Large tmux session disappeared before step 10000; Medium was not started"
    fi
    sleep "${POLL_SECONDS}"
done

# torch.save writes directly to the final pathname.  Retry validation until the
# archive footer exists so a merely-created, partially-written file cannot
# trigger an early stop.
until validate_target_checkpoint; do
    if ! tmux has-session -t "${LARGE_SESSION}" 2>/dev/null; then
        fail "Large session disappeared while checkpoint_step_10000.pth was incomplete"
    fi
    log "checkpoint exists but is still being written; retrying"
    sleep "${POLL_SECONDS}"
done

log "TARGET_REACHED checkpoint_step_10000.pth is complete; stopping ${LARGE_SESSION}"
tmux send-keys -t "${LARGE_SESSION}" C-c

deadline=$((SECONDS + STOP_TIMEOUT_SECONDS))
while tmux has-session -t "${LARGE_SESSION}" 2>/dev/null; do
    (( SECONDS < deadline )) || fail "Large session did not exit within ${STOP_TIMEOUT_SECONDS}s; Medium was not started"
    sleep 2
done
log "LARGE_STOPPED session=${LARGE_SESSION}"

if tmux has-session -t "${MEDIUM_SESSION}" 2>/dev/null; then
    fail "refusing to replace existing Medium session: ${MEDIUM_SESSION}"
fi

MEDIUM_RUN_TAG="${MEDIUM_RUN_TAG:-v3_stage1_action_representation_siglip_only_medium_$(date +%Y%m%d_%H%M%S)}"
MEDIUM_TRAIN_LOG="${STATUS_DIR}/${MEDIUM_RUN_TAG}.log"
tmux new-session -d -s "${MEDIUM_SESSION}" \
    env \
    CONDA_PREFIX="${CONDA_ENV}" \
    PYTHON_BIN="${PYTHON_BIN}" \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    NUM_WORKERS="${NUM_WORKERS:-4}" \
    USE_WANDB="${USE_WANDB:-1}" \
    WANDB_PROJECT="${WANDB_PROJECT:-dexterous-v3-stage1}" \
    CONFIG_PATH="${MEDIUM_CONFIG}" \
    RUN_TAG="${MEDIUM_RUN_TAG}" \
    TRAIN_LOG_FILE="${MEDIUM_TRAIN_LOG}" \
    bash scripts/run_train_v3_stage1.sh

log "MEDIUM_LAUNCHED session=${MEDIUM_SESSION} run_tag=${MEDIUM_RUN_TAG} log=${MEDIUM_TRAIN_LOG}"
deadline=$((SECONDS + STARTUP_TIMEOUT_SECONDS))
while true; do
    tmux has-session -t "${MEDIUM_SESSION}" 2>/dev/null || fail "Medium session exited during startup; inspect ${MEDIUM_TRAIN_LOG}"
    if [[ -s "${MEDIUM_TRAIN_LOG}" ]] && grep -aEq 'v3:v3_stage1_pretrain:.*[[:digit:]]+/21714' "${MEDIUM_TRAIN_LOG}"; then
        log "SWITCH_COMPLETE Medium optimizer progress detected; session=${MEDIUM_SESSION} run_tag=${MEDIUM_RUN_TAG}"
        exit 0
    fi
    (( SECONDS < deadline )) || fail "Medium session is alive but no optimizer progress was detected within ${STARTUP_TIMEOUT_SECONDS}s"
    sleep 10
done
