#!/usr/bin/env bash
set -Eeuo pipefail

# V3 Stage-1 trainer. Normally invoked by one_click_train_v3_encoder.sh after
# normalizer, dense-cache, real-data and model preflights have all passed.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# V3 Stage-1 has fixed model shapes but several short-lived workspaces.  The
# previous max_split_size policy accumulated inactive slabs until an expensive
# release_cached_blocks cycle.  Reclaim old slabs incrementally before the
# device reaches that cliff.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.75}"
unset LD_LIBRARY_PATH

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-configs/train/v3_stage1_action_representation_cached.yaml}"
if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "V3 config does not exist: ${CONFIG_PATH}" >&2
    exit 2
fi

CONFIG_STEM="$(basename "${CONFIG_PATH}" .yaml)"
RUN_TAG="${RUN_TAG:-${CONFIG_STEM}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/${CONFIG_STEM}/${RUN_TAG}}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/${CONFIG_STEM}/${RUN_TAG}}"
LOG_DIR="${LOG_DIR:-logs/${CONFIG_STEM}}"
TRAIN_LOG_FILE="${TRAIN_LOG_FILE:-${LOG_DIR}/${RUN_TAG}.log}"
RESUME_PATH="${RESUME_CHECKPOINT:-${RESUME:-}}"

USE_WANDB="${USE_WANDB:-1}"
export WANDB_MODE="${WANDB_MODE:-online}"
WANDB_PREFLIGHT="${WANDB_PREFLIGHT:-1}"
WANDB_PROJECT="${WANDB_PROJECT:-dexterous-v3-stage1}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-${RUN_TAG}}"
WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-30}"

enabled() { [[ "${1:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; }

check_wandb_connectivity() {
    local endpoint="${WANDB_BASE_URL:-https://api.wandb.ai}"
    local host="${endpoint#*://}"
    local -a proxy_args=()
    host="${host%%/*}"
    host="${host%%:*}"
    if ! command -v curl >/dev/null 2>&1; then
        echo "curl not found; wandb.init will perform the connectivity check."
        return 0
    fi
    if [[ -n "${WANDB_HTTPS_PROXY:-}" ]]; then
        proxy_args=(--proxy "${WANDB_HTTPS_PROXY}")
    fi
    if curl --silent --show-error --output /dev/null "${proxy_args[@]}" --connect-timeout 8 --max-time 12 "${endpoint}"; then
        return 0
    fi
    if curl --silent --show-error --output /dev/null --noproxy '*' --connect-timeout 8 --max-time 12 "${endpoint}"; then
        unset WANDB_HTTP_PROXY WANDB_HTTPS_PROXY
        export NO_PROXY="${host}${NO_PROXY:+,${NO_PROXY}}"
        export no_proxy="${host}${no_proxy:+,${no_proxy}}"
        return 0
    fi
    echo "Cannot reach WandB endpoint ${endpoint}; training was not started." >&2
    return 1
}

mkdir -p "${OUTPUT_DIR}" "${CHECKPOINT_DIR}" "${LOG_DIR}"

CMD=(
    "${PYTHON_BIN}" -u -m train.train
    --config "${CONFIG_PATH}"
    --output_dir "${OUTPUT_DIR}"
    --checkpoint_dir "${CHECKPOINT_DIR}"
    --log_dir "${LOG_DIR}"
)
if [[ -n "${NUM_WORKERS:-}" ]]; then
    CMD+=(--dataloader_num_workers "${NUM_WORKERS}")
fi
if [[ -n "${RESUME_PATH}" ]]; then
    CMD+=(--resume "${RESUME_PATH}")
fi
if enabled "${USE_WANDB}"; then
    CMD+=(
        --use_wandb
        --wandb_project "${WANDB_PROJECT}"
        --wandb_run_name "${WANDB_RUN_NAME}"
        --wandb_init_timeout "${WANDB_INIT_TIMEOUT}"
    )
fi
if [[ -n "${EXTRA_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARGS_ARRAY=(${EXTRA_ARGS})
    CMD+=("${EXTRA_ARGS_ARRAY[@]}")
fi

echo "========================================================================="
echo "V3 Stage-1 action encoder training"
echo "config: ${CONFIG_PATH}"
echo "output: ${OUTPUT_DIR}"
echo "checkpoints: ${CHECKPOINT_DIR}"
echo "resume: ${RESUME_PATH:-<none>}"
echo "log: ${TRAIN_LOG_FILE}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "========================================================================="
printf 'command:'; printf ' %q' "${CMD[@]}"; printf '\n'

if [[ -n "${CONDA_PREFIX:-}" && -e "${CONDA_PREFIX}/lib/libstdc++.so.6" ]]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
if enabled "${USE_WANDB}" && [[ "${WANDB_MODE}" == "online" ]] && enabled "${WANDB_PREFLIGHT}"; then
    check_wandb_connectivity
fi

# pipefail preserves the trainer's non-zero status while tee keeps a durable log.
"${CMD[@]}" 2>&1 | tee "${TRAIN_LOG_FILE}"

if [[ ! -s "${CHECKPOINT_DIR}/v3_action_encoder_only.pth" ]]; then
    echo "Training exited without v3_action_encoder_only.pth: ${CHECKPOINT_DIR}" >&2
    exit 3
fi
echo "V3 Stage-1 completed: ${CHECKPOINT_DIR}/v3_action_encoder_only.pth"
