#!/usr/bin/env bash
set -Eeuo pipefail

# Standalone V3 decoder launcher. Every invocation gets its own run directory;
# existing output/checkpoint directories are rejected unless explicitly allowed.
#
# Examples:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/one_click_train_v3_decoder.sh
#   STAGE1_CHECKPOINT=checkpoints/.../checkpoint_step_20000.pth bash scripts/one_click_train_v3_decoder.sh
#   START_TRAINING=0 bash scripts/one_click_train_v3_decoder.sh
#   RESUME_CHECKPOINT=checkpoints/.../checkpoint_step_25000.pth bash scripts/one_click_train_v3_decoder.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.75}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ -z "${CONFIG_PATH:-}" ]]; then
    if [[ -t 0 ]]; then
        echo "请选择 V3 decoder 训练配置:"
        echo "  1) baseline：融合最后 2 层（默认）"
        echo "  2) last3：融合最后 3 层"
        echo "  3) last1：仅使用最后 1 层"
        echo "  4) last4：融合最后 4 层"
        read -r -p "请输入选项 [1-4，默认 1]: " CONFIG_CHOICE
        case "${CONFIG_CHOICE:-1}" in
            1) CONFIG_PATH="configs/train/v3_stage1_action_decoder.yaml" ;;
            2) CONFIG_PATH="configs/train/v3_stage1_action_decoder_last3.yaml" ;;
            3) CONFIG_PATH="configs/train/v3_stage1_action_decoder_last1.yaml" ;;
            4) CONFIG_PATH="configs/train/v3_stage1_action_decoder_last4.yaml" ;;
            *) echo "无效选项: ${CONFIG_CHOICE}" >&2; exit 2 ;;
        esac
    else
        CONFIG_PATH="configs/train/v3_stage1_action_decoder.yaml"
        echo "标准输入不是终端；使用默认 decoder 配置: ${CONFIG_PATH}"
    fi
fi

CONFIG_STEM="$(basename "${CONFIG_PATH}" .yaml)"
USE_WANDB="${USE_WANDB:-1}"
WANDB_PROJECT="${WANDB_PROJECT:-dexterous-v3-decoder}"
WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-30}"
CURRENT_STEP="initialization"

enabled() { [[ "${1:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; }

on_error() {
    local status=$?
    echo "V3 decoder pipeline FAILED during: ${CURRENT_STEP}" >&2
    echo "exit=${status}, line=${BASH_LINENO[0]}, command=${BASH_COMMAND}" >&2
    exit "${status}"
}
trap on_error ERR
trap 'echo "V3 decoder pipeline interrupted during: ${CURRENT_STEP}" >&2; exit 130' INT TERM

[[ -f "${CONFIG_PATH}" ]] || { echo "Decoder config does not exist: ${CONFIG_PATH}" >&2; exit 2; }

readarray -t CONFIG_INFO < <("${PYTHON_BIN}" - "${CONFIG_PATH}" <<'PY'
import sys
from train.common.config_loader import load_config

cfg = load_config(sys.argv[1])
experiment = dict(cfg.get("experiment", {}))
if experiment.get("method") != "v3_action_representation" or experiment.get("stage") != "v3_decoder_train":
    raise ValueError("one_click_train_v3_decoder requires a V3 decoder config")
print(dict(cfg.get("training", {})).get("stage1_checkpoint") or "")
runtime = dict(cfg.get("runtime", {}))
print(runtime.get("output_dir") or "outputs/v3_action_decoder")
print(runtime.get("checkpoint_dir") or "checkpoints/v3_action_decoder")
print(runtime.get("log_dir") or "logs/v3_action_decoder")
PY
)
STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT:-${CONFIG_INFO[0]:-}}"
OUTPUT_ROOT="${CONFIG_INFO[1]:-outputs/v3_action_decoder}"
CHECKPOINT_ROOT="${CONFIG_INFO[2]:-checkpoints/v3_action_decoder}"
CONFIG_LOG_DIR="${CONFIG_INFO[3]:-logs/v3_action_decoder}"
RUN_TAG="${RUN_TAG:-${CONFIG_STEM}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${RUN_TAG}}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${CHECKPOINT_ROOT}/${RUN_TAG}}"
LOG_DIR="${LOG_DIR:-${CONFIG_LOG_DIR}}"
TRAIN_LOG_FILE="${TRAIN_LOG_FILE:-${LOG_DIR}/${RUN_TAG}.log}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-${RUN_TAG}}"
[[ -n "${STAGE1_CHECKPOINT}" ]] || { echo "No Stage-1 encoder checkpoint was configured" >&2; exit 2; }
[[ -f "${STAGE1_CHECKPOINT}" ]] || { echo "Stage-1 encoder checkpoint does not exist: ${STAGE1_CHECKPOINT}" >&2; exit 2; }

if ! enabled "${ALLOW_EXISTING_RUN_DIR:-0}"; then
    [[ ! -e "${OUTPUT_DIR}" ]] || { echo "Refusing to reuse output directory: ${OUTPUT_DIR}" >&2; exit 2; }
    [[ ! -e "${CHECKPOINT_DIR}" ]] || { echo "Refusing to reuse checkpoint directory: ${CHECKPOINT_DIR}" >&2; exit 2; }
fi
mkdir -p "${OUTPUT_DIR}" "${CHECKPOINT_DIR}" "${LOG_DIR}"

BASE_CMD=(
    "${PYTHON_BIN}" -u -m train.train
    --config "${CONFIG_PATH}"
    --stage1_checkpoint "${STAGE1_CHECKPOINT}"
    --output_dir "${OUTPUT_DIR}"
    --checkpoint_dir "${CHECKPOINT_DIR}"
    --log_dir "${LOG_DIR}"
)
if [[ -n "${NUM_WORKERS:-}" ]]; then
    BASE_CMD+=(--dataloader_num_workers "${NUM_WORKERS}")
fi

echo "========================================================================="
echo "DexterousMapping V3 decoder training"
echo "config: ${CONFIG_PATH}"
echo "encoder checkpoint: ${STAGE1_CHECKPOINT}"
echo "output: ${OUTPUT_DIR}"
echo "checkpoints: ${CHECKPOINT_DIR}"
echo "log: ${TRAIN_LOG_FILE}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "========================================================================="

if enabled "${RUN_DRY_RUN:-1}"; then
    CURRENT_STEP="model/config dry-run"
    DRY_RUN_CMD=("${BASE_CMD[@]}" --dry-run --no_wandb)
    printf 'dry-run command:'; printf ' %q' "${DRY_RUN_CMD[@]}"; printf '\n'
    "${DRY_RUN_CMD[@]}"
fi

if ! enabled "${START_TRAINING:-1}"; then
    echo "START_TRAINING=0; validation passed and formal training was not started."
    exit 0
fi

CURRENT_STEP="formal decoder training"
TRAIN_CMD=("${BASE_CMD[@]}")
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
    TRAIN_CMD+=(--resume "${RESUME_CHECKPOINT}")
fi
if enabled "${USE_WANDB}"; then
    TRAIN_CMD+=(
        --use_wandb
        --wandb_project "${WANDB_PROJECT}"
        --wandb_run_name "${WANDB_RUN_NAME}"
        --wandb_init_timeout "${WANDB_INIT_TIMEOUT}"
    )
else
    TRAIN_CMD+=(--no_wandb)
fi
if [[ -n "${EXTRA_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARGS_ARRAY=(${EXTRA_ARGS})
    TRAIN_CMD+=("${EXTRA_ARGS_ARRAY[@]}")
fi

printf 'train command:'; printf ' %q' "${TRAIN_CMD[@]}"; printf '\n'
"${TRAIN_CMD[@]}" 2>&1 | tee "${TRAIN_LOG_FILE}"

EXPORT_PATH="${CHECKPOINT_DIR}/v3_action_representation_with_decoder.pth"
[[ -s "${EXPORT_PATH}" ]] || { echo "Training exited without decoder export: ${EXPORT_PATH}" >&2; exit 3; }
CURRENT_STEP="completed"
echo "V3 decoder training completed: ${EXPORT_PATH}"
