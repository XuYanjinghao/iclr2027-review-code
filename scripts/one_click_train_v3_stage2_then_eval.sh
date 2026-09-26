#!/usr/bin/env bash
set -Eeuo pipefail

# Train V3 Stage-2 through its verified one-click pipeline, then evaluate only
# the exact 120K checkpoint with a checkpoint-specific verified batch config.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-configs/train/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached.yaml}"
CONFIG_STEM="$(basename "${CONFIG_PATH}" .yaml)"
RUN_TAG="${RUN_TAG:-${CONFIG_STEM}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/${CONFIG_STEM}/${RUN_TAG}}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/${CONFIG_STEM}/${RUN_TAG}}"
LOG_DIR="${LOG_DIR:-logs/${CONFIG_STEM}}"
EVAL_AT_STEP="${EVAL_AT_STEP:-120000}"
EVAL_TEMPLATE_PATH="${EVAL_TEMPLATE_PATH:-dex_runtime/linux_loacl/batch_eval_config_formal.yaml}"
EVAL_GPU_IDS="${EVAL_GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0}}"
EVAL_CONFIG_PATH="${EVAL_CONFIG_PATH:-runtime/post_train_eval/${RUN_TAG}_step${EVAL_AT_STEP}.yaml}"
EVAL_BATCH_NAME="${EVAL_BATCH_NAME:-${RUN_TAG}_step${EVAL_AT_STEP}}"
CURRENT_STEP="initialization"

on_error() {
  local status=$?
  echo "V3 Stage-2 train+eval pipeline FAILED during: ${CURRENT_STEP} (exit=${status})" >&2
  exit "${status}"
}
trap on_error ERR
trap 'echo "V3 Stage-2 train+eval pipeline interrupted during: ${CURRENT_STEP}" >&2; exit 130' INT TERM

export CONFIG_PATH RUN_TAG OUTPUT_DIR CHECKPOINT_DIR LOG_DIR

if [[ -n "${WAIT_FOR_TRAIN_TMUX:-}" ]]; then
  CURRENT_STEP="waiting for existing training tmux ${WAIT_FOR_TRAIN_TMUX}"
  echo "[post-train-eval] waiting for tmux session: ${WAIT_FOR_TRAIN_TMUX}"
  while true; do
    pane_dead="$(tmux display-message -pt "${WAIT_FOR_TRAIN_TMUX}:0" '#{pane_dead}')"
    [[ "${pane_dead}" == "1" ]] && break
    sleep "${WAIT_POLL_SECONDS:-60}"
  done
  pane_status="$(tmux display-message -pt "${WAIT_FOR_TRAIN_TMUX}:0" '#{pane_dead_status}')"
  [[ "${pane_status}" == "0" ]] || {
    echo "Training tmux exited unsuccessfully: status=${pane_status}" >&2
    exit 1
  }
else
  CURRENT_STEP="verified V3 Stage-2 training"
  bash scripts/one_click_train_v3_stage2.sh
fi

CHECKPOINT_PATH="${EVAL_CHECKPOINT_PATH:-${CHECKPOINT_DIR}/checkpoint_step_${EVAL_AT_STEP}.pth}"
CURRENT_STEP="validating the completed ${EVAL_AT_STEP}-step checkpoint"
[[ -s "${CHECKPOINT_PATH}" ]] || {
  echo "Completed checkpoint does not exist: ${CHECKPOINT_PATH}" >&2
  exit 2
}

prepare_args=(
  --checkpoint "${CHECKPOINT_PATH}"
  --template "${EVAL_TEMPLATE_PATH}"
  --output "${EVAL_CONFIG_PATH}"
  --gpu-ids "${EVAL_GPU_IDS}"
  --expected-step "${EVAL_AT_STEP}"
  --batch-name "${EVAL_BATCH_NAME}"
)
if [[ -n "${EVAL_POLICY_CONFIG:-}" ]]; then
  prepare_args+=(--policy-config "${EVAL_POLICY_CONFIG}")
fi
if [[ -n "${EVAL_MAX_PARALLEL_EVALUATIONS:-}" ]]; then
  prepare_args+=(--max-parallel-evaluations "${EVAL_MAX_PARALLEL_EVALUATIONS}")
fi

CURRENT_STEP="building checkpoint-specific verified evaluation config"
"${PYTHON_BIN}" -u -m dex_runtime.linux_loacl.prepare_post_train_eval "${prepare_args[@]}"

CURRENT_STEP="verified DexJoCo simulation evaluation"
# Evaluation config uses physical GPU IDs. Remove the training visibility mask
# so the evaluator does not reinterpret those IDs in a remapped CUDA namespace.
env -u CUDA_VISIBLE_DEVICES bash dex_runtime/linux_loacl/run_batch_eval_verified.sh \
  --config "${EVAL_CONFIG_PATH}"

CURRENT_STEP="completed"
echo "V3 Stage-2 training and verified evaluation completed successfully."

