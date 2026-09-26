#!/usr/bin/env bash
set -Eeuo pipefail

# V3 end-to-end launcher:
# config contract -> normalizers -> dense V-JEPA cache build -> strict identity
# verification -> every-source real-data smoke -> model dry-run -> Stage-1 train
# -> optional frozen-encoder decoder train.
#
# Examples:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/one_click_train_v3_encoder.sh
#   START_TRAINING=0 bash scripts/one_click_train_v3_encoder.sh
#   RUN_VJEPA_CACHE=0 START_TRAINING=0 bash scripts/one_click_train_v3_encoder.sh
#   RUN_DECODER_AFTER_STAGE1=1 bash scripts/one_click_train_v3_encoder.sh
#   CONFIG_PATH=configs/train/v3_stage1_action_representation.yaml bash scripts/one_click_train_v3_encoder.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.75}"
# Many loader processes are used for video decode. Keep native math libraries
# single-threaded per process to avoid workers multiplying into thousands of
# runnable threads and causing a second source of GPU starvation.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PRECOMPUTE_CONFIG="${VJEPA_PRECOMPUTE_CONFIG:-configs/vjepa_extraction/vjepa_v3_dense_4fps_f4.yaml}"
DEFAULT_CONFIG_PATH="configs/train/v3_stage1_action_representation_cached.yaml"
CURRENT_STEP="initialization"

on_error() {
    local status=$?
    echo "" >&2
    echo "V3 pipeline FAILED during: ${CURRENT_STEP}" >&2
    echo "exit=${status}, line=${BASH_LINENO[0]}, command=${BASH_COMMAND}" >&2
    echo "Training was not allowed to continue." >&2
    exit "${status}"
}
on_signal() {
    echo "V3 pipeline interrupted during: ${CURRENT_STEP}" >&2
    exit 130
}
trap on_error ERR
trap on_signal INT TERM

enabled() { [[ "${1:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; }

default_shard_build_workers() {
    local cpu_count
    cpu_count="$(nproc)"
    # Shard workers retain several GiB of dataset/cache state. Use one worker
    # per four logical CPUs and cap at 64 to preserve memory for page cache.
    if (( cpu_count < 16 )); then
        echo 4
    elif (( cpu_count / 4 < 64 )); then
        echo $((cpu_count / 4))
    else
        echo 64
    fi
}

marker_cmd() {
    local command="$1"
    local stage="$2"
    local -a args=(
        "${PYTHON_BIN}" -u scripts/v3_pipeline_marker.py "${command}"
        --stage "${stage}"
        --config "${CONFIG_PATH}"
        --marker-dir "${V3_COMPLETION_MARKER_DIR:-runtime/v3_pipeline_markers}"
    )
    if [[ "${FEATURE_SOURCE:-}" != "raw_video" && "${FEATURE_SOURCE:-}" != "action_only" ]]; then
        args+=(--precompute-config "${PRECOMPUTE_CONFIG}")
    fi
    "${args[@]}"
}

marker_current() {
    enabled "${USE_V3_COMPLETION_MARKERS:-1}" && marker_cmd check "$1"
}

mark_complete() {
    if enabled "${USE_V3_COMPLETION_MARKERS:-1}"; then
        marker_cmd write "$1"
    fi
}

run_step() {
    CURRENT_STEP="$1"
    shift
    echo "========================================================================="
    echo "${CURRENT_STEP}"
    echo "========================================================================="
    printf 'command:'; printf ' %q' "$@"; printf '\n'
    "$@"
}

run_vjepa_cache_with_oom_backoff() {
    local batch_size="${VJEPA_CACHE_BATCH_SIZE:-64}"
    local min_batch_size="${VJEPA_CACHE_MIN_BATCH_SIZE:-8}"
    local decode_batch_size="${VJEPA_CACHE_DECODE_BATCH_SIZE:-8}"
    local cache_workers="${VJEPA_CACHE_NUM_WORKERS:-32}"
    local min_cache_workers="${VJEPA_CACHE_MIN_NUM_WORKERS:-4}"
    local worker_start_method="${VJEPA_CACHE_WORKER_START_METHOD:-fork}"
    local prefetch_factor="${VJEPA_CACHE_PREFETCH_FACTOR:-4}"
    local writer_workers="${VJEPA_CACHE_WRITER_WORKERS:-16}"
    local max_pending_writes="${VJEPA_CACHE_MAX_PENDING_WRITES:-512}"
    if ! [[ "${batch_size}" =~ ^[1-9][0-9]*$ && "${min_batch_size}" =~ ^[1-9][0-9]*$ && "${decode_batch_size}" =~ ^[1-9][0-9]*$ && "${cache_workers}" =~ ^[1-9][0-9]*$ && "${min_cache_workers}" =~ ^[1-9][0-9]*$ ]]; then
        echo "VJEPA cache batch sizes must be positive integers" >&2
        return 2
    fi
    if (( min_batch_size > batch_size )); then
        echo "VJEPA_CACHE_MIN_BATCH_SIZE cannot exceed VJEPA_CACHE_BATCH_SIZE" >&2
        return 2
    fi
    if (( decode_batch_size > min_batch_size || min_batch_size % decode_batch_size != 0 )); then
        echo "VJEPA_CACHE_DECODE_BATCH_SIZE must divide VJEPA_CACHE_MIN_BATCH_SIZE" >&2
        return 2
    fi
    if (( min_cache_workers > cache_workers )); then
        echo "VJEPA_CACHE_MIN_NUM_WORKERS cannot exceed VJEPA_CACHE_NUM_WORKERS" >&2
        return 2
    fi

    log_matches() {
        local pattern="$1"
        local path="$2"
        if command -v rg >/dev/null 2>&1; then
            rg -qi "${pattern}" "${path}"
        else
            grep -Eqi "${pattern}" "${path}"
        fi
    }
    mkdir -p "${LOG_DIR}"
    while true; do
        local attempt_log="${LOG_DIR}/${RUN_TAG}_vjepa_cache_bs${batch_size}_nw${cache_workers}.log"
        local -a attempt_cmd=(
            "${CACHE_BASE_CMD[@]}"
            --resume-from-missing
            --batch-size "${batch_size}"
            --decode-batch-size "${decode_batch_size}"
            --num-workers "${cache_workers}"
            --prefetch-factor "${prefetch_factor}"
            --worker-start-method "${worker_start_method}"
            --writer-workers "${writer_workers}"
            --max-pending-writes "${max_pending_writes}"
        )
        CURRENT_STEP="[5/9] Dense V-JEPA cache (batch=${batch_size})"
        echo "========================================================================="
        echo "${CURRENT_STEP}"
        echo "decode_chunk=${decode_batch_size}, decode_workers=${cache_workers}, prefetch=${prefetch_factor}, "
        echo "writer_workers=${writer_workers}, max_pending_writes=${max_pending_writes}, log=${attempt_log}"
        echo "========================================================================="
        printf 'command:'; printf ' %q' "${attempt_cmd[@]}"; printf '\n'
        if "${attempt_cmd[@]}" 2>&1 | tee "${attempt_log}"; then
            echo "Dense cache precompute completed with batch_size=${batch_size}."
            return 0
        else
            local statuses=("${PIPESTATUS[@]}")
            local command_status="${statuses[0]}"
            if log_matches "CUDA out of memory|OutOfMemoryError|CUDA error: out of memory" "${attempt_log}" \
                && (( batch_size > min_batch_size )); then
                local next_batch=$((batch_size / 2))
                if (( next_batch < min_batch_size )); then
                    next_batch="${min_batch_size}"
                fi
                echo "CUDA OOM at batch_size=${batch_size}; retrying from missing cache entries with batch_size=${next_batch}." >&2
                batch_size="${next_batch}"
                continue
            fi
            if log_matches "DataLoader worker.*killed by signal: Killed|pt_data_worker.*[Kk]illed|Cannot allocate memory|Out of memory" "${attempt_log}" \
                && (( cache_workers > min_cache_workers )); then
                local next_workers=$((cache_workers / 2))
                if (( next_workers < min_cache_workers )); then
                    next_workers="${min_cache_workers}"
                fi
                echo "Host-memory/DataLoader OOM at workers=${cache_workers}; retrying from missing cache entries with workers=${next_workers}." >&2
                cache_workers="${next_workers}"
                continue
            fi
            echo "Dense cache precompute failed with exit=${command_status}; not an eligible OOM backoff." >&2
            return "${command_status}"
        fi
    done
}

if [[ -n "${CONFIG_PATH:-}" ]]; then
    CONFIG_SELECTION_SOURCE="CONFIG_PATH environment override"
elif [[ "${ASK_CONFIG:-1}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ && -t 0 && -t 1 ]]; then
    echo "Select V3 encoder training mode:"
    echo "  1) Dense V-JEPA cache (recommended)"
    echo "  2) HDD safetensors shards + calibrated dynamic batch"
    echo "  3) Raw video / online frozen V-JEPA"
    echo "  4) Ablation: SigLIP only"
    echo "  5) Ablation: SigLIP only (human + DexJoCo)"
    echo "  6) Ablation: iBOT only (action-only input)"
    echo "  7) Custom config path"
    read -r -p "choice [1]: " CONFIG_CHOICE
    case "${CONFIG_CHOICE:-1}" in
        1) CONFIG_PATH="configs/train/v3_stage1_action_representation_cached.yaml" ;;
        2) CONFIG_PATH="configs/train/v3_stage1_action_representation_sharded.yaml" ;;
        3) CONFIG_PATH="configs/train/v3_stage1_action_representation.yaml" ;;
        4) CONFIG_PATH="configs/train/v3_stage1_action_representation_siglip_only.yaml" ;;
        5) CONFIG_PATH="configs/train/v3_stage1_action_representation_siglip_only_all_human_dexjoco.yaml" ;;
        6) CONFIG_PATH="configs/train/v3_stage1_action_representation_ibot_only.yaml" ;;
        7)
            read -r -p "config path: " CONFIG_PATH
            [[ -n "${CONFIG_PATH}" ]] || { echo "Config path cannot be empty" >&2; exit 2; }
            ;;
        *) echo "Invalid choice: ${CONFIG_CHOICE}" >&2; exit 2 ;;
    esac
    CONFIG_SELECTION_SOURCE="interactive menu"
else
    CONFIG_PATH="${DEFAULT_CONFIG_PATH}"
    CONFIG_SELECTION_SOURCE="non-interactive default"
fi

[[ -f "${CONFIG_PATH}" ]] || { echo "Config does not exist: ${CONFIG_PATH}" >&2; exit 2; }
[[ -f "${PRECOMPUTE_CONFIG}" ]] || { echo "Precompute config does not exist: ${PRECOMPUTE_CONFIG}" >&2; exit 2; }

CONFIG_STEM="$(basename "${CONFIG_PATH}" .yaml)"
RUN_TAG="${RUN_TAG:-${CONFIG_STEM}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/${CONFIG_STEM}/${RUN_TAG}}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/${CONFIG_STEM}/${RUN_TAG}}"
LOG_DIR="${LOG_DIR:-logs/${CONFIG_STEM}}"
PREFLIGHT_SPLITS="${PREFLIGHT_SPLITS:-train val}"
read -r -a PREFLIGHT_SPLIT_ARGS <<< "${PREFLIGHT_SPLITS}"

if [[ -n "${CONDA_PREFIX:-}" && -e "${CONDA_PREFIX}/lib/libstdc++.so.6" ]]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

echo "========================================================================="
echo "DexterousMapping V3 encoder end-to-end pipeline"
echo "config: ${CONFIG_PATH} (${CONFIG_SELECTION_SOURCE})"
echo "precompute config: ${PRECOMPUTE_CONFIG}"
echo "run tag: ${RUN_TAG}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "========================================================================="

run_step "[1/9] Validate V3 model/data/cache contracts" \
    "${PYTHON_BIN}" -u scripts/validate_v3_pipeline.py \
    --config "${CONFIG_PATH}" --precompute-config "${PRECOMPUTE_CONFIG}"

FEATURE_SOURCE="$("${PYTHON_BIN}" scripts/validate_v3_pipeline.py \
    --config "${CONFIG_PATH}" --precompute-config "${PRECOMPUTE_CONFIG}" \
    --print-feature-source)"
readarray -t SHARDED_SETTINGS < <("${PYTHON_BIN}" -c '
from pathlib import Path
from train.common.config import load_config
cfg = load_config("'"${CONFIG_PATH}"'")
shard = dict(dict(cfg.get("data", {})).get("sharded_records", {}))
cal = dict(dict(cfg.get("training", {})).get("batch_size_calibration", {}))
root_value = shard.get("root")
root = Path(str(root_value)).expanduser() if root_value else None
if root is not None and not root.is_absolute(): root = (Path.cwd() / root).resolve()
cal_path = Path(str(cal.get("path", "runtime/v3_batch_calibration_80gb.json"))).expanduser()
if not cal_path.is_absolute(): cal_path = (Path.cwd() / cal_path).resolve()
print("1" if shard.get("enabled", False) else "0")
print(root or "")
print(cal_path)
print("1" if root is not None else "0")
')
SHARDED_ENABLED="${SHARDED_SETTINGS[0]:-0}"
SHARDED_ROOT="${SHARDED_SETTINGS[1]:-}"
BATCH_CALIBRATION_PATH="${BATCH_CALIBRATION_OUTPUT:-${SHARDED_SETTINGS[2]:-runtime/v3_batch_calibration_80gb.json}}"
SHARDED_MANAGED_ROOT="${SHARDED_SETTINGS[3]:-0}"

NORMALIZER_CHECK_CMD=(
    "${PYTHON_BIN}" -u scripts/prepare_v2_normalizers.py
    --config "${CONFIG_PATH}" --mode check --split "${NORMALIZER_SPLIT:-train}"
)
CURRENT_STEP="[2/9] Read-only check of every configured normalizer"
echo "========================================================================="
echo "${CURRENT_STEP}"
echo "========================================================================="
if "${NORMALIZER_CHECK_CMD[@]}"; then
    NORMALIZERS_READY=1
    echo "All normalizer files are already compatible; no update is needed."
else
    NORMALIZER_CHECK_RC=$?
    if [[ "${NORMALIZER_CHECK_RC}" -ne 3 ]]; then
        echo "Normalizer check failed unexpectedly with exit ${NORMALIZER_CHECK_RC}" >&2
        exit "${NORMALIZER_CHECK_RC}"
    fi
    NORMALIZERS_READY=0
    echo "Normalizer files are missing or incompatible."
fi

NORMALIZER_MODE="${NORMALIZER_MODE:-auto}"
if enabled "${RUN_NORMALIZER:-1}" && { [[ "${NORMALIZERS_READY}" -eq 0 ]] || [[ "${NORMALIZER_MODE}" == "force" ]]; }; then
    NORMALIZER_CMD=(
        "${PYTHON_BIN}" -u scripts/prepare_v2_normalizers.py
        --config "${CONFIG_PATH}"
        --mode "${NORMALIZER_MODE}"
        --split "${NORMALIZER_SPLIT:-train}"
    )
    if [[ -n "${NORMALIZER_MAX_SAMPLES:-}" ]]; then
        NORMALIZER_CMD+=(--max-samples "${NORMALIZER_MAX_SAMPLES}")
    fi
    run_step "[3/9] Generate/update only the required absolute-D324 normalizers" "${NORMALIZER_CMD[@]}"
elif [[ "${NORMALIZERS_READY}" -eq 0 ]]; then
    CURRENT_STEP="[3/9] Normalizer generation disabled"
    echo "RUN_NORMALIZER=0 but normalizer files are missing/incompatible; refusing to continue." >&2
    exit 3
else
    echo "[3/9] Existing normalizers are compatible; generation/update skipped."
fi

run_step "[4/9] Strictly re-verify every configured normalizer file" \
    "${PYTHON_BIN}" -u scripts/prepare_v2_normalizers.py \
    --config "${CONFIG_PATH}" --mode verify --split "${NORMALIZER_SPLIT:-train}"

if [[ "${FEATURE_SOURCE}" == "raw_video" || "${FEATURE_SOURCE}" == "action_only" ]]; then
    echo "[5/9] ${FEATURE_SOURCE} config: offline dense-cache generation is not applicable."
    echo "[6/9] ${FEATURE_SOURCE} config: offline dense-cache verification is not applicable."
else
    CACHE_BASE_CMD=(
        "${PYTHON_BIN}" -u scripts/precompute_vjepa_features.py
        --config "${PRECOMPUTE_CONFIG}"
        --source-config "${CONFIG_PATH}"
        --use-source-settings
    )
    if enabled "${RUN_VJEPA_CACHE:-1}"; then
        if marker_current cache; then
            echo "[5/9] Dense V-JEPA cache inputs unchanged; generation skipped by completion marker."
        else
            run_vjepa_cache_with_oom_backoff
            mark_complete cache
        fi
    else
        echo "[5/9] RUN_VJEPA_CACHE=0; cache generation skipped. Strict verification remains mandatory."
    fi

    # Converted tasks are folder-atomic. Sample a few deterministic windows
    # from every task/cache directory and still require exact config identity.
    VERIFY_CMD=(
        "${CACHE_BASE_CMD[@]}"
        --verify-only
        --verify-identities
        --verify-samples-per-task "${VJEPA_VERIFY_SAMPLES_PER_TASK:-3}"
        --verify-sample-seed "${VJEPA_VERIFY_SAMPLE_SEED:-42}"
    )
    if [[ -n "${VJEPA_VERIFY_WORKERS:-}" ]]; then
        VERIFY_CMD+=(--verify-workers "${VJEPA_VERIFY_WORKERS}")
    fi
    run_step "[6/9] Per-task sampled dense-cache identity verification" "${VERIFY_CMD[@]}"
fi

if enabled "${SHARDED_ENABLED}" && enabled "${SHARDED_MANAGED_ROOT}"; then
    if enabled "${RUN_SHARD_CONVERSION:-1}"; then
        for SHARD_SPLIT in "${PREFLIGHT_SPLIT_ARGS[@]}"; do
            SHARD_BUILD_CMD=(
                "${PYTHON_BIN}" -u scripts/build_v3_sharded_records.py
                --config "${CONFIG_PATH}"
                --output "${SHARDED_ROOT}/${SHARD_SPLIT}"
                --split "${SHARD_SPLIT}"
                --records-per-shard "${V3_RECORDS_PER_SHARD:-1024}"
                --load-batch-size "${V3_SHARD_BUILD_BATCH_SIZE:-8}"
                --num-workers "${V3_SHARD_BUILD_WORKERS:-$(default_shard_build_workers)}"
                --resume
            )
            if enabled "${V3_ARCHIVE_INCOMPATIBLE_SHARDS:-1}"; then
                SHARD_BUILD_CMD+=(--archive-incompatible)
            fi
            if [[ -n "${V3_SHARD_MAX_SAMPLES:-}" ]]; then
                SHARD_BUILD_CMD+=(--max-samples "${V3_SHARD_MAX_SAMPLES}")
            fi
            run_step "[6b/9] Build resumable ${SHARD_SPLIT} V3 record shards" "${SHARD_BUILD_CMD[@]}"
        done
    fi
    if enabled "${RUN_V3_SHARD_VERIFY:-1}"; then
        for SHARD_SPLIT in "${PREFLIGHT_SPLIT_ARGS[@]}"; do
            run_step "[6c/9] Verify ${SHARD_SPLIT} V3 record shards" \
                "${PYTHON_BIN}" -u scripts/build_v3_sharded_records.py \
                --config "${CONFIG_PATH}" --output "${SHARDED_ROOT}/${SHARD_SPLIT}" \
                --split "${SHARD_SPLIT}" --verify-only \
                --compare-source-samples "${V3_SHARD_COMPARE_SAMPLES:-10000}"
        done
    else
        echo "[6c/9] RUN_V3_SHARD_VERIFY=0; external shard verification skipped."
        echo "        The human launcher already verified the zero-copy subset index; real-data smoke remains mandatory."
    fi
fi
if enabled "${SHARDED_ENABLED}" && ! enabled "${SHARDED_MANAGED_ROOT}"; then
    echo "[6b/9] Multi-source external shards: conversion is not applicable."
    echo "[6c/9] Multi-source external shards: source validation is handled by the real-data smoke test."
fi

if marker_current smoke; then
    echo "[7/9] Data/config inputs unchanged; real-data smoke skipped by completion marker."
else
    run_step "[7/9] Smoke every real data source and V3 collator" \
        "${PYTHON_BIN}" -u scripts/preflight_v3_data.py \
        --config "${CONFIG_PATH}" \
        --splits "${PREFLIGHT_SPLIT_ARGS[@]}" \
        --batch-size "${PREFLIGHT_BATCH_SIZE:-1}" \
        --num-workers "${PREFLIGHT_NUM_WORKERS:-0}"
    mark_complete smoke
fi

if marker_current dry-run; then
    echo "[8/9] Model/config inputs unchanged; dry-run skipped by completion marker."
else
    run_step "[8/9] Build validated V3 model (dry-run)" \
        "${PYTHON_BIN}" -u -m train.train --config "${CONFIG_PATH}" --dry-run \
        --dataloader_num_workers "${PREFLIGHT_NUM_WORKERS:-0}"
    mark_complete dry-run
fi

if enabled "${SHARDED_ENABLED}" && enabled "${SHARDED_MANAGED_ROOT}" && enabled "${CALIBRATE_BATCH_SIZE:-1}"; then
    run_step "[8b/9] Calibrate the largest stable real microbatch" \
        "${PYTHON_BIN}" -u scripts/calibrate_v3_batch_size.py \
        --config "${CONFIG_PATH}" \
        --output "${BATCH_CALIBRATION_PATH}" \
        --min-batch-size "${V3_MIN_BATCH_SIZE:-1280}" \
        --max-batch-size "${V3_MAX_BATCH_SIZE:-1280}" \
        --batch-step "${V3_BATCH_STEP:-64}" \
        --steps "${V3_CALIBRATION_STEPS:-50}" \
        --num-workers "${V3_TRAIN_WORKERS:-16}"
fi
if enabled "${SHARDED_ENABLED}" && enabled "${SHARDED_MANAGED_ROOT}" && enabled "${RUN_V3_IO_GATE:-1}"; then
    CURRENT_STEP="[8c/9] Verify HDD sequential bandwidth exceeds calibrated demand"
    echo "========================================================================="
    echo "${CURRENT_STEP}"
    echo "========================================================================="
    set +e
    "${PYTHON_BIN}" -u scripts/benchmark_v3_sharded_io.py \
        --root "${SHARDED_ROOT}/train" \
        --calibration "${BATCH_CALIBRATION_PATH}" \
        --shards "${V3_IO_BENCHMARK_SHARDS:-4}" \
        --safety-factor "${V3_IO_SAFETY_FACTOR:-1.5}" \
        --output "${OUTPUT_DIR}/v3_io_capacity.json"
    IO_GATE_STATUS=$?
    set -e
    if (( IO_GATE_STATUS == 4 )); then
        export V3_SHARD_STAGING_DIR="${V3_NVME_STAGING_DIR:-/path/to/workspace/v3_stage1_staging_cache}"
        export V3_SHARD_STAGING_CAPACITY_GIB="${V3_NVME_STAGING_CAPACITY_GIB:-384}"
        echo "[v3-io] HDD margin is insufficient; enabling ${V3_SHARD_STAGING_CAPACITY_GIB}GiB NVMe ring cache at ${V3_SHARD_STAGING_DIR}"
    elif (( IO_GATE_STATUS != 0 )); then
        echo "V3 I/O capacity benchmark failed with exit=${IO_GATE_STATUS}" >&2
        exit "${IO_GATE_STATUS}"
    fi
fi

if enabled "${START_TRAINING:-1}"; then
    CURRENT_STEP="[9/9] V3 Stage-1 formal training"
    CONFIG_PATH="${CONFIG_PATH}" RUN_TAG="${RUN_TAG}" OUTPUT_DIR="${OUTPUT_DIR}" \
        CHECKPOINT_DIR="${CHECKPOINT_DIR}" LOG_DIR="${LOG_DIR}" \
        PYTHON_BIN="${PYTHON_BIN}" USE_WANDB="${USE_WANDB:-1}" \
        bash scripts/run_train_v3_stage1.sh
else
    echo "[9/9] START_TRAINING=0; all preparation and safety checks passed."
    exit 0
fi

ENCODER_EXPORT="${CHECKPOINT_DIR}/v3_action_encoder_only.pth"
[[ -s "${ENCODER_EXPORT}" ]] || { echo "Missing Stage-1 encoder export: ${ENCODER_EXPORT}" >&2; exit 3; }

if enabled "${RUN_DECODER_AFTER_STAGE1:-0}"; then
    CURRENT_STEP="Optional decoder-only training"
    DECODER_CONFIG="${DECODER_CONFIG_PATH:-configs/train/v3_stage1_action_decoder.yaml}"
    DECODER_OUTPUT_DIR="${DECODER_OUTPUT_DIR:-outputs/v3_action_decoder/${RUN_TAG}}"
    DECODER_CHECKPOINT_DIR="${DECODER_CHECKPOINT_DIR:-checkpoints/v3_action_decoder/${RUN_TAG}}"
    mkdir -p "${DECODER_OUTPUT_DIR}" "${DECODER_CHECKPOINT_DIR}" "${LOG_DIR}"
    DECODER_CMD=(
        "${PYTHON_BIN}" -u -m train.train
        --config "${DECODER_CONFIG}"
        --stage1_checkpoint "${ENCODER_EXPORT}"
        --output_dir "${DECODER_OUTPUT_DIR}"
        --checkpoint_dir "${DECODER_CHECKPOINT_DIR}"
        --log_dir "${LOG_DIR}"
    )
    if [[ -n "${NUM_WORKERS:-}" ]]; then
        DECODER_CMD+=(--dataloader_num_workers "${NUM_WORKERS}")
    fi
    run_step "Optional: train decoder with frozen V3 action encoder" "${DECODER_CMD[@]}"
    [[ -s "${DECODER_CHECKPOINT_DIR}/v3_action_representation_with_decoder.pth" ]] || {
        echo "Decoder training exited without the compact encoder+decoder export" >&2
        exit 3
    }
fi

CURRENT_STEP="completed"
echo "========================================================================="
echo "V3 pipeline completed successfully"
echo "encoder export: ${ENCODER_EXPORT}"
if enabled "${RUN_DECODER_AFTER_STAGE1:-0}"; then
    echo "encoder+decoder export: ${DECODER_CHECKPOINT_DIR}/v3_action_representation_with_decoder.pth"
fi
echo "========================================================================="
