#!/usr/bin/env bash
set -Eeuo pipefail

# V3 Stage-2 training pipeline:
# config/normalizer checks -> latent statistics -> optional dense V-JEPA cache
# build/verification -> real-data smoke -> model dry-run -> training.
#
# Examples:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/one_click_train_v3_stage2.sh
#   ASK_CONFIG=0 START_TRAINING=0 bash scripts/one_click_train_v3_stage2.sh
#   CONFIG_PATH=configs/train/v3_stage2_latent_flow_repa_cached_pick_bucket.yaml bash scripts/one_click_train_v3_stage2.sh
#   CONFIG_PATH=configs/train/v3_stage2_latent_flow_repa_randobj_decode_loss.yaml bash scripts/one_click_train_v3_stage2.sh
#   CONFIG_PATH=configs/train/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached.yaml bash scripts/one_click_train_v3_stage2.sh
#   CONFIG_PATH=configs/train/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached_no_latent_normalization.yaml bash scripts/one_click_train_v3_stage2.sh
#   RUN_VJEPA_CACHE=0 START_TRAINING=0 bash scripts/one_click_train_v3_stage2.sh
#   USE_WANDB=1 bash scripts/one_click_train_v3_stage2.sh  # explicitly enable W&B

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:256}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

PYTHON_BIN="${PYTHON_BIN:-python}"
USE_WANDB="${USE_WANDB:-0}"
DEFAULT_CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached.yaml"
PRECOMPUTE_CONFIG="${VJEPA_PRECOMPUTE_CONFIG:-configs/vjepa_extraction/vjepa_v3_dense_4fps_f4.yaml}"
CURRENT_STEP="initialization"

enabled() { [[ "${1:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; }

on_error() {
    local status=$?
    echo "" >&2
    echo "V3 Stage-2 pipeline FAILED during: ${CURRENT_STEP}" >&2
    echo "exit=${status}, line=${BASH_LINENO[0]}, command=${BASH_COMMAND}" >&2
    echo "Formal training was not started/continued." >&2
    exit "${status}"
}
trap on_error ERR
trap 'echo "V3 Stage-2 pipeline interrupted during: ${CURRENT_STEP}" >&2; exit 130' INT TERM

run_step() {
    CURRENT_STEP="$1"
    shift
    echo "========================================================================="
    echo "${CURRENT_STEP}"
    echo "========================================================================="
    printf 'command:'; printf ' %q' "$@"; printf '\n'
    "$@"
}

if [[ -n "${CONFIG_PATH:-}" ]]; then
    CONFIG_SELECTION_SOURCE="CONFIG_PATH environment override"
elif [[ "${ASK_CONFIG:-1}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ && -t 0 && -t 1 ]]; then
    echo "Select V3 Stage-2 training config:"
    echo "  1) All configured tasks (dense cache)"
    echo "  2) pick_bucket only (dense cache)"
    echo "  3) pick_bucket + decoded action loss (INT8 shards)"
    echo "  4) All rand_obj tasks + decoded action loss (online V-JEPA)"
    echo "  5) All rand_obj tasks + decoded action loss (INT8 shards)"
    echo "  6) bimanual_assembly + decoded action loss (INT8 shards)"
    echo "  7) bimanual_hanoi + decoded action loss (INT8 shards)"
    echo "  8) bimanual_microwave_cook + decoded action loss (INT8 shards)"
    echo "  9) bimanual_photograph + decoded action loss (INT8 shards)"
    echo " 10) bimanual_unlock_ipad + decoded action loss (INT8 shards)"
    echo " 11) click_mouse + decoded action loss (INT8 shards)"
    echo " 12) fold_glasses + decoded action loss (INT8 shards)"
    echo " 13) hammer_nail + decoded action loss (INT8 shards)"
    echo " 14) pinch_tongs + decoded action loss (INT8 shards)"
    echo " 15) water_plant + decoded action loss (INT8 shards)"
    echo " 16) bimanual_microwave_cook K=1 last-layer ablation (auto-prepare codec/stats)"
    echo " 17) All rand_obj tasks K=1 last-layer ablation (INT8 shards)"
    echo " 18) All rand_obj tasks raw Stage-1 latent ablation (no normalize/denormalize)"
    echo " 19) Custom config path"
    read -r -p "choice [1]: " CONFIG_CHOICE
    case "${CONFIG_CHOICE:-1}" in
        1) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached.yaml" ;;
        2) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_pick_bucket.yaml" ;;
        3) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_pick_bucket_decode_loss.yaml" ;;
        4) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_randobj_decode_loss.yaml" ;;
        5) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached.yaml" ;;
        6) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_bimanual_assembly_decode_loss.yaml" ;;
        7) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_bimanual_hanoi_decode_loss.yaml" ;;
        8) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_bimanual_microwave_cook_decode_loss.yaml" ;;
        9) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_bimanual_photograph_decode_loss.yaml" ;;
        10) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_bimanual_unlock_ipad_decode_loss.yaml" ;;
        11) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_click_mouse_decode_loss.yaml" ;;
        12) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_fold_glasses_decode_loss.yaml" ;;
        13) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_hammer_nail_decode_loss.yaml" ;;
        14) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_pinch_tongs_decode_loss.yaml" ;;
        15) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_water_plant_decode_loss.yaml" ;;
        16) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_bimanual_microwave_cook_last1_decode_loss.yaml" ;;
        17) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_randobj_last1_decode_loss_int8_cached.yaml" ;;
        18) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached_no_latent_normalization.yaml" ;;
        19)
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

CONFIG_STEM="$(basename "${CONFIG_PATH}" .yaml)"
RUN_TAG="${RUN_TAG:-${CONFIG_STEM}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/${CONFIG_STEM}/${RUN_TAG}}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/${CONFIG_STEM}/${RUN_TAG}}"
LOG_DIR="${LOG_DIR:-logs/${CONFIG_STEM}}"
# V3 Stage-2 base intentionally uses val_ratio=0.0, so the default pipeline
# must not try to build/preflight an empty validation split. Experiments that
# explicitly enable validation can still opt in with CACHE_SPLITS/PREFLIGHT_SPLITS.
CACHE_SPLITS_TEXT="${CACHE_SPLITS:-train}"
PREFLIGHT_SPLITS_TEXT="${PREFLIGHT_SPLITS:-train}"
read -r -a CACHE_SPLIT_ARGS <<< "${CACHE_SPLITS_TEXT}"
read -r -a PREFLIGHT_SPLIT_ARGS <<< "${PREFLIGHT_SPLITS_TEXT}"
mkdir -p "${OUTPUT_DIR}" "${CHECKPOINT_DIR}" "${LOG_DIR}"

if [[ -n "${CONDA_PREFIX:-}" && -e "${CONDA_PREFIX}/lib/libstdc++.so.6" ]]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

readarray -t CONFIG_INFO < <("${PYTHON_BIN}" -c '
import sys
from pathlib import Path
from train.common.config import load_config, validate_experiment_config
cfg = load_config(sys.argv[1])
validate_experiment_config(cfg)
exp = cfg.get("experiment", {})
visual = cfg.get("model", {}).get("actor_visual", {})
cache = cfg.get("data", {}).get("visual_feature_cache", {})
shards = cfg.get("data", {}).get("stage2_visual_shards", {})
codec = cfg.get("model", {}).get("latent_codec", {})
bootstrap = cfg.get("runtime", {}).get("codec_bootstrap", {})
if exp.get("method") != "v3_action_representation" or exp.get("stage") != "v3_stage2_latent_flow":
    raise ValueError("one_click_train_v3_stage2 requires a V3 Stage-2 config")
feature_source = str(visual.get("feature_source", ""))
cache_enabled = bool(cache.get("enabled", False))
shards_enabled = bool(shards.get("enabled", False))
if shards_enabled:
    if feature_source != "dense_cache" or cache_enabled or cfg.get("data", {}).get("load_visual", True):
        raise ValueError(
            "V3 Stage-2 INT8 shards require feature_source=dense_cache, "
            "visual_feature_cache.enabled=false, and data.load_visual=false"
        )
    if not shards.get("root") or not shards.get("expected_cache_identity"):
        raise ValueError("V3 Stage-2 INT8 shards require root and expected_cache_identity")
    shard_root = Path(str(shards["root"])).expanduser()
    if not shard_root.is_absolute():
        shard_root = (Path.cwd() / shard_root).resolve()
    manifest_path = shard_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"V3 Stage-2 INT8 shard manifest is missing: {manifest_path}")
    input_mode = "int8_shards"
elif feature_source in {"precomputed", "dense_cache"} and cache_enabled:
    input_mode = "dense_cache"
    if str(cache.get("format", "")).lower() != "dense" or str(cache.get("granularity", "")).lower() != "window":
        raise ValueError("V3 Stage-2 cached input requires dense window-level V-JEPA cache")
elif feature_source == "raw_video" and not cache_enabled:
    input_mode = "raw_video"
else:
    raise ValueError(
        "V3 Stage-2 requires either raw_video with cache disabled or dense-cache input"
    )
tasks = []
for entry in cfg.get("data", {}).get("dataset_paths", []):
    if isinstance(entry, dict): tasks.extend(str(x) for x in entry.get("task_filter", []))
print(cfg["model"]["latent_codec"]["statistics_path"])
print(",".join(tasks) if tasks else "<all configured tasks>")
print(str(shard_root) if shards_enabled else cache.get("cache_dir", "<online raw video>"))
print(input_mode)
print(codec["encoder_checkpoint"])
print(codec["decoder_checkpoint"])
print("1" if bootstrap.get("enabled", False) else "0")
print(bootstrap.get("source_codec_checkpoint", ""))
print(bootstrap.get("decoder_training_config", ""))
' "${CONFIG_PATH}")
LATENT_STATS_PATH="${LATENT_STATS_PATH:-${CONFIG_INFO[0]}}"
SELECTED_TASKS="${CONFIG_INFO[1]:-<all configured tasks>}"
CACHE_DIR_DISPLAY="${CONFIG_INFO[2]:-<unset>}"
INPUT_MODE="${CONFIG_INFO[3]}"
CODEC_ENCODER_PATH="${CONFIG_INFO[4]}"
CODEC_DECODER_PATH="${CONFIG_INFO[5]}"
CODEC_BOOTSTRAP_ENABLED="${CONFIG_INFO[6]:-0}"
CODEC_BOOTSTRAP_SOURCE="${CONFIG_INFO[7]:-}"
CODEC_BOOTSTRAP_DECODER_CONFIG="${CONFIG_INFO[8]:-}"

if [[ "${INPUT_MODE}" == "dense_cache" ]]; then
    [[ -f "${PRECOMPUTE_CONFIG}" ]] || { echo "Precompute config does not exist: ${PRECOMPUTE_CONFIG}" >&2; exit 2; }
fi

echo "========================================================================="
echo "DexterousMapping V3 Stage-2 training pipeline"
echo "config: ${CONFIG_PATH} (${CONFIG_SELECTION_SOURCE})"
echo "tasks: ${SELECTED_TASKS}"
echo "visual input: ${INPUT_MODE}"
echo "cache root: ${CACHE_DIR_DISPLAY}"
echo "latent stats: ${LATENT_STATS_PATH}"
echo "action codec: ${CODEC_ENCODER_PATH}"
echo "run tag: ${RUN_TAG}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "========================================================================="

NORMALIZER_CHECK_CMD=(
    "${PYTHON_BIN}" -u scripts/prepare_v2_normalizers.py
    --config "${CONFIG_PATH}" --mode check --split "${NORMALIZER_SPLIT:-train}"
)
CURRENT_STEP="[1/7] Read-only check of checkpoint-bound action and task state normalizers"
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
    run_step "[1/7] Generate/update required task-aligned normalizers" "${NORMALIZER_CMD[@]}"
elif [[ "${NORMALIZERS_READY}" -eq 0 ]]; then
    CURRENT_STEP="[1/7] Normalizer generation disabled"
    echo "RUN_NORMALIZER=0 but normalizer files are missing/incompatible; refusing to continue." >&2
    exit 3
else
    echo "[1/7] Existing normalizers are compatible; generation/update skipped."
fi

run_step "[1/7] Strictly re-verify every configured normalizer file" \
    "${PYTHON_BIN}" -u scripts/prepare_v2_normalizers.py \
    --config "${CONFIG_PATH}" --mode verify --split "${NORMALIZER_SPLIT:-train}"

if [[ ! -s "${CODEC_ENCODER_PATH}" || ! -s "${CODEC_DECODER_PATH}" ]]; then
    if enabled "${CODEC_BOOTSTRAP_ENABLED}" && enabled "${RUN_CODEC_BOOTSTRAP:-1}"; then
        [[ -s "${CODEC_BOOTSTRAP_SOURCE}" ]] || {
            echo "Codec bootstrap source is missing: ${CODEC_BOOTSTRAP_SOURCE}" >&2
            exit 2
        }
        [[ -f "${CODEC_BOOTSTRAP_DECODER_CONFIG}" ]] || {
            echo "Codec bootstrap decoder config is missing: ${CODEC_BOOTSTRAP_DECODER_CONFIG}" >&2
            exit 2
        }
        if [[ "${CODEC_ENCODER_PATH}" != "${CODEC_DECODER_PATH}" ]]; then
            echo "Automatic codec bootstrap requires one paired encoder+decoder export path." >&2
            exit 2
        fi
        CODEC_DIR="$(dirname "${CODEC_ENCODER_PATH}")"
        CODEC_BOOTSTRAP_WORK_DIR="${CODEC_BOOTSTRAP_WORK_DIR:-runtime/v3_codec_bootstrap/${CONFIG_STEM}}"
        CODEC_ENCODER_EXPORT="${CODEC_BOOTSTRAP_WORK_DIR}/v3_action_encoder_only.pth"
        CODEC_OUTPUT_DIR="${CODEC_BOOTSTRAP_OUTPUT_DIR:-outputs/v3_action_decoder_last1}"
        CODEC_LOG_DIR="${CODEC_BOOTSTRAP_LOG_DIR:-logs/v3_action_decoder_last1}"
        mkdir -p "${CODEC_DIR}" "${CODEC_BOOTSTRAP_WORK_DIR}" "${CODEC_OUTPUT_DIR}" "${CODEC_LOG_DIR}"

        run_step "[2a/7] Derive frozen K=1 encoder export from existing action tower" \
            "${PYTHON_BIN}" -u scripts/prepare_v3_last1_encoder_export.py \
            --config "${CONFIG_PATH}" \
            --source-codec "${CODEC_BOOTSTRAP_SOURCE}" \
            --output "${CODEC_ENCODER_EXPORT}"

        CODEC_DECODER_CMD=(
            "${PYTHON_BIN}" -u -m train.train
            --config "${CODEC_BOOTSTRAP_DECODER_CONFIG}"
            --stage1_checkpoint "${CODEC_ENCODER_EXPORT}"
            --output_dir "${CODEC_OUTPUT_DIR}"
            --checkpoint_dir "${CODEC_DIR}"
            --log_dir "${CODEC_LOG_DIR}"
            --dataloader_num_workers "${CODEC_DECODER_NUM_WORKERS:-32}"
        )
        if enabled "${USE_WANDB}"; then
            CODEC_DECODER_CMD+=(
                --use_wandb
                --wandb_project "${CODEC_WANDB_PROJECT:-dexterous-v3-action-decoder-ablation}"
                --wandb_run_name "${CODEC_WANDB_RUN_NAME:-v3_action_decoder_last1_${RUN_TAG}}"
                --wandb_init_timeout "${WANDB_INIT_TIMEOUT:-30}"
            )
        fi
        run_step "[2b/7] Train missing decoder for the K=1 latent space" \
            "${CODEC_DECODER_CMD[@]}"
    else
        echo "Missing action codec and automatic bootstrap is disabled:" >&2
        echo "  encoder: ${CODEC_ENCODER_PATH}" >&2
        echo "  decoder: ${CODEC_DECODER_PATH}" >&2
        exit 2
    fi
else
    echo "[2a/7] Reusing existing paired action codec: ${CODEC_ENCODER_PATH}"
fi
[[ -s "${CODEC_ENCODER_PATH}" && -s "${CODEC_DECODER_PATH}" ]] || {
    echo "Paired action codec was not created at ${CODEC_ENCODER_PATH}" >&2
    exit 2
}

LATENT_STATS_READY=0
if [[ -s "${LATENT_STATS_PATH}" ]]; then
    CURRENT_STEP="[2c/7] Check V3 action-latent statistics identity"
    if "${PYTHON_BIN}" -u scripts/compute_v3_action_latent_stats.py \
        --config "${CONFIG_PATH}" --output "${LATENT_STATS_PATH}" --check-only; then
        LATENT_STATS_READY=1
    else
        LATENT_STATS_CHECK_RC=$?
        if [[ "${LATENT_STATS_CHECK_RC}" -ne 3 ]]; then
            exit "${LATENT_STATS_CHECK_RC}"
        fi
        echo "Existing latent statistics are stale or incompatible: ${LATENT_STATS_PATH}"
    fi
fi
if [[ "${LATENT_STATS_READY}" -eq 0 ]]; then
    LATENT_STATS_PATH="$("${PYTHON_BIN}" -u scripts/compute_v3_action_latent_stats.py \
        --config "${CONFIG_PATH}" --output "${LATENT_STATS_PATH}" \
        --versioned-output --print-output-path)"
    echo "Using encoder-specific latent statistics path: ${LATENT_STATS_PATH}"
    if [[ -s "${LATENT_STATS_PATH}" ]] && \
       "${PYTHON_BIN}" -u scripts/compute_v3_action_latent_stats.py \
           --config "${CONFIG_PATH}" --output "${LATENT_STATS_PATH}" \
           --check-only; then
        LATENT_STATS_READY=1
    fi
fi
if [[ "${LATENT_STATS_READY}" -eq 0 ]]; then
    if enabled "${RUN_LATENT_STATS:-1}"; then
        LATENT_STATS_CMD=(
            "${PYTHON_BIN}" -u scripts/compute_v3_action_latent_stats.py
            --config "${CONFIG_PATH}"
            --output "${LATENT_STATS_PATH}"
            --device "${LATENT_STATS_DEVICE:-cuda}"
            --num-workers "${LATENT_STATS_WORKERS:-8}"
            --batch-size "${LATENT_STATS_BATCH_SIZE:-512}"
        )
        if [[ -n "${LATENT_STATS_MAX_SAMPLES:-}" ]]; then
            LATENT_STATS_CMD+=(--max-samples "${LATENT_STATS_MAX_SAMPLES}")
        fi
        run_step "[2c/7] Compute missing or stale V3 action-latent statistics" "${LATENT_STATS_CMD[@]}"
    else
        echo "Missing or stale latent statistics and RUN_LATENT_STATS=0: ${LATENT_STATS_PATH}" >&2
        exit 2
    fi
else
    echo "[2c/7] Reusing compatible latent statistics: ${LATENT_STATS_PATH}"
fi
run_step "[2c/7] Strictly verify V3 action-latent statistics identity" \
    "${PYTHON_BIN}" -u scripts/compute_v3_action_latent_stats.py \
    --config "${CONFIG_PATH}" --output "${LATENT_STATS_PATH}" --check-only

if [[ "${INPUT_MODE}" == "dense_cache" ]]; then
    CACHE_BASE_CMD=(
        "${PYTHON_BIN}" -u scripts/precompute_vjepa_features.py
        --config "${PRECOMPUTE_CONFIG}"
        --source-config "${CONFIG_PATH}"
        --use-source-settings
        --splits "${CACHE_SPLIT_ARGS[@]}"
    )
fi

if [[ "${INPUT_MODE}" == "raw_video" ]]; then
    echo "[3/7] Online raw-video mode; dense V-JEPA cache generation skipped."
elif [[ "${INPUT_MODE}" == "int8_shards" ]]; then
    echo "[3/7] Reusing existing INT8 visual shards; feature extraction skipped."
elif enabled "${RUN_VJEPA_CACHE:-1}"; then
    batch_size="${VJEPA_CACHE_BATCH_SIZE:-256}"
    min_batch_size="${VJEPA_CACHE_MIN_BATCH_SIZE:-8}"
    decode_batch_size="${VJEPA_CACHE_DECODE_BATCH_SIZE:-8}"
    cache_workers="${VJEPA_CACHE_NUM_WORKERS:-32}"
    min_cache_workers="${VJEPA_CACHE_MIN_NUM_WORKERS:-4}"
    [[ "${batch_size}" =~ ^[1-9][0-9]*$ && "${min_batch_size}" =~ ^[1-9][0-9]*$ && "${decode_batch_size}" =~ ^[1-9][0-9]*$ && "${cache_workers}" =~ ^[1-9][0-9]*$ && "${min_cache_workers}" =~ ^[1-9][0-9]*$ ]] || {
        echo "VJEPA cache batch sizes and worker counts must be positive integers" >&2; exit 2;
    }
    (( min_batch_size <= batch_size && min_cache_workers <= cache_workers && decode_batch_size <= min_batch_size && batch_size % decode_batch_size == 0 && min_batch_size % decode_batch_size == 0 )) || {
        echo "Require decode batch to divide cache/minimum batches and minimums not to exceed starts" >&2; exit 2;
    }
    while true; do
        attempt_log="${LOG_DIR}/${RUN_TAG}_vjepa_cache_bs${batch_size}_nw${cache_workers}.log"
        CACHE_CMD=(
            "${CACHE_BASE_CMD[@]}" --resume-from-missing
            --batch-size "${batch_size}"
            --decode-batch-size "${decode_batch_size}"
            --num-workers "${cache_workers}"
            --prefetch-factor "${VJEPA_CACHE_PREFETCH_FACTOR:-4}"
            --worker-start-method "${VJEPA_CACHE_WORKER_START_METHOD:-fork}"
            --writer-workers "${VJEPA_CACHE_WRITER_WORKERS:-16}"
            --max-pending-writes "${VJEPA_CACHE_MAX_PENDING_WRITES:-512}"
        )
        CURRENT_STEP="[3/7] Build missing dense V-JEPA cache (batch=${batch_size}, workers=${cache_workers})"
        echo "========================================================================="
        echo "${CURRENT_STEP}"
        echo "log: ${attempt_log}"
        echo "========================================================================="
        if "${CACHE_CMD[@]}" 2>&1 | tee "${attempt_log}"; then
            break
        else
            statuses=("${PIPESTATUS[@]}")
            command_status="${statuses[0]}"
            if { rg -qi "CUDA out of memory|OutOfMemoryError|CUDA error: out of memory" "${attempt_log}" 2>/dev/null || grep -Eqi "CUDA out of memory|OutOfMemoryError|CUDA error: out of memory" "${attempt_log}"; } && (( batch_size > min_batch_size )); then
                batch_size=$(((batch_size / 2 / decode_batch_size) * decode_batch_size))
                (( batch_size < min_batch_size )) && batch_size="${min_batch_size}"
                echo "CUDA OOM; resuming missing entries with batch_size=${batch_size}." >&2
                continue
            fi
            if { rg -qi "DataLoader worker.*killed|Cannot allocate memory|Out of memory" "${attempt_log}" 2>/dev/null || grep -Eqi "DataLoader worker.*killed|Cannot allocate memory|Out of memory" "${attempt_log}"; } && (( cache_workers > min_cache_workers )); then
                cache_workers=$((cache_workers / 2))
                (( cache_workers < min_cache_workers )) && cache_workers="${min_cache_workers}"
                echo "Host/DataLoader OOM; resuming missing entries with workers=${cache_workers}." >&2
                continue
            fi
            exit "${command_status}"
        fi
    done
else
    echo "[3/7] RUN_VJEPA_CACHE=0; generation skipped. Strict verification is still mandatory."
fi

if [[ "${INPUT_MODE}" == "dense_cache" ]]; then
    VERIFY_CMD=(
        "${CACHE_BASE_CMD[@]}" --verify-only --verify-identities
        --verify-samples-per-task "${VJEPA_VERIFY_SAMPLES_PER_TASK:-0}"
        --verify-sample-seed "${VJEPA_VERIFY_SAMPLE_SEED:-42}"
    )
    if [[ -n "${VJEPA_VERIFY_WORKERS:-}" ]]; then VERIFY_CMD+=(--verify-workers "${VJEPA_VERIFY_WORKERS}"); fi
    run_step "[4/7] Strict per-task dense-cache identity verification" "${VERIFY_CMD[@]}"
elif [[ "${INPUT_MODE}" == "int8_shards" ]]; then
    echo "[4/7] INT8 shard manifest and per-sample identity are verified by the dataset reader."
else
    echo "[4/7] Online raw-video mode; dense-cache verification skipped."
fi

if enabled "${RUN_DATA_PREFLIGHT:-1}"; then
    run_step "[5/7] Smoke real V3 Stage-2 data/cache/collator" \
        "${PYTHON_BIN}" -u scripts/preflight_v3_stage2_data.py \
        --config "${CONFIG_PATH}" --splits "${PREFLIGHT_SPLIT_ARGS[@]}" \
        --batch-size "${PREFLIGHT_BATCH_SIZE:-1}" --num-workers "${PREFLIGHT_NUM_WORKERS:-0}"
else
    echo "[5/7] RUN_DATA_PREFLIGHT=0; data smoke skipped."
fi

if enabled "${RUN_MODEL_PREFLIGHT:-1}"; then
    run_step "[6/7] Build V3 Stage-2 model/checkpoints (dry-run)" \
        "${PYTHON_BIN}" -u -m train.train --config "${CONFIG_PATH}" --dry-run \
        --latent_stats_path "${LATENT_STATS_PATH}" \
        --dataloader_num_workers "${PREFLIGHT_NUM_WORKERS:-0}"
else
    echo "[6/7] RUN_MODEL_PREFLIGHT=0; model dry-run skipped."
fi

if enabled "${START_TRAINING:-1}"; then
    CURRENT_STEP="[7/7] V3 Stage-2 formal training"
    CONFIG_PATH="${CONFIG_PATH}" LATENT_STATS_PATH="${LATENT_STATS_PATH}" \
        RUN_TAG="${RUN_TAG}" OUTPUT_DIR="${OUTPUT_DIR}" CHECKPOINT_DIR="${CHECKPOINT_DIR}" \
        LOG_DIR="${LOG_DIR}" PYTHON_BIN="${PYTHON_BIN}" USE_WANDB="${USE_WANDB}" \
        bash scripts/run_train_v3_stage2.sh
else
    echo "[7/7] START_TRAINING=0; cache preparation and all enabled checks passed."
fi

CURRENT_STEP="completed"
