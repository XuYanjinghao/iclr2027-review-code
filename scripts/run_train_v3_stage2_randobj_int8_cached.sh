#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

DEX_ENV="${DEX_CONDA_ENV:-/path/to/conda/envs/dex_env}"
# Exclude the SIMULIA CUDA-10 stub inherited by login shells while retaining
# the conda C++ runtime required by Pillow/timm.
export LD_LIBRARY_PATH="${DEX_ENV}/lib"
export PYTHON_BIN="${PYTHON_BIN:-${DEX_ENV}/bin/python}"
export CONFIG_PATH="${CONFIG_PATH:-configs/train/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached.yaml}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# Use the native caching allocator with proactive garbage collection. The
# expandable-segment mode grew reserved memory continuously for this fixed-shape
# dequantize-on-GPU workload.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-garbage_collection_threshold:0.75,max_split_size_mb:256}"

# A cache migration may finish while another user's job owns the shared GPU.
# Wait instead of launching B128 into a predictable OOM. Set the threshold to
# 0 to disable this guard explicitly.
WAIT_FOR_GPU_MAX_USED_MIB="${WAIT_FOR_GPU_MAX_USED_MIB:-4096}"
if [[ "${WAIT_FOR_GPU_MAX_USED_MIB}" -gt 0 ]] && command -v nvidia-smi >/dev/null; then
    while true; do
        GPU_USED_MIB="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | head -1 | tr -d ' ')"
        if [[ "${GPU_USED_MIB}" =~ ^[0-9]+$ ]] && [[ "${GPU_USED_MIB}" -le "${WAIT_FOR_GPU_MAX_USED_MIB}" ]]; then
            break
        fi
        echo "[stage2-int8] waiting for GPU: used=${GPU_USED_MIB:-unknown}MiB threshold=${WAIT_FOR_GPU_MAX_USED_MIB}MiB"
        sleep 60
    done
fi

LOG_PATH="${TRAIN_LAUNCH_LOG:-logs/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached/launcher.log}"
mkdir -p "$(dirname "${LOG_PATH}")"

exec > >(tee -a "${LOG_PATH}") 2>&1
echo "[stage2-int8] config=${CONFIG_PATH} cuda=${CUDA_VISIBLE_DEVICES}"
exec bash scripts/run_train_v3_stage2.sh
