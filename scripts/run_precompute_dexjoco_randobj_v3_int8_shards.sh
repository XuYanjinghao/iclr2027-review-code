#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/path/to/conda/envs/dex_env/bin/python}"
CONFIG="${VJEPA_INT8_CONFIG:-configs/vjepa_extraction/dexjoco_randobj_v3_int8_shards.yaml}"
LOG_PATH="${VJEPA_INT8_LOG:-logs/dexjoco_randobj_v3_int8_shards.log}"

mkdir -p "$(dirname "${LOG_PATH}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
# SIMULIA ships an obsolete libcuda stub that makes modern PyTorch report an
# old driver even though the host A100 is healthy.
unset LD_LIBRARY_PATH

exec "${PYTHON_BIN}" -u scripts/precompute_dexjoco_v3_int8_shards.py \
  --config "${CONFIG}" >>"${LOG_PATH}" 2>&1
