#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

CONDA_BIN="${CONDA_BIN:-/path/to/conda/bin/conda}"
CONFIG="${VJEPA_INT8_RUN_CONFIG:-configs/vjepa_extraction/egoverse_hybrid_v3_int8_runs.yaml}"
LOG_DIR="${PROJECT_ROOT}/logs/vjepa_int8_runs"
LOG_PATH="${LOG_DIR}/egoverse_hybrid_v3_int8_runs.log"
mkdir -p "${LOG_DIR}"

echo "[$(date --iso-8601=seconds)] starting/resuming EgoVerse V3 INT8 run-cache extraction"
echo "config=${CONFIG}"
echo "log=${LOG_PATH}"

set +e
ionice -c 2 -n 0 "${CONDA_BIN}" run --no-capture-output -n dex_env \
  python -u scripts/precompute_egoverse_v3_int8_runs.py \
  --config "${CONFIG}" 2>&1 | tee -a "${LOG_PATH}"
status=${PIPESTATUS[0]}
set -e

echo "[$(date --iso-8601=seconds)] extraction exited status=${status}" | tee -a "${LOG_PATH}"
exit "${status}"
