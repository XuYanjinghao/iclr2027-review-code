#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Abaqus/SIMULIA installations commonly prepend a CUDA 10.1 driver stub to
# LD_LIBRARY_PATH.  It shadows the host NVIDIA driver and makes modern PyTorch
# report "driver too old" even when the host driver is current.
unset LD_LIBRARY_PATH

# Prefer an explicitly selected interpreter, then the active shell's Python.
# The final candidate is this server's project environment so the advertised
# one-command launcher also works from a non-activated login shell.
if [[ -z "${PYTHON_BIN:-}" ]]; then
    for task_python in \
        python \
        "${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python}" \
        "${HOME}/anaconda3/envs/dex_env/bin/python"; do
        [[ -n "${task_python}" && -x "$(command -v "${task_python}" 2>/dev/null || true)" ]] || continue
        if "${task_python}" -c 'import torch' >/dev/null 2>&1; then
            export PYTHON_BIN="${task_python}"
            break
        fi
    done
fi
if [[ -z "${PYTHON_BIN:-}" ]]; then
    echo "No Python interpreter with PyTorch was found; set PYTHON_BIN explicitly." >&2
    exit 2
fi

# Reuse the completed human safetensors shards through a strict zero-copy
# filtered index. Set CONFIG_PATH to the human_cached YAML to force the legacy
# random-.pt fallback path.
export CONFIG_PATH="${CONFIG_PATH:-configs/train/v3_stage1_action_representation_human_sharded.yaml}"
export RUN_VJEPA_CACHE="${RUN_VJEPA_CACHE:-0}"
export RUN_SHARD_CONVERSION="${RUN_SHARD_CONVERSION:-0}"
export RUN_V3_SHARD_VERIFY="${RUN_V3_SHARD_VERIFY:-0}"
export CALIBRATE_BATCH_SIZE="${CALIBRATE_BATCH_SIZE:-0}"
export RUN_V3_IO_GATE="${RUN_V3_IO_GATE:-0}"
export PREFLIGHT_SPLITS="${PREFLIGHT_SPLITS:-train}"
export NUM_WORKERS="${NUM_WORKERS:-4}"

export V3_SHARD_AIO_COPY="${V3_SHARD_AIO_COPY:-${PROJECT_ROOT}/runtime/bin/v3_direct_copy}"
V3_SHARD_AIO_COPY="${V3_SHARD_AIO_COPY}" bash scripts/build_v3_direct_copy.sh

SHARD_ARCHIVE_ROOT="/data/archive/anonymous/v3_stage1_shards/v3_dense_fp16/train.incompatible-v3_records_5e80f2fb71fc3cdb-20260824T063753Z"
SHARD_SUBSET_INDEX="runtime/v3_fixed_subsets/egodex_egoverse_500h_seed42_sharded.parquet"
"${PYTHON_BIN}" -u scripts/build_v3_shard_subset_index.py \
    --source-index "${SHARD_ARCHIVE_ROOT}/index.parquet" \
    --fixed-indices runtime/v3_fixed_subsets/egodex_egoverse_500h_seed42.npy \
    --output "${SHARD_SUBSET_INDEX}" \
    --dataset-names EgoDex EgoVerse \
    --verify-only

exec bash scripts/one_click_train_v3_encoder.sh
