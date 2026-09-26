#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

INT8_SHARD_ROOT="${V3_INT8_SHARD_ROOT:-/data/archive/anonymous/v3_stage1_shards/v3_dense_int8_per_token/train.v3_records_5e80f2fb71fc3cdb_int8pt_v1}"
INT8_SUBSET_INDEX="${V3_INT8_SUBSET_INDEX:-runtime/v3_fixed_subsets/egodex_egoverse_500h_seed42_int8_sharded.parquet}"

if [[ ! -f "${INT8_SHARD_ROOT}/manifest.json" ]]; then
    echo "INT8 shard conversion is not complete: ${INT8_SHARD_ROOT}/manifest.json" >&2
    echo "Wait for scripts/quantize_v3_sharded_records.py to finish, then retry." >&2
    exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-${HOME}/anaconda3/envs/dex_env/bin/python}"
"${PYTHON_BIN}" -u scripts/build_v3_shard_subset_index.py \
    --source-index "${INT8_SHARD_ROOT}/index.parquet" \
    --fixed-indices runtime/v3_fixed_subsets/egodex_egoverse_500h_seed42.npy \
    --output "${INT8_SUBSET_INDEX}" \
    --dataset-names EgoDex EgoVerse

export CONFIG_PATH="configs/train/v3_stage1_action_representation_human_int8_sharded.yaml"
exec bash scripts/run_train_v3_human_cached.sh
