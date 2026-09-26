#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/path/to/conda/envs/dex_env/bin/python}"
CONFIG_PATH="configs/train/v3_stage1_action_representation_siglip_only_dexjoco_sharded.yaml"
SOURCE_ROOT="/data/archive/anonymous/v3_stage1_shards/v3_dense_int8_per_token/train.v3_records_5e80f2fb71fc3cdb_int8pt_v1"
SUBSET_INDEX="runtime/v3_fixed_subsets/dexjoco_all_int8_sharded.parquet"
COMPACT_ROOT="runtime/v3_compact_shards/dexjoco_only_int8pt_v1"
RUN_TAG="${RUN_TAG:-v3_stage1_action_representation_siglip_only_dexjoco_sharded_$(date +%Y%m%d_%H%M%S)}"
ORCH_LOG="logs/v3_stage1_action_representation_siglip_only_dexjoco_sharded/${RUN_TAG}_orchestrator.log"

mkdir -p "$(dirname "${ORCH_LOG}")"
exec > >(tee -a "${ORCH_LOG}") 2>&1

echo "[dexjoco-only] run_tag=${RUN_TAG}"
echo "[dexjoco-only] config=${CONFIG_PATH}"

if [[ ! -f "${COMPACT_ROOT}/manifest.json" ]]; then
  echo "[dexjoco-only] compacting sparse DexJoCo rows into resident-friendly shards..."
  "${PYTHON_BIN}" -u scripts/repack_v3_shard_subset.py \
    --source-root "${SOURCE_ROOT}" \
    --subset-index "${SUBSET_INDEX}" \
    --output-root "${COMPACT_ROOT}" \
    --records-per-shard 1024
fi

"${PYTHON_BIN}" - <<'PY'
import json
from pathlib import Path

root = Path("runtime/v3_compact_shards/dexjoco_only_int8pt_v1")
manifest = json.loads((root / "manifest.json").read_text())
assert manifest["cache_identity"] == "v3_compact_subset_4ed45bf38bc35527_int8pt_v1"
assert manifest["sample_count"] == 31930
assert len(manifest["shards"]) == 32
print("[dexjoco-only] compact cache contract verified")
PY

echo "[dexjoco-only] launching on GPU 0 without waiting for other compute jobs"

unset LD_LIBRARY_PATH
export LD_PRELOAD="/path/to/conda/envs/dex_env/lib/libstdc++.so.6"
CUDA_VISIBLE_DEVICES=0 "${PYTHON_BIN}" -u -m train.train \
  --config "${CONFIG_PATH}" --dry-run --dataloader_num_workers 0

env \
  CONFIG_PATH="${CONFIG_PATH}" \
  RUN_TAG="${RUN_TAG}" \
  OUTPUT_DIR="outputs/v3_stage1_action_representation_siglip_only_dexjoco_sharded" \
  CHECKPOINT_DIR="checkpoints/v3_stage1_action_representation_siglip_only_dexjoco_sharded" \
  LOG_DIR="logs/v3_stage1_action_representation_siglip_only_dexjoco_sharded" \
  PYTHON_BIN="${PYTHON_BIN}" \
  CUDA_VISIBLE_DEVICES=0 \
  USE_WANDB=1 \
  bash scripts/run_train_v3_stage1.sh
