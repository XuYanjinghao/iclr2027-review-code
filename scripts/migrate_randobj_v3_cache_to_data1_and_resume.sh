#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

SOURCE_ROOT="${SOURCE_ROOT:-/data/archive/anonymous/v3_stage2_cache/dexjoco_randobj_all_vjepa_int8pt_v1}"
TARGET_ROOT="${TARGET_ROOT:-/path/to/workspace/v3_stage2_cache/dexjoco_randobj_all_vjepa_int8pt_v1}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-checkpoints/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached_20260829_201147/checkpoint_step_1000.pth}"
MIGRATION_LOG="${MIGRATION_LOG:-logs/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached/migrate_to_data1.log}"

mkdir -p "$(dirname "${MIGRATION_LOG}")" "${TARGET_ROOT}"
exec > >(tee -a "${MIGRATION_LOG}") 2>&1

echo "[cache-migrate] source=${SOURCE_ROOT}"
echo "[cache-migrate] target=${TARGET_ROOT}"
echo "[cache-migrate] resume=${RESUME_CHECKPOINT}"
rsync -a --partial --info=progress2 "${SOURCE_ROOT}/" "${TARGET_ROOT}/"

cmp "${SOURCE_ROOT}/manifest.json" "${TARGET_ROOT}/manifest.json"
for directory in shards index commits; do
    source_count="$(find "${SOURCE_ROOT}/${directory}" -maxdepth 1 -type f | wc -l)"
    target_count="$(find "${TARGET_ROOT}/${directory}" -maxdepth 1 -type f | wc -l)"
    if [[ "${source_count}" != "${target_count}" ]]; then
        echo "[cache-migrate] ${directory} count mismatch: ${source_count} != ${target_count}" >&2
        exit 2
    fi
done
echo "[cache-migrate] copy verified; resuming B128 training from step 1000"

export RESUME_CHECKPOINT
export TRAIN_LAUNCH_LOG="logs/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached/launcher_b128_data1_resume.log"
exec bash scripts/run_train_v3_stage2_randobj_int8_cached.sh
