#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-${HOME}/anaconda3/envs/dex_env/bin/python}"
SOURCE_ROOT="${V3_INT8_SOURCE_ROOT:-/data/archive/anonymous/v3_stage1_shards/v3_dense_fp16/train.incompatible-v3_records_5e80f2fb71fc3cdb-20260824T063753Z}"
OUTPUT_ROOT="${V3_INT8_OUTPUT_ROOT:-/data/archive/anonymous/v3_stage1_shards/v3_dense_int8_per_token/train.v3_records_5e80f2fb71fc3cdb_int8pt_v1}"
WORK_ROOT="${V3_INT8_WORK_ROOT:-${PROJECT_ROOT}/runtime/v3_int8_conversion_buffer}"
COPY_COMMAND="${V3_SHARD_AIO_COPY:-${PROJECT_ROOT}/runtime/bin/v3_direct_copy}"

resume_args=()
if [[ -f "${OUTPUT_ROOT}/conversion_state.json" ]]; then
    resume_args+=(--resume)
fi

exec "${PYTHON_BIN}" -u scripts/quantize_v3_sharded_records.py \
    --source-root "${SOURCE_ROOT}" \
    --output-root "${OUTPUT_ROOT}" \
    --cache-identity v3_records_5e80f2fb71fc3cdb_int8pt_v1 \
    "${resume_args[@]}" \
    --work-dir "${WORK_ROOT}" \
    --stage-source \
    --batch-shards 16 \
    --rows-per-chunk 64 \
    --torch-threads 32 \
    --copy-command "${COPY_COMMAND}" \
    --copy-chunk-mib 1 \
    --copy-io-depth 32 \
    --publish-chunk-mib 32
