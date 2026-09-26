#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SOURCE="${PROJECT_ROOT}/scripts/native/v3_direct_copy.c"
OUTPUT="${V3_SHARD_AIO_COPY:-${PROJECT_ROOT}/runtime/bin/v3_direct_copy}"

mkdir -p "$(dirname "${OUTPUT}")"
if [[ ! -x "${OUTPUT}" || "${SOURCE}" -nt "${OUTPUT}" ]]; then
    TEMPORARY="${OUTPUT}.part-$$"
    trap 'rm -f "${TEMPORARY}"' EXIT
    "${CC:-cc}" -O3 -std=c11 -Wall -Wextra -Werror -pthread "${SOURCE}" -o "${TEMPORARY}"
    chmod 0755 "${TEMPORARY}"
    mv "${TEMPORARY}" "${OUTPUT}"
    trap - EXIT
fi
printf '%s\n' "${OUTPUT}"
