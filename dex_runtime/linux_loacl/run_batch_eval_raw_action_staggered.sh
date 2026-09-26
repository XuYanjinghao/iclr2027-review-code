#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
conda_env="${DEXJOCO_CONDA_ENV:-dex_env}"

cd "$repo_root"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8

source "$(dirname "${BASH_SOURCE[0]}")/nvidia_egl_env.sh"
configure_nvidia_egl "$repo_root"

exec conda run --no-capture-output -n "$conda_env" \
  python -u -m dex_runtime.linux_loacl.run_batch_eval_raw_action_staggered "$@"
