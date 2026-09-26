#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
conda_env="${DEXJOCO_CONDA_ENV:-dex_env}"
config_path="$repo_root/dex_runtime/linux_loacl/batch_eval_config_formal.yaml"
current_step="initialization"
forward_args=()

on_error() {
  local status=$?
  echo "Verified batch evaluation stopped during: $current_step (exit=$status)" >&2
  echo "No evaluation jobs were started." >&2
  exit "$status"
}
trap on_error ERR
trap 'echo "Verified batch evaluation interrupted during: $current_step" >&2; exit 130' INT TERM

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "--config requires a path" >&2; exit 2; }
      config_path="$2"
      shift 2
      ;;
    --config=*)
      config_path="${1#*=}"
      shift
      ;;
    *)
      forward_args+=("$1")
      shift
      ;;
  esac
done

cd "$repo_root"
config_path="$(realpath "$config_path")"
[[ -f "$config_path" ]] || { echo "Batch config does not exist: $config_path" >&2; exit 2; }

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$repo_root/runtime/torchinductor_cache/v3_stage2_inference}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
source "$script_dir/nvidia_egl_env.sh"
configure_nvidia_egl "$repo_root"

run_id="$(date +%Y%m%d_%H%M%S)_$$"
verified_config="$repo_root/runtime/verified_eval/batch_eval_verified_${run_id}.yaml"
preflight_args=(
  --config "$config_path"
  --output-config "$verified_config"
)
if [[ "${AUTO_PREPARE_NORMALIZERS:-1}" =~ ^(0|false|FALSE|no|NO|off|OFF)$ ]]; then
  preflight_args+=(--no-prepare-missing)
fi
if [[ "${PROBE_MODEL:-1}" =~ ^(0|false|FALSE|no|NO|off|OFF)$ ]]; then
  preflight_args+=(--no-probe-model)
fi

current_step="strict configuration, provenance, asset, and model preflight"
echo "========================================================================="
echo "DexJoCo verified batch evaluation"
echo "source config: $config_path"
echo "verified config: $verified_config"
echo "========================================================================="
conda run --no-capture-output -n "$conda_env" \
  python -u -m dex_runtime.linux_loacl.verified_batch_eval "${preflight_args[@]}"

current_step="formal batch evaluation"
echo "========================================================================="
echo "All checks passed. Starting evaluation from the immutable verified config."
echo "========================================================================="
exec bash "$script_dir/run_batch_eval_raw_action_staggered.sh" \
  --config "$verified_config" "${forward_args[@]}"
