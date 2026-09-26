#!/usr/bin/env bash

# Configure an isolated NVIDIA EGL userspace without altering the CUDA runtime.
configure_nvidia_egl() {
  local repo_root="${1:?repo root is required}"
  local driver_version=""
  local candidate=""
  local egl_dir="${DEXJOCO_NVIDIA_EGL_DIR:-}"

  if [[ "${MUJOCO_GL:-egl}" != "egl" ]]; then
    return 0
  fi

  if [[ -z "$egl_dir" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    driver_version="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]')"
    candidate="$repo_root/.runtime/nvidia-egl-${driver_version}"
    if [[ -n "$driver_version" && -d "$candidate" ]]; then
      egl_dir="$candidate"
    else
      candidate="/opt/dexjoco/nvidia-egl-${driver_version}"
      if [[ -n "$driver_version" && -d "$candidate" ]]; then
        egl_dir="$candidate"
      fi
    fi
  fi

  if [[ -n "$egl_dir" ]]; then
    export LD_LIBRARY_PATH="$egl_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$egl_dir/10_nvidia.json"
  fi
}
