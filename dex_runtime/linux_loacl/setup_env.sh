#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
conda_env="${DEXJOCO_CONDA_ENV:-dex_env}"

# Keep the simulation stack aligned with the versions used by the project
# environment. Listing the complete runtime set makes this script usable on a
# local model environment that has PyTorch but no DexJoCo packages yet.
conda run --no-capture-output -n "$conda_env" python -m pip install \
  'numpy==2.1.2' 'jax==0.6.2' 'jaxlib==0.6.2' 'ml-dtypes==0.5.4' \
  'mujoco==3.4.0' 'gymnasium==1.0.0' glfw 'imageio[ffmpeg]' \
  dm-robotics-transformations 'zarr<3' 'websockets>=11' tyro msgpack dm-tree \
  'PyOpenGL>=3.1.7' 'pytest==9.1.1'

source "$(dirname "${BASH_SOURCE[0]}")/nvidia_egl_env.sh"
configure_nvidia_egl "$repo_root"

MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$repo_root" \
  conda run --no-capture-output -n "$conda_env" python -c \
  "from dex_runtime.windows_local.vendor import ensure_vendored_dexjoco; ensure_vendored_dexjoco(); import dex_runtime, dexjoco, dexjoco_openpi_client, mujoco, torch; context = mujoco.GLContext(64, 64); context.make_current(); context.free(); print('DexJoCo imports and EGL context OK'); print('MuJoCo', mujoco.__version__); print('PyTorch', torch.__version__)"
