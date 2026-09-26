#!/usr/bin/env bash
# 新版 v2 Stage-2 tiny train 启动脚本。
# 所有 Python 代码都在 dex_env 环境中运行。
#
# ========================== 实验配置选择 ==========================
# tiny train 会在所选正式 Stage-2 配置上覆盖 tiny 数据量和训练参数。
#
# 1. Direct State Latent Space（默认实验）
#    configs/train/v2_stage2_direct_state_latent_space.yaml
#
# 2. Direct State Action Space
#    configs/train/v2_stage2_direct_state_action_space.yaml
#
# 3. Encoded State Latent Space
#    configs/train/v2_stage2_encoded_state_latent_space.yaml
#
# 也可以在命令行临时覆盖：
# CONFIG_PATH=configs/train/v2_stage2_encoded_state_latent_space.yaml bash scripts/run_tiny_train_v2_stage2.sh
# ================================================================

CONFIG_PATH="${CONFIG_PATH:-configs/train/v2_stage2_direct_state_latent_space.yaml}"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
else
    echo "错误: 未找到 conda.sh，请先确认 conda 安装路径。"
    exit 1
fi

conda activate dex_env
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:256}"
unset LD_LIBRARY_PATH

if [[ -n "${CONDA_PREFIX:-}" && -e "${CONDA_PREFIX}/lib/libstdc++.so.6" ]]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

python -u scripts/tiny_overfit.py --stage stage2 --stage2_config "${CONFIG_PATH}" "$@"
