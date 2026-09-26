#!/usr/bin/env bash
set -euo pipefail

# 生成 LeRobot 数据集的 episode 索引缓存
# 加速训练启动速度

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_ENV="${CONDA_ENV:-dex_env}"

# 激活 conda 环境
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
conda activate "${CONDA_ENV}"

# 设置工作目录
cd "${PROJECT_ROOT}"

# 设置环境变量
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# 运行缓存生成脚本
python scripts/generate_episode_cache.py "$@"

echo ""
echo "缓存生成完成！下次训练启动将自动使用缓存。"
