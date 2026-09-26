#!/bin/bash

set -e
set -o pipefail

# 一次性统计 absolute D324 action/state normalizer 的便捷脚本
# 使用方法:
#   1. 在下面“可调参数区”修改数据集、输出路径和统计参数
#   2. 运行:
#        bash scripts/compute_action_normalizer_stats.sh
#
# 说明:
#   - 这个脚本同时统计 canonical D324 action 和 state 的绝对空间 quantile 参数。
#   - 不会额外减 episode 第一帧、block 第一帧或 actor 当前帧。
#   - 若要统计 block-relative 版本，应该另建脚本/输出文件，避免混用。

# 获取脚本所在目录的绝对路径（无论从哪里运行脚本）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 项目根目录为脚本所在目录的上一级
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# 工作区根目录，默认认为 processed_data 与 Dex 目录平级
WORKSPACE_ROOT="$(dirname "$PROJECT_ROOT")"

# ============================================================================
# 可调参数区
# ============================================================================


# Python 命令
PYTHON_BIN="python"

# 每个数据集的独立路径。
# 如果不同数据集放在不同磁盘/目录，只需要改这里对应项。
# 路径必须指向转换后的 LeRobot task 根目录，例如目录下包含多个 task，
# 或者该目录本身就是一个包含 data/ 和 meta/ 的单 task 目录。
declare -A dataset_path_map
dataset_path_map=(
    ["ARCTIC"]="../processed_data_384/ARCTIC"
    ["DexYCB"]="../processed_data_384/DexYCB"
    ["H2O"]="../processed_data_384/H2O"
    ["HOI4D"]="../processed_data_384/HOI4D"
    ["HOT3D"]="../processed_data_384/HOT3D"
    ["TACO"]="../processed_data_384/TACO"
    ["Dexjoco"]="../processed_data_384_fullcamera_d324_state_action_v2/DexJoCo-Datasets-LeRobot-converted"
)

# 不同路径示例:
# dataset_path_map["HOT3D"]="/data1/processed_data/HOT3D"
# dataset_path_map["DexYCB"]="/data2/dexycb_lerobot"

# 选择参与统计的数据集。
# 常用写法:
# datasets_order=("HOT3D" "DexYCB")
# datasets_order=("H2O" "ARCTIC" "DexYCB" "HOI4D" "HOT3D" "TACO")
# datasets_order=("H2O")
# datasets_order=("H2O" "TACO" "Dexjoco")
datasets_order=("Dexjoco")

# 如果只想统计某些 task，在这里填 task 目录名；留空表示统计所选数据集下全部 task。
# 示例:
# task_filter=("pinch_tongs" "pour_water")
task_filter=()

# 统计 split:
#   all   : 不按 train/val 切分，直接统计全部 episode，调试和全局 normalizer 推荐
#   train : 只统计训练 split
#   val   : 只统计验证 split
SPLIT="all"
VAL_RATIO=0.1

# quantile 范围
Q_LOW=0.01
Q_HIGH=0.99

# reservoir sampling 最大帧数；越大越稳，但越慢、越占内存
MAX_SAMPLES=200000
SEED=0

# 输出 action/state normalizer 文件
ACTION_OUTPUT_PATH="$PROJECT_ROOT/dataset/action_normalizer_d324_v2.json"
STATE_OUTPUT_PATH="$PROJECT_ROOT/dataset/state_normalizer_d324_v2.json"

# 是否把两份 normalizer 也写入每个 task 的 meta/ 目录
# 0=false, 1=true
SAVE_TO_TASKS=0

# 额外参数会原样透传给 scripts/compute_action_normalizer_stats.py
# 例如临时修改两份输出文件:
#   bash scripts/compute_action_normalizer_stats.sh \
#     --action-output dataset/tmp_action_stats.json \
#     --state-output dataset/tmp_state_stats.json

# ============================================================================
# 执行区：一般不需要改
# ============================================================================

echo "========================================================================"
echo "一次性统计 absolute D324 action/state normalizer"
echo "========================================================================"
echo "PROJECT_ROOT       : $PROJECT_ROOT"
echo "ACTION_OUTPUT_PATH : $ACTION_OUTPUT_PATH"
echo "STATE_OUTPUT_PATH  : $STATE_OUTPUT_PATH"
echo "SPLIT              : $SPLIT"
echo "VAL_RATIO          : $VAL_RATIO"
echo "Q_LOW/Q_HIGH       : $Q_LOW / $Q_HIGH"
echo "MAX_SAMPLES        : $MAX_SAMPLES"
echo "SEED               : $SEED"
echo "SAVE_TO_TASKS      : $SAVE_TO_TASKS"
echo "datasets_order:"
for dataset in "${datasets_order[@]}"; do
    echo "  - $dataset: ${dataset_path_map[$dataset]:-<path not set>}"
done
if [ "${#task_filter[@]}" -gt 0 ]; then
    echo "task_filter:"
    for task in "${task_filter[@]}"; do
        echo "  - $task"
    done
else
    echo "task_filter  : <all tasks>"
fi
echo "========================================================================"
echo ""

if [ "$USE_CONDA" = "1" ] || [ "$USE_CONDA" = "true" ]; then
    if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        # shellcheck disable=SC1091
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
    elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
        # shellcheck disable=SC1091
        source "$HOME/anaconda3/etc/profile.d/conda.sh"
    else
        echo "错误: USE_CONDA=1，但未找到 conda.sh。请检查 conda 安装路径，或设置 USE_CONDA=0。"
        exit 1
    fi
    conda activate "$CONDA_ENV"
fi

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

selected_dataset_paths=()
for dataset in "${datasets_order[@]}"; do
    dataset_path="${dataset_path_map[$dataset]:-}"
    if [ -z "$dataset_path" ]; then
        echo "错误: dataset_path_map 中没有配置数据集 $dataset 的路径"
        exit 1
    fi
    if [ ! -d "$dataset_path" ]; then
        echo "错误: 数据集目录不存在: $dataset_path"
        exit 1
    fi
    selected_dataset_paths+=("$dataset_path")
done

if [ "${#selected_dataset_paths[@]}" -eq 0 ]; then
    echo "错误: datasets_order 为空，请至少选择一个数据集。"
    exit 1
fi

dataset_path_arg="$(IFS=,; echo "${selected_dataset_paths[*]}")"

task_args=()
if [ "${#task_filter[@]}" -gt 0 ]; then
    task_args+=(--task-filter "${task_filter[@]}")
fi

save_args=()
if [ "$SAVE_TO_TASKS" = "1" ] || [ "$SAVE_TO_TASKS" = "true" ]; then
    save_args+=(--save-to-tasks)
fi

mkdir -p "$(dirname "$ACTION_OUTPUT_PATH")"
mkdir -p "$(dirname "$STATE_OUTPUT_PATH")"
mkdir -p "$SCRIPT_DIR/logs"

CMD=(
    "$PYTHON_BIN" scripts/compute_action_normalizer_stats.py
    --dataset-path "$dataset_path_arg"
    --split "$SPLIT"
    --val-ratio "$VAL_RATIO"
    --q-low "$Q_LOW"
    --q-high "$Q_HIGH"
    --max-samples "$MAX_SAMPLES"
    --seed "$SEED"
    --field both
    --action-output "$ACTION_OUTPUT_PATH"
    --state-output "$STATE_OUTPUT_PATH"
    "${task_args[@]}"
    "${save_args[@]}"
    "$@"
)

echo "运行命令:"
printf '  %q' "${CMD[@]}"
printf '\n'
echo ""

start_time=$(date +%s)

"${CMD[@]}" 2>&1 | tee "$SCRIPT_DIR/logs/compute_action_normalizer_stats.log"

end_time=$(date +%s)
total_duration=$((end_time - start_time))

echo ""
echo "========================================================================"
echo "absolute D324 action/state normalizer 统计完成"
echo "========================================================================"
echo "Action 输出文件: $ACTION_OUTPUT_PATH"
echo "State 输出文件 : $STATE_OUTPUT_PATH"
echo "日志文件: $SCRIPT_DIR/logs/compute_action_normalizer_stats.log"
echo "总用时: $((total_duration / 3600))小时 $((total_duration % 3600 / 60))分钟 $((total_duration % 60))秒"
echo "========================================================================"
