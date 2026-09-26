#!/bin/bash

set -o pipefail

# 批量转换所有数据集
# 使用方法:
#   bash scripts/convert_all_datasets.sh [num_workers] [parallel_mode] [start_dataset] [start_task] [resume]
#
# 参数说明:
#   [num_workers]
#     多进程 worker 数量，默认 4。
#     建议在服务器上从 32 开始尝试，再根据 CPU / 内存 / 磁盘占用调整。
#
#   [parallel_mode]
#     并行调度模式，默认 auto。
#     可选值:
#       auto   : 自动选择；多 task 数据集默认走全局并行，CPU 利用率更高
#       global : 全局并行；把所有 task 的 episode 放进同一个进程池动态调度
#       task   : 旧逻辑；一次处理一个 task，仅在 task 内部并行
#       serial : 串行；单进程处理，主要用于调试
#
#   [start_dataset]
#     从哪个数据集开始转换，默认空，表示从 datasets_order 中的第一个开始。
#     例如填 HOI4D，则会跳过 H2O，从 HOI4D 开始继续往后跑。
#
#   [start_task]
#     仅在 start_dataset 指定时生效。
#     表示在起始数据集内部，从某个 task_id 开始转换。
#     支持精确匹配，也支持唯一子串匹配。
#
#   [resume]
#     是否启用断点续转，默认 1。
#     可选值:
#       1 / true : 跳过已完成 task；若发现某个 task 只有部分输出，则清理后重跑该 task
#       0 / false: 不做断点续转，已有 task 输出会被删除并重跑
#
# 断点续转规则:
#   - 已完成 task 会在输出目录下写入 meta/_SUCCESS.json
#   - 旧版本输出即使没有 _SUCCESS.json，只要关键文件齐全，也会视为已完成并跳过
#   - 未完成的 task 不会从中间 episode 接着跑，而是清理该 task 后完整重跑，避免脏数据混入
#
# 示例:
#   bash scripts/convert_all_datasets.sh 32
#   bash scripts/convert_all_datasets.sh 32 auto
#   bash scripts/convert_all_datasets.sh 32 auto HOI4D
#   bash scripts/convert_all_datasets.sh 32 auto HOI4D task_C1_T1 1

# 多进程 worker 数量（可通过第一个参数传入，默认4）
NUM_WORKERS=${1:-4}
export NUM_WORKERS

# 并行模式（auto/global/task/serial）
PARALLEL_MODE=${2:-auto}
export PARALLEL_MODE

# 从哪个数据集开始（可选）
START_DATASET=${3:-}
export START_DATASET

# 在起始数据集中，从哪个 task 开始（可选）
START_TASK=${4:-}
export START_TASK

# 是否启用断点续转（1=true, 0=false）
RESUME_COMPLETED=${5:-1}
export RESUME_COMPLETED

# 获取脚本所在目录的绝对路径（无论从哪里运行脚本）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 项目根目录为脚本所在目录的上一级
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# 输出目录（项目外部，与Dex目录平级）
OUTPUT_ROOT="$(dirname "$PROJECT_ROOT")/processed_data"

echo "========================================================================"
echo "批量转换所有数据集到LeRobot格式"
echo "========================================================================"
echo "NUM_WORKERS: $NUM_WORKERS"
echo "PARALLEL_MODE: $PARALLEL_MODE"
echo "START_DATASET: ${START_DATASET:-<none>}"
echo "START_TASK: ${START_TASK:-<none>}"
echo "RESUME_COMPLETED: $RESUME_COMPLETED"
echo "项目根目录: $PROJECT_ROOT"
echo "输出目录: $OUTPUT_ROOT"
echo ""

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate dex_env

# 切换到项目根目录
cd "$PROJECT_ROOT"

# 创建输出目录（项目外部，与Dex目录平级）
mkdir -p "$OUTPUT_ROOT"/{ARCTIC,DexYCB,H2O,HOI4D,HOT3D,TACO}
mkdir -p scripts/logs

# 数据集列表和预计时间
declare -A datasets
datasets=(
    ["ARCTIC"]="208任务, 1,872 episodes, 预计2-3小时"
    ["DexYCB"]="1,000任务, 8,000 episodes, 预计8-12小时"
    ["H2O"]="36任务, 541 episodes, 预计1-2小时"
    ["HOI4D"]="1,385任务, 1,685 episodes, 预计3-4小时"
    ["TACO"]="任务数待统计, 预计2-3小时"
    ["HOT3D"]="124任务, 1,516 episodes, 预计2-3小时"
)

# 显示转换计划
echo "转换计划:"
echo "------------------------------------------------------------------------"
for dataset in "${!datasets[@]}"; do
    echo "  $dataset: ${datasets[$dataset]}"
done
echo "------------------------------------------------------------------------"
echo "总预计时间: 18-27小时"
echo ""

# 记录开始时间
start_time=$(date +%s)

# 转换各数据集
# datasets_order=( "H2O" "HOI4D" "DexYCB" "TACO" "HOT3D")
# datasets_order=("ARCTIC")
# datasets_order=("DexYCB")
# datasets_order=("H2O" "DexYCB")
datasets_order=("HOT3D" "DexYCB")
# datasets_order=("TACO" "ARCTIC")
# datasets_order=("TACO")
# datasets_order=("HOI4D")

if [ -n "$START_TASK" ] && [ -z "$START_DATASET" ]; then
    echo "错误: 指定 START_TASK 时必须同时指定 START_DATASET"
    exit 1
fi

if [ -n "$START_DATASET" ]; then
    filtered_datasets=()
    found_start=0
    for dataset in "${datasets_order[@]}"; do
        if [ "$dataset" = "$START_DATASET" ]; then
            found_start=1
        fi
        if [ "$found_start" -eq 1 ]; then
            filtered_datasets+=("$dataset")
        fi
    done

    if [ "$found_start" -ne 1 ]; then
        echo "错误: START_DATASET=$START_DATASET 不在 datasets_order 中: ${datasets_order[*]}"
        exit 1
    fi

    datasets_order=("${filtered_datasets[@]}")
fi

for dataset in "${datasets_order[@]}"; do
    echo ""
    echo "========================================================================"
    echo "开始转换: $dataset"
    echo "========================================================================"
    
    dataset_start=$(date +%s)
    common_args=(--num_workers "$NUM_WORKERS" --parallel_mode "$PARALLEL_MODE")
    if [ "$RESUME_COMPLETED" = "1" ] || [ "$RESUME_COMPLETED" = "true" ]; then
        common_args+=(--resume)
    fi
    if [ -n "$START_TASK" ] && [ "$dataset" = "$START_DATASET" ]; then
        common_args+=(--start_from_task "$START_TASK")
    fi
    
    case $dataset in
        "ARCTIC")
            python dataset/converter/convert_arctic.py "${common_args[@]}" 2>&1 | tee scripts/logs/convert_arctic.log
            ;;
        "DexYCB")
            python dataset/converter/convert_dexybc.py "${common_args[@]}" 2>&1 | tee scripts/logs/convert_dexybc.log
            ;;
        "H2O")
            python dataset/converter/convert_h2o.py "${common_args[@]}" 2>&1 | tee scripts/logs/convert_h2o.log
            ;;
        "HOI4D")
            python dataset/converter/convert_hoi4d.py "${common_args[@]}" 2>&1 | tee scripts/logs/convert_hoi4d.log
            ;;
        "TACO")
            python dataset/converter/convert_taco.py "${common_args[@]}" 2>&1 | tee scripts/logs/convert_taco.log
            ;;
        "HOT3D")
            python dataset/converter/convert_hot3d.py "${common_args[@]}" 2>&1 | tee scripts/logs/convert_hot3d.log
            ;;
    esac
    
    dataset_end=$(date +%s)
    dataset_duration=$((dataset_end - dataset_start))
    
    if [ $? -eq 0 ]; then
        echo "✅ $dataset 转换完成! 用时: $((dataset_duration / 3600))小时 $((dataset_duration % 3600 / 60))分钟"
    else
        echo "❌ $dataset 转换失败! 继续下一个..."
    fi
done

# 记录结束时间
end_time=$(date +%s)
total_duration=$((end_time - start_time))

echo ""
echo "========================================================================"
echo "所有数据集转换完成!"
echo "========================================================================"
echo "总用时: $((total_duration / 3600))小时 $((total_duration % 3600 / 60))分钟"
echo ""
echo "输出目录:"
echo "  - ARCTIC:  $OUTPUT_ROOT/ARCTIC"
echo "  - DexYCB:  $OUTPUT_ROOT/DexYCB"
echo "  - H2O:     $OUTPUT_ROOT/H2O"
echo "  - HOI4D:   $OUTPUT_ROOT/HOI4D"
echo "  - TACO:    $OUTPUT_ROOT/TACO"
echo "  - HOT3D:   $OUTPUT_ROOT/HOT3D"
echo ""
