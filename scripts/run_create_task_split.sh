#!/bin/bash
# 创建Stage-2任务级别划分文件
# 使用方法: bash scripts/run_create_task_split.sh

set -e

echo "=========================================="
echo "创建 Stage-2 任务级别数据集划分"
echo "=========================================="

# 运行划分脚本
python scripts/create_stage2_task_split.py \
    --dataset_paths \
        /path/to/workspace/processed_data/H2O \
        /path/to/workspace/processed_data/ARCTIC \
        /path/to/workspace/processed_data/DexYCB \
        /path/to/workspace/processed_data/HOI4D \
        /path/to/workspace/processed_data/HOT3D \
    --val_ratio 0.1 \
    --seed 42 \
    --output_dir /path/to/workspace/Dex/splits

echo ""
echo "=========================================="
echo "划分文件已生成！"
echo "=========================================="
echo ""
echo "现在可以在训练配置中使用:"
echo "  task_split_file: /path/to/workspace/Dex/splits"
echo ""
echo "开始训练:"
echo "  python train/train_stage2_vitra.py --config configs/train/stage2_vitra_config.yaml"
echo "=========================================="
