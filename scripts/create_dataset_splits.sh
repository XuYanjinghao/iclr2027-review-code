#!/bin/bash
# 为LeRobot格式数据集创建训练/验证集划分
# 使用方法: bash scripts/create_dataset_splits.sh

set -e

# 数据集根目录
# DATA_ROOT="/path/to/workspace/processed_data"
DATA_ROOT="/path/to/workspace/processed_data"

# 训练集比例
TRAIN_RATIO=0.9

# 随机种子
SEED=42

echo "=========================================="
echo "创建LeRobot数据集划分"
echo "=========================================="
echo "数据集根目录: ${DATA_ROOT}"
echo "训练集比例: ${TRAIN_RATIO}"
echo "随机种子: ${SEED}"
echo ""

# 检查数据集目录是否存在
if [ ! -d "${DATA_ROOT}" ]; then
    echo "错误: 数据集目录不存在: ${DATA_ROOT}"
    exit 1
fi

# 为所有数据集创建划分
python dataset/split_dataset.py \
    --dataset_paths \
        "${DATA_ROOT}/DexYCB" \
        "${DATA_ROOT}/H2O" \
        "${DATA_ROOT}/HOI4D" \
        "${DATA_ROOT}/HOT3D" \
        "${DATA_ROOT}/TACO" \
    --train_ratio ${TRAIN_RATIO} \
    --seed ${SEED}

echo ""
echo "=========================================="
echo "划分创建完成！"
echo "=========================================="
echo ""
echo "生成的文件："
echo "  - ${DATA_ROOT}/ARCTIC/train_val_split.json"
echo "  - ${DATA_ROOT}/DexYCB/train_val_split.json"
echo "  - ${DATA_ROOT}/H2O/train_val_split.json"
echo "  - ${DATA_ROOT}/HOI4D/train_val_split.json"
echo "  - ${DATA_ROOT}/HOT3D/train_val_split.json"
echo "  - ${DATA_ROOT}/TACO/train_val_split.json"
echo ""
echo "现在可以开始训练了："
echo "  python train/train_stage1_lerobot.py --config_path configs/train/stage1_lerobot_config.yaml"
