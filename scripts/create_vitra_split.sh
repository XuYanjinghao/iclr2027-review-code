#!/bin/bash
# 为VITRA数据集创建训练/验证集划分

cd "$(dirname "$0")/.." || exit

echo "=========================================="
echo "创建VITRA数据集划分"
echo "=========================================="

python scripts/create_vitra_split.py \
    --annotation_file /path/to/workspace/data/VITRA/Annotation/ssv2/episode_frame_index.npz \
    --train_ratio 0.9 \
    --seed 42

echo ""
echo "=========================================="
echo "划分完成！"
echo "=========================================="
echo "索引文件已保存到:"
echo "  /path/to/workspace/data/VITRA/Annotation/ssv2/vitra_train_val_split.json"
echo ""
echo "现在可以开始Stage-2训练了："
echo "  bash scripts/run_train_stage2.sh"
echo "=========================================="
