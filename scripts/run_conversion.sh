#!/bin/bash
# 批量转换所有数据集的便捷脚本

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
WORKSPACE_ROOT="$(dirname "$PROJECT_ROOT")"

# 设置路径（使用相对路径）
INPUT_BASE_DIR="${WORKSPACE_ROOT}/data"
OUTPUT_BASE_DIR="${WORKSPACE_ROOT}/processed_data"
MANO_MODEL_PATH="${WORKSPACE_ROOT}/weights/MANO"

# 进入项目目录
cd "$PROJECT_ROOT" || exit

echo "======================================================================"
echo "数据集批量转换脚本"
echo "======================================================================"
echo "输入目录: $INPUT_BASE_DIR"
echo "输出目录: $OUTPUT_BASE_DIR"
echo "MANO模型: $MANO_MODEL_PATH"
echo ""

# 检查MANO模型是否存在
if [ ! -d "$MANO_MODEL_PATH" ]; then
    echo "错误: MANO模型路径不存在: $MANO_MODEL_PATH"
    exit 1
fi

# 转换所有数据集
python scripts/convert_all_datasets.py \
    --input_base_dir "$INPUT_BASE_DIR" \
    --output_base_dir "$OUTPUT_BASE_DIR" \
    --datasets TACO ARCTIC DexYCB HOI4D H2O HOT3D_Aria \
    --apply_camera_alignment \
    --mano_model_path "$MANO_MODEL_PATH" \
    --skip_on_error

echo ""
echo "======================================================================"
echo "转换完成！"
echo "======================================================================"
echo "输出目录: $OUTPUT_BASE_DIR"
echo ""
echo "下一步："
echo "1. 验证转换结果: ls $OUTPUT_BASE_DIR"
echo "2. 测试数据加载: python tests/test_dataloader.py"
echo "3. 开始训练: python train/train_stage1.py"
