#!/bin/bash
# Stage-2训练启动脚本 (processed_data LeRobot格式)

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 激活conda环境
# source /path/to/conda/etc/profile.d/conda.sh
# conda activate dex_env

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$SCRIPT_DIR/..":$PYTHONPATH

# 配置路径
CONFIG_PATH="$SCRIPT_DIR/../configs/train/stage2_vitra_config.yaml"
OUTPUT_DIR="$SCRIPT_DIR/../outputs/stage2_$(date +%Y%m%d_%H%M%S)"
# Stage-1权重路径从配置文件读取，如需覆盖可在此设置
STAGE1_CHECKPOINT=$(python -c "import yaml; config=yaml.safe_load(open('$CONFIG_PATH')); print(config.get('stage1_checkpoint', ''))")  # 从配置文件读取

# 训练参数
NUM_WORKERS=4

# WandB配置
# USE_WANDB=""
USE_WANDB="--use_wandb"
WANDB_PROJECT="dexterous-stage2-vitra"
WANDB_RUN_NAME="stage2_vitra_$(date +%Y%m%d_%H%M%S)"

# 创建输出目录
mkdir -p $OUTPUT_DIR
mkdir -p "$SCRIPT_DIR/../logs"

# 开始训练
echo "=========================================="
echo "Stage-2 训练: processed_data (H2O/ARCTIC/DexYCB/HOI4D/HOT3D)"
echo "=========================================="
echo "配置文件: $CONFIG_PATH"
echo "输出目录: $OUTPUT_DIR"
echo "Stage-1权重: $STAGE1_CHECKPOINT"
echo "=========================================="

cd "$SCRIPT_DIR/.."

# 恢复训练（可选）：取消注释并设置检查点路径，或通过配置文件 resume_checkpoint 指定
# RESUME_CHECKPOINT="/path/to/workspace/checkpoints/stage2/3.18/checkpoint_epoch_1.pth"

# 构建命令（仅在STAGE1_CHECKPOINT非空时添加参数）
CMD="python train/train_stage2_vitra.py \
    --config_path $CONFIG_PATH \
    --output_dir $OUTPUT_DIR \
    --log_dir logs \
    --dataloader_num_workers $NUM_WORKERS"

if [ -n "$STAGE1_CHECKPOINT" ]; then
    CMD="$CMD --stage1_checkpoint $STAGE1_CHECKPOINT"
fi

if [ -n "${RESUME_CHECKPOINT:-}" ]; then
    CMD="$CMD --resume $RESUME_CHECKPOINT"
fi

CMD="$CMD $USE_WANDB \
    --wandb_project $WANDB_PROJECT \
    --wandb_run_name $WANDB_RUN_NAME"

# 执行训练。终端输出由训练脚本内部镜像到 logs/，不再写入 outputs/。
eval $CMD

echo "训练完成!"
echo "终端训练日志保存在: logs/"
echo "TensorBoard日志保存在: logs/tensorboard/stage2/"
