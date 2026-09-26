#!/bin/bash

# Stage-1训练脚本 (LeRobot格式数据)
# 使用优化的DataLoader配置和混合精度训练

# 激活conda环境
# eval "$(conda shell.bash hook)"
# conda activate dex_env

# 设置CUDA设备
export CUDA_VISIBLE_DEVICES=0

# # 设置OMP/MKL线程数
# # 注意：设为1会把所有CPU算子锁死到单线程，导致effective_cores≈1
# # 建议设为num_workers的合理倍数，或直接不设让PyTorch自动选择
# export OMP_NUM_THREADS=4
# export MKL_NUM_THREADS=4

# 设置工作目录
cd "$(dirname "$0")/.." || exit

# 创建日志目录
mkdir -p logs

# 训练参数
CONFIG_PATH="configs/train/stage1_lerobot_config.yaml"
OUTPUT_DIR="outputs/stage1_lerobot_$(date +%Y%m%d_%H%M%S)"
NUM_WORKERS=4  # 可以被配置文件覆盖

echo "=========================================================================="
echo "Stage-1 MAE训练 (LeRobot数据格式)"
echo "=========================================================================="
echo "配置文件: ${CONFIG_PATH}"
echo "输出目录: ${OUTPUT_DIR}"
echo "工作进程数: ${NUM_WORKERS} (可被配置文件覆盖)"
echo "=========================================================================="
echo ""

# 运行训练
python -u train/train_stage1_lerobot.py \
    --config_path "${CONFIG_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --log_dir logs \
    --dataloader_num_workers ${NUM_WORKERS} \
    --use_wandb \
    --wandb_project "dexterous-mae-stage1" \
    --wandb_run_name "stage1_$(date +%Y%m%d_%H%M%S)"

# 提示
echo ""
echo "=========================================================================="
echo "训练完成！"
echo "=========================================================================="
echo "检查点保存在: ${OUTPUT_DIR}/"
echo "或配置文件中指定的 checkpoint_dir"
echo ""
echo "终端训练日志保存在: logs/"
echo "TensorBoard日志保存在: logs/tensorboard/stage1_lerobot/"
echo ""
echo "查看训练日志："
echo "  tensorboard --logdir logs/tensorboard/stage1_lerobot/"
echo "=========================================================================="
