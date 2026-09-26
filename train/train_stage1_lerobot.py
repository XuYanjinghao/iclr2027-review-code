#!/usr/bin/env python
# coding=utf-8
"""
Stage-1: 意图支路MAE训练 (LeRobot数据格式)

功能：
- 在人手演示数据上训练MAE，学习任务意图表征
- 使用视觉引导的MAE自监督训练
- 支持LeRobot格式数据集（TACO, DexYCB, EgoDex, HOI4D）
- 集成WandB监控

训练策略：
- 冻结: DINOv3视觉骨干 + Query Pooling（留到Stage-2）
- 训练: MAE Encoder + Decoder + 意图融合模块 + Vision MLP
- 掩码策略: 块状时间掩码(~75%)

使用方法:
    python train/train_stage1_lerobot.py --config configs/train/stage1_lerobot_config.yaml
"""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import TypedDict, Any, Literal, Optional, cast

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import LRScheduler, LambdaLR
from torch.utils.data import BatchSampler, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.amp import GradScaler, autocast
import yaml
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("警告: wandb未安装，将只使用TensorBoard")

# ---------------------------------------------------------------------------
# 路径与依赖设置
# ---------------------------------------------------------------------------
# 添加项目根目录到路径，方便通过绝对包路径导入项目内模块
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.dexterous_mapping_runner import DexterousMappingRunner
from models.multimodal_encoder.dinov3_encoder import DINOv3VisionEncoder
from dataset.action_preprocessing import action_normalizer_metadata, resolve_action_normalizer_representation
from dataset.task_lerobot_dataset import MultiTaskLeRobotDataset
from dataset.lerobot_dataset import DataCollatorForHumanDemo
from train.common.runtime_cleanup import (
    cap_num_workers,
    install_termination_signal_handlers,
    register_dataloader,
    register_wandb_run,
    register_writer,
)

# 类型别名
OptimizerType = optim.Optimizer
SchedulerType = LRScheduler
ScalerType = GradScaler
WriterType = SummaryWriter
DeviceType = torch.device
ModelType = DexterousMappingRunner
VisionEncoderType = DINOv3VisionEncoder
TrainLoaderType = DataLoader[dict[str, Any]]
ValLoaderType = DataLoader[dict[str, Any]]


class EpisodeLengthBucketBatchSampler(BatchSampler):
    """按 episode 长度分桶的 batch sampler，降低动态 padding 浪费。"""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        drop_last: bool,
        shuffle: bool = True,
        bucket_size_multiplier: int = 50,
        seed: int = 42,
    ):
        self.lengths = [int(length) for length in lengths]
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.bucket_size_multiplier = max(1, bucket_size_multiplier)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        indices = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)

        if self.shuffle:
            rng.shuffle(indices)

        bucket_size = self.batch_size * self.bucket_size_multiplier
        batches: list[list[int]] = []

        for bucket_start in range(0, len(indices), bucket_size):
            bucket = indices[bucket_start:bucket_start + bucket_size]
            bucket.sort(key=lambda idx: self.lengths[idx], reverse=True)

            for batch_start in range(0, len(bucket), self.batch_size):
                batch = bucket[batch_start:batch_start + self.batch_size]
                if len(batch) == self.batch_size or (not self.drop_last and len(batch) > 0):
                    batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)

        yield from batches

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

class TrainingConfig(TypedDict):
    epochs: int
    batch_size: int
    base_lr: float
    min_lr: float
    weight_decay: float
    warmup_epochs: int
    mask_ratio: float
    grad_clip: float
    log_freq: int
    save_freq: int
    use_amp: bool
    amp_dtype: str
    checkpoint_dir: str | None    # 替代 Optional[str]
    tensorboard_dir: str | None   # 替代 Optional[str]
    enable_warmup: bool

class ModelConfig(TypedDict):
    vision_dim: int
    intent_cond_len: int
    vision_cond_len: int
    proprio_dim: int

class DatasetConfig(TypedDict):
    dataset_paths: list[str]      # 替代 List[str]
    sparse_sample_rate: int
    val_ratio: float
    num_workers: int
    pin_memory: bool
    augmentation: Any             # Any 依然需要从 typing 导入

class FullConfig(TypedDict):
    seed: int
    dinov3_weights: str | None    # 替代 Optional[str]
    training: TrainingConfig
    model: ModelConfig
    dataset: DatasetConfig
    # 如果 common 下有其他未定义的字段，可以不写，或者补全
    common: dict[str, Any]        # 替代 Dict[str, Any]


def create_learning_rate_scheduler(
    optimizer: OptimizerType,
    cfg: FullConfig,
    steps_per_epoch: int
) -> SchedulerType:
    """创建学习率调度器
    
    支持三种模式：
    1. cosine_with_restarts: 余弦退火重启（推荐用于长周期训练）
       - 周期性重启学习率，每个周期内从 base_lr 余弦衰减到 min_lr
       - 支持 warmup 阶段
    2. enable_warmup=true: 使用 warmup + cosine 衰减，目标学习率为 base_lr
       - 支持 warmup_steps（基于 steps）或 warmup_epochs（基于 epochs）
    3. enable_warmup=false: 直接使用 no_warmup_lr，不进行 warmup，仅用 cosine 衰减

    参数：
    - optimizer: 需要调度学习率的优化器
    - cfg: 从 YAML 读入的完整配置字典
    - steps_per_epoch: 一个 epoch 内的迭代次数（len(train_dataloader)）

    返回：
    - scheduler: torch.optim.lr_scheduler.LambdaLR 实例
    """
    
    # 获取调度策略类型，默认使用 cosine
    scheduler_type = cfg["training"].get("scheduler_type", "cosine")
    total_epochs = cfg["training"]["epochs"]
    
    # ---------------------------
    # 模式 0: 末尾重启余弦退火 (Cosine with Late Restart)
    # 整体策略：warmup → 余弦衰减至 min_lr → 在最后 restart_epochs 个 epoch 重启回 base_lr 再余弦衰减
    # ---------------------------
    if scheduler_type == "cosine_with_restarts":
        base_lr = float(cfg["training"].get("base_lr", 1.5e-4))
        min_lr = float(cfg["training"].get("min_lr", 1e-6))
        
        # 末尾重启配置：最后几个 epoch 才触发重启
        restart_epochs = cfg["training"].get("restart_epochs", 5)  # 末尾重启占用的 epoch 数
        restart_steps = restart_epochs * steps_per_epoch
        
        # warmup 配置（可选）
        enable_warmup = cfg["training"].get("enable_warmup", True)
        if enable_warmup and "warmup_steps" in cfg["training"]:
            warmup_steps = cfg["training"]["warmup_steps"]
        elif enable_warmup:
            warmup_epochs = cfg["training"].get("warmup_epochs", 2)
            warmup_steps = warmup_epochs * steps_per_epoch
        else:
            warmup_steps = 0
        
        total_steps = total_epochs * steps_per_epoch
        # 主余弦阶段：warmup 结束 → 重启开始前
        main_cosine_steps = total_steps - warmup_steps - restart_steps
        restart_start_step = warmup_steps + max(main_cosine_steps, 0)
        
        def lr_lambda(current_step: int) -> float:
            """末尾重启余弦退火学习率缩放因子。
            
            阶段划分：
            [0, warmup_steps)               → 线性 warmup: 0 → base_lr
            [warmup_steps, restart_start)   → 余弦衰减: base_lr → min_lr
            [restart_start, total_steps)    → 余弦重启: base_lr → min_lr
            """
            if current_step < warmup_steps:
                return current_step / warmup_steps if warmup_steps > 0 else 1.0
            elif current_step < restart_start_step:
                # 主余弦衰减阶段
                progress = (current_step - warmup_steps) / max(main_cosine_steps, 1)
                return (min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))) / base_lr
            else:
                # 末尾重启阶段：从 base_lr 重新余弦衰减到 min_lr
                progress = (current_step - restart_start_step) / max(restart_steps, 1)
                return (min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))) / base_lr
        
        print(f"✅ 学习率调度: 末尾重启余弦退火 (Cosine with Late Restart)")
        print(f"   目标LR: {base_lr}, 最小LR: {min_lr}")
        print(f"   Warmup: {warmup_steps} steps ({warmup_steps // max(steps_per_epoch, 1)} epochs)")
        print(f"   主余弦阶段: {main_cosine_steps} steps")
        print(f"   末尾重启阶段: {restart_steps} steps (最后 {restart_epochs} epochs)")
        print(f"   总训练steps: {total_steps}")
        return LambdaLR(optimizer, lr_lambda)
    
    # 是否启用 warmup，默认启用
    enable_warmup = cfg["training"].get("enable_warmup", True)
    
    if enable_warmup:
        # ---------------------------
        # 模式 1：Warmup + Cosine
        # ---------------------------
        base_lr = float(cfg["training"].get("base_lr", 1.5e-4))  # 目标最大学习率
        min_lr = float(cfg["training"].get("min_lr", 1e-6))      # 训练末尾的最小学习率
        
        # 支持两种配置方式：基于 steps 或基于 epochs
        if "warmup_steps" in cfg["training"]:
            # 基于 steps 的 warmup（优先级更高）
            warmup_steps = cfg["training"]["warmup_steps"]
            print(f"✅ 学习率调度: Warmup({warmup_steps} steps) + Cosine衰减")
        else:
            # 基于 epochs 的 warmup：将 warmup_epochs 转换成 warmup_steps
            warmup_epochs = cfg["training"].get("warmup_epochs", 10)
            warmup_steps = warmup_epochs * steps_per_epoch
            print(f"✅ 学习率调度: Warmup({warmup_epochs} epochs = {warmup_steps} steps) + Cosine衰减")
        
        # 训练总 step 数
        total_steps = total_epochs * steps_per_epoch
        
        def lr_lambda(current_step: int) -> float:
            """给定当前 step，返回学习率缩放因子（相对于 base_lr）。"""
            if current_step < warmup_steps:
                # 线性 warmup：从 0 -> 1
                return current_step / warmup_steps
            else:
                # 余弦衰减：从 base_lr 逐渐衰减到 min_lr
                progress = (current_step - warmup_steps) / (total_steps - warmup_steps)
                # 余弦曲线从 1 -> 0，再线性缩放到 [min_lr, base_lr]
                return (min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))) / base_lr
        
        print(f"   目标LR: {base_lr}, 最小LR: {min_lr}")
        print(f"   总训练steps: {total_steps}, warmup占比: {100*warmup_steps/total_steps:.1f}%")
    else:
        # ---------------------------
        # 模式 2：纯 Cosine，无 warmup
        # ---------------------------
        no_warmup_lr = float(cfg["training"].get("no_warmup_lr", 3.0e-4))  # 起始学习率
        min_lr = float(cfg["training"].get("min_lr", 1e-6))                 # 训练末尾最小 LR
        total_steps = total_epochs * steps_per_epoch
        
        def lr_lambda(current_step: int) -> float:
            """无 warmup 版本的余弦衰减缩放因子。"""
            progress = current_step / total_steps
            return (min_lr + 0.5 * (no_warmup_lr - min_lr) * (1 + math.cos(math.pi * progress))) / no_warmup_lr
        
        print("✅ 学习率调度: Cosine衰减（无Warmup）")
        print(f"   起始LR: {no_warmup_lr}, 最小LR: {min_lr}")
    
    # 使用 LambdaLR 根据 lr_lambda 动态调整学习率
    return LambdaLR(optimizer, lr_lambda)


def extract_intent_vision_features(
    vision_encoder: VisionEncoderType,
    images: torch.Tensor,
    vision_token_mode: str,
    vision_attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """按配置提取意图支路视觉特征。"""
    batch_size, t_sparse, channels, height, width = images.shape
    images_flat = images.reshape(batch_size * t_sparse, channels, height, width)

    if vision_attention_mask is None:
        valid_mask = torch.ones(batch_size * t_sparse, device=images.device, dtype=torch.bool)
    else:
        valid_mask = vision_attention_mask.reshape(batch_size * t_sparse).bool()

    if not valid_mask.any():
        raise ValueError("vision_attention_mask 中没有有效视觉帧，无法提取视觉特征")

    valid_images = images_flat[valid_mask]

    if vision_token_mode == 'cls':
        valid_features = vision_encoder.forward_cls(valid_images)
        vision_flat = valid_features.new_zeros(batch_size * t_sparse, valid_features.shape[-1])
        vision_flat[valid_mask] = valid_features
        return vision_flat.reshape(batch_size, t_sparse, valid_features.shape[-1])

    if vision_token_mode == 'all_patches':
        valid_features = vision_encoder.forward_patches(valid_images)
        vision_flat = valid_features.new_zeros(
            batch_size * t_sparse,
            valid_features.shape[1],
            valid_features.shape[2],
        )
        vision_flat[valid_mask] = valid_features
        return vision_flat.reshape(batch_size, t_sparse, valid_features.shape[1], valid_features.shape[2])

    raise ValueError(f"不支持的 vision_token_mode: {vision_token_mode}")


def load_compatible_state_dict(module: torch.nn.Module, state_dict: dict, description: str) -> tuple[list[str], list[str]]:
    """仅加载名称和 shape 都匹配的参数，避免切换结构时直接报错。"""
    module_state = module.state_dict()
    compatible_state = {}
    skipped_missing = []
    skipped_shape = []

    for key, value in state_dict.items():
        if key not in module_state:
            skipped_missing.append(key)
            continue
        if module_state[key].shape != value.shape:
            skipped_shape.append(key)
            continue
        compatible_state[key] = value

    missing_keys, unexpected_keys = module.load_state_dict(compatible_state, strict=False)

    if skipped_missing:
        print(f"  ⚠️ {description} 中以下键在当前模型不存在，已跳过: {skipped_missing[:10]}{'...' if len(skipped_missing) > 10 else ''}")
    if skipped_shape:
        print(f"  ⚠️ {description} 中以下键 shape 不匹配，已跳过: {skipped_shape[:10]}{'...' if len(skipped_shape) > 10 else ''}")

    return missing_keys, unexpected_keys


def train_one_epoch(
    model: ModelType,
    vision_encoder: VisionEncoderType,
    train_loader: TrainLoaderType,
    optimizer: OptimizerType,
    scheduler: SchedulerType,
    scaler: ScalerType,
    epoch: int,
    config: FullConfig,
    writer: WriterType,
    global_step: list[int],
    device: DeviceType,
    use_wandb: bool = False,
    finetune_dino: bool = False,
) -> float:
    """训练一个 epoch。
    
    关键点：
    - vision_encoder 冻结，仅提取视觉特征
    - model 只训练 MAE 相关模块（由 setup_stage1_training 控制）
    - 使用 AMP（bfloat16/float16）进行混合精度训练
    - 使用 DataCollator 做动态 padding，因此 batch 已经对齐为 tensor 格式

    参数说明简要：
    - model: DexterousMappingRunner 实例
    - vision_encoder: DINOv3VisionEncoder，处于 eval/冻结状态
    - train_loader: 训练 DataLoader
    - optimizer, scheduler, scaler: 优化器、LR 调度器与混合精度 scaler
    - epoch: 当前 epoch 编号（从 0 开始）
    - config: 完整配置字典
    - writer: TensorBoard SummaryWriter
    - global_step: list 包裹的全局 step 计数器，用于在函数内原位更新
    - device: 训练设备（cuda/cpu）
    - use_wandb: 是否启用 WandB 记录
    
    返回：
    - float: 当前 epoch 的平均 loss
    """
    model.train()
    # finetune_dino=True 时 vision_encoder 已注入 LoRA，调用 train() 会启用 LoRA dropout
    # finetune_dino=False 时 vision_encoder 内部 train() 会被 _set_frozen 覆盖为 eval
    if finetune_dino:
        vision_encoder.train()
    else:
        vision_encoder.eval()
    
    # 获取 AMP 与梯度累积配置
    use_amp = config["training"].get("use_amp", True)
    amp_dtype_str = config["training"].get("amp_dtype", "bfloat16")
    amp_dtype = torch.bfloat16 if amp_dtype_str == "bfloat16" else torch.float16
    accumulation_steps = int(config["training"].get("gradient_accumulation_steps", 1))
    vision_token_mode = model.intent_branch.vision_token_mode

    batch_sampler = getattr(train_loader, "batch_sampler", None)
    if batch_sampler is not None and hasattr(batch_sampler, "set_epoch"):
        batch_sampler.set_epoch(epoch)
    
    total_loss = 0.0
    acc_loss_for_log = 0.0
    acc_count = 0
    # tqdm 用于显示当前 epoch 内的 batch 进度
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
    
    for batch_idx, batch in enumerate(pbar):
        # ---------------------------
        # 1. 取出 batch 中的数据并移动到目标设备
        # ---------------------------
        # demo_vision_features: [B, T_sparse, 3, H, W]
        demo_images = batch["demo_vision_features"].to(device)
        # demo_action: [B, T, action_dim]，action_dim 为动作维度（324双手或162单手）
        demo_action = batch["demo_action"].to(device)
        # valid_mask: [B, T, action_dim]，为 1 的位置表示真实有效的 DoF
        valid_mask = batch["valid_mask"].to(device)
        # attention_mask: [B, T]，为 1 的位置表示真实时间步（用于 padding）
        attention_mask = batch["attention_mask"].to(device)
        # vision_attention_mask: [B, T_sparse]，为 1 的位置表示真实视觉帧
        vision_attention_mask = batch["vision_attention_mask"].to(device)
        
        # ---------------------------
        # 2. 数据异常检查：避免 NaN/Inf 破坏训练
        # ---------------------------
        if torch.isnan(demo_images).any() or torch.isnan(demo_action).any():
            print(f"\n⚠️ 跳过batch {batch_idx}: 数据包含NaN")
            continue
        
        if torch.isinf(demo_images).any() or torch.isinf(demo_action).any():
            print(f"\n⚠️ 跳过batch {batch_idx}: 数据包含Inf")
            continue
        
        # ---------------------------
        # 3. 前向传播（视觉特征提取 + MAE 损失）
        # ---------------------------
        # 使用 AMP 自动混合精度，减少显存占用并加速
        with autocast(device_type='cuda', enabled=use_amp, dtype=amp_dtype):
            if finetune_dino:
                # 微调模式：允许梯度传回 DINOv3
                demo_vision = extract_intent_vision_features(
                    vision_encoder,
                    demo_images,
                    vision_token_mode,
                    vision_attention_mask,
                )
            else:
                with torch.no_grad():
                    demo_vision = extract_intent_vision_features(
                        vision_encoder,
                        demo_images,
                        vision_token_mode,
                        vision_attention_mask,
                    )
            
            # (2) 构造损失掩码 combined_mask
            #     - valid_mask: 对应动作维度上真实的关节/ DoF
            #     - attention_mask: 对应时间维上真实的帧
            #     二者相乘后，只在既是有效时间、又是有效关节的位置计算 MAE（仅会保留1 * 1 = 1的部分，一旦有位置等于0这个位置的loss就计算不了）
            combined_mask = valid_mask * attention_mask.unsqueeze(-1)  # [B, T, action_dim]
            
            # (3) 调用模型的 Stage-1 损失计算接口
            loss_dict = model.compute_loss_stage1(
                demo_vision,
                demo_action,
                combined_mask,
                mask_ratio=config["training"]["mask_ratio"],  # 时间维掩码比例
                vision_attention_mask=vision_attention_mask,
            )
            loss = loss_dict['loss']
            
            # (4) 再做一次 NaN/Inf 检查，以防损失异常
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"\n⚠️ 检浛到NaN/Inf! Epoch {epoch+1}, Batch {batch_idx}")
                print(f"  demo_vision: min={demo_vision.min():.4f}, max={demo_vision.max():.4f}, has_nan={torch.isnan(demo_vision).any()}")
                print(f"  demo_action: min={demo_action.min():.4f}, max={demo_action.max():.4f}, has_nan={torch.isnan(demo_action).any()}")
                print(f"  combined_mask: sum={combined_mask.sum()}, has_nan={torch.isnan(combined_mask).any()}")
                print(f"  loss: {loss.item()}")
                # 直接跳过该 batch，避免污染梯度
                continue
        
        # ---------------------------
        # 4. 梯度累积与反向传播
        # ---------------------------
        # 梯度累积：loss 按步数缩放，使累积后梯度等价于大 batch
        scaled_loss = loss / accumulation_steps
        scaler.scale(scaled_loss).backward()
        
        acc_loss_for_log += loss.item()
        acc_count += 1
        
        # 每 accumulation_steps 个 batch 或 epoch 末执行一次参数更新
        is_accumulation_done = (acc_count == accumulation_steps)
        is_last_batch = (batch_idx == len(train_loader) - 1)
        should_step = is_accumulation_done or is_last_batch
        
        if should_step and acc_count > 0:
            # 梯度裁剪（在 unscale 之后）
            if config["training"]["grad_clip"] > 0:
                scaler.unscale_(optimizer)
                clip_params = list(filter(lambda p: p.requires_grad, model.parameters()))
                if finetune_dino:
                    clip_params = clip_params + list(filter(lambda p: p.requires_grad, vision_encoder.parameters()))
                torch.nn.utils.clip_grad_norm_(
                    clip_params,
                    config["training"]["grad_clip"],
                )
            
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()
            global_step[0] += 1
            
            # 记录本次累积的平均 loss
            avg_acc_loss = acc_loss_for_log / acc_count
            total_loss += acc_loss_for_log
            acc_loss_for_log = 0.0
            acc_count = 0
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f"{avg_acc_loss:.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.6f}",
            })
            
            # 按 step 写入 TensorBoard / WandB
            if global_step[0] % config["training"]["log_freq"] == 0:
                writer.add_scalar(
                    'Learning_Rate',
                    optimizer.param_groups[0]['lr'],
                    global_step[0],
                )
                writer.add_scalar(
                    'Loss_per_Batch/train',
                    avg_acc_loss,
                    global_step[0],
                )
                if use_wandb and WANDB_AVAILABLE:
                    wandb.log({
                        'global_step': global_step[0],
                        'train/loss_step': avg_acc_loss,
                        'train/lr': optimizer.param_groups[0]['lr'],
                        'progress/epoch': epoch,
                    })
        else:
            # 未到累积步数，仅更新进度条
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{acc_count}/{accumulation_steps}",
            })
    
    # 返回当前 epoch 的平均 loss
    avg_loss = total_loss / len(train_loader)
    return avg_loss


@torch.no_grad()
def validate(
    model: ModelType,
    vision_encoder: VisionEncoderType,
    val_loader: ValLoaderType,
    config: FullConfig,
    device: DeviceType
) -> float:
    """在验证集上评估当前模型性能。

    特点：
    - 与训练阶段类似，同样通过 vision_encoder 提取视觉特征
    - 关闭梯度与优化，仅前向计算 loss
    - 使用相同的 mask 策略，保证训练/验证的一致性
    
    参数：
    - model: DexterousMappingRunner 实例
    - vision_encoder: DINOv3VisionEncoder，处于 eval/冻结状态
    - val_loader: 验证 DataLoader
    - config: 完整配置字典
    - device: 训练设备（cuda/cpu）
    
    返回：
    - float: 验证集上的平均 loss
    """
    model.eval()
    vision_encoder.eval()
    vision_token_mode = model.intent_branch.vision_token_mode
    
    # 验证阶段也可以使用 AMP，以提升推理速度
    use_amp = config["training"].get("use_amp", True)
    amp_dtype_str = config["training"].get("amp_dtype", "bfloat16")
    amp_dtype = torch.bfloat16 if amp_dtype_str == "bfloat16" else torch.float16
    
    total_loss = 0.0
    pbar = tqdm(val_loader, desc="Validation")
    
    for batch in pbar:
        # 已经 padding 好的 batch
        demo_images = batch["demo_vision_features"].to(device)  # [B, T_sparse, 3, H, W]
        demo_action = batch["demo_action"].to(device)           # [B, T, 162]
        valid_mask = batch["valid_mask"].to(device)             # [B, T, 162]
        attention_mask = batch["attention_mask"].to(device)     # [B, T]
        vision_attention_mask = batch["vision_attention_mask"].to(device)  # [B, T_sparse]
        
        # 与 train_one_epoch 同样的视觉特征提取与损失计算逻辑
        with autocast(device_type='cuda', enabled=use_amp, dtype=amp_dtype):
            demo_vision = extract_intent_vision_features(
                vision_encoder,
                demo_images,
                vision_token_mode,
                vision_attention_mask,
            )
            
            # 结合 attention_mask 和 valid_mask，只在真实数据位置计算 loss
            combined_mask = valid_mask * attention_mask.unsqueeze(-1)
            
            loss_dict = model.compute_loss_stage1(
                demo_vision,
                demo_action,
                combined_mask,
                mask_ratio=config["training"]["mask_ratio"],
                vision_attention_mask=vision_attention_mask,
            )
            loss = loss_dict['loss']
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    avg_loss = total_loss / len(val_loader)
    return avg_loss


def train_stage1(args: argparse.Namespace) -> None:
    """Stage-1 主训练入口函数。

    流程概览：
    1. 读取配置（YAML）并设置随机种子
    2. 创建输出目录、日志记录工具（TensorBoard & 可选的 WandB）
    3. 构建视觉编码器 DINOv3 与主模型 DexterousMappingRunner
    4. 构建 LeRobot 多任务数据集与对应 DataLoader
    5. 配置优化器、学习率调度器与 AMP scaler
    6. 进入训练循环：train_one_epoch + validate
    7. 周期性保存 epoch 检查点，并实时保存最佳模型与最终模型
    """
    install_termination_signal_handlers()
    # ---------------------------
    # 1. 读取配置
    # ---------------------------
    with open(args.config_path, "r") as fp:
        config = cast(FullConfig, yaml.safe_load(fp))
    
    print("=" * 80)
    print("Stage-1 MAE训练: LeRobot数据格式")
    print("=" * 80)
    
    # 设置随机种子，确保结果尽量可复现
    torch.manual_seed(config.get("seed", 42))
    np.random.seed(config.get("seed", 42))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.get("seed", 42))
    
    # 创建输出目录（用于保存 checkpoint、日志等）
    os.makedirs(args.output_dir, exist_ok=True)
    
    # ---------------------------
    # 2. 设备选择
    # ---------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # ---------------------------
    # 3. 初始化 WandB（可选）
    # ---------------------------
    use_wandb = args.use_wandb and WANDB_AVAILABLE
    if use_wandb:
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config={
                **config,
                "output_dir": args.output_dir,
                "num_workers": args.dataloader_num_workers,
            },
            dir=args.output_dir,
        )
        register_wandb_run(wandb_run, wandb)
        # 配置图表 x 轴：step 级用 global_step，epoch 级用 epoch（train/val 同图）
        wandb.define_metric("global_step")
        wandb.define_metric("train/lr", step_metric="global_step")
        wandb.define_metric("train/loss_step", step_metric="global_step")
        wandb.define_metric("progress/epoch", step_metric="global_step")
        wandb.define_metric("epoch")
        wandb.define_metric("loss_epoch/train", step_metric="epoch")
        wandb.define_metric("loss_epoch/val", step_metric="epoch")
        print(f"✅ WandB已初始化: {args.wandb_project}/{args.wandb_run_name}")
    elif args.use_wandb and not WANDB_AVAILABLE:
        # 用户想用 WandB，但本地环境中未安装，给出提示
        print("⚠️ WandB未安装，将只使用TensorBoard")
        use_wandb = False
    else:
        # 默认只启用 TensorBoard
        use_wandb = False
        print("使用TensorBoard进行监控")

    # ---------------------------
    # 4. 创建 DINOv3 视觉编码器（意图支路，可 LoRA 微调）
    # ---------------------------
    print("\n创建DINOv3视觉编码器（意图支路）...")
    finetune_dino_cfg = config["training"].get("finetune_dinov3", {})
    finetune_dino = finetune_dino_cfg.get("enabled", False)
    vision_encoder = DINOv3VisionEncoder(
        model_name="dinov3_vitb16",
        pretrained_path=config.get("dinov3_weights"),
        freeze=True,  # 始终先冻结，LoRA 注入后自动管理梯度
    )
    vision_encoder = vision_encoder.to(device)
    
    if finetune_dino:
        lora_r = int(finetune_dino_cfg.get("lora_r", 8))
        lora_alpha = int(finetune_dino_cfg.get("lora_alpha", 16))
        lora_dropout = float(finetune_dino_cfg.get("lora_dropout", 0.0))
        print(f"  注入 LoRA: r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}")
        vision_encoder.apply_lora(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        print("✅ DINOv3意图支路 LoRA 微调已启用")
    else:
        print("ℹ️  DINOv3意图支路冻结（未启用finetune_dinov3）")
    
    # ---------------------------
    # 5. 创建主模型 DexterousMappingRunner
    # ---------------------------
    print("\n创建模型...")
    model = DexterousMappingRunner(
        action_dim=config["common"]["action_dim"],           # 动作维度（例如 162）
        pred_horizon=config["common"]["pred_horizon"],       # 预测时间步长度
        config=config["model"],                               # 模型结构配置
        vision_dim=config["model"]["vision_dim"],           # 视觉特征维度（需与 DINOv3 输出对齐）
        intent_cond_len=config["model"]["intent_cond_len"], # 意图条件 token 序列长度
        vision_cond_len=config["model"]["vision_cond_len"], # 视觉条件 token 序列长度
        proprio_dim=config["model"]["proprio_dim"],         # 本体感知（proprioception）维度
        dtype=torch.float32,
    )
    model = model.to(device)
    print(f"意图支路视觉token模式: {model.intent_branch.vision_token_mode}")
    print(f"意图支路融合方式: {model.intent_branch.fusion_type}")
    
    # 设置 Stage-1 训练模式：
    # 仅开启意图支路相关模块的梯度，关闭与 DiT / 执行主体条件相关的部分
    model.setup_stage1_training()
    
    # 统计模型参数量，方便查看训练规模
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"可训练参数: {trainable_params:,} / {total_params:,}")

    # ---------------------------
    # 6. 创建数据集与 DataLoader
    # ---------------------------
    print("\n创建数据集...")
    dataset_paths = config["dataset"]["dataset_paths"]
    
    print("注意: 数据集将优先使用 train_val_split.json 文件进行划分")
    print("      如果文件不存在，将使用随机划分")
    
    statistics_path = config["dataset"].get("statistics_path")
    action_normalizer_representation = resolve_action_normalizer_representation(config["dataset"])
    if statistics_path:
        print(f"✅ 将使用配置中的 action normalizer: {statistics_path}")
    else:
        print("ℹ️  未配置 action normalizer，训练集初始化时将自动拟合 absolute quantile stats")
    print(f"📐 Action normalizer representation: {action_normalizer_representation}")
    
    # 读取缓存配置
    video_cache_size = config["dataset"].get("video_cache_size", 512)
    parquet_cache_size = config["dataset"].get(
        "parquet_cache_size",
        config["dataset"].get("parquet_cache _size", 20),
    )
    if "parquet_cache _size" in config["dataset"] and "parquet_cache_size" not in config["dataset"]:
        print("⚠️ 检测到配置键 `parquet_cache _size`，已按 `parquet_cache_size` 兼容读取")

    augmentation_cfg = config["dataset"].get("augmentation", {})
    train_augment = bool(augmentation_cfg.get("enabled", False))
    if train_augment:
        print("✅ Stage-1 训练集启用 episode 级增强")
    else:
        print("ℹ️  Stage-1 训练集未启用数据增强")
    
    # MultiTaskLeRobotDataset：支持多数据集/多任务的 LeRobot 格式
    # stage='stage1' 表示以 episode 为单位采样，不做滑窗
    train_dataset = MultiTaskLeRobotDataset(
        dataset_paths=dataset_paths,
        sparse_sample_rate=config["dataset"]["sparse_sample_rate"],  # 稀疏采样率（时间下采样）
        image_size=config["common"]["image_size"],                # 图像输入大小
        split='train',
        val_ratio=config["dataset"]["val_ratio"],                  # 训练/验证划分比例（如 0.1）
        stage='stage1',                                              # Stage-1: 一个 episode 为一个样本
        augment=train_augment,
        augmentation_config=augmentation_cfg,
        video_cache_size=video_cache_size,                          # 视频帧缓存大小
        parquet_cache_size=parquet_cache_size,                      # parquet缓存大小
        statistics_path=statistics_path,
        action_normalizer_representation=action_normalizer_representation,
        auto_fit_normalizer=config["dataset"].get("auto_fit_normalizer", True),
        normalizer_max_samples=config["dataset"].get("normalizer_max_samples", 200_000),
    )
    preprocess_stats = getattr(train_dataset, "preprocess_stats", None)
    
    val_dataset = MultiTaskLeRobotDataset(
        dataset_paths=dataset_paths,
        sparse_sample_rate=config["dataset"]["sparse_sample_rate"],
        image_size=config["common"]["image_size"],
        split='val',                                                 # 验证划分
        val_ratio=config["dataset"]["val_ratio"],
        stage='stage1',
        augment=False,                                   # 验证集禁止增强
        parquet_cache_size=parquet_cache_size,                      # parquet缓存大小
        preprocess_stats=preprocess_stats,                          # 全局归一化统计量
        statistics_path=None,
        action_normalizer_representation=action_normalizer_representation,
        auto_fit_normalizer=False,
        normalizer_max_samples=config["dataset"].get("normalizer_max_samples", 200_000),
    )
    checkpoint_action_normalizer = (
        action_normalizer_metadata(preprocess_stats)
        if preprocess_stats is not None
        else None
    )
    
    # DataCollatorForHumanDemo 负责对不等长 episode 做 padding，对齐成 batch tensor
    data_collator = DataCollatorForHumanDemo()
    
    # 从配置文件读取 DataLoader 参数（若未配置，则退回到命令行参数/默认值）
    max_num_workers = config["dataset"].get("max_num_workers")
    num_workers = cap_num_workers(
        int(config["dataset"].get("num_workers", args.dataloader_num_workers)),
        max_num_workers,
        label="[legacy:stage1]",
    )
    pin_memory = config["dataset"].get("pin_memory", True)
    # persistent_workers 仅在 num_workers > 0 时有效，可提升多轮 epoch 的加载效率
    persistent_workers = config["dataset"].get("persistent_workers", True) if num_workers > 0 else False
    prefetch_factor = config["dataset"].get("prefetch_factor", 2) if num_workers > 0 else None
    
    print("\nDataLoader配置:")
    print(f"  num_workers: {num_workers}")
    print(f"  pin_memory: {pin_memory}")
    print(f"  persistent_workers: {persistent_workers}")
    print(f"  prefetch_factor: {prefetch_factor}")

    bucket_cfg = config["dataset"].get("length_bucket", {})
    bucket_enabled = bucket_cfg.get("enabled", True)
    bucket_size_multiplier = int(bucket_cfg.get("bucket_size_multiplier", 50))

    train_batch_sampler = None
    if bucket_enabled:
        train_episode_lengths = train_dataset.get_episode_lengths()
        train_batch_sampler = EpisodeLengthBucketBatchSampler(
            lengths=train_episode_lengths,
            batch_size=config["training"]["batch_size"],
            drop_last=True,
            shuffle=True,
            bucket_size_multiplier=bucket_size_multiplier,
            seed=int(config.get("seed", 42)),
        )
        print(f"  length_bucket: 启用 (bucket_size_multiplier={bucket_size_multiplier})")
    else:
        print("  length_bucket: 禁用")
    
    # 训练集 DataLoader：
    # - 默认启用长度分桶，减少长短 episode 混 batch 带来的 padding 浪费
    # - drop_last=True 避免最后一个不完整 batch 影响吞吐稳定性
    train_loader_kwargs: dict[str, Any] = {
        "dataset": train_dataset,
        "collate_fn": data_collator,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
        "prefetch_factor": prefetch_factor,
    }
    if train_batch_sampler is not None:
        train_loader_kwargs["batch_sampler"] = train_batch_sampler
    else:
        train_loader_kwargs["batch_size"] = config["training"]["batch_size"]
        train_loader_kwargs["shuffle"] = True
        train_loader_kwargs["drop_last"] = True
    train_dataloader = register_dataloader(DataLoader(**train_loader_kwargs))
    
    # 验证集 DataLoader：
    # - shuffle=False 保持验证结果可复现
    # - drop_last=False 保留所有验证样本
    val_dataloader = register_dataloader(
        DataLoader(
            val_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            collate_fn=data_collator,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )
    )
    
    grad_accum = int(config["training"].get("gradient_accumulation_steps", 1))
    effective_steps_per_epoch = (len(train_dataloader) + grad_accum - 1) // grad_accum
    print(f"\n训练集: {len(train_dataset)} episodes, {len(train_dataloader)} 批次")
    print(f"验证集: {len(val_dataset)} episodes, {len(val_dataloader)} 批次")
    print("注意: 一个episode为一个样本，不进行滑窗切分")
    if grad_accum > 1:
        print(f"梯度累积: {grad_accum} 步/更新, 有效batch_size={config['training']['batch_size']*grad_accum}, 每epoch约{effective_steps_per_epoch}次参数更新")

    # ---------------------------
    # 7. 构建优化器与学习率调度器
    # ---------------------------
    enable_warmup = config["training"].get("enable_warmup", True)
    if enable_warmup:
        initial_lr = float(config["training"].get("base_lr", 1.5e-4))
    else:
        initial_lr = float(config["training"].get("no_warmup_lr", 3.0e-4))
    
    # 构建参数组：LoRA 参数使用独立的（通常更小的）学习率
    param_groups: list[dict[str, Any]] = [
        {
            "params": list(filter(lambda p: p.requires_grad, model.parameters())),
            "lr": initial_lr,
        }
    ]
    if finetune_dino:
        dino_lr_scale = float(finetune_dino_cfg.get("lr_scale", 0.1))
        dino_lr = initial_lr * dino_lr_scale
        # 只优化 LoRA A/B 参数（requires_grad=True），原始权重已被 peft 冻结
        lora_params = list(filter(lambda p: p.requires_grad, vision_encoder.parameters()))
        param_groups.append({
            "params": lora_params,
            "lr": dino_lr,
        })
        print(f"\n  DINOv3 LoRA参数数量: {sum(p.numel() for p in lora_params):,}")
        print(f"  DINOv3 LoRA学习率: {dino_lr} (scale={dino_lr_scale})")
    
    optimizer = optim.AdamW(
        param_groups,
        weight_decay=float(config["training"].get("weight_decay", 0.05)),
    )
    
    print("\n优化器配置:")
    print(f"  初始学习率: {initial_lr}")
    print(f"  Weight decay: {config['training']['weight_decay']}")
    
    # 基于有效优化步数创建学习率调度器（梯度累积时每 accumulation_steps 个 batch 才更新一次）
    print("\n配置学习率调度器...")
    scheduler = create_learning_rate_scheduler(optimizer, config, effective_steps_per_epoch)

    # ---------------------------
    # 8. AMP（自动混合精度）相关配置
    # ---------------------------
    use_amp = config["training"].get("use_amp", True)
    if isinstance(use_amp, str):
        use_amp = use_amp.lower() == "true"
    amp_dtype = config["training"].get("amp_dtype", "bfloat16")
    # bfloat16 数值范围与 FP32 相同，无需 GradScaler；继续缩放反而容易导致步更新被跳过。
    scaler_enabled = use_amp and str(amp_dtype).lower() != "bfloat16"
    scaler = GradScaler(device='cuda', enabled=scaler_enabled)
    
    print("\n混合精度训练配置:")
    print(f"  启用AMP: {use_amp}")
    print(f"  AMP dtype: {amp_dtype}")
    print(f"  GradScaler: {'启用' if scaler_enabled else '禁用'}")

    # ---------------------------
    # 8.5. 从检查点恢复训练（可选）
    # ---------------------------
    start_epoch = 0
    global_step = [0]
    best_val_loss = float('inf')
    
    if args.resume is not None:
        resume_path = args.resume
    else:
        resume_path = config["training"].get("resume", None)
    
    if resume_path is not None:
        if not os.path.isfile(resume_path):
            print(f"⚠️ 检查点文件不存在: {resume_path}，将从头开始训练")
        else:
            print(f"\n从检查点恢复训练: {resume_path}")
            checkpoint = torch.load(resume_path, map_location=device)
            
            # 恢复模型权重（仅意图支路）
            intent_state = checkpoint['model_state_dict']
            missing_keys, unexpected_keys = load_compatible_state_dict(
                model,
                intent_state,
                description="Stage-1 checkpoint",
            )
            if missing_keys:
                print(f"  ⚠️ 模型权重中有缺失的键（共{len(missing_keys)}个，非意图支路参数属正常）")
            if unexpected_keys:
                print(f"  ⚠️ 模型权重中有多余的键: {unexpected_keys}")
            
            # 恢复 DINOv3 LoRA adapter 权重（如果存在）
            if finetune_dino and 'intent_dinov3_lora_state_dict' in checkpoint:
                vision_encoder.load_lora_state_dict(checkpoint['intent_dinov3_lora_state_dict'])
                print(f"  ✅ 已恢复DINOv3意图支路 LoRA adapter 权重")
            
            # 恢复优化器状态
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # 恢复调度器状态（包含 last_epoch / _step_count，可还原当时的 LR）
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            # 恢复训练进度
            start_epoch = checkpoint['epoch'] + 1
            global_step[0] = checkpoint.get('global_step', 0)
            best_val_loss = checkpoint.get('val_loss', float('inf'))
            
            # 将优化器中各参数组的 LR 对齐到调度器恢复后对应的值
            # scheduler.get_last_lr() 返回上一次 step() 后的 LR 列表
            resumed_lrs = scheduler.get_last_lr()
            for pg, lr in zip(optimizer.param_groups, resumed_lrs):
                pg['lr'] = lr
            
            print(f"  ✅ 恢复成功: 从 epoch {start_epoch} 继续训练")
            print(f"  已完成 global_step: {global_step[0]}")
            print(f"  恢复后学习率: {optimizer.param_groups[0]['lr']:.6f}")
            print(f"  历史最佳 val_loss: {best_val_loss:.4f}")

    # ---------------------------
    # 9. TensorBoard 日志目录
    # ---------------------------
    if "tensorboard_dir" in config["training"]:
        # 如果配置中指定了 tensorboard_dir，则统一写入该目录
        tensorboard_dir = config["training"]["tensorboard_dir"]
        os.makedirs(tensorboard_dir, exist_ok=True)
    else:
        # 否则默认写到 logs/tensorboard，避免继续使用 runs/ 或训练输出目录。
        tensorboard_dir = os.path.join("logs", "tensorboard", "stage1_lerobot")
        os.makedirs(tensorboard_dir, exist_ok=True)
    
    writer = register_writer(SummaryWriter(tensorboard_dir))
    print(f"\nTensorBoard日志目录: {tensorboard_dir}")

    # ---------------------------
    # 10. 训练主循环
    # ---------------------------
    print("\n开始训练...")
    
    for epoch in range(start_epoch, config["training"]["epochs"]):
        print(f"\n{'=' * 80}")
        print(f"Epoch {epoch+1}/{config['training']['epochs']}")
        print(f"{'=' * 80}")
        
        # --- 训练阶段 ---
        train_loss = train_one_epoch(
            model,
            vision_encoder,
            train_dataloader,
            optimizer,
            scheduler,
            scaler,
            epoch,
            config,
            writer,
            global_step,
            device,
            use_wandb,
            finetune_dino=finetune_dino,
        )
        
        # --- 验证阶段 ---
        val_loss = validate(model, vision_encoder, val_dataloader, config, device)
        
        # --- 记录 epoch 级别的指标 ---
        _ = writer.add_scalars(
            'Loss_per_Epoch',
            {
                'train': train_loss,
                'val': val_loss,
            },
            epoch,
        )
        
        # WandB 记录 epoch 级别指标，loss_epoch/* 使用 epoch 为 x 轴，train/val 同图
        if use_wandb and WANDB_AVAILABLE:
            wandb.log({
                'epoch': epoch,
                'loss_epoch/train': train_loss,
                'loss_epoch/val': val_loss,
            })
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # ---------------------------
        # 11. 周期性保存 epoch 检查点
        # ---------------------------
        if (epoch + 1) % config["training"]["save_freq"] == 0:
            checkpoint_dir = config["training"].get("checkpoint_dir", args.output_dir)
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(
                checkpoint_dir,
                f'checkpoint_epoch_{epoch+1}.pth',
            )
            
            # Stage-1 只保存意图支路的权重，避免保存未训练模块的随机参数
            model_state_dict = model.state_dict()
            intent_branch_state = {k: v for k, v in model_state_dict.items() if k.startswith('intent_branch.')}
            
            ckpt: dict[str, Any] = {
                'epoch': epoch,
                'model_state_dict': intent_branch_state,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'global_step': global_step[0],
                'action_normalizer': checkpoint_action_normalizer,
            }
            if finetune_dino:
                ckpt['intent_dinov3_lora_state_dict'] = vision_encoder.get_lora_state_dict()
            
            torch.save(ckpt, checkpoint_path)
            print(f"  ✅ 检查点已保存: {checkpoint_path}")
            print(f"     保存了 {len(intent_branch_state)} 个意图支路参数")
            if finetune_dino:
                print(f"     同时保存了DINOv3意图支路 LoRA adapter 权重")
        
        # ---------------------------
        # 12. 维护最佳模型（按最小验证 loss）
        # ---------------------------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_dir = config["training"].get("checkpoint_dir", args.output_dir)
            os.makedirs(checkpoint_dir, exist_ok=True)
            best_checkpoint_path = os.path.join(checkpoint_dir, 'best_checkpoint.pth')
            
            model_state_dict = model.state_dict()
            intent_branch_state = {k: v for k, v in model_state_dict.items() if k.startswith('intent_branch.')}
            
            best_ckpt: dict[str, Any] = {
                'epoch': epoch,
                'model_state_dict': intent_branch_state,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'global_step': global_step[0],
                'action_normalizer': checkpoint_action_normalizer,
            }
            if finetune_dino:
                best_ckpt['intent_dinov3_lora_state_dict'] = vision_encoder.get_lora_state_dict()
            
            torch.save(best_ckpt, best_checkpoint_path)
            print(f"  ✅ 最佳模型已保存: {best_checkpoint_path} (val_loss={best_val_loss:.4f})")
            print(f"     保存了 {len(intent_branch_state)} 个意图支路参数")
            if finetune_dino:
                print(f"     同时保存了DINOv3意图支路 LoRA adapter 权重")
    
    # ---------------------------
    # 13. 训练结束，保存最终模型
    # ---------------------------
    checkpoint_dir = config["training"].get("checkpoint_dir", args.output_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)
    final_checkpoint_path = os.path.join(checkpoint_dir, 'final_checkpoint.pth')
    
    model_state_dict = model.state_dict()
    intent_branch_state = {k: v for k, v in model_state_dict.items() if k.startswith('intent_branch.')}
    
    final_ckpt: dict[str, Any] = {
        'epoch': config["training"]["epochs"] - 1,
        'model_state_dict': intent_branch_state,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'global_step': global_step[0],
        'action_normalizer': checkpoint_action_normalizer,
    }
    if finetune_dino:
        final_ckpt['intent_dinov3_lora_state_dict'] = vision_encoder.get_lora_state_dict()
    
    torch.save(final_ckpt, final_checkpoint_path)
    
    print("\n" + "=" * 80)
    print("训练完成！")
    print(f"最终检查点: {final_checkpoint_path}")
    print(f"最佳验证loss: {best_val_loss:.4f}")
    print("=" * 80)
    
    writer.close()
    
    # 关闭 WandB 会话
    if use_wandb:
        wandb.finish()
        print("✅ WandB会话已关闭")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    常用参数：
    - --config_path: 配置文件路径
    - --output_dir: 输出目录（保存 checkpoint 与日志）
    - --dataloader_num_workers: DataLoader 的工作进程数
    - --resume: 预留参数，后续可扩展为从 checkpoint 恢复训练
    - --use_wandb / --wandb_project / --wandb_run_name: WandB 相关配置
    
    返回：
    - argparse.Namespace: 解析后的命令行参数
    """
    parser = argparse.ArgumentParser(description="Stage-1: 意图支路MAE训练 (LeRobot)")
    _=parser.add_argument("--config_path", type=str, default="configs/train/stage1_lerobot_config.yaml",
                        help="配置文件路径")
    _=parser.add_argument("--output_dir", type=str, default="outputs/stage1_lerobot",
                        help="输出目录")
    _=parser.add_argument("--log_dir", type=str, default="logs",
                        help="终端训练日志目录")
    _=parser.add_argument("--no_log_file", action="store_true",
                        help="不将终端输出镜像写入logs目录")
    _=parser.add_argument("--dataloader_num_workers", type=int, default=4,
                        help="DataLoader工作进程数")
    _=parser.add_argument("--resume", type=str, default=None,
                        help="从检查点恢复训练（当前未使用，预留接口）")
    
    # WandB 配置
    _=parser.add_argument("--use_wandb", action="store_true",
                        help="是否使用WandB进行监控")
    _=parser.add_argument("--wandb_project", type=str, default="dexterous-mae-stage1",
                        help="WandB项目名称")
    _=parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="WandB运行名称")
    
    return parser.parse_args()


if __name__ == "__main__":
    # 解析命令行参数并启动训练
    args = parse_args()
    from train.common.terminal_logging import tee_terminal_to_log

    with tee_terminal_to_log(
        log_dir=args.log_dir,
        prefix="legacy_stage1",
        enabled=not args.no_log_file,
    ):
        train_stage1(args)
