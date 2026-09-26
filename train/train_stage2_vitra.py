#!/usr/bin/env python
# coding=utf-8
"""
Stage-2: 整体模型预训练 (VITRA数据集)

功能:
- 在VITRA人手数据上进行跨主体片段交叉训练
- 训练DiT扩散策略
- 加载Stage-1的意图支路权重
- 使用文本信息确认同一任务进行交叉组合

训练策略:
- 冻结: DINOv3视觉骨干 + MAE Encoder
- 训练: DiT + Query Pooling + Actor Vision MLP
- 学习率: 正常学习率(3e-4)

使用方法:
    python train/train_stage2_vitra.py --config configs/train/stage2_vitra_config.yaml
"""

import argparse
import os
import random
import sys
import time
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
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
    print("警告: wandb未安装,将只使用TensorBoard")

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.dexterous_mapping_runner import (
    DexterousMappingRunner,
    compute_stage2_velocity_loss_metrics,
)
from models.multimodal_encoder.dinov3_encoder import DINOv3VisionEncoder
from models.ema_model import EMAModel
from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset, DataCollatorForStage2
from dataset.action_preprocessing import resolve_action_normalizer_representation
import dataset.lerobot_dataset as _lerobot_ds_module
from train.common.runtime_cleanup import (
    cap_num_workers,
    install_termination_signal_handlers,
    register_dataloader,
    register_wandb_run,
    register_writer,
)


def worker_init_fn(worker_id):
    """DataLoader worker初始化函数，用于设置decord"""
    # 限制每个 worker 的 CPU 并行度，避免多进程 DataLoader 彼此争抢线程导致抖动
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(0)
    except ImportError:
        pass


# ============= DINOv3 ImageNet 归一化常量 =============
# 延迟类型转换优化：图像在 DataLoader 中保持 uint8 格式（lerobot_dataset.py 不做 /255）
# /255.0 + ImageNet 归一化均在 GPU 侧执行，节省 CPU->GPU 传输带宽和预取队列内存占用
DINOV3_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DINOV3_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_DINOV3_NORM_CACHE = {}


class StepProfiler:
    """轻量级 step profiler，用于定位 DataLoader / H2D / 前后向的耗时分布。"""

    def __init__(self, config, writer=None, use_wandb=False):
        profiler_cfg = config.get("training", {}).get("step_profiler", {})
        self.enabled = bool(profiler_cfg.get("enabled", False))
        self.profile_freq = max(1, int(profiler_cfg.get("profile_freq", 50)))
        self.warmup_steps = max(0, int(profiler_cfg.get("warmup_steps", 5)))
        self.sync_cuda = bool(profiler_cfg.get("sync_cuda", True))
        self.log_to_tensorboard = bool(profiler_cfg.get("log_to_tensorboard", True))
        self.log_to_wandb = bool(profiler_cfg.get("log_to_wandb", True))
        self.log_memory = bool(profiler_cfg.get("log_memory", True))
        self.writer = writer
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        self.running_sums = defaultdict(float)
        self.running_count = 0
        self.current = {}
        self._last_time = None
        self._step_start = None

    def should_profile(self, raw_step: int) -> bool:
        if not self.enabled:
            return False
        if raw_step <= self.warmup_steps:
            return False
        return ((raw_step - self.warmup_steps) % self.profile_freq) == 0

    def _sync(self):
        if self.sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()

    def start_step(self, data_wait_seconds: float):
        self.current = {"data_wait_ms": data_wait_seconds * 1000.0}
        self._sync()
        now = time.perf_counter()
        self._step_start = now
        self._last_time = now

    def mark(self, name: str):
        self._sync()
        now = time.perf_counter()
        self.current[name] = (now - self._last_time) * 1000.0
        self._last_time = now

    def finish(self, *, raw_step: int, optimizer_step: int, pbar, epoch: int):
        self._sync()
        total_ms = (time.perf_counter() - self._step_start) * 1000.0
        self.current["total_step_ms"] = total_ms

        if self.log_memory and torch.cuda.is_available():
            self.current["gpu_mem_allocated_mb"] = torch.cuda.memory_allocated() / (1024 ** 2)
            self.current["gpu_mem_reserved_mb"] = torch.cuda.memory_reserved() / (1024 ** 2)
            self.current["gpu_max_allocated_mb"] = torch.cuda.max_memory_allocated() / (1024 ** 2)

        self.running_count += 1
        for name, value in self.current.items():
            self.running_sums[name] += float(value)

        avg_metrics = {
            name: self.running_sums[name] / self.running_count
            for name in self.current.keys()
        }

        summary_order = [
            "data_wait_ms",
            "h2d_ms",
            "intent_dino_ms",
            "actor_dino_ms",
            "intent_branch_ms",
            "actor_condition_ms",
            "dit_loss_ms",
            "backward_ms",
            "optim_ms",
            "callback_ms",
            "total_step_ms",
        ]
        summary_parts = []
        for name in summary_order:
            if name in self.current:
                cur = self.current[name]
                avg = avg_metrics[name]
                summary_parts.append(f"{name}={cur:.1f}ms(avg {avg:.1f})")

        if self.log_memory and "gpu_mem_allocated_mb" in self.current:
            summary_parts.append(
                "mem="
                f"{self.current['gpu_mem_allocated_mb']:.0f}/"
                f"{self.current['gpu_mem_reserved_mb']:.0f}MB"
            )

        pbar.write(
            f"[Profiler][Epoch {epoch+1} raw_step={raw_step} opt_step={optimizer_step}] "
            + " | ".join(summary_parts)
        )

        if self.writer is not None and self.log_to_tensorboard:
            for name, value in self.current.items():
                self.writer.add_scalar(f"Profiler/{name}", value, raw_step)

        if self.use_wandb and self.log_to_wandb:
            wandb.log({
                "profiler/raw_step": raw_step,
                "global_step": optimizer_step,
                **{f"profiler/{name}": value for name, value in self.current.items()}
            })


STAGE2_COMPONENT_METRIC_KEYS = (
    "orig_loss",
    "wrist_pos_loss",
    "wrist_rot_loss",
    "wrist_smooth_loss",
    "wrist_pos_weighted_loss",
    "wrist_rot_weighted_loss",
    "wrist_smooth_weighted_loss",
)


def resolve_stage2_loss_weights(config):
    """读取 Stage-2 额外损失系数，默认全为 0 保持旧行为。"""
    loss_cfg = config.get("training", {}).get("loss_weights", {})
    return {
        "wrist_pos_lambda": float(loss_cfg.get("wrist_pos", 0.0)),
        "wrist_rot_lambda": float(loss_cfg.get("wrist_rot", 0.0)),
        "wrist_smooth_lambda": float(loss_cfg.get("wrist_smooth", 0.0)),
    }


def compute_flow_matching_loss_from_conditions(
    model,
    z_intent: torch.Tensor,
    vision_cond: torch.Tensor,
    actor_proprio: torch.Tensor,
    action_gt: torch.Tensor,
    action_gt_valid_mask: torch.Tensor | None = None,
    t_sampling: str = "uniform",
    t_logit_mean: float = 0.0,
    t_logit_std: float = 1.0,
    wrist_pos_lambda: float = 0.0,
    wrist_rot_lambda: float = 0.0,
    wrist_smooth_lambda: float = 0.0,
    return_metrics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """在已得到 intent / actor 条件后，计算 Stage-2 Flow Matching 损失。"""
    batch_size = action_gt.shape[0]
    device = action_gt.device
    dtype = action_gt.dtype

    x_1 = action_gt
    x_0 = torch.randn(x_1.shape, dtype=dtype, device=device) * model.x0_sigma

    if t_sampling == "logit_normal":
        z = torch.randn(batch_size, device=device, dtype=dtype) * t_logit_std + t_logit_mean
        t = torch.sigmoid(z).clamp(1e-5, 1.0 - 1e-5)
    else:
        t = torch.rand(batch_size, device=device, dtype=dtype)

    t_expand = t.view(batch_size, 1, 1)
    x_t = t_expand * x_1 + (1.0 - t_expand) * x_0
    target_velocity = x_1 - x_0

    pred_velocity = model.diffusion_policy(
        x_t, actor_proprio, t, z_intent, vision_cond
    )
    loss, metrics = compute_stage2_velocity_loss_metrics(
        pred_velocity,
        target_velocity,
        x_0=x_0,
        action_gt_valid_mask=action_gt_valid_mask,
        wrist_pos_lambda=wrist_pos_lambda,
        wrist_rot_lambda=wrist_rot_lambda,
        wrist_smooth_lambda=wrist_smooth_lambda,
    )
    if return_metrics:
        return loss, metrics
    return loss


class EpisodeLengthBucketBatchSampler(BatchSampler):
    """按意图 episode 长度分桶，降低 full-episode batch 的 padding 波动。"""

    def __init__(
        self,
        lengths,
        batch_size,
        drop_last,
        shuffle=True,
        bucket_size_multiplier=50,
        seed=42,
    ):
        self.lengths = [int(length) for length in lengths]
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.bucket_size_multiplier = max(1, int(bucket_size_multiplier))
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        indices = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)

        if self.shuffle:
            rng.shuffle(indices)

        bucket_size = self.batch_size * self.bucket_size_multiplier
        batches = []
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

    def __len__(self):
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def build_stage2_sample_lengths(dataset, use_full_episode=True, n_obs_steps=64):
    """为 Stage-2 组合样本估计长度，用于长度分桶。"""
    if not use_full_episode:
        return [int(n_obs_steps)] * len(dataset)

    lengths = []
    for combo in dataset.combinations:
        intent_ep_idx = combo['intent_ep_idx']
        lengths.append(int(dataset.episodes[intent_ep_idx]['num_frames']))
    return lengths


def summarize_stage2_dataset_split(dataset, split_name: str) -> None:
    """打印 Stage-2 数据集划分统计，便于及时发现验证集被异常缩小。"""
    task_counter = Counter()
    episode_counter = Counter()
    combo_counter = Counter()

    for task_id, ep_indices in dataset.task_to_episodes.items():
        ds_name = str(task_id).split("/", 1)[0]
        task_counter[ds_name] += 1
        episode_counter[ds_name] += len(ep_indices)

    for combo in dataset.combinations:
        ds_name = str(combo["task_id"]).split("/", 1)[0]
        combo_counter[ds_name] += 1

    print(f"\n{split_name}集详细统计:")
    print(f"  任务数: {len(dataset.task_to_episodes)}")
    print(f"  Episode数: {len(dataset.episodes)}")
    print(f"  交叉组合数: {len(dataset.combinations)}")
    for ds_name in sorted(task_counter.keys()):
        print(
            f"  - {ds_name}: "
            f"tasks={task_counter[ds_name]}, "
            f"episodes={episode_counter[ds_name]}, "
            f"combinations={combo_counter.get(ds_name, 0)}"
        )


def get_dinov3_norm_tensors(device: torch.device):
    """按设备缓存 ImageNet 归一化常量，避免每步重复 H2D 拷贝。"""
    device_key = str(device)
    cached = _DINOV3_NORM_CACHE.get(device_key)
    if cached is None:
        cached = (
            DINOV3_MEAN.to(device=device, non_blocking=True),
            DINOV3_STD.to(device=device, non_blocking=True),
        )
        _DINOV3_NORM_CACHE[device_key] = cached
    return cached


def normalize_images_on_gpu(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """在 GPU 上将 uint8 图像转换为归一化的 float32
    
    Args:
        images: [B, ...C, H, W] uint8 tensor，像素值范围 [0, 255]
        device: 目标设备
    
    Returns:
        [B, ...C, H, W] float32 ImageNet 归一化后的 tensor，值域约 [-2, 2]
    """
    # 先移到 GPU 再转 float（比先转 float 再移动更节省带宽）
    # lerobot_dataset.py 输出的是 uint8 tensor（值域 [0,255]），此处必须除以 255.0
    images = images.to(device=device, non_blocking=True).float() / 255.0
    
    # ImageNet 归一化
    mean, std = get_dinov3_norm_tensors(device)
    
    # 处理任意形状：如 [B, T, C, H, W] 或 [B, C, H, W]
    original_shape = images.shape
    if images.dim() == 5:
        # [B, T, C, H, W] -> 展开为 [B*T, C, H, W]
        B, T, C, H, W = images.shape
        images = images.view(B * T, C, H, W)
        images = (images - mean) / std
        images = images.view(B, T, C, H, W)
    else:
        # [B, C, H, W]
        images = (images - mean) / std
    
    return images


def extract_intent_vision_features(
    vision_encoder: DINOv3VisionEncoder,
    images: torch.Tensor,
    vision_token_mode: str,
    attention_mask: torch.Tensor = None,
) -> torch.Tensor:
    """按配置提取意图支路视觉特征。
    
    优化：利用 attention_mask 跳过 padding 帧，只对有效帧执行 DINOv3 forward，
    padding 位置填零向量。显著减少 GPU 计算量（use_full_episode 模式下
    batch 内 padding 帧可能占比 50%+）。
    
    Args:
        images: [B, T_sparse, C, H, W] uint8 图像
        attention_mask: [B, T_sparse] bool，True=有效帧，False=padding帧（可选）
    """
    batch_size, t_sparse, channels, height, width = images.shape
    
    # 快速路径：无 attention_mask 或全部有效时，走原始逻辑（无额外开销）
    if attention_mask is None:
        images_flat = images.reshape(batch_size * t_sparse, channels, height, width)
        if vision_token_mode == 'cls':
            vision_flat = vision_encoder.forward_cls(images_flat)
            return vision_flat.reshape(batch_size, t_sparse, vision_flat.shape[-1])
        if vision_token_mode == 'all_patches':
            vision_flat = vision_encoder.forward_patches(images_flat)
            return vision_flat.reshape(batch_size, t_sparse, vision_flat.shape[1], vision_flat.shape[2])
        raise ValueError(f"不支持的 vision_token_mode: {vision_token_mode}")
    
    # 优化路径：只计算有效帧，padding 位置填零
    num_total = batch_size * t_sparse
    valid_mask_flat = attention_mask.reshape(-1)  # [B*T_sparse]
    valid_indices = valid_mask_flat.nonzero(as_tuple=True)[0]  # [num_valid]
    num_valid = valid_indices.numel()

    if num_valid == num_total:
        images_flat = images.reshape(batch_size * t_sparse, channels, height, width)
        if vision_token_mode == 'cls':
            vision_flat = vision_encoder.forward_cls(images_flat)
            return vision_flat.reshape(batch_size, t_sparse, vision_flat.shape[-1])
        if vision_token_mode == 'all_patches':
            vision_flat = vision_encoder.forward_patches(images_flat)
            return vision_flat.reshape(batch_size, t_sparse, vision_flat.shape[1], vision_flat.shape[2])
        raise ValueError(f"不支持的 vision_token_mode: {vision_token_mode}")

    if num_valid == 0:
        # 全部为 padding，返回零向量
        if vision_token_mode == 'cls':
            feat_dim = 768  # DINOv3 ViT-B/16 CLS 维度
            return torch.zeros(batch_size, t_sparse, feat_dim, device=images.device, dtype=torch.float32)
        else:
            num_patches = 196  # (224/16)^2
            feat_dim = 768
            return torch.zeros(batch_size, t_sparse, num_patches, feat_dim, device=images.device, dtype=torch.float32)
    
    # 只对有效帧做 forward
    images_flat = images.reshape(batch_size * t_sparse, channels, height, width)
    valid_images = images_flat[valid_indices]  # [num_valid, C, H, W]
    
    if vision_token_mode == 'cls':
        valid_features = vision_encoder.forward_cls(valid_images)  # [num_valid, dim]
        # 构建输出：padding 位置填零
        output = torch.zeros(batch_size * t_sparse, valid_features.shape[-1], 
                           device=valid_features.device, dtype=valid_features.dtype)
        output[valid_indices] = valid_features
        return output.reshape(batch_size, t_sparse, valid_features.shape[-1])
    
    if vision_token_mode == 'all_patches':
        valid_features = vision_encoder.forward_patches(valid_images)  # [num_valid, num_patches, dim]
        output = torch.zeros(batch_size * t_sparse, valid_features.shape[1], valid_features.shape[2],
                           device=valid_features.device, dtype=valid_features.dtype)
        output[valid_indices] = valid_features
        return output.reshape(batch_size, t_sparse, valid_features.shape[1], valid_features.shape[2])
    
    raise ValueError(f"不支持的 vision_token_mode: {vision_token_mode}")


def create_learning_rate_scheduler(optimizer, cfg, steps_per_epoch):
    """创建学习率调度器
    
    支持两种模式：
    1. 开启warmup: Warmup + Cosine衰减
    2. 关闭warmup: 固定学习率 或 纯 Cosine衰减
    
    注意：step 是基于 optimizer step（考虑梯度累积后的有效步数）
    """
    from torch.optim.lr_scheduler import LambdaLR, ConstantLR
    import math
    
    enable_warmup = cfg["training"].get("enable_warmup", True)
    total_epochs = cfg["training"]["epochs"]
    enable_grad_accum = cfg["training"].get("enable_gradient_accumulation", False)
    grad_accum = cfg["training"].get("gradient_accumulation_steps", 1) if enable_grad_accum else 1
    effective_steps_per_epoch = max(steps_per_epoch // grad_accum, 1)
    
    if enable_warmup:
        base_lr = cfg["training"]["base_lr"]
        min_lr = cfg["training"]["min_lr"]
        
        if "warmup_steps" in cfg["training"]:
            warmup_steps = cfg["training"]["warmup_steps"]
        else:
            warmup_epochs = cfg["training"].get("warmup_epochs", 5)
            warmup_steps = warmup_epochs * effective_steps_per_epoch
        
        total_steps = total_epochs * effective_steps_per_epoch
        
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return max(current_step / warmup_steps, 1e-2)
            else:
                progress = (current_step - warmup_steps) / max(total_steps - warmup_steps, 1)
                return (min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))) / base_lr
        
        print(f"✅ 学习率调度: Warmup({warmup_steps}steps) + Cosine衰减")
        print(f"   有效步/epoch: {effective_steps_per_epoch} (batch={cfg['training']['batch_size']} × accum={grad_accum})")
        print(f"   目标LR: {base_lr}, 最小LR: {min_lr}")
        
        return LambdaLR(optimizer, lr_lambda)
    else:
        use_cosine_decay = cfg["training"].get("use_cosine_decay", False)
        
        if use_cosine_decay:
            no_warmup_lr = cfg["training"].get("no_warmup_lr", cfg["training"]["base_lr"])
            min_lr = cfg["training"]["min_lr"]
            total_steps = total_epochs * effective_steps_per_epoch
            
            def lr_lambda(current_step):
                progress = current_step / max(total_steps, 1)
                return (min_lr + 0.5 * (no_warmup_lr - min_lr) * (1 + math.cos(math.pi * progress))) / no_warmup_lr
            
            print(f"✅ 学习率调度: 纯Cosine衰减（无warmup）")
            print(f"   初始LR: {no_warmup_lr}, 最小LR: {min_lr}")
            
            return LambdaLR(optimizer, lr_lambda)
        else:
            no_warmup_lr = cfg["training"].get("no_warmup_lr", cfg["training"]["base_lr"])
            
            print(f"✅ 学习率调度: 固定学习率")
            print(f"   LR: {no_warmup_lr}")
            
            return ConstantLR(optimizer, factor=1.0, total_iters=1)


# 注意: D51到D162的运行时转换已移除
# 数据加载器通过action_type="d162"直接输出D162格式，使用原始数据集中的21关节坐标


def sample_logit_normal(batch_size, mean=0.0, std=1.0, device='cpu', dtype=torch.float32):
    """Logit-Normal 分布采样时间步 t ∈ (0, 1)
    
    Flow Matching 论文推荐：对 t 中间区域（~0.5 附近）采样更多，
    因为中间时刻的梯度信号更强，加速收敛。
    """
    z = torch.randn(batch_size, device=device, dtype=dtype) * std + mean
    t = torch.sigmoid(z)
    t = t.clamp(1e-5, 1.0 - 1e-5)
    return t


def compute_gradient_norms(model):
    """计算模型各可训练层的梯度范数
    
    Args:
        model: 模型实例
        
    Returns:
        dict: 层名 -> 梯度范数的字典
        total_norm: 所有梯度的总范数
        missing_grads: 没有梯度的层名列表（用于调试）
    """
    grad_norms = {}
    total_norm_sq = 0.0
    missing_grads = []
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is not None:
                grad_norm = param.grad.data.norm(2).item()
                grad_norms[name] = grad_norm
                total_norm_sq += grad_norm ** 2
            else:
                missing_grads.append(name)
    
    total_norm = total_norm_sq ** 0.5
    return grad_norms, total_norm, missing_grads


def print_gradient_norms(grad_norms, total_norm, print_top_k=10, print_bottom_k=5, print_all_layers=False, write_fn=None):
    """打印梯度范数信息
    
    Args:
        grad_norms: 层名 -> 梯度范数的字典
        total_norm: 所有梯度的总范数
        print_top_k: 打印梯度范数最大的前K层
        print_bottom_k: 打印梯度范数最小的前K层
        print_all_layers: 是否打印所有层
        write_fn: 输出函数，默认使用print，传入tqdm.write可避免与进度条冲突
    """
    out = write_fn if write_fn is not None else print
    out(f"\n{'='*80}")
    out(f"梯度范数监控 - Total Norm: {total_norm:.6f}")
    out(f"{'='*80}")
    
    if not grad_norms:
        out("警告: 没有可训练的梯度")
        out(f"{'='*80}\n")
        return
    
    # 按梯度范数排序
    sorted_grads = sorted(grad_norms.items(), key=lambda x: x[1], reverse=True)
    
    if print_all_layers:
        out(f"所有层的梯度范数（共 {len(sorted_grads)} 层）:")
        for name, norm in sorted_grads:
            out(f"  {norm:12.6f}  {name}")
    else:
        out(f"梯度范数最大的前 {min(print_top_k, len(sorted_grads))} 层:")
        for name, norm in sorted_grads[:print_top_k]:
            out(f"  {norm:12.6f}  {name}")
        
        # 也打印最小的几个，帮助发现梯度消失问题
        if print_bottom_k > 0 and len(sorted_grads) > print_top_k:
            out(f"\n梯度范数最小的前 {min(print_bottom_k, len(sorted_grads))} 层:")
            for name, norm in sorted_grads[-print_bottom_k:]:
                out(f"  {norm:12.6f}  {name}")
    
    out(f"{'='*80}\n")


def train_one_epoch(model, intent_vision_encoder, train_loader, optimizer, scheduler, scaler,
                   epoch, config, writer, global_step, device, use_wandb=False, ema=None,
                   actor_vision_encoder=None, finetune_intent_dino=False, finetune_actor_dino=False,
                   step_callback=None):
    """训练一个epoch（支持梯度累积和logit-normal时间步采样）
    
    数据格式（Stage2CrossCombinationDataset）:
    - intent_vision_features: [B, T_sparse, 3, H, W]  已归一化图像
    - intent_action:          [B, n_obs_steps, 324]
    - intent_valid_mask:      [B, n_obs_steps, 324]
    - actor_vision_features:  [B, 1, 3, H, W]         已归一化图像
    - actor_proprio:          [B, 1, 324]
    - action_gt:              [B, pred_horizon, 324]
    
    Args:
        ema: EMAModel实例，用于维护diffusion_policy的指数移动平均权重
        step_callback: 可选的回调函数，签名 step_callback(global_step)，在每次
                       optimizer step 完成后调用（用于 step 级验证和保存）
    """

    model.train()
    _actor_enc = actor_vision_encoder if actor_vision_encoder is not None else intent_vision_encoder
    if finetune_intent_dino:
        intent_vision_encoder.train()
    else:
        intent_vision_encoder.eval()
    if finetune_actor_dino:
        _actor_enc.train()
    else:
        _actor_enc.eval()
    
    use_amp = config["training"].get("use_amp", True)
    if isinstance(use_amp, str):
        use_amp = use_amp.lower() == "true"
    amp_dtype_str = config["training"].get("amp_dtype", "bfloat16")
    amp_dtype = torch.bfloat16 if amp_dtype_str == "bfloat16" else torch.float16
    
    enable_grad_accum = config["training"].get("enable_gradient_accumulation", True)
    grad_accum_steps = config["training"].get("gradient_accumulation_steps", 1) if enable_grad_accum else 1
    grad_accum_steps = max(grad_accum_steps, 1)
    
    t_sampling = config["training"].get("t_sampling", "uniform")
    t_logit_mean = config["training"].get("t_logit_mean", 0.0)
    t_logit_std = config["training"].get("t_logit_std", 1.0)
    loss_weights = resolve_stage2_loss_weights(config)
    intent_vision_token_mode = model.intent_branch.vision_token_mode
    
    # 梯度范数监控配置
    grad_norm_config = config["training"].get("grad_norm_monitor", {})
    enable_grad_monitor = grad_norm_config.get("enabled", False)
    
    # 前置输出配置
    prefix_config = grad_norm_config.get("prefix_print", {})
    prefix_enabled = prefix_config.get("enabled", True)
    prefix_steps = prefix_config.get("steps", 3)
    prefix_top_k = prefix_config.get("print_top_k", 10)
    prefix_bottom_k = prefix_config.get("print_bottom_k", 5)
    prefix_all_layers = prefix_config.get("print_all_layers", False)
    
    # 循环输出配置
    loop_config = grad_norm_config.get("loop_print", {})
    loop_freq = loop_config.get("print_freq", 100)
    loop_top_k = loop_config.get("print_top_k", 10)
    loop_bottom_k = loop_config.get("print_bottom_k", 5)
    loop_all_layers = loop_config.get("print_all_layers", False)

    step_profiler = StepProfiler(config, writer=writer, use_wandb=use_wandb)
    if step_profiler.enabled:
        print(
            "✅ Step Profiler已启用: "
            f"profile_freq={step_profiler.profile_freq}, warmup_steps={step_profiler.warmup_steps}, "
            f"sync_cuda={step_profiler.sync_cuda}"
        )
    
    metric_keys = ("loss",) + STAGE2_COMPONENT_METRIC_KEYS
    total_metric_sums = {
        key: torch.zeros((), device=device, dtype=torch.float32)
        for key in metric_keys
    }
    accum_metric_sums = {
        key: torch.zeros((), device=device, dtype=torch.float32)
        for key in metric_keys
    }
    num_batches = len(train_loader)
    train_iterator = iter(train_loader)
    pbar = tqdm(total=num_batches, desc=f"Epoch {epoch+1}", leave=True, mininterval=1.0)
    
    first_batch = True
    optimizer.zero_grad()
    
    for batch_idx in range(num_batches):
        raw_step = epoch * num_batches + batch_idx + 1
        data_wait_start = time.perf_counter()
        batch = next(train_iterator)
        data_wait_seconds = time.perf_counter() - data_wait_start
        profile_this_step = step_profiler.should_profile(raw_step)
        if profile_this_step:
            step_profiler.start_step(data_wait_seconds)

        intent_images = normalize_images_on_gpu(batch['intent_vision_features'], device)
        intent_action = batch['intent_action'].to(device, non_blocking=True)
        intent_valid_mask = batch['intent_valid_mask'].to(device, non_blocking=True)
        intent_vision_attention_mask = batch.get('intent_vision_attention_mask', None)
        if intent_vision_attention_mask is not None:
            intent_vision_attention_mask = intent_vision_attention_mask.to(device, non_blocking=True)
        intent_attention_mask = batch.get('intent_action_attention_mask', batch.get('intent_attention_mask', None))
        if intent_attention_mask is not None:
            intent_attention_mask = intent_attention_mask.to(device, non_blocking=True)
        actor_image = normalize_images_on_gpu(batch['actor_vision_features'], device)
        actor_state = batch['actor_proprio'].to(device, non_blocking=True)
        action_gt = batch['action_gt'].to(device, non_blocking=True)
        action_gt_valid_mask = batch.get('action_gt_valid_mask', None)
        if action_gt_valid_mask is not None:
            action_gt_valid_mask = action_gt_valid_mask.to(device, non_blocking=True)
        if profile_this_step:
            step_profiler.mark('h2d_ms')
        
        if first_batch:
            pbar.write("\n=== 第一个Batch维度信息 ===")
            pbar.write(f"Intent images: {intent_images.shape}, dtype={intent_images.dtype}")
            pbar.write(f"Intent action: {intent_action.shape}")
            pbar.write(f"Actor image: {actor_image.shape}")
            pbar.write(f"Actor state: {actor_state.shape}")
            pbar.write(f"Action GT: {action_gt.shape}, "
                  f"mean={action_gt.mean():.3f}, std={action_gt.std():.3f}")
            if action_gt_valid_mask is not None:
                valid_ratio = action_gt_valid_mask.float().mean().cpu().item()
                pbar.write(f"Action GT valid ratio: {valid_ratio:.3f}")
            pbar.write(f"梯度累积步数: {grad_accum_steps}, 有效batch_size: {action_gt.shape[0] * grad_accum_steps}")
            pbar.write(f"时间步采样: {t_sampling}")
            pbar.write(
                "损失系数: "
                f"lambda_p={loss_weights['wrist_pos_lambda']}, "
                f"lambda_r={loss_weights['wrist_rot_lambda']}, "
                f"lambda_s={loss_weights['wrist_smooth_lambda']}"
            )
            pbar.write("========================\n")
            first_batch = False
        
        with autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            if finetune_intent_dino:
                intent_vision = extract_intent_vision_features(
                    intent_vision_encoder,
                    intent_images,
                    intent_vision_token_mode,
                    intent_vision_attention_mask,
                )
            else:
                with torch.no_grad():
                    intent_vision = extract_intent_vision_features(
                        intent_vision_encoder,
                        intent_images,
                        intent_vision_token_mode,
                        intent_vision_attention_mask,
                    )
        if profile_this_step:
            step_profiler.mark('intent_dino_ms')

        actor_image_chw = actor_image.squeeze(1)
        with autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            if finetune_actor_dino:
                actor_vision = _actor_enc.forward_patches(actor_image_chw)
            else:
                with torch.no_grad():
                    actor_vision = _actor_enc.forward_patches(actor_image_chw)
        if profile_this_step:
            step_profiler.mark('actor_dino_ms')

        with autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            z_intent = model.encode_intent_condition(
                intent_vision,
                intent_action,
                intent_valid_mask,
                intent_attention_mask,
                intent_vision_attention_mask=intent_vision_attention_mask,
            )
        if profile_this_step:
            step_profiler.mark('intent_branch_ms')

        with autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            actor_cond = model.actor_condition(actor_vision, actor_state)
            vision_cond = actor_cond['vision_cond']
        if profile_this_step:
            step_profiler.mark('actor_condition_ms')

        with autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            total_loss_tensor, batch_metrics = compute_flow_matching_loss_from_conditions(
                model=model,
                z_intent=z_intent,
                vision_cond=vision_cond,
                actor_proprio=actor_state,
                action_gt=action_gt,
                action_gt_valid_mask=action_gt_valid_mask,
                t_sampling=t_sampling,
                t_logit_mean=t_logit_mean,
                t_logit_std=t_logit_std,
                wrist_pos_lambda=loss_weights["wrist_pos_lambda"],
                wrist_rot_lambda=loss_weights["wrist_rot_lambda"],
                wrist_smooth_lambda=loss_weights["wrist_smooth_lambda"],
                return_metrics=True,
            )
            loss = total_loss_tensor / grad_accum_steps
            batch_metric_tensors = {
                "loss": total_loss_tensor.detach(),
                **{key: batch_metrics[key] for key in STAGE2_COMPONENT_METRIC_KEYS},
            }
            batch_metric_tensors = {
                key: value / grad_accum_steps
                for key, value in batch_metric_tensors.items()
            }
        if profile_this_step:
            step_profiler.mark('dit_loss_ms')
        
        scaler.scale(loss).backward()
        if profile_this_step:
            step_profiler.mark('backward_ms')
        for key, value in batch_metric_tensors.items():
            accum_metric_sums[key] = accum_metric_sums[key] + value.detach().float()
        
        # 注意：batch_idx 从0开始，所以实际步数是 batch_idx + 1
        current_step = batch_idx + 1
        
        # 梯度累积步的实际步数计算
        actual_step = (batch_idx // grad_accum_steps) + 1
        
        # 前置输出（前N步）
        is_prefix_step = enable_grad_monitor and prefix_enabled and actual_step <= prefix_steps
        # 循环输出（定期）
        is_loop_step = enable_grad_monitor and actual_step > prefix_steps and actual_step % loop_freq == 0
        
        # 调试：第一步打印配置值
        if current_step == 1:
            pbar.write(f"\n[调试] 梯度监控配置: enable_grad_monitor={enable_grad_monitor}, prefix_enabled={prefix_enabled}, prefix_steps={prefix_steps}")
            pbar.write(f"[调试] current_step={current_step}, actual_step={actual_step}")
            pbar.write(f"[调试] is_prefix_step={is_prefix_step}, is_loop_step={is_loop_step}")
            pbar.write(f"[调试] grad_accum_steps={grad_accum_steps}")
        
        is_accum_step = (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == len(train_loader)
        
        if is_accum_step:
            if config["training"]["grad_clip"] > 0:
                scaler.unscale_(optimizer)
                clip_params = list(model.parameters())
                if finetune_intent_dino:
                    clip_params = clip_params + list(intent_vision_encoder.parameters())
                if finetune_actor_dino:
                    clip_params = clip_params + list(actor_vision_encoder.parameters())
                torch.nn.utils.clip_grad_norm_(
                    clip_params,
                    config["training"]["grad_clip"]
                )
            
            # 在裁剪后进行梯度监控，显示裁剪后的真实梯度值
            if is_prefix_step or is_loop_step:
                grad_norms, total_norm, missing_grads = compute_gradient_norms(model)
                
                if is_prefix_step:
                    step_label = f"[前置输出 Step {actual_step}/{prefix_steps}]"
                    top_k, bottom_k, all_layers = prefix_top_k, prefix_bottom_k, prefix_all_layers
                else:
                    step_label = f"[循环输出 Step {actual_step}]"
                    top_k, bottom_k, all_layers = loop_top_k, loop_bottom_k, loop_all_layers
                
                pbar.write(f"\n{step_label} 梯度范数监控（共 {len(grad_norms)} 层有梯度，{len(missing_grads)} 层无梯度）")
                print_gradient_norms(grad_norms, total_norm, top_k, bottom_k, all_layers, write_fn=pbar.write)
                if missing_grads:
                    dit_missing = [n for n in missing_grads if 'diffusion_policy' in n]
                    other_missing = [n for n in missing_grads if 'diffusion_policy' not in n]
                    if dit_missing:
                        pbar.write(f"\n  [警告] DiT层缺失梯度 ({len(dit_missing)} 个)，前10个: {dit_missing[:10]}")
                    if other_missing:
                        pbar.write(f"\n  其他层缺失梯度 ({len(other_missing)} 个): {other_missing[:5]}")
            
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            
            if ema is not None:
                ema.step(model.diffusion_policy)
            if profile_this_step:
                step_profiler.mark('optim_ms')
            
            global_step[0] += 1
            
            # step 级回调（验证/保存）
            if step_callback is not None:
                step_callback(global_step[0])
            if profile_this_step:
                step_profiler.mark('callback_ms')
            
            for key in metric_keys:
                total_metric_sums[key] = total_metric_sums[key] + accum_metric_sums[key]

            if global_step[0] % config["training"]["log_freq"] == 0:
                accum_values = {
                    key: accum_metric_sums[key].cpu().item()
                    for key in metric_keys
                }
                writer.add_scalar('Learning_Rate', optimizer.param_groups[0]['lr'], global_step[0])
                writer.add_scalar('Loss_per_Batch/train', accum_values['loss'], global_step[0])
                writer.add_scalar('Loss_per_Batch_Orig/train', accum_values['orig_loss'], global_step[0])
                writer.add_scalar('Loss_per_Batch_Wrist/train', accum_values['wrist_pos_loss'], global_step[0])
                writer.add_scalar('Loss_per_Batch_WristRot/train', accum_values['wrist_rot_loss'], global_step[0])
                writer.add_scalar('Loss_per_Batch_WristSmooth/train', accum_values['wrist_smooth_loss'], global_step[0])
                pbar.set_postfix({
                    'loss': f"{accum_values['loss']:.4f}",
                    'orig': f"{accum_values['orig_loss']:.4f}",
                    'wpos': f"{accum_values['wrist_pos_loss']:.4f}",
                    'wrot': f"{accum_values['wrist_rot_loss']:.4f}",
                    'wsm': f"{accum_values['wrist_smooth_loss']:.4f}",
                    'lr': f"{optimizer.param_groups[0]['lr']:.6f}"
                })
                
                if use_wandb and WANDB_AVAILABLE:
                    wandb.log({
                        'global_step': global_step[0],
                        'train/loss_step': accum_values['loss'],
                        'loss/orig/train_step': accum_values['orig_loss'],
                        'train/loss_wrist_pos_step': accum_values['wrist_pos_loss'],
                        'loss/wrist_pos/train_step': accum_values['wrist_pos_loss'],
                        'loss/wrist_rot/train_step': accum_values['wrist_rot_loss'],
                        'loss/wrist_smooth/train_step': accum_values['wrist_smooth_loss'],
                        'loss/wrist_pos_weighted/train_step': accum_values['wrist_pos_weighted_loss'],
                        'loss/wrist_rot_weighted/train_step': accum_values['wrist_rot_weighted_loss'],
                        'loss/wrist_smooth_weighted/train_step': accum_values['wrist_smooth_weighted_loss'],
                        'train/lr': optimizer.param_groups[0]['lr'],
                        'progress/epoch': epoch,
                    })
            
            for key in metric_keys:
                accum_metric_sums[key].zero_()

            if profile_this_step:
                step_profiler.finish(
                    raw_step=raw_step,
                    optimizer_step=global_step[0],
                    pbar=pbar,
                    epoch=epoch,
                )
        elif profile_this_step:
            step_profiler.current['optim_ms'] = 0.0
            step_profiler.current['callback_ms'] = 0.0
            step_profiler.finish(
                raw_step=raw_step,
                optimizer_step=global_step[0],
                pbar=pbar,
                epoch=epoch,
            )

        pbar.update(1)
    
    num_optimizer_steps = max((len(train_loader) + grad_accum_steps - 1) // grad_accum_steps, 1)
    avg_metrics = {
        key: (total_metric_sums[key] / num_optimizer_steps).cpu().item()
        for key in metric_keys
    }
    return avg_metrics


@torch.no_grad()
def validate(model, intent_vision_encoder, val_loader, config, device,
             actor_vision_encoder=None):
    """验证（适配 Stage2CrossCombinationDataset 数据格式）"""
    model.eval()
    intent_vision_encoder.eval()
    _actor_enc = actor_vision_encoder if actor_vision_encoder is not None else intent_vision_encoder
    _actor_enc.eval()
    intent_vision_token_mode = model.intent_branch.vision_token_mode
    
    use_amp = config["training"].get("use_amp", True)
    if isinstance(use_amp, str):
        use_amp = use_amp.lower() == "true"
    amp_dtype_str = config["training"].get("amp_dtype", "bfloat16")
    amp_dtype = torch.bfloat16 if amp_dtype_str == "bfloat16" else torch.float16
    loss_weights = resolve_stage2_loss_weights(config)
    
    metric_keys = ("loss",) + STAGE2_COMPONENT_METRIC_KEYS
    total_metric_sums = {
        key: torch.zeros((), device=device, dtype=torch.float32)
        for key in metric_keys
    }
    pbar = tqdm(val_loader, desc="Validation", leave=True, mininterval=1.0)
    
    for batch in pbar:
        intent_images = normalize_images_on_gpu(batch['intent_vision_features'], device)  # [B, T_sparse, 3, H, W]
        intent_action = batch['intent_action'].to(device, non_blocking=True)            # [B, n_obs_steps, 324]
        intent_valid_mask = batch['intent_valid_mask'].to(device, non_blocking=True)    # [B, n_obs_steps, 324]
        intent_vision_attention_mask = batch.get('intent_vision_attention_mask', None)
        if intent_vision_attention_mask is not None:
            intent_vision_attention_mask = intent_vision_attention_mask.to(device, non_blocking=True)
        intent_attention_mask = batch.get('intent_action_attention_mask', batch.get('intent_attention_mask', None))
        if intent_attention_mask is not None:
            intent_attention_mask = intent_attention_mask.to(device, non_blocking=True)
        actor_image = normalize_images_on_gpu(batch['actor_vision_features'], device)     # [B, 1, 3, H, W]
        actor_state = batch['actor_proprio'].to(device, non_blocking=True)              # [B, 1, 324]
        action_gt = batch['action_gt'].to(device, non_blocking=True)                    # [B, pred_horizon, 324]
        action_gt_valid_mask = batch.get('action_gt_valid_mask', None)
        if action_gt_valid_mask is not None:
            action_gt_valid_mask = action_gt_valid_mask.to(device, non_blocking=True)
        
        with autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            intent_vision = extract_intent_vision_features(
                intent_vision_encoder,
                intent_images,
                intent_vision_token_mode,
                intent_vision_attention_mask,
            )
            
            # 提取执行主体视觉特征（patch tokens）
            actor_image_chw = actor_image.squeeze(1)                 # [B, 3, H, W]
            actor_vision = _actor_enc.forward_patches(actor_image_chw)
            
            loss_dict = model.compute_loss_stage2(
                intent_vision_features=intent_vision,
                intent_action=intent_action,
                actor_vision_features=actor_vision,
                actor_proprio=actor_state,
                action_gt=action_gt,
                intent_valid_mask=intent_valid_mask,
                intent_attention_mask=intent_attention_mask,
                intent_vision_attention_mask=intent_vision_attention_mask,
                action_gt_valid_mask=action_gt_valid_mask,
                wrist_pos_lambda=loss_weights["wrist_pos_lambda"],
                wrist_rot_lambda=loss_weights["wrist_rot_lambda"],
                wrist_smooth_lambda=loss_weights["wrist_smooth_lambda"],
                return_metrics=True,
            )
        
        total_metric_sums["loss"] = total_metric_sums["loss"] + loss_dict["loss"].detach().float()
        for key in STAGE2_COMPONENT_METRIC_KEYS:
            total_metric_sums[key] = (
                total_metric_sums[key] + loss_dict["metrics"][key].detach().float()
            )
    
    avg_metrics = {
        key: (total_metric_sums[key] / len(val_loader)).cpu().item()
        for key in metric_keys
    }
    return avg_metrics


def train_stage2(args):
    """Stage-2训练主函数"""
    install_termination_signal_handlers()
    # 读取配置
    with open(args.config_path, "r") as fp:
        config = yaml.safe_load(fp)
    
    # 调试：打印梯度监控配置
    grad_norm_cfg = config.get("training", {}).get("grad_norm_monitor", {})
    print(f"\n[配置读取] grad_norm_monitor: {grad_norm_cfg}")
    
    print("="*80)
    print(f"Stage-2 整体模型预训练: VITRA数据集")
    print("="*80)
    
    # 设置随机种子
    torch.manual_seed(config.get("seed", 42))
    np.random.seed(config.get("seed", 42))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.get("seed", 42))
    
    # 以配置文件中的 checkpoint_dir 为主，覆盖命令行 --output_dir 默认值
    if 'checkpoint_dir' in config.get('training', {}):
        args.output_dir = config['training']['checkpoint_dir']
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    loss_weights = resolve_stage2_loss_weights(config)
    print(
        "Stage-2 loss weights: "
        f"lambda_p={loss_weights['wrist_pos_lambda']}, "
        f"lambda_r={loss_weights['wrist_rot_lambda']}, "
        f"lambda_s={loss_weights['wrist_smooth_lambda']}"
    )
    
    # 初始化WandB
    use_wandb = args.use_wandb and WANDB_AVAILABLE
    if use_wandb:
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config={**config, "output_dir": args.output_dir},
            dir=args.output_dir,
            settings=wandb.Settings(init_timeout=300)
        )
        register_wandb_run(wandb_run, wandb)
        # 配置图表 x 轴：step 级用 global_step，epoch 级用 epoch（train/val 同图）
        wandb.define_metric("global_step")
        wandb.define_metric("train/lr", step_metric="global_step")
        wandb.define_metric("train/loss_step", step_metric="global_step")
        wandb.define_metric("loss/orig/train_step", step_metric="global_step")
        wandb.define_metric("train/loss_wrist_pos_step", step_metric="global_step")
        wandb.define_metric("loss/wrist_pos/train_step", step_metric="global_step")
        wandb.define_metric("loss/wrist_rot/train_step", step_metric="global_step")
        wandb.define_metric("loss/wrist_smooth/train_step", step_metric="global_step")
        wandb.define_metric("loss/wrist_pos_weighted/train_step", step_metric="global_step")
        wandb.define_metric("loss/wrist_rot_weighted/train_step", step_metric="global_step")
        wandb.define_metric("loss/wrist_smooth_weighted/train_step", step_metric="global_step")
        wandb.define_metric("val/loss_step", step_metric="global_step")
        wandb.define_metric("loss/orig/val_step", step_metric="global_step")
        wandb.define_metric("val/loss_wrist_pos_step", step_metric="global_step")
        wandb.define_metric("loss/wrist_pos/val_step", step_metric="global_step")
        wandb.define_metric("loss/wrist_rot/val_step", step_metric="global_step")
        wandb.define_metric("loss/wrist_smooth/val_step", step_metric="global_step")
        wandb.define_metric("loss/wrist_pos_weighted/val_step", step_metric="global_step")
        wandb.define_metric("loss/wrist_rot_weighted/val_step", step_metric="global_step")
        wandb.define_metric("loss/wrist_smooth_weighted/val_step", step_metric="global_step")
        wandb.define_metric("progress/epoch", step_metric="global_step")
        wandb.define_metric("epoch")
        wandb.define_metric("loss_epoch/train", step_metric="epoch")
        wandb.define_metric("loss_epoch/val", step_metric="epoch")
        wandb.define_metric("loss/orig/train_epoch", step_metric="epoch")
        wandb.define_metric("loss/orig/val_epoch", step_metric="epoch")
        wandb.define_metric("loss_epoch_wrist/train", step_metric="epoch")
        wandb.define_metric("loss_epoch_wrist/val", step_metric="epoch")
        wandb.define_metric("loss/wrist_pos/train_epoch", step_metric="epoch")
        wandb.define_metric("loss/wrist_pos/val_epoch", step_metric="epoch")
        wandb.define_metric("loss/wrist_rot/train_epoch", step_metric="epoch")
        wandb.define_metric("loss/wrist_rot/val_epoch", step_metric="epoch")
        wandb.define_metric("loss/wrist_smooth/train_epoch", step_metric="epoch")
        wandb.define_metric("loss/wrist_smooth/val_epoch", step_metric="epoch")
        wandb.define_metric("loss/wrist_pos_weighted/train_epoch", step_metric="epoch")
        wandb.define_metric("loss/wrist_pos_weighted/val_epoch", step_metric="epoch")
        wandb.define_metric("loss/wrist_rot_weighted/train_epoch", step_metric="epoch")
        wandb.define_metric("loss/wrist_rot_weighted/val_epoch", step_metric="epoch")
        wandb.define_metric("loss/wrist_smooth_weighted/train_epoch", step_metric="epoch")
        wandb.define_metric("loss/wrist_smooth_weighted/val_epoch", step_metric="epoch")
        print(f"✅ WandB已初始化: {args.wandb_project}/{args.wandb_run_name}")
    
    # 读取DINOv3 LoRA微调配置
    finetune_dino_cfg = config.get("training", {}).get("finetune_dinov3", {})
    finetune_intent_dino = finetune_dino_cfg.get("finetune_intent", False)
    finetune_actor_dino = finetune_dino_cfg.get("finetune_actor", False)
    lora_r = int(finetune_dino_cfg.get("lora_r", 8))
    lora_alpha = int(finetune_dino_cfg.get("lora_alpha", 16))
    lora_dropout = float(finetune_dino_cfg.get("lora_dropout", 0.0))
    
    # 创建意图支路 DINOv3 视觉编码器
    print("\n创建DINOv3视觉编码器（意图支路）...")
    print(f"正在加载: {config.get('dinov3_weights')}")
    intent_vision_encoder = DINOv3VisionEncoder(
        model_name="dinov3_vitb16",
        pretrained_path=config.get("dinov3_weights"),
        freeze=True,
    )
    intent_vision_encoder.to(device)
    if finetune_intent_dino:
        print(f"  注入 LoRA: r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}")
        intent_vision_encoder.apply_lora(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        print("✅ DINOv3意图支路 LoRA 微调已启用")
    else:
        print("ℹ️  DINOv3意图支路冻结")
    
    # 创建执行支路 DINOv3 视觉编码器（独立实例，独立权重）
    print("\n创建DINOv3视觉编码器（执行支路）...")
    actor_vision_encoder = DINOv3VisionEncoder(
        model_name="dinov3_vitb16",
        pretrained_path=config.get("dinov3_weights"),
        freeze=True,
    )
    actor_vision_encoder.to(device)
    if finetune_actor_dino:
        print(f"  注入 LoRA: r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}")
        actor_vision_encoder.apply_lora(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        print("✅ DINOv3执行支路 LoRA 微调已启用")
    else:
        print("ℹ️  DINOv3执行支路冻结")
    
    # 创建模型
    print("\n创建模型...")
    model = DexterousMappingRunner(
        action_dim=config["common"]["action_dim"],
        pred_horizon=config["common"]["pred_horizon"],
        config=config["model"],
        vision_dim=config["model"]["vision_dim"],
        intent_cond_len=config["model"]["intent_cond_len"],
        vision_cond_len=config["model"]["vision_cond_len"],
        proprio_dim=config["model"]["proprio_dim"],
        dtype=torch.float32,
    )
    model.to(device)
    print(f"意图支路视觉token模式: {model.intent_branch.vision_token_mode}")
    print(f"意图支路融合方式: {model.intent_branch.fusion_type}")
    
    # 恢复训练：从Stage-2检查点加载（优先级高于Stage-1）
    resume_path = args.resume or config.get("resume_checkpoint")
    resume_state = None
    if resume_path:
        if not Path(resume_path).exists():
            print(f"\n⚠️ 恢复检查点不存在: {resume_path}，将从头开始训练")
        else:
            print(f"\n从检查点恢复训练: {resume_path}")
            ckpt = torch.load(resume_path, map_location=device)
            model.load_state_dict(ckpt['model_state_dict'], strict=True)
            if finetune_intent_dino and 'intent_dinov3_lora_state_dict' in ckpt:
                intent_vision_encoder.load_lora_state_dict(ckpt['intent_dinov3_lora_state_dict'])
            if finetune_actor_dino and 'actor_dinov3_lora_state_dict' in ckpt:
                actor_vision_encoder.load_lora_state_dict(ckpt['actor_dinov3_lora_state_dict'])
            resume_state = {
                'epoch': ckpt['epoch'],
                'ema_state_dict': ckpt['ema_state_dict'],
                'ema_optimization_step': ckpt.get('ema_optimization_step', 0),
                'optimizer_state_dict': ckpt.get('optimizer_state_dict'),
                'scheduler_state_dict': ckpt.get('scheduler_state_dict'),
                'best_val_loss': ckpt.get('val_loss', float('inf')),
                'global_step': ckpt.get('global_step', 0),
            }
            print(f"  已恢复: epoch={resume_state['epoch']+1}, global_step={resume_state['global_step']}, "
                  f"best_val_loss={resume_state['best_val_loss']:.4f}")
    
    # 加载Stage-1权重（仅当未恢复训练时）
    stage1_checkpoint_path = args.stage1_checkpoint or config.get("stage1_checkpoint")
    if resume_state is None and stage1_checkpoint_path:
        _s1_ckpt = torch.load(stage1_checkpoint_path, map_location=device)
        if finetune_intent_dino and 'intent_dinov3_lora_state_dict' in _s1_ckpt:
            intent_vision_encoder.load_lora_state_dict(_s1_ckpt['intent_dinov3_lora_state_dict'])
            print(f"\n✅ 已从Stage-1 checkpoint恢复DINOv3意图支路 LoRA 权重: {stage1_checkpoint_path}")
        else:
            print(f"\nℹ️  Stage-1 checkpoint中无DINOv3 LoRA权重，使用预训练+新LoRA初始化")
    
    stage1_checkpoint = stage1_checkpoint_path if resume_state is None else None
    if stage1_checkpoint:
        print(f"\n加载Stage-1权重: {stage1_checkpoint}")
        checkpoint = torch.load(stage1_checkpoint, map_location=device)
        state_dict = checkpoint['model_state_dict']
        
        # Stage-1的checkpoint可能包含：
        # 1. 新版本：只有intent_branch的权重
        # 2. 旧版本：包含全部模块的权重（需要筛选）
        
        # 检查是否包含DiT权重
        has_dit = any(k.startswith('diffusion_policy.') for k in state_dict.keys())
        
        if has_dit:
            # 旧版本：筛选出意图支路的权重
            intent_branch_state = {k: v for k, v in state_dict.items() if k.startswith('intent_branch.')}
            print("⚠️  检测到旧版本checkpoint（包含DiT权重），自动筛选意图支路")
        else:
            # 新版本：直接使用
            intent_branch_state = state_dict
            print("✅ 检测到新版本checkpoint（只包含意图支路权重）")

        normalized_intent_state = {}
        for key, value in intent_branch_state.items():
            if key.startswith('intent_branch.'):
                normalized_intent_state[key[len('intent_branch.'):]] = value
            else:
                normalized_intent_state[key] = value

        try:
            missing_keys, unexpected_keys = model.intent_branch.load_state_dict(
                normalized_intent_state,
                strict=True,
            )
        except RuntimeError as exc:
            raise RuntimeError(
                "Stage-1 与 Stage-2 的 intent_branch 结构或参数 shape 不一致，"
                "已停止加载，避免静默跳过后随机初始化影响训练。\n"
                f"请统一两阶段配置后重试。原始错误:\n{exc}"
            ) from exc

        if missing_keys or unexpected_keys:
            raise RuntimeError(
                "Stage-1 intent_branch 权重加载后仍存在键不匹配，已停止训练。"
                f" missing_keys={missing_keys}, unexpected_keys={unexpected_keys}"
            )

        print("✅ Stage-1权重加载完成")
        print(f"   已严格加载 intent_branch 参数: {len(normalized_intent_state)}")
        print("   DiT模块将从零开始训练")
        print("   ✅ 无 missing_keys / unexpected_keys（intent_branch 严格匹配）")
    else:
        print("\n⚠️ 未指定Stage-1权重，将从零开始训练（不推荐）")
        print("提示：")
        print("  1. 在配置文件中设置 'stage1_checkpoint' 参数")
        print("  2. 或使用命令行参数 --stage1_checkpoint")
    
    # 设置Stage-2训练模式
    model.setup_stage2_training()
    
    # 统计可训练参数
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"可训练参数: {trainable_params:,} / {total_params:,}")
    
    # 创建数据集（Stage2CrossCombinationDataset）
    print("\n创建交叉组合数据集（processed_data LeRobot格式）...")
    dataset_cfg = config["dataset"]
    dataset_paths = dataset_cfg["dataset_paths"]
    
    print(f"数据集路径:")
    for p in dataset_paths:
        print(f"  - {p}")
    
    # 数据增强配置（仅训练集启用）
    augmentation_config = dataset_cfg.get("augmentation", {})
    enable_augment = augmentation_config.get("enabled", False)
    print(f"数据增强: {'启用' if enable_augment else '禁用'}")
    if enable_augment:
        print(f"  镜像增强: {augmentation_config.get('mirror', {})}")
        print(f"  深度缩放: {augmentation_config.get('depth_scale', {})}")
        print(f"  平面旋转: {augmentation_config.get('inplane_rotation', {})}")
    
    # 是否使用完整episode（默认True，与Stage-1一致）
    use_full_episode = dataset_cfg.get("use_full_episode", True)
    n_obs_steps = dataset_cfg.get("n_obs_steps", 64)
    print(f"意图支路输入: {'完整episode' if use_full_episode else f'{n_obs_steps}帧窗口'}")
    
    # Actor stride 滑窗采样步长（0=随机采样，>0=stride展开）
    actor_stride = dataset_cfg.get("actor_stride", 0)
    if actor_stride > 0:
        print(f"Actor stride采样: stride={actor_stride}（每条执行episode按步长展开为多个动作块）")
    else:
        print(f"Actor采样: 随机（原始行为，每条执行episode随机取一个起始帧）")
    
    # 是否允许意图支路和执行支路使用同一 episode
    allow_self_combination = dataset_cfg.get("allow_self_combination", False)
    print(f"同episode自监督组合: {'启用' if allow_self_combination else '禁用'}（X*{'X' if allow_self_combination else '(X-1)'}对）")
    
    # 数据集划分方式：任务级别 vs Episode级别
    split_by_task = dataset_cfg.get("split_by_task", False)
    task_split_file = dataset_cfg.get("task_split_file", None)
    
    if task_split_file:
        print(f"数据集划分方式: 从文件加载 ({task_split_file})")
    elif split_by_task:
        print(f"数据集划分方式: 任务级别 (动态划分)")
    else:
        print(f"数据集划分方式: Episode级别")
    
    # 预加载到内存配置（可完全消除训练时IO）
    preload_to_memory = dataset_cfg.get("preload_to_memory", False)
    if preload_to_memory:
        print(f"ℹ️  将预加载数据到内存（可完全消除训练时IO瓶颈）")
    
    # 加载全局统计文件路径（Stage-2使用）
    statistics_path = dataset_cfg.get("statistics_path", None)
    state_statistics_path = dataset_cfg.get("state_statistics_path", None)
    if statistics_path:
        print(f"\n📊 使用全局统计文件: {statistics_path}")
    else:
        print(f"\n📊 未指定全局统计文件，训练集将自动拟合 absolute quantile action normalizer")
    future_wrist_target_mode = dataset_cfg.get("future_wrist_target_mode", "absolute")
    action_normalizer_representation = resolve_action_normalizer_representation(dataset_cfg)
    print(f"🎯 Future wrist target mode: {future_wrist_target_mode}")
    print(f"📐 Action normalizer representation: {action_normalizer_representation}")
    
    train_dataset = Stage2CrossCombinationDataset(
        dataset_paths=dataset_paths,
        n_obs_steps=dataset_cfg.get("n_obs_steps", 64),
        pred_horizon=config["common"]["pred_horizon"],
        context_frames=dataset_cfg.get("context_frames", 30),
        sparse_sample_rate=dataset_cfg.get("sparse_sample_rate", 30),
        image_size=config["common"]["image_size"],
        split='train',
        augment=enable_augment,
        augmentation_config=augmentation_config,
        use_full_episode=use_full_episode,
        split_by_task=split_by_task,
        task_split_file=task_split_file,
        preload_to_memory=preload_to_memory,
        statistics_path=statistics_path,
        state_statistics_path=state_statistics_path,
        intent_action_statistics_path=dataset_cfg.get("intent_action_statistics_path"),
        actor_stride=actor_stride,
        allow_self_combination=allow_self_combination,
        future_wrist_target_mode=future_wrist_target_mode,
        action_normalizer_representation=action_normalizer_representation,
        normalizer_max_samples=dataset_cfg.get("normalizer_max_samples", 200_000),
        required_data_schema=dataset_cfg.get("required_data_schema"),
    )
    shared_action_normalizer = getattr(train_dataset, "preprocess_stats", None)
    shared_state_normalizer = getattr(train_dataset, "state_preprocess_stats", None)
    
    val_dataset = Stage2CrossCombinationDataset(
        dataset_paths=dataset_paths,
        n_obs_steps=dataset_cfg.get("n_obs_steps", 64),
        pred_horizon=config["common"]["pred_horizon"],
        context_frames=dataset_cfg.get("context_frames", 30),
        sparse_sample_rate=dataset_cfg.get("sparse_sample_rate", 30),
        image_size=config["common"]["image_size"],
        split='val',
        augment=False,  # 验证集禁用增强
        augmentation_config=None,
        use_full_episode=use_full_episode,
        split_by_task=split_by_task,
        task_split_file=task_split_file,
        preload_to_memory=preload_to_memory,
        statistics_path=statistics_path,
        preprocess_stats=shared_action_normalizer,
        state_statistics_path=state_statistics_path,
        state_preprocess_stats=shared_state_normalizer,
        intent_action_statistics_path=dataset_cfg.get("intent_action_statistics_path"),
        intent_action_preprocess_stats=getattr(
            train_dataset, "intent_action_preprocess_stats", None
        ),
        actor_stride=actor_stride,  # 验证集同样使用 stride 采样，确保全覆盖
        allow_self_combination=allow_self_combination,
        future_wrist_target_mode=future_wrist_target_mode,
        action_normalizer_representation=action_normalizer_representation,
        normalizer_max_samples=dataset_cfg.get("normalizer_max_samples", 200_000),
        required_data_schema=dataset_cfg.get("required_data_schema"),
    )
    
    data_collator = DataCollatorForStage2(pad_value=0.0)
    
    # 从配置文件读取 DataLoader 参数（训练集与验证集独立配置）
    max_num_workers = dataset_cfg.get("max_num_workers")
    train_num_workers = cap_num_workers(
        int(dataset_cfg.get("num_workers", args.dataloader_num_workers)),
        max_num_workers,
        label="[legacy:stage2:train]",
    )
    train_pin_memory = dataset_cfg.get("pin_memory", True)
    train_persistent_workers = dataset_cfg.get("persistent_workers", True) if train_num_workers > 0 else False
    train_prefetch_factor = dataset_cfg.get("prefetch_factor", 4) if train_num_workers > 0 else None
    
    val_num_workers = cap_num_workers(
        int(dataset_cfg.get("val_num_workers", min(2, train_num_workers))),
        dataset_cfg.get("val_max_num_workers", max_num_workers),
        label="[legacy:stage2:val]",
    )
    val_persistent_workers = dataset_cfg.get("val_persistent_workers", False)
    val_prefetch_factor = dataset_cfg.get("val_prefetch_factor", 2) if val_num_workers > 0 else None
    
    # 配置视频帧缓存大小
    video_cache_size = dataset_cfg.get("video_cache_size", 30)
    _lerobot_ds_module._VIDEO_CACHE_MAX_SIZE = video_cache_size
    
    # 配置 parquet 缓存大小
    parquet_cache_size = dataset_cfg.get("parquet_cache_size", 20)
    _lerobot_ds_module._PARQUET_CACHE_MAX_SIZE = parquet_cache_size
    
    print(f"  video_cache_size: {video_cache_size} (每worker进程)")
    print(f"  parquet_cache_size: {parquet_cache_size} (每worker进程)")
    
    print(f"\n训练集 DataLoader:")
    print(f"  num_workers: {train_num_workers}, pin_memory: {train_pin_memory}")
    print(f"  persistent_workers: {train_persistent_workers}, prefetch_factor: {train_prefetch_factor}")
    print(f"验证集 DataLoader:")
    print(f"  num_workers: {val_num_workers}, pin_memory: {train_pin_memory}")
    print(f"  persistent_workers: {val_persistent_workers}, prefetch_factor: {val_prefetch_factor}")

    batch_size = config["training"].get("batch_size", 1)
    length_bucket_cfg = dataset_cfg.get("length_bucket", {})
    length_bucket_enabled = bool(length_bucket_cfg.get("enabled", use_full_episode))
    length_bucket_multiplier = int(length_bucket_cfg.get("bucket_size_multiplier", 50))
    train_batch_sampler = None
    if length_bucket_enabled:
        sample_lengths = build_stage2_sample_lengths(
            train_dataset,
            use_full_episode=use_full_episode,
            n_obs_steps=n_obs_steps,
        )
        train_batch_sampler = EpisodeLengthBucketBatchSampler(
            sample_lengths,
            batch_size=batch_size,
            drop_last=False,
            shuffle=True,
            bucket_size_multiplier=length_bucket_multiplier,
            seed=config.get("seed", 42),
        )
        print(f"  train length_bucket: 启用 (bucket_size_multiplier={length_bucket_multiplier})")
    else:
        print("  train length_bucket: 禁用")

    train_loader_kwargs = {
        'dataset': train_dataset,
        'collate_fn': data_collator,
        'num_workers': train_num_workers,
        'pin_memory': train_pin_memory,
        'persistent_workers': train_persistent_workers,
        'prefetch_factor': train_prefetch_factor,
        'worker_init_fn': worker_init_fn,
    }
    if train_batch_sampler is not None:
        train_loader_kwargs['batch_sampler'] = train_batch_sampler
    else:
        train_loader_kwargs['batch_size'] = batch_size
        train_loader_kwargs['shuffle'] = True

    train_dataloader = register_dataloader(DataLoader(**train_loader_kwargs))
    
    val_dataloader = register_dataloader(
        DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=data_collator,
            num_workers=val_num_workers,
            pin_memory=train_pin_memory,
            persistent_workers=val_persistent_workers,
            prefetch_factor=val_prefetch_factor,
            worker_init_fn=worker_init_fn,
        )
    )
    
    print(f"\n训练集: {len(train_dataset)} 个交叉组合对")
    print(f"验证集: {len(val_dataset)} 个交叉组合对")
    summarize_stage2_dataset_split(train_dataset, "训练")
    summarize_stage2_dataset_split(val_dataset, "验证")
    
    # 创建优化器（根据是否启用warmup选择初始学习率）
    enable_warmup = config["training"].get("enable_warmup", True)
    if enable_warmup:
        init_lr = float(config["training"]["base_lr"])
    else:
        init_lr = float(config["training"].get("no_warmup_lr", config["training"]["base_lr"]))
    
    dino_lr_scale = float(finetune_dino_cfg.get("lr_scale", 0.1))
    dino_lr = init_lr * dino_lr_scale
    
    param_groups = [
        {
            "params": list(filter(lambda p: p.requires_grad, model.parameters())),
            "lr": init_lr,
        }
    ]
    if finetune_intent_dino:
        # 只有 LoRA A/B 矩阵有梯度，原始权重被 peft 冻结
        intent_lora_params = list(filter(lambda p: p.requires_grad, intent_vision_encoder.parameters()))
        param_groups.append({
            "params": intent_lora_params,
            "lr": dino_lr,
        })
        print(f"  DINOv3意图支路 LoRA参数: {sum(p.numel() for p in intent_lora_params):,}")
        print(f"  DINOv3意图支路 LoRA学习率: {dino_lr} (scale={dino_lr_scale})")
    if finetune_actor_dino:
        actor_lora_params = list(filter(lambda p: p.requires_grad, actor_vision_encoder.parameters()))
        param_groups.append({
            "params": actor_lora_params,
            "lr": dino_lr,
        })
        print(f"  DINOv3执行支路 LoRA参数: {sum(p.numel() for p in actor_lora_params):,}")
        print(f"  DINOv3执行支路 LoRA学习率: {dino_lr} (scale={dino_lr_scale})")
    
    optimizer = optim.AdamW(
        param_groups,
        weight_decay=config["training"]["weight_decay"]
    )
    
    # 创建学习率调度器
    scheduler = create_learning_rate_scheduler(optimizer, config, len(train_dataloader))

    # 创建混合精度scaler
    # bfloat16 数值范围与 FP32 相同，无需 GradScaler（GradScaler 专为 float16 数值下溢设计）
    # 若对 bfloat16 启用 GradScaler，缩放后的梯度极易产生 Inf/NaN，导致每步更新被 skip
    use_amp = config["training"].get("use_amp", True)
    if isinstance(use_amp, str):
        use_amp = use_amp.lower() == "true"
    amp_dtype_str = config["training"].get("amp_dtype", "bfloat16")
    scaler_enabled = use_amp and (amp_dtype_str != "bfloat16")
    scaler = GradScaler('cuda', enabled=scaler_enabled)
    
    # 创建TensorBoard writer。默认写入 logs/tensorboard，避免继续使用 runs/ 目录；
    # 旧配置未提供 tensorboard_dir 时，才回退到 logs/tensorboard/stage2。
    tensorboard_dir = config.get("training", {}).get(
        "tensorboard_dir",
        os.path.join("logs", "tensorboard", "stage2"),
    )
    os.makedirs(tensorboard_dir, exist_ok=True)
    writer = register_writer(SummaryWriter(tensorboard_dir))
    print(f"\nTensorBoard日志目录: {tensorboard_dir}")
    
    # 创建EMA（仅对diffusion_policy）
    # 注意：EMAModel.__init__ 会调用 self.averaged_model.requires_grad_(False)
    # 这会冻结传入的 model.diffusion_policy 的参数！
    # 因此需要在 EMA 创建后重新解冻 DiT 层参数
    ema_config = config["model"].get("ema", {})
    ema = EMAModel(
        model.diffusion_policy,
        update_after_step=ema_config.get("update_after_step", 0),
        inv_gamma=ema_config.get("inv_gamma", 1.0),
        power=ema_config.get("power", 0.75),
        min_value=ema_config.get("min_value", 0.0),
        max_value=ema_config.get("max_value", 0.9999)
    )
    print(f"✅ EMA已初始化: power={ema.power}, max_value={ema.max_value}")
    
    # 恢复优化器、调度器、EMA状态（若从检查点恢复）
    if resume_state is not None:
        if resume_state.get('optimizer_state_dict') is not None:
            optimizer.load_state_dict(resume_state['optimizer_state_dict'])
            print("  ✅ 已恢复优化器状态（含学习率）")
        if resume_state.get('scheduler_state_dict') is not None:
            scheduler.load_state_dict(resume_state['scheduler_state_dict'])
            print("  ✅ 已恢复学习率调度器状态")
        ema.averaged_model.load_state_dict(resume_state['ema_state_dict'])
        ema.optimization_step = resume_state['ema_optimization_step']
        print("  ✅ 已恢复EMA状态")
    
    # 训练循环
    start_epoch = (resume_state['epoch'] + 1) if resume_state is not None else 0
    global_step = [resume_state['global_step']] if resume_state is not None else [0]
    best_val_loss = resume_state['best_val_loss'] if resume_state is not None else float('inf')
    if resume_state is not None:
        print(f"\n从 Epoch {start_epoch+1} 继续训练 (global_step={global_step[0]})")
    print("\n开始训练...")

    # 读取 step 级验证/保存频率（配置文件中，0 表示仅在 epoch 结束时触发）
    val_freq_steps = int(config["training"].get("val_freq_steps", 0))
    save_freq_steps = int(config["training"].get("save_freq_steps", 0))
    if val_freq_steps > 0:
        print(f"验证频率: 每 {val_freq_steps} 个 optimizer steps")
    else:
        print(f"验证频率: 仅每 epoch 结束时")
    if save_freq_steps > 0:
        print(f"保存频率: 每 {save_freq_steps} 个 optimizer steps")
    else:
        print(f"保存频率: 仅每 epoch 结束时")

    # 记录上次已触发 val/save 的 step（避免 epoch 边界重复触发）
    last_val_step = [global_step[0]]
    last_save_step = [global_step[0]]

    def _build_checkpoint(epoch_idx, cur_train_loss, cur_val_loss,
                          cur_train_wrist_loss=float('nan'), cur_val_wrist_loss=float('nan')):
        """build検查点 dict"""
        ckpt = {
            'epoch': epoch_idx,
            'global_step': global_step[0],
            'model_state_dict': model.state_dict(),
            'ema_state_dict': ema.averaged_model.state_dict(),
            'ema_optimization_step': ema.optimization_step,
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': cur_train_loss,
            'val_loss': cur_val_loss,
            'train_wrist_pos_loss': cur_train_wrist_loss,
            'val_wrist_pos_loss': cur_val_wrist_loss,
        }
        if finetune_intent_dino:
            ckpt['intent_dinov3_lora_state_dict'] = intent_vision_encoder.get_lora_state_dict()
        if finetune_actor_dino:
            ckpt['actor_dinov3_lora_state_dict'] = actor_vision_encoder.get_lora_state_dict()
        return ckpt

    def _run_validation():
        """使用 EMA 权重运行验证，返回验证指标。"""
        original_diffusion_policy = model.diffusion_policy
        model.diffusion_policy = ema.averaged_model
        model.diffusion_policy.eval()
        try:
            return validate(
                model, intent_vision_encoder, val_dataloader, config, device,
                actor_vision_encoder=actor_vision_encoder,
            )
        finally:
            model.diffusion_policy = original_diffusion_policy

    # 每个 optimizer step 结束后由 train_one_epoch 回调此函数
    # epoch_ctx 是一个容器 [epoch_idx, rolling_train_loss, rolling_train_wrist_loss]
    epoch_ctx = [0, float('nan'), float('nan')]

    def _step_callback(cur_global_step):
        nonlocal best_val_loss
        should_val = val_freq_steps > 0 and (cur_global_step - last_val_step[0]) >= val_freq_steps
        should_save = save_freq_steps > 0 and (cur_global_step - last_save_step[0]) >= save_freq_steps

        if not (should_val or should_save):
            return

        cur_epoch_idx = epoch_ctx[0]
        cur_train_loss = epoch_ctx[1]
        cur_train_wrist_loss = epoch_ctx[2]

        # 验证
        if should_val:
            print(f"\n[Step {cur_global_step}] 触发中途验证...")
            v_metrics = _run_validation()
            v_loss = v_metrics['loss']
            v_wrist_loss = v_metrics['wrist_pos_loss']
            last_val_step[0] = cur_global_step
            print(
                f"[Step {cur_global_step}] Val "
                f"total={v_loss:.4f}, orig={v_metrics['orig_loss']:.4f}, "
                f"wpos={v_metrics['wrist_pos_loss']:.4f}, "
                f"wrot={v_metrics['wrist_rot_loss']:.4f}, "
                f"wsm={v_metrics['wrist_smooth_loss']:.4f}"
            )
            writer.add_scalar('Val_Loss/step', v_loss, cur_global_step)
            writer.add_scalar('Val_Wrist_Loss/step', v_wrist_loss, cur_global_step)
            writer.add_scalar('Val_Orig_Loss/step', v_metrics['orig_loss'], cur_global_step)
            writer.add_scalar('Val_WristRot_Loss/step', v_metrics['wrist_rot_loss'], cur_global_step)
            writer.add_scalar('Val_WristSmooth_Loss/step', v_metrics['wrist_smooth_loss'], cur_global_step)
            if use_wandb and WANDB_AVAILABLE:
                wandb.log({
                    'global_step': cur_global_step,
                    'val/loss_step': v_loss,
                    'loss/orig/val_step': v_metrics['orig_loss'],
                    'val/loss_wrist_pos_step': v_wrist_loss,
                    'loss/wrist_pos/val_step': v_wrist_loss,
                    'loss/wrist_rot/val_step': v_metrics['wrist_rot_loss'],
                    'loss/wrist_smooth/val_step': v_metrics['wrist_smooth_loss'],
                    'loss/wrist_pos_weighted/val_step': v_metrics['wrist_pos_weighted_loss'],
                    'loss/wrist_rot_weighted/val_step': v_metrics['wrist_rot_weighted_loss'],
                    'loss/wrist_smooth_weighted/val_step': v_metrics['wrist_smooth_weighted_loss'],
                })

            # 最佳模型
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_path = os.path.join(args.output_dir, 'best_checkpoint.pth')
                torch.save(
                    _build_checkpoint(
                        cur_epoch_idx,
                        cur_train_loss,
                        v_loss,
                        cur_train_wrist_loss,
                        v_wrist_loss,
                    ),
                    best_path,
                )
                print(f"[Step {cur_global_step}] ✅ 最佳模型已保存 (val_loss={v_loss:.4f}): {best_path}")
        else:
            # 不验证时也要知道 v_loss（如果 should_save）——尝试用最近一次记录的
            v_loss = None
            v_wrist_loss = None

        # 保存检查点
        if should_save:
            ckpt_path = os.path.join(args.output_dir, f'checkpoint_step_{cur_global_step}.pth')
            torch.save(
                _build_checkpoint(
                    cur_epoch_idx,
                    cur_train_loss,
                    v_loss if v_loss is not None else float('nan'),
                    cur_train_wrist_loss,
                    v_wrist_loss if v_wrist_loss is not None else float('nan'),
                ),
                ckpt_path,
            )
            last_save_step[0] = cur_global_step
            print(f"[Step {cur_global_step}] ✅ 检查点已保存: {ckpt_path}")

    # 训练循环
    for epoch in range(start_epoch, config["training"]["epochs"]):
        epoch_ctx[0] = epoch
        if train_batch_sampler is not None:
            train_batch_sampler.set_epoch(epoch)
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{config['training']['epochs']}")
        print(f"{'='*80}")
        
        # 训练
        train_metrics = train_one_epoch(
            model, intent_vision_encoder, train_dataloader, optimizer, scheduler,
            scaler, epoch, config, writer, global_step, device, use_wandb, ema,
            actor_vision_encoder=actor_vision_encoder,
            finetune_intent_dino=finetune_intent_dino,
            finetune_actor_dino=finetune_actor_dino,
            step_callback=_step_callback,
        )
        train_loss = train_metrics['loss']
        train_wrist_loss = train_metrics['wrist_pos_loss']
        epoch_ctx[1] = train_loss
        epoch_ctx[2] = train_wrist_loss
        
        # epoch 结束时的验证（仅在 val_freq_steps=0 时运行，即按 epoch 验证模式）
        # 如果 val_freq_steps > 0，则只在固定步数验证，跳过 epoch 结束时的强制验证
        if val_freq_steps == 0:
            print(f"\n[Epoch {epoch+1} 结束] 运行验证...")
            val_metrics = _run_validation()
            val_loss = val_metrics['loss']
            val_wrist_loss = val_metrics['wrist_pos_loss']
            last_val_step[0] = global_step[0]
        else:
            # 使用最近一次 step-level 验证的结果（如果有的话）
            print(f"\n[Epoch {epoch+1} 结束] 跳过 epoch 验证（使用 step-level 验证结果）")
            # 如果本 epoch 内没有运行过 step-level 验证，则运行一次
            if last_val_step[0] < global_step[0] - len(train_dataloader) + 1:
                print(f"[Epoch {epoch+1}] 本 epoch 内未运行过验证，运行 epoch 验证...")
                val_metrics = _run_validation()
                val_loss = val_metrics['loss']
                val_wrist_loss = val_metrics['wrist_pos_loss']
                last_val_step[0] = global_step[0]
            else:
                # 复用已验证的结果，避免重复运行
                val_loss = float('nan')
                val_wrist_loss = float('nan')
                # 构造一个空的 val_metrics 用于后续日志记录
                val_metrics = {
                    'loss': float('nan'),
                    'orig_loss': float('nan'),
                    'wrist_pos_loss': float('nan'),
                    'wrist_rot_loss': float('nan'),
                    'wrist_smooth_loss': float('nan'),
                    'wrist_pos_weighted_loss': float('nan'),
                    'wrist_rot_weighted_loss': float('nan'),
                    'wrist_smooth_weighted_loss': float('nan'),
                }

        # 记录
        writer.add_scalars('Loss_per_Epoch', {'train': train_loss, 'val': val_loss}, epoch)
        writer.add_scalars('Loss_per_Epoch_Wrist', {'train': train_wrist_loss, 'val': val_wrist_loss}, epoch)
        writer.add_scalars('Loss_per_Epoch_Orig', {'train': train_metrics['orig_loss'], 'val': val_metrics['orig_loss']}, epoch)
        writer.add_scalars('Loss_per_Epoch_WristRot', {'train': train_metrics['wrist_rot_loss'], 'val': val_metrics['wrist_rot_loss']}, epoch)
        writer.add_scalars('Loss_per_Epoch_WristSmooth', {'train': train_metrics['wrist_smooth_loss'], 'val': val_metrics['wrist_smooth_loss']}, epoch)
        writer.add_scalar('Val_Loss/step', val_loss, global_step[0])
        writer.add_scalar('Val_Wrist_Loss/step', val_wrist_loss, global_step[0])
        writer.add_scalar('Val_Orig_Loss/step', val_metrics['orig_loss'], global_step[0])
        writer.add_scalar('Val_WristRot_Loss/step', val_metrics['wrist_rot_loss'], global_step[0])
        writer.add_scalar('Val_WristSmooth_Loss/step', val_metrics['wrist_smooth_loss'], global_step[0])
        if use_wandb and WANDB_AVAILABLE:
            wandb.log({
                'epoch': epoch,
                'loss_epoch/train': train_loss,
                'loss_epoch/val': val_loss,
                'loss/orig/train_epoch': train_metrics['orig_loss'],
                'loss/orig/val_epoch': val_metrics['orig_loss'],
                'loss_epoch_wrist/train': train_wrist_loss,
                'loss_epoch_wrist/val': val_wrist_loss,
                'loss/wrist_pos/train_epoch': train_wrist_loss,
                'loss/wrist_pos/val_epoch': val_wrist_loss,
                'loss/wrist_rot/train_epoch': train_metrics['wrist_rot_loss'],
                'loss/wrist_rot/val_epoch': val_metrics['wrist_rot_loss'],
                'loss/wrist_smooth/train_epoch': train_metrics['wrist_smooth_loss'],
                'loss/wrist_smooth/val_epoch': val_metrics['wrist_smooth_loss'],
                'loss/wrist_pos_weighted/train_epoch': train_metrics['wrist_pos_weighted_loss'],
                'loss/wrist_pos_weighted/val_epoch': val_metrics['wrist_pos_weighted_loss'],
                'loss/wrist_rot_weighted/train_epoch': train_metrics['wrist_rot_weighted_loss'],
                'loss/wrist_rot_weighted/val_epoch': val_metrics['wrist_rot_weighted_loss'],
                'loss/wrist_smooth_weighted/train_epoch': train_metrics['wrist_smooth_weighted_loss'],
                'loss/wrist_smooth_weighted/val_epoch': val_metrics['wrist_smooth_weighted_loss'],
                'global_step': global_step[0],
                'val/loss_step': val_loss,
                'val/loss_wrist_pos_step': val_wrist_loss,
                'loss/orig/val_step': val_metrics['orig_loss'],
                'loss/wrist_pos/val_step': val_wrist_loss,
                'loss/wrist_rot/val_step': val_metrics['wrist_rot_loss'],
                'loss/wrist_smooth/val_step': val_metrics['wrist_smooth_loss'],
                'loss/wrist_pos_weighted/val_step': val_metrics['wrist_pos_weighted_loss'],
                'loss/wrist_rot_weighted/val_step': val_metrics['wrist_rot_weighted_loss'],
                'loss/wrist_smooth_weighted/val_step': val_metrics['wrist_smooth_weighted_loss'],
            })
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(
            f"  Train total/orig: {train_loss:.4f} / {train_metrics['orig_loss']:.4f}"
        )
        print(
            f"  Train wrist pos/rot/smooth: "
            f"{train_metrics['wrist_pos_loss']:.4f} / "
            f"{train_metrics['wrist_rot_loss']:.4f} / "
            f"{train_metrics['wrist_smooth_loss']:.4f}"
        )
        print(
            f"  Val total/orig:   {val_loss:.4f} / {val_metrics['orig_loss']:.4f}"
        )
        print(
            f"  Val wrist pos/rot/smooth: "
            f"{val_metrics['wrist_pos_loss']:.4f} / "
            f"{val_metrics['wrist_rot_loss']:.4f} / "
            f"{val_metrics['wrist_smooth_loss']:.4f}"
        )
        print(f"  Global Step: {global_step[0]}")
        
        # 保存 epoch 检查点
        epoch_ckpt_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pth')
        torch.save(_build_checkpoint(epoch, train_loss, val_loss, train_wrist_loss, val_wrist_loss), epoch_ckpt_path)
        last_save_step[0] = global_step[0]
        print(f"  ✅ Epoch 检查点已保存: {epoch_ckpt_path}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_checkpoint_path = os.path.join(args.output_dir, 'best_checkpoint.pth')
            torch.save(
                _build_checkpoint(epoch, train_loss, val_loss, train_wrist_loss, val_wrist_loss),
                best_checkpoint_path,
            )
            print(f"  ✅ 最佳模型已保存 (val_loss={val_loss:.4f}): {best_checkpoint_path}")
    
    print("\n训练完成!")
    writer.close()
    if use_wandb:
        wandb.finish()


def parse_args():
    parser = argparse.ArgumentParser(description="Stage-2: 整体模型预训练 (VITRA)")
    parser.add_argument("--config_path", type=str, required=True,
                       help="配置文件路径")
    parser.add_argument("--output_dir", type=str, default="outputs/stage2_vitra",
                       help="输出目录")
    parser.add_argument("--log_dir", type=str, default="logs",
                       help="终端训练日志目录")
    parser.add_argument("--no_log_file", action="store_true",
                       help="不将终端输出镜像写入logs目录")
    parser.add_argument("--stage1_checkpoint", type=str, default=None,
                       help="Stage-1检查点路径（可选，优先级高于配置文件）")
    parser.add_argument("--resume", type=str, default=None,
                       help="从Stage-2检查点恢复训练（优先级高于配置文件中的resume_checkpoint）")
    parser.add_argument("--dataloader_num_workers", type=int, default=4,
                       help="DataLoader工作进程数")
    
    # WandB配置
    parser.add_argument("--use_wandb", action="store_true",
                       help="是否使用WandB")
    parser.add_argument("--wandb_project", type=str, default="dexterous-stage2",
                       help="WandB项目名称")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                       help="WandB运行名称")
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    from train.common.terminal_logging import tee_terminal_to_log

    with tee_terminal_to_log(
        log_dir=args.log_dir,
        prefix="legacy_stage2",
        enabled=not args.no_log_file,
    ):
        train_stage2(args)
