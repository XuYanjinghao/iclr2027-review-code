#!/usr/bin/env python
# coding=utf-8
"""
Stage-2 推理脚本

功能:
- 加载 Stage-2 训练好的模型权重
- 使用 DINOv3 视觉编码器提取特征
- 运行 DexterousMapping 模型进行推理
- 支持从 VITRA 数据集加载演示数据
- 输出预测的动作序列 (MANO-D162 格式)
- 支持动作块时间集成策略（更平滑的动作输出）

使用方法:
    # 使用数据集样本推理
    python scripts/infer_stage2.py \
        --checkpoint checkpoints/stage2_vitra/checkpoint_epoch_5.pth \
        --config configs/train/stage2_vitra_config.yaml \
        --sample_idx 0

    # 使用模拟数据测试
    python scripts/infer_stage2.py \
        --checkpoint checkpoints/stage2_vitra/checkpoint_epoch_5.pth \
        --config configs/train/stage2_vitra_config.yaml \
        --mock_data
    
    # 使用时间集成策略
    python scripts/infer_stage2.py \
        --checkpoint checkpoints/stage2_vitra/checkpoint_epoch_5.pth \
        --config configs/train/stage2_vitra_config.yaml \
        --use_temporal_ensemble --exec_horizon 8
"""

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import time

import numpy as np
import torch
import yaml
from tqdm import tqdm

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dataset.stage2_target_representation import (
    build_stage2_actor_proprio_stats,
    build_stage2_target_stats,
    future_action_absolute_to_target,
    future_action_target_to_absolute,
    resolve_future_wrist_target_mode,
    zscore_normalize_action,
)


# ──────────────────────── 反归一化工具（processed_data LeRobot 格式）────────────────────────
_DINOV3_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_DINOV3_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# processed_data 默认路径
_DEFAULT_DATASET_PATHS = [
    "/path/to/workspace/processed_data/H2O",
    "/path/to/workspace/processed_data/ARCTIC",
    "/path/to/workspace/processed_data/DexYCB",
    "/path/to/workspace/processed_data/HOI4D",
    "/path/to/workspace/processed_data/HOT3D",
    "/path/to/workspace/processed_data/TACO",
]


def _normalize_chw_uint8(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 CHW 图像 → ImageNet 归一化 float32。支持 [B, T, C, H, W] 或 [B, C, H, W]"""
    images = images.to(device).float() / 255.0
    mean = _DINOV3_MEAN.to(device)
    std  = _DINOV3_STD.to(device)
    if images.dim() == 5:
        B, T, C, H, W = images.shape
        images = images.view(B * T, C, H, W)
        images = (images - mean) / std
        images = images.view(B, T, C, H, W)
    else:
        images = (images - mean) / std
    return images


def _zscore_denorm(x_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """z-score 归一化的逆变换：(x - mean) / std → x = x_norm * std + mean。"""
    eps = 1e-6
    return x_norm * torch.clamp(std, min=eps) + mean


def denormalize_action(action_norm: torch.Tensor, stats: dict) -> torch.Tensor:
    """
    对 D324 归一化动作序列做反归一化。

    支持两种统计量格式：
    1. Stage-1 格式（324维独立统计）：action_mean / action_std
    2. Stage-2 格式（分组统计）：joint_angle_mean/std, wrist_delta_mean/std, joint_pos_mean/std

    返回：[T, 324] 反归一化后的动作。
    """
    if _looks_like_relative_quantile_stats(stats):
        raise ValueError(
            "infer_stage2.denormalize_action received relative-quantile action stats. "
            "This legacy helper only supports z-score/legacy residual stats. "
            "Use dataset.action_preprocessing.action_norm_to_absolute(..., anchor_state=...) "
            "or the v2_stage2 runtime runner for dataset/action_normalizer_relative_quantile.json."
        )

    result = action_norm.clone().float()
    
    # 检查统计量格式
    if 'action_mean' in stats and 'action_std' in stats:
        # Stage-1 格式：324维独立统计
        mean = torch.tensor(stats['action_mean'], dtype=torch.float32)
        std = torch.tensor(stats['action_std'], dtype=torch.float32)
        result = _zscore_denorm(action_norm, mean, std)
        return result
    
    # Stage-2 格式：分组统计
    mean_angle = torch.tensor(stats['joint_angle_mean'], dtype=torch.float32)  # [96]
    std_angle  = torch.tensor(stats['joint_angle_std'],  dtype=torch.float32)  # [96]
    mean_delta = torch.tensor(stats['wrist_delta_mean'], dtype=torch.float32)  # [6]
    std_delta  = torch.tensor(stats['wrist_delta_std'],  dtype=torch.float32)  # [6]
    mean_jpos  = torch.tensor(stats['joint_pos_mean'],   dtype=torch.float32)  # [126]
    std_jpos   = torch.tensor(stats['joint_pos_std'],    dtype=torch.float32)  # [126]

    # 1. 关节角 [0:96]：左右手共享同一套统计量
    result[:, 0:96]    = _zscore_denorm(action_norm[:, 0:96],    mean_angle, std_angle)
    result[:, 162:258] = _zscore_denorm(action_norm[:, 162:258], mean_angle, std_angle)

    # 2. 平移 delta → cumsum 重建绝对 wrist position 序列
    left_delta  = _zscore_denorm(action_norm[:, 96:99],   mean_delta[0:3], std_delta[0:3])
    right_delta = _zscore_denorm(action_norm[:, 258:261], mean_delta[3:6], std_delta[3:6])
    result[:, 96:99]   = torch.cumsum(left_delta,  dim=0)
    result[:, 258:261] = torch.cumsum(right_delta, dim=0)

    # 3. 关节位置（wrist-relative 3D keypoints，物理单位：米）
    result[:, 99:162]  = _zscore_denorm(action_norm[:, 99:162],  mean_jpos[0:63],   std_jpos[0:63])
    result[:, 261:324] = _zscore_denorm(action_norm[:, 261:324], mean_jpos[63:126], std_jpos[63:126])

    return result


def _looks_like_relative_quantile_stats(stats: dict) -> bool:
    return (
        stats.get("statistics_version") == "relative_quantile_v1"
        or stats.get("normalization") == "quantile"
        or stats.get("representation") == "relative_to_anchor"
        or ("action_q01" in stats and "action_q99" in stats)
    )


def apply_dof_valid_mask(
    action_tensor: torch.Tensor,
    valid_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """按逐 DoF valid_mask 清零无效维度，避免单手样本的无效手在后处理后复活。"""
    if valid_mask is None:
        return action_tensor

    mask = valid_mask.to(action_tensor.device)
    while mask.dim() < action_tensor.dim():
        mask = mask.unsqueeze(0)
    return action_tensor * mask.to(action_tensor.dtype)


def collapse_valid_mask_to_static_hand_mask(
    valid_mask: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """将 [T, 324] 逐时序 valid_mask 压成整段固定 hand mask，用于推理时持续抑制缺失手。"""
    if valid_mask is None:
        return None
    if valid_mask.dim() != 2:
        return valid_mask
    hand_active = (valid_mask.float().sum(dim=0, keepdim=True) > 0).to(valid_mask.dtype)
    return hand_active


def get_stats_for_combo(dataset, combo_idx: int) -> dict:
    """从 Stage2CrossCombinationDataset 中取得 actor episode 的 preprocess_stats。"""
    combo = dataset.combinations[combo_idx]
    ep    = dataset.episodes[combo['actor_ep_idx']]
    if ep['lerobot_ds'].preprocess_stats is None:
        raise ValueError(f"Episode {combo['actor_ep_idx']} 无 preprocess_stats")
    return ep['lerobot_ds'].preprocess_stats


def _load_video_frames(
    dataset_path,
    episode_index: int,
    start_idx: int,
    num_frames: int,
) -> np.ndarray:
    """
    从 LeRobot 格式 episode 视频文件中读取连续帧。

    路径约定：{dataset_path}/videos/chunk-000/observation.images.first_person/file-{episode_index:06d}.mp4

    注意：episode_index 必须为 parquet 中的 episode_index（与动作数据对应），
    而非 episodes 列表的索引，否则会导致视频与动作来自不同相机视角。

    返回：[num_frames, H, W, 3] uint8，帧不足时用最后一帧填充。
    如视频文件不存在则返回黑色背景。
    """
    try:
        from decord import VideoReader, cpu as decord_cpu
        video_file = (
            Path(dataset_path) / 'videos' / 'chunk-000'
            / 'observation.images.first_person'
            / f'file-{episode_index:06d}.mp4'
        )
        if not video_file.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_file}")

        vr = VideoReader(str(video_file), ctx=decord_cpu(0))
        total = len(vr)
        start_idx = max(0, min(start_idx, total - 1))
        end = min(start_idx + num_frames, total)
        frame_indices = list(range(start_idx, end))
        frames = vr.get_batch(frame_indices).asnumpy()  # [T, H, W, 3]

        # 末尾填充（帧数不足时重复最后一帧）
        if frames.shape[0] < num_frames:
            last = frames[-1:]
            pad  = np.repeat(last, num_frames - frames.shape[0], axis=0)
            frames = np.concatenate([frames, pad], axis=0)

        return frames.astype(np.uint8)
    except Exception as e:
        print(f"  ⚠️ 无法读取视频帧（使用黑色背景）: {e}")
        return np.zeros((num_frames, 224, 224, 3), dtype=np.uint8)


def _coerce_mano_beta(beta_value) -> Optional[Dict[str, List[float]]]:
    """将 episode metadata 中的 mano_beta 标准化为 {'left': [10], 'right': [10]}。"""
    if not isinstance(beta_value, dict):
        return None

    result: Dict[str, List[float]] = {}
    for side in ("left", "right"):
        side_value = beta_value.get(side)
        if side_value is None:
            continue
        beta = np.asarray(side_value, dtype=np.float32).reshape(-1)
        if beta.size != 10:
            continue
        result[side] = beta.tolist()

    return result or None


def _extract_mano_beta_from_episode_entry(episode_entry: Dict) -> Optional[Dict[str, List[float]]]:
    """从 LeRobot episode 索引项里提取可视化用的真实 beta。"""
    if not isinstance(episode_entry, dict):
        return None

    candidates = []
    episode_metadata = episode_entry.get("episode_metadata")
    if isinstance(episode_metadata, dict):
        candidates.append(episode_metadata)
    candidates.append(episode_entry)

    for candidate in candidates:
        beta = _coerce_mano_beta(candidate.get("mano_beta"))
        if beta:
            return beta

    return None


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
        print(f"   ⚠️ {description} 中以下键在当前模型不存在，已跳过: {skipped_missing[:10]}{'...' if len(skipped_missing) > 10 else ''}")
    if skipped_shape:
        print(f"   ⚠️ {description} 中以下键 shape 不匹配，已跳过: {skipped_shape[:10]}{'...' if len(skipped_shape) > 10 else ''}")

    return missing_keys, unexpected_keys



class Stage2Inference:
    """Stage-2 推理封装类"""
    
    def __init__(
        self,
        config_path: str,
        checkpoint_path: str,
        device: str = 'cuda',
        use_amp: bool = True,
        amp_dtype: str = 'bfloat16',
        intent_checkpoint_path: str | None = None,
    ):
        """
        初始化推理模型
        
        Args:
            config_path: 模型配置文件路径
            checkpoint_path: 模型权重路径（含 intent_branch + DiT）
            device: 推理设备
            use_amp: 是否使用混合精度
            amp_dtype: 混合精度类型
            intent_checkpoint_path: 意图支路权重路径（可选，覆盖主 checkpoint 中的 intent_branch）
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.use_amp = use_amp
        self.amp_dtype = torch.bfloat16 if amp_dtype == 'bfloat16' else torch.float16
        
        print(f"\n{'='*60}")
        print(f"Stage-2 推理初始化")
        print(f"{'='*60}")
        print(f"设备: {self.device}")
        
        # 加载配置
        self.config = self._load_config(config_path)
        print(f"✅ 配置加载完成: {config_path}")
        
        # 创建视觉编码器（意图/执行分支分别与训练保持一致）
        self.intent_vision_encoder, self.actor_vision_encoder = self._create_vision_encoders()
        # 兼容旧调用方：默认共享接口指向意图分支 encoder。
        self.vision_encoder = self.intent_vision_encoder
        
        # 创建模型
        self.model = self._create_model()
        self.intent_vision_token_mode = self.model.intent_branch.vision_token_mode
        
        # 加载权重
        self._load_checkpoint(checkpoint_path, intent_checkpoint_path=intent_checkpoint_path)
        
        # 设置为推理模式
        self.model.eval()
        self.intent_vision_encoder.eval()
        self.actor_vision_encoder.eval()
        
        print(f"\n✅ Stage-2 推理模型初始化完成")
        print(f"   动作维度: {self.config['common']['action_dim']}")
        print(f"   预测时间步: {self.config['common']['pred_horizon']}")
        print(f"   意图视觉token模式: {self.intent_vision_token_mode}")
        print(f"   意图融合方式: {self.model.intent_branch.fusion_type}")
        
        # 动作执行器（用于时间集成）
        self._action_executor = None
    
    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def _build_vision_encoder(self):
        """构建单个 DINOv3 视觉编码器实例。"""
        from models.multimodal_encoder.dinov3_encoder import DINOv3VisionEncoder

        dinov3_weights = self.config.get('dinov3_weights')
        vision_encoder = DINOv3VisionEncoder(
            model_name="dinov3_vitb16",
            pretrained_path=dinov3_weights,
            freeze=True,
        )
        vision_encoder.to(self.device)
        return vision_encoder

    def _create_vision_encoders(self):
        """创建与训练配置一致的意图/执行视觉编码器。"""
        print("\n创建 DINOv3 视觉编码器...")
        dinov3_weights = self.config.get('dinov3_weights')

        finetune_cfg = self.config.get('training', {}).get('finetune_dinov3', {})
        self.finetune_intent_dino = bool(finetune_cfg.get('finetune_intent', False))
        self.finetune_actor_dino = bool(finetune_cfg.get('finetune_actor', False))
        self.dino_lora_r = int(finetune_cfg.get('lora_r', 8))
        self.dino_lora_alpha = int(finetune_cfg.get('lora_alpha', 16))
        self.dino_lora_dropout = float(finetune_cfg.get('lora_dropout', 0.0))

        intent_encoder = self._build_vision_encoder()
        separate_actor_encoder = self.finetune_intent_dino or self.finetune_actor_dino
        actor_encoder = self._build_vision_encoder() if separate_actor_encoder else intent_encoder

        if self.finetune_intent_dino:
            intent_encoder.apply_lora(
                r=self.dino_lora_r,
                lora_alpha=self.dino_lora_alpha,
                lora_dropout=self.dino_lora_dropout,
            )
        if self.finetune_actor_dino:
            actor_encoder.apply_lora(
                r=self.dino_lora_r,
                lora_alpha=self.dino_lora_alpha,
                lora_dropout=self.dino_lora_dropout,
            )

        print("✅ DINOv3 视觉编码器创建完成")
        print(f"   意图分支 LoRA: {'开启' if self.finetune_intent_dino else '关闭'}")
        print(f"   执行分支 LoRA: {'开启' if self.finetune_actor_dino else '关闭'}")
        print(f"   视觉编码器实例: {'双实例' if separate_actor_encoder else '单实例共享'}")
        return intent_encoder, actor_encoder
    
    def _create_model(self):
        """创建 DexterousMapping 模型"""
        from models.dexterous_mapping_runner import DexterousMappingRunner
        
        print("\n创建 DexterousMapping 模型...")
        
        model = DexterousMappingRunner(
            action_dim=self.config['common']['action_dim'],
            pred_horizon=self.config['common']['pred_horizon'],
            config=self.config['model'],
            vision_dim=self.config['model']['vision_dim'],
            intent_cond_len=self.config['model']['intent_cond_len'],
            vision_cond_len=self.config['model']['vision_cond_len'],
            proprio_dim=self.config['model']['proprio_dim'],
            dtype=torch.float32,
        )
        model.to(self.device)
        
        # 统计参数量
        total_params = sum(p.numel() for p in model.parameters())
        print(f"✅ 模型创建完成, 参数量: {total_params:,}")
        
        return model
    
    def _load_checkpoint(self, checkpoint_path: str, intent_checkpoint_path: str | None = None):
        """加载模型权重
        
        Args:
            checkpoint_path: 主模型权重路径（含 intent_branch + DiT）
            intent_checkpoint_path: 意图支路权重路径（可选，覆盖主 checkpoint 中的 intent_branch）
        """
        print(f"\n加载权重: {checkpoint_path}")
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"权重文件不存在: {checkpoint_path}")
        
        # 先在 CPU 上反序列化 checkpoint，避免将 optimizer / EMA 等训练态对象一并塞进 GPU 显存。
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 获取 state_dict
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        # 加载主权重
        missing_keys, unexpected_keys = load_compatible_state_dict(
            self.model,
            state_dict,
            description="主 checkpoint",
        )
        
        print(f"✅ 主权重加载完成")
        if 'epoch' in checkpoint:
            print(f"   Epoch: {checkpoint['epoch'] + 1}")
        if 'train_loss' in checkpoint:
            print(f"   Train Loss: {checkpoint['train_loss']:.4f}")
        if 'val_loss' in checkpoint:
            print(f"   Val Loss: {checkpoint['val_loss']:.4f}")
        
        if len(missing_keys) > 0:
            print(f"   ⚠️ Missing keys: {len(missing_keys)}")
        if len(unexpected_keys) > 0:
            print(f"   ⚠️ Unexpected keys: {len(unexpected_keys)}")

        # 验证/选 best checkpoint 时使用的是 EMA diffusion_policy；推理优先加载 EMA。
        if 'ema_state_dict' in checkpoint:
            self.model.diffusion_policy.load_state_dict(checkpoint['ema_state_dict'], strict=True)
            print("   ✅ 已加载 EMA diffusion_policy 用于推理")

        if self.finetune_intent_dino and 'intent_dinov3_lora_state_dict' in checkpoint:
            self.intent_vision_encoder.load_lora_state_dict(checkpoint['intent_dinov3_lora_state_dict'])
            print("   ✅ 已恢复意图分支 DINOv3 LoRA")
        if self.finetune_actor_dino and 'actor_dinov3_lora_state_dict' in checkpoint:
            self.actor_vision_encoder.load_lora_state_dict(checkpoint['actor_dinov3_lora_state_dict'])
            print("   ✅ 已恢复执行分支 DINOv3 LoRA")
        
        # 可选：用意图支路权重覆盖
        if intent_checkpoint_path and os.path.exists(intent_checkpoint_path):
            self._load_intent_checkpoint(intent_checkpoint_path)

        # 释放训练态 checkpoint 占用的 CPU/GPU 临时内存
        del checkpoint
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
    
    def _load_intent_checkpoint(self, intent_checkpoint_path: str):
        """从单独文件加载意图支路权重，覆盖主 checkpoint 中的 intent_branch"""
        print(f"\n加载意图支路权重: {intent_checkpoint_path}")
        ckpt = torch.load(intent_checkpoint_path, map_location='cpu')
        if 'model_state_dict' in ckpt:
            sd = ckpt['model_state_dict']
        elif 'model' in ckpt:
            sd = ckpt['model']
        elif 'state_dict' in ckpt:
            sd = ckpt['state_dict']
        else:
            sd = ckpt
        intent_state = {k: v for k, v in sd.items() if k.startswith('intent_branch.')}
        if not intent_state:
            print("   ⚠️ 意图支路 checkpoint 中未找到 intent_branch.* 键，跳过")
            return

        normalized_intent_state = {}
        for key, value in intent_state.items():
            normalized_intent_state[key[len('intent_branch.'):]] = value

        try:
            missing_keys, unexpected_keys = self.model.intent_branch.load_state_dict(
                normalized_intent_state,
                strict=True,
            )
        except RuntimeError as exc:
            raise RuntimeError(
                "意图支路 checkpoint 与当前 Stage-2 intent_branch 结构或参数 shape 不一致，"
                "已停止加载，避免静默跳过后使用随机初始化参数。\n"
                f"原始错误:\n{exc}"
            ) from exc

        if missing_keys or unexpected_keys:
            raise RuntimeError(
                "意图支路 checkpoint 加载后仍存在键不匹配。"
                f" missing_keys={missing_keys}, unexpected_keys={unexpected_keys}"
            )

        print(f"   ✅ 已严格覆盖 intent_branch ({len(normalized_intent_state)} 个参数)")
        del ckpt
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _extract_intent_vision_features_chw(self, images: torch.Tensor) -> torch.Tensor:
        """从 CHW / TCHW 格式的意图图像中提取配置化视觉特征。"""
        batch_size, t_sparse, channels, height, width = images.shape
        images_flat = images.reshape(batch_size * t_sparse, channels, height, width)

        if self.intent_vision_token_mode == 'cls':
            features = self.intent_vision_encoder.forward_cls(images_flat)
            return features.reshape(batch_size, t_sparse, features.shape[-1])

        features = self.intent_vision_encoder.forward_patches(images_flat)
        return features.reshape(batch_size, t_sparse, features.shape[1], features.shape[2])

    @torch.no_grad()
    def _extract_actor_vision_features_chw(self, images: torch.Tensor) -> torch.Tensor:
        """从 CHW 格式的执行主体图像中提取 patch token。"""
        actor_chw = images.squeeze(1) if images.dim() == 5 else images
        return self.actor_vision_encoder.forward_patches(actor_chw)
    
    @torch.no_grad()
    def predict_from_lerobot_sample(self, sample: dict) -> torch.Tensor:
        """
        从 Stage2CrossCombinationDataset 样本格式直接运行推理。

        sample 字段：
          intent_vision_features : [T_sparse, 3, H, W] uint8
          intent_action          : [n_obs_steps, 324]  float32（归一化）
          intent_valid_mask      : [n_obs_steps, 324]  float32
          actor_vision_features  : [1, 3, H, W]        uint8
          actor_proprio          : [1, 324]             float32（归一化）

        返回：[pred_horizon, 324] float32 归一化空间预测动作（CPU）
        """
        device = self.device

        intent_img  = sample["intent_vision_features"].unsqueeze(0)   # [1, T, 3, H, W]
        intent_act  = sample["intent_action"].unsqueeze(0).to(device)
        intent_mask = sample["intent_valid_mask"].unsqueeze(0).to(device)
        actor_img   = sample["actor_vision_features"].unsqueeze(0)    # [1, 1, 3, H, W]
        actor_prop  = sample["actor_proprio"].unsqueeze(0).to(device)

        # uint8 CHW → ImageNet 归一化 float32
        intent_img = _normalize_chw_uint8(intent_img, device)   # [1, T, 3, H, W]
        actor_img  = _normalize_chw_uint8(actor_img,  device)   # [1, 1, 3, H, W]

        # 提取意图 / 执行主体视觉特征
        intent_vision = self._extract_intent_vision_features_chw(intent_img)
        actor_vision = self._extract_actor_vision_features_chw(actor_img)

        action_pred = self.model.predict_action(
            demo_vision_features=intent_vision,
            demo_action=intent_act,
            actor_vision_features=actor_vision,
            actor_proprio=actor_prop,
            demo_valid_mask=intent_mask,
        )
        static_valid_mask = collapse_valid_mask_to_static_hand_mask(sample.get("action_gt_valid_mask"))
        if static_valid_mask is not None:
            action_pred = apply_dof_valid_mask(
                action_pred,
                static_valid_mask.unsqueeze(0).to(device),
            )
        return action_pred[0].float().cpu()   # [pred_horizon, 324]

    @torch.no_grad()
    def extract_vision_features(
        self,
        images: torch.Tensor,
        mode: str = 'cls',
        encoder=None,
    ) -> torch.Tensor:
        """
        提取视觉特征
        
        Args:
            images: [B, H, W, C] 或 [B, T, H, W, C] 图像张量 (值范围0-1, NHWC格式)
            mode: 'cls' 返回CLS token, 'patches' 返回patch tokens
        Returns:
            features: [B, D] 或 [B, T, D] (cls模式) 
                     或 [B, N, D] 或 [B, T, N, D] (patches模式)
        """
        # 处理维度
        if images.dim() == 4:
            # [B, H, W, C] -> [B, C, H, W]
            images = images.permute(0, 3, 1, 2)
            batch_mode = False
        elif images.dim() == 5:
            # [B, T, H, W, C]
            B, T = images.shape[:2]
            images = images.permute(0, 1, 4, 2, 3)  # [B, T, C, H, W]
            images = images.reshape(B * T, *images.shape[2:])  # [B*T, C, H, W]
            batch_mode = True
        else:
            raise ValueError(f"Unexpected image shape: {images.shape}")
        
        images = images.to(self.device)
        encoder = encoder or self.intent_vision_encoder
        
        # 提取特征
        if mode == 'cls':
            features = encoder.forward_cls(images)  # [B, D] 或 [B*T, D]
        else:
            features = encoder.forward_patches(images)  # [B, N, D] 或 [B*T, N, D]
        
        # 恢复时间维度
        if batch_mode:
            if mode == 'cls':
                features = features.view(B, T, -1)  # [B, T, D]
            else:
                features = features.view(B, T, *features.shape[1:])  # [B, T, N, D]
        
        return features
    
    @torch.no_grad()
    def predict(
        self,
        intent_images: torch.Tensor,
        intent_actions: torch.Tensor,
        actor_image: torch.Tensor,
        actor_proprio: torch.Tensor,
        intent_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        运行推理预测
        
        Args:
            intent_images: [B, T_sparse, H, W, C] 意图演示的稀疏图像 (值范围0-1)
            intent_actions: [B, T_action, action_dim] 意图演示的动作序列 (D162格式)
            actor_image: [B, H, W, C] 执行主体的当前图像 (值范围0-1)
            actor_proprio: [B, proprio_dim] 执行主体的本体状态 (D162格式)
            intent_mask: [B, T_action, 2] 意图演示的有效性掩码 (可选)
            
        Returns:
            action_pred: [B, H, action_dim] 预测的动作序列 (D162格式)
        """
        # 确保张量在正确的设备上
        intent_images = intent_images.to(self.device)
        intent_actions = intent_actions.to(self.device)
        actor_image = actor_image.to(self.device)
        actor_proprio = actor_proprio.to(self.device)
        
        if intent_mask is not None:
            intent_mask = intent_mask.to(self.device)
        
        with torch.autocast(device_type='cuda', dtype=self.amp_dtype, enabled=self.use_amp):
            # 1. 提取意图演示的视觉特征（按配置选择 CLS 或 all_patches）
            intent_vision = self.extract_vision_features(
                intent_images,
                mode='cls' if self.intent_vision_token_mode == 'cls' else 'patches',
                encoder=self.intent_vision_encoder,
            )
            
            # 2. 提取执行主体的视觉特征 (patch tokens - 空间细节)
            actor_vision = self.extract_vision_features(
                actor_image,
                mode='patches',
                encoder=self.actor_vision_encoder,
            )  # [B, N_patches, D]
            
            # 3. 准备本体状态 [B, 1, proprio_dim]
            if actor_proprio.dim() == 2:
                actor_proprio = actor_proprio.unsqueeze(1)
            
            # 4. 构造有效性掩码
            if intent_mask is not None:
                action_dim = intent_actions.shape[-1]
                valid_mask = torch.zeros_like(intent_actions)
                # 旧版 VITRA 数据集的 hand mask 顺序是 [left, right]，
                # 而当前 D324 / 模型内部统一使用 [right | left]。
                valid_mask[:, :, :action_dim//2] = intent_mask[:, :, 1:2]  # 右手
                valid_mask[:, :, action_dim//2:] = intent_mask[:, :, 0:1]  # 左手
            else:
                valid_mask = None
            
            # 5. 运行模型推理
            action_pred = self.model.predict_action(
                demo_vision_features=intent_vision,
                demo_action=intent_actions,
                actor_vision_features=actor_vision,
                actor_proprio=actor_proprio,
                demo_valid_mask=valid_mask
            )
        
        return action_pred
        
    def create_action_executor(
        self,
        mode: str = "temporal_ensemble",
        exec_horizon: int = 8,
        temporal_weight: float = 0.01
    ):
        """创建动作执行器
            
        Args:
            mode: 执行模式
                - "simple": 简单分发，无时间集成
                - "temporal_ensemble": 带时间集成（推荐）
            exec_horizon: 每次执行的时间步数
            temporal_weight: 时间集成权重衰减因子（越小越平滑）
        """
        from infer.action_chunk_executor import ActionExecutorFactory
            
        pred_horizon = self.config['common']['pred_horizon']
            
        self._action_executor = ActionExecutorFactory.create(
            policy_fn=None,  # 后续绑定
            pred_horizon=pred_horizon,
            exec_horizon=exec_horizon,
            mode=mode,
            temporal_weight=temporal_weight
        )
            
        print(f"\n✅ 动作执行器创建完成")
        print(f"   模式: {mode}")
        print(f"   预测窗口: {pred_horizon}")
        print(f"   执行窗口: {exec_horizon}")
        if mode == "temporal_ensemble":
            print(f"   时间集成权重: {temporal_weight}")
        
    def predict_single_step(
        self,
        intent_images: torch.Tensor,
        intent_actions: torch.Tensor,
        actor_image: torch.Tensor,
        actor_proprio: torch.Tensor,
        intent_mask: Optional[torch.Tensor] = None
    ) -> np.ndarray:
        """预测单步动作（带时间集成）
            
        这是实际部署时使用的接口，每次返回一个动作。
        需要先调用 create_action_executor() 创建执行器。
            
        Args:
            同 predict() 方法
        Returns:
            action: [action_dim] 单步动作（numpy数组）
        """
        if self._action_executor is None:
            raise RuntimeError("请先调用 create_action_executor() 创建动作执行器")
            
        # 构造观测字典
        obs = {
            'intent_images': intent_images,
            'intent_actions': intent_actions,
            'actor_image': actor_image,
            'actor_proprio': actor_proprio,
            'intent_mask': intent_mask
        }
            
        # 绑定策略函数（闭包）
        def policy_fn(obs_dict):
            action_pred = self.predict(
                intent_images=obs_dict['intent_images'],
                intent_actions=obs_dict['intent_actions'],
                actor_image=obs_dict['actor_image'],
                actor_proprio=obs_dict['actor_proprio'],
                intent_mask=obs_dict['intent_mask']
            )
            return action_pred
            
        # 临时绑定策略函数
        self._action_executor.policy_fn = policy_fn
            
        # 获取单步动作
        action = self._action_executor.get_action(obs)
            
        return action
        
    def reset_executor(self):
        """重置动作执行器（新 episode 开始时调用）"""
        if self._action_executor is not None:
            self._action_executor.reset()
    
    def predict_from_batch(self, batch: Dict) -> torch.Tensor:
        """
        从数据集 batch 格式推理
        
        Args:
            batch: 数据集返回的batch字典
            
        Returns:
            action_pred: [B, H, action_dim] 预测的动作序列
        """
        # 提取输入
        intent_images = batch['intent_demo']['image_list']  # [B, T, H, W, C]
        intent_actions = batch['intent_demo']['action_list']  # [B, T, action_dim]
        intent_mask = batch['intent_demo']['action_mask']  # [B, T, 2]
        
        actor_image = batch['actor_demo']['image']  # [B, H, W, C]
        actor_proprio = batch['actor_demo']['current_state']  # [B, proprio_dim]
        
        # 运行推理
        action_pred = self.predict(
            intent_images=intent_images,
            intent_actions=intent_actions,
            actor_image=actor_image,
            actor_proprio=actor_proprio,
            intent_mask=intent_mask
        )
        
        return action_pred


def run_inference_with_temporal_ensemble(
    inference_model: Stage2Inference,
    config: Dict,
    exec_horizon: int = 8,
    temporal_weight: float = 0.01,
    num_steps: int = 100,
    output_dir: Optional[str] = None
):
    """
    使用时间集成策略运行推理演示
    
    展示如何在连续控制场景中使用时间集成策略
    
    Args:
        inference_model: Stage2Inference 实例
        config: 配置字典
        exec_horizon: 执行窗口大小
        temporal_weight: 时间集成权重
        num_steps: 模拟执行的总步数
        output_dir: 输出目录
    """
    print(f"\n{'='*60}")
    print(f"时间集成推理演示")
    print(f"{'='*60}")
    
    # 创建动作执行器
    inference_model.create_action_executor(
        mode="temporal_ensemble",
        exec_horizon=exec_horizon,
        temporal_weight=temporal_weight
    )
    
    # 生成模拟输入数据
    t_sparse = 4
    t_action = 100
    image_size = 224
    action_dim = config['common']['action_dim']
    
    # 模拟意图演示输入（保持不变）
    intent_images = torch.rand(1, t_sparse, image_size, image_size, 3)
    intent_actions = torch.randn(1, t_action, action_dim) * 0.1
    intent_mask = torch.ones(1, t_action, 2)
    
    # 收集所有步的动作
    all_actions = []
    
    print(f"\n模拟执行 {num_steps} 步...")
    
    for step in range(num_steps):
        # 模拟执行主体的当前观测（每步略有变化）
        actor_image = torch.rand(1, image_size, image_size, 3)
        actor_proprio = torch.randn(1, action_dim) * 0.1
        
        # 获取单步动作（带时间集成）
        action = inference_model.predict_single_step(
            intent_images=intent_images,
            intent_actions=intent_actions,
            actor_image=actor_image,
            actor_proprio=actor_proprio,
            intent_mask=intent_mask
        )
        
        all_actions.append(action)
        
        # 每隔一定步数打印进度
        if (step + 1) % 20 == 0:
            cached = inference_model._action_executor.num_cached_predictions
            print(f"  步骤 {step + 1}/{num_steps}, 缓存预测数: {cached}")
    
    all_actions = np.array(all_actions)  # [num_steps, action_dim]
    
    print(f"\n✅ 时间集成推理完成")
    print(f"   输出形状: {all_actions.shape}")
    print(f"   动作范围: [{all_actions.min():.4f}, {all_actions.max():.4f}]")
    
    # 计算动作平滑度指标
    action_diff = np.diff(all_actions, axis=0)
    smoothness = np.mean(np.abs(action_diff))
    max_jump = np.max(np.abs(action_diff))
    
    print(f"\n动作平滑度指标:")
    print(f"   平均变化幅度: {smoothness:.6f}")
    print(f"   最大跳变: {max_jump:.6f}")
    
    # 保存结果
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "temporal_ensemble_actions.npy")
        np.save(output_path, all_actions)
        print(f"\n✅ 结果已保存: {output_path}")
    
    return all_actions


def generate_mock_data(
    batch_size: int = 1,
    t_sparse: int = 4,
    t_action: int = 100,  # 增加到100帧，确保超过t_patch(20)
    image_size: int = 224,
    action_dim: int = 324
) -> Dict[str, torch.Tensor]:
    """
    生成模拟数据用于测试
    
    Args:
        batch_size: 批次大小
        t_sparse: 意图演示的稀疏帧数
        t_action: 意图演示的动作序列长度
        image_size: 图像尺寸
        action_dim: 动作维度
        
    Returns:
        mock_batch: 模拟的batch数据
    """
    # 生成模拟图像 (随机颜色)
    intent_images = torch.rand(batch_size, t_sparse, image_size, image_size, 3)
    actor_image = torch.rand(batch_size, image_size, image_size, 3)
    
    # 生成模拟动作 (小范围随机值)
    intent_actions = torch.randn(batch_size, t_action, action_dim) * 0.1
    
    # 生成模拟掩码 (全1表示有效)
    intent_mask = torch.ones(batch_size, t_action, 2)
    
    # 生成模拟本体状态
    actor_proprio = torch.randn(batch_size, action_dim) * 0.1
    
    mock_batch = {
        'intent_demo': {
            'image_list': intent_images,
            'action_list': intent_actions,
            'action_mask': intent_mask,
        },
        'actor_demo': {
            'image': actor_image,
            'current_state': actor_proprio,
        }
    }
    
    return mock_batch


def run_inference_with_dataset(
    inference_model: Stage2Inference,
    config: Dict,
    sample_idx: int = 0,
    output_dir: Optional[str] = None
):
    """
    使用 VITRA 数据集运行推理
    
    Args:
        inference_model: Stage2Inference 实例
        config: 配置字典
        sample_idx: 样本索引
        output_dir: 输出目录
    """
    from dataset.vitra_dataset import VitraStage2Dataset, DataCollatorForStage2
    
    print(f"\n{'='*60}")
    print(f"从 VITRA 数据集加载样本 {sample_idx}")
    print(f"{'='*60}")
    
    # 创建验证集
    dataset = VitraStage2Dataset(
        video_root=config["dataset"]["video_root"],
        annotation_file=config["dataset"]["annotation_file"],
        label_folder=config["dataset"]["label_folder"],
        split_file=config["dataset"].get("split_file"),
        is_train=False,  # 使用验证集
        training_path=config["dataset"].get("val_path"),
        statistics_path=config["dataset"].get("statistics_path"),
        action_future_window_size=config["dataset"].get("action_future_window_size", 15),
        augmentation=False,
        target_image_height=config["common"]["image_size"],
        action_type=config["dataset"].get("action_type", "d162"),
    )
    
    print(f"✅ 验证集加载完成, 样本数: {len(dataset)}")
    
    if sample_idx >= len(dataset):
        print(f"⚠️ 样本索引 {sample_idx} 超出范围，使用索引 0")
        sample_idx = 0
    
    # 获取样本
    sample = dataset[sample_idx]
    
    # 使用 collator 处理成 batch 格式
    collator = DataCollatorForStage2(target_size=config["common"]["image_size"])
    batch = collator([sample])
    
    print(f"\n输入数据形状:")
    print(f"  Intent images: {batch['intent_demo']['image_list'].shape}")
    print(f"  Intent actions: {batch['intent_demo']['action_list'].shape}")
    print(f"  Actor image: {batch['actor_demo']['image'].shape}")
    print(f"  Actor proprio: {batch['actor_demo']['current_state'].shape}")
    
    # 运行推理
    print(f"\n运行推理...")
    start_time = time.time()
    
    action_pred = inference_model.predict_from_batch(batch)
    
    inference_time = time.time() - start_time
    print(f"✅ 推理完成, 耗时: {inference_time:.3f}s")
    print(f"   预测动作形状: {action_pred.shape}")
    
    # 转换为 numpy
    action_pred_np = action_pred.cpu().numpy()
    
    # 打印统计信息
    print(f"\n预测动作统计:")
    print(f"  min: {action_pred_np.min():.4f}")
    print(f"  max: {action_pred_np.max():.4f}")
    print(f"  mean: {action_pred_np.mean():.4f}")
    print(f"  std: {action_pred_np.std():.4f}")
    
    # 如果有 Ground Truth, 计算误差
    if 'action_gt' in batch:
        action_gt = batch['action_gt'].numpy()
        
        # 对齐长度
        min_len = min(action_pred_np.shape[1], action_gt.shape[1])
        pred_aligned = action_pred_np[:, :min_len]
        gt_aligned = action_gt[:, :min_len]
        
        mse = np.mean((pred_aligned - gt_aligned) ** 2)
        mae = np.mean(np.abs(pred_aligned - gt_aligned))
        
        print(f"\n与 Ground Truth 的误差:")
        print(f"  MSE: {mse:.6f}")
        print(f"  MAE: {mae:.6f}")
    
    # 保存结果
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"pred_sample_{sample_idx}.npy")
        np.save(output_path, action_pred_np)
        print(f"\n✅ 预测结果已保存: {output_path}")
    
    return action_pred


def run_inference_with_mock_data(
    inference_model: Stage2Inference,
    output_dir: Optional[str] = None
):
    """
    使用模拟数据运行推理测试
    
    Args:
        inference_model: Stage2Inference 实例
        output_dir: 输出目录
    """
    print(f"\n{'='*60}")
    print(f"使用模拟数据测试推理")
    print(f"{'='*60}")
    
    # 生成模拟数据
    # 注意: t_action 需要足够长（超过 t_patch=20），否则 ActionTokenizer 会生成空 patches
    mock_batch = generate_mock_data(
        batch_size=1,
        t_sparse=4,
        t_action=100,  # 增大到100帧，确保超过t_patch
        image_size=224,
        action_dim=324
    )
    
    print(f"模拟数据形状:")
    print(f"  Intent images: {mock_batch['intent_demo']['image_list'].shape}")
    print(f"  Intent actions: {mock_batch['intent_demo']['action_list'].shape}")
    print(f"  Actor image: {mock_batch['actor_demo']['image'].shape}")
    print(f"  Actor proprio: {mock_batch['actor_demo']['current_state'].shape}")
    
    # 运行推理
    print(f"\n运行推理...")
    start_time = time.time()
    
    action_pred = inference_model.predict_from_batch(mock_batch)
    
    inference_time = time.time() - start_time
    print(f"✅ 推理完成, 耗时: {inference_time:.3f}s")
    print(f"   预测动作形状: {action_pred.shape}")
    
    # 转换为 numpy
    action_pred_np = action_pred.cpu().numpy()
    
    # 打印统计信息
    print(f"\n预测动作统计:")
    print(f"  min: {action_pred_np.min():.4f}")
    print(f"  max: {action_pred_np.max():.4f}")
    print(f"  mean: {action_pred_np.mean():.4f}")
    print(f"  std: {action_pred_np.std():.4f}")
    
    # 保存结果
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "pred_mock_data.npy")
        np.save(output_path, action_pred_np)
        print(f"\n✅ 预测结果已保存: {output_path}")
    
    return action_pred


def run_inference_processed_data(
    inference_model: 'Stage2Inference',
    config: Dict,
    dataset_paths: list,
    output_dir: str,
    num_samples: int = 10,
    sample_stride: int = 1,
    seed: int = 42,
    task_filter: Optional[List[str]] = None,
    use_action_chunk: bool = True,
    split: str = "val",
    random_sample: bool = False,
    pairing_mode: str = "cross_episode",
    actor_start_mode: str = "inherit",
    fixed_actor_start_idx: Optional[int] = None,
) -> Path:
    """
    在 processed_data LeRobot 格式数据集上运行推理，反归一化预测结果并保存到磁盘。
    
    支持动作块时间集成策略，并沿 actor episode 的真实时间轴 rollout 到任务结束。

    输出格式（每个样本一个子目录）：
      {output_dir}/sample_{i:03d}_{task_id}/
        pred_denorm.npy        [T, 324] float32  反归一化预测动作（从 actor_start_idx+1 rollout 到 episode 结束）
        gt_denorm.npy          [T, 324] float32  对齐到同一 rollout 区间的 Ground Truth
        background_frames.npy  [T, H, W, 3] uint8 真实视频帧序列
        background.npy         [H, W, 3] uint8   单帧预览图（向后兼容）
        meta.json              {task_id, norm_mse, combo_idx, actor_start_idx}

    可直接传给 validation/run_vis_processed.py --pred_dir 进行可视化。

    Args:
        inference_model: 已初始化的 Stage2Inference 实例
        config:          模型配置字典
        dataset_paths:   processed_data 各子集路径列表
        output_dir:      推理结果保存目录
        num_samples:     最多处理的样本数
        sample_stride:   数据集遍历步长
        seed:            随机种子
        task_filter:     仅处理指定任务（可选，支持子字符串匹配）
        use_action_chunk: 是否使用动作块时间集成（默认True）
        split:           数据集划分 ('train' 或 'val', 默认 'val')
        random_sample:   是否随机采样样本（默认False，按顺序遍历）
        pairing_mode:    intent/actor 配对方式:
                         - "cross_episode": 不同 episode（默认）
                         - "same_episode": 同一 episode
                         - "all": 两者都允许
        actor_start_mode: actor 起始帧选择方式:
                         - "inherit": 沿用 stage2 配置里的 actor_stride 行为
                         - "random":  每个样本随机采样起始帧
                         - "fixed":   所有样本都从 fixed_actor_start_idx 开始
        fixed_actor_start_idx: actor_start_mode="fixed" 时使用的固定起始帧索引

    Returns:
        output_dir 的 Path 对象
    """
    import random as _random
    from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset
    from infer.action_chunk_executor import ActionExecutorFactory

    _random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    valid_pairing_modes = {"cross_episode", "same_episode", "all"}
    if pairing_mode not in valid_pairing_modes:
        raise ValueError(f"不支持的 pairing_mode={pairing_mode}，可选: {sorted(valid_pairing_modes)}")
    valid_actor_start_modes = {"inherit", "random", "fixed"}
    if actor_start_mode not in valid_actor_start_modes:
        raise ValueError(
            f"不支持的 actor_start_mode={actor_start_mode}，可选: {sorted(valid_actor_start_modes)}"
        )

    ds_cfg = config.get("dataset", {})
    future_wrist_target_mode = resolve_future_wrist_target_mode(config)
    configured_stats_path = ds_cfg.get("statistics_path")
    if configured_stats_path:
        global_stats_path = Path(configured_stats_path)
        if not global_stats_path.is_absolute():
            global_stats_path = (project_root / global_stats_path).resolve()
    else:
        global_stats_path = Path(__file__).parent.parent / "dataset" / "preprocess_stats_stage1.json"
    configured_state_stats_path = ds_cfg.get("state_statistics_path")
    if configured_state_stats_path:
        global_state_stats_path = Path(configured_state_stats_path)
        if not global_state_stats_path.is_absolute():
            global_state_stats_path = (project_root / global_state_stats_path).resolve()
    else:
        global_state_stats_path = global_stats_path
    configured_intent_action_stats_path = ds_cfg.get("intent_action_statistics_path")
    if configured_intent_action_stats_path:
        global_intent_action_stats_path = Path(configured_intent_action_stats_path)
        if not global_intent_action_stats_path.is_absolute():
            global_intent_action_stats_path = (
                project_root / global_intent_action_stats_path
            ).resolve()
    else:
        global_intent_action_stats_path = None

    configured_actor_stride = int(ds_cfg.get("actor_stride", 0))
    if actor_start_mode == "inherit":
        dataset_actor_stride = configured_actor_stride
    elif actor_start_mode == "random":
        dataset_actor_stride = 0
    else:
        if fixed_actor_start_idx is None:
            raise ValueError("actor_start_mode='fixed' 时必须提供 fixed_actor_start_idx")
        fixed_actor_start_idx = max(0, int(fixed_actor_start_idx))
        dataset_actor_stride = 0

    print(f"\n加载 processed_data {split}集...")
    dataset = Stage2CrossCombinationDataset(
        dataset_paths=dataset_paths,
        n_obs_steps=ds_cfg.get("n_obs_steps", 64),
        pred_horizon=config["common"].get("pred_horizon", 50),
        context_frames=ds_cfg.get("context_frames", 30),
        sparse_sample_rate=ds_cfg.get("sparse_sample_rate", 30),
        image_size=config["common"].get("image_size", 224),
        split=split,
        shuffle_combinations=random_sample,
        allow_self_combination=pairing_mode in {"same_episode", "all"},
        statistics_path=str(global_stats_path),
        state_statistics_path=str(global_state_stats_path),
        intent_action_statistics_path=(
            str(global_intent_action_stats_path)
            if global_intent_action_stats_path is not None
            else None
        ),
        actor_stride=dataset_actor_stride,
        future_wrist_target_mode=future_wrist_target_mode,
        required_data_schema=ds_cfg.get("required_data_schema"),
    )
    if actor_start_mode == "fixed":
        for combo in dataset.combinations:
            combo["actor_start_idx"] = fixed_actor_start_idx
    print(f"  {split}集样本总数: {len(dataset)}")
    print(f"  配对模式: {pairing_mode}")
    if actor_start_mode == "inherit":
        if dataset_actor_stride > 0:
            print(f"  起始帧模式: inherit（沿用 stage2 actor_stride={dataset_actor_stride}）")
        else:
            print("  起始帧模式: inherit（沿用 stage2 随机起始帧）")
    elif actor_start_mode == "random":
        print("  起始帧模式: random（每个样本随机起始帧）")
    else:
        print(f"  起始帧模式: fixed（固定从第 {fixed_actor_start_idx} 帧开始）")
    
    # 准备样本索引列表
    candidate_indices = []
    for idx, combo in enumerate(dataset.combinations):
        is_same_episode = combo["intent_ep_idx"] == combo["actor_ep_idx"]
        if pairing_mode == "cross_episode" and is_same_episode:
            continue
        if pairing_mode == "same_episode" and not is_same_episode:
            continue
        candidate_indices.append(idx)

    if not candidate_indices:
        raise ValueError(f"当前 pairing_mode={pairing_mode} 下没有可用样本，请检查数据集和任务过滤条件。")

    if random_sample:
        all_indices = list(candidate_indices)
        _random.shuffle(all_indices)
        print(f"  随机采样模式: 从 {len(all_indices)} 个样本中随机选择")
    else:
        all_indices = candidate_indices[::sample_stride]
        print(f"  顺序遍历模式: 步长 {sample_stride}, 共 {len(all_indices)} 个候选样本")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 加载全局预处理统计量（324维独立统计）
    global_stats = None
    if global_stats_path.exists():
        with open(global_stats_path, 'r') as f:
            _raw_stats = json.load(f)
        # 类型安全转换：字符串/布尔原样保留，标量转数组，数值列表转 float32 数组
        global_stats = {}
        for _k, _v in _raw_stats.items():
            if isinstance(_v, (str, bool)):
                global_stats[_k] = _v
            elif np.isscalar(_v):
                global_stats[_k] = np.asarray(_v)
            else:
                try:
                    global_stats[_k] = np.asarray(_v, dtype=np.float32)
                except (ValueError, TypeError):
                    global_stats[_k] = _v
        if (
            global_stats.get("joint_position_frame") != "wrist-relative"
            or global_stats.get("wrist_position_semantics") != "absolute-joint"
        ):
            raise RuntimeError(
                f"统计文件 {global_stats_path} 不是 absolute wrist + wrist-relative joints 版本。"
                "请重新运行 scripts/compute_preprocess_stats_stage1.py。"
            )
        print(f"  已加载全局统计文件: {global_stats_path}")
    else:
        print(f"  ⚠ 未找到全局统计文件: {global_stats_path}")
    target_stats = (
        build_stage2_target_stats(global_stats, future_wrist_target_mode)
        if global_stats is not None else None
    )
    actor_stats = build_stage2_actor_proprio_stats(global_stats) if global_stats is not None else None
    print(f"  Future wrist target mode: {future_wrist_target_mode}")

    # 获取动作块配置
    action_chunk_cfg = config.get("action_chunk", {})
    pred_horizon = config["common"].get("pred_horizon", 50)
    exec_horizon = action_chunk_cfg.get("exec_horizon", 8)
    temporal_weight = action_chunk_cfg.get("temporal_weight", 0.01)
    chunk_mode = action_chunk_cfg.get("mode", "temporal_ensemble")
    
    if use_action_chunk:
        print(f"\n✅ 启用动作块时间集成:")
        print(f"   模式: {chunk_mode}")
        print(f"   预测窗口: {pred_horizon}")
        print(f"   执行窗口: {exec_horizon}")
        print(f"   时间权重: {temporal_weight}")
    else:
        print(f"\n⚠️  动作块时间集成已禁用")

    collected = 0
    for raw_idx in all_indices:
        if collected >= num_samples:
            break

        task_id = dataset.combinations[raw_idx].get("task_id", "unknown")

        # 任务过滤：支持子字符串匹配
        if task_filter and not any(f in task_id for f in task_filter):
            continue

        print(f"\n── 样本 {collected + 1}/{num_samples} (idx={raw_idx}, task={task_id})")

        # 获取 actor episode 信息（视频加载用）
        actor_ep_idx = dataset.combinations[raw_idx]['actor_ep_idx']
        intent_ep_idx = dataset.combinations[raw_idx]['intent_ep_idx']
        actor_ep = dataset.episodes[actor_ep_idx]
        local_ep_idx = actor_ep['local_ep_idx']
        lerobot_ds   = actor_ep['lerobot_ds']
        # 使用 parquet 的 episode_index 加载视频（与动作数据对应），而非 episodes 列表索引
        # 否则 train/val 划分后 local_ep_idx 与 episode_index 不一致，会混用不同相机的视频
        actor_episode_entry = lerobot_ds.episodes[local_ep_idx]
        video_ep_idx = actor_episode_entry['episode_index']
        mano_beta = _extract_mano_beta_from_episode_entry(actor_episode_entry)

        # 使用全局统计量进行反归一化
        if global_stats is None:
            print(f"  ⚠️ 无全局统计量，跳过")
            continue
        stats = global_stats

        # 获取 intent episode 信息（用于保存意图参考数据）
        intent_ep = dataset.episodes[intent_ep_idx]
        intent_local_ep_idx = intent_ep['local_ep_idx']
        intent_lerobot_ds = intent_ep['lerobot_ds']
        intent_episode_entry = intent_lerobot_ds.episodes[intent_local_ep_idx]
        intent_video_ep_idx = intent_episode_entry['episode_index']
        intent_mano_beta = _extract_mano_beta_from_episode_entry(intent_episode_entry)

        # 加载 intent episode 完整数据并反归一化（用于意图参考视频）
        intent_gt_denorm = None
        intent_bg_frames = None
        intent_full_valid_mask = None
        try:
            intent_episode_data = intent_lerobot_ds[intent_local_ep_idx]
            intent_episode_length = int(intent_episode_data["demo_action"].shape[0])
            intent_full_valid_mask = intent_episode_data["valid_mask"].float()
            intent_episode_abs = denormalize_action(
                intent_episode_data["demo_action"].float(),
                stats,
            )
            intent_episode_abs = apply_dof_valid_mask(intent_episode_abs, intent_full_valid_mask)
            intent_gt_denorm = intent_episode_abs.numpy()
            intent_full_valid_mask = intent_full_valid_mask.numpy()

            # 加载意图 episode 视频帧
            intent_bg_frames = _load_video_frames(
                intent_lerobot_ds.dataset_path, intent_video_ep_idx,
                0, intent_episode_length,
            )
            # 对齐长度：视频帧数可能不等于动作帧数
            min_len = min(len(intent_gt_denorm), len(intent_bg_frames))
            intent_gt_denorm = intent_gt_denorm[:min_len]
            intent_bg_frames = intent_bg_frames[:min_len]
            intent_full_valid_mask = intent_full_valid_mask[:min_len]
        except Exception as e:
            print(f"  ⚠️ 意图 episode 数据加载失败: {e}，将跳过意图参考视频保存")

        # 加载数据集样本与完整 actor episode（rollout 需要整段原始观测）
        try:
            sample = dataset[raw_idx]
            actor_episode_data = lerobot_ds[local_ep_idx]
        except Exception as e:
            print(f"  ⚠️ 数据加载失败: {e}，跳过")
            continue

        # 获取 actor 起始帧索引
        actor_start_idx = sample.get('actor_start_idx', 0)
        if hasattr(actor_start_idx, 'item'):
            actor_start_idx = int(actor_start_idx.item())

        # 完整 rollout 区间：从 start_idx+1 持续到 actor episode 结束
        actor_episode_length = int(actor_episode_data["demo_action"].shape[0])
        action_start_idx = actor_start_idx + 1
        if action_start_idx >= actor_episode_length:
            print(
                f"  ⚠️ actor_start_idx={actor_start_idx} 已位于 episode 尾部 "
                f"(episode_length={actor_episode_length})，无未来动作可供 rollout，跳过"
            )
            continue

        actor_episode_valid_mask = actor_episode_data["valid_mask"].float()
        actor_episode_abs = denormalize_action(
            actor_episode_data["demo_action"].float(),
            stats,
        )
        actor_episode_abs = apply_dof_valid_mask(actor_episode_abs, actor_episode_valid_mask)
        actor_proprio_seq_norm = zscore_normalize_action(
            actor_episode_abs,
            actor_stats if actor_stats is not None else stats,
        )
        actor_proprio_seq_norm = apply_dof_valid_mask(actor_proprio_seq_norm, actor_episode_valid_mask)

        gt_length = actor_episode_length - action_start_idx
        actor_proprio_abs_seq = actor_episode_abs[actor_start_idx:-1]
        action_gt_denorm = actor_episode_abs[action_start_idx:]
        action_gt_valid_mask = actor_episode_valid_mask[action_start_idx:]
        action_gt_target = future_action_absolute_to_target(
            action_gt_denorm,
            actor_proprio_abs_seq,
            future_wrist_target_mode,
        )
        action_gt_norm = zscore_normalize_action(
            action_gt_target,
            target_stats if target_stats is not None else stats,
        )
        action_gt_norm = apply_dof_valid_mask(action_gt_norm, action_gt_valid_mask)
        print(
            f"  完整 rollout: 起始观测帧={actor_start_idx}, "
            f"动作起点={action_start_idx}, 剩余步数={gt_length}"
        )

        # 推理（使用动作块执行器）
        try:
            rollout_mode = chunk_mode if use_action_chunk else "simple"
            rollout_exec_horizon = exec_horizon if use_action_chunk else 1
            rollout_temporal_weight = temporal_weight if use_action_chunk else 0.0
            action_pred_norm = _infer_with_action_chunk(
                inference_model=inference_model,
                sample=sample,
                actor_proprio_seq_norm=actor_proprio_seq_norm,
                actor_vision_seq=actor_episode_data["demo_vision_features"],
                actor_start_idx=actor_start_idx,
                pred_horizon=pred_horizon,
                num_steps=gt_length,
                mode=rollout_mode,
                exec_horizon=rollout_exec_horizon,
                temporal_weight=rollout_temporal_weight,
                sparse_sample_rate=dataset.sparse_sample_rate,
                actor_static_valid_mask=collapse_valid_mask_to_static_hand_mask(action_gt_valid_mask),
            )
        except Exception as e:
            import traceback
            print(f"  ❌ 推理失败: {e}")
            traceback.print_exc()
            continue

        T = min(len(action_pred_norm), len(action_gt_norm))
        if T <= 0:
            print("  ⚠️ rollout 结果为空，跳过")
            continue
        if len(action_pred_norm) != len(action_gt_norm):
            print(
                f"  ⚠️ 预测长度 ({len(action_pred_norm)}) 与 GT 长度 ({len(action_gt_norm)}) 不一致，"
                f"将按最短长度 {T} 对齐"
            )
        action_pred_norm = action_pred_norm[:T]
        action_gt_norm = action_gt_norm[:T]
        action_gt_denorm = action_gt_denorm[:T]
        action_gt_valid_mask = action_gt_valid_mask[:T]
        actor_proprio_abs_seq = actor_proprio_abs_seq[:T]

        pred_valid_mask = action_gt_valid_mask.to(action_pred_norm.device)
        action_pred_norm = apply_dof_valid_mask(action_pred_norm, pred_valid_mask)

        # 反归一化；单手样本需要在反归一化后再次 mask，
        # 否则 0 会被还原成 mean pose，缺失手会重新出现。
        action_pred_target = denormalize_action(
            action_pred_norm,
            target_stats if target_stats is not None else stats,
        )
        action_pred_denorm = future_action_target_to_absolute(
            action_pred_target,
            actor_proprio_abs_seq,
            future_wrist_target_mode,
        )
        action_pred_denorm = apply_dof_valid_mask(action_pred_denorm, pred_valid_mask)
        action_gt_denorm = apply_dof_valid_mask(action_gt_denorm, action_gt_valid_mask)
        norm_mse = float(torch.mean((action_pred_norm - action_gt_norm.float()) ** 2))
        print(f"  归一化空间 MSE: {norm_mse:.6f}（训练 loss 同量纲）")

        # 加载真实视频帧序列 [T, H, W, 3]（使用 video_ep_idx 确保视频与动作来自同一相机）
        background_frames = _load_video_frames(
            lerobot_ds.dataset_path, video_ep_idx, action_start_idx, T
        )

        # 保存结果
        safe_task  = task_id.replace("/", "_").replace(" ", "_")
        sample_dir = out_dir / f"sample_{collected:03d}_{safe_task}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        def _safe_np_save(path, arr):
            try:
                np.save(path, arr)
            except OSError as e:
                if "written" in str(e) or "requested" in str(e) or getattr(e, "errno", None) == 28:
                    import shutil
                    free_gb = shutil.disk_usage(path.parent).free / (1024**3)
                    raise OSError(
                        f"写入失败，疑似磁盘空间不足。{path.name} 需约 {arr.nbytes/1024/1024:.1f} MB，"
                        f"当前目录剩余 {free_gb:.1f} GB。请清理磁盘或更换输出目录 (--output_dir)。"
                    ) from e
                raise

        _safe_np_save(sample_dir / "pred_denorm.npy",       action_pred_denorm.numpy())
        _safe_np_save(sample_dir / "gt_denorm.npy",         action_gt_denorm.numpy())
        if "intent_valid_mask" in sample:
            _safe_np_save(sample_dir / "intent_valid_mask.npy", sample["intent_valid_mask"].cpu().numpy())
        _safe_np_save(sample_dir / "action_gt_valid_mask.npy", action_gt_valid_mask.cpu().numpy())
        _safe_np_save(sample_dir / "background_frames.npy", background_frames)
        _safe_np_save(sample_dir / "background.npy",        background_frames[0])
        # 保存意图 episode 参考数据（用于可视化时拼接意图输入视频）
        if intent_gt_denorm is not None:
            _safe_np_save(sample_dir / "intent_gt_denorm.npy",       intent_gt_denorm)
            _safe_np_save(sample_dir / "intent_valid_mask_full.npy", intent_full_valid_mask)
        if intent_bg_frames is not None:
            _safe_np_save(sample_dir / "intent_background_frames.npy", intent_bg_frames)
        with open(sample_dir / "meta.json", "w") as f:
            meta_payload = {
                "task_id":         task_id,
                "norm_mse":        norm_mse,
                "combo_idx":       raw_idx,
                "intent_ep_idx":   intent_ep_idx,
                "actor_ep_idx":    actor_ep_idx,
                "pairing_mode":    pairing_mode,
                "same_episode_pair": bool(intent_ep_idx == actor_ep_idx),
                "actor_start_idx": actor_start_idx,
                "actor_start_mode": actor_start_mode,
                "action_start_idx": action_start_idx,
                "local_ep_idx":    local_ep_idx,
                "video_ep_idx":    video_ep_idx,
                "episode_id":      actor_episode_entry.get("episode_id"),
                "dataset_path":    str(lerobot_ds.dataset_path),
                "action_chunk":    use_action_chunk,
                "chunk_mode":      chunk_mode if use_action_chunk else None,
                "future_wrist_target_mode": future_wrist_target_mode,
                "rollout_to_episode_end": True,
                "rollout_num_steps": T,
                "actor_episode_length": actor_episode_length,
                "intent_dataset_path":   str(intent_lerobot_ds.dataset_path) if intent_lerobot_ds is not None else None,
                "intent_video_ep_idx":   intent_video_ep_idx,
                "intent_episode_length": int(intent_gt_denorm.shape[0]) if intent_gt_denorm is not None else None,
            }
            if mano_beta:
                meta_payload["mano_beta"] = mano_beta
            if intent_mano_beta:
                meta_payload["intent_mano_beta"] = intent_mano_beta
            json.dump(meta_payload, f, indent=2)

        print(f"  ✅ 已保存: {sample_dir}")
        collected += 1

    print(f"\n推理完成，共保存 {collected} 个样本到: {out_dir}")
    return out_dir


def _infer_with_action_chunk(
    inference_model: 'Stage2Inference',
    sample: dict,
    actor_proprio_seq_norm: torch.Tensor,
    actor_vision_seq: torch.Tensor,
    actor_start_idx: int,
    pred_horizon: int,
    num_steps: int,
    mode: str,
    exec_horizon: int,
    temporal_weight: float,
    sparse_sample_rate: int,
    *,
    actor_static_valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    使用 actor episode 的真实观测时间轴进行 rollout。
    
    Args:
        inference_model: Stage2Inference 实例
        sample: 数据集样本
        actor_proprio_seq_norm: 完整 actor episode 的执行端输入序列（actor stats 归一化）
        actor_vision_seq: 完整 actor episode 的稀疏视觉序列
        actor_start_idx: rollout 起始观测帧
        pred_horizon: 预测时间步数
        num_steps: 需要执行的总步数
        mode: 执行模式 ("simple" 或 "temporal_ensemble")
        exec_horizon: 执行窗口大小
        temporal_weight: 时间集成权重
        sparse_sample_rate: actor 稀疏视觉采样率
        
    Returns:
        action_pred: [num_steps, action_dim] 预测的动作序列（target-normalized 空间）
    """
    from infer.action_chunk_executor import ActionExecutorFactory
    
    device = inference_model.device
    
    # 准备意图演示数据（保持不变）
    intent_img = sample["intent_vision_features"].unsqueeze(0)
    intent_act = sample["intent_action"].unsqueeze(0).to(device)
    intent_mask = sample["intent_valid_mask"].unsqueeze(0).to(device)
    if actor_static_valid_mask is not None:
        actor_static_valid_mask = actor_static_valid_mask.unsqueeze(0).to(device)
    actor_total_frames = int(actor_proprio_seq_norm.shape[0])
    fallback_actor_image = sample["actor_vision_features"][0]
    
    # 创建动作执行器
    def policy_fn(obs_dict):
        """策略函数：输入当前观测，返回动作序列"""
        actor_img = obs_dict['actor_image']
        actor_prop = obs_dict['actor_proprio']
        
        # 添加 batch 维度
        actor_img = actor_img.unsqueeze(0) if actor_img.dim() == 3 else actor_img
        actor_prop = actor_prop.unsqueeze(0) if actor_prop.dim() == 1 else actor_prop
        
        # 运行推理
        with torch.no_grad():
            # 提取视觉特征
            intent_img_norm = _normalize_chw_uint8(intent_img, device)
            actor_img_norm = _normalize_chw_uint8(actor_img, device)
            intent_vision = inference_model._extract_intent_vision_features_chw(intent_img_norm)
            actor_vision = inference_model._extract_actor_vision_features_chw(actor_img_norm)
            
            # 准备 proprio
            if actor_prop.dim() == 2:
                actor_prop = actor_prop.unsqueeze(1)
            
            # 模型推理
            action_pred = inference_model.model.predict_action(
                demo_vision_features=intent_vision,
                demo_action=intent_act,
                actor_vision_features=actor_vision,
                actor_proprio=actor_prop,
                demo_valid_mask=intent_mask,
            )
            if actor_static_valid_mask is not None:
                action_pred = apply_dof_valid_mask(action_pred, actor_static_valid_mask)
        
        return action_pred[0]  # [pred_horizon, action_dim]
    
    executor = ActionExecutorFactory.create(
        policy_fn=policy_fn,
        pred_horizon=pred_horizon,
        exec_horizon=exec_horizon,
        mode=mode,
        temporal_weight=temporal_weight
    )
    
    # 逐步执行，收集动作
    actions = []
    
    for step in range(num_steps):
        # 当前观测对应原始 actor episode 的当前时间步。
        obs_frame_idx = min(actor_start_idx + step, actor_total_frames - 1)
        actor_proprio = actor_proprio_seq_norm[obs_frame_idx].to(device)
        if actor_vision_seq.shape[0] > 0:
            sparse_idx = min(
                obs_frame_idx // max(int(sparse_sample_rate), 1),
                actor_vision_seq.shape[0] - 1,
            )
            actor_image = actor_vision_seq[sparse_idx].to(device)
        else:
            actor_image = fallback_actor_image.to(device)

        obs = {
            'actor_image': actor_image,
            'actor_proprio': actor_proprio,
        }
        
        # 获取单步动作
        action = executor.get_action(obs)
        actions.append(action)
    
    # 转换为 tensor
    action_pred = torch.from_numpy(np.stack(actions)).float()
    return action_pred


def main():
    parser = argparse.ArgumentParser(description="Stage-2 推理")
    parser.add_argument("--config", type=str, default="configs/train/stage2_vitra_config.yaml",
                        help="配置文件路径")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="模型权重路径")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="输出目录")
    parser.add_argument("--device", type=str, default="cuda",
                        help="推理设备")
    parser.add_argument("--sample_idx", type=int, default=0,
                        help="数据集样本索引")
    parser.add_argument("--mock_data", action="store_true",
                        help="使用模拟数据测试（不需要数据集）")
    parser.add_argument("--no_amp", action="store_true",
                        help="禁用混合精度")
    
    # 动作块时间集成参数
    parser.add_argument("--use_temporal_ensemble", action="store_true",
                        help="使用时间集成策略（更平滑的动作输出）")
    parser.add_argument("--exec_horizon", type=int, default=8,
                        help="执行窗口大小（每隔多少步重新预测）")
    parser.add_argument("--temporal_weight", type=float, default=0.01,
                        help="时间集成权重衰减因子（越小越平滑，推荐0.01）")
    parser.add_argument("--num_steps", type=int, default=100,
                        help="时间集成演示的模拟步数")

    # processed_data 推理参数
    parser.add_argument("--processed_data", action="store_true",
                        help="在 processed_data LeRobot 验证集上运行推理（推荐）")
    parser.add_argument("--dataset_paths", nargs="+", default=None,
                        help="processed_data 各子集路径（默认使用内置列表）")
    parser.add_argument("--num_samples", type=int, default=10,
                        help="推理样本数")
    parser.add_argument("--sample_stride", type=int, default=1,
                        help="数据集遍历步长")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    parser.add_argument("--task_filter", nargs="+", default=None,
                        help="仅处理指定任务（支持子字符串匹配，如 H2O ARCTIC）")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"],
                        help="使用训练集或验证集 (默认: val)")
    parser.add_argument("--random_sample", action="store_true",
                        help="随机采样样本（默认按顺序遍历）")
    parser.add_argument("--pairing_mode", type=str, default="cross_episode",
                        choices=["cross_episode", "same_episode", "all"],
                        help="意图支路和执行支路的配对方式")

    args = parser.parse_args()
    
    # 初始化推理模型
    inference_model = Stage2Inference(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device,
        use_amp=not args.no_amp
    )
    
    # 运行推理
    if args.use_temporal_ensemble:
        # 时间集成策略
        run_inference_with_temporal_ensemble(
            inference_model,
            inference_model.config,
            exec_horizon=args.exec_horizon,
            temporal_weight=args.temporal_weight,
            num_steps=args.num_steps,
            output_dir=args.output_dir
        )
    elif args.processed_data:
        # processed_data LeRobot 数据集推理（推荐）
        dataset_paths = args.dataset_paths or _DEFAULT_DATASET_PATHS
        run_inference_processed_data(
            inference_model,
            inference_model.config,
            dataset_paths=dataset_paths,
            output_dir=args.output_dir or "outputs/infer_results",
            num_samples=args.num_samples,
            sample_stride=args.sample_stride,
            seed=args.seed,
            task_filter=args.task_filter,
            split=args.split,
            random_sample=args.random_sample,
            pairing_mode=args.pairing_mode,
        )
    elif args.mock_data:
        run_inference_with_mock_data(inference_model, args.output_dir)
    else:
        run_inference_with_dataset(
            inference_model,
            inference_model.config,
            args.sample_idx,
            args.output_dir
        )
    
    print(f"\n{'='*60}")
    print(f"推理完成!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
