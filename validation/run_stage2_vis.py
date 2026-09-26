#!/usr/bin/env python
# coding=utf-8
"""
Stage-2 AR可视化验证脚本

功能：
- 加载训练好的Stage-2模型
- 运行两种验证测试：
  1. Motion Completion: 同一Episode的动作补全
  2. Cross-Episode Control: 交叉意图驱动
- 使用PyRender生成AR叠加视频

PRD规范：
- Ghost A (意图): 红色半透明 (Alpha=0.4)
- Prediction (预测): 蓝色/橙色高亮 (Alpha=0.8)
- 输出: .mp4格式视频, 30fps
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import numpy as np
import torch
import yaml
from tqdm import tqdm
import cv2

# 设置PyRender后端
os.environ['PYOPENGL_PLATFORM'] = 'egl'

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from validation.adapter import (
    D162Adapter,
    d324_to_mano_params,
    get_hands_data_from_d324,
    prepare_hands_data_for_render
)
from validation.mano_vis import (
    mano_forward,
    hand_2d_render,
    hand_plot
)


class Stage2Visualizer:
    """Stage-2模型可视化验证器"""
    
    # 渲染配色方案
    COLORS = {
        'intent': {  # Ghost A - 红色半透明
            'right': (1.0, 0.3, 0.3),  # 红色
            'left': (1.0, 0.5, 0.3)    # 橙红色
        },
        'prediction': {  # Prediction - 蓝色/橙色
            'right': (0.3, 0.5, 1.0),  # 蓝色
            'left': (1.0, 0.6, 0.2)    # 橙色
        },
        'ground_truth': {  # Ground Truth - 绿色
            'right': (0.3, 0.8, 0.3),
            'left': (0.5, 0.8, 0.3)
        }
    }
    
    def __init__(
        self,
        config_path: str,
        checkpoint_path: str,
        device: str = 'cuda',
        mano_assets_root: str = 'beingvla/models/motion/mano'
    ):
        """
        初始化可视化器
        
        Args:
            config_path: 模型配置文件路径
            checkpoint_path: 模型权重路径
            device: 推理设备
            mano_assets_root: MANO模型资产路径
        """
        self.device = device
        self.mano_assets_root = mano_assets_root
        
        # 加载配置
        self.config = self._load_config(config_path)
        
        # 读取 DINOv3 LoRA 配置，保持与训练一致
        finetune_cfg = self.config.get('training', {}).get('finetune_dinov3', {})
        self.finetune_intent_dino = bool(finetune_cfg.get('finetune_intent', False))
        self.finetune_actor_dino = bool(finetune_cfg.get('finetune_actor', False))
        self.dino_lora_r = int(finetune_cfg.get('lora_r', 8))
        self.dino_lora_alpha = int(finetune_cfg.get('lora_alpha', 16))
        self.dino_lora_dropout = float(finetune_cfg.get('lora_dropout', 0.0))

        # 加载模型
        self.model = self._load_model(checkpoint_path)
        self.intent_vision_token_mode = self.model.intent_branch.vision_token_mode
        
        # 加载视觉编码器（意图/执行分支与训练一致）
        self.intent_vision_encoder, self.actor_vision_encoder = self._load_vision_encoders()
        self.vision_encoder = self.intent_vision_encoder
        self._load_vision_lora(checkpoint_path)
        
        print(f"\n✅ Stage2Visualizer初始化完成")
        print(f"   设备: {device}")
        print(f"   模型配置: {config_path}")
        print(f"   权重: {checkpoint_path}")
        print(f"   意图视觉token模式: {self.intent_vision_token_mode}")
        print(f"   意图融合方式: {self.model.intent_branch.fusion_type}")
    
    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def _load_model(self, checkpoint_path: str):
        """加载模型"""
        from models.dexterous_mapping_runner import DexterousMappingRunner
        
        model_config = self.config.get('model', {})
        common_config = self.config.get('common', {})
        
        model = DexterousMappingRunner(
            action_dim=common_config.get('action_dim', 324),
            pred_horizon=common_config.get('pred_horizon', 50),
            config=model_config,
            vision_dim=model_config.get('vision_dim', 768),
            intent_cond_len=model_config.get('intent_cond_len', 32),
            vision_cond_len=model_config.get('vision_cond_len', 196),
            proprio_dim=model_config.get('proprio_dim', 324),
            dtype=torch.float32,
        ).to(self.device)
        
        # 加载权重
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            state_dict = checkpoint
            if 'model_state_dict' in state_dict:
                state_dict = state_dict['model_state_dict']
            elif 'model' in state_dict:
                state_dict = state_dict['model']
            elif 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            
            # 过滤不匹配的键
            model_state = model.state_dict()
            filtered_state = {k: v for k, v in state_dict.items() 
                            if k in model_state and v.shape == model_state[k].shape}
            
            model.load_state_dict(filtered_state, strict=False)
            if 'ema_state_dict' in checkpoint:
                ema_state = checkpoint['ema_state_dict']
                model.diffusion_policy.load_state_dict(ema_state, strict=True)
                print("   ✅ 已加载 EMA diffusion_policy")
            print(f"✅ 加载权重: {checkpoint_path}")
            print(f"   匹配的键: {len(filtered_state)}/{len(model_state)}")
        else:
            print(f"⚠️ 权重文件不存在: {checkpoint_path}")
        
        model.eval()
        return model
    
    def _build_vision_encoder(self):
        """构建单个 DINOv3 视觉编码器实例。"""
        try:
            from models.multimodal_encoder.dinov3_encoder import DINOv3VisionEncoder

            vision_encoder = DINOv3VisionEncoder(
                model_name="dinov3_vitb16",
                pretrained_path=self.config.get('dinov3_weights'),
                freeze=True,
            )
            vision_encoder = vision_encoder.to(self.device)
            return vision_encoder
        except Exception as e:
            print(f"⚠️ 无法加载DINOv3: {e}")
            return None

    def _load_vision_encoders(self):
        """加载与训练配置一致的意图/执行视觉编码器，并恢复 LoRA。"""
        intent_encoder = self._build_vision_encoder()
        separate_actor_encoder = self.finetune_intent_dino or self.finetune_actor_dino
        actor_encoder = self._build_vision_encoder() if separate_actor_encoder else intent_encoder

        if intent_encoder is None:
            return None, None
        if self.finetune_intent_dino:
            intent_encoder.apply_lora(
                r=self.dino_lora_r,
                lora_alpha=self.dino_lora_alpha,
                lora_dropout=self.dino_lora_dropout,
            )
        if self.finetune_actor_dino and actor_encoder is not None:
            actor_encoder.apply_lora(
                r=self.dino_lora_r,
                lora_alpha=self.dino_lora_alpha,
                lora_dropout=self.dino_lora_dropout,
            )

        intent_encoder.eval()
        actor_encoder.eval()
        print("✅ 加载DINOv3 ViT-B/16视觉编码器")
        return intent_encoder, actor_encoder

    def _load_vision_lora(self, checkpoint_path: str) -> None:
        """恢复意图/执行分支的 DINOv3 LoRA 权重。"""
        if not os.path.exists(checkpoint_path):
            return

        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if self.finetune_intent_dino and 'intent_dinov3_lora_state_dict' in checkpoint:
            self.intent_vision_encoder.load_lora_state_dict(checkpoint['intent_dinov3_lora_state_dict'])
            print("   ✅ 已恢复意图分支 DINOv3 LoRA")
        if self.finetune_actor_dino and 'actor_dinov3_lora_state_dict' in checkpoint:
            self.actor_vision_encoder.load_lora_state_dict(checkpoint['actor_dinov3_lora_state_dict'])
            print("   ✅ 已恢复执行分支 DINOv3 LoRA")
    
    @torch.no_grad()
    def extract_vision_features(self, images: torch.Tensor, mode: str = 'cls', encoder=None) -> torch.Tensor:
        """
        提取视觉特征
        
        Args:
            images: [B, H, W, 3] 或 [B, T, H, W, 3] 图像张量 (值范围0-1)
            mode: 'cls' 返回 CLS token, 'patches' 返回 patch tokens
        Returns:
            features: [B, D] / [B, T, D]（cls）
                   或 [B, N, D] / [B, T, N, D]（patches）
        """
        encoder = encoder or self.intent_vision_encoder
        if encoder is None:
            raise RuntimeError("视觉编码器未加载")
        
        # 调整维度顺序: [B, H, W, 3] -> [B, 3, H, W]
        if images.dim() == 4:
            images = images.permute(0, 3, 1, 2)
            batch_mode = False
        elif images.dim() == 5:
            B, T = images.shape[:2]
            images = images.reshape(B * T, *images.shape[2:])
            images = images.permute(0, 3, 1, 2)
            batch_mode = True
        else:
            raise ValueError(f"Unexpected image shape: {images.shape}")
        
        # DINOv2标准化
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(images.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(images.device)
        images = (images - mean) / std
        
        # 提取特征
        if mode == 'cls':
            features = encoder.forward_cls(images.to(self.device))
        else:
            features = encoder.forward_patches(images.to(self.device))
        
        # 恢复时间维度
        if batch_mode:
            if mode == 'cls':
                features = features.reshape(B, T, -1)
            else:
                features = features.reshape(B, T, *features.shape[1:])
        
        return features

    @staticmethod
    def _swap_vitra_hand_mask_to_model_order(
        hand_mask: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """旧版 VITRA 数据集 hand mask 顺序是 [left, right]，模型内部统一为 [right, left]。"""
        if hand_mask is None or hand_mask.shape[-1] != 2:
            return hand_mask
        return torch.stack([hand_mask[..., 1], hand_mask[..., 0]], dim=-1)
    
    @torch.no_grad()
    def predict(
        self,
        intent_images: torch.Tensor,
        intent_actions: torch.Tensor,
        actor_image: torch.Tensor,
        actor_proprio: torch.Tensor,
        intent_valid_mask: Optional[torch.Tensor] = None,
        actor_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        运行模型推理
        
        Args:
            intent_images: [B, T_sparse, H, W, 3] 意图演示的稀疏图像
            intent_actions: [B, T_action, action_dim] 意图演示的动作
            actor_image: [B, H, W, 3] 执行主体的当前图像
            actor_proprio: [B, proprio_dim] 执行主体的本体状态
            intent_valid_mask: [B, T_action, 2] 意图演示的有效性掩码（旧 VITRA 顺序 [left, right]）
            actor_valid_mask: [B, 2] 或 [B, T, 2] 执行主体有效性掩码（旧 VITRA 顺序 [left, right]）
        Returns:
            action_pred: [B, H, action_dim] 预测的动作序列
        """
        intent_valid_mask = self._swap_vitra_hand_mask_to_model_order(intent_valid_mask)
        actor_valid_mask = self._swap_vitra_hand_mask_to_model_order(actor_valid_mask)

        # 提取视觉特征
        intent_mode = 'cls' if self.intent_vision_token_mode == 'cls' else 'patches'
        intent_vision_features = self.extract_vision_features(
            intent_images,
            mode=intent_mode,
            encoder=self.intent_vision_encoder,
        )
        actor_vision_features = self.extract_vision_features(
            actor_image,
            mode='patches',
            encoder=self.actor_vision_encoder,
        )
        
        # 添加时间维度
        if actor_proprio.dim() == 2:
            actor_proprio = actor_proprio.unsqueeze(1)  # [B, 1, proprio_dim]
        
        # 运行推理
        action_pred = self.model.predict_action(
            demo_vision_features=intent_vision_features,
            demo_action=intent_actions,
            actor_vision_features=actor_vision_features,
            actor_proprio=actor_proprio,
            demo_valid_mask=intent_valid_mask
        )

        if actor_valid_mask is not None:
            if actor_valid_mask.dim() == 2:
                actor_valid_mask = actor_valid_mask.unsqueeze(1)
            action_pred = self.model._mask_inactive_predicted_hands(action_pred, actor_valid_mask)
        
        return action_pred
    
    def render_ar_video(
        self,
        action_pred: torch.Tensor,
        background_frames: np.ndarray,
        camera_intrinsic: np.ndarray,
        output_path: str,
        action_gt: Optional[torch.Tensor] = None,
        intent_action: Optional[torch.Tensor] = None,
        fps: int = 30,
        blend_alpha: float = 0.8,
        render_mode: str = 'pyrender'  # 'pyrender' or 'mesh'
    ):
        """
        渲染AR叠加视频
        
        Args:
            action_pred: [T, 324] 预测的动作序列 (D324格式，双手)
            background_frames: [T, H, W, 3] 背景视频帧
            camera_intrinsic: [3, 3] 相机内参矩阵
            output_path: 输出视频路径
            action_gt: [T, 324] 真实动作（可选，用于对比）
            intent_action: [T, 324] 意图动作（可选，用于显示Ghost Hand）
            fps: 帧率
            blend_alpha: 混合透明度
            render_mode: 渲染模式 ('pyrender' 或 'mesh')
        """
        print(f"\n开始渲染AR视频...")
        print(f"   输出路径: {output_path}")
        print(f"   帧数: {len(background_frames)}")
        print(f"   渲染模式: {render_mode}")
        
        # 确保张量在CPU上
        if isinstance(action_pred, torch.Tensor):
            action_pred = action_pred.cpu()
        
        # 准备预测的手部数据
        pred_hands_data = get_hands_data_from_d324(
            action_pred.unsqueeze(0) if action_pred.dim() == 2 else action_pred,
            sides=['right', 'left'],
            mano_assets_root=self.mano_assets_root
        )
        
        # 转换相机内参为张量
        camera_intrinsic_tensor = torch.from_numpy(camera_intrinsic).float()
        
        # 选择渲染方法
        if render_mode == 'pyrender':
            self._render_pyrender(
                pred_hands_data, background_frames, camera_intrinsic_tensor,
                output_path, fps, blend_alpha, self.COLORS['prediction']
            )
        else:
            self._render_mesh(
                pred_hands_data, background_frames, camera_intrinsic_tensor,
                output_path, fps
            )
        
        print(f"✅ AR视频渲染完成: {output_path}")
    
    def _render_pyrender(
        self,
        hands_data: Dict,
        background_frames: np.ndarray,
        camera_intrinsic: torch.Tensor,
        output_path: str,
        fps: int,
        blend_alpha: float,
        mesh_colors: Dict
    ):
        """使用PyRender渲染"""
        hand_2d_render(
            hands_data=hands_data,
            camera_intrinsic=camera_intrinsic,
            output_path=output_path,
            raw_frames=background_frames,
            fps=fps,
            mesh_colors=mesh_colors,
            blend_alpha=blend_alpha
        )
    
    def _render_mesh(
        self,
        hands_data: Dict,
        background_frames: np.ndarray,
        camera_intrinsic: torch.Tensor,
        output_path: str,
        fps: int
    ):
        """使用简单网格渲染"""
        hand_plot(
            hands_data=hands_data,
            camera_intrinsic=camera_intrinsic,
            output_path=output_path,
            raw_frames=background_frames,
            fps=fps,
            render_mode='mesh'
        )


def run_motion_completion_test(
    visualizer: Stage2Visualizer,
    dataset,
    sample_idx: int,
    output_dir: str,
    num_context_frames: int = 30
):
    """
    测试一：动作补全 (Motion Completion)
    
    场景：同一个Episode
    输入：
    - Intent: 该Episode的完整意图特征
    - Condition: 该Episode的前30帧
    预期：预测的"蓝手"应与视频中真实的"人手"高度重合
    
    Args:
        visualizer: Stage2Visualizer实例
        dataset: VITRA数据集
        sample_idx: 样本索引
        output_dir: 输出目录
        num_context_frames: 上下文帧数
    """
    print(f"\n{'='*60}")
    print(f"测试一：动作补全 (Motion Completion)")
    print(f"{'='*60}")
    
    # 获取样本
    sample = dataset[sample_idx]
    
    # 准备输入数据
    intent_images = torch.from_numpy(sample['intent_demo']['image_list']).float() / 255.0
    intent_actions = torch.from_numpy(sample['intent_demo']['action_list']).float()
    intent_mask = torch.from_numpy(sample['intent_demo']['action_mask'])
    
    actor_image = torch.from_numpy(sample['actor_demo']['image']).float() / 255.0
    actor_proprio = torch.from_numpy(sample['actor_demo']['current_state']).float()
    actor_mask = torch.from_numpy(sample['actor_demo']['current_state_mask']).float()
    
    action_gt = torch.from_numpy(sample['action_gt']).float()
    
    # 添加batch维度
    intent_images = intent_images.unsqueeze(0).to(visualizer.device)
    intent_actions = intent_actions.unsqueeze(0).to(visualizer.device)
    intent_mask = intent_mask.unsqueeze(0).to(visualizer.device)
    actor_image = actor_image.unsqueeze(0).to(visualizer.device)
    actor_proprio = actor_proprio.unsqueeze(0).to(visualizer.device)
    actor_mask = actor_mask.unsqueeze(0).to(visualizer.device)
    
    print(f"Intent images shape: {intent_images.shape}")
    print(f"Intent actions shape: {intent_actions.shape}")
    print(f"Actor image shape: {actor_image.shape}")
    print(f"Actor proprio shape: {actor_proprio.shape}")
    print(f"Action GT shape: {action_gt.shape}")
    
    # 运行推理
    print("\n运行模型推理...")
    action_pred = visualizer.predict(
        intent_images=intent_images,
        intent_actions=intent_actions,
        actor_image=actor_image,
        actor_proprio=actor_proprio,
        intent_valid_mask=intent_mask,
        actor_valid_mask=actor_mask,
    )
    
    print(f"预测动作 shape: {action_pred.shape}")
    
    # 准备背景帧（从intent图像中获取或生成）
    background_frames = (intent_images[0].cpu().numpy() * 255).astype(np.uint8)
    
    # 获取相机内参
    if 'intrinsics' in sample:
        camera_intrinsic = sample['intrinsics']
    else:
        # 默认相机内参
        h, w = background_frames.shape[1:3]
        fx = fy = max(h, w)
        cx, cy = w / 2, h / 2
        camera_intrinsic = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)
    
    # 渲染视频
    output_path = os.path.join(output_dir, f"motion_completion_{sample_idx}.mp4")
    visualizer.render_ar_video(
        action_pred=action_pred[0].cpu(),
        background_frames=background_frames,
        camera_intrinsic=camera_intrinsic,
        output_path=output_path,
        action_gt=action_gt,
        fps=15
    )
    
    # 计算MPJPE (如果有GT)
    if action_gt is not None:
        pred_np = action_pred[0].cpu().numpy()
        gt_np = action_gt.numpy()
        
        # 对齐长度
        min_len = min(len(pred_np), len(gt_np))
        pred_np = pred_np[:min_len]
        gt_np = gt_np[:min_len]
        
        # 提取关节位置 (D162格式中的 wrist-relative joints 部分: 99-162)
        pred_joints = pred_np[:, 99:162].reshape(-1, 21, 3)  # 右手
        gt_joints = gt_np[:, 99:162].reshape(-1, 21, 3)
        
        mpjpe = np.mean(np.sqrt(np.sum((pred_joints - gt_joints) ** 2, axis=-1)))
        print(f"\n📊 MPJPE (右手): {mpjpe:.4f} m")
        
        # 左手
        pred_joints_left = pred_np[:, 162+99:162+162].reshape(-1, 21, 3)
        gt_joints_left = gt_np[:, 162+99:162+162].reshape(-1, 21, 3)
        mpjpe_left = np.mean(np.sqrt(np.sum((pred_joints_left - gt_joints_left) ** 2, axis=-1)))
        print(f"📊 MPJPE (左手): {mpjpe_left:.4f} m")
    
    return output_path


def run_cross_episode_test(
    visualizer: Stage2Visualizer,
    dataset,
    intent_idx: int,
    actor_idx: int,
    output_dir: str
):
    """
    测试二：交叉意图驱动 (Cross-Episode Control)
    
    场景：选定任务
    - 演示A: 标准的任务动作 (Intent)
    - 演示B: 另一个演示的初始状态 (Actor)
    
    操作：
    - 固定Condition为演示B的初始状态
    - 注入Intent来自演示A
    
    预期：
    - 视频背景是演示B
    - AR渲染的"蓝手"从演示B的初始位置出发
    - 但执行了演示A的动作轨迹
    
    Args:
        visualizer: Stage2Visualizer实例
        dataset: VITRA数据集
        intent_idx: Intent演示的索引
        actor_idx: Actor演示的索引
        output_dir: 输出目录
    """
    print(f"\n{'='*60}")
    print(f"测试二：交叉意图驱动 (Cross-Episode Control)")
    print(f"{'='*60}")
    print(f"Intent来源: 样本 {intent_idx}")
    print(f"Actor来源: 样本 {actor_idx}")
    
    # 获取样本
    intent_sample = dataset[intent_idx]
    actor_sample = dataset[actor_idx]
    
    # 准备输入数据
    # Intent来自样本A
    intent_images = torch.from_numpy(intent_sample['intent_demo']['image_list']).float() / 255.0
    intent_actions = torch.from_numpy(intent_sample['intent_demo']['action_list']).float()
    intent_mask = torch.from_numpy(intent_sample['intent_demo']['action_mask'])
    
    # Actor来自样本B
    actor_image = torch.from_numpy(actor_sample['actor_demo']['image']).float() / 255.0
    actor_proprio = torch.from_numpy(actor_sample['actor_demo']['current_state']).float()
    actor_mask = torch.from_numpy(actor_sample['actor_demo']['current_state_mask']).float()
    
    # 添加batch维度
    intent_images = intent_images.unsqueeze(0).to(visualizer.device)
    intent_actions = intent_actions.unsqueeze(0).to(visualizer.device)
    intent_mask = intent_mask.unsqueeze(0).to(visualizer.device)
    actor_image = actor_image.unsqueeze(0).to(visualizer.device)
    actor_proprio = actor_proprio.unsqueeze(0).to(visualizer.device)
    actor_mask = actor_mask.unsqueeze(0).to(visualizer.device)
    
    print(f"\nIntent (来自样本{intent_idx}):")
    print(f"  - 图像 shape: {intent_images.shape}")
    print(f"  - 动作 shape: {intent_actions.shape}")
    print(f"  - 指令: {intent_sample['instruction'][:50]}...")
    
    print(f"\nActor (来自样本{actor_idx}):")
    print(f"  - 图像 shape: {actor_image.shape}")
    print(f"  - 本体状态 shape: {actor_proprio.shape}")
    print(f"  - 指令: {actor_sample['instruction'][:50]}...")
    
    # 运行推理
    print("\n运行模型推理...")
    action_pred = visualizer.predict(
        intent_images=intent_images,
        intent_actions=intent_actions,
        actor_image=actor_image,
        actor_proprio=actor_proprio,
        intent_valid_mask=intent_mask,
        actor_valid_mask=actor_mask,
    )
    
    print(f"预测动作 shape: {action_pred.shape}")
    
    # 准备背景帧（使用Actor的图像扩展为视频长度）
    actor_frame = (actor_image[0].cpu().numpy() * 255).astype(np.uint8)
    num_frames = action_pred.shape[1]
    background_frames = np.stack([actor_frame] * num_frames, axis=0)
    
    # 获取相机内参
    if 'intrinsics' in actor_sample:
        camera_intrinsic = actor_sample['intrinsics']
    else:
        h, w = actor_frame.shape[:2]
        fx = fy = max(h, w)
        cx, cy = w / 2, h / 2
        camera_intrinsic = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)
    
    # 渲染视频
    output_path = os.path.join(output_dir, f"cross_episode_{intent_idx}_to_{actor_idx}.mp4")
    visualizer.render_ar_video(
        action_pred=action_pred[0].cpu(),
        background_frames=background_frames,
        camera_intrinsic=camera_intrinsic,
        output_path=output_path,
        fps=15
    )
    
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Stage-2 AR可视化验证")
    parser.add_argument("--config", type=str, default="configs/train/stage2_vitra_config.yaml",
                        help="模型配置文件路径")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="模型权重路径")
    parser.add_argument("--output_dir", type=str, default="outputs/stage2_vis",
                        help="输出目录")
    parser.add_argument("--device", type=str, default="cuda",
                        help="推理设备")
    parser.add_argument("--test", type=str, default="all",
                        choices=["motion_completion", "cross_episode", "all"],
                        help="测试类型")
    parser.add_argument("--sample_idx", type=int, default=0,
                        help="样本索引（用于motion_completion测试）")
    parser.add_argument("--intent_idx", type=int, default=0,
                        help="Intent样本索引（用于cross_episode测试）")
    parser.add_argument("--actor_idx", type=int, default=1,
                        help="Actor样本索引（用于cross_episode测试）")
    parser.add_argument("--render_mode", type=str, default="mesh",
                        choices=["pyrender", "mesh"],
                        help="渲染模式")
    
    # 数据集参数
    parser.add_argument("--video_root", type=str, 
                        default="/data/vitra/videos",
                        help="VITRA视频根目录")
    parser.add_argument("--annotation_file", type=str,
                        default="/data/vitra/annotations.json",
                        help="VITRA标注文件")
    parser.add_argument("--label_folder", type=str,
                        default="/data/vitra/labels",
                        help="VITRA标签文件夹")
    parser.add_argument("--split_file", type=str, default=None,
                        help="数据划分文件")
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Stage-2 AR可视化验证")
    print(f"{'='*60}")
    
    # 初始化可视化器
    visualizer = Stage2Visualizer(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device
    )
    
    # 加载数据集
    print("\n加载验证数据集...")
    try:
        from dataset.vitra_dataset import VitraStage2Dataset
        
        dataset = VitraStage2Dataset(
            video_root=args.video_root,
            annotation_file=args.annotation_file,
            label_folder=args.label_folder,
            split_file=args.split_file,
            is_train=False,  # 使用验证集
            augmentation=False
        )
        print(f"✅ 数据集加载完成，样本数: {len(dataset)}")
    except Exception as e:
        print(f"⚠️ 无法加载VITRA数据集: {e}")
        print("使用模拟数据进行测试...")
        dataset = None
    
    # 运行测试
    if dataset is not None:
        if args.test in ["motion_completion", "all"]:
            output_path = run_motion_completion_test(
                visualizer, dataset, args.sample_idx, args.output_dir
            )
            print(f"\n✅ Motion Completion视频: {output_path}")
        
        if args.test in ["cross_episode", "all"]:
            output_path = run_cross_episode_test(
                visualizer, dataset, args.intent_idx, args.actor_idx, args.output_dir
            )
            print(f"\n✅ Cross-Episode视频: {output_path}")
    else:
        print("\n使用模拟数据测试渲染流水线...")
        test_with_mock_data(visualizer, args.output_dir, args.render_mode)
    
    print(f"\n{'='*60}")
    print(f"可视化验证完成")
    print(f"输出目录: {args.output_dir}")
    print(f"{'='*60}")


def test_with_mock_data(visualizer: Stage2Visualizer, output_dir: str, render_mode: str = 'mesh'):
    """使用模拟数据测试渲染流水线"""
    print("\n生成模拟数据...")
    
    # 生成模拟动作序列 (50帧, D324格式)
    T = 50
    action_dim = 324
    
    # 生成平滑的模拟动作（正弦波动）
    t = np.linspace(0, 2 * np.pi, T)
    action_pred = np.zeros((T, action_dim))
    
    # 为每个维度添加随机正弦波动
    for i in range(action_dim):
        freq = np.random.uniform(0.5, 2.0)
        phase = np.random.uniform(0, 2 * np.pi)
        amp = np.random.uniform(0.1, 0.5)
        action_pred[:, i] = amp * np.sin(freq * t + phase)
    
    # 添加平移（使手在合理位置）
    # 右手平移
    action_pred[:, 96:99] = np.array([0.0, 0.0, 0.5])  # absolute wrist position
    # 左手平移
    action_pred[:, 162+96:162+99] = np.array([0.0, 0.0, 0.5])
    
    action_pred = torch.from_numpy(action_pred).float()
    
    # 生成模拟背景帧 (灰色背景)
    H, W = 224, 224
    background_frames = np.ones((T, H, W, 3), dtype=np.uint8) * 128
    
    # 默认相机内参
    fx = fy = 500.0
    cx, cy = W / 2, H / 2
    camera_intrinsic = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float32)
    
    # 渲染视频
    output_path = os.path.join(output_dir, "mock_test.mp4")
    
    print(f"渲染模拟数据...")
    print(f"   动作形状: {action_pred.shape}")
    print(f"   背景帧形状: {background_frames.shape}")
    
    try:
        visualizer.render_ar_video(
            action_pred=action_pred,
            background_frames=background_frames,
            camera_intrinsic=camera_intrinsic,
            output_path=output_path,
            fps=15,
            render_mode=render_mode
        )
        print(f"\n✅ 模拟数据测试视频: {output_path}")
    except Exception as e:
        print(f"❌ 渲染失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
