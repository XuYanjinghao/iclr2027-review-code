"""
DexterousMapping主模型Runner

功能：整合意图支路、执行主体条件编码、DiT扩散模型

PRD规范：
- Stage-1: 意图支路MAE训练
- Stage-2: 整体模型预训练（人手数据交叉组合）
- Stage-3: 灵巧手微调

核心接口：
- compute_loss_stage1: MAE自监督训练损失
- compute_loss_stage2: 整体模型预训练损失
- compute_loss_stage3: 灵巧手微调损失
- predict_action: 推理预测动作
"""

import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.hub_mixin import CompatiblePyTorchModelHubMixin
from models.intent_branch import IntentBranch, QueryPooling
from models.actor_condition import ActorCondition
from models.rdt.model import DexDiT


RIGHT_WRIST_ROT_SLICE = slice(90, 96)
RIGHT_WRIST_POS_SLICE = slice(96, 99)
LEFT_WRIST_ROT_SLICE = slice(252, 258)
LEFT_WRIST_POS_SLICE = slice(258, 261)


def _expand_action_valid_mask(
    valid_mask: Optional[torch.Tensor],
    target_dim: int,
) -> Optional[torch.Tensor]:
    """将逐帧/逐手/逐DoF mask 统一扩展为逐 DoF mask。"""
    if valid_mask is None:
        return None

    mask = valid_mask.float()
    if mask.dim() == 2:
        return mask.unsqueeze(-1).expand(*mask.shape, target_dim)
    if mask.dim() == 3:
        if mask.shape[-1] == target_dim:
            return mask
        if mask.shape[-1] == 2 and target_dim % 2 == 0:
            half_dim = target_dim // 2
            return torch.cat([
                mask[..., 0:1].expand(*mask.shape[:-1], half_dim),
                mask[..., 1:2].expand(*mask.shape[:-1], half_dim),
            ], dim=-1)
        if mask.shape[-1] == 1:
            return mask.expand(*mask.shape[:-1], target_dim)

    raise ValueError(
        f"无法将 valid_mask.shape={tuple(mask.shape)} 扩展到目标维度 {target_dim}"
    )


def _masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    squared_error = (pred.float() - target.float()) ** 2
    if mask is None:
        return squared_error.mean()

    mask_f = mask.float()
    return (squared_error * mask_f).sum() / mask_f.sum().clamp_min(1e-8)


def compute_stage2_velocity_loss_metrics(
    pred_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    x_0: Optional[torch.Tensor] = None,
    action_gt_valid_mask: Optional[torch.Tensor] = None,
    wrist_pos_lambda: float = 0.0,
    wrist_rot_lambda: float = 0.0,
    wrist_smooth_lambda: float = 0.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """计算 Stage-2 总损失及分项指标。

    总损失形式:
        L_total = L_orig
                + lambda_p * L_wrist-pos
                + lambda_r * L_wrist-rot
                + lambda_s * L_wrist-smooth

    其中 L_orig 保持当前 Flow Matching velocity MSE 完全不变。
    """
    pred_velocity = pred_velocity.float()
    target_velocity = target_velocity.float()
    squared_error = (pred_velocity - target_velocity) ** 2

    if action_gt_valid_mask is not None:
        if action_gt_valid_mask.dim() == 2:
            mask = action_gt_valid_mask.unsqueeze(-1).float()
        else:
            mask = action_gt_valid_mask.float()
        masked_error = squared_error * mask
        if mask.dim() == 3:
            denom = mask.sum().clamp_min(1e-8)
        else:
            denom = (mask.sum() * pred_velocity.shape[-1]).clamp_min(1e-8)
        orig_loss = masked_error.sum() / denom
    else:
        orig_loss = F.mse_loss(pred_velocity, target_velocity)

    expanded_mask = _expand_action_valid_mask(action_gt_valid_mask, pred_velocity.shape[-1])

    if x_0 is None:
        pred_action = pred_velocity
        target_action = target_velocity
    else:
        pred_action = x_0.float() + pred_velocity
        target_action = x_0.float() + target_velocity

    pred_wrist_pos = torch.cat([
        pred_action[..., RIGHT_WRIST_POS_SLICE],
        pred_action[..., LEFT_WRIST_POS_SLICE],
    ], dim=-1)
    target_wrist_pos = torch.cat([
        target_action[..., RIGHT_WRIST_POS_SLICE],
        target_action[..., LEFT_WRIST_POS_SLICE],
    ], dim=-1)

    pred_wrist_rot = torch.cat([
        pred_action[..., RIGHT_WRIST_ROT_SLICE],
        pred_action[..., LEFT_WRIST_ROT_SLICE],
    ], dim=-1)
    target_wrist_rot = torch.cat([
        target_action[..., RIGHT_WRIST_ROT_SLICE],
        target_action[..., LEFT_WRIST_ROT_SLICE],
    ], dim=-1)

    wrist_pos_mask = None
    wrist_rot_mask = None
    if expanded_mask is not None:
        wrist_pos_mask = torch.cat([
            expanded_mask[..., RIGHT_WRIST_POS_SLICE],
            expanded_mask[..., LEFT_WRIST_POS_SLICE],
        ], dim=-1)
        wrist_rot_mask = torch.cat([
            expanded_mask[..., RIGHT_WRIST_ROT_SLICE],
            expanded_mask[..., LEFT_WRIST_ROT_SLICE],
        ], dim=-1)

    wrist_pos_loss = _masked_mse_loss(pred_wrist_pos, target_wrist_pos, wrist_pos_mask)
    wrist_rot_loss = _masked_mse_loss(pred_wrist_rot, target_wrist_rot, wrist_rot_mask)

    if pred_wrist_pos.shape[1] > 1:
        pred_wrist_speed = pred_wrist_pos[:, 1:] - pred_wrist_pos[:, :-1]
        target_wrist_speed = target_wrist_pos[:, 1:] - target_wrist_pos[:, :-1]
        wrist_smooth_mask = None
        if wrist_pos_mask is not None:
            wrist_smooth_mask = wrist_pos_mask[:, 1:] * wrist_pos_mask[:, :-1]
        wrist_smooth_loss = _masked_mse_loss(
            pred_wrist_speed,
            target_wrist_speed,
            wrist_smooth_mask,
        )
    else:
        wrist_smooth_loss = pred_velocity.new_zeros(())

    wrist_pos_weighted_loss = wrist_pos_loss * float(wrist_pos_lambda)
    wrist_rot_weighted_loss = wrist_rot_loss * float(wrist_rot_lambda)
    wrist_smooth_weighted_loss = wrist_smooth_loss * float(wrist_smooth_lambda)
    total_loss = (
        orig_loss
        + wrist_pos_weighted_loss
        + wrist_rot_weighted_loss
        + wrist_smooth_weighted_loss
    )

    metrics = {
        "loss": total_loss.detach(),
        "orig_loss": orig_loss.detach(),
        "wrist_pos_loss": wrist_pos_loss.detach(),
        "wrist_rot_loss": wrist_rot_loss.detach(),
        "wrist_smooth_loss": wrist_smooth_loss.detach(),
        "wrist_pos_weighted_loss": wrist_pos_weighted_loss.detach(),
        "wrist_rot_weighted_loss": wrist_rot_weighted_loss.detach(),
        "wrist_smooth_weighted_loss": wrist_smooth_weighted_loss.detach(),
    }
    return total_loss, metrics


class DexterousMappingRunner(
        nn.Module, 
        CompatiblePyTorchModelHubMixin, 
        repo_url="https://huggingface.co/dexterous-mapping/dex-1b"
    ):
    """DexterousMapping主模型Runner
    
    整合：
    - IntentBranch: 意图支路（演示意图编码）
    - ActorCondition: 执行主体条件编码
    - DexDiT: 扩散策略网络
    
    Args:
        action_dim: 动作维度（默认324，双手MANO-D162）
        pred_horizon: 预测时间步数（默认50）
        config: 模型配置字典
        vision_dim: 视觉特征维度（默认768，DINOv2 ViT-B）
        intent_cond_len: 意图条件长度（默认32）
        vision_cond_len: 视觉条件长度（默认196）
        proprio_dim: 本体状态维度（默认348）
        dtype: 数据类型
    """
    def __init__(
        self, 
        *, 
        action_dim=324,
        pred_horizon=50,
        config,
        vision_dim=768,
        intent_cond_len=32,
        vision_cond_len=196,
        proprio_dim=348,
        dtype=torch.bfloat16
    ):
        super(DexterousMappingRunner, self).__init__()
        
        self.action_dim = action_dim
        self.pred_horizon = pred_horizon
        self.vision_dim = vision_dim
        self.intent_cond_len = intent_cond_len
        self.vision_cond_len = vision_cond_len
        self.proprio_dim = proprio_dim
        
        # 获取配置
        hidden_size = config['dit']['hidden_size']
        embed_dim = config.get('embed_dim', 512)  # 意图支路内部维度
        
        # 1. 意图支路
        intent_config = config.get('intent_branch', {})
        support_bimanual = intent_config.get('support_bimanual', action_dim == 324)
        self.intent_branch = IntentBranch(
            vision_dim=vision_dim,
            action_dim=action_dim,
            embed_dim=embed_dim,  # 内部维度（512）
            encoder_depth=intent_config.get('encoder_depth', 12),
            decoder_depth=intent_config.get('decoder_depth', 4),
            t_patch=intent_config.get('t_patch', 4),
            sparse_sample_rate=intent_config.get('sparse_sample_rate', 30),
            num_heads=intent_config.get('num_heads', 8),
            dropout=intent_config.get('dropout', 0.1),
            support_bimanual=support_bimanual,
            vision_fusion=intent_config.get('vision_fusion'),
        )

        # 1.5 DiT侧意图适配器：负责将时序意图特征压缩为固定长度条件序列
        intent_adapter_config = config.get('intent_adapter', {})
        intent_query_dim = config['dit'].get('intent_dim', hidden_size)
        self.intent_condition_adapter = QueryPooling(
            num_queries=intent_cond_len,
            query_dim=intent_query_dim,
            kv_dim=embed_dim,
            num_heads=intent_adapter_config.get('num_heads', intent_config.get('num_heads', 8)),
            dropout=intent_adapter_config.get('dropout', intent_config.get('dropout', 0.1)),
        )
        
        # 2. 执行主体条件编码
        actor_config = config.get('actor_condition', {})
        self.actor_condition = ActorCondition(
            vision_dim=vision_dim,
            embed_dim=embed_dim,
            proprio_dim=proprio_dim,
            num_patches=vision_cond_len,
            dropout=actor_config.get('dropout', 0.1)
        )
        
        # 3. DiT扩散模型
        dit_config = config['dit']
        self.diffusion_policy = DexDiT(
            output_dim=action_dim,
            horizon=pred_horizon,
            hidden_size=hidden_size,
            depth=dit_config.get('depth', 12),
            num_heads=dit_config.get('num_heads', 8),
            intent_cond_len=intent_cond_len,
            vision_cond_len=vision_cond_len,
            proprio_dim=proprio_dim,
            intent_dim=dit_config.get('intent_dim', embed_dim),  # 从配置读取，默认使用embed_dim
            vision_dim=dit_config.get('vision_dim', embed_dim),  # 从配置读取，默认使用embed_dim
            dtype=dtype
        )
        
        # 4. Flow Matching 配置
        # 使用 Rectified Flow: 直线插值 x_t = t * x_1 + (1-t) * x_0
        # 训练目标: 预测向量场 v = x_1 - x_0
        flow_config = config.get('flow_matching', {})
        self.num_inference_steps = flow_config.get('num_inference_steps', 10)  # Euler采样步数
        self.flow_sigma_min = flow_config.get('sigma_min', 0.0)  # 可选：最小噪声标准差
        # x_0 采样标准差：应与 action_gt 的实际std匹配，避免方差不对齐导致loss卡住
        # action_gt（MANO-D162格式，6D旋转+平移）的经验std约0.6，固定标量比逐DoF归一化更稳定
        self.x0_sigma = flow_config.get('x0_sigma', 0.6)

        print("DexterousMappingRunner 参数量: %e" % sum(p.numel() for p in self.parameters()))

    def _expand_bimanual_valid_mask(
        self,
        valid_mask: Optional[torch.Tensor],
        target_dim: int,
    ) -> Optional[torch.Tensor]:
        """将手级/逐DoF有效性 mask 统一扩展为逐DoF格式。"""
        if valid_mask is None:
            return None
        if valid_mask.shape[-1] == target_dim:
            return valid_mask.float()
        if valid_mask.shape[-1] == 2 and target_dim % 2 == 0:
            half_dim = target_dim // 2
            return torch.cat([
                valid_mask[..., 0:1].expand(*valid_mask.shape[:-1], half_dim),
                valid_mask[..., 1:2].expand(*valid_mask.shape[:-1], half_dim),
            ], dim=-1).float()
        if valid_mask.shape[-1] == 1:
            return valid_mask.expand(*valid_mask.shape[:-1], target_dim).float()
        raise ValueError(
            f"无法将 valid_mask.shape={tuple(valid_mask.shape)} 扩展到目标维度 {target_dim}"
        )

    def _mask_inactive_predicted_hands(
        self,
        action_pred: torch.Tensor,
        demo_valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """根据演示有效性，将整只缺失手的预测结果清零。"""
        if demo_valid_mask is None or action_pred.shape[-1] % 2 != 0:
            return action_pred

        expanded_mask = self._expand_bimanual_valid_mask(demo_valid_mask, action_pred.shape[-1])
        hand_activity = (expanded_mask.sum(dim=1) > 0).float()
        return action_pred * hand_activity.unsqueeze(1).to(action_pred.dtype)
    
    # ========= Stage-1: MAE训练 ============
    def compute_loss_stage1(
        self, 
        demo_vision_features: torch.Tensor,
        demo_action: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.75,
        vision_attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Stage-1: 意图支路MAE自监督训练
        
        Args:
            demo_vision_features: [B, T_sparse, vision_dim] 稀疏视觉特征
            demo_action: [B, T_action, action_dim] 完整动作序列
            valid_mask: [B, T_action, action_dim] 逐DoF有效性标记
            mask_ratio: 掩码比例
            vision_attention_mask: [B, T_sparse] 稀疏视觉帧有效性标记
        Returns:
            dict: 包含loss等
        """
        return self.intent_branch.forward_mae_train(
            demo_vision_features,
            demo_action,
            valid_mask=valid_mask,
            mask_ratio=mask_ratio,
            sparse_attention_mask=vision_attention_mask,
        )

    def _align_intent_attention_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        target_length: int,
    ) -> Optional[torch.Tensor]:
        """将稀疏帧或动作帧 mask 对齐到时序意图特征长度。"""
        if attention_mask is None:
            return None
        if attention_mask.shape[1] == target_length:
            return attention_mask.bool()

        aligned_mask = F.interpolate(
            attention_mask.float().unsqueeze(1),
            size=target_length,
            mode='nearest',
        ).squeeze(1)
        return aligned_mask > 0.5

    def adapt_intent_condition(
        self,
        intent_features: torch.Tensor,
        intent_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """将未压缩时序意图特征转换为 DiT 使用的固定长度条件序列。"""
        aligned_mask = self._align_intent_attention_mask(intent_attention_mask, intent_features.shape[1])
        key_padding_mask = None if aligned_mask is None else ~aligned_mask
        return self.intent_condition_adapter(intent_features, key_padding_mask=key_padding_mask)

    def encode_intent_condition(
        self,
        intent_vision_features: torch.Tensor,
        intent_action: torch.Tensor,
        intent_valid_mask: Optional[torch.Tensor] = None,
        intent_attention_mask: Optional[torch.Tensor] = None,
        intent_vision_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """端到端提取 DiT 使用的意图条件。"""
        intent_features = self.intent_branch(
            intent_vision_features,
            intent_action,
            intent_valid_mask,
            intent_attention_mask,
            sparse_attention_mask=intent_vision_attention_mask,
        )
        return self.adapt_intent_condition(intent_features, intent_attention_mask)
    
    # ========= Stage-2: 整体预训练 ============
    def compute_loss_stage2(
        self,
        intent_vision_features: torch.Tensor,
        intent_action: torch.Tensor,
        actor_vision_features: torch.Tensor,
        actor_proprio: torch.Tensor,
        action_gt: torch.Tensor,
        intent_valid_mask: Optional[torch.Tensor] = None,
        intent_attention_mask: Optional[torch.Tensor] = None,
        intent_vision_attention_mask: Optional[torch.Tensor] = None,
        action_gt_valid_mask: Optional[torch.Tensor] = None,
        t_sampling: str = "uniform",
        t_logit_mean: float = 0.0,
        t_logit_std: float = 1.0,
        wrist_pos_lambda: float = 0.0,
        wrist_rot_lambda: float = 0.0,
        wrist_smooth_lambda: float = 0.0,
        return_metrics: bool = False,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        """Stage-2: 整体模型预训练（人手数据交叉组合）- Flow Matching版本
        
        使用 Rectified Flow 训练:
        - 直线插值: x_t = t * x_1 + (1-t) * x_0
        - 目标向量场: v = x_1 - x_0
        - 模型预测: v_theta(x_t, t)
        - 损失: MSE(v_theta, v)
        
        Args:
            intent_vision_features: [B, T_sparse, vision_dim]
            intent_action: [B, T_action, action_dim]
            actor_vision_features: [B, N_patches, vision_dim]
            actor_proprio: [B, 1, proprio_dim]
            action_gt: [B, H, action_dim]
            intent_valid_mask: [B, T_action, action_dim]
            intent_attention_mask: [B, T_action]
            action_gt_valid_mask: [B, H]
            t_sampling: 时间步采样策略 ("uniform" 或 "logit_normal")
            t_logit_mean: logit-normal 均值
            t_logit_std: logit-normal 标准差
        Returns:
            loss: Flow Matching 向量场回归损失
        """
        batch_size = action_gt.shape[0]
        device = action_gt.device
        dtype = action_gt.dtype
        
        z_intent = self.encode_intent_condition(
            intent_vision_features,
            intent_action,
            intent_valid_mask,
            intent_attention_mask,
            intent_vision_attention_mask=intent_vision_attention_mask,
        )
        
        actor_cond = self.actor_condition(actor_vision_features, actor_proprio)
        vision_cond = actor_cond['vision_cond']
        
        # x_1 = action_gt（不做z-score，保持原始值域）
        # x_0 ~ N(0, x0_sigma)，sigma与action_gt的实际std匹配，避免方差不对齐
        x_1 = action_gt
        x_0 = torch.randn(x_1.shape, dtype=dtype, device=device) * self.x0_sigma
        
        if t_sampling == "logit_normal":
            z = torch.randn(batch_size, device=device, dtype=dtype) * t_logit_std + t_logit_mean
            t = torch.sigmoid(z).clamp(1e-5, 1.0 - 1e-5)
        else:
            t = torch.rand(batch_size, device=device, dtype=dtype)
        
        t_expand = t.view(batch_size, 1, 1)
        x_t = t_expand * x_1 + (1.0 - t_expand) * x_0
        target_velocity = x_1 - x_0
        
        pred_velocity = self.diffusion_policy(
            x_t, actor_proprio, t,
            z_intent, vision_cond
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
            return {"loss": loss, "metrics": metrics}
        return loss
    
    # ========= Stage-3: 灵巧手微调 ============
    def compute_loss_stage3(
        self,
        intent_vision_features: torch.Tensor,
        intent_action: torch.Tensor,
        actor_vision_features: torch.Tensor,
        actor_proprio: torch.Tensor,
        action_gt: torch.Tensor,
        intent_valid_mask: Optional[torch.Tensor] = None,
        action_gt_valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Stage-3: 灵巧手微调
        
        与Stage-2相同的损失计算，但训练策略不同（选择性解冻）
        
        Args:
            同compute_loss_stage2
        Returns:
            loss: 扩散损失
        """
        return self.compute_loss_stage2(
            intent_vision_features, intent_action,
            actor_vision_features, actor_proprio,
            action_gt, intent_valid_mask,
            action_gt_valid_mask=action_gt_valid_mask
        )
    
    # ========= 推理 ============
    def conditional_sample(
        self,
        z_intent: torch.Tensor,
        vision_cond: torch.Tensor,
        actor_proprio: torch.Tensor,
        num_steps: Optional[int] = None
    ) -> torch.Tensor:
        """条件采样：使用 Euler 方法从噪声生成动作 (Flow Matching)
        
        使用一阶欧拉法求解 ODE: dx/dt = v_theta(x_t, t)
        从 t=0 (纯噪声) 积分到 t=1 (生成的动作)
        
        Args:
            z_intent: [B, intent_cond_len, embed_dim] 意图条件
            vision_cond: [B, vision_cond_len, embed_dim] 视觉条件
            actor_proprio: [B, 1, proprio_dim] 本体状态
            num_steps: 采样步数（默认使用配置的 num_inference_steps）
        Returns:
            action_pred: [B, H, action_dim] 预测的动作序列
        """
        device = z_intent.device
        dtype = z_intent.dtype
        batch_size = z_intent.shape[0]
        
        # 使用指定步数或默认配置
        num_steps = num_steps or self.num_inference_steps
        
        # 1. 初始化噪声 x_0 ~ N(0, x0_sigma)，与训练时一致
        x_t = torch.randn(
            size=(batch_size, self.pred_horizon, self.action_dim),
            dtype=dtype, device=device
        ) * self.x0_sigma
        
        # 2. 计算每一步的时间跨度 dt
        dt = 1.0 / num_steps
        
        # 3. Euler 方法：逐步积分求解 (从 t=0 走向 t=1)
        for i in range(num_steps):
            # 当前时间 t
            t_val = i * dt
            # 构造批次形状的时间张量 [0, 1]
            t_tensor = torch.full((batch_size,), t_val, device=device, dtype=dtype)
            
            # 预测速度向量 v_theta(x_t, t)
            # t_tensor ∈ [0,1]，DexDiT.forward 内部会 ×1000 后传入正弦嵌入
            pred_velocity = self.diffusion_policy(
                x_t, actor_proprio, t_tensor,
                z_intent, vision_cond
            )
            
            # 欧拉步进：x_{t+dt} = x_t + v * dt
            x_t = x_t + pred_velocity * dt
        
        # 最终的 x_t (此时 t=1) 即为生成的动作序列 x_1
        return x_t
    
    def predict_action(
        self,
        demo_vision_features: torch.Tensor,
        demo_action: torch.Tensor,
        actor_vision_features: torch.Tensor,
        actor_proprio: torch.Tensor,
        demo_valid_mask: Optional[torch.Tensor] = None,
        demo_attention_mask: Optional[torch.Tensor] = None,
        demo_vision_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """推理：预测动作序列
        
        Args:
            demo_vision_features: [B, T_sparse, vision_dim] 演示的稀疏视觉特征
            demo_action: [B, T_action, action_dim] 演示的完整动作序列
            actor_vision_features: [B, N_patches, vision_dim] 执行主体的视觉特征
            actor_proprio: [B, 1, proprio_dim] 执行主体的本体状态
            demo_valid_mask: [B, T_action, action_dim] 演示的逐DoF有效性标记
            demo_attention_mask: [B, T_action] 或 [B, T_sparse] 演示有效性标记（可选）
        Returns:
            action_pred: [B, H, action_dim] 预测的动作序列
        """
        # 1. 提取意图特征
        z_intent = self.encode_intent_condition(
            demo_vision_features,
            demo_action,
            demo_valid_mask,
            demo_attention_mask,
            intent_vision_attention_mask=demo_vision_attention_mask,
        )
        
        # 2. 提取执行主体视觉条件
        actor_cond = self.actor_condition(actor_vision_features, actor_proprio)
        vision_cond = actor_cond['vision_cond']
        
        # 3. 条件采样
        action_pred = self.conditional_sample(z_intent, vision_cond, actor_proprio)
        action_pred = self._mask_inactive_predicted_hands(action_pred, demo_valid_mask)
        
        return action_pred
    
    def forward(self, *args, **kwargs) -> torch.Tensor:
        """默认前向传播：Stage-2损失计算"""
        return self.compute_loss_stage2(*args, **kwargs)
    
    # ========= 冻结/解冻工具 ============
    def freeze_intent_branch(self, except_modules=None):
        """冻结意图支路
        
        Args:
            except_modules: 不冻结的模块名列表（如['vision_mlp']）
        """
        except_modules = except_modules or []
        for name, param in self.intent_branch.named_parameters():
            should_freeze = True
            for except_name in except_modules:
                if except_name in name:
                    should_freeze = False
                    break
            param.requires_grad = not should_freeze
    
    def freeze_actor_condition(self, except_modules=None):
        """冻结执行主体条件编码"""
        except_modules = except_modules or []
        for name, param in self.actor_condition.named_parameters():
            should_freeze = True
            for except_name in except_modules:
                if except_name in name:
                    should_freeze = False
                    break
            param.requires_grad = not should_freeze
    
    def freeze_diffusion_policy(self, except_modules=None):
        """冻结扩散策略"""
        except_modules = except_modules or []
        for name, param in self.diffusion_policy.named_parameters():
            should_freeze = True
            for except_name in except_modules:
                if except_name in name:
                    should_freeze = False
                    break
            param.requires_grad = not should_freeze
    
    def unfreeze_last_n_blocks(self, n=2):
        """解冻DiT的最后n个块"""
        total_blocks = len(self.diffusion_policy.blocks)
        for i, block in enumerate(self.diffusion_policy.blocks):
            if i >= total_blocks - n:
                for param in block.parameters():
                    param.requires_grad = True
    
    def setup_stage1_training(self):
        """设置Stage-1训练：仅训练意图支路的MAE、融合模块和视觉投影层
        
        PRD规范：
        - 冻结: DINOv3视觉骨干 + DiT侧意图适配器（留到Stage-2）
        - 训练: MAE Encoder + Decoder + 融合模块 + Vision MLP
        """
        # 冻结所有
        for param in self.parameters():
            param.requires_grad = False
        
        # 解冻意图支路本体
        for name, param in self.intent_branch.named_parameters():
            if 'vision_encoder' not in name:
                param.requires_grad = True
    
    def setup_stage2_training(self):
        """设置Stage-2训练：冻结意图支路，训练DiT和DiT侧意图适配器
        
        训练策略：
        - 冻结: DINOv3视觉骨干 + 整个意图支路（Stage-1独立预训练后的表征模块）
        - 训练: DiT + DiT侧意图适配器 + Actor Condition
        
        设计原因：
        - 让意图支路在 Stage-2 中作为独立模块使用，后续只改 DiT 接口层即可
        - Query Pooling 已移到 DiT 侧，作为意图条件适配器单独训练
        - MAE Decoder 和 mask_token 仅 Stage-1 使用，冻结以节省显存
        """
        for param in self.intent_branch.parameters():
            param.requires_grad = False

        for param in self.intent_condition_adapter.parameters():
            param.requires_grad = True
        
        # 解冻执行主体条件编码（全部）
        for param in self.actor_condition.parameters():
            param.requires_grad = True
        
        # 解冻DiT扩散策略（从零开始训练）
        for param in self.diffusion_policy.parameters():
            param.requires_grad = True
    
    def setup_stage3_training(self):
        """设置Stage-3训练：选择性解冻"""
        # 冻结大部分
        for param in self.parameters():
            param.requires_grad = False
        
        # 解冻DiT最后2个块
        self.unfreeze_last_n_blocks(2)
        
        for param in self.intent_condition_adapter.parameters():
            param.requires_grad = True
