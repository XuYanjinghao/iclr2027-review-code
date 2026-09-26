"""
FiLM融合模块：视觉条件化动作特征调制

功能：
- 由视觉特征生成调制参数 (γ, β)
- 对动作特征执行仿射变换: z = γ * A + β

PRD规范：
- 主网络：MAE Encoder输出的动作特征 A_h ∈ R^{B×T×256}
- 条件网络：DINOv3 ViT的[CLS] Token经MLP投影后的视觉特征
- 调制方式：逐通道仿射变换，时间维度已对齐
"""

import torch
import torch.nn as nn
from typing import Tuple


class FiLMFusion(nn.Module):
    """FiLM特征调制模块
    
    由视觉特征生成调制参数 (γ, β)，对动作特征执行仿射变换。
    
    Args:
        input_dim: 视觉特征输入维度（默认256）
        hidden_dim: 隐藏层维度（默认512）
        output_dim: 输出维度（默认256，与动作特征维度相同）
        dropout: Dropout比例（默认0.1）
    """
    
    def __init__(self, input_dim: int = 256, hidden_dim: int = 512, 
                 output_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # FiLM参数生成器：视觉特征 → (γ, β)
        self.film_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim * 2)  # γ和β
        )
        
        # 初始化：使γ接近1，β接近0（接近恒等变换）
        nn.init.zeros_(self.film_head[-1].weight)
        nn.init.zeros_(self.film_head[-1].bias)
        # 设置γ的偏置为1
        self.film_head[-1].bias.data[:output_dim] = 1.0
    
    def forward(self, vision_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """生成FiLM调制参数
        
        Args:
            vision_features: [B, T, input_dim] 视觉特征（时序对齐后）
        Returns:
            gamma: [B, T, output_dim] 缩放参数
            beta: [B, T, output_dim] 偏置参数
        """
        film_params = self.film_head(vision_features)  # [B, T, output_dim*2]
        gamma, beta = film_params.chunk(2, dim=-1)     # 各 [B, T, output_dim]
        return gamma, beta
    
    def apply_film(self, action_features: torch.Tensor, 
                   gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        """应用FiLM调制
        
        Args:
            action_features: [B, T, D] 动作特征
            gamma: [B, T, D] 缩放参数
            beta: [B, T, D] 偏置参数
        Returns:
            modulated: [B, T, D] 调制后的特征
        """
        return gamma * action_features + beta


class FiLMFusionWithIdentityFallback(FiLMFusion):
    """带恒等变换回退的FiLM融合模块
    
    当视觉输入缺失时，自动退化为恒等变换（γ=1, β=0）
    """
    
    def forward_with_fallback(self, vision_features: torch.Tensor = None,
                               action_features: torch.Tensor = None) -> torch.Tensor:
        """带回退的前向传播
        
        Args:
            vision_features: [B, T, input_dim] 视觉特征（可选）
            action_features: [B, T, D] 动作特征
        Returns:
            modulated: [B, T, D] 调制后的特征
        """
        if vision_features is None:
            # 视觉缺失：恒等变换
            return action_features
        
        gamma, beta = self.forward(vision_features)
        return self.apply_film(action_features, gamma, beta)
