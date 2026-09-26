"""
执行主体条件编码 (Actor Condition)

功能：编码执行主体的视觉和本体状态，用于注入DiT

PRD规范：
- 视觉: DINOv2提取所有patch tokens → MLP投影 → V_r^{proj} [B, N_patches, d_m]
- 本体: [q_r_left, q_r_right, T_wrist_left, T_wrist_right] → 直接concat到噪声
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple

from .vision_adaptor import VisionAdaptor


class ActorCondition(nn.Module):
    """执行主体条件编码
    
    功能：
    1. 视觉特征提取+投影：所有patch tokens → MLP → V_r^{proj}
    2. 本体状态处理：直接传递，用于concat到噪声
    
    Args:
        vision_dim: 视觉特征维度（DINOv2 ViT-B输出768）
        embed_dim: 嵌入维度（默认256）
        proprio_dim: 本体状态维度（默认348 = 324 + 24手腕位姿）
        num_patches: patch数量（ViT-B/16在224x224输入下为196）
        dropout: Dropout比例
    """
    
    def __init__(
        self,
        vision_dim: int = 768,
        embed_dim: int = 256,
        proprio_dim: int = 348,
        num_patches: int = 196,
        dropout: float = 0.1
    ):
        super().__init__()
        self.vision_dim = vision_dim
        self.embed_dim = embed_dim
        self.proprio_dim = proprio_dim
        self.num_patches = num_patches
        
        # 视觉适配器
        self.vision_adaptor = VisionAdaptor(
            input_dim=vision_dim,
            output_dim=embed_dim,
            dropout=dropout
        )
        
        print(f"ActorCondition 初始化:")
        print(f"  - 视觉维度: {vision_dim} -> {embed_dim}")
        print(f"  - 本体维度: {proprio_dim}")
        print(f"  - Patch数量: {num_patches}")
    
    def forward(self, vision_features: torch.Tensor,
                proprio_state: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """前向传播
        
        Args:
            vision_features: [B, N_patches, vision_dim] ViT patch tokens
            proprio_state: [B, T, proprio_dim] 本体状态序列（可选）
        Returns:
            dict: {
                'vision_cond': [B, N_patches, embed_dim] 视觉条件
                'proprio': [B, T, proprio_dim] 本体状态（原样返回）
            }
        """
        # 视觉特征投影
        V_r = self.vision_adaptor(vision_features)  # [B, N_patches, embed_dim]
        
        result = {
            'vision_cond': V_r,
        }
        
        if proprio_state is not None:
            result['proprio'] = proprio_state
        
        return result
    
    def get_vision_condition(self, vision_features: torch.Tensor) -> torch.Tensor:
        """仅获取视觉条件
        
        Args:
            vision_features: [B, N_patches, vision_dim] ViT patch tokens
        Returns:
            V_r: [B, N_patches, embed_dim] 视觉条件
        """
        return self.vision_adaptor(vision_features)


class ActorConditionWithProprioEmbed(ActorCondition):
    """带本体状态嵌入的执行主体条件编码
    
    将本体状态也嵌入到与视觉相同的空间，可用于更复杂的融合
    """
    
    def __init__(
        self,
        vision_dim: int = 768,
        embed_dim: int = 256,
        proprio_dim: int = 348,
        num_patches: int = 196,
        dropout: float = 0.1
    ):
        super().__init__(vision_dim, embed_dim, proprio_dim, num_patches, dropout)
        
        # 本体状态嵌入
        self.proprio_embed = nn.Sequential(
            nn.Linear(proprio_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim)
        )
    
    def forward(self, vision_features: torch.Tensor,
                proprio_state: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """前向传播
        
        Args:
            vision_features: [B, N_patches, vision_dim] ViT patch tokens
            proprio_state: [B, T, proprio_dim] 本体状态序列（可选）
        Returns:
            dict: {
                'vision_cond': [B, N_patches, embed_dim] 视觉条件
                'proprio': [B, T, proprio_dim] 本体状态
                'proprio_embed': [B, T, embed_dim] 本体状态嵌入
            }
        """
        result = super().forward(vision_features, proprio_state)
        
        if proprio_state is not None:
            result['proprio_embed'] = self.proprio_embed(proprio_state)
        
        return result
