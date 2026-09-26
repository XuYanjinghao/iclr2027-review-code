"""
视觉特征适配器 (Vision Adaptor)

功能：将DINOv2的patch tokens投影到统一维度

PRD规范：
- 输入: DINOv2 ViT-B/16的所有patch tokens [B, N_patches, 768]
- 输出: V_r^{proj} [B, N_patches, d_m=256]
- 用于通过交叉注意力注入DiT
"""

import torch
import torch.nn as nn
from typing import Optional


class VisionAdaptor(nn.Module):
    """视觉特征适配器：将ViT patch tokens投影到统一维度
    
    Args:
        input_dim: 输入维度（DINOv2 ViT-B输出768）
        output_dim: 输出维度（默认256）
        dropout: Dropout比例（默认0.1）
    """
    
    def __init__(self, input_dim: int = 768, output_dim: int = 256, 
                 dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # MLP投影层
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim)
        )
    
    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """投影patch tokens
        
        Args:
            patch_tokens: [B, N_patches, input_dim] ViT patch tokens
        Returns:
            projected: [B, N_patches, output_dim] 投影后的特征
        """
        return self.mlp(patch_tokens)


class VisionAdaptorWithCLS(nn.Module):
    """带CLS token的视觉特征适配器
    
    可选择使用CLS token或所有patch tokens
    
    Args:
        input_dim: 输入维度
        output_dim: 输出维度
        use_cls: 是否使用CLS token（默认False，使用所有patches）
        dropout: Dropout比例
    """
    
    def __init__(self, input_dim: int = 768, output_dim: int = 256,
                 use_cls: bool = False, dropout: float = 0.1):
        super().__init__()
        self.use_cls = use_cls
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim)
        )
    
    def forward(self, vision_features: torch.Tensor, 
                cls_token: Optional[torch.Tensor] = None) -> torch.Tensor:
        """投影视觉特征
        
        Args:
            vision_features: [B, N_patches, input_dim] patch tokens
            cls_token: [B, input_dim] CLS token（可选）
        Returns:
            projected: [B, N, output_dim] 投影后的特征
        """
        if self.use_cls and cls_token is not None:
            # 使用CLS token
            return self.mlp(cls_token.unsqueeze(1))
        else:
            # 使用所有patch tokens
            return self.mlp(vision_features)
