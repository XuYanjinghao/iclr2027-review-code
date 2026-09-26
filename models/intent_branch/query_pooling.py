"""
Learnable Query Pooling模块：DiT侧意图条件适配器

功能：
- 定义N=32个可学习查询向量
- 通过交叉注意力机制将时序特征压缩为固定长度的意图令牌
- 输出用于注入DiT的条件特征

PRD规范：
- 输入: z_intent_raw [B, T, d_z] 时序意图特征
- 输出: z_intent [B, N, d_z] 压缩后的意图令牌（N=32）
- 机制: Query=可学习查询, Key/Value=时序特征
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class QueryPooling(nn.Module):
    """Learnable Query Pooling：DiT侧将时序意图特征压缩并转换维度

    支持输入维度（Key/Value）与输出维度（Query）不同，实现维度转换。
    该模块不再属于 IntentBranch 本体，而是在 Runner/DiT 侧作为条件适配器使用。
    
    Args:
        num_queries: 可学习查询数量（默认32）
        query_dim: 查询向量维度（输出维度，默认1024）
        kv_dim: Key/Value维度（输入维度，默认512，如果为None则等于query_dim）
        num_heads: 注意力头数（默认8）
        dropout: Dropout比例（默认0.1）
    """
    
    def __init__(self, num_queries: int = 32, query_dim: int = 1024,
                 kv_dim: int = None, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_queries = num_queries
        self.query_dim = query_dim
        self.kv_dim = kv_dim if kv_dim is not None else query_dim
        self.num_heads = num_heads
        
        # 可学习查询向量（输出维度）
        self.queries = nn.Parameter(torch.zeros(1, num_queries, query_dim))
        
        # 交叉注意力层（支持不同的query和kv维度）
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            kdim=self.kv_dim,
            vdim=self.kv_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # LayerNorm
        self.norm_q = nn.LayerNorm(query_dim)
        self.norm_kv = nn.LayerNorm(self.kv_dim)
        
        # FFN（使用输出维度）
        self.ffn = nn.Sequential(
            nn.Linear(query_dim, query_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(query_dim * 4, query_dim),
            nn.Dropout(dropout)
        )
        self.norm_ffn = nn.LayerNorm(query_dim)
        
        # 初始化
        nn.init.normal_(self.queries, std=0.02)
        
        print(f"QueryPooling: 输入维度(KV)={self.kv_dim}, 输出维度(Query)={query_dim}")
    
    def forward(self, z_intent_raw: torch.Tensor, 
                key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """将时序意图特征压缩为固定长度
        
        Args:
            z_intent_raw: [B, T, d_z] 时序意图特征
            key_padding_mask: [B, T] 填充掩码（True表示填充位置）
        Returns:
            z_intent: [B, N, d_z] 压缩后的意图令牌
        """
        B = z_intent_raw.shape[0]
        
        # 扩展查询向量到batch维度
        queries = self.queries.expand(B, -1, -1)  # [B, N, d_z]
        
        # 归一化
        q = self.norm_q(queries)
        kv = self.norm_kv(z_intent_raw)
        
        # 交叉注意力：Query=可学习查询, Key/Value=时序特征
        z_intent, _ = self.cross_attn(
            query=q,
            key=kv,
            value=kv,
            key_padding_mask=key_padding_mask
        )
        
        # 残差连接
        z_intent = queries + z_intent
        
        # FFN
        z_intent = z_intent + self.ffn(self.norm_ffn(z_intent))
        
        return z_intent


class MultiScaleQueryPooling(nn.Module):
    """多尺度Query Pooling：在不同时间尺度上进行压缩
    
    可选的增强版本，支持多尺度时序建模
    """
    
    def __init__(self, num_queries: int = 32, query_dim: int = 256,
                 num_heads: int = 8, num_scales: int = 3, dropout: float = 0.1):
        super().__init__()
        self.num_scales = num_scales
        
        # 每个尺度的Query Pooling
        queries_per_scale = num_queries // num_scales
        self.pooling_layers = nn.ModuleList([
            QueryPooling(queries_per_scale, query_dim, num_heads, dropout)
            for _ in range(num_scales)
        ])
        
        # 融合层
        self.fusion = nn.Linear(query_dim * num_scales, query_dim)
    
    def forward(self, z_intent_raw: torch.Tensor) -> torch.Tensor:
        """多尺度压缩
        
        Args:
            z_intent_raw: [B, T, d_z] 时序意图特征
        Returns:
            z_intent: [B, N, d_z] 压缩后的意图令牌
        """
        B, T, D = z_intent_raw.shape
        
        outputs = []
        for i, pooling in enumerate(self.pooling_layers):
            # 不同尺度的下采样
            scale = 2 ** i
            if scale > 1:
                # 平均池化下采样
                z_scaled = F.avg_pool1d(
                    z_intent_raw.transpose(1, 2), 
                    kernel_size=scale, 
                    stride=scale
                ).transpose(1, 2)
            else:
                z_scaled = z_intent_raw
            
            # Query Pooling
            z_pooled = pooling(z_scaled)
            outputs.append(z_pooled)
        
        # 拼接并融合
        z_concat = torch.cat(outputs, dim=1)  # [B, N_total, d_z]
        
        return z_concat
