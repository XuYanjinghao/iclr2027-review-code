"""
交叉注意力融合模块：视觉条件化动作 token 融合

功能：
- 让 Action MAE encoder 输出的动作 token 作为 Query
- 让 DINOv3 的局部视觉 token 作为 Key / Value
- 通过若干层 Cross-Attention + FFN 完成融合
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttentionBlock(nn.Module):
    """单层交叉注意力块（PreNorm + Residual + FFN）"""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
    ):
        super().__init__()
        self.query_norm = nn.LayerNorm(embed_dim)
        self.context_norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            bias=qkv_bias,
            batch_first=True,
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim, bias=qkv_bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim, bias=qkv_bias),
            nn.Dropout(dropout),
        )

    def forward(self, query_tokens: torch.Tensor, context_tokens: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(
            self.query_norm(query_tokens),
            self.context_norm(context_tokens),
            self.context_norm(context_tokens),
            need_weights=False,
        )
        x = query_tokens + self.attn_dropout(attn_out)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class CrossAttentionFusion(nn.Module):
    """局部视觉上下文驱动的动作 token 交叉注意力融合"""

    def __init__(
        self,
        embed_dim: int,
        num_layers: int = 1,
        num_heads: int = 8,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        attn_batch_chunk_size: int | None = 1024,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.attn_batch_chunk_size = (
            None if attn_batch_chunk_size is None or attn_batch_chunk_size <= 0
            else int(attn_batch_chunk_size)
        )
        self.layers = nn.ModuleList(
            [
                CrossAttentionBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, action_tokens: torch.Tensor, vision_tokens: torch.Tensor) -> torch.Tensor:
        """融合动作 token 与局部视觉 token

        Args:
            action_tokens: [B, N_action, D]
            vision_tokens: [B, N_action, N_ctx, D] 或 [B, N_action, D]
        Returns:
            fused_tokens: [B, N_action, D]
        """
        if vision_tokens.dim() == 3:
            vision_tokens = vision_tokens.unsqueeze(2)

        if action_tokens.dim() != 3 or vision_tokens.dim() != 4:
            raise ValueError(
                f"CrossAttentionFusion 输入维度异常: "
                f"action_tokens={action_tokens.shape}, vision_tokens={vision_tokens.shape}"
            )

        batch_size, num_action_tokens, embed_dim = action_tokens.shape
        if embed_dim != self.embed_dim or vision_tokens.shape[-1] != self.embed_dim:
            raise ValueError(
                f"CrossAttentionFusion 维度不匹配: "
                f"action={action_tokens.shape}, vision={vision_tokens.shape}, expected={self.embed_dim}"
            )

        num_context_tokens = vision_tokens.shape[2]
        x = action_tokens.reshape(batch_size * num_action_tokens, 1, embed_dim)
        context = vision_tokens.reshape(batch_size * num_action_tokens, num_context_tokens, embed_dim)

        for layer in self.layers:
            if self.attn_batch_chunk_size is None or x.shape[0] <= self.attn_batch_chunk_size:
                x = layer(x, context)
                continue

            # nn.MultiheadAttention 在大 batch×token 数时会出现显著的性能 cliff。
            # 将展平后的 token 批次分块，可稳定 full-episode 训练时的吞吐。
            chunk_outputs = []
            for start in range(0, x.shape[0], self.attn_batch_chunk_size):
                end = min(start + self.attn_batch_chunk_size, x.shape[0])
                chunk_outputs.append(layer(x[start:end], context[start:end]))
            x = torch.cat(chunk_outputs, dim=0)

        return x.reshape(batch_size, num_action_tokens, embed_dim)
