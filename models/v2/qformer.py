"""v2 Q-Former 与 LLaVA-style MLP 条件适配器。"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ConditionQFormer(nn.Module):
    """用一组可学习查询把变长 latent 压缩成固定长度条件 token。"""

    def __init__(
        self,
        *,
        dim: int,
        num_queries: int,
        depth: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_queries = int(num_queries)
        self.queries = nn.Parameter(torch.zeros(1, self.num_queries, self.dim))
        nn.init.normal_(self.queries, std=0.02)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm_q": nn.LayerNorm(self.dim),
                        "norm_kv": nn.LayerNorm(self.dim),
                        "attn": nn.MultiheadAttention(
                            self.dim,
                            int(num_heads),
                            dropout=float(dropout),
                            batch_first=True,
                        ),
                        "norm_ffn": nn.LayerNorm(self.dim),
                        "ffn": nn.Sequential(
                            nn.Linear(self.dim, self.dim * 4),
                            nn.GELU(),
                            nn.Dropout(float(dropout)),
                            nn.Linear(self.dim * 4, self.dim),
                            nn.Dropout(float(dropout)),
                        ),
                    }
                )
                for _ in range(int(depth))
            ]
        )
        self.output_norm = nn.LayerNorm(self.dim, elementwise_affine=False)

    @staticmethod
    def _prepare_context(
        tokens: torch.Tensor,
        validity: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if validity is None:
            return tokens, None
        valid = validity.to(device=tokens.device).bool()
        if valid.shape != tokens.shape[:2]:
            raise ValueError(f"validity shape must be {tuple(tokens.shape[:2])}, got {tuple(valid.shape)}")
        safe_valid = torch.where(valid.any(dim=1, keepdim=True), valid, torch.ones_like(valid))
        return tokens * valid.unsqueeze(-1).to(tokens.dtype), ~safe_valid

    def forward(
        self,
        context_tokens: torch.Tensor,
        *,
        context_validity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if context_tokens.dim() != 3:
            raise ValueError(f"context_tokens must be [B,N,D], got {tuple(context_tokens.shape)}")
        if context_tokens.shape[-1] != self.dim:
            raise ValueError(f"context dim must be {self.dim}, got {context_tokens.shape[-1]}")

        bsz = context_tokens.shape[0]
        context, key_padding_mask = self._prepare_context(context_tokens, context_validity)
        x = self.queries.to(dtype=context_tokens.dtype, device=context_tokens.device).expand(bsz, -1, -1)
        for layer in self.layers:
            kv = layer["norm_kv"](context)
            attn_out, _ = layer["attn"](
                query=layer["norm_q"](x),
                key=kv,
                value=kv,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            x = x + attn_out
            x = x + layer["ffn"](layer["norm_ffn"](x))
        return self.output_norm(x)


class ConditionMLP(nn.Module):
    """LLaVA-style two-layer projector that preserves the condition token axis."""

    def __init__(
        self,
        *,
        dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim or self.dim)
        self.projector = nn.Sequential(
            nn.Linear(self.dim, self.hidden_dim, bias=bool(bias)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.dim, bias=bool(bias)),
        )

    def forward(
        self,
        context_tokens: torch.Tensor,
        *,
        context_validity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if context_tokens.dim() != 3:
            raise ValueError(f"context_tokens must be [B,N,D], got {tuple(context_tokens.shape)}")
        if context_tokens.shape[-1] != self.dim:
            raise ValueError(f"context dim must be {self.dim}, got {context_tokens.shape[-1]}")

        projected = self.projector(context_tokens)
        if context_validity is None:
            return projected
        validity = context_validity.to(device=projected.device).bool()
        if validity.shape != projected.shape[:2]:
            raise ValueError(
                f"context_validity shape must be {tuple(projected.shape[:2])}, got {tuple(validity.shape)}"
            )
        return projected * validity.unsqueeze(-1).to(projected.dtype)
