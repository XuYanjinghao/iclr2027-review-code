"""v2 视觉-动作融合模块。"""

from __future__ import annotations

import torch
import torch.nn as nn


class VisualActionFusion(nn.Module):
    """使用 action-as-query cross-attention 融合动作 token 和视觉 token。"""

    def __init__(
        self,
        dim: int,
        depth: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        normalize_output: bool = False,
    ):
        super().__init__()
        self.normalize_output = bool(normalize_output)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm_q": nn.LayerNorm(dim),
                        "norm_kv": nn.LayerNorm(dim),
                        "attn": nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True),
                        "norm_ffn": nn.LayerNorm(dim),
                        "ffn": nn.Sequential(
                            nn.Linear(dim, dim * 4),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(dim * 4, dim),
                            nn.Dropout(dropout),
                        ),
                    }
                )
                for _ in range(depth)
            ]
        )
        self.output_norm = nn.LayerNorm(dim, elementwise_affine=False)

    @staticmethod
    def _prepare_validity(
        tokens: torch.Tensor,
        validity: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if validity is None:
            valid = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
        else:
            valid = validity.to(device=tokens.device).bool()
            if valid.shape != tokens.shape[:2]:
                raise ValueError(
                    f"token validity 必须为 {tuple(tokens.shape[:2])}，实际为 {tuple(valid.shape)}"
                )
        safe_valid = torch.where(valid.any(dim=1, keepdim=True), valid, torch.ones_like(valid))
        return tokens * valid.unsqueeze(-1).to(tokens.dtype), ~safe_valid, valid

    def forward(
        self,
        action_tokens: torch.Tensor,
        visual_tokens: torch.Tensor,
        *,
        action_validity: torch.Tensor | None = None,
        visual_validity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x, _, action_valid = self._prepare_validity(action_tokens, action_validity)
        visual_context, visual_padding, _ = self._prepare_validity(visual_tokens, visual_validity)
        for layer in self.layers:
            context = layer["norm_kv"](visual_context)
            attn_out, _ = layer["attn"](
                query=layer["norm_q"](x),
                key=context,
                value=context,
                key_padding_mask=visual_padding,
                need_weights=False,
            )
            x = x + attn_out
            x = x + layer["ffn"](layer["norm_ffn"](x))
            x = x * action_valid.unsqueeze(-1).to(x.dtype)
        if self.normalize_output:
            x = self.output_norm(x)
        return x * action_valid.unsqueeze(-1).to(x.dtype)


class SharedQueryFusion(nn.Module):
    """学习一组 shared latent queries，从拼接后的多模态上下文读取信息。"""

    def __init__(
        self,
        dim: int,
        num_shared_queries: int = 32,
        depth: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_shared_queries = int(num_shared_queries)
        self.shared_queries = nn.Parameter(torch.zeros(1, self.num_shared_queries, self.dim))
        nn.init.normal_(self.shared_queries, std=0.02)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm_q": nn.LayerNorm(dim),
                        "norm_kv": nn.LayerNorm(dim),
                        "attn": nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True),
                        "norm_ffn": nn.LayerNorm(dim),
                        "ffn": nn.Sequential(
                            nn.Linear(dim, dim * 4),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(dim * 4, dim),
                            nn.Dropout(dropout),
                        ),
                    }
                )
                for _ in range(depth)
            ]
        )
        # 保持 shared latent 的尺度稳定。没有 final norm 时，pre-norm 残差更新
        # 可能让 fused token norm 在 Stage-1 训练中持续上漂。这里关闭 affine，
        # 避免归一化后的尺度再次漂移；同时不新增状态，兼容旧 checkpoint。
        self.output_norm = nn.LayerNorm(self.dim, elementwise_affine=False)

    def forward(
        self,
        context_tokens: torch.Tensor,
        *,
        context_validity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = context_tokens.shape[0]
        x = self.shared_queries.to(dtype=context_tokens.dtype).expand(bsz, -1, -1)
        key_padding_mask = None
        context = context_tokens
        if context_validity is not None:
            valid = context_validity.to(device=context_tokens.device).bool()
            safe_valid = torch.where(valid.any(dim=1, keepdim=True), valid, torch.ones_like(valid))
            key_padding_mask = ~safe_valid
            context = context * valid.unsqueeze(-1).to(context.dtype)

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


class SourceBalancedSharedQueryFusion(nn.Module):
    """高容量 source-balanced shared-query 融合。

    每层让同一组 latent queries 分别读取视觉 token 和动作 token，再用可学习
    softmax 标量 gate 合并两路增量，避免视觉 token 数量远大于动作 token 时把动作
    信息淹没。输出仍是一组统一 fused latent tokens。
    """

    def __init__(
        self,
        dim: int,
        num_shared_queries: int = 256,
        depth: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_shared_queries = int(num_shared_queries)
        self.shared_queries = nn.Parameter(torch.zeros(1, self.num_shared_queries, self.dim))
        nn.init.normal_(self.shared_queries, std=0.02)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm_q": nn.LayerNorm(dim),
                        "visual_norm_kv": nn.LayerNorm(dim),
                        "action_norm_kv": nn.LayerNorm(dim),
                        "visual_attn": nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True),
                        "action_attn": nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True),
                        "norm_ffn": nn.LayerNorm(dim),
                        "ffn": nn.Sequential(
                            nn.Linear(dim, dim * 4),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(dim * 4, dim),
                            nn.Dropout(dropout),
                        ),
                    }
                )
                for _ in range(depth)
            ]
        )
        self.source_gate_logits = nn.Parameter(torch.zeros(len(self.layers), 2))
        self.output_norm = nn.LayerNorm(self.dim, elementwise_affine=False)

    @staticmethod
    def _prepare_source(
        tokens: torch.Tensor,
        validity: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if validity is None:
            return tokens, None
        valid = validity.to(device=tokens.device).bool()
        safe_valid = torch.where(valid.any(dim=1, keepdim=True), valid, torch.ones_like(valid))
        return tokens * valid.unsqueeze(-1).to(tokens.dtype), ~safe_valid

    def source_gate_probs(self) -> torch.Tensor:
        """返回每层视觉/动作 gate 概率，形状为 [depth, 2]。"""
        return self.source_gate_logits.softmax(dim=-1)

    def forward(
        self,
        visual_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        *,
        visual_validity: torch.Tensor | None = None,
        action_validity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = visual_tokens.shape[0]
        x = self.shared_queries.to(dtype=visual_tokens.dtype).expand(bsz, -1, -1)
        visual_context, visual_padding = self._prepare_source(visual_tokens, visual_validity)
        action_context, action_padding = self._prepare_source(action_tokens, action_validity)

        for layer_idx, layer in enumerate(self.layers):
            query = layer["norm_q"](x)
            visual_kv = layer["visual_norm_kv"](visual_context)
            action_kv = layer["action_norm_kv"](action_context)
            visual_delta, _ = layer["visual_attn"](
                query=query,
                key=visual_kv,
                value=visual_kv,
                key_padding_mask=visual_padding,
                need_weights=False,
            )
            action_delta, _ = layer["action_attn"](
                query=query,
                key=action_kv,
                value=action_kv,
                key_padding_mask=action_padding,
                need_weights=False,
            )
            gates = self.source_gate_probs()[layer_idx].to(dtype=x.dtype)
            x = x + gates[0] * visual_delta + gates[1] * action_delta
            x = x + layer["ffn"](layer["norm_ffn"](x))
        return self.output_norm(x)
