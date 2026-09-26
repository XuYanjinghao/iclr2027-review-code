"""Conditioning blocks for the V3 latent-action flow policy."""

from __future__ import annotations

import torch
import torch.nn as nn
from timm.models.vision_transformer import Mlp

from models.rdt.blocks import CrossAttention, DexRmsNorm, TimestepEmbedder
from models.rotary import RotarySelfAttention


class AdaptiveRMSNorm(nn.Module):
    """RMS-normalize tokens and apply a sample-wise affine modulation."""

    def __init__(self, hidden_dim: int, *, eps: float = 1e-6):
        super().__init__()
        self.norm = DexRmsNorm(hidden_dim, eps=eps)

    def forward(
        self,
        x: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        if shift.ndim != 2 or scale.shape != shift.shape or shift.shape != (x.shape[0], x.shape[-1]):
            raise ValueError(
                "AdaptiveRMSNorm modulation must be [B,D] matching x; "
                f"got x={tuple(x.shape)}, shift={tuple(shift.shape)}, scale={tuple(scale.shape)}"
            )
        return self.norm(x) * (1.0 + scale[:, None, :]) + shift[:, None, :]


class StateConditionAdapter(nn.Module):
    """Encode the current robot state without creating a sequence token."""

    def __init__(self, state_dim: int, hidden_dim: int):
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.invalidity_projection = nn.Linear(self.state_dim, self.hidden_dim, bias=False)
        nn.init.zeros_(self.invalidity_projection.weight)

    def forward(
        self,
        state: torch.Tensor,
        validity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if state.ndim != 2 or state.shape[-1] != self.state_dim:
            raise ValueError(f"state must be [B,{self.state_dim}], got {tuple(state.shape)}")
        if validity is None:
            validity = torch.ones_like(state, dtype=torch.bool)
        else:
            validity = validity.to(device=state.device).bool()
            if validity.shape != state.shape:
                raise ValueError(f"state validity must be {tuple(state.shape)}, got {tuple(validity.shape)}")
        masked_state = state * validity.to(dtype=state.dtype)
        invalidity = (~validity).to(dtype=state.dtype)
        return self.net(masked_state) + self.invalidity_projection(invalidity)


class GlobalConditionFusion(nn.Module):
    """Fuse state and flow-time embeddings into block modulation context."""

    def __init__(self, hidden_dim: int, *, frequency_embedding_size: int = 256):
        super().__init__()
        self.time_embedder = TimestepEmbedder(
            hidden_dim,
            frequency_embedding_size=frequency_embedding_size,
            dtype=torch.float32,
        )
        self.fusion = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, state_embedding: torch.Tensor, flow_time: torch.Tensor) -> torch.Tensor:
        if flow_time.ndim != 1 or flow_time.shape[0] != state_embedding.shape[0]:
            raise ValueError(
                f"flow_time must be [B], got {tuple(flow_time.shape)} for B={state_embedding.shape[0]}"
            )
        time_embedding = self.time_embedder(flow_time).to(dtype=state_embedding.dtype)
        return self.fusion(torch.cat([state_embedding, time_embedding], dim=-1))


class V3LatentDiTBlock(nn.Module):
    """Action-only self-attention with dense visual cross-attention."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        *,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 6 * self.hidden_dim),
        )
        self.ada_attn = AdaptiveRMSNorm(self.hidden_dim)
        self.self_attn = RotarySelfAttention(
            dim=self.hidden_dim,
            num_heads=int(num_heads),
            qkv_bias=True,
            qk_norm=True,
            norm_layer=DexRmsNorm,
            attn_drop=float(dropout),
            proj_drop=float(dropout),
        )
        self.cross_norm = DexRmsNorm(self.hidden_dim, eps=1e-6)
        self.visual_norm = DexRmsNorm(self.hidden_dim, eps=1e-6)
        self.cross_attn = CrossAttention(
            self.hidden_dim,
            num_heads=int(num_heads),
            qkv_bias=True,
            qk_norm=True,
            norm_layer=DexRmsNorm,
            attn_drop=float(dropout),
            proj_drop=float(dropout),
        )
        self.ada_ffn = AdaptiveRMSNorm(self.hidden_dim)
        self.ffn = Mlp(
            in_features=self.hidden_dim,
            hidden_features=int(self.hidden_dim * float(mlp_ratio)),
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=float(dropout),
        )
        # AdaLN-Zero initialization keeps the trainable residual branches close
        # to identity while leaving visual cross-attention available immediately.
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def prepare_visual_condition(
        self, visual_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cross_attn.prepare_condition(self.visual_norm(visual_tokens))

    def forward(
        self,
        x: torch.Tensor,
        visual_tokens: torch.Tensor,
        global_condition: torch.Tensor,
        *,
        token_positions: torch.Tensor,
        latent_validity: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
        prepared_visual_condition: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn = (
            self.modulation(global_condition).chunk(6, dim=-1)
        )
        attention_mask = latent_validity.bool() if latent_validity is not None else None
        attended = self.self_attn(
            self.ada_attn(x, shift_attn, scale_attn),
            token_positions=token_positions,
            attention_mask=attention_mask,
        )
        x = x + torch.tanh(gate_attn)[:, None, :] * attended
        cross_condition = (
            self.visual_norm(visual_tokens)
            if prepared_visual_condition is None
            else visual_tokens
        )
        x = x + self.cross_attn(
            self.cross_norm(x),
            cross_condition,
            visual_mask,
            projected_condition=prepared_visual_condition,
        )
        x = x + torch.tanh(gate_ffn)[:, None, :] * self.ffn(
            self.ada_ffn(x, shift_ffn, scale_ffn)
        )
        if latent_validity is not None:
            x = x * latent_validity.unsqueeze(-1).to(dtype=x.dtype)
        return x
