"""Typed sample containers for the v2 latent-action path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class IntentDemoBatch:
    visual_features: torch.Tensor | None
    action: torch.Tensor | None
    valid_mask: torch.Tensor | None = None
    vision_attention_mask: torch.Tensor | None = None
    camera_valid_mask: torch.Tensor | None = None
    fused_tokens: torch.Tensor | None = None
    fused_token_validity: torch.Tensor | None = None


@dataclass(frozen=True)
class ActorContextBatch:
    visual_features: torch.Tensor | None
    proprio: torch.Tensor
    current_t: int | torch.Tensor
    visual_start_t: int | torch.Tensor
    visual_end_t: int | torch.Tensor
    proprio_t: int | torch.Tensor
    robot_id: Sequence[str] | torch.Tensor | None = None
    valid_mask: torch.Tensor | None = None
    vision_attention_mask: torch.Tensor | None = None
    camera_valid_mask: torch.Tensor | None = None
    fused_tokens: torch.Tensor | None = None
    fused_token_validity: torch.Tensor | None = None


@dataclass(frozen=True)
class TargetFutureBatch:
    action: torch.Tensor
    action_start_t: int | torch.Tensor
    action_end_t: int | torch.Tensor
    valid_mask: torch.Tensor | None = None
    visual_features: torch.Tensor | None = None
    visual_start_t: int | torch.Tensor | None = None
    visual_end_t: int | torch.Tensor | None = None
    vision_attention_mask: torch.Tensor | None = None
    camera_valid_mask: torch.Tensor | None = None
    fused_tokens: torch.Tensor | None = None
    fused_token_validity: torch.Tensor | None = None
