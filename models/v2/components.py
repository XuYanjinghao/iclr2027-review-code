"""Compatibility exports for v2 components.

The implementation now lives in focused modules (`action`, `visual`, `fusion`,
`actor`, `losses`). This file remains as a stable import surface for tests and
older code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .action import UnifiedActionDecoder, UnifiedActionEncoder
from .alignment import MaskedMAPPool, SigLIPVideoActionAlignment, VideoActionMatchingHead
from .actor import ActorConditionEncoder
from .fusion import SharedQueryFusion, SourceBalancedSharedQueryFusion, VisualActionFusion
from .losses import (
    expand_valid_mask,
    masked_mse,
    masked_smooth_l1,
    temporal_smooth_loss,
    temporal_velocity_smooth_l1,
)
from .qformer import ConditionMLP, ConditionQFormer
from .visual import VJEPAMaskGenerator, VisualFeatureDecoder, VisualTokenPooler, VisualTokenProjector


@dataclass(frozen=True)
class Stage1Outputs:
    fused_tokens: torch.Tensor
    action_pred: torch.Tensor
    visual_pred: Optional[torch.Tensor] = None


__all__ = [
    "ActorConditionEncoder",
    "ConditionMLP",
    "ConditionQFormer",
    "MaskedMAPPool",
    "SigLIPVideoActionAlignment",
    "Stage1Outputs",
    "SharedQueryFusion",
    "SourceBalancedSharedQueryFusion",
    "UnifiedActionDecoder",
    "UnifiedActionEncoder",
    "VJEPAMaskGenerator",
    "VisualActionFusion",
    "VisualFeatureDecoder",
    "VisualTokenPooler",
    "VisualTokenProjector",
    "VideoActionMatchingHead",
    "expand_valid_mask",
    "masked_mse",
    "masked_smooth_l1",
    "temporal_smooth_loss",
    "temporal_velocity_smooth_l1",
]
