"""Observation contract used by inference runners."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass(frozen=True)
class Observation:
    robot_id: str
    platform_id: str
    step: int
    proprio: np.ndarray
    image_rgb: Optional[np.ndarray] = None
    visual_features: Optional[np.ndarray] = None
    vision_attention_mask: Optional[np.ndarray] = None
    camera_valid_mask: Optional[np.ndarray] = None
    proprio_history: Optional[np.ndarray] = None
    image_rgb_history: Optional[np.ndarray] = None
    visual_features_history: Optional[np.ndarray] = None
    history_valid_mask: Optional[np.ndarray] = None
    history_steps: Optional[np.ndarray] = None
    timestamp: Optional[float] = None
    metadata: Dict[str, Any] | None = None
