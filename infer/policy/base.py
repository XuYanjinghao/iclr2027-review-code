"""Stable interface between model inference and runtime integrations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass(frozen=True)
class PolicyBackendConfig:
    mode: str
    device: str = "cuda"
    config_path: str = "configs/train/stage2_vitra_config.yaml"
    checkpoint_path: Optional[str] = None
    intent_checkpoint_path: Optional[str] = None
    stats_path: Optional[str] = None
    latent_stats_path: Optional[str] = None
    use_amp: bool = True
    allow_missing_action_normalizer_metadata: bool = False
    allow_mismatched_action_normalizer_metadata: bool = False


@dataclass(frozen=True)
class PolicyObservation:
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


@dataclass(frozen=True)
class PolicyStatus:
    mode: str
    device: str
    demo_encoded: bool
    demo_id: Optional[str]
    camera_names: tuple[str, ...] = ()
    action_horizon: Optional[int] = None
    action_dim: Optional[int] = None
    action_space: Optional[str] = None
    proprio_dim: Optional[int] = None
    rtc_supported: bool = False


@dataclass(frozen=True)
class PolicyPrediction:
    action: np.ndarray
    model_action: Optional[np.ndarray] = None
    message: str = ""


class PolicyBackend(ABC):
    def __init__(self, config: PolicyBackendConfig) -> None:
        self.config = config

    @abstractmethod
    def health(self) -> PolicyStatus:
        raise NotImplementedError

    @abstractmethod
    def encode_demo(self, *, demo_id: str, demo_path: Optional[str], metadata: Dict[str, Any]) -> str:
        raise NotImplementedError

    @abstractmethod
    def predict(self, observation: PolicyObservation) -> PolicyPrediction:
        raise NotImplementedError

    @property
    def rtc_supported(self) -> bool:
        return bool(self.health().rtc_supported)

    def predict_strict(
        self,
        observation: PolicyObservation,
        *,
        previous_action_chunk: np.ndarray,
        inference_delay: int,
        execute_horizon: int,
        prefix_attention_schedule: str = "exp",
        max_guidance_weight: float = 5.0,
    ) -> PolicyPrediction:
        raise RuntimeError("policy backend does not implement strict RTC inference")

    @abstractmethod
    def reset_episode(self) -> None:
        raise NotImplementedError
