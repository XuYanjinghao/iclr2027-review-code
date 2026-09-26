"""Runner interface for reusable inference backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from dex_runtime.infra.contracts.action_contract import DEFAULT_ACTION_CONTRACT, ActionContract
from dex_runtime.infra.contracts.observation_contract import Observation


@dataclass(frozen=True)
class RunnerConfig:
    mode: str = "dummy"
    action_contract: ActionContract = DEFAULT_ACTION_CONTRACT
    device: str = "cuda"
    dummy_pattern: str = "zero"
    benchmark_id: str = "unknown"


@dataclass(frozen=True)
class RunnerHealth:
    mode: str
    device: str
    demo_encoded: bool
    demo_id: Optional[str]
    action_contract: ActionContract
    rtc_supported: bool = False


@dataclass(frozen=True)
class InferenceResult:
    action: np.ndarray
    action_contract: ActionContract
    model_action: np.ndarray | None = None
    message: str = ""


class RuntimeRunner(ABC):
    def __init__(self, config: RunnerConfig) -> None:
        self.config = config

    @abstractmethod
    def health(self) -> RunnerHealth:
        raise NotImplementedError

    @abstractmethod
    def encode_demo(self, *, demo_id: str, demo_path: Optional[str], metadata: Dict[str, Any]) -> str:
        raise NotImplementedError

    @abstractmethod
    def infer(self, observation: Observation) -> InferenceResult:
        raise NotImplementedError

    @property
    def rtc_supported(self) -> bool:
        """Whether this backend supports inference-time PI RTC guidance."""
        return False

    def infer_strict(
        self,
        observation: Observation,
        *,
        previous_action_chunk: np.ndarray,
        inference_delay: int,
        execute_horizon: int,
        prefix_attention_schedule: str = "exp",
        max_guidance_weight: float = 5.0,
    ) -> InferenceResult:
        raise RuntimeError("runner does not implement strict RTC inference")

    @abstractmethod
    def reset_episode(self) -> None:
        raise NotImplementedError
