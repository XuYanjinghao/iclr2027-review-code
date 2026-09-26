"""Dummy runner for network and control-loop validation."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from dex_runtime.infra.contracts.observation_contract import Observation
from dex_runtime.infra.runners.base import InferenceResult, RunnerConfig, RunnerHealth, RuntimeRunner


class DummyRunner(RuntimeRunner):
    def __init__(self, config: RunnerConfig) -> None:
        super().__init__(config)
        self._demo_id: Optional[str] = None

    def health(self) -> RunnerHealth:
        return RunnerHealth(
            mode=f"dummy:{self.config.dummy_pattern}",
            device="cpu",
            demo_encoded=self._demo_id is not None,
            demo_id=self._demo_id,
            action_contract=self.config.action_contract,
        )

    def encode_demo(self, *, demo_id: str, demo_path: Optional[str], metadata: Dict[str, Any]) -> str:
        self._demo_id = demo_id
        return f"demo {demo_id} encoded by dummy runner"

    def infer(self, observation: Observation) -> InferenceResult:
        if self._demo_id is None:
            raise RuntimeError("demo is not encoded. Call /encode_demo first.")

        contract = self.config.action_contract
        action = np.zeros((contract.horizon, contract.dof), dtype=np.float32)
        if self.config.dummy_pattern == "sine":
            phase = float(observation.step) * 0.1
            t = np.arange(contract.horizon, dtype=np.float32)[:, None]
            d = np.arange(contract.dof, dtype=np.float32)[None, :]
            action = 0.05 * np.sin(phase + t * 0.15 + d * 0.01)
        return InferenceResult(action=action.astype(np.float32), action_contract=contract)

    def reset_episode(self) -> None:
        self._demo_id = None
