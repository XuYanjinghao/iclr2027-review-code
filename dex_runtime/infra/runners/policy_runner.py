"""Adapter from the runtime protocol to the model inference API."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Optional

from infer.policy import PolicyBackend, PolicyObservation

from dex_runtime.infra.contracts.action_contract import ActionContract
from dex_runtime.infra.contracts.observation_contract import Observation
from dex_runtime.infra.runners.base import (
    InferenceResult,
    RunnerConfig,
    RunnerHealth,
    RuntimeRunner,
)


class PolicyRunner(RuntimeRunner):
    """Expose an ``infer.policy`` backend through the runtime bridge interface."""

    def __init__(self, config: RunnerConfig, backend: PolicyBackend) -> None:
        action_contract = _backend_action_contract(config.action_contract, backend.health())
        super().__init__(replace(config, action_contract=action_contract))
        self.backend = backend
        self.action_contract = action_contract

    def health(self) -> RunnerHealth:
        status = self.backend.health()
        return RunnerHealth(
            mode=status.mode,
            device=status.device,
            demo_encoded=status.demo_encoded,
            demo_id=status.demo_id,
            action_contract=self.action_contract,
            rtc_supported=bool(status.rtc_supported),
        )

    @property
    def rtc_supported(self) -> bool:
        return bool(self.backend.health().rtc_supported)

    def infer_strict(
        self,
        observation: Observation,
        *,
        previous_action_chunk,
        inference_delay: int,
        execute_horizon: int,
        prefix_attention_schedule: str = "exp",
        max_guidance_weight: float = 5.0,
    ) -> InferenceResult:
        prediction = self.backend.predict_strict(
            _to_policy_observation(observation),
            previous_action_chunk=previous_action_chunk,
            inference_delay=inference_delay,
            execute_horizon=execute_horizon,
            prefix_attention_schedule=prefix_attention_schedule,
            max_guidance_weight=max_guidance_weight,
        )
        return InferenceResult(
            action=prediction.action,
            action_contract=self.action_contract,
            model_action=prediction.model_action,
            message=prediction.message,
        )

    def encode_demo(self, *, demo_id: str, demo_path: Optional[str], metadata: Dict[str, Any]) -> str:
        return self.backend.encode_demo(demo_id=demo_id, demo_path=demo_path, metadata=metadata)

    def infer(self, observation: Observation) -> InferenceResult:
        prediction = self.backend.predict(_to_policy_observation(observation))
        return InferenceResult(
            action=prediction.action,
            action_contract=self.action_contract,
            model_action=prediction.model_action,
            message=prediction.message,
        )

    def reset_episode(self) -> None:
        self.backend.reset_episode()


def _backend_action_contract(configured: ActionContract, status: Any) -> ActionContract:
    """Resolve model output geometry from the loaded backend/checkpoint."""
    horizon = status.action_horizon
    dof = status.action_dim
    if horizon is None:
        horizon = configured.horizon
    if dof is None:
        dof = configured.dof
    if int(horizon) < 1:
        raise ValueError(f"backend action_horizon must be positive, got {horizon}")
    if int(dof) < 1:
        raise ValueError(f"backend action_dim must be positive, got {dof}")
    return ActionContract(
        action_space=getattr(status, "action_space", None) or configured.action_space,
        horizon=int(horizon),
        dof=int(dof),
        normalized=configured.normalized,
    )


def _to_policy_observation(observation: Observation) -> PolicyObservation:
    return PolicyObservation(
        robot_id=observation.robot_id,
        platform_id=observation.platform_id,
        step=observation.step,
        proprio=observation.proprio,
        image_rgb=observation.image_rgb,
        visual_features=observation.visual_features,
        vision_attention_mask=observation.vision_attention_mask,
        camera_valid_mask=observation.camera_valid_mask,
        proprio_history=observation.proprio_history,
        image_rgb_history=observation.image_rgb_history,
        visual_features_history=observation.visual_features_history,
        history_valid_mask=observation.history_valid_mask,
        history_steps=observation.history_steps,
        timestamp=observation.timestamp,
        metadata=observation.metadata,
    )
