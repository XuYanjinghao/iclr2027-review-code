"""Legacy Stage-2 policy inference backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from infer.infer_stage2 import Stage2Inference, denormalize_action
from infer.policy.base import (
    PolicyBackend,
    PolicyBackendConfig,
    PolicyObservation,
    PolicyPrediction,
    PolicyStatus,
)
from infer.policy.demo_loader import LoadedDemo, load_demo
from infer.policy.proprio import load_stats, normalize_actor_proprio, require_legacy_stage2_stats
from infer.policy.session import SessionStore


class Stage2PolicyBackend(PolicyBackend):
    def __init__(self, config: PolicyBackendConfig) -> None:
        super().__init__(config)
        if not config.checkpoint_path:
            raise ValueError("stage2 runner requires checkpoint_path")
        self.store = SessionStore()
        self.stats = load_stats(config.stats_path)
        require_legacy_stage2_stats(self.stats, stats_path=config.stats_path)
        self.inference = Stage2Inference(
            config_path=config.config_path,
            checkpoint_path=config.checkpoint_path,
            device=config.device,
            use_amp=config.use_amp,
            intent_checkpoint_path=config.intent_checkpoint_path,
        )

    def health(self) -> PolicyStatus:
        state = self.store.get()
        common_cfg = dict(self.inference.config.get("common", {}))
        return PolicyStatus(
            mode="stage2",
            device=str(self.inference.device),
            demo_encoded=state.demo_encoded,
            demo_id=state.demo_id,
            action_horizon=int(
                common_cfg.get("pred_horizon", getattr(self.inference.model, "pred_horizon", 50))
            ),
            action_dim=int(common_cfg.get("action_dim", 324)),
        )

    def encode_demo(self, *, demo_id: str, demo_path: Optional[str], metadata: Dict[str, Any]) -> str:
        if not demo_path:
            raise ValueError("stage2 /encode_demo requires demo_path")
        demo = load_demo(demo_path, default_config=self.inference.config, task_id=metadata.get("task_id"))
        z_intent = self._encode_z_intent(demo)
        self.store.set_demo(
            demo_id=demo_id,
            demo_path=str(Path(demo_path)),
            z_intent=z_intent,
            demo_payload=demo,
            metadata={**metadata, **demo.metadata},
        )
        return f"demo {demo_id} encoded by stage2 runner"

    @torch.no_grad()
    def _encode_z_intent(self, demo: LoadedDemo) -> torch.Tensor:
        device = self.inference.device
        intent_img = demo.intent_vision_features.unsqueeze(0)
        intent_action = demo.intent_action.unsqueeze(0).to(device)
        intent_mask = None
        if demo.intent_valid_mask is not None:
            intent_mask = demo.intent_valid_mask.unsqueeze(0).to(device)
        intent_img = self.inference._normalize_chw_uint8(intent_img, device) if hasattr(
            self.inference, "_normalize_chw_uint8"
        ) else intent_img.to(device)
        # Stage2Inference exposes the extractor; normalization helper is module-level.
        if intent_img.dtype == torch.uint8:
            from infer.infer_stage2 import _normalize_chw_uint8

            intent_img = _normalize_chw_uint8(intent_img, device)
        intent_vision = self.inference._extract_intent_vision_features_chw(intent_img)
        return self.inference.model.encode_intent_condition(
            intent_vision,
            intent_action,
            intent_mask,
        )

    def predict(self, observation: PolicyObservation) -> PolicyPrediction:
        state = self.store.get()
        if not state.demo_encoded or state.z_intent is None:
            raise RuntimeError("demo is not encoded. Call /encode_demo first.")
        if observation.image_rgb is None:
            raise ValueError("stage2 runner requires image_b64/image_rgb for /infer")
        if self.stats is None:
            raise RuntimeError("stage2 runner requires stats_path to denormalize mano_d324 actions")

        action_norm = self._infer_normalized(observation, state.z_intent)
        action = denormalize_action(action_norm[0].detach().cpu(), self.stats).numpy()
        return PolicyPrediction(
            action=action.astype(np.float32),
        )

    @torch.no_grad()
    def _infer_normalized(self, observation: PolicyObservation, z_intent: torch.Tensor) -> torch.Tensor:
        from infer.infer_stage2 import _normalize_chw_uint8

        device = self.inference.device
        rgb = torch.as_tensor(observation.image_rgb, dtype=torch.uint8).permute(2, 0, 1).unsqueeze(0)
        actor_img = _normalize_chw_uint8(rgb, device)
        actor_vision = self.inference._extract_actor_vision_features_chw(actor_img)

        proprio = normalize_actor_proprio(observation.proprio, self.stats)
        actor_proprio = torch.as_tensor(proprio, dtype=torch.float32, device=device).reshape(1, 1, -1)

        actor_cond = self.inference.model.actor_condition(actor_vision, actor_proprio)
        vision_cond = actor_cond["vision_cond"]
        return self.inference.model.conditional_sample(
            z_intent.to(device),
            vision_cond,
            actor_proprio,
        )

    def reset_episode(self) -> None:
        self.store.reset()
