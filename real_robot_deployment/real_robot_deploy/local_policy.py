from __future__ import annotations

import os
import time
from typing import Any

import numpy as np

from .cameras import CAMERA_ORDER
from .config import PACKAGE_ROOT, resolve_path
from .runtime import activate_runtime_source


class LocalStage2Policy:
    """In-process V3 Stage2 inference; no inference server or image transport."""

    def __init__(self, config: dict[str, Any]) -> None:
        # The training stack contains a few visual-encoder paths interpreted
        # against cwd. Pin cwd to the portable bundle so relocation is safe.
        os.chdir(PACKAGE_ROOT)
        activate_runtime_source(config)
        from infer.policy.base import PolicyBackendConfig
        from infer.policy.v3_stage2 import V3Stage2PolicyBackend

        model = config["model"]
        backend_config = PolicyBackendConfig(
            mode="v3_stage2",
            device=str(model.get("device", "cuda")),
            config_path=str(resolve_path(config, model["config_path"])),
            checkpoint_path=str(resolve_path(config, model["checkpoint_path"])),
            stats_path=(
                str(resolve_path(config, model["action_stats_path"]))
                if model.get("action_stats_path") else None
            ),
            latent_stats_path=(
                str(resolve_path(config, model["latent_stats_path"]))
                if model.get("latent_stats_path") else None
            ),
            use_amp=bool(model.get("use_amp", True)),
        )
        self.backend = V3Stage2PolicyBackend(backend_config)
        status = self.backend.health()
        expected = tuple(CAMERA_ORDER)
        if status.action_dim != 324 or status.proprio_dim != 324:
            raise RuntimeError(f"model must use D324 state/action, got {status}")
        if status.action_horizon != 30:
            raise RuntimeError(f"model must predict a 30-frame window, got {status.action_horizon}")
        if tuple(status.camera_names) != expected:
            raise RuntimeError(
                f"camera contract mismatch: checkpoint={status.camera_names}, deployment={expected}"
            )

    def start_episode(self, *, episode_id: str, task_id: str) -> None:
        self.backend.reset_episode()
        self.backend.encode_demo(
            demo_id=episode_id,
            demo_path=None,
            metadata={"task_id": task_id, "deployment": "real_robot_local"},
        )

    def predict(
        self, *, step: int, state_d324: np.ndarray, rgb_by_camera: list[np.ndarray]
    ) -> np.ndarray:
        from infer.policy.base import PolicyObservation

        state = np.asarray(state_d324, dtype=np.float32).reshape(-1)
        images = np.asarray(rgb_by_camera, dtype=np.uint8)
        if state.shape != (324,) or not np.all(np.isfinite(state)):
            raise ValueError("state_d324 must contain 324 finite values")
        if images.shape != (3, 384, 384, 3):
            raise ValueError(f"images must be [3,384,384,3], got {images.shape}")
        result = self.backend.predict(
            PolicyObservation(
                robot_id="kuka_dual_dexhand",
                platform_id="kuka_iiwa_dexhand_real",
                step=int(step),
                proprio=state,
                image_rgb=images,
                camera_valid_mask=np.ones(3, dtype=bool),
                timestamp=time.time(),
            )
        )
        action = np.asarray(result.action, dtype=np.float32)
        if action.shape != (30, 324) or not np.all(np.isfinite(action)):
            raise RuntimeError(f"invalid local policy output: {action.shape}")
        return action
