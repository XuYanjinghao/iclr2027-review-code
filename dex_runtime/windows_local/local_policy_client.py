"""Local policy client with the same surface as the HTTP DexJoCo bridge client."""

from __future__ import annotations

import tempfile
from dataclasses import replace
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from infer.policy import PolicyBackendConfig, create_policy_backend

from dex_runtime.infra.contracts.action_contract import ActionContract, ROBOT_DOF
from dex_runtime.infra.contracts.observation_contract import Observation
from dex_runtime.infra.runners.base import RunnerConfig, RuntimeRunner
from dex_runtime.infra.runners.dummy_runner import DummyRunner
from dex_runtime.infra.runners.policy_runner import PolicyRunner
from dex_runtime.infra.server.action_chunk_manager import ActionChunkManager
from dex_runtime.infra.server.official_dp_action_chunk_manager import (
    OfficialDPActionChunkManager,
    OfficialDPActionChunkManagerConfig,
)
from dex_runtime.infra.server.strict_action_chunk_manager import StrictActionChunkManager, StrictActResult

from .http_policy_client import (
    ACTION_DOF,
    ACTION_SPACE,
    ActResult,
    DexJoCoRequestSpec,
    ObserveResult,
)


DEFAULT_CHECKPOINT = str(Path(__file__).resolve().parents[2] / "checkpoints" / "checkpoint_epoch_3.pth")
DEFAULT_MODEL_CONFIG = "infer/configs/train/v2_stage2_direct_state_latent_space_raw_video.yaml"
DEFAULT_STATS = ""


class DexJoCoLocalPolicyClient:
    """Run the Dex policy in-process and expose health/encode/infer/act/observe."""

    def __init__(
        self,
        *,
        runner_mode: str = "v2_stage2",
        config_path: str = DEFAULT_MODEL_CONFIG,
        checkpoint_path: str = DEFAULT_CHECKPOINT,
        stats_path: str | None = DEFAULT_STATS,
        latent_stats_path: str | None = None,
        device: str = "cuda",
        use_amp: bool = True,
        platform_id: str = "dexjoco_windows",
        benchmark_id: str = "dexjoco",
        visual_mode: str = "synthetic",
        synthetic_visual_shape: tuple[int, int, int] = (3, 16, 1024),
        allow_synthetic_demo: bool = False,
        trust_legacy_checkpoint_normalizer: bool = False,
        allow_mismatched_checkpoint_normalizer: bool = False,
        policy_hz: float = 20.0,
        controller_hz: float = 50.0,
        strict_safety_margin_ms: float = 40.0,
        rtc_execute_horizon: int = 12,
        max_rtc_delay_steps: int = 12,
        rtc_prefix_attention_schedule: str = "exp",
        rtc_max_guidance_weight: float = 5.0,
        official_dp_replan_ratio: float = 0.5,
    ) -> None:
        self.platform_id = platform_id
        self.benchmark_id = benchmark_id
        self.visual_mode = visual_mode
        self.synthetic_visual_shape = synthetic_visual_shape
        self.allow_synthetic_demo = bool(allow_synthetic_demo)
        self.runner = self._build_runner(
            runner_mode=runner_mode,
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            stats_path=stats_path,
            latent_stats_path=latent_stats_path,
            device=device,
            use_amp=use_amp,
            trust_legacy_checkpoint_normalizer=trust_legacy_checkpoint_normalizer,
            allow_mismatched_checkpoint_normalizer=allow_mismatched_checkpoint_normalizer,
        )
        self.required_observation_history_steps = int(
            getattr(getattr(self.runner, "backend", None), "required_observation_history_steps", 1)
        )
        self.supports_multicamera_rgb = True
        self.expected_camera_names = self._runner_camera_names()
        self.action_manager = ActionChunkManager(self.runner)
        from dex_runtime.infra.server.strict_action_chunk_manager import StrictActionChunkManagerConfig
        self.strict_action_manager = StrictActionChunkManager(
            self.runner,
            StrictActionChunkManagerConfig(
                policy_hz=float(policy_hz),
                controller_hz=float(controller_hz),
                safety_margin_ms=float(strict_safety_margin_ms),
                rtc_execute_horizon=int(rtc_execute_horizon),
                max_rtc_delay_steps=int(max_rtc_delay_steps),
                rtc_prefix_attention_schedule=str(rtc_prefix_attention_schedule),
                rtc_max_guidance_weight=float(rtc_max_guidance_weight),
            ),
        )
        self.official_dp_action_manager = (
            OfficialDPActionChunkManager(
                self.runner,
                OfficialDPActionChunkManagerConfig(
                    controller_hz=float(controller_hz),
                    replan_ratio=float(official_dp_replan_ratio),
                ),
            )
            if int(self.runner.config.action_contract.dof) in {22, 44}
            else None
        )
        self._synthetic_demo_path: Path | None = None

    def health(self) -> dict[str, Any]:
        h = self.runner.health()
        contract = h.action_contract
        return {
            "status": "ok",
            "time": time.time(),
            "runner_mode": h.mode,
            "demo_encoded": h.demo_encoded,
            "demo_id": h.demo_id,
            "action_space": contract.action_space,
            "horizon": contract.horizon,
            "dof": contract.dof,
            "normalized": contract.normalized,
            "device": h.device,
            "rtc_supported": bool(h.rtc_supported),
        }

    def validate_health(self) -> dict[str, Any]:
        health = self.health()
        contract = self.runner.health().action_contract
        expected = {
            "status": "ok",
            "action_space": contract.action_space,
            "dof": contract.dof,
            "normalized": False,
        }
        for key, value in expected.items():
            if health.get(key) != value:
                raise ValueError(f"health[{key!r}] must be {value!r}, got {health.get(key)!r}")
        if int(health.get("horizon", 0)) < 1:
            raise ValueError(f"health['horizon'] must be positive, got {health.get('horizon')!r}")
        return health

    def reset_episode(self) -> dict[str, str]:
        self.runner.reset_episode()
        self.action_manager.reset()
        self.strict_action_manager.reset()
        if self.official_dp_action_manager is not None:
            self.official_dp_action_manager.reset()
        return {"status": "ok", "message": "episode state reset"}

    def encode_demo(
        self,
        demo_id: str,
        demo_path: str | None,
        *,
        task_id: str,
        episode_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        resolved_demo = self._resolve_demo_path(demo_path)
        message = self.runner.encode_demo(
            demo_id=demo_id,
            demo_path=resolved_demo,
            metadata=self._metadata(task_id=task_id, episode_id=episode_id, extra=metadata),
        )
        self.action_manager.reset()
        if self.official_dp_action_manager is not None:
            self.official_dp_action_manager.reset()
        return {"status": "ok", "demo_id": demo_id, "message": message, "z_intent_ready": True}

    def infer(
        self,
        *,
        spec: DexJoCoRequestSpec,
        proprio_d324: np.ndarray | list[float],
        rgb: np.ndarray | Mapping[str, np.ndarray] | None = None,
        visual_features: np.ndarray | None = None,
        vision_attention_mask: np.ndarray | list[bool] | None = None,
        camera_valid_mask: np.ndarray | list[bool] | None = None,
        image_rgb_history: np.ndarray | None = None,
        history_steps: np.ndarray | None = None,
        history_valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        obs = self._observation(
            spec=spec,
            proprio_d324=proprio_d324,
            rgb=rgb,
            visual_features=visual_features,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
        )
        if image_rgb_history is not None:
            obs = replace(
                obs, image_rgb_history=np.asarray(image_rgb_history, dtype=np.uint8),
                history_steps=np.asarray(history_steps, dtype=np.int64),
                history_valid_mask=np.asarray(history_valid_mask, dtype=bool),
            )
        result = self.runner.infer(obs)
        action = np.asarray(result.action, dtype=np.float32)
        contract = result.action_contract
        if action.shape != (contract.horizon, contract.dof):
            raise ValueError(
                "local infer action must match the backend action contract "
                f"{contract.shape()}, got {action.shape}"
            )
        return action

    def act(
        self,
        *,
        spec: DexJoCoRequestSpec,
        proprio_d324: np.ndarray | list[float],
        rgb: np.ndarray | Mapping[str, np.ndarray] | None = None,
        visual_features: np.ndarray | None = None,
        vision_attention_mask: np.ndarray | list[bool] | None = None,
        camera_valid_mask: np.ndarray | list[bool] | None = None,
        return_horizon: int = 4,
        last_executed_step: int | None = None,
    ) -> ActResult:
        obs = self._observation(
            spec=spec,
            proprio_d324=proprio_d324,
            rgb=rgb,
            visual_features=visual_features,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
        )
        result = self.action_manager.act(
            obs,
            return_horizon=return_horizon,
            last_executed_step=last_executed_step,
        )
        return ActResult(
            actions=np.asarray(result.actions, dtype=np.float32),
            chunk_id=result.chunk_id,
            buffer_remaining=result.buffer_remaining,
            source=result.source,
            recommended_return_horizon=result.recommended_return_horizon,
            message=result.message,
            latency_ms=None,
            runner_mode=self.runner.health().mode,
        )

    def observe(
        self,
        *,
        spec: DexJoCoRequestSpec,
        proprio_d324: np.ndarray | list[float],
        rgb: np.ndarray | Mapping[str, np.ndarray] | None = None,
        visual_features: np.ndarray | None = None,
        vision_attention_mask: np.ndarray | list[bool] | None = None,
        camera_valid_mask: np.ndarray | list[bool] | None = None,
        last_executed_step: int | None = None,
    ) -> ObserveResult:
        obs = self._observation(
            spec=spec,
            proprio_d324=proprio_d324,
            rgb=rgb,
            visual_features=visual_features,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
        )
        result = self.action_manager.observe(obs, last_executed_step=last_executed_step)
        return ObserveResult(
            buffer_remaining=result.buffer_remaining,
            prefetch_started=result.prefetch_started,
            inflight=result.inflight,
            chunk_id=result.chunk_id,
            recommended_return_horizon=result.recommended_return_horizon,
            message=result.message,
            runner_mode=self.runner.health().mode,
        )

    def act_strict(self, *, spec: DexJoCoRequestSpec, sim_step: int, execution_mode: str,
                   proprio_d324, rgb=None, visual_features=None, vision_attention_mask=None,
                   camera_valid_mask=None, return_horizon: int = 0,
                   last_executed_sim_step=None, last_executed_policy_step=None) -> StrictActResult:
        obs = self._observation(spec=spec, proprio_d324=proprio_d324, rgb=rgb,
                                visual_features=visual_features,
                                vision_attention_mask=vision_attention_mask,
                                camera_valid_mask=camera_valid_mask)
        manager = self.official_dp_action_manager if execution_mode == "official_dp" else self.strict_action_manager
        if manager is None:
            raise ValueError("official_dp requires native 22D/44D robot actions")
        result = manager.act(
            obs, sim_step=sim_step, policy_step=spec.step,
            timestamp=float(obs.timestamp if obs.timestamp is not None else time.time()), return_horizon=return_horizon,
            last_executed_sim_step=last_executed_sim_step,
            last_executed_policy_step=last_executed_policy_step,
            execution_mode=execution_mode,
        )
        return result

    def observe_strict(self, *, spec: DexJoCoRequestSpec, sim_step: int, execution_mode: str,
                       proprio_d324, rgb=None, visual_features=None, vision_attention_mask=None,
                       camera_valid_mask=None, last_executed_sim_step=None,
                       last_executed_policy_step=None):
        obs = self._observation(spec=spec, proprio_d324=proprio_d324, rgb=rgb,
                                visual_features=visual_features,
                                vision_attention_mask=vision_attention_mask,
                                camera_valid_mask=camera_valid_mask)
        manager = self.official_dp_action_manager if execution_mode == "official_dp" else self.strict_action_manager
        if manager is None:
            raise ValueError("official_dp requires native 22D/44D robot actions")
        return manager.observe(
            obs, sim_step=sim_step, policy_step=spec.step,
            timestamp=float(obs.timestamp if obs.timestamp is not None else time.time()),
            last_executed_sim_step=last_executed_sim_step,
            last_executed_policy_step=last_executed_policy_step,
            execution_mode=execution_mode,
        )

    def _build_runner(
        self,
        *,
        runner_mode: str,
        config_path: str,
        checkpoint_path: str,
        stats_path: str | None,
        latent_stats_path: str | None,
        device: str,
        use_amp: bool,
        trust_legacy_checkpoint_normalizer: bool,
        allow_mismatched_checkpoint_normalizer: bool,
    ) -> RuntimeRunner:
        # PolicyRunner replaces this legacy fallback geometry with the values
        # reported by the loaded backend/checkpoint.
        native = runner_mode == "dexjoco_dp_t_native44"
        contract = ActionContract(
            action_space=ROBOT_DOF if native else ACTION_SPACE,
            horizon=50,
            dof=44 if native else ACTION_DOF,
            normalized=False,
        )
        cfg = RunnerConfig(
            mode=runner_mode,
            action_contract=contract,
            device=device,
            dummy_pattern="zero",
            benchmark_id=self.benchmark_id,
        )
        if runner_mode == "dummy":
            return DummyRunner(cfg)
        backend = create_policy_backend(
            PolicyBackendConfig(
                mode=runner_mode,
                device=device,
                config_path=config_path,
                checkpoint_path=checkpoint_path,
                stats_path=stats_path,
                latent_stats_path=latent_stats_path,
                use_amp=use_amp,
                allow_missing_action_normalizer_metadata=trust_legacy_checkpoint_normalizer,
                allow_mismatched_action_normalizer_metadata=(
                    allow_mismatched_checkpoint_normalizer
                ),
            )
        )
        return PolicyRunner(cfg, backend)

    def _observation(
        self,
        *,
        spec: DexJoCoRequestSpec,
        proprio_d324: np.ndarray | list[float],
        rgb: np.ndarray | Mapping[str, np.ndarray] | None,
        visual_features: np.ndarray | None,
        vision_attention_mask: np.ndarray | list[bool] | None,
        camera_valid_mask: np.ndarray | list[bool] | None,
    ) -> Observation:
        backend = getattr(self.runner, "backend", None)
        status = backend.health() if backend is not None else None
        proprio_dim = int(getattr(status, "proprio_dim", None) or ACTION_DOF)
        proprio = _validate_vector(proprio_d324, "proprio", proprio_dim)
        features = None if visual_features is None else np.asarray(visual_features, dtype=np.float32)
        image_rgb = None
        inferred_camera_mask = camera_valid_mask
        if features is None and self.visual_mode == "synthetic":
            if not _is_dummy_mode(self.runner.health().mode) and not self.allow_synthetic_demo:
                raise ValueError(
                    "Synthetic actor visual input is disabled for local non-dummy evaluation. "
                    "Use --visual-mode rgb for full evaluation, or --allow-synthetic-demo only for smoke tests."
                )
            features = np.zeros(self.synthetic_visual_shape, dtype=np.float32)
        elif features is None and self.visual_mode == "rgb":
            image_rgb, inferred_camera_mask = self._prepare_rgb_input(rgb, camera_valid_mask)
        metadata = self._metadata(task_id=spec.task_id, episode_id=spec.episode_id, extra=spec.metadata)
        return Observation(
            robot_id=spec.robot_id,
            platform_id=self.platform_id,
            step=int(spec.step),
            proprio=proprio,
            image_rgb=image_rgb,
            visual_features=features,
            vision_attention_mask=None
            if vision_attention_mask is None
            else np.asarray(vision_attention_mask, dtype=bool).reshape(-1),
            camera_valid_mask=(
                None if inferred_camera_mask is None else np.asarray(inferred_camera_mask, dtype=bool).reshape(-1)
            ),
            timestamp=float((spec.metadata or {}).get("controller_timestamp", time.time())),
            metadata=metadata,
        )

    def _runner_camera_names(self) -> list[str]:
        backend = getattr(self.runner, "backend", None)
        status = backend.health() if backend is not None else None
        camera_names = getattr(status, "camera_names", None)
        if camera_names:
            return [str(name) for name in camera_names]
        return ["first_person"]

    def _prepare_rgb_input(
        self,
        rgb: np.ndarray | Mapping[str, np.ndarray] | None,
        camera_valid_mask: np.ndarray | list[bool] | None,
    ) -> tuple[np.ndarray | None, np.ndarray | list[bool] | None]:
        if rgb is None:
            return None, camera_valid_mask
        if isinstance(rgb, Mapping):
            return _rgb_stack_from_mapping(rgb, self.expected_camera_names)
        array = np.asarray(rgb)
        if array.ndim == 4:
            inferred = camera_valid_mask
            if inferred is None:
                inferred = np.ones(array.shape[0], dtype=bool)
            return array, inferred
        return array, camera_valid_mask

    def _metadata(
        self,
        *,
        task_id: str,
        episode_id: str | None,
        extra: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {"benchmark_id": self.benchmark_id, "task_id": task_id}
        if episode_id is not None:
            metadata["episode_id"] = episode_id
        if extra:
            metadata.update(dict(extra))
        return metadata

    def _resolve_demo_path(self, demo_path: str | None) -> str | None:
        if demo_path and str(demo_path).lower() not in {"synthetic", "smoke"}:
            return str(demo_path)
        if _is_dummy_mode(self.runner.health().mode):
            return demo_path
        if not self.allow_synthetic_demo:
            raise ValueError(
                "Synthetic intent demo is disabled for local non-dummy evaluation. "
                "Pass a real --demo-path such as D:\\code\\processed_data, or use "
                "--allow-synthetic-demo only for smoke tests."
            )
        if self._synthetic_demo_path is None:
            path = Path(tempfile.gettempdir()) / "dex_runtime_synthetic_intent_demo.npz"
            contract = self.runner.health().action_contract
            _write_synthetic_demo_npz(path, horizon=contract.horizon, dof=contract.dof)
            self._synthetic_demo_path = path
        return str(self._synthetic_demo_path)


def _write_synthetic_demo_npz(path: Path, *, horizon: int, dof: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        intent_vision_features=np.zeros((1, 1, 1024), dtype=np.float32),
        intent_action=np.zeros((horizon, dof), dtype=np.float32),
        intent_valid_mask=np.ones((horizon, dof), dtype=np.float32),
        intent_fused_tokens=np.zeros((256, 512), dtype=np.float32),
        intent_fused_token_validity=np.ones((256,), dtype=bool),
    )


def _is_dummy_mode(mode: str) -> bool:
    return str(mode).startswith("dummy")


def _validate_vector(value: np.ndarray | list[float], name: str, length: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape [{length}], got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


_CAMERA_ALIASES: dict[str, tuple[str, ...]] = {
    "first_person": ("first_person", "base", "front", "ego", "ego_right", "random_camera"),
    "wrist_left": ("wrist_left", "left_wrist", "handcam_rgb_left"),
    "wrist_right": ("wrist_right", "right_wrist", "handcam_rgb_right"),
    "exterior": ("exterior", "external", "side", "third_person"),
}


def _rgb_stack_from_mapping(
    frames_by_name: Mapping[str, np.ndarray],
    camera_names: list[str],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    names = [str(name) for name in (camera_names or ["first_person"])]
    available: dict[str, np.ndarray] = {}
    for key, value in frames_by_name.items():
        try:
            available[str(key)] = _validate_rgb_frame(value, name=str(key))
        except ValueError:
            continue

    template = next(iter(available.values()), None)
    if template is None:
        return None, None

    frames: list[np.ndarray] = []
    mask: list[bool] = []
    for name in names:
        frame = _lookup_camera_frame(available, name)
        if frame is None:
            frames.append(np.zeros_like(template))
            mask.append(False)
        else:
            frames.append(frame)
            mask.append(True)
    return np.stack(frames, axis=0).astype(np.uint8, copy=False), np.asarray(mask, dtype=bool)


def _lookup_camera_frame(frames_by_name: Mapping[str, np.ndarray], camera_name: str) -> np.ndarray | None:
    candidates = (camera_name, *_CAMERA_ALIASES.get(str(camera_name), ()))
    for candidate in candidates:
        if candidate in frames_by_name:
            return frames_by_name[candidate]
    return None


def _validate_rgb_frame(value: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"{name} must have shape [H,W,3], got {array.shape}")
    if array.dtype != np.uint8:
        raise ValueError(f"{name} must have dtype uint8, got {array.dtype}")
    return np.ascontiguousarray(array)
