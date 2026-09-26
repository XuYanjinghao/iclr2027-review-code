"""Inference backend for the isolated DexJoCo DP-T baseline."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Deque, Dict, Mapping, Optional

import numpy as np
import torch

from dataset.action_preprocessing import (
    ACTION_DIM,
    HAND_DIM,
    action_norm_to_absolute,
    load_action_normalizer_stats,
    make_processed_action_sample,
    require_action_normalizer_stats,
)
from dataset.lerobot_dataset import resize_images_batch_vectorized
from models.baselines.dexjoco_dp import DexJoCoDiffusionTransformerPolicy
from train.common.config_loader import load_config

from infer.policy.base import (
    PolicyBackend,
    PolicyBackendConfig,
    PolicyObservation,
    PolicyPrediction,
    PolicyStatus,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _project_path(value: str | Path, *, config_path: str | Path | None = None) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    project_candidate = (PROJECT_ROOT / path).resolve()
    if project_candidate.exists() or config_path is None:
        return project_candidate
    return (Path(config_path).expanduser().resolve().parent / path).resolve()


def _runtime_hand_mask(values: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Infer the active single/dual-arm D324 blocks from absolute proprio."""
    rows = np.asarray(values, dtype=np.float32).reshape(-1, ACTION_DIM)
    left = np.any(np.abs(rows[:, :HAND_DIM]) > eps, axis=1, keepdims=True)
    right = np.any(np.abs(rows[:, HAND_DIM:]) > eps, axis=1, keepdims=True)
    return np.concatenate(
        [
            np.repeat(left.astype(np.float32), HAND_DIM, axis=1),
            np.repeat(right.astype(np.float32), HAND_DIM, axis=1),
        ],
        axis=1,
    )


def _select_causal_history(
    history: np.ndarray,
    *,
    current_step: int,
    desired_steps: list[int],
    row_steps: Optional[np.ndarray],
    fallback_shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(history)
    if values.shape[0] == 0:
        return (
            np.zeros((len(desired_steps), *fallback_shape), dtype=values.dtype),
            np.zeros(len(desired_steps), dtype=bool),
        )
    if row_steps is None:
        steps = np.arange(current_step - len(values) + 1, current_step + 1, dtype=np.int64)
    else:
        steps = np.asarray(row_steps, dtype=np.int64).reshape(-1)
        if len(steps) != len(values):
            raise ValueError("history_steps length does not match history rows")
    by_step = {int(step): index for index, step in enumerate(steps.tolist())}
    selected = []
    valid = []
    for step in desired_steps:
        index = by_step.get(int(step))
        if index is None:
            selected.append(np.zeros(fallback_shape, dtype=values.dtype))
            valid.append(False)
        else:
            selected.append(np.asarray(values[index]).copy())
            valid.append(True)
    return np.stack(selected), np.asarray(valid, dtype=bool)


class DexJoCoDPPolicyBackend(PolicyBackend):
    """Run a ``dexjoco_dp_t_standalone_v1`` checkpoint in closed loop."""

    def __init__(self, config: PolicyBackendConfig) -> None:
        super().__init__(config)
        if not config.checkpoint_path:
            raise ValueError("dexjoco_dp_t runner requires checkpoint_path")

        checkpoint_path = _project_path(config.checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("format") != "dexjoco_dp_t_standalone_v1":
            raise ValueError(
                f"unsupported DexJoCo DP checkpoint format={checkpoint.get('format')!r}: "
                f"{checkpoint_path}"
            )
        checkpoint_cfg = checkpoint.get("config")
        if not isinstance(checkpoint_cfg, Mapping):
            raise ValueError("DexJoCo DP checkpoint is missing its training config")
        runtime_cfg = load_config(config.config_path)
        experiment = dict(runtime_cfg.get("experiment", {}))
        if experiment.get("method") != "dexjoco_dp_t":
            raise ValueError("DexJoCo DP inference config must declare experiment.method=dexjoco_dp_t")

        self.model_cfg = dict(checkpoint_cfg["model"])
        self.data_cfg = dict(checkpoint_cfg["data"])
        self.camera_names = tuple(str(name) for name in self.data_cfg["camera_names"])
        if len(self.camera_names) != int(self.model_cfg["num_cameras"]):
            raise ValueError("checkpoint camera_names and model.num_cameras disagree")
        if int(self.model_cfg["action_dim"]) != ACTION_DIM:
            raise ValueError("DexJoCo runtime requires a D324 DP checkpoint")

        requested_device = str(config.device or "cuda")
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("DexJoCo DP inference requested CUDA but CUDA is unavailable")
        self.device = torch.device(requested_device)
        self.model = DexJoCoDiffusionTransformerPolicy(self.model_cfg)
        state_key = "ema_model" if "ema_model" in checkpoint else "model"
        self.model.load_state_dict(checkpoint[state_key], strict=True)
        self.model.to(self.device).eval()
        del checkpoint

        action_stats_value = config.stats_path or self.data_cfg.get("statistics_path")
        state_stats_value = self.data_cfg.get("state_statistics_path")
        if not action_stats_value or not state_stats_value:
            raise ValueError("DexJoCo DP checkpoint config must contain action and state statistics paths")
        self.action_stats_path = _project_path(action_stats_value, config_path=config.config_path)
        self.state_stats_path = _project_path(state_stats_value, config_path=config.config_path)
        self.action_stats = load_action_normalizer_stats(self.action_stats_path)
        self.state_stats = load_action_normalizer_stats(self.state_stats_path)
        require_action_normalizer_stats(
            self.action_stats, representation="absolute_d324", stats_path=self.action_stats_path
        )
        require_action_normalizer_stats(
            self.state_stats, representation="absolute_d324", stats_path=self.state_stats_path
        )
        expected_schema = self.data_cfg.get("required_data_schema")
        for role, stats in (("action", self.action_stats), ("state", self.state_stats)):
            if expected_schema and stats.get("data_schema") not in {None, expected_schema}:
                raise ValueError(
                    f"DexJoCo DP {role} normalizer data_schema={stats.get('data_schema')!r} "
                    f"does not match checkpoint data_schema={expected_schema!r}"
                )
        if self.action_stats.get("semantic_field") not in {None, "action"}:
            raise ValueError("DexJoCo DP action normalizer semantic_field must be action")
        if self.state_stats.get("semantic_field") not in {None, "state"}:
            raise ValueError("DexJoCo DP state normalizer semantic_field must be state")

        self.observation_horizon = int(self.model_cfg["observation_horizon"])
        self.actor_history_frames = self.observation_horizon - 1
        self.raw_visual_history_span = self.observation_horizon
        self.action_horizon = int(self.model_cfg["action_horizon"])
        self.image_size = int(self.model_cfg["image_size"])
        inference_cfg = dict(runtime_cfg.get("inference", {}))
        self.num_inference_steps = int(
            inference_cfg.get("num_inference_steps", self.model_cfg.get("num_inference_steps", 100))
        )
        temporal_ensemble_decay = inference_cfg.get("temporal_ensemble_decay", 0.01)
        self.strict_temporal_ensemble_decay = (
            None
            if temporal_ensemble_decay is None
            else max(0.0, float(temporal_ensemble_decay))
        )
        self.use_amp = bool(config.use_amp and self.device.type == "cuda")
        self._proprio_history: Deque[tuple[int, np.ndarray]] = deque(maxlen=self.observation_horizon)
        self._rgb_history: Deque[tuple[int, np.ndarray]] = deque(maxlen=self.observation_horizon)
        self._demo_encoded = False
        self._demo_id: str | None = None
        generator_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        self._generator = torch.Generator(device=generator_device)
        self._seed = int(checkpoint_cfg.get("seed", 42))
        self._generator.manual_seed(self._seed)
        print(
            "DexJoCo DP-T backend: "
            f"weights={state_key} cameras={list(self.camera_names)} To={self.observation_horizon} "
            f"Ta={self.action_horizon} Tp={self.model.prediction_horizon} "
            f"ddim_steps={self.num_inference_steps} device={self.device}",
            flush=True,
        )

    def health(self) -> PolicyStatus:
        return PolicyStatus(
            mode="dexjoco_dp_t",
            device=str(self.device),
            demo_encoded=self._demo_encoded,
            demo_id=self._demo_id,
            camera_names=self.camera_names,
            action_horizon=self.action_horizon,
            action_dim=ACTION_DIM,
            rtc_supported=False,
        )

    def encode_demo(self, *, demo_id: str, demo_path: Optional[str], metadata: Dict[str, Any]) -> str:
        del demo_path, metadata
        self._demo_encoded = True
        self._demo_id = str(demo_id)
        return "DexJoCo DP-T is actor-only; intent demo input was intentionally ignored"

    def predict(self, observation: PolicyObservation) -> PolicyPrediction:
        proprio_raw, rgb, history_valid = self._build_history(observation)
        current = np.asarray(observation.proprio, dtype=np.float32).reshape(ACTION_DIM)
        state_mask = _runtime_hand_mask(proprio_raw)
        state_mask[~history_valid] = 0.0
        processed = make_processed_action_sample(
            proprio_raw,
            state_mask,
            self.state_stats,
            anchor_state=current,
        )
        images = torch.as_tensor(
            rgb.transpose(0, 1, 4, 2, 3), dtype=torch.uint8, device=self.device
        ).unsqueeze(0)
        proprio = torch.as_tensor(
            processed["action_norm"], dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.use_amp
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            prediction = self.model.predict_action(
                images=images,
                proprio=proprio,
                num_inference_steps=self.num_inference_steps,
                generator=self._generator,
            )
        normalized = prediction["action"][0].float().cpu().numpy()
        current_mask = _runtime_hand_mask(current.reshape(1, -1))
        action_mask = np.repeat(current_mask, len(normalized), axis=0)
        absolute = action_norm_to_absolute(
            normalized,
            self.action_stats,
            anchor_state=current,
            valid_mask=action_mask,
        )
        return PolicyPrediction(
            action=absolute,
            model_action=normalized,
            message=f"DexJoCo DP-T DDIM inference ({self.num_inference_steps} steps)",
        )

    def reset_episode(self) -> None:
        self._proprio_history.clear()
        self._rgb_history.clear()
        self._demo_encoded = False
        self._demo_id = None
        self._generator.manual_seed(self._seed)

    def _build_history(
        self, observation: PolicyObservation
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        step = int(observation.step)
        current_proprio = np.asarray(observation.proprio, dtype=np.float32).reshape(ACTION_DIM)
        current_rgb = self._validate_current_rgb(observation)
        desired = list(range(step - self.observation_horizon + 1, step + 1))

        if observation.proprio_history is not None:
            proprio, proprio_valid = _select_causal_history(
                np.asarray(observation.proprio_history, dtype=np.float32),
                current_step=step,
                desired_steps=desired,
                row_steps=observation.history_steps,
                fallback_shape=(ACTION_DIM,),
            )
        else:
            self._append_history(self._proprio_history, step, current_proprio)
            proprio, proprio_valid = self._deque_history(
                self._proprio_history, desired, current_proprio.shape, np.float32
            )

        if observation.image_rgb_history is not None:
            rgb, rgb_valid = _select_causal_history(
                np.asarray(observation.image_rgb_history, dtype=np.uint8),
                current_step=step,
                desired_steps=desired,
                row_steps=observation.history_steps,
                fallback_shape=current_rgb.shape,
            )
        else:
            self._append_history(self._rgb_history, step, current_rgb)
            rgb, rgb_valid = self._deque_history(
                self._rgb_history, desired, current_rgb.shape, np.uint8
            )

        if observation.history_valid_mask is not None:
            row_valid = np.asarray(observation.history_valid_mask, dtype=bool)
            if row_valid.ndim > 1:
                row_valid = row_valid.reshape(row_valid.shape[0], -1).any(axis=1)
            selected_valid, _ = _select_causal_history(
                row_valid.reshape(-1, 1),
                current_step=step,
                desired_steps=desired,
                row_steps=observation.history_steps,
                fallback_shape=(1,),
            )
            explicit_valid = selected_valid.reshape(-1).astype(bool)
            proprio_valid &= explicit_valid
            rgb_valid &= explicit_valid

        if rgb.shape[1] != len(self.camera_names):
            raise ValueError(
                f"DexJoCo DP expects {len(self.camera_names)} cameras, got history {rgb.shape}"
            )
        resized = resize_images_batch_vectorized(
            [frame for timestep in rgb for frame in timestep], self.image_size
        ).reshape(self.observation_horizon, len(self.camera_names), self.image_size, self.image_size, 3)
        valid = proprio_valid & rgb_valid
        if observation.camera_valid_mask is not None:
            camera_valid = np.asarray(observation.camera_valid_mask, dtype=bool).reshape(-1)
            if len(camera_valid) != len(self.camera_names):
                raise ValueError("camera_valid_mask length does not match checkpoint cameras")
            resized[:, ~camera_valid] = 0
        resized[~valid] = 0
        proprio[~valid] = 0
        return proprio, resized, valid

    def _validate_current_rgb(self, observation: PolicyObservation) -> np.ndarray:
        if observation.image_rgb is None:
            raise ValueError("DexJoCo DP-T requires raw multi-camera RGB observations")
        image = np.asarray(observation.image_rgb, dtype=np.uint8)
        if image.ndim == 3:
            image = image[None]
        if image.ndim != 4 or image.shape[-1] != 3:
            raise ValueError(f"image_rgb must be [V,H,W,3], got {image.shape}")
        if image.shape[0] != len(self.camera_names):
            raise ValueError(
                f"checkpoint expects cameras {list(self.camera_names)}, got image shape {image.shape}"
            )
        return np.ascontiguousarray(image)

    @staticmethod
    def _append_history(queue: Deque, step: int, value: np.ndarray) -> None:
        if queue and queue[-1][0] == int(step):
            queue[-1] = (int(step), value.copy())
        else:
            queue.append((int(step), value.copy()))

    @staticmethod
    def _deque_history(
        queue: Deque[tuple[int, np.ndarray]],
        desired_steps: list[int],
        shape: tuple[int, ...],
        dtype: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        by_step = {step: value for step, value in queue}
        rows, valid = [], []
        for step in desired_steps:
            value = by_step.get(int(step))
            rows.append(np.zeros(shape, dtype=dtype) if value is None else value.copy())
            valid.append(value is not None)
        return np.stack(rows), np.asarray(valid, dtype=bool)
