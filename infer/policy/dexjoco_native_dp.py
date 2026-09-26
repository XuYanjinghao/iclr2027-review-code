"""Inference backend for native raw46/raw44 DexJoCo Diffusion Policy."""

from __future__ import annotations

import json
from collections import deque
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from dataset.dexjoco_native import normalize_native, unnormalize_native
from dataset.lerobot_dataset import resize_images_batch_vectorized
from infer.policy.base import PolicyBackend, PolicyBackendConfig, PolicyObservation, PolicyPrediction, PolicyStatus
from infer.policy.dexjoco_dp import PROJECT_ROOT, _select_causal_history
from models.baselines.dexjoco_dp import DexJoCoDiffusionTransformerPolicy
from models.baselines.dexjoco_latent_dp import DexJoCoLatentDiffusionTransformerPolicy
from train.common.config_loader import load_config


def _path(value, config_path=None):
    path = Path(value).expanduser()
    if path.is_absolute(): return path
    project = (PROJECT_ROOT / path).resolve()
    return project if project.exists() or config_path is None else (Path(config_path).resolve().parent / path).resolve()


class DexJoCoNativeDPPolicyBackend(PolicyBackend):
    def __init__(self, config: PolicyBackendConfig):
        super().__init__(config)
        checkpoint = torch.load(_path(config.checkpoint_path), map_location="cpu", weights_only=False)
        checkpoint_format = checkpoint.get("format")
        latent = checkpoint_format == "dexjoco_dp_t_native44_latent_v1"
        if checkpoint_format not in {"dexjoco_dp_t_native44_v1", "dexjoco_dp_t_native44_latent_v1"}:
            raise ValueError("checkpoint is not a supported native raw46/raw44 DexJoCo DP checkpoint")
        saved = checkpoint["config"]
        self.model_cfg, self.data_cfg = dict(saved["model"]), dict(saved["data"])
        if int(self.model_cfg["action_dim"]) != 44 or int(self.model_cfg["proprio_dim"]) != 46:
            raise ValueError("native checkpoint must declare action_dim=44, proprio_dim=46")
        runtime = load_config(config.config_path)
        expected_method = "dexjoco_dp_t_native44_latent" if latent else "dexjoco_dp_t_native44"
        if runtime["experiment"]["method"] != expected_method:
            raise ValueError(f"native inference config method mismatch: expected {expected_method}")
        device_name = str(config.device or "cuda")
        if device_name.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("native DexJoCo DP requested CUDA but CUDA is unavailable")
        self.device = torch.device(device_name)
        self.model = (
            DexJoCoLatentDiffusionTransformerPolicy(self.model_cfg)
            if latent else DexJoCoDiffusionTransformerPolicy(self.model_cfg)
        )
        self.model.load_state_dict(checkpoint["ema_model" if "ema_model" in checkpoint else "model"], strict=True)
        if latent and checkpoint.get("latent_normalizer") is not None:
            self.model.set_latent_normalizer(checkpoint["latent_normalizer"])
        self.model.to(self.device).eval()
        native_cache = _path(self.data_cfg["native_replay_cache_dir"])
        action_stats_path = native_cache / "action_normalizer.json"
        if latent:
            stage1_stats_path = getattr(self.model, "stage1_action_statistics_path", None)
            if not stage1_stats_path:
                raise ValueError(
                    "latent checkpoint decoder does not declare its Stage-1 action statistics path"
                )
            action_stats_path = Path(stage1_stats_path)
        self.action_stats = json.loads(action_stats_path.read_text())
        if latent and self.action_stats.get("representation") != "dexjoco_native44":
            raise ValueError(
                "latent decoder action statistics must use representation=dexjoco_native44, "
                f"got {self.action_stats.get('representation')!r} from {action_stats_path}"
            )
        print(f"DexJoCo action unnormalizer: {action_stats_path}", flush=True)
        self.state_stats = json.loads((native_cache / "state_normalizer.json").read_text())
        self.camera_names = tuple(self.data_cfg["camera_names"])
        self.observation_horizon = int(self.model_cfg["observation_horizon"])
        self.image_size = int(self.model_cfg["image_size"])
        inference = dict(runtime.get("inference", {}))
        self.action_horizon = int(
            inference.get("action_horizon", self.model_cfg["action_horizon"])
        )
        prediction_horizon = int(self.model_cfg["prediction_horizon"])
        if not 1 <= self.action_horizon <= prediction_horizon:
            raise ValueError(
                "inference.action_horizon must be between 1 and prediction_horizon; "
                f"got {self.action_horizon} and {prediction_horizon}"
            )
        # This only changes how much of the already-trained prediction is
        # exposed.  The official DP profile uses H-To+1 actions (15 for H=16,
        # To=2), while the repository's pre-existing profile remains at 8.
        self.model.action_horizon = self.action_horizon
        self.num_inference_steps = int(inference.get("num_inference_steps", 10))
        self.reset_generator_each_episode = bool(
            inference.get("reset_generator_each_episode", True)
        )
        if latent:
            if self.model.latent_normalizer_enabled:
                self.model.sample_clip_value = None
            else:
                legacy_clip = inference.get("legacy_latent_sample_clip_value")
                if legacy_clip is not None:
                    self.model.sample_clip_value = float(legacy_clip)
            if not self.model.latent_normalizer_enabled and self.model.sample_clip_value is None:
                raise ValueError(
                    "legacy latent checkpoint has no latent_normalizer and requires "
                    "inference.legacy_latent_sample_clip_value"
                )
        self.strict_temporal_ensemble_decay = inference.get("temporal_ensemble_decay")
        self.use_amp = bool(config.use_amp and self.device.type == "cuda")
        self._proprio_history = deque(maxlen=self.observation_horizon)
        self._rgb_history = deque(maxlen=self.observation_horizon)
        self._generator = torch.Generator(device=self.device if self.device.type == "cuda" else "cpu")
        self._seed = int(saved.get("seed", 42)); self._generator.manual_seed(self._seed)
        self._demo_encoded = False; self._demo_id = None
        self.latent = latent
        clip_message = ""
        if latent:
            clip_message = (
                " latent_normalization=per_channel_standard"
                if self.model.latent_normalizer_enabled
                else f" legacy_latent_clip={self.model.sample_clip_value}"
            )
        print(f"DexJoCo native {'latent ' if latent else ''}DP-T: raw46->raw44 cameras={list(self.camera_names)} ddim_steps={self.num_inference_steps}{clip_message}", flush=True)

    def health(self):
        return PolicyStatus(mode="dexjoco_dp_t_native44", device=str(self.device), demo_encoded=self._demo_encoded,
                            demo_id=self._demo_id, camera_names=self.camera_names, action_horizon=self.action_horizon,
                            action_dim=44, proprio_dim=46, rtc_supported=False)

    def encode_demo(self, *, demo_id, demo_path, metadata):
        self._demo_encoded = True; self._demo_id = demo_id
        return "native DexJoCo DP is actor-only; demo intentionally ignored"

    def reset_episode(self):
        self._proprio_history.clear(); self._rgb_history.clear()
        if self.reset_generator_each_episode:
            self._generator.manual_seed(self._seed)
        self._demo_encoded = False; self._demo_id = None

    @staticmethod
    def _append(history, step, value):
        if history and history[-1][0] == step: history[-1] = (step, value.copy())
        else: history.append((step, value.copy()))

    def _history(self, observation):
        step = int(observation.step); current_p = np.asarray(observation.proprio, np.float32).reshape(46)
        current_rgb = np.asarray(observation.image_rgb, np.uint8)
        if current_rgb.ndim != 4 or current_rgb.shape[0] != len(self.camera_names):
            raise ValueError(f"native DP expects RGB [V,H,W,3], got {current_rgb.shape}")
        repeat_initial = bool(
            (observation.metadata or {}).get("official_dp_repeat_initial_observation", False)
        )
        if repeat_initial and observation.proprio_history is not None:
            p = np.asarray(observation.proprio_history, dtype=np.float32)[-self.observation_horizon :]
            rgb = np.asarray(observation.image_rgb_history, dtype=np.uint8)[-self.observation_horizon :]
            if p.shape != (self.observation_horizon, 46):
                raise ValueError(f"official DP proprio history has invalid shape {p.shape}")
            expected_rgb = (self.observation_horizon, *current_rgb.shape)
            if rgb.shape != expected_rgb:
                raise ValueError(
                    f"official DP RGB history must have shape {expected_rgb}, got {rgb.shape}"
                )
            resized = resize_images_batch_vectorized(
                [frame for timestep in rgb for frame in timestep], self.image_size
            ).reshape(
                self.observation_horizon,
                len(self.camera_names),
                self.image_size,
                self.image_size,
                3,
            )
            return p, resized, np.ones(self.observation_horizon, dtype=bool)
        desired = list(range(step - self.observation_horizon + 1, step + 1))
        self._append(self._proprio_history, step, current_p); self._append(self._rgb_history, step, current_rgb)
        def collect(history, shape, dtype):
            by = {s: v for s, v in history}; vals=[]; valid=[]
            for s in desired:
                if s in by:
                    vals.append(by[s]); valid.append(True)
                elif repeat_initial:
                    vals.append(np.asarray(current_p if shape == current_p.shape else current_rgb, dtype=dtype))
                    valid.append(True)
                else:
                    vals.append(np.zeros(shape, dtype=dtype)); valid.append(False)
            return np.stack(vals), np.asarray(valid)
        p, pv = collect(self._proprio_history, current_p.shape, np.float32)
        rgb, rv = collect(self._rgb_history, current_rgb.shape, np.uint8)
        resized = resize_images_batch_vectorized(
            [frame for timestep in rgb for frame in timestep], self.image_size
        ).reshape(
            self.observation_horizon,
            len(self.camera_names),
            self.image_size,
            self.image_size,
            3,
        )
        valid = pv & rv
        resized[~valid] = 0
        return p, resized, valid

    def predict(self, observation):
        proprio, rgb, valid = self._history(observation)
        proprio_norm = normalize_native(proprio, self.state_stats)
        proprio_norm[~valid] = 0
        images = torch.as_tensor(rgb.transpose(0, 1, 4, 2, 3), dtype=torch.uint8, device=self.device).unsqueeze(0)
        p = torch.as_tensor(proprio_norm, dtype=torch.float32, device=self.device).unsqueeze(0)
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if self.use_amp else nullcontext()
        with torch.inference_mode(), autocast:
            pred = self.model.predict_action(images=images, proprio=p, num_inference_steps=self.num_inference_steps, generator=self._generator)
        normalized = pred["action"][0].float().cpu().numpy()
        action = unnormalize_native(normalized, self.action_stats)
        # Loss masks leave absent hands unconstrained. Keep inactive native
        # blocks exactly zero so a single-arm checkpoint cannot emit arbitrary
        # commands for the unused left side.
        current = np.asarray(observation.proprio, dtype=np.float32).reshape(46)
        right_active = bool(np.linalg.norm(current[:3]) > 1e-8 and np.linalg.norm(current[3:7]) > 1e-8)
        left_active = bool(np.linalg.norm(current[7:10]) > 1e-8 and np.linalg.norm(current[10:14]) > 1e-8)
        if not right_active:
            action[:, :22] = 0.0
            normalized[:, :22] = 0.0
        if not left_active:
            action[:, 22:] = 0.0
            normalized[:, 22:] = 0.0
        return PolicyPrediction(action=action, model_action=normalized, message=f"native raw44 DDIM ({self.num_inference_steps} steps)")
