"""v2 Stage-2 latent policy inference backend."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Deque, Dict, Mapping, Optional

import numpy as np
import torch
import yaml

from dataset.action_preprocessing import (
    ACTION_DIM,
    action_normalizer_metadata,
    action_norm_to_absolute,
    expected_action_normalizer_identity,
    legacy_action_normalizer_fingerprint_v1,
    load_action_normalizer_stats,
    make_processed_action_sample,
    require_action_normalizer_stats,
    require_matching_action_normalizer_metadata,
    resolve_action_normalizer_representation,
)
from dataset.dexjoco_native import normalize_native, unnormalize_native
from dataset.lerobot_dataset import resize_images_batch_vectorized
from models.v2.runner import (
    DexterousMappingV2Runner,
    _normalize_action_generation_space,
    _normalize_actor_conditioning_mode,
    _normalize_dit_proprio_conditioning,
)
from models.v2.types import ActorContextBatch, IntentDemoBatch
from train.common.config import build_model_from_config
from infer.policy.base import (
    PolicyBackend,
    PolicyBackendConfig,
    PolicyObservation,
    PolicyPrediction,
    PolicyStatus,
)
from infer.policy.demo_loader import LoadedDemo, load_demo
from infer.policy.session import SessionStore
from infer.policy.pi_rtc import apply_pi_rtc_velocity_correction, get_prefix_weights


HAND_DIM = ACTION_DIM // 2
ACTIVE_HAND_EPS = 1e-6


def _raw_visual_history_layout(
    *,
    actor_history_length: int,
    tubelet_size: int,
    action_fps: float,
    video_fps: float,
) -> tuple[int, int, int]:
    """Return raw-frame count, control-step stride, and total observation span."""
    raw_frame_count = max(1, int(actor_history_length)) * max(1, int(tubelet_size))
    if action_fps <= 0 or video_fps <= 0:
        raise ValueError("temporal_sampling action_fps/video_fps must be positive")
    control_step_stride = max(1, int(round(float(action_fps) / float(video_fps))))
    observation_span = 1 + (raw_frame_count - 1) * control_step_stride
    return raw_frame_count, control_step_stride, observation_span


def _sample_step_history(
    rows: np.ndarray,
    *,
    current_step: int,
    desired_steps: list[int],
    fallback: np.ndarray,
    row_validity: Optional[np.ndarray] = None,
    row_steps: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select exact control steps without treating sparse policy calls as adjacent history."""
    values = np.asarray(rows)
    if values.ndim < 1:
        raise ValueError(f"history rows must have a leading time dimension, got {values.shape}")
    count = int(values.shape[0])
    if row_steps is None:
        steps = np.arange(int(current_step) - count + 1, int(current_step) + 1, dtype=np.int64)
    else:
        steps = np.asarray(row_steps, dtype=np.int64).reshape(-1)
        if steps.shape[0] != count:
            raise ValueError(f"history_steps length {steps.shape[0]} does not match history length {count}")

    if row_validity is None:
        validity = np.ones(count, dtype=bool)
    else:
        validity_array = np.asarray(row_validity, dtype=bool)
        if validity_array.ndim == 0 or validity_array.shape[0] != count:
            raise ValueError(
                f"history_valid_mask leading length must be {count}, got {validity_array.shape}"
            )
        validity = validity_array.reshape(count, -1).any(axis=1)

    by_step = {int(step): index for index, step in enumerate(steps.tolist())}
    selected: list[np.ndarray] = []
    selected_validity: list[bool] = []
    fallback_array = np.asarray(fallback)
    for desired_step in desired_steps:
        index = by_step.get(int(desired_step))
        if index is not None:
            selected.append(np.asarray(values[index]).copy())
            selected_validity.append(bool(validity[index]))
        elif int(desired_step) == int(current_step):
            selected.append(fallback_array.copy())
            selected_validity.append(True)
        else:
            selected.append(np.zeros_like(fallback_array))
            selected_validity.append(False)
    return np.stack(selected, axis=0), np.asarray(selected_validity, dtype=bool)


class V2Stage2PolicyBackend(PolicyBackend):
    """运行 v2 latent-action Stage-2 checkpoint 的推理后端。"""

    def __init__(self, config: PolicyBackendConfig) -> None:
        super().__init__(config)
        if not config.checkpoint_path:
            raise ValueError("v2_stage2 runner requires checkpoint_path")

        self.store = SessionStore()
        runtime_config = _load_yaml(config.config_path)
        checkpoint = _read_checkpoint(config.checkpoint_path)
        checkpoint_config = checkpoint.get("config")
        self.checkpoint_config = checkpoint_config if isinstance(checkpoint_config, dict) else {}
        action_normalizer = checkpoint.get("action_normalizer")
        self.checkpoint_action_normalizer = action_normalizer if isinstance(action_normalizer, dict) else None
        self.model_config = _runtime_model_config(runtime_config, self.checkpoint_config)
        self.policy_variant = str(
            dict(self.model_config.get("experiment", {})).get(
                "policy_variant", "latent_dit"
            )
        )
        self.native_num_inference_steps = int(
            dict(runtime_config.get("inference", {})).get("num_inference_steps", 10)
        )
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.model = build_model_from_config(self.model_config).to(self.device)
        self.num_inference_steps = int(
            dict(runtime_config.get("inference", {})).get(
                "num_inference_steps", self.model.num_inference_steps
            )
        )
        if self.num_inference_steps <= 0:
            raise ValueError("inference.num_inference_steps must be positive")
        self._load_checkpoint(config.checkpoint_path, checkpoint=checkpoint)
        self.model.rtc_supported = bool(
            self.policy_variant != "native44_intent_actor_dp_t"
            and (
                self.model.action_generation_space == "normalized_action"
                or getattr(self.model, "action_decoder", None) is not None
            )
        )
        self.model.eval()
        print(
            "V2Stage2 architecture: "
            f"actor={self.model.actor_conditioning_mode} "
            f"encoder={self.model.encoder_structure} "
            f"generation={self.model.action_generation_space} "
            f"variant={self.policy_variant}"
        )

        data_cfg = dict(self.model_config.get("data", {}))
        checkpoint_data_cfg = dict(self.checkpoint_config.get("data", {}))
        common_cfg = dict(self.model_config.get("common", {}))
        required_schema = data_cfg.get("required_data_schema")
        if required_schema and checkpoint.get("data_schema") != required_schema:
            raise ValueError(
                f"checkpoint data_schema={checkpoint.get('data_schema')!r}，"
                f"runtime 要求 {required_schema!r}。请使用新 schema 重新训练。"
            )
        self.action_normalizer_representation = resolve_action_normalizer_representation(
            data_cfg or checkpoint_data_cfg
        )
        self._validate_checkpoint_action_config(
            checkpoint_data_cfg,
            checkpoint_path=config.checkpoint_path,
        )
        self.stats_path = _resolve_stats_path(config.stats_path, data_cfg, checkpoint_data_cfg)
        self.stats = load_action_normalizer_stats(self.stats_path)
        require_action_normalizer_stats(
            self.stats,
            representation=self.action_normalizer_representation,
            stats_path=self.stats_path,
        )
        if self.checkpoint_action_normalizer:
            _require_checkpoint_normalizer_metadata(
                self.stats,
                self.checkpoint_action_normalizer,
                context=f"runtime checkpoint {config.checkpoint_path}",
                allow_statistics_sha256_mismatch=(
                    config.allow_mismatched_action_normalizer_metadata
                ),
            )
        elif config.allow_missing_action_normalizer_metadata:
            print(
                "Warning: trusting legacy runtime checkpoint without action_normalizer metadata: "
                f"{config.checkpoint_path}. Current stats "
                f"representation={self.stats.get('representation')} "
                f"sha256={self.stats.get('statistics_sha256')}"
            )
        else:
            require_matching_action_normalizer_metadata(
                self.stats,
                self.checkpoint_action_normalizer,
                context=f"runtime checkpoint {config.checkpoint_path}",
            )
        if config.stats_path and data_cfg.get("statistics_path"):
            override_path = Path(str(config.stats_path)).as_posix()
            policy_path = Path(str(data_cfg["statistics_path"])).as_posix()
            if override_path != policy_path:
                print(
                    "Warning: runtime stats_path overrides policy config statistics_path: "
                    f"{config.stats_path} != {data_cfg['statistics_path']}"
                )
        print(
            "V2Stage2 stats: "
            f"{self.stats.get('statistics_path', self.stats_path)} "
            f"representation={self.stats.get('representation')} "
            f"configured={self.action_normalizer_representation}"
        )
        if required_schema and self.stats.get("semantic_field") != "action":
            raise ValueError(
                "runtime action normalizer 缺少 semantic_field='action'；"
                "请使用新 schema 重新计算 action normalizer。"
            )
        state_stats_cfg = data_cfg.get("state_statistics_path") or checkpoint_data_cfg.get("state_statistics_path")
        if self.policy_variant == "native_observation_latent_dit":
            # This route conditions on cached raw46 statistics below. The inherited
            # D324 state normalizer is checkpoint provenance, not a runtime input
            # normalizer for the native observation branch.
            self.state_stats_path = None
            self.state_stats = None
        elif state_stats_cfg:
            self.state_stats_path = _resolve_stats_path(
                None,
                {"statistics_path": state_stats_cfg},
                {},
            )
            self.state_stats = load_action_normalizer_stats(self.state_stats_path)
            require_action_normalizer_stats(
                self.state_stats,
                representation=self.action_normalizer_representation,
                stats_path=self.state_stats_path,
            )
            if required_schema and self.state_stats.get("semantic_field") != "state":
                raise ValueError(
                    "runtime state normalizer 缺少 semantic_field='state'；"
                    "请使用新 schema 重新计算 state normalizer。"
                )
            checkpoint_state_normalizer = checkpoint.get("state_normalizer")
            if checkpoint_state_normalizer:
                _require_checkpoint_normalizer_metadata(
                    self.state_stats,
                    checkpoint_state_normalizer,
                    context=f"runtime checkpoint state normalizer {config.checkpoint_path}",
                    allow_statistics_sha256_mismatch=(
                        config.allow_mismatched_action_normalizer_metadata
                    ),
                )
            elif not config.allow_missing_action_normalizer_metadata:
                raise ValueError(
                    "checkpoint 缺少 state_normalizer metadata；请使用按新 D324 state/action schema "
                    "重新训练的 checkpoint，或仅在确认兼容时显式启用 legacy 信任开关。"
                )
        else:
            # legacy 配置兼容；新并行配置必须显式给出 state_statistics_path。
            self.state_stats_path = self.stats_path
            self.state_stats = self.stats

        self.native_action_stats: Mapping[str, Any] | None = None
        self.native_state_stats: Mapping[str, Any] | None = None
        if self.policy_variant == "native44_intent_actor_dp_t":
            native_cache = Path(str(data_cfg["native_action_cache_dir"])).expanduser()
            self.native_action_stats = json.loads(
                (native_cache.resolve() / "action_normalizer.json").read_text(
                    encoding="utf-8"
                )
            )
        elif self.policy_variant == "native_observation_latent_dit":
            native_cache = Path(
                str(data_cfg["native_observation_state_cache_dir"])
            ).expanduser()
            self.native_state_stats = json.loads(
                (native_cache.resolve() / "state_normalizer.json").read_text(
                    encoding="utf-8"
                )
            )
            _require_native_normalizer_stats(
                self.native_state_stats,
                expected_dim=46,
                semantic_field="state",
                stats_path=native_cache.resolve() / "state_normalizer.json",
            )

        self.actor_history_frames = int(data_cfg.get("actor_history_frames", 2))
        self.actor_history_length = self.actor_history_frames + 1
        visual_cfg = (
            dict(self.model_config.get("model", {}))
            .get("intent_encoder", {})
            .get("visual_encoder", {})
        )
        temporal_cfg = dict(data_cfg.get("temporal_sampling", {}))
        actor_temporal_cfg = dict(data_cfg.get("role_temporal_sampling", {})).get(
            "actor", temporal_cfg
        )
        control_fps = float(temporal_cfg.get("action_fps", 20.0))
        actor_action_fps = float(actor_temporal_cfg.get("action_fps", control_fps))
        actor_video_fps = float(actor_temporal_cfg.get("video_fps", 2.0))
        self.actor_action_frame_stride = max(
            1, int(round(control_fps / actor_action_fps))
        )
        if str(data_cfg.get("actor_visual_precompute", "cached_vjepa")).lower() == "online_vjepa_two_frames":
            self.raw_visual_history_length = 2
            self.raw_visual_frame_stride = max(
                1, int(round(control_fps / actor_video_fps))
            )
            self.raw_visual_history_span = 1 + self.raw_visual_frame_stride
        else:
            self.raw_visual_history_length, self.raw_visual_frame_stride, self.raw_visual_history_span = (
                _raw_visual_history_layout(
                    actor_history_length=self.actor_history_length,
                    tubelet_size=int(visual_cfg.get("tubelet_size", 2)),
                    action_fps=control_fps,
                    video_fps=actor_video_fps,
                )
            )
        self.actor_proprio_history_span = 1 + (
            self.actor_history_length - 1
        ) * self.actor_action_frame_stride
        self.required_observation_history_steps = (
            self.raw_visual_history_span
            if str(visual_cfg.get("feature_source", "precomputed")) == "raw_video"
            else self.actor_proprio_history_span
        )
        self.pred_horizon = int(common_cfg.get("pred_horizon", self.model.pred_horizon))
        self.action_dim = int(common_cfg.get("action_dim", ACTION_DIM))
        self.proprio_dim = self.action_dim
        if self.policy_variant == "native44_intent_actor_dp_t":
            self.pred_horizon = int(self.model.native_action_horizon)
            self.action_dim = int(self.model.native_action_dim)
            self.proprio_dim = ACTION_DIM
        elif self.policy_variant == "native_observation_latent_dit":
            self.actor_history_frames = int(self.model.native_observation_horizon) - 1
            self.actor_history_length = int(self.model.native_observation_horizon)
            self.actor_action_frame_stride = 1
            self.actor_proprio_history_span = self.actor_history_length
            self.raw_visual_history_length = self.actor_history_length
            self.raw_visual_frame_stride = 1
            self.raw_visual_history_span = self.actor_history_length
            self.required_observation_history_steps = self.actor_history_length
            self.proprio_dim = int(
                dict(self.model_config.get("model", {}))
                .get("native_observation_condition", {})
                .get("proprio_dim", 46)
            )
        internal_history_size = max(
            self.actor_proprio_history_span, self.raw_visual_history_span
        )
        self._proprio_history: Deque[tuple[int, np.ndarray]] = deque(maxlen=internal_history_size)
        self._rgb_history: Deque[tuple[int, np.ndarray]] = deque(maxlen=internal_history_size)

    def health(self) -> PolicyStatus:
        state = self.store.get()
        camera_names = tuple(
            str(name) for name in getattr(self.model, "camera_names", ())
        )
        if self.policy_variant == "native_observation_latent_dit":
            camera_names = ("first_person", "wrist_right")
        return PolicyStatus(
            mode="v2_stage2",
            device=str(self.device),
            demo_encoded=state.demo_encoded,
            demo_id=state.demo_id,
            camera_names=camera_names,
            action_horizon=self.pred_horizon,
            action_dim=self.action_dim,
            action_space=(
                "robot_dof"
                if self.policy_variant
                in {"native44_intent_actor_dp_t", "native_observation_latent_dit"}
                else "mano_d324"
            ),
            proprio_dim=self.proprio_dim,
            rtc_supported=bool(getattr(self.model, "rtc_supported", False)),
        )

    def encode_demo(self, *, demo_id: str, demo_path: Optional[str], metadata: Dict[str, Any]) -> str:
        if self.policy_variant == "native_observation_latent_dit":
            self.store.set_demo(
                demo_id=demo_id,
                demo_path=demo_path,
                # Match DexJoCoNativeObservationLatentPolicy._stage2_intent_condition:
                # the retained DiT intent adaptor consumes the Stage-1 latent width.
                z_intent=torch.zeros(1, 1, self.model.latent_dim),
                metadata=dict(metadata),
            )
            self._reset_histories()
            return "native-observation latent policy does not use demo intent"
        if not demo_path:
            raise ValueError("v2_stage2 /encode_demo requires demo_path")
        demo = load_demo(demo_path, default_config=self.model_config, task_id=metadata.get("task_id"))
        intent_tokens = self._encode_intent(demo)
        self.store.set_demo(
            demo_id=demo_id,
            demo_path=str(Path(demo_path)),
            z_intent=intent_tokens.detach().cpu(),
            demo_payload=demo,
            metadata={**metadata, **demo.metadata},
        )
        self._reset_histories()
        return f"demo {demo_id} encoded by v2_stage2 runner"

    @torch.no_grad()
    def _encode_intent(self, demo: LoadedDemo) -> torch.Tensor:
        if getattr(self.model, "intent_conditioning_mode", "demo") == "task_id":
            task_id = demo.metadata.get("raw_task_id") or demo.metadata.get("task_id")
            tokens, _ = self.model.encode_task_id_condition(
                None if task_id is None else [task_id],
                batch_size=1,
                device=self.device,
                dtype=torch.float32,
            )
            return tokens.detach()
        intent = self._demo_to_intent_batch(demo)
        with self._autocast():
            return self.model.encode_intent_condition(intent).detach()

    def _demo_to_intent_batch(self, demo: LoadedDemo) -> IntentDemoBatch:
        if demo.intent_fused_tokens is not None and demo.intent_fused_tokens.numel() > 0:
            fused = _ensure_batch_tensor(demo.intent_fused_tokens, self.device, dtype=torch.float32)
            validity = None
            if demo.intent_fused_token_validity is not None:
                validity = _ensure_batch_tensor(demo.intent_fused_token_validity, self.device, dtype=torch.bool)
            return IntentDemoBatch(
                visual_features=None,
                action=None,
                fused_tokens=fused,
                fused_token_validity=validity,
            )

        visual = _ensure_batch_tensor(demo.intent_vision_features, self.device, dtype=None)
        _validate_visual_source(self.model, visual, role="intent demo")
        action = _ensure_batch_tensor(demo.intent_action, self.device, dtype=torch.float32)
        valid_mask = None
        if demo.intent_valid_mask is not None:
            valid_mask = _ensure_batch_tensor(demo.intent_valid_mask, self.device, dtype=torch.float32)
        vision_mask = None
        if demo.intent_vision_attention_mask is not None:
            vision_mask = _ensure_batch_tensor(demo.intent_vision_attention_mask, self.device, dtype=torch.bool)
        camera_mask = None
        if demo.intent_camera_valid_mask is not None:
            camera_mask = _ensure_batch_tensor(demo.intent_camera_valid_mask, self.device, dtype=torch.bool)
        return IntentDemoBatch(
            visual_features=visual,
            action=action,
            valid_mask=valid_mask,
            vision_attention_mask=vision_mask,
            camera_valid_mask=camera_mask,
        )

    def predict(self, observation: PolicyObservation) -> PolicyPrediction:
        state = self.store.get()
        if not state.demo_encoded or state.z_intent is None:
            raise RuntimeError("demo is not encoded. Call /encode_demo first.")
        if observation.proprio.size != self.proprio_dim:
            raise ValueError(
                f"v2_stage2 expects proprio dim {self.proprio_dim}, "
                f"got {observation.proprio.size}"
            )

        actor = (
            self._build_native_observation_actor_batch(observation)
            if self.policy_variant == "native_observation_latent_dit"
            else self._build_actor_batch(observation)
        )
        intent_tokens = torch.as_tensor(state.z_intent, dtype=torch.float32, device=self.device)

        if self.policy_variant == "native44_intent_actor_dp_t":
            with torch.no_grad(), self._autocast():
                prediction = self.model.predict_native_action_from_tokens(
                    intent_tokens,
                    actor,
                    num_inference_steps=self.native_num_inference_steps,
                )
            action_norm_np = (
                prediction["action"][0]
                .detach()
                .float()
                .clamp(-1.0, 1.0)
                .cpu()
                .numpy()
            )
            if self.native_action_stats is None:
                raise RuntimeError("native action normalizer is not loaded")
            action = unnormalize_native(action_norm_np, self.native_action_stats)
            action = _mask_native_action_for_d324_proprio(action, observation.proprio)
            return PolicyPrediction(
                action=action,
                model_action=action_norm_np.astype(np.float32, copy=False),
                message="V2 intent/actor conditioned native raw44 diffusion",
            )

        with torch.no_grad(), self._autocast():
            action_norm = self._predict_action_from_intent_tokens(intent_tokens, actor)
        action_norm_np = (
            action_norm[0, : self.pred_horizon, : self.action_dim]
            .detach()
            .float()
            .clamp(-1.0, 1.0)
            .cpu()
            .numpy()
        )
        action_abs = self._decode_normalized_action(action_norm_np, observation)
        return PolicyPrediction(
            action=action_abs.astype(np.float32, copy=False),
            model_action=action_norm_np.astype(np.float32, copy=False),
        )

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
        if not self.model.rtc_supported:
            raise RuntimeError("model architecture does not support differentiable PI RTC inference")
        state = self.store.get()
        if not state.demo_encoded or state.z_intent is None:
            raise RuntimeError("demo is not encoded. Call /encode_demo first.")
        if observation.proprio.size != self.proprio_dim:
            raise ValueError(
                f"v2_stage2 expects proprio dim {self.proprio_dim}, "
                f"got {observation.proprio.size}"
            )
        actor = (
            self._build_native_observation_actor_batch(observation)
            if self.policy_variant == "native_observation_latent_dit"
            else self._build_actor_batch(observation)
        )
        intent_tokens = torch.as_tensor(state.z_intent, dtype=torch.float32, device=self.device)
        with torch.enable_grad(), self._autocast():
            action_norm = self._predict_action_from_intent_tokens(
                intent_tokens,
                actor,
                previous_action_chunk=previous_action_chunk,
                inference_delay=inference_delay,
                execute_horizon=execute_horizon,
                prefix_attention_schedule=prefix_attention_schedule,
                max_guidance_weight=max_guidance_weight,
            )
        action_norm_np = action_norm[0, : self.pred_horizon, : self.action_dim].detach().float().clamp(-1.0, 1.0).cpu().numpy()
        action_abs = self._decode_normalized_action(action_norm_np, observation)
        return PolicyPrediction(
            action=action_abs.astype(np.float32, copy=False),
            model_action=action_norm_np.astype(np.float32, copy=False),
            message=(
                "PI inference-time RTC "
                f"delay={int(inference_delay)} execute_horizon={int(execute_horizon)} "
                f"schedule={prefix_attention_schedule} beta={float(max_guidance_weight):g}"
            ),
        )

    def _decode_normalized_action(
        self,
        action_norm: np.ndarray,
        observation: PolicyObservation,
    ) -> np.ndarray:
        action_norm = np.asarray(action_norm, dtype=np.float32)
        if self.policy_variant == "native_observation_latent_dit":
            action = unnormalize_native(action_norm, self.stats)
            return _mask_native_action_for_native_proprio(
                action, observation.proprio
            )

        anchor_state = observation.proprio.astype(np.float32, copy=False)
        valid_mask = _infer_d324_runtime_valid_mask(
            anchor_state.reshape(1, -1), np.ones(1, dtype=bool)
        )[0:1]
        return action_norm_to_absolute(
            action_norm,
            self.stats,
            anchor_state=anchor_state,
            valid_mask=np.repeat(valid_mask, action_norm.shape[0], axis=0),
        )

    def _predict_action_from_intent_tokens(
        self,
        intent_tokens: torch.Tensor,
        actor: ActorContextBatch,
        *,
        previous_action_chunk: np.ndarray | None = None,
        inference_delay: int = 0,
        execute_horizon: int = 1,
        prefix_attention_schedule: str = "exp",
        max_guidance_weight: float = 5.0,
    ) -> torch.Tensor:
        self.model._validate_actor_context(actor)
        actor_tokens, actor_mask = self.model.encode_actor_condition_with_mask(actor)
        current_proprio = self.model._dit_proprio(actor.proprio)
        proprio_mask = self.model._dit_proprio_mask(actor.valid_mask, actor.proprio)
        generation_validity = self.model.generation_context_validity(actor)
        # RTC differentiates only with respect to the flow state. Reusing a
        # condition graph across solver steps would otherwise retain/finalize
        # unrelated encoder graphs on the first VJP.
        intent_tokens = intent_tokens.detach()
        actor_tokens = actor_tokens.detach()
        if current_proprio is not None:
            current_proprio = current_proprio.detach()
        bsz = intent_tokens.shape[0]
        num_steps = int(
            getattr(
                self,
                "num_inference_steps",
                getattr(self.model, "num_inference_steps", 10),
            )
        )
        z = torch.randn(
            bsz,
            self.model.policy_tokens,
            self.model.generation_dim,
            device=intent_tokens.device,
            dtype=intent_tokens.dtype,
        ) * self.model.x0_sigma
        previous = None
        overlap_weights = None
        if previous_action_chunk is not None:
            delay = int(inference_delay)
            execute = int(execute_horizon)
            horizon = int(self.pred_horizon)
            if not (0 <= delay <= execute <= horizon - delay):
                raise ValueError(
                    "PI RTC requires 0 <= inference_delay <= execute_horizon <= H - inference_delay; "
                    f"got d={delay}, s={execute}, H={horizon}"
                )
            previous_np = np.asarray(previous_action_chunk, dtype=np.float32)
            if previous_np.shape != (horizon, self.action_dim):
                raise ValueError(
                    "previous_action_chunk must be a normalized model-space [H,D] chunk; "
                    f"expected {(horizon, self.action_dim)}, got {previous_np.shape}"
                )
            previous = torch.as_tensor(previous_np, device=z.device, dtype=z.dtype).unsqueeze(0)
            overlap_weights = get_prefix_weights(
                delay,
                horizon - execute,
                horizon,
                prefix_attention_schedule,
                device=z.device,
                dtype=z.dtype,
            ).view(1, horizon, 1)
        time_grid = self.model._flow_sampling_time_grid(
            num_steps,
            device=intent_tokens.device,
            dtype=intent_tokens.dtype,
        )
        for step_idx in range(num_steps):
            if previous is not None:
                z = z.detach().requires_grad_(True)
            t = time_grid[step_idx].expand(bsz)
            dt = time_grid[step_idx + 1] - time_grid[step_idx]
            policy_output = self.model._forward_latent_dit(
                z,
                current_proprio,
                t,
                intent_tokens,
                actor_tokens,
                actor_mask,
                proprio_mask,
            )
            guided_prediction = self.model._apply_repa_guidance(policy_output, t)
            velocity, z_hat_1 = self.model._flow_policy_output(guided_prediction, z, t)
            if previous is not None and overlap_weights is not None:
                if self.model.action_generation_space == "normalized_action":
                    action_hat_1 = z_hat_1
                else:
                    action_hat_1 = self.model.action_decoder(
                        self.model.denormalize_generation_latent(z_hat_1),
                        horizon=self.pred_horizon,
                        context_validity=generation_validity,
                    )
                velocity = apply_pi_rtc_velocity_correction(
                    velocity,
                    z,
                    action_hat_1,
                    previous,
                    overlap_weights,
                    t,
                    max_guidance_weight=max_guidance_weight,
                )
            z = (z + velocity * dt).detach()
        if self.model.action_generation_space == "normalized_action":
            return z
        with torch.no_grad():
            return self.model.action_decoder(
                self.model.denormalize_generation_latent(z),
                horizon=self.pred_horizon,
                context_validity=generation_validity,
            )

    def _build_actor_batch(self, observation: PolicyObservation) -> ActorContextBatch:
        current_raw = observation.proprio.astype(np.float32, copy=False)
        step = int(observation.step)
        proprio_steps = [
            step - offset * self.actor_action_frame_stride
            for offset in range(self.actor_history_frames, -1, -1)
        ]
        if observation.proprio_history is not None:
            raw_history, valid_history = _sample_step_history(
                np.asarray(observation.proprio_history, dtype=np.float32),
                current_step=step,
                desired_steps=proprio_steps,
                fallback=current_raw,
                row_validity=observation.history_valid_mask,
                row_steps=observation.history_steps,
            )
        else:
            self._proprio_history.append((step, current_raw.copy()))
            raw_history, valid_history = self._sample_deque_history(
                self._proprio_history,
                current_step=step,
                desired_steps=proprio_steps,
                fallback=current_raw,
            )
        valid_mask = _infer_d324_runtime_valid_mask(raw_history, valid_history)
        processed = make_processed_action_sample(
            raw_history,
            valid_mask,
            self.state_stats,
            anchor_state=current_raw,
        )
        proprio = torch.as_tensor(processed["action_norm"], dtype=torch.float32, device=self.device).unsqueeze(0)
        proprio_valid = torch.as_tensor(processed["valid_mask"], dtype=torch.float32, device=self.device).unsqueeze(0)

        visual_features, vision_mask, camera_mask = self._actor_visual_from_observation(observation)
        uses_raw_rgb = (
            observation.visual_features_history is None
            and observation.visual_features is None
            and observation.image_rgb is not None
        )
        visual_history_offset = (
            (self.raw_visual_history_length - 1) * self.raw_visual_frame_stride
            if uses_raw_rgb
            else self.actor_history_frames
        )
        visual_start = max(0, step - visual_history_offset)
        robot_id = str((observation.metadata or {}).get("robot_id", observation.robot_id))
        return ActorContextBatch(
            visual_features=visual_features,
            proprio=proprio,
            current_t=step,
            visual_start_t=visual_start,
            visual_end_t=step,
            proprio_t=step,
            robot_id=[robot_id],
            valid_mask=proprio_valid,
            vision_attention_mask=vision_mask,
            camera_valid_mask=camera_mask,
        )

    def _actor_visual_from_observation(
        self,
        observation: PolicyObservation,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if observation.visual_features_history is not None:
            history = np.asarray(observation.visual_features_history, dtype=np.float32)
            sampled, sampled_validity = _sample_step_history(
                history,
                current_step=int(observation.step),
                desired_steps=list(
                    range(
                        int(observation.step) - self.actor_history_frames,
                        int(observation.step) + 1,
                    )
                ),
                fallback=history[-1],
                row_validity=observation.history_valid_mask,
                row_steps=observation.history_steps,
            )
            visual = _ensure_batch_tensor(
                sampled,
                self.device,
                dtype=torch.float32,
            )
            _validate_visual_source(self.model, visual, role="actor visual_features history")
            vision_mask = _mask_to_tensor(sampled_validity, self.device)
            camera_mask = _mask_to_tensor(observation.camera_valid_mask, self.device)
            return visual, vision_mask, camera_mask

        if observation.visual_features is not None:
            visual = _ensure_batch_tensor(observation.visual_features, self.device, dtype=torch.float32)
            _validate_visual_source(self.model, visual, role="actor visual_features")
            vision_mask = _mask_to_tensor(observation.vision_attention_mask, self.device)
            camera_mask = _mask_to_tensor(observation.camera_valid_mask, self.device)
            return visual, vision_mask, camera_mask

        if observation.image_rgb is None:
            raise ValueError(
                "v2_stage2 /infer requires either visual_features_b64 or image_b64. "
                "如果使用当前 v2 配置的 precomputed V-JEPA 特征路线，请让 Windows 端传 visual_features_b64；"
                "如果希望 WSL 端从 RGB 在线编码，请在 v2 配置中提供 raw_video V-JEPA repo_path/weights_path。"
            )

        if observation.image_rgb_history is not None:
            full_history = np.asarray(observation.image_rgb_history, dtype=np.uint8)
            desired_steps = [
                int(observation.step) - offset * self.raw_visual_frame_stride
                for offset in range(self.raw_visual_history_length - 1, -1, -1)
            ]
            history, history_validity = _sample_step_history(
                full_history,
                current_step=int(observation.step),
                desired_steps=desired_steps,
                fallback=np.asarray(observation.image_rgb, dtype=np.uint8),
                row_validity=observation.history_valid_mask,
                row_steps=observation.history_steps,
            )
            if history.ndim == 4 and history.shape[-1] == 3:
                frames = history.transpose(0, 3, 1, 2)
            elif history.ndim == 5 and history.shape[-1] == 3:
                frames = history.transpose(0, 1, 4, 2, 3)
            else:
                raise ValueError(
                    "image_rgb_history must be [T,H,W,3] or [T,V,H,W,3], "
                    f"got {history.shape}"
                )
            visual = torch.as_tensor(frames, dtype=torch.uint8, device=self.device).unsqueeze(0)
            vision_mask = torch.as_tensor(
                history_validity,
                dtype=torch.bool,
                device=self.device,
            ).unsqueeze(0)
            camera_mask = _mask_to_tensor(observation.camera_valid_mask, self.device)
            _validate_visual_source(self.model, visual, role="actor raw RGB history")
            return visual, vision_mask, camera_mask

        image = np.asarray(observation.image_rgb, dtype=np.uint8)
        if image.ndim == 3:
            chw = image.transpose(2, 0, 1)
            self._rgb_history.append((int(observation.step), chw.copy()))
            frames, valid = self._sample_raw_rgb_history(observation.step, chw)
            visual = torch.as_tensor(frames, dtype=torch.uint8, device=self.device).unsqueeze(0)
            camera_mask = None
        elif image.ndim == 4:
            if image.shape[-1] != 3:
                raise ValueError(f"multi-camera image_rgb must have shape [V,H,W,3], got {image.shape}")
            vchw = image.transpose(0, 3, 1, 2)
            self._rgb_history.append((int(observation.step), vchw.copy()))
            frames, valid = self._sample_raw_rgb_history(observation.step, vchw)
            # Raw multi-camera V-JEPA expects [B,T,V,C,H,W].
            visual = torch.as_tensor(frames, dtype=torch.uint8, device=self.device).unsqueeze(0)
            camera_mask = _mask_to_tensor(observation.camera_valid_mask, self.device)
            if camera_mask is None:
                camera_mask = torch.ones(1, image.shape[0], dtype=torch.bool, device=self.device)
        else:
            raise ValueError(f"image_rgb must have shape [H,W,3] or [V,H,W,3], got {image.shape}")
        _validate_visual_source(self.model, visual, role="actor raw RGB")
        vision_mask = torch.as_tensor(valid, dtype=torch.bool, device=self.device).unsqueeze(0)
        return visual, vision_mask, camera_mask

    def _build_native_observation_actor_batch(
        self, observation: PolicyObservation
    ) -> ActorContextBatch:
        """Reproduce the two-frame RGB/raw46 condition used during training."""
        if self.native_state_stats is None:
            raise RuntimeError("native state normalizer is not loaded")
        if observation.image_rgb is None:
            raise ValueError("native-observation latent policy requires RGB input")

        step = int(observation.step)
        desired_steps = list(
            range(step - self.actor_history_length + 1, step + 1)
        )
        current_proprio = np.asarray(observation.proprio, dtype=np.float32)
        if observation.proprio_history is not None:
            proprio_history, proprio_valid = _sample_step_history(
                np.asarray(observation.proprio_history, dtype=np.float32),
                current_step=step,
                desired_steps=desired_steps,
                fallback=current_proprio,
                row_validity=observation.history_valid_mask,
                row_steps=observation.history_steps,
            )
        else:
            self._proprio_history.append((step, current_proprio.copy()))
            proprio_history, proprio_valid = self._sample_deque_history(
                self._proprio_history,
                current_step=step,
                desired_steps=desired_steps,
                fallback=current_proprio,
            )

        current_rgb = np.asarray(observation.image_rgb, dtype=np.uint8)
        if current_rgb.ndim != 4 or current_rgb.shape[-1] != 3:
            raise ValueError(
                "native-observation RGB must be [V,H,W,3], got "
                f"{current_rgb.shape}"
            )
        if observation.image_rgb_history is not None:
            rgb_history, rgb_valid = _sample_step_history(
                np.asarray(observation.image_rgb_history, dtype=np.uint8),
                current_step=step,
                desired_steps=desired_steps,
                fallback=current_rgb,
                row_validity=observation.history_valid_mask,
                row_steps=observation.history_steps,
            )
        else:
            self._rgb_history.append((step, current_rgb.copy()))
            rgb_history, rgb_valid = self._sample_deque_history(
                self._rgb_history,
                current_step=step,
                desired_steps=desired_steps,
                fallback=current_rgb,
            )

        frame_valid = proprio_valid & rgb_valid
        raw46_mask = _infer_native_runtime_valid_mask(
            proprio_history, frame_valid
        )
        normalized_proprio = normalize_native(
            proprio_history, self.native_state_stats
        )
        normalized_proprio *= raw46_mask

        image_size = int(
            dict(self.model_config.get("model", {}))
            .get("native_observation_condition", {})
            .get("image_size", 96)
        )
        steps, views = rgb_history.shape[:2]
        resized = resize_images_batch_vectorized(
            [frame for row in rgb_history for frame in row], image_size
        ).reshape(steps, views, image_size, image_size, 3)
        resized[~frame_valid] = 0
        visual = torch.as_tensor(
            resized.transpose(0, 1, 4, 2, 3),
            dtype=torch.uint8,
            device=self.device,
        ).unsqueeze(0)
        proprio = torch.as_tensor(
            normalized_proprio,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        valid_mask = torch.as_tensor(
            raw46_mask,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        vision_mask = torch.as_tensor(
            frame_valid,
            dtype=torch.bool,
            device=self.device,
        ).unsqueeze(0)
        camera_mask = _mask_to_tensor(
            observation.camera_valid_mask, self.device
        )
        if camera_mask is None:
            camera_mask = torch.ones(
                1, views, dtype=torch.bool, device=self.device
            )
        robot_id = str(
            (observation.metadata or {}).get("robot_id", observation.robot_id)
        )
        return ActorContextBatch(
            visual_features=visual,
            proprio=proprio,
            current_t=step,
            visual_start_t=desired_steps[0],
            visual_end_t=step,
            proprio_t=step,
            robot_id=[robot_id],
            valid_mask=valid_mask,
            vision_attention_mask=vision_mask,
            camera_valid_mask=camera_mask,
        )

    def reset_episode(self) -> None:
        self.store.reset()
        self._reset_histories()

    def _reset_histories(self) -> None:
        self._proprio_history.clear()
        self._rgb_history.clear()

    def _autocast(self):
        enabled = bool(self.config.use_amp and self.device.type == "cuda")
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=enabled)

    def _load_checkpoint(self, checkpoint_path: str, *, checkpoint: Optional[Dict[str, Any]] = None) -> None:
        checkpoint = checkpoint or _read_checkpoint(checkpoint_path)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    def _validate_checkpoint_action_config(
        self,
        checkpoint_data_cfg: Dict[str, Any],
        *,
        checkpoint_path: str,
    ) -> None:
        expected = expected_action_normalizer_identity(self.action_normalizer_representation)
        checkpoint_future_mode = checkpoint_data_cfg.get("future_wrist_target_mode")
        if checkpoint_future_mode is not None and str(checkpoint_future_mode) != expected["future_wrist_target_mode"]:
            raise ValueError(
                f"runtime checkpoint {checkpoint_path} config future_wrist_target_mode="
                f"{checkpoint_future_mode!r} conflicts with current action normalizer representation "
                f"{self.action_normalizer_representation!r}, which expects "
                f"{expected['future_wrist_target_mode']!r}. Do not use "
                "--trust-legacy-checkpoint-normalizer for this checkpoint; use a checkpoint trained "
                "with the current absolute_d324 action target, or switch the entire config/runtime "
                "to the matching legacy relative route."
            )
        checkpoint_normalizer = checkpoint_data_cfg.get("action_normalizer")
        if isinstance(checkpoint_normalizer, dict):
            checkpoint_representation = resolve_action_normalizer_representation(checkpoint_normalizer)
            if checkpoint_representation != self.action_normalizer_representation:
                raise ValueError(
                    f"runtime checkpoint {checkpoint_path} config action_normalizer.representation="
                    f"{checkpoint_representation!r} conflicts with current representation "
                    f"{self.action_normalizer_representation!r}."
                )

    def _sample_deque_history(
        self,
        history: Deque[tuple[int, np.ndarray]],
        *,
        current_step: int,
        desired_steps: list[int],
        fallback: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        items = list(history)
        rows = np.stack([value for _, value in items], axis=0)
        steps = np.asarray([step for step, _ in items], dtype=np.int64)
        return _sample_step_history(
            rows,
            current_step=int(current_step),
            desired_steps=desired_steps,
            fallback=fallback,
            row_steps=steps,
        )

    def _sample_raw_rgb_history(
        self,
        current_step: int,
        fallback: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        desired_steps = [
            int(current_step) - offset * self.raw_visual_frame_stride
            for offset in range(self.raw_visual_history_length - 1, -1, -1)
        ]
        return self._sample_deque_history(
            self._rgb_history,
            current_step=int(current_step),
            desired_steps=desired_steps,
            fallback=fallback,
        )


def _load_yaml(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"v2 config not found: {p}")
    try:
        from train.common.config import load_config
    except Exception:
        with p.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return load_config(p)


def _read_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"v2_stage2 checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"v2_stage2 checkpoint is missing model_state_dict: {path}")
    stage = checkpoint.get("stage")
    if stage is not None and str(stage) != "stage2_latent_policy":
        raise ValueError(f"v2_stage2 checkpoint stage mismatch: {stage!r}")
    return checkpoint


_VISUAL_RUNTIME_OVERRIDE_KEYS = (
    "feature_source",
    "repo_path",
    "model_config_path",
    "weights_path",
    "allow_missing_weights",
    "freeze_backbone",
    "max_frames_per_forward",
    "frames_per_forward_stride",
    "checkpoint_key",
    "strict_load",
)


def _runtime_model_config(
    runtime_config: Mapping[str, Any],
    checkpoint_config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Use checkpoint architecture while retaining deployment-only visual settings.

    Training configs evolve over time, so constructing a model from the current YAML
    can produce a different module graph from the one stored in an older checkpoint.
    The checkpoint config is authoritative for all shape- and architecture-bearing
    fields. The runtime YAML may only replace how the frozen visual backbone is
    located/executed and whether offline caches are used.
    """
    if not checkpoint_config:
        return deepcopy(dict(runtime_config))

    runtime_data = dict(runtime_config.get("data", {}))
    checkpoint_data = dict(checkpoint_config.get("data", {}))
    runtime_pair_mode = str(
        dict(runtime_data.get("mixing", {})).get(
            "pair_mode", runtime_data.get("pair_mode", "source_ratio")
        )
    ).strip().lower()
    checkpoint_pair_mode = str(
        dict(checkpoint_data.get("mixing", {})).get(
            "pair_mode", checkpoint_data.get("pair_mode", "source_ratio")
        )
    ).strip().lower()
    fixed_pair_mode = "actor_window_fixed_intent"
    if fixed_pair_mode in {runtime_pair_mode, checkpoint_pair_mode} and runtime_pair_mode != checkpoint_pair_mode:
        raise ValueError(
            "runtime/checkpoint fixed-intent pairing mismatch: "
            f"runtime={runtime_pair_mode!r}, checkpoint={checkpoint_pair_mode!r}. "
            "Use the fixed-intent raw-video inference config together with its matching checkpoint."
        )

    runtime_experiment = dict(runtime_config.get("experiment", {}))
    checkpoint_experiment = dict(checkpoint_config.get("experiment", {}))
    runtime_actor_mode = _normalize_actor_conditioning_mode(
        runtime_experiment.get("actor_conditioning_mode", "encoded_actor")
    )
    checkpoint_actor_mode = _normalize_actor_conditioning_mode(
        checkpoint_experiment.get("actor_conditioning_mode", "encoded_actor")
    )
    if runtime_actor_mode != checkpoint_actor_mode:
        raise ValueError(
            "runtime experiment.actor_conditioning_mode conflicts with the checkpoint: "
            f"runtime={runtime_actor_mode!r}, checkpoint={checkpoint_actor_mode!r}. "
            "Use a checkpoint trained with the configured actor route."
        )

    runtime_dit = dict(runtime_config.get("model", {})).get("latent_dit_policy", {})
    checkpoint_dit = dict(checkpoint_config.get("model", {})).get("latent_dit_policy", {})
    runtime_proprio_mode = _normalize_dit_proprio_conditioning(
        runtime_dit.get("proprio_conditioning", "current")
    )
    checkpoint_proprio_mode = _normalize_dit_proprio_conditioning(
        checkpoint_dit.get("proprio_conditioning", "current")
    )
    if runtime_proprio_mode != checkpoint_proprio_mode:
        raise ValueError(
            "runtime model.latent_dit_policy.proprio_conditioning conflicts with the checkpoint: "
            f"runtime={runtime_proprio_mode!r}, checkpoint={checkpoint_proprio_mode!r}. "
            "This setting changes the DiT parameter graph; use a matching checkpoint."
        )

    runtime_action_generator = dict(
        dict(runtime_config.get("model", {})).get("action_generator", {}) or {}
    )
    checkpoint_action_generator = dict(
        dict(checkpoint_config.get("model", {})).get("action_generator", {}) or {}
    )
    runtime_generation_space = _normalize_action_generation_space(
        runtime_action_generator.get("predict_space", "latent")
    )
    checkpoint_generation_space = _normalize_action_generation_space(
        checkpoint_action_generator.get("predict_space", "latent")
    )
    if runtime_generation_space != checkpoint_generation_space:
        raise ValueError(
            "runtime model.action_generator.predict_space conflicts with the checkpoint: "
            f"runtime={runtime_generation_space!r}, checkpoint={checkpoint_generation_space!r}. "
            "Use the deployment config matching this checkpoint's generation route."
        )

    resolved = deepcopy(dict(checkpoint_config))
    runtime_guidance = dict(runtime_config.get("guidance", {}))
    if "ig" in runtime_guidance:
        resolved.setdefault("guidance", {})["ig"] = deepcopy(runtime_guidance["ig"])
    runtime_visual = (
        dict(runtime_config.get("model", {}))
        .get("intent_encoder", {})
        .get("visual_encoder", {})
    )
    resolved_visual = (
        resolved.setdefault("model", {})
        .setdefault("intent_encoder", {})
        .setdefault("visual_encoder", {})
    )
    for key in _VISUAL_RUNTIME_OVERRIDE_KEYS:
        if key in runtime_visual:
            resolved_visual[key] = deepcopy(runtime_visual[key])

    resolved_data = resolved.setdefault("data", {})
    for key in (
        "actor_history_frames",
        "visual_feature_cache",
        "stage1_latent_cache",
        "statistics_path",
        "state_statistics_path",
    ):
        if key in runtime_data:
            resolved_data[key] = deepcopy(runtime_data[key])

    runtime_structure = dict(runtime_config.get("model", {})).get("intent_encoder", {}).get("structure")
    checkpoint_structure = resolved.get("model", {}).get("intent_encoder", {}).get("structure")
    if runtime_structure is not None and runtime_structure != checkpoint_structure:
        raise ValueError(
            "runtime model.intent_encoder.structure conflicts with the checkpoint: "
            f"runtime={runtime_structure!r}, checkpoint={checkpoint_structure!r}. "
            "Use a checkpoint trained with the configured encoder route."
        )
    return resolved


def _resolve_stats_path(
    override_stats_path: Optional[str],
    data_cfg: Dict[str, Any],
    checkpoint_data_cfg: Dict[str, Any],
) -> str:
    stats_path = (
        override_stats_path
        or data_cfg.get("statistics_path")
        or checkpoint_data_cfg.get("statistics_path")
    )
    if not stats_path:
        raise ValueError(
            "v2_stage2 runner requires action normalizer stats. "
            "Set data.statistics_path in the policy config or pass --stats-path."
        )
    return str(stats_path)


def _require_checkpoint_normalizer_metadata(
    stats: Mapping[str, Any],
    metadata: Mapping[str, Any],
    *,
    context: str,
    allow_statistics_sha256_mismatch: bool,
) -> None:
    """Validate checkpoint normalizer metadata, optionally ignoring only its hash.

    Representation, normalization method, statistics version, and semantic field
    remain strict even when the diagnostic override is enabled.
    """
    actual = action_normalizer_metadata(stats)
    expected_sha256 = metadata.get("statistics_sha256")
    actual_sha256 = actual.get("statistics_sha256")
    legacy_sha256 = legacy_action_normalizer_fingerprint_v1(stats)
    if str(expected_sha256) == legacy_sha256:
        compatible_metadata = dict(metadata)
        compatible_metadata["statistics_sha256"] = actual_sha256
        # Older checkpoints predate the expanded provenance schema. Once the
        # legacy hash proves the quantile arrays match, absent newer fields are
        # unknown rather than conflicting.
        for key, value in actual.items():
            if key not in compatible_metadata:
                compatible_metadata[key] = value
        require_matching_action_normalizer_metadata(stats, compatible_metadata, context=context)
        print(
            "Compatibility notice: checkpoint normalizer matches the legacy v1 "
            f"fingerprint for {context}: {legacy_sha256}."
        )
        return

    if not allow_statistics_sha256_mismatch:
        require_matching_action_normalizer_metadata(stats, metadata, context=context)
        return

    if str(expected_sha256) == str(actual_sha256):
        require_matching_action_normalizer_metadata(stats, metadata, context=context)
        return

    relaxed_metadata = dict(metadata)
    relaxed_metadata["statistics_sha256"] = actual_sha256
    require_matching_action_normalizer_metadata(stats, relaxed_metadata, context=context)
    print(
        "UNSAFE WARNING: allowing checkpoint/action-normalizer SHA256 mismatch for "
        f"{context}: checkpoint={expected_sha256!r}, runtime={actual_sha256!r}. "
        "Model actions will be decoded with runtime stats and may have incorrect scale. "
        "Use only for short diagnostic simulation."
    )


def _require_native_normalizer_stats(
    stats: Mapping[str, Any],
    *,
    expected_dim: int,
    semantic_field: str,
    stats_path: str | Path | None = None,
) -> Mapping[str, Any]:
    version = str(stats.get("statistics_version", ""))
    representation = str(stats.get("representation", ""))
    actual_dim = int(stats.get("dim", stats.get("action_dim", 0)))
    actual_field = str(stats.get("semantic_field", ""))
    if (
        version == "dexjoco_native_quantile_v1"
        and representation in {"dexjoco_native", "dexjoco_native44"}
        and actual_dim == int(expected_dim)
        and actual_field == str(semantic_field)
    ):
        return stats
    where = "" if stats_path is None else f" at {stats_path}"
    raise ValueError(
        f"DexJoCo native {semantic_field} normalizer{where} must use "
        "statistics_version='dexjoco_native_quantile_v1', "
        f"dim={int(expected_dim)}, and semantic_field={semantic_field!r}; got "
        f"version={version!r}, representation={representation!r}, "
        f"dim={actual_dim}, semantic_field={actual_field!r}"
    )


def _single_hand_structural_valid_mask() -> np.ndarray:
    mask = np.ones(HAND_DIM, dtype=np.float32)
    # DexJoCo Allegro uses four fingers in a MANO-like D162 packet. The pinky
    # rotation slots and pinky keypoints are structural padding in the converter.
    mask[36:54] = 0.0
    mask[150:162] = 0.0
    return mask


def _infer_d324_runtime_valid_mask(action_abs: np.ndarray, frame_valid: np.ndarray) -> np.ndarray:
    action = np.asarray(action_abs, dtype=np.float32)
    if action.ndim != 2 or action.shape[1] != ACTION_DIM:
        raise ValueError(f"Expected D324 action/state history [T,{ACTION_DIM}], got {action.shape}")
    frame_mask = np.asarray(frame_valid, dtype=bool).reshape(-1)
    if frame_mask.shape[0] != action.shape[0]:
        raise ValueError(f"frame_valid length {frame_mask.shape[0]} does not match history length {action.shape[0]}")

    hand_mask = _single_hand_structural_valid_mask()
    valid = np.zeros_like(action, dtype=np.float32)
    for offset in (0, HAND_DIM):
        hand = action[:, offset : offset + HAND_DIM]
        active = np.any(np.abs(hand) > ACTIVE_HAND_EPS, axis=1) & frame_mask
        valid[:, offset : offset + HAND_DIM] = active[:, None].astype(np.float32) * hand_mask.reshape(1, -1)
    return valid.astype(np.float32, copy=False)


def _infer_native_runtime_valid_mask(
    raw46: np.ndarray, frame_valid: np.ndarray
) -> np.ndarray:
    state = np.asarray(raw46, dtype=np.float32)
    if state.ndim != 2 or state.shape[1] != 46:
        raise ValueError(f"Expected native state history [T,46], got {state.shape}")
    frames = np.asarray(frame_valid, dtype=bool).reshape(-1)
    if frames.shape[0] != state.shape[0]:
        raise ValueError("native frame validity length mismatch")
    valid = np.zeros_like(state, dtype=np.float32)
    right_active = (
        np.any(np.abs(state[:, :7]) > ACTIVE_HAND_EPS, axis=1) & frames
    )
    left_active = (
        np.any(np.abs(state[:, 7:14]) > ACTIVE_HAND_EPS, axis=1) & frames
    )
    valid[:, :7] = right_active[:, None]
    valid[:, 14:30] = right_active[:, None]
    valid[:, 7:14] = left_active[:, None]
    valid[:, 30:46] = left_active[:, None]
    return valid


def _infer_native_runtime_d324_mask(raw46: np.ndarray) -> np.ndarray:
    native_mask = _infer_native_runtime_valid_mask(
        np.asarray(raw46, dtype=np.float32).reshape(1, 46),
        np.ones(1, dtype=bool),
    )[0]
    mask = np.zeros(ACTION_DIM, dtype=np.float32)
    hand_mask = _single_hand_structural_valid_mask()
    if np.any(native_mask[7:14]) or np.any(native_mask[30:46]):
        mask[:HAND_DIM] = hand_mask
    if np.any(native_mask[:7]) or np.any(native_mask[14:30]):
        mask[HAND_DIM:] = hand_mask
    return mask


def _mask_native_action_for_native_proprio(
    action: np.ndarray, proprio_raw46: np.ndarray
) -> np.ndarray:
    result = np.asarray(action, dtype=np.float32).copy()
    if result.ndim != 2 or result.shape[1] != 44:
        raise ValueError(f"Expected native action chunk [T,44], got {result.shape}")
    native_mask = _infer_native_runtime_valid_mask(
        np.asarray(proprio_raw46, dtype=np.float32).reshape(1, 46),
        np.ones(1, dtype=bool),
    )[0]
    if not (np.any(native_mask[:7]) or np.any(native_mask[14:30])):
        result[:, :22] = 0.0
    if not (np.any(native_mask[7:14]) or np.any(native_mask[30:46])):
        result[:, 22:] = 0.0
    return result.astype(np.float32, copy=False)


def _mask_native_action_for_d324_proprio(
    action: np.ndarray, proprio_d324: np.ndarray
) -> np.ndarray:
    result = np.asarray(action, dtype=np.float32).copy()
    valid = _infer_d324_runtime_valid_mask(
        np.asarray(proprio_d324, dtype=np.float32).reshape(1, ACTION_DIM),
        np.ones(1, dtype=bool),
    )[0]
    if not np.any(valid[HAND_DIM:]):
        result[:, :22] = 0.0
    if not np.any(valid[:HAND_DIM]):
        result[:, 22:] = 0.0
    return result


def _ensure_batch_tensor(value: Any, device: torch.device, *, dtype: Optional[torch.dtype]) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=device)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    if tensor.dim() in {1, 2, 3, 4, 5}:
        return tensor.unsqueeze(0)
    return tensor


def _mask_to_tensor(value: Optional[np.ndarray], device: torch.device) -> Optional[torch.Tensor]:
    if value is None:
        return None
    tensor = torch.as_tensor(value, dtype=torch.bool, device=device)
    if tensor.dim() in {1, 2}:
        tensor = tensor.unsqueeze(0)
    return tensor


def _looks_like_raw_video(visual: torch.Tensor) -> bool:
    return (
        (visual.dim() == 5 and visual.shape[2] == 3 and visual.shape[3] == visual.shape[4])
        or (visual.dim() == 6 and visual.shape[3] == 3)
    )


def _validate_visual_source(model: DexterousMappingV2Runner, visual: torch.Tensor, *, role: str) -> None:
    if not _looks_like_raw_video(visual):
        return
    visual_cfg = dict(getattr(model, "visual_encoder_cfg", {}))
    if visual_cfg.get("repo_path") and visual_cfg.get("weights_path"):
        return
    raise ValueError(
        f"{role} 看起来是 raw RGB 视频/图像，但当前 v2 配置没有可用于在线编码的 "
        "V-JEPA repo_path/weights_path。训练可以使用 precomputed feature cache，"
        "部署若传原始 RGB 仍需配置同一冻结 V-JEPA 的路径。"
    )
