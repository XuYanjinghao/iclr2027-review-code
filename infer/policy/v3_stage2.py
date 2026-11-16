"""V3 Stage-2 latent-flow policy inference backend."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from os import environ
from pathlib import Path
from time import perf_counter
from typing import Any, Deque, Dict, Mapping, Optional

import numpy as np
import torch

from dataset.action_preprocessing import (
    action_norm_to_absolute,
    load_action_normalizer_stats,
    normalize_action_values,
    require_action_normalizer_stats,
    require_matching_action_normalizer_metadata,
)
from dataset.d324_coordinate_frames import (
    FIRST_PERSON_CAMERA_OPENCV,
    dexjoco_task_world_to_first_person_opencv,
    invert_rigid_transform,
    transform_absolute_d324,
)
from infer.policy.base import (
    PolicyBackend,
    PolicyBackendConfig,
    PolicyObservation,
    PolicyPrediction,
    PolicyStatus,
)
from infer.policy.pi_rtc import apply_pi_rtc_velocity_correction, get_prefix_weights
from infer.policy.session import SessionStore
from infer.policy.v2_stage2 import (
    _infer_d324_runtime_valid_mask,
    _sample_step_history,
)
from models.v3.release_paths import prepare_checkpoint, resolve_config
from models.v3.stage2_runner import V3Stage2Runner, recover_clean_latent
from train.common.config_loader import load_config


REPO_ROOT = Path(__file__).resolve().parents[2]
_VISUAL_RUNTIME_KEYS = {
    "feature_source",
    "repo_path",
    "weights_path",
    "checkpoint_key",
    "strict_load",
    "image_size",
    "patch_size",
    "tubelet_size",
}


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _read_v3_checkpoint(path_like: str | Path) -> dict[str, Any]:
    path = _resolve_project_path(path_like)
    if not path.is_file():
        raise FileNotFoundError(f"v3_stage2 checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_state_dict"), Mapping):
        raise ValueError(f"v3_stage2 checkpoint is missing model_state_dict: {path}")
    if str(payload.get("stage", "")) != "v3_stage2_latent_flow":
        raise ValueError(f"v3_stage2 checkpoint stage mismatch: {payload.get('stage')!r}")
    return prepare_checkpoint(payload, path)


def _runtime_model_config(
    runtime_config: Mapping[str, Any], checkpoint_config: Mapping[str, Any]
) -> dict[str, Any]:
    """Keep checkpoint architecture while replacing deployment-only visual I/O."""

    config = deepcopy(dict(checkpoint_config or runtime_config))
    runtime_visual = dict(dict(runtime_config.get("model", {})).get("actor_visual", {}))
    model = dict(config.get("model", {}))
    visual = dict(model.get("actor_visual", {}))
    for key in _VISUAL_RUNTIME_KEYS:
        if key in runtime_visual:
            visual[key] = runtime_visual[key]
    model["actor_visual"] = visual
    config["model"] = model
    return config


def _normalizer_metadata_for_dataset(
    metadata: Any, dataset_name: str
) -> Mapping[str, Any] | None:
    if not isinstance(metadata, Mapping):
        return None
    per_dataset = metadata.get("per_dataset")
    if isinstance(per_dataset, Mapping):
        selected = per_dataset.get(dataset_name)
        return selected if isinstance(selected, Mapping) else None
    return metadata


def _expand_bimanual_prefix(
    prefix: np.ndarray,
    current_normalized: np.ndarray,
    valid_mask: np.ndarray,
    *,
    source_hand_dim: int = 162,
    output_hand_dim: int = 99,
) -> np.ndarray:
    """Safely restore decoder D198 output to the runtime D324 packet."""

    prediction = np.asarray(prefix, dtype=np.float32)
    expected_dim = 2 * int(output_hand_dim)
    if prediction.ndim != 2 or prediction.shape[1] != expected_dim:
        raise ValueError(f"V3 decoder output must be [H,{expected_dim}], got {prediction.shape}")
    current = np.asarray(current_normalized, dtype=np.float32).reshape(-1)
    full_dim = 2 * int(source_hand_dim)
    if current.shape != (full_dim,):
        raise ValueError(f"current normalized state must be [{full_dim}], got {current.shape}")
    validity = np.asarray(valid_mask, dtype=bool).reshape(-1)
    if validity.shape != (full_dim,):
        raise ValueError(f"runtime validity must be [{full_dim}], got {validity.shape}")

    output = np.repeat(current[None, :], prediction.shape[0], axis=0)
    for source_start, prediction_start in ((0, 0), (source_hand_dim, output_hand_dim)):
        target = slice(source_start, source_start + output_hand_dim)
        predicted = prediction[:, prediction_start : prediction_start + output_hand_dim]
        output[:, target] = np.where(validity[target][None, :], predicted, output[:, target])
    return output.astype(np.float32, copy=False)


def _apply_v3_pi_rtc_velocity_correction(
    velocity: torch.Tensor,
    flow_state: torch.Tensor,
    terminal_action: torch.Tensor,
    previous_action_chunk: torch.Tensor,
    overlap_weights: torch.Tensor,
    noise_time: torch.Tensor,
    *,
    max_guidance_weight: float = 5.0,
) -> torch.Tensor:
    """Adapt the shared clean-time PI correction to V3's reverse time axis."""

    clean_time = 1.0 - noise_time
    corrected_forward_velocity = apply_pi_rtc_velocity_correction(
        -velocity,
        flow_state,
        terminal_action,
        previous_action_chunk,
        overlap_weights,
        clean_time,
        max_guidance_weight=max_guidance_weight,
    )
    return -corrected_forward_velocity


class V3Stage2PolicyBackend(PolicyBackend):
    """Run actor-only V3 latent flow from two causal RGB frames."""

    def __init__(self, config: PolicyBackendConfig) -> None:
        super().__init__(config)
        if not config.checkpoint_path:
            raise ValueError("v3_stage2 runner requires checkpoint_path")

        self.store = SessionStore()
        runtime_config = resolve_config(load_config(config.config_path), config.config_path)
        checkpoint = _read_v3_checkpoint(config.checkpoint_path)
        checkpoint_config = checkpoint.get("config")
        self.model_config = _runtime_model_config(
            runtime_config,
            checkpoint_config if isinstance(checkpoint_config, Mapping) else {},
        )
        if config.latent_stats_path:
            self.model_config.setdefault("model", {}).setdefault("latent_codec", {})[
                "statistics_path"
            ] = str(config.latent_stats_path)
        self.device = torch.device(
            config.device if config.device != "cuda" or torch.cuda.is_available() else "cpu"
        )
        deployment_cfg = dict(
            dict(runtime_config.get("simulation", {})).get("deployment", {}) or {}
        )
        self._deployment_only = bool(deployment_cfg.get("inference_only", False))
        projection_cfg = dict(runtime_config.get("simulation", {}).get("raw_action_projection", {}))
        self._raw_action_projection = bool(projection_cfg.get("enabled", False))
        self._action_trace_dir = projection_cfg.get("trace_dir")
        self._action_trace_limit = int(projection_cfg.get("trace_limit", 32))
        self._action_trace_count = 0
        self._action_trace_rng = np.random.default_rng(0)
        if self._raw_action_projection:
            if self.model_config.get("model", {}).get("diffusion_target") != "raw_action":
                raise ValueError("raw_action_projection requires a raw_action checkpoint")
            self._deployment_only = False
        self.model = V3Stage2Runner(
            self.model_config,
            checkpoint=checkpoint,
            deployment_only=self._deployment_only,
        )
        bound_stats = checkpoint.get("latent_statistics")
        loaded_stats = getattr(self.model, "latent_statistics_metadata", None)
        if isinstance(bound_stats, Mapping) and bound_stats.get("file_sha256"):
            actual_sha = loaded_stats.get("file_sha256") if isinstance(loaded_stats, Mapping) else None
            if actual_sha != str(bound_stats["file_sha256"]):
                raise ValueError(
                    "V3 checkpoint latent-statistics SHA256 mismatch: "
                    f"checkpoint={bound_stats['file_sha256']!r}, runtime={actual_sha!r}"
                )
        checkpoint_state = checkpoint["model_state_dict"]
        if self._deployment_only:
            deployment_keys = set(self.model.state_dict())
            checkpoint_state = {
                key: value
                for key, value in checkpoint_state.items()
                if key in deployment_keys
            }
        incompatible = self.model.load_state_dict(checkpoint_state, strict=False)
        unexpected = list(incompatible.unexpected_keys)
        frozen_visual = bool(self.model_config.get("model", {}).get("actor_visual", {}).get("freeze", True))
        missing = [
            key for key in incompatible.missing_keys
            if not (frozen_visual and key.startswith("visual_encoder."))
        ]
        if unexpected or missing:
            raise ValueError(
                "V3 checkpoint/model mismatch: "
                f"missing={missing[:10]}, unexpected={unexpected[:10]}"
            )
        self.model.eval().to(self.device)
        if self._deployment_only:
            print(
                "[v3-inference] deployment-only graph: action encoder, online DiT, "
                "and online camera embedding are not loaded on GPU",
                flush=True,
            )

        compile_cfg = dict(
            dict(runtime_config.get("simulation", {})).get("inference_compile", {}) or {}
        )
        compile_env = environ.get("DEXJOCO_V3_TORCH_COMPILE", "").strip().lower()
        self._compile_enabled = bool(compile_cfg.get("enabled", False)) or compile_env in {
            "1", "true", "yes", "on"
        }
        self._compile_startup_warmup = bool(
            compile_cfg.get("startup_strict_warmup", True)
        )
        self._compile_warmup_strict = environ.get("DEXJOCO_V3_TORCH_COMPILE_MODE") != "default"
        if self._compile_enabled:
            compile_mode = environ.get(
                "DEXJOCO_V3_TORCH_COMPILE_MODE", str(compile_cfg.get("mode", "reduce-overhead"))
            )
            compile_fullgraph = bool(compile_cfg.get("fullgraph", False))
            compile_dynamic = bool(compile_cfg.get("dynamic", False))
            self._compile_input_image_size = int(
                compile_cfg.get("input_image_size", 384)
            )
            torch._dynamo.config.suppress_errors = True
            self.model.ema_dit = torch.compile(
                self.model.ema_dit, mode=compile_mode, fullgraph=compile_fullgraph, dynamic=compile_dynamic
            )
            if self.model.visual_encoder is not None:
                self.model.visual_encoder = torch.compile(
                    self.model.visual_encoder,
                    mode=compile_mode,
                    fullgraph=compile_fullgraph,
                    dynamic=compile_dynamic,
                )
            self._decode_normalized_with_input_grad = torch.compile(
                self.model.codec.decode_normalized_with_input_grad,
                mode=compile_mode,
                fullgraph=compile_fullgraph,
                dynamic=compile_dynamic,
            )
            self._decode_normalized = torch.compile(
                self.model.codec.decode_normalized,
                mode=compile_mode,
                fullgraph=compile_fullgraph,
                dynamic=compile_dynamic,
            )
            print("[v3-inference] torch.compile enabled for visual encoder, EMA DiT, and decoder", flush=True)
        else:
            self._decode_normalized_with_input_grad = (
                self.model.codec.decode_normalized_with_input_grad
            )
            self._decode_normalized = self.model.codec.decode_normalized

        if self.model.diffusion_target != "action_latent":
            # Direct-action FM already evolves in normalized action space.
            # raw_action is D324 and decoder_action is the legacy D198 layout.
            self._decode_normalized_with_input_grad = self.model.inverse_target
            self._decode_normalized = self.model.inverse_target
        profile_cfg = dict(
            dict(runtime_config.get("simulation", {})).get(
                "inference_profiling", {}
            )
            or {}
        )
        profile_env = environ.get("DEXJOCO_V3_INFERENCE_PROFILE", "").strip().lower()
        self._profile_enabled = bool(profile_cfg.get("enabled", False)) or profile_env in {
            "1",
            "true",
            "yes",
            "on",
        }
        self._profile_warmup = max(
            0, int(environ.get("DEXJOCO_V3_PROFILE_WARMUP", profile_cfg.get("warmup", 3)))
        )
        self._profile_log_every = max(
            1, int(environ.get("DEXJOCO_V3_PROFILE_LOG_EVERY", profile_cfg.get("log_every", 20)))
        )
        self._profile_window_size = max(
            self._profile_log_every,
            int(profile_cfg.get("window_size", 100)),
        )
        self._profile_calls = 0
        self._profile_samples: Deque[dict[str, float]] = deque(
            maxlen=self._profile_window_size
        )
        self._profile_id = Path(config.checkpoint_path).parent.name
        if self._profile_enabled and self.device.type != "cuda":
            print(
                "[v3-cuda-profile] disabled: CUDA events require a CUDA device",
                flush=True,
            )
            self._profile_enabled = False
        elif self._profile_enabled:
            print(
                "[v3-cuda-profile] enabled "
                f"id={self._profile_id} warmup={self._profile_warmup} "
                f"log_every={self._profile_log_every} "
                f"window={self._profile_window_size}",
                flush=True,
            )

        data_cfg = dict(self.model_config.get("data", {}))
        dataset_entries = [
            entry for entry in data_cfg.get("dataset_paths", []) if isinstance(entry, Mapping)
        ]
        if len(dataset_entries) != 1:
            raise ValueError("V3 online evaluation currently requires exactly one dataset source")
        dataset_entry = dataset_entries[0]
        dataset_name = str(dataset_entry.get("name", ""))
        action_stats_path = config.stats_path or dataset_entry.get(
            "statistics_path", data_cfg.get("statistics_path")
        )
        state_stats_path = dataset_entry.get(
            "state_statistics_path", data_cfg.get("state_statistics_path")
        )
        if not action_stats_path or not state_stats_path:
            raise ValueError("V3 evaluation requires action and state statistics paths")
        self.action_stats_path = _resolve_project_path(str(action_stats_path))
        self.state_stats_path = _resolve_project_path(str(state_stats_path))
        self.action_stats = load_action_normalizer_stats(self.action_stats_path)
        self.state_stats = load_action_normalizer_stats(self.state_stats_path)
        require_action_normalizer_stats(
            self.action_stats, representation="absolute_d324", stats_path=self.action_stats_path
        )
        require_action_normalizer_stats(
            self.state_stats, representation="absolute_d324", stats_path=self.state_stats_path
        )
        checkpoint_metadata = _normalizer_metadata_for_dataset(
            checkpoint.get("action_normalizer"), dataset_name
        )
        require_matching_action_normalizer_metadata(
            self.action_stats,
            checkpoint_metadata,
            context=f"V3 runtime checkpoint {config.checkpoint_path} dataset={dataset_name}",
        )

        data_schema = str(dataset_entry.get("required_data_schema", ""))
        action_reference_frame = str(self.action_stats.get("reference_frame", ""))
        self._camera_frame_tasks = tuple(
            str(task_id) for task_id in dataset_entry.get("task_filter", [])
        )
        self._camera_frame_d324 = (
            data_schema == "d324_state_action_camera_frame_v1"
            or action_reference_frame == FIRST_PERSON_CAMERA_OPENCV
        )
        if self._camera_frame_d324 and action_reference_frame != FIRST_PERSON_CAMERA_OPENCV:
            raise ValueError(
                "Camera-frame D324 evaluation requires a matching reference_frame"
            )
        if self._camera_frame_d324 and not self._camera_frame_tasks:
            raise ValueError("Camera-frame D324 evaluation requires an explicit task_filter")

        common_cfg = dict(self.model_config.get("common", {}))
        temporal_cfg = dict(data_cfg.get("temporal_sampling", {}))
        action_fps = float(temporal_cfg.get("action_fps", 30.0))
        video_fps = float(temporal_cfg.get("video_fps", 4.0))
        if action_fps <= 0 or video_fps <= 0:
            raise ValueError("V3 temporal_sampling action_fps/video_fps must be positive")
        self.visual_frame_stride = max(1, int(round(action_fps / video_fps)))
        # Training builds the two-frame causal context in source/action-frame
        # coordinates as [max(0, t - round(action_fps / video_fps)), t].  Tell
        # both runtime chunk managers how many consecutive observations must be
        # retained so deployment can apply that exact rule.
        self.raw_visual_history_span = self.visual_frame_stride + 1
        self.required_observation_history_steps = self.raw_visual_history_span
        self.pred_horizon = int(common_cfg.get("pred_horizon", self.model.contract.token_count))
        self.proprio_dim = int(common_cfg.get("state_dim", 324))
        self.action_dim = int(common_cfg.get("action_dim", 324))
        self._rgb_history: Deque[tuple[int, np.ndarray]] = deque(
            maxlen=self.visual_frame_stride + 1
        )
        if self._compile_enabled and self._compile_startup_warmup:
            self._warm_up_compiled_modules()

    def _task_camera_transform(self) -> tuple[np.ndarray, np.ndarray]:
        task_id = str(self.store.get().metadata.get("task_id", "")).strip()
        if not task_id:
            raise ValueError("Camera-frame D324 evaluation requires metadata.task_id")
        return dexjoco_task_world_to_first_person_opencv(task_id)

    def _proprio_to_model_frame(
        self, proprio_world: np.ndarray, valid_mask: np.ndarray
    ) -> np.ndarray:
        if not self._camera_frame_d324:
            return proprio_world
        rotation, translation = self._task_camera_transform()
        converted = transform_absolute_d324(proprio_world, rotation, translation)
        return converted * valid_mask.astype(np.float32)

    def _action_to_runtime_frame(
        self, action_model: np.ndarray, valid_mask: np.ndarray
    ) -> np.ndarray:
        if not self._camera_frame_d324:
            return action_model
        rotation, translation = self._task_camera_transform()
        inverse_rotation, inverse_translation = invert_rigid_transform(
            rotation, translation
        )
        converted = transform_absolute_d324(
            action_model, inverse_rotation, inverse_translation
        )
        return converted * valid_mask.astype(np.float32)[None, :]

    def _warm_up_compiled_modules(self) -> None:
        """Compile the selected inference path before scored episodes start."""
        started = perf_counter()
        image_size = self._compile_input_image_size
        warmup_metadata: Dict[str, Any] = {}
        if self.model.task_ids:
            warmup_metadata["task_id"] = self.model.task_ids[0]
        elif self._camera_frame_d324:
            warmup_metadata["task_id"] = self._camera_frame_tasks[0]
        self.store.set_demo(
            demo_id="compile-warmup", demo_path=None, metadata=warmup_metadata
        )
        observation = PolicyObservation(
            robot_id="compile-warmup",
            platform_id="dexjoco_linux",
            step=0,
            proprio=np.zeros(self.proprio_dim, dtype=np.float32),
            image_rgb=np.zeros(
                (self.model.num_cameras, image_size, image_size, 3), dtype=np.uint8
            ),
            camera_valid_mask=np.ones(self.model.num_cameras, dtype=bool),
        )
        try:
            if self._compile_warmup_strict:
                self.predict_strict(
                    observation,
                    previous_action_chunk=np.zeros(
                        (self.pred_horizon, self.action_dim), dtype=np.float32
                    ),
                    inference_delay=0,
                    execute_horizon=min(8, self.pred_horizon),
                    prefix_attention_schedule="exp",
                    max_guidance_weight=5.0,
                )
            else:
                # Official chunking calls predict(), whose no-grad compiled
                # graph differs from RTC's differentiable graph. Compile it
                # before scored episodes, avoiding expired bootstrap chunks.
                self.predict(observation)
            torch.cuda.synchronize(self.device)
        finally:
            self.store.reset()
            self._rgb_history.clear()
        print(
            f"[v3-inference] compile warmup complete in {perf_counter() - started:.2f}s",
            flush=True,
        )

    def _current_task_indices(self, *, batch_size: int = 1) -> torch.Tensor | None:
        """Resolve the task condition recorded by the evaluation handshake."""
        if not self.model.task_ids:
            return None
        task_id = str(self.store.get().metadata.get("task_id", "")).strip()
        if not task_id:
            raise ValueError(
                "V3 task-ID-conditioned inference requires metadata.task_id"
            )
        if task_id not in self.model.task_id_to_index:
            raise ValueError(
                f"Unknown V3 Stage-2 task ID {task_id!r}; "
                f"configured={list(self.model.task_ids)}"
            )
        return torch.full(
            (batch_size,),
            self.model.task_id_to_index[task_id],
            device=self.device,
            dtype=torch.long,
        )

    def health(self) -> PolicyStatus:
        state = self.store.get()
        return PolicyStatus(
            mode="v3_stage2",
            device=str(self.device),
            demo_encoded=state.demo_encoded,
            demo_id=state.demo_id,
            camera_names=tuple(self.model.camera_names),
            action_horizon=self.pred_horizon,
            action_dim=self.action_dim,
            action_space="mano_d324",
            proprio_dim=self.proprio_dim,
            rtc_supported=True,
        )

    def encode_demo(
        self, *, demo_id: str, demo_path: Optional[str], metadata: Dict[str, Any]
    ) -> str:
        # V3 Stage-2 is actor-only. Keep the shared runtime handshake/session
        # semantics without decoding a demonstration that the model never uses.
        self.store.set_demo(
            demo_id=demo_id,
            demo_path=demo_path,
            metadata=dict(metadata),
        )
        self._rgb_history.clear()
        return "V3 Stage-2 is actor-only and does not use demo intent"

    @torch.inference_mode()
    def predict(self, observation: PolicyObservation) -> PolicyPrediction:
        wall_start = perf_counter()
        if not self.store.get().demo_encoded:
            raise RuntimeError("demo handshake is not complete. Call /encode_demo first.")
        proprio = np.asarray(observation.proprio, dtype=np.float32).reshape(-1)
        if proprio.shape != (self.proprio_dim,):
            raise ValueError(
                f"v3_stage2 expects proprio dim {self.proprio_dim}, got {proprio.size}"
            )
        cuda_events = self._start_cuda_profile()
        images, frame_validity, camera_validity = self._actor_images(observation)
        image_ready = perf_counter()
        state_mask = _infer_d324_runtime_valid_mask(
            proprio.reshape(1, -1), np.ones(1, dtype=bool)
        )[0]
        model_proprio = self._proprio_to_model_frame(proprio, state_mask)
        state_normalized = normalize_action_values(
            model_proprio.reshape(1, -1), self.state_stats, state_mask.reshape(1, -1)
        )[0]
        state_tensor = torch.as_tensor(
            state_normalized, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        state_validity = torch.as_tensor(
            state_mask, dtype=torch.bool, device=self.device
        ).unsqueeze(0)
        generator = torch.Generator(device=self.device).manual_seed(
            int(observation.step)
        )
        condition_ready = perf_counter()
        self._record_cuda_event(cuda_events, "input_ready")
        with self._autocast():
            generated_action = self.model.predict_action(
                images,
                state_tensor,
                generator=generator,
                use_ema=True,
                camera_validity=camera_validity,
                frame_validity=frame_validity,
                state_validity=state_validity,
                task_indices=self._current_task_indices(batch_size=state_tensor.shape[0]),
                cuda_profile_events=cuda_events,
            )
        model_returned = perf_counter()
        decoded_prefix = self._postprocess_raw_action(generated_action, state_validity)
        prefix_np = decoded_prefix[0].detach().float().clamp(-1.0, 1.0).cpu().numpy()
        output_on_cpu = perf_counter()
        self._record_cuda_event(cuda_events, "output_copy_end")
        self._synchronize_cuda_profile(cuda_events)
        current_action_normalized = normalize_action_values(
            model_proprio.reshape(1, -1), self.action_stats
        )[0]
        action_normalized = _expand_bimanual_prefix(
            prefix_np,
            current_action_normalized,
            state_mask,
            source_hand_dim=int(self.model.decoder.source_hand_dim),
            output_hand_dim=int(self.model.decoder.output_hand_dim),
        )
        action_absolute = action_norm_to_absolute(
            action_normalized,
            self.action_stats,
            anchor_state=model_proprio,
        )
        action_absolute = self._action_to_runtime_frame(action_absolute, state_mask)
        wall_end = perf_counter()
        self._update_inference_profile(
            step=int(observation.step),
            events=cuda_events,
            cpu_metrics={
                "cpu_image_prepare": (image_ready - wall_start) * 1000.0,
                "cpu_condition_prepare": (condition_ready - image_ready) * 1000.0,
                "cpu_model_call": (model_returned - condition_ready) * 1000.0,
                "cpu_output_wait_copy": (output_on_cpu - model_returned) * 1000.0,
                "cpu_action_post": (wall_end - output_on_cpu) * 1000.0,
                "wall_e2e": (wall_end - wall_start) * 1000.0,
            },
        )
        return PolicyPrediction(
            action=action_absolute.astype(np.float32, copy=False),
            model_action=action_normalized.astype(np.float32, copy=False),
            message="V3 actor-only latent-flow inference",
        )

    @torch.no_grad()
    def _postprocess_raw_action(
        self, generated_action: torch.Tensor, state_validity: torch.Tensor
    ) -> torch.Tensor:
        prefix = (
            self.model.decoder.select_target(generated_action)
            if self.model.diffusion_target == "raw_action"
            else generated_action
        )
        if self._raw_action_projection:
            validity = state_validity.unsqueeze(1).expand_as(generated_action)
            with self._autocast():
                latent = self.model.codec.encode_raw(generated_action, validity)
                prefix = self.model.codec.decode_raw(latent, validity.any(dim=-1))
        if (
            self._action_trace_dir
            and self.store.get().demo_id != "compile-warmup"
        ):
            from os import getpid

            # A fixed-size reservoir spans all episodes without retaining every chunk.
            slot = self._action_trace_count
            if slot >= self._action_trace_limit:
                slot = int(self._action_trace_rng.integers(self._action_trace_count + 1))
            self._action_trace_count += 1
            if slot >= self._action_trace_limit:
                return prefix
            task_id = str(self.store.get().metadata.get("task_id", "unknown"))
            trace_dir = _resolve_project_path(self._action_trace_dir) / task_id / str(getpid())
            trace_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                trace_dir / f"chunk_{slot:04d}.npz",
                raw=generated_action.detach().float().cpu().numpy(),
                output=prefix.detach().float().cpu().numpy(),
                valid=state_validity.cpu().numpy(),
                prediction_index=self._action_trace_count - 1,
                demo_id=str(self.store.get().demo_id),
            )
        return prefix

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
        """Run PI-VJP RTC in V3's normalized latent flow space.

        V3 integrates from noisy ``tau=1`` to clean ``tau=0``, the reverse of
        the clean-time convention used by the shared PI helper.  The velocity
        sign is therefore flipped while applying the correction and restored
        before the negative-timestep Euler update.
        """

        wall_start = perf_counter()
        if self.model.inference_solver != "euler":
            raise RuntimeError(
                "strict RTC requires a velocity/Euler V3 checkpoint; use legacy "
                "execution for historical clean-action-reconstruction checkpoints"
            )
        if not self.store.get().demo_encoded:
            raise RuntimeError("demo handshake is not complete. Call /encode_demo first.")
        proprio = np.asarray(observation.proprio, dtype=np.float32).reshape(-1)
        if proprio.shape != (self.proprio_dim,):
            raise ValueError(
                f"v3_stage2 expects proprio dim {self.proprio_dim}, got {proprio.size}"
            )

        delay = int(inference_delay)
        execute = int(execute_horizon)
        horizon = int(self.pred_horizon)
        if not (0 <= delay <= execute <= horizon - delay):
            raise ValueError(
                "PI RTC requires 0 <= inference_delay <= execute_horizon "
                f"<= H - inference_delay; got d={delay}, s={execute}, H={horizon}"
            )
        previous_np = np.asarray(previous_action_chunk, dtype=np.float32)
        if previous_np.shape != (horizon, self.action_dim):
            raise ValueError(
                "previous_action_chunk must be a normalized model-space [H,D] chunk; "
                f"expected {(horizon, self.action_dim)}, got {previous_np.shape}"
            )

        cuda_events = self._start_cuda_profile()
        images, frame_validity, camera_validity = self._actor_images(observation)
        image_ready = perf_counter()
        state_mask = _infer_d324_runtime_valid_mask(
            proprio.reshape(1, -1), np.ones(1, dtype=bool)
        )[0]
        model_proprio = self._proprio_to_model_frame(proprio, state_mask)
        state_normalized = normalize_action_values(
            model_proprio.reshape(1, -1), self.state_stats, state_mask.reshape(1, -1)
        )[0]
        state_tensor = torch.as_tensor(
            state_normalized, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        state_validity = torch.as_tensor(
            state_mask, dtype=torch.bool, device=self.device
        ).unsqueeze(0)
        generator = torch.Generator(device=self.device).manual_seed(int(observation.step))
        condition_ready = perf_counter()
        self._record_cuda_event(cuda_events, "input_ready")

        self._record_cuda_event(cuda_events, "model_start")
        with torch.no_grad(), self._autocast():
            visual_tokens, visual_mask = self.model.encode_visual(
                images,
                frame_validity=frame_validity,
                camera_validity=camera_validity,
                use_ema_camera_embedding=True,
            )
        self._record_cuda_event(cuda_events, "visual_end")
        visual_tokens = visual_tokens.detach()
        state_tensor = state_tensor.detach()
        dit_module = getattr(self.model.ema_dit, "_orig_mod", self.model.ema_dit)
        with torch.no_grad(), self._autocast():
            prepared_visual_condition = dit_module.prepare_visual_condition(visual_tokens)

        previous = torch.as_tensor(
            previous_np, device=self.device, dtype=visual_tokens.dtype
        ).unsqueeze(0)
        full_raw_action_flow = self.model.diffusion_target == "raw_action"
        if full_raw_action_flow:
            # RTC constrains the same complete D324 state evolved by FM.
            # D198 selection happens only after sampling.
            previous_flow_action = previous
            flow_validity = state_validity.unsqueeze(1)
        else:
            previous_flow_action = self.model.decoder.select_target(previous)
            flow_validity = self.model.decoder.select_target(state_validity).unsqueeze(1)
        overlap_weights = get_prefix_weights(
            delay,
            horizon - execute,
            horizon,
            prefix_attention_schedule,
            device=self.device,
            dtype=visual_tokens.dtype,
        ).view(1, horizon, 1) * flow_validity.to(dtype=visual_tokens.dtype)
        noise = torch.randn(
            1,
            self.model.contract.token_count,
            self.model.target_dim,
            device=self.device,
            dtype=visual_tokens.dtype,
            generator=generator,
        )
        steps = int(self.model.num_inference_steps)
        dt = -1.0 / float(steps)
        z = noise
        self._record_cuda_event(cuda_events, "flow_start")
        with torch.enable_grad(), self._autocast():
            for step_index in range(steps):
                z = z.detach().requires_grad_(True)
                tau = torch.full(
                    (z.shape[0],),
                    1.0 + step_index * dt,
                    device=z.device,
                    dtype=z.dtype,
                )
                velocity = self.model.ema_dit(
                    z,
                    tau,
                    visual_tokens,
                    state_tensor,
                    state_validity=state_validity,
                    visual_mask=visual_mask,
                    prepared_visual_condition=prepared_visual_condition,
                    task_indices=self._current_task_indices(batch_size=z.shape[0]),
                )["velocity"]
                self._record_cuda_event(cuda_events, f"flow_dit_{step_index:02d}")
                clean_latent = recover_clean_latent(z, velocity, tau)
                terminal_action = (self.model.inverse_target(clean_latent,feature_validity=state_validity)
                    if getattr(getattr(self.model,"target_transform",None),"preserves_source_validity",False)
                    else self._decode_normalized_with_input_grad(clean_latent))
                self._record_cuda_event(cuda_events, f"flow_decode_{step_index:02d}")
                velocity = _apply_v3_pi_rtc_velocity_correction(
                    velocity,
                    z,
                    terminal_action,
                    previous_flow_action,
                    overlap_weights,
                    tau,
                    max_guidance_weight=max_guidance_weight,
                )
                self._record_cuda_event(cuda_events, f"flow_vjp_{step_index:02d}")
                z = (z + dt * velocity).detach()
                self._record_cuda_event(cuda_events, f"flow_step_{step_index:02d}")
        self._record_cuda_event(cuda_events, "flow_end")

        with torch.no_grad(), self._autocast():
            generated_action = (self.model.inverse_target(z,feature_validity=state_validity)
                if getattr(getattr(self.model,"target_transform",None),"preserves_source_validity",False)
                else self._decode_normalized(z))
            decoded_prefix = self._postprocess_raw_action(generated_action, state_validity)
        self._record_cuda_event(cuda_events, "decode_end")
        model_returned = perf_counter()
        prefix_np = decoded_prefix[0].detach().float().clamp(-1.0, 1.0).cpu().numpy()
        output_on_cpu = perf_counter()
        self._record_cuda_event(cuda_events, "output_copy_end")
        self._synchronize_cuda_profile(cuda_events)
        current_action_normalized = normalize_action_values(
            model_proprio.reshape(1, -1), self.action_stats
        )[0]
        action_normalized = _expand_bimanual_prefix(
            prefix_np,
            current_action_normalized,
            state_mask,
            source_hand_dim=int(self.model.decoder.source_hand_dim),
            output_hand_dim=int(self.model.decoder.output_hand_dim),
        )
        action_absolute = action_norm_to_absolute(
            action_normalized,
            self.action_stats,
            anchor_state=model_proprio,
        )
        action_absolute = self._action_to_runtime_frame(action_absolute, state_mask)
        wall_end = perf_counter()
        self._update_inference_profile(
            step=int(observation.step),
            events=cuda_events,
            cpu_metrics={
                "cpu_image_prepare": (image_ready - wall_start) * 1000.0,
                "cpu_condition_prepare": (condition_ready - image_ready) * 1000.0,
                "cpu_model_call": (model_returned - condition_ready) * 1000.0,
                "cpu_output_wait_copy": (output_on_cpu - model_returned) * 1000.0,
                "cpu_action_post": (wall_end - output_on_cpu) * 1000.0,
                "wall_e2e": (wall_end - wall_start) * 1000.0,
            },
        )
        return PolicyPrediction(
            action=action_absolute.astype(np.float32, copy=False),
            model_action=action_normalized.astype(np.float32, copy=False),
            message=(
                "V3 PI inference-time RTC "
                f"delay={delay} execute_horizon={execute} "
                f"schedule={prefix_attention_schedule} beta={float(max_guidance_weight):g}"
            ),
        )

    def _start_cuda_profile(self) -> dict[str, torch.cuda.Event] | None:
        if not self._profile_enabled:
            return None
        events: dict[str, torch.cuda.Event] = {}
        self._record_cuda_event(events, "pipeline_start")
        return events

    @staticmethod
    def _record_cuda_event(
        events: dict[str, torch.cuda.Event] | None,
        name: str,
    ) -> None:
        if events is None:
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events[name] = event

    @staticmethod
    def _synchronize_cuda_profile(
        events: dict[str, torch.cuda.Event] | None,
    ) -> None:
        if events is not None:
            events["output_copy_end"].synchronize()

    @staticmethod
    def _cuda_elapsed(
        events: dict[str, torch.cuda.Event],
        start: str,
        end: str,
    ) -> float:
        return float(events[start].elapsed_time(events[end]))

    def _update_inference_profile(
        self,
        *,
        step: int,
        events: dict[str, torch.cuda.Event] | None,
        cpu_metrics: dict[str, float],
    ) -> None:
        if events is None:
            return
        self._profile_calls += 1
        if self._profile_calls <= self._profile_warmup:
            return

        sample = dict(cpu_metrics)
        sample.update(
            {
                "gpu_input_stage": self._cuda_elapsed(
                    events, "pipeline_start", "input_ready"
                ),
                "gpu_visual": self._cuda_elapsed(
                    events, "model_start", "visual_end"
                ),
                "gpu_flow_setup": self._cuda_elapsed(
                    events, "visual_end", "flow_start"
                ),
                "gpu_flow": self._cuda_elapsed(events, "flow_start", "flow_end"),
                "gpu_decode": self._cuda_elapsed(events, "flow_end", "decode_end"),
                "gpu_d2h": self._cuda_elapsed(
                    events, "decode_end", "output_copy_end"
                ),
                "gpu_tracked": self._cuda_elapsed(
                    events, "pipeline_start", "output_copy_end"
                ),
            }
        )
        flow_step_names = sorted(
            name for name in events if name.startswith("flow_step_")
        )
        previous = "flow_start"
        for index, name in enumerate(flow_step_names, start=1):
            sample[f"gpu_flow_step_{index:02d}"] = self._cuda_elapsed(
                events, previous, name
            )
            previous = name
        if "flow_dit_00" in events:
            component_totals = {"dit": 0.0, "decode": 0.0, "vjp": 0.0, "update": 0.0}
            previous = "flow_start"
            for index, step_end in enumerate(flow_step_names):
                dit_end = f"flow_dit_{index:02d}"
                decode_end = f"flow_decode_{index:02d}"
                vjp_end = f"flow_vjp_{index:02d}"
                component_totals["dit"] += self._cuda_elapsed(events, previous, dit_end)
                component_totals["decode"] += self._cuda_elapsed(events, dit_end, decode_end)
                component_totals["vjp"] += self._cuda_elapsed(events, decode_end, vjp_end)
                component_totals["update"] += self._cuda_elapsed(events, vjp_end, step_end)
                previous = step_end
            for name, total in component_totals.items():
                sample[f"gpu_flow_{name}"] = total
        self._profile_samples.append(sample)

        measured = self._profile_calls - self._profile_warmup
        if measured % self._profile_log_every == 0:
            self._print_inference_profile(step)

    def _print_inference_profile(self, step: int) -> None:
        samples = list(self._profile_samples)
        if not samples:
            return

        def stats(name: str) -> tuple[float, float]:
            values = np.asarray([sample[name] for sample in samples], dtype=np.float64)
            return float(values.mean()), float(np.percentile(values, 95))

        gpu_names = (
            "gpu_input_stage",
            "gpu_visual",
            "gpu_flow_setup",
            "gpu_flow",
            "gpu_decode",
            "gpu_d2h",
        )
        gpu_stats = {name: stats(name) for name in gpu_names}
        tracked_mean, tracked_p95 = stats("gpu_tracked")
        e2e_mean, e2e_p95 = stats("wall_e2e")
        bottleneck = max(gpu_names, key=lambda name: gpu_stats[name][0])

        def gpu_field(name: str) -> str:
            mean, p95 = gpu_stats[name]
            share = 100.0 * mean / max(tracked_mean, 1e-6)
            return f"{name.removeprefix('gpu_')}={mean:.1f}/{p95:.1f}ms({share:.0f}%)"

        cpu_names = (
            "cpu_image_prepare",
            "cpu_condition_prepare",
            "cpu_model_call",
            "cpu_output_wait_copy",
            "cpu_action_post",
        )
        cpu_text = " ".join(
            f"{name.removeprefix('cpu_')}={stats(name)[0]:.1f}/{stats(name)[1]:.1f}ms"
            for name in cpu_names
        )
        flow_step_keys = sorted(
            key for key in samples[0] if key.startswith("gpu_flow_step_")
        )
        flow_steps = ",".join(f"{stats(key)[0]:.1f}" for key in flow_step_keys)
        print(
            "[v3-cuda-profile] "
            f"id={self._profile_id} step={step} samples={len(samples)} "
            f"e2e={e2e_mean:.1f}/{e2e_p95:.1f}ms "
            f"gpu_tracked={tracked_mean:.1f}/{tracked_p95:.1f}ms "
            f"bottleneck={bottleneck.removeprefix('gpu_')}",
            flush=True,
        )
        print(
            "[v3-cuda-profile][gpu mean/p95/share] "
            + " ".join(gpu_field(name) for name in gpu_names),
            flush=True,
        )
        print(
            f"[v3-cuda-profile][flow-step mean ms] [{flow_steps}]",
            flush=True,
        )
        component_names = ("gpu_flow_dit", "gpu_flow_decode", "gpu_flow_vjp", "gpu_flow_update")
        # Component events may be absent from an individual sample when the
        # optional fine-grained CUDA instrumentation is not emitted.  Do not
        # let diagnostic logging abort an otherwise valid evaluation.
        if all(name in sample for sample in samples for name in component_names):
            component_text = " ".join(
                f"{name.removeprefix('gpu_flow_')}={stats(name)[0]:.1f}/{stats(name)[1]:.1f}ms"
                for name in component_names
            )
            print(
                "[v3-cuda-profile][flow-components total mean/p95] " + component_text,
                flush=True,
            )
        print(
            "[v3-cuda-profile][cpu-wall mean/p95] " + cpu_text,
            flush=True,
        )

    def _actor_images(
        self, observation: PolicyObservation
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if observation.image_rgb is None:
            raise ValueError("v3_stage2 requires multi-camera RGB input")
        image = np.asarray(observation.image_rgb, dtype=np.uint8)
        if image.ndim != 4 or image.shape[0] != self.model.num_cameras or image.shape[-1] != 3:
            raise ValueError(
                "v3_stage2 image_rgb must be "
                f"[V,H,W,3] with V={self.model.num_cameras}, got {image.shape}"
            )
        step = int(observation.step)
        current = image.transpose(0, 3, 1, 2).copy()
        # ``t-1,t`` in the 4-FPS visual sequence means ``t-8,t`` in the
        # 30-FPS source/action timeline used by this training configuration.
        # Match build_causal_visual_context_indices exactly, including its
        # episode-start clamp to source frame zero.
        previous_step = max(0, step - self.visual_frame_stride)
        desired_steps = [previous_step, step]
        if observation.image_rgb_history is not None:
            history = np.asarray(observation.image_rgb_history, dtype=np.uint8)
            if (
                history.ndim != 5
                or history.shape[1] != self.model.num_cameras
                or history.shape[-1] != 3
            ):
                raise ValueError(
                    "v3_stage2 image_rgb_history must be "
                    f"[T,V,H,W,3] with V={self.model.num_cameras}, got {history.shape}"
                )
            sampled, sampled_validity = _sample_step_history(
                history,
                current_step=step,
                desired_steps=desired_steps,
                fallback=image,
                row_validity=observation.history_valid_mask,
                row_steps=observation.history_steps,
            )
            frames = sampled.transpose(0, 1, 4, 2, 3).copy()
        else:
            # Compatibility for direct callers that do not provide manager
            # history. Strict/runtime-managed evaluation takes the branch above.
            self._rgb_history.append((step, current))
            by_step = {history_step: frame for history_step, frame in self._rgb_history}
            previous = by_step.get(previous_step)
            if previous is None:
                previous = current
            frames = np.stack([previous, current], axis=0)
            sampled_validity = np.asarray(
                [previous_step in by_step, True], dtype=bool
            )
        images = torch.as_tensor(frames, dtype=torch.uint8, device=self.device).unsqueeze(0)
        frame_validity = torch.as_tensor(
            sampled_validity, dtype=torch.bool, device=self.device
        ).unsqueeze(0)
        if observation.camera_valid_mask is None:
            camera_mask = np.ones(self.model.num_cameras, dtype=bool)
        else:
            camera_mask = np.asarray(observation.camera_valid_mask, dtype=bool).reshape(-1)
        if camera_mask.shape != (self.model.num_cameras,) or not camera_mask.any():
            raise ValueError(
                f"v3_stage2 camera_valid_mask must be [{self.model.num_cameras}] with one valid view"
            )
        camera_validity = torch.as_tensor(
            camera_mask, dtype=torch.bool, device=self.device
        ).unsqueeze(0)
        return images, frame_validity, camera_validity

    def _autocast(self):
        enabled = bool(self.config.use_amp and self.device.type == "cuda")
        return torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=enabled
        )

    def reset_episode(self) -> None:
        self.store.reset()
        self._rgb_history.clear()
