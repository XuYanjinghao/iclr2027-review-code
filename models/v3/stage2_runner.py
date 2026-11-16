"""Training and inference runner for the V3 latent flow policy."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from dataset.action_preprocessing import (
    load_action_normalizer_stats,
    require_matching_action_normalizer_metadata,
)
from models.v2.action import UnifiedActionDecoder
from models.v2.losses import temporal_smooth_loss
from models.v2.vjepa2 import FrozenVJEPA2VideoEncoder

from .action import V3ActionEncoder
from .dinov3 import DINOv3VideoEncoder, two_frame_validity
from .latent_codec import (
    V3ActionLatentCodec,
    V3LatentContract,
    file_sha256,
    load_latent_statistics,
    state_dict_sha256,
    validate_latent_contract,
)
from .stage2 import V3LatentDiT


def sample_beta_flow_time(
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    beta_a: float = 1.5,
    beta_b: float = 1.0,
    time_scale: float = 0.999,
    time_offset: float = 0.001,
) -> torch.Tensor:
    if beta_a <= 0 or beta_b <= 0:
        raise ValueError("flow Beta parameters must be positive")
    sample = torch.distributions.Beta(beta_a, beta_b).sample((int(batch_size),)).to(device=device)
    return (sample * float(time_scale) + float(time_offset)).to(dtype=dtype)


def construct_flow_matching_pair(
    clean_latent: torch.Tensor,
    flow_time: torch.Tensor,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    noise = torch.randn_like(clean_latent) if noise is None else noise
    if noise.shape != clean_latent.shape:
        raise ValueError("flow noise must match clean latent shape")
    if flow_time.shape != (clean_latent.shape[0],):
        raise ValueError("flow_time must be [B]")
    tau = flow_time[:, None, None].to(dtype=clean_latent.dtype)
    noisy_latent = tau * noise + (1.0 - tau) * clean_latent
    velocity_target = noise - clean_latent
    return noisy_latent, velocity_target, noise


def masked_latent_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    validity: torch.Tensor | None,
) -> torch.Tensor:
    error = (prediction.float() - target.float()).square()
    if validity is None:
        return error.mean()
    valid = validity.to(device=error.device).bool()
    if valid.shape == error.shape[:2]:
        weight = valid.unsqueeze(-1).to(error.dtype)
        denominator = weight.sum() * error.shape[-1]
    elif valid.shape == error.shape:
        weight = valid.to(error.dtype)
        denominator = weight.sum()
    else:
        raise ValueError(
            "target validity must be token-level or element-level: "
            f"expected {tuple(error.shape[:2])} or {tuple(error.shape)}, got {tuple(valid.shape)}"
        )
    return (error * weight).sum() / denominator.clamp_min(1.0)


def recover_clean_latent(
    noisy_latent: torch.Tensor,
    predicted_velocity: torch.Tensor,
    flow_time: torch.Tensor,
) -> torch.Tensor:
    """Recover the clean endpoint for z(t)=(1-t)z_clean+t*z_noise."""
    if predicted_velocity.shape != noisy_latent.shape:
        raise ValueError("predicted velocity must match noisy latent shape")
    if flow_time.shape != (noisy_latent.shape[0],):
        raise ValueError("flow_time must be [B]")
    tau = flow_time[:, None, None].to(dtype=noisy_latent.dtype)
    return noisy_latent - tau * predicted_velocity


def masked_action_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    validity: torch.Tensor | None,
) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise ValueError(
            f"decoded action prediction/target mismatch: "
            f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
        )
    error = (prediction.float() - target.float()).square()
    if validity is None:
        return error.mean()
    valid = validity.to(device=error.device).bool()
    if valid.shape != error.shape:
        raise ValueError(
            f"decoded action validity must be {tuple(error.shape)}, got {tuple(valid.shape)}"
        )
    weight = valid.to(error.dtype)
    return (error * weight).sum() / weight.sum().clamp_min(1.0)


def euler_integrate_velocity(
    initial_noise: torch.Tensor,
    velocity_fn,
    *,
    num_steps: int = 10,
    step_callback: Callable[[int], None] | None = None,
) -> torch.Tensor:
    """Integrate dz/dtau from noisy tau=1 to clean tau=0."""
    if int(num_steps) <= 0:
        raise ValueError("num_inference_steps must be positive")
    z = initial_noise
    dt = -1.0 / float(num_steps)
    for step in range(int(num_steps)):
        tau_value = 1.0 + step * dt
        tau = torch.full((z.shape[0],), tau_value, device=z.device, dtype=z.dtype)
        z = z + dt * velocity_fn(z, tau)
        if step_callback is not None:
            step_callback(step)
    return z


def iterative_denoise_clean_prediction(
    initial_noise: torch.Tensor,
    clean_prediction_fn,
    *,
    num_steps: int = 10,
    step_callback: Callable[[int], None] | None = None,
) -> torch.Tensor:
    """Deterministic diffusion update for a model that predicts clean actions."""
    if int(num_steps) <= 0:
        raise ValueError("num_inference_steps must be positive")
    sample = initial_noise
    for step in range(int(num_steps)):
        time_value = 1.0 - step / float(num_steps)
        next_time = max(0.0, 1.0 - (step + 1) / float(num_steps))
        flow_time = torch.full(
            (sample.shape[0],), time_value, device=sample.device, dtype=sample.dtype
        )
        clean = clean_prediction_fn(sample, flow_time)
        if next_time == 0.0:
            sample = clean
        else:
            noise = (sample - (1.0 - time_value) * clean) / max(time_value, 1e-6)
            sample = (1.0 - next_time) * clean + next_time * noise
        if step_callback is not None:
            step_callback(step)
    return sample


def _record_cuda_profile_event(
    events: dict[str, torch.cuda.Event] | None,
    name: str,
) -> None:
    if events is None:
        return
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    events[name] = event


def _load_checkpoint(path_like: str | Path) -> tuple[Path, Mapping[str, Any]]:
    path = Path(path_like).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"V3 Stage-2 checkpoint does not exist: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Invalid checkpoint payload: {path}")
    return path, payload


def _configured_action_normalizer_paths(config: Mapping[str, Any]) -> list[Path]:
    data_cfg = dict(config.get("data", {}))
    values: list[str] = []
    if data_cfg.get("statistics_path"):
        values.append(str(data_cfg["statistics_path"]))
    for raw_entry in data_cfg.get("dataset_paths", []):
        if isinstance(raw_entry, Mapping) and raw_entry.get("statistics_path"):
            values.append(str(raw_entry["statistics_path"]))
    unique = list(dict.fromkeys(values))
    project_root = Path(__file__).resolve().parents[2]
    paths: list[Path] = []
    for value in unique:
        path = Path(value).expanduser()
        paths.append(path if path.is_absolute() else project_root / path)
    return paths


def _verify_checkpoint_action_normalizers(
    config: Mapping[str, Any], checkpoint: Mapping[str, Any], *, context: str
) -> None:
    metadata = checkpoint.get("action_normalizer")
    if not isinstance(metadata, Mapping):
        raise ValueError(f"{context} has no action_normalizer metadata")
    per_dataset = metadata.get("per_dataset")
    data_cfg = dict(config.get("data", {}))
    project_root = Path(__file__).resolve().parents[2]
    for raw_entry in data_cfg.get("dataset_paths", []):
        if not isinstance(raw_entry, Mapping):
            continue
        name = str(raw_entry.get("name", ""))
        path_value = raw_entry.get("statistics_path", data_cfg.get("statistics_path"))
        if not name or not path_value:
            raise ValueError("Every V3 Stage-2 dataset requires named action statistics")
        path = Path(str(path_value)).expanduser()
        if not path.is_absolute():
            path = project_root / path
        stats = load_action_normalizer_stats(path)
        expected = (
            per_dataset.get(name)
            if isinstance(per_dataset, Mapping)
            else metadata
        )
        require_matching_action_normalizer_metadata(
            stats, expected, context=f"{context} dataset={name}"
        )


def _prefixed_state(payload: Mapping[str, Any], *prefixes: str) -> dict[str, torch.Tensor]:
    full = payload.get("model_state_dict", {})
    if not isinstance(full, Mapping):
        return {}
    for prefix in prefixes:
        selected = {str(key)[len(prefix):]: value for key, value in full.items() if str(key).startswith(prefix)}
        if selected:
            return selected
    return {}


def _checkpoint_embedded_codec(
    checkpoint: Mapping[str, Any],
    config: Mapping[str, Any],
    contract: V3LatentContract,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Validate and extract a complete codec embedded in a Stage-2 checkpoint."""

    checkpoint_config = checkpoint.get("config")
    if not isinstance(checkpoint_config, Mapping):
        raise ValueError("V3 Stage-2 checkpoint has no embedded training config")
    checkpoint_codec = dict(
        dict(checkpoint_config.get("model", {})).get("latent_codec", {})
    )
    validate_latent_contract(
        contract,
        {"latent_contract": checkpoint_codec},
        source="V3 Stage-2 checkpoint embedded config",
    )
    _verify_checkpoint_action_normalizers(
        config,
        checkpoint,
        context="V3 Stage-2 checkpoint embedded codec",
    )

    encoder_state = _prefixed_state(checkpoint, "codec.action_encoder.")
    decoder_state = _prefixed_state(checkpoint, "codec.action_decoder.")
    full_state = checkpoint.get("model_state_dict", {})
    if not encoder_state or not decoder_state or not isinstance(full_state, Mapping):
        raise ValueError(
            "V3 Stage-2 checkpoint does not contain a complete embedded action codec"
        )
    latent_mean = full_state.get("codec.latent_mean")
    latent_std = full_state.get("codec.latent_std")
    if not isinstance(latent_mean, torch.Tensor) or not isinstance(latent_std, torch.Tensor):
        raise ValueError(
            "V3 Stage-2 checkpoint embedded codec has no latent_mean/latent_std buffers"
        )
    mean = latent_mean.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    std = latent_std.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if mean.shape != (contract.latent_dim,) or std.shape != mean.shape:
        raise ValueError(
            "V3 Stage-2 checkpoint embedded latent stats must be "
            f"[{contract.latent_dim}], got mean={tuple(mean.shape)}, std={tuple(std.shape)}"
        )
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError(
            "V3 Stage-2 checkpoint embedded latent stats must contain finite mean "
            "and positive finite std"
        )
    return encoder_state, decoder_state, mean, std


class _DirectActionEncoderContract(nn.Module):
    """Weightless metadata contract for direct-action Stage-2."""

    def __init__(self, contract: V3LatentContract):
        super().__init__()
        self.depth = contract.encoder_depth
        self.embed_dim = contract.latent_dim
        self.horizon = contract.token_count
        self._last_k = contract.last_k

    @property
    def latent_definition(self) -> dict[str, Any]:
        first_layer = self.depth - self._last_k + 1
        return {
            "source": "last_k_layers",
            "layer_indices": list(range(first_layer, self.depth + 1)),
            "last_k": self._last_k,
            "post_norm": True,
            "aggregation": "sum",
            "scale": "mean",
        }

    def forward(self, *_args: Any, **_kwargs: Any) -> torch.Tensor:
        raise RuntimeError("direct-action Stage-2 does not use an action encoder")


class _DirectActionTargetLayout(nn.Module):
    """Weightless D324-to-decoder-layout selector for direct action targets."""

    def __init__(self, cfg: Mapping[str, Any], *, human_action_dim: int):
        super().__init__()
        cfg = dict(cfg)
        self.action_dim = int(cfg.get("action_dim", human_action_dim))
        self.target_layout = str(cfg.get("target_layout", "full")).strip().lower()
        self.source_hand_dim = int(cfg.get("source_hand_dim", 162))
        self.output_hand_dim = int(cfg.get("output_hand_dim", self.source_hand_dim))
        if self.target_layout not in {"full", "bimanual_prefix"}:
            raise ValueError("direct action target_layout must be full or bimanual_prefix")
        if self.target_layout == "bimanual_prefix" and (
            not 0 < self.output_hand_dim <= self.source_hand_dim
            or self.action_dim != 2 * self.output_hand_dim
        ):
            raise ValueError("invalid bimanual_prefix direct action target layout")

    def select_target(self, value: torch.Tensor) -> torch.Tensor:
        if self.target_layout == "full":
            if value.shape[-1] != self.action_dim:
                raise ValueError(f"full direct action target must end in {self.action_dim}")
            return value
        if value.shape[-1] == self.action_dim:
            return value
        if value.shape[-1] != 2 * self.source_hand_dim:
            raise ValueError(
                f"bimanual direct action source must end in {2 * self.source_hand_dim}"
            )
        return torch.cat(
            [
                value[..., : self.output_hand_dim],
                value[..., self.source_hand_dim : self.source_hand_dim + self.output_hand_dim],
            ],
            dim=-1,
        )

    def forward(self, *_args: Any, **_kwargs: Any) -> torch.Tensor:
        raise RuntimeError("direct-action Stage-2 has no action decoder forward")


class V3Stage2Runner(nn.Module):
    """Own the frozen codec, optional trainable vision, and latent velocity field."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        checkpoint: Mapping[str, Any] | None = None,
        deployment_only: bool = False,
    ):
        super().__init__()
        self.config = dict(config)
        self.deployment_only = bool(deployment_only)
        model_cfg = dict(self.config.get("model", {}))
        common_cfg = dict(self.config.get("common", {}))
        self.action_dim = int(common_cfg.get("action_dim", 324))
        self.diffusion_target = str(
            model_cfg.get("diffusion_target", "action_latent")
        ).lower()
        if self.diffusion_target not in {"action_latent", "raw_action", "decoder_action"}:
            raise ValueError(
                "model.diffusion_target must be action_latent, raw_action, or decoder_action"
            )
        codec_cfg = dict(model_cfg.get("latent_codec", {}))
        self.contract = V3LatentContract.from_mapping(codec_cfg)
        self.representation_version = self.contract.representation_version

        action_encoder_cfg = dict(codec_cfg.get("action_encoder", {}))
        action_encoder_cfg.setdefault("action_dim", int(common_cfg.get("action_dim", 324)))
        action_encoder_cfg.setdefault("horizon", self.contract.token_count)
        action_encoder_cfg.setdefault("embed_dim", self.contract.latent_dim)
        action_encoder_cfg.setdefault("depth", self.contract.encoder_depth)
        action_encoder_cfg["layer_aggregation"] = {
            "enabled": True,
            "last_k": self.contract.last_k,
            "mode": "sum",
            "normalize_each_layer": True,
            "scale": "mean",
        }
        decoder_cfg = dict(codec_cfg.get("action_decoder", model_cfg.get("action_decoder", {})))
        self.latent_statistics_metadata: dict[str, Any] | None = None
        if self.diffusion_target == "decoder_action":
            action_encoder = _DirectActionEncoderContract(self.contract)
            action_decoder = _DirectActionTargetLayout(
                decoder_cfg, human_action_dim=int(common_cfg.get("action_dim", 324))
            )
        else:
            action_encoder = (
                nn.Identity()
                if self.deployment_only
                else V3ActionEncoder(action_encoder_cfg)
            )
            action_decoder = UnifiedActionDecoder(
                decoder_cfg,
                latent_dim=self.contract.latent_dim,
                horizon=self.contract.token_count,
                human_action_dim=int(common_cfg.get("action_dim", 324)),
            )

        if self.diffusion_target == "decoder_action":
            # This ablation uses only the decoder's deterministic D324 -> D198
            # target layout.  Neither codec network participates in forward,
            # so requiring historical Stage-1 artifacts would be both wasteful
            # and an unnecessary launch-time dependency.
            latent_mean = torch.zeros(self.contract.latent_dim)
            latent_std = torch.ones(self.contract.latent_dim)
            print(
                "[v3:stage2] decoder_action target: skipping unused Stage-1 "
                "encoder/decoder checkpoints and latent statistics",
                flush=True,
            )
            self.codec = V3ActionLatentCodec(
                action_encoder,
                action_decoder,
                contract=self.contract,
                latent_mean=latent_mean,
                latent_std=latent_std,
                eps=float(codec_cfg.get("normalization_eps", 1e-6)),
                normalization_enabled=bool(
                    codec_cfg.get("normalization_enabled", True)
                ),
            )
        else:
            encoder_path = Path(codec_cfg["encoder_checkpoint"]).expanduser()
            decoder_path = Path(codec_cfg["decoder_checkpoint"]).expanduser()
            missing_paths = [
                path for path in (encoder_path, decoder_path) if not path.is_file()
            ]
            use_embedded_codec = bool(missing_paths and checkpoint is not None)
            if use_embedded_codec:
                encoder_state, decoder_state, latent_mean, latent_std = (
                    _checkpoint_embedded_codec(checkpoint, self.config, self.contract)
                )
                print(
                    "[v3:stage2] external Stage-1 codec missing; using complete codec "
                    f"embedded in Stage-2 checkpoint (missing={missing_paths})",
                    flush=True,
                )
            else:
                encoder_path, encoder_checkpoint = _load_checkpoint(encoder_path)
                decoder_path, decoder_checkpoint = _load_checkpoint(decoder_path)
                validate_latent_contract(
                    self.contract, encoder_checkpoint, source=str(encoder_path)
                )
                validate_latent_contract(
                    self.contract, decoder_checkpoint, source=str(decoder_path)
                )
                _verify_checkpoint_action_normalizers(
                    self.config, encoder_checkpoint, context="V3 encoder checkpoint"
                )
                if decoder_path.resolve() != encoder_path.resolve():
                    _verify_checkpoint_action_normalizers(
                        self.config, decoder_checkpoint, context="V3 decoder checkpoint"
                    )
                encoder_state = encoder_checkpoint.get("action_encoder_state_dict")
                if not isinstance(encoder_state, Mapping):
                    encoder_state = _prefixed_state(
                        encoder_checkpoint, "encoder.action_student.", "action_student."
                    )
                decoder_state = decoder_checkpoint.get("action_decoder_state_dict")
                if not isinstance(decoder_state, Mapping):
                    decoder_state = _prefixed_state(
                        decoder_checkpoint, "decoder.", "action_decoder."
                    )
                if not encoder_state or not decoder_state:
                    raise ValueError(
                        "V3 Stage-2 checkpoints must contain action encoder and decoder states"
                    )
                paired_encoder_state = decoder_checkpoint.get("action_encoder_state_dict")
                if not isinstance(paired_encoder_state, Mapping):
                    paired_encoder_state = _prefixed_state(
                        decoder_checkpoint, "encoder.action_student.", "action_student."
                    )
                if not paired_encoder_state:
                    raise ValueError(
                        "V3 decoder checkpoint must contain its paired action encoder state"
                    )
                encoder_state_hash = state_dict_sha256(encoder_state)
                paired_encoder_hash = state_dict_sha256(paired_encoder_state)
                if encoder_state_hash != paired_encoder_hash:
                    raise ValueError(
                        "V3 encoder/decoder pairing mismatch: decoder was exported with a "
                        "different action encoder"
                    )

                latent_mean, latent_std, stats_metadata = load_latent_statistics(
                    codec_cfg["statistics_path"], self.contract
                )
                expected_encoder_sha = str(
                    stats_metadata.get("encoder_state_sha256", "")
                )
                if not expected_encoder_sha or expected_encoder_sha != encoder_state_hash:
                    raise ValueError(
                        "V3 latent statistics encoder-state SHA256 mismatch: "
                        f"stats={expected_encoder_sha!r}, actual={encoder_state_hash!r}"
                    )
                normalizer_paths = _configured_action_normalizer_paths(self.config)
                expected_normalizer_hashes = dict(
                    stats_metadata.get("action_normalizer_sha256", {})
                )
                actual_normalizer_hashes = {
                    str(path): file_sha256(path) for path in normalizer_paths
                }
                if (
                    not expected_normalizer_hashes
                    or expected_normalizer_hashes != actual_normalizer_hashes
                ):
                    raise ValueError(
                        "V3 latent statistics action-normalizer SHA256 mismatch: "
                        f"stats={expected_normalizer_hashes}, actual={actual_normalizer_hashes}"
                    )

            if not self.deployment_only:
                action_encoder.load_state_dict(dict(encoder_state), strict=True)
            action_decoder.load_state_dict(dict(decoder_state), strict=True)
            self.codec = V3ActionLatentCodec(
                action_encoder,
                action_decoder,
                contract=self.contract,
                latent_mean=latent_mean,
                latent_std=latent_std,
                eps=float(codec_cfg.get("normalization_eps", 1e-6)),
                normalization_enabled=bool(
                    codec_cfg.get("normalization_enabled", True)
                ),
            )
            if not self.codec.normalization_enabled:
                print(
                    "[v3:stage2] latent normalization disabled: encoder output enters "
                    "DiT unchanged and DiT output enters decoder unchanged",
                    flush=True,
                )
            if use_embedded_codec:
                # Deployment bundles intentionally omit the external Stage-1
                # codec and use the complete codec embedded in Stage-2.  Still
                # bind the separately copied latent-statistics artifact: the
                # inference backend verifies its checkpoint-recorded SHA256.
                stats_path = codec_cfg.get("statistics_path")
                if not stats_path:
                    raise ValueError(
                        "V3 deployment with an embedded codec still requires statistics_path"
                    )
                file_mean, file_std, stats_metadata = load_latent_statistics(
                    stats_path, self.contract
                )
                if not torch.equal(file_mean.cpu(), latent_mean.cpu()) or not torch.equal(
                    file_std.cpu(), latent_std.cpu()
                ):
                    raise ValueError(
                        "V3 embedded codec latent statistics do not match statistics_path"
                    )
                expected_encoder_sha = str(
                    stats_metadata.get("encoder_state_sha256", "")
                )
                actual_encoder_sha = state_dict_sha256(encoder_state)
                if expected_encoder_sha != actual_encoder_sha:
                    raise ValueError(
                        "V3 embedded codec latent-statistics encoder-state SHA256 mismatch: "
                        f"stats={expected_encoder_sha!r}, actual={actual_encoder_sha!r}"
                    )
                self.latent_statistics_metadata = {
                    **dict(stats_metadata),
                    "source": "stage2_checkpoint_embedded_codec",
                    "path": str(Path(stats_path).expanduser().resolve()),
                    "file_sha256": file_sha256(stats_path),
                }
            else:
                self.latent_statistics_metadata = {
                    **dict(stats_metadata),
                    "path": str(
                        Path(codec_cfg["statistics_path"]).expanduser().resolve()
                    ),
                    "file_sha256": file_sha256(codec_cfg["statistics_path"]),
                }


        warp_cfg = dict(codec_cfg.get("geometry_warp", {}))
        if bool(warp_cfg.get("enabled", False)):
            if self.diffusion_target != "action_latent" or not self.codec.normalization_enabled:
                raise ValueError("Geometry warp requires normalized action_latent targets")
            from .geometry_warp import NonlinearGeometryWarp
            warp = NonlinearGeometryWarp.from_file(
                warp_cfg["artifact_path"], expected_sha256=warp_cfg["artifact_sha256"]
            )
            bound = warp.metadata
            if bound.get("latent_statistics_sha256") != self.latent_statistics_metadata["file_sha256"]:
                raise ValueError("Geometry warp was fitted with different latent statistics")
            if bound.get("dataset_paths") != self.config.get("data", {}).get("dataset_paths"):
                raise ValueError("Geometry warp training dataset selection mismatch")
            if bound.get("temporal_sampling") != self.config.get("data", {}).get("temporal_sampling"):
                raise ValueError("Geometry warp temporal sampling mismatch")
            warp_dim = getattr(warp, "dim", None)
            if warp_dim is None:
                warp_dim = warp.q.shape[0]
            if warp_dim != self.contract.latent_dim:
                raise ValueError("Geometry warp latent dimension mismatch")
            self.codec.geometry_warp = warp


        visual_cfg = dict(model_cfg.get("actor_visual", {}))
        self.visual_dim = int(visual_cfg.get("hidden_dim", 1024))
        self.freeze_visual = bool(visual_cfg.get("freeze", True))
        self.camera_names = tuple(visual_cfg.get(
            "camera_names", ("first_person", "wrist_left", "wrist_right")
        ))
        self.num_cameras = int(visual_cfg.get("num_cameras", len(self.camera_names)))
        if self.num_cameras <= 0 or len(self.camera_names) != self.num_cameras:
            raise ValueError("V3 Stage-2 num_cameras must match non-empty camera_names")
        camera_embedding = torch.empty(
            self.num_cameras, int(visual_cfg.get("hidden_dim", 1024))
        )
        nn.init.normal_(camera_embedding, std=0.02)
        if self.deployment_only:
            self.register_parameter("camera_embedding", None)
        else:
            self.camera_embedding = nn.Parameter(camera_embedding)
        self.register_buffer(
            "ema_camera_embedding",
            camera_embedding.detach().clone(),
        )
        self.visual_feature_source = str(visual_cfg.get("feature_source", "raw_video")).lower()
        self.visual_encoder: nn.Module | None = None
        if self.visual_feature_source == "raw_video":
            visual_type = str(visual_cfg.get("type", "vjepa2_1")).lower()
            if visual_type == "dinov3":
                self.visual_encoder = DINOv3VideoEncoder(
                    repo_path=visual_cfg["repo_path"],
                    weights_path=visual_cfg["weights_path"],
                    image_size=int(visual_cfg.get("image_size", 384)),
                    patch_size=int(visual_cfg.get("patch_size", 16)),
                    freeze_backbone=self.freeze_visual,
                    strict_load=bool(visual_cfg.get("strict_load", True)),
                    temporal_aggregation=str(visual_cfg.get("temporal_aggregation", "concat")),
                )
            elif visual_type == "vjepa2_1":
                self.visual_encoder = FrozenVJEPA2VideoEncoder(
                    repo_path=visual_cfg["repo_path"],
                    weights_path=visual_cfg["weights_path"],
                    checkpoint_key=visual_cfg.get("checkpoint_key", "ema_encoder"),
                    image_size=int(visual_cfg.get("image_size", 384)),
                    patch_size=int(visual_cfg.get("patch_size", 16)),
                    tubelet_size=int(visual_cfg.get("tubelet_size", 2)),
                    max_frames_per_forward=2,
                    freeze_backbone=self.freeze_visual,
                    backbone=str(visual_cfg.get("backbone", "vit_large")),
                    use_activation_checkpointing=bool(visual_cfg.get("use_activation_checkpointing", False)),
                    fixed_shape_two_frame=bool(visual_cfg.get("fixed_shape_two_frame", False)),
                    strict_load=bool(visual_cfg.get("strict_load", True)),
                    layer_aggregation={"enabled": False},
                )
            else:
                raise ValueError(f"Unsupported actor_visual.type: {visual_type!r}")
            if self.visual_encoder.output_dim != self.visual_dim:
                raise ValueError("actor_visual.hidden_dim must match the backbone output width")
        elif self.visual_feature_source not in {"precomputed", "dense_cache"}:
            raise ValueError("actor_visual.feature_source must be raw_video, precomputed, or dense_cache")
        elif not self.freeze_visual:
            raise ValueError("Visual fine-tuning requires actor_visual.feature_source=raw_video")

        dit_cfg = dict(model_cfg.get("latent_dit", {}))
        if self.diffusion_target == "raw_action":
            self.target_dim = self.action_dim
        elif self.diffusion_target == "decoder_action":
            self.target_dim = self.decoder.action_dim
        else:
            self.target_dim = self.contract.latent_dim
        self.target_transform = None
        target_transform_cfg = dict(model_cfg.get("raw_geometry_transform", {}))
        if bool(target_transform_cfg.get("enabled", False)):
            if self.diffusion_target != "raw_action":
                raise ValueError("raw_geometry_transform requires raw_action target")
            from .geometry_warp import NonlinearGeometryWarp
            transform = NonlinearGeometryWarp.from_file(
                target_transform_cfg["artifact_path"],
                expected_sha256=target_transform_cfg["artifact_sha256"],
            )
            transform_dim = getattr(transform,"dim",None)
            if transform_dim is None:
                transform_dim = transform.q.shape[0]
            if transform_dim != self.target_dim:
                raise ValueError("Raw geometry target dimension mismatch")
            bound = transform.metadata
            if bound.get("diffusion_target") != "raw_action":
                raise ValueError("Raw geometry artifact has incompatible source space")
            if bound.get("dataset_paths") != self.config.get("data", {}).get("dataset_paths"):
                raise ValueError("Raw geometry artifact dataset mismatch")
            if bound.get("temporal_sampling") != self.config.get("data", {}).get("temporal_sampling"):
                raise ValueError("Raw geometry artifact temporal sampling mismatch")
            actual = sorted(file_sha256(path) for path in _configured_action_normalizer_paths(self.config))
            if actual != bound.get("action_normalizer_hashes"):
                raise ValueError("Raw geometry artifact action normalizer mismatch")
            self.target_transform = transform
        dit_cfg.update({
            "latent_dim": self.target_dim,
            "token_count": self.contract.token_count,
            "state_dim": int(common_cfg.get("state_dim", 324)),
            "visual_dim": int(visual_cfg.get("hidden_dim", 1024)),
            "repa": dict(model_cfg.get("repa", dit_cfg.get("repa", {}))),
        })
        task_cfg = dict(model_cfg.get("task_id_conditioning", {}))
        self.task_ids = tuple(str(value).strip() for value in task_cfg.get("task_ids", []))
        self.task_id_to_index = {
            task_id: index for index, task_id in enumerate(self.task_ids)
        }
        dit_cfg["task_id_conditioning"] = {
            **task_cfg,
            "num_tasks": len(self.task_ids),
        }
        if self.deployment_only:
            self.dit = nn.Identity()
            self.ema_dit = V3LatentDiT(dit_cfg).requires_grad_(False)
        else:
            self.dit = V3LatentDiT(dit_cfg)
            self.ema_dit = copy.deepcopy(self.dit).requires_grad_(False)
        self.ema_dit.eval()

        flow_cfg = dict(model_cfg.get("flow_matching", {}))
        self.prediction_type = str(flow_cfg.get("formulation", "velocity")).lower()
        self.inference_solver = str(flow_cfg.get("solver", "euler")).lower()
        valid_prediction_solver_pairs = {
            ("velocity", "euler"),
            # Retain read compatibility for the historical D198 reconstruction
            # checkpoints. New direct-action experiments use velocity FM.
            ("clean_action", "clean_prediction"),
        }
        if (self.prediction_type, self.inference_solver) not in valid_prediction_solver_pairs:
            raise ValueError(
                "V3 Stage-2 requires velocity/Euler or legacy "
                "clean_action/clean_prediction"
            )
        if self.prediction_type == "clean_action" and self.diffusion_target != "decoder_action":
            raise ValueError("clean_action prediction is only supported for legacy decoder_action checkpoints")
        self.beta_a = float(flow_cfg.get("beta_a", 1.5))
        self.beta_b = float(flow_cfg.get("beta_b", 1.0))
        self.time_scale = float(flow_cfg.get("time_scale", 0.999))
        self.time_offset = float(flow_cfg.get("time_offset", 0.001))
        self.num_inference_steps = int(flow_cfg.get("num_inference_steps", 10))
        training_cfg = dict(self.config.get("training", {}))
        loss_weights = dict(training_cfg.get("loss_weights", {}))
        self.action_reconstruction_weight = float(
            loss_weights.get("action_reconstruction", 0.0)
        )
        self.flow_weight = float(loss_weights.get("flow", 1.0))
        self.repa_weight = float(loss_weights.get("repa", 0.5))
        self.decode_weight = float(loss_weights.get("decode", 0.0))
        self.smooth_weight = float(loss_weights.get("smooth", 0.0))
        self.ema_decay = float(training_cfg.get("ema_decay", 0.9999))
        self.setup_training_stage("v3_stage2_latent_flow")

    @property
    def action_student(self) -> nn.Module:
        return self.codec.action_encoder

    @property
    def decoder(self) -> nn.Module:
        return self.codec.action_decoder

    @property
    def latent_definition(self) -> dict[str, Any]:
        return self.contract.to_dict()

    def setup_training_stage(self, stage: str) -> None:
        if str(stage) != "v3_stage2_latent_flow":
            raise ValueError(f"Unsupported V3 Stage-2 stage: {stage!r}")
        self.codec.freeze()
        if self.visual_encoder is not None:
            self.visual_encoder.requires_grad_(not self.freeze_visual)
            self.visual_encoder.train(self.training and not self.freeze_visual)
        self.ema_dit.eval()
        self.ema_dit.requires_grad_(False)
        self.dit.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        self.codec.train(False)
        if self.visual_encoder is not None:
            self.visual_encoder.train(mode and not self.freeze_visual)
        self.ema_dit.eval()
        return self

    def encode_visual(
        self,
        actor_images: torch.Tensor,
        frame_validity: torch.Tensor | None = None,
        camera_validity: torch.Tensor | None = None,
        use_ema_camera_embedding: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = actor_images.shape[0]
        if camera_validity is None:
            camera_validity = torch.ones(
                batch_size,
                self.num_cameras,
                device=actor_images.device,
                dtype=torch.bool,
            )
        else:
            camera_validity = camera_validity.to(device=actor_images.device).bool()
            if camera_validity.shape != (batch_size, self.num_cameras):
                raise ValueError(
                    f"camera_validity must be {(batch_size, self.num_cameras)}, "
                    f"got {tuple(camera_validity.shape)}"
                )
        if not camera_validity.any(dim=1).all():
            raise ValueError("Every V3 Stage-2 sample must have at least one valid actor camera")
        if self.visual_encoder is not None:
            if (
                actor_images.ndim != 6
                or actor_images.shape[1] != 2
                or actor_images.shape[2] != self.num_cameras
                or actor_images.shape[3] != 3
            ):
                raise ValueError(
                    f"raw actor_images must be [B,2,{self.num_cameras},3,H,W], "
                    f"got {tuple(actor_images.shape)}"
                )
            with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_visual):
                dense = self.visual_encoder(
                    actor_images,
                    frame_validity=frame_validity,
                    camera_validity=camera_validity,
                )
            if getattr(self.visual_encoder, "temporal_aggregation", None) == "concat":
                if dense.shape[1:] != (self.num_cameras, 2, 576, self.visual_dim):
                    raise ValueError("DINOv3 concatenation must retain [camera,2,576,channel]")
                camera_embedding = self.ema_camera_embedding if use_ema_camera_embedding else self.camera_embedding
                dense = dense + camera_embedding[None, :, None, None, :].to(dense.dtype)
                valid_frames = two_frame_validity(actor_images, frame_validity, camera_validity)
                token_validity = valid_frames[..., None].expand(-1, -1, -1, 576)
                dense = dense * token_validity[..., None].to(dense.dtype)
                return dense.flatten(1, 3), token_validity.flatten(1)
            if dense.shape[1:4] != (self.num_cameras, 1, 576):
                raise ValueError(
                    "two-frame visual encoder output must be "
                    f"[B,{self.num_cameras},1,576,{self.visual_dim}], got {tuple(dense.shape)}"
                )
            dense = dense[:, :, 0]
        else:
            dense = actor_images
            if dense.ndim == 5 and dense.shape[2] == 1:
                dense = dense[:, :, 0]
        if dense.ndim != 4 or dense.shape[1:] != (self.num_cameras, 576, self.visual_dim):
            raise ValueError(
                f"dense actor visual tokens must be [B,{self.num_cameras},576,{self.visual_dim}], "
                f"got {tuple(dense.shape)}"
            )
        camera_embedding = (
            self.ema_camera_embedding
            if use_ema_camera_embedding
            else self.camera_embedding
        )
        dense = dense + camera_embedding[None, :, None, :].to(dtype=dense.dtype)
        token_validity = camera_validity[:, :, None].expand(-1, -1, 576)
        dense = dense * token_validity.unsqueeze(-1).to(dtype=dense.dtype)
        return dense.flatten(start_dim=1, end_dim=2), token_validity.flatten(start_dim=1)

    def transform_target(self, value: torch.Tensor, feature_validity=None) -> torch.Tensor:
        transform = getattr(self, "target_transform", None)
        if getattr(transform,"preserves_source_validity",False):
            return transform(value,feature_validity=feature_validity)
        return value if transform is None else transform(value)

    def inverse_target(self, value: torch.Tensor, feature_validity=None) -> torch.Tensor:
        transform = getattr(self, "target_transform", None)
        if getattr(transform,"preserves_source_validity",False):
            return transform.inverse(value,feature_validity=feature_validity)
        return value if transform is None else transform.inverse(value)

    def target_mse(self, prediction, target, validity):
        transform = getattr(self, "target_transform", None)
        if transform is None or getattr(transform,"preserves_source_validity",False) or validity is None or validity.shape != prediction.shape:
            return masked_latent_mse(prediction, target, validity)
        from .linear_geometry import projected_valid_residual
        # Preserve source-valid channel semantics after dense feature mixing.
        error = projected_valid_residual(prediction.float() - target.float(), validity, transform)
        return error.square().sum() / validity.to(error.dtype).sum().clamp_min(1.)

    def compute_loss_stage2(
        self,
        actor_images: torch.Tensor,
        actor_state: torch.Tensor,
        future_action: torch.Tensor,
        *,
        actor_state_valid_mask: torch.Tensor | None = None,
        future_valid: torch.Tensor | None = None,
        actor_frame_validity: torch.Tensor | None = None,
        actor_camera_valid_mask: torch.Tensor | None = None,
        task_indices: torch.Tensor | None = None,
        loss_scales: Mapping[str, torch.Tensor] | None = None,
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        if self.diffusion_target != "action_latent":
            if future_action.shape[1:] != (self.contract.token_count, self.action_dim):
                raise ValueError(
                    "direct action diffusion source must be "
                    f"[B,{self.contract.token_count},{self.action_dim}], "
                    f"got {tuple(future_action.shape)}"
                )
            if self.diffusion_target == "decoder_action":
                clean_latent = self.decoder.select_target(future_action)
                loss_validity = (
                    None
                    if future_valid is None
                    else self.decoder.select_target(future_valid).bool()
                )
            else:
                clean_latent = self.transform_target(future_action,feature_validity=future_valid)
                loss_validity = None if future_valid is None else future_valid.bool()
        else:
            with torch.no_grad():
                raw_latent = self.codec.encode_raw(future_action, future_valid)
                clean_latent = self.codec.normalize(raw_latent)
            loss_validity = (
                None if future_valid is None else future_valid.bool().any(dim=-1)
            )
        visual_tokens, visual_mask = self.encode_visual(
            actor_images,
            actor_frame_validity,
            actor_camera_valid_mask,
        )
        latent_validity = (
            None if future_valid is None else future_valid.to(device=future_action.device).bool().any(dim=-1)
        )
        flow_time = sample_beta_flow_time(
            future_action.shape[0],
            device=future_action.device,
            dtype=clean_latent.dtype,
            beta_a=self.beta_a,
            beta_b=self.beta_b,
            time_scale=self.time_scale,
            time_offset=self.time_offset,
        )
        noisy_latent, velocity_target, _ = construct_flow_matching_pair(clean_latent, flow_time)
        output = self.dit(
            noisy_latent,
            flow_time,
            visual_tokens,
            actor_state,
            state_validity=actor_state_valid_mask,
            visual_mask=visual_mask,
            latent_validity=latent_validity,
            task_indices=task_indices,
            return_repa=self.dit.repa_enabled,
        )
        if self.prediction_type == "clean_action":
            action_reconstruction_loss = masked_action_mse(
                output["prediction"], clean_latent, loss_validity
            )
            zero = action_reconstruction_loss.new_zeros(())
            loss = self.action_reconstruction_weight * action_reconstruction_loss
            return {
                "loss": loss,
                "action_reconstruction_loss": action_reconstruction_loss.detach(),
                "flow_loss": zero,
                "repa_loss": zero,
                "decode_loss": zero,
                "smooth_loss": zero,
                "flow_time_mean": flow_time.detach().mean(),
                "clean_action_std": clean_latent.detach().float().std(),
            }

        flow_loss = self.target_mse(output["velocity"], velocity_target, loss_validity)
        repa_loss = (
            self.target_mse(output["repa_prediction"], clean_latent.detach(), loss_validity)
            if self.dit.repa_enabled
            else flow_loss.new_zeros(())
        )
        if self.decode_weight > 0.0 or self.smooth_weight > 0.0:
            predicted_clean_latent = recover_clean_latent(
                noisy_latent, output["velocity"], flow_time
            )
            if self.diffusion_target == "raw_action":
                # The FM endpoint already is normalized D324. Preserve the
                # baseline's D198 reconstruction/smoothness losses through the
                # deterministic target-layout selection, without a codec pass.
                decoded_action = self.decoder.select_target(self.inverse_target(predicted_clean_latent,feature_validity=future_valid))
            else:
                decoded_action = self.codec.decode_normalized_with_input_grad(
                    predicted_clean_latent, latent_validity
                )
            decode_target = self.decoder.select_target(future_action)
            decode_validity = (
                None
                if future_valid is None
                else self.decoder.select_target(future_valid).bool()
            )
            decode_loss = masked_action_mse(
                decoded_action, decode_target, decode_validity
            )
            smooth_loss = temporal_smooth_loss(
                decoded_action, decode_target, valid_mask=decode_validity
            )
        else:
            decode_loss = flow_loss.new_zeros(())
            smooth_loss = flow_loss.new_zeros(())
        # DDP supplies one valid-element weight per objective. The default
        # path is identical to the original single-device training objective.
        scales = {} if loss_scales is None else loss_scales
        loss = (
            self.flow_weight * flow_loss * scales.get("flow", 1.0)
            + self.repa_weight * repa_loss * scales.get("repa", 1.0)
            + self.decode_weight * decode_loss * scales.get("decode", 1.0)
            + self.smooth_weight * smooth_loss * scales.get("smooth", 1.0)
        )
        return {
            "loss": loss,
            "action_reconstruction_loss": flow_loss.new_zeros(()),
            "flow_loss": flow_loss.detach(),
            "repa_loss": repa_loss.detach(),
            "decode_loss": decode_loss.detach(),
            "smooth_loss": smooth_loss.detach(),
            "flow_time_mean": flow_time.detach().mean(),
            "clean_latent_std": clean_latent.detach().float().std(),
        }

    @torch.no_grad()
    def compute_validation_stage2(
        self,
        actor_images: torch.Tensor,
        actor_state: torch.Tensor,
        future_action: torch.Tensor,
        *,
        actor_state_valid_mask: torch.Tensor | None = None,
        future_valid: torch.Tensor | None = None,
        actor_frame_validity: torch.Tensor | None = None,
        actor_camera_valid_mask: torch.Tensor | None = None,
        task_indices: torch.Tensor | None = None,
        sample: bool = False,
        seed: int = 1234,
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        if self.diffusion_target != "action_latent":
            if future_action.shape[1:] != (self.contract.token_count, self.action_dim):
                raise ValueError(
                    "direct action diffusion source must be "
                    f"[B,{self.contract.token_count},{self.action_dim}], "
                    f"got {tuple(future_action.shape)}"
                )
            if self.diffusion_target == "decoder_action":
                clean_latent = self.decoder.select_target(future_action)
                loss_validity = (
                    None
                    if future_valid is None
                    else self.decoder.select_target(future_valid).bool()
                )
            else:
                clean_latent = self.transform_target(future_action,feature_validity=future_valid)
                loss_validity = None if future_valid is None else future_valid.bool()
        else:
            raw_latent = self.codec.encode_raw(future_action, future_valid)
            clean_latent = self.codec.normalize(raw_latent)
            loss_validity = (
                None if future_valid is None else future_valid.bool().any(dim=-1)
            )
        visual_tokens, visual_mask = self.encode_visual(
            actor_images,
            actor_frame_validity,
            actor_camera_valid_mask,
            use_ema_camera_embedding=True,
        )
        latent_validity = (
            None if future_valid is None else future_valid.bool().any(dim=-1)
        )
        generator = torch.Generator(device=clean_latent.device).manual_seed(int(seed))
        noise = torch.randn(
            clean_latent.shape,
            device=clean_latent.device,
            dtype=clean_latent.dtype,
            generator=generator,
        )
        flow_time = torch.full(
            (clean_latent.shape[0],), 0.5,
            device=clean_latent.device,
            dtype=clean_latent.dtype,
        )
        noisy_latent, velocity_target, _ = construct_flow_matching_pair(
            clean_latent, flow_time, noise
        )
        output = self.ema_dit(
            noisy_latent,
            flow_time,
            visual_tokens,
            actor_state,
            state_validity=actor_state_valid_mask,
            visual_mask=visual_mask,
            latent_validity=latent_validity,
            task_indices=task_indices,
            return_repa=self.ema_dit.repa_enabled,
        )
        if self.prediction_type == "clean_action":
            action_reconstruction_loss = masked_action_mse(
                output["prediction"], clean_latent, loss_validity
            )
            zero = action_reconstruction_loss.new_zeros(())
            metrics = {
                "action_reconstruction_loss": action_reconstruction_loss,
                "flow_loss": zero,
                "repa_loss": zero,
                "decode_loss": zero,
                "smooth_loss": zero,
                "loss": self.action_reconstruction_weight * action_reconstruction_loss,
            }
        else:
            flow_loss = self.target_mse(output["velocity"], velocity_target, loss_validity)
            repa_loss = (
                self.target_mse(output["repa_prediction"], clean_latent, loss_validity)
                if self.ema_dit.repa_enabled
                else flow_loss.new_zeros(())
            )
            if self.decode_weight > 0.0 or self.smooth_weight > 0.0:
                predicted_clean_latent = recover_clean_latent(
                    noisy_latent, output["velocity"], flow_time
                )
                if self.diffusion_target == "raw_action":
                    decoded_action = self.decoder.select_target(self.inverse_target(predicted_clean_latent,feature_validity=future_valid))
                else:
                    decoded_action = self.codec.decode_normalized(
                        predicted_clean_latent, latent_validity
                    )
                decode_target = self.decoder.select_target(future_action)
                decode_validity = (
                    None
                    if future_valid is None
                    else self.decoder.select_target(future_valid).bool()
                )
                decode_loss = masked_action_mse(
                    decoded_action, decode_target, decode_validity
                )
                smooth_loss = temporal_smooth_loss(
                    decoded_action, decode_target, valid_mask=decode_validity
                )
            else:
                decode_loss = flow_loss.new_zeros(())
                smooth_loss = flow_loss.new_zeros(())
            metrics = {
                "action_reconstruction_loss": flow_loss.new_zeros(()),
                "flow_loss": flow_loss,
                "repa_loss": repa_loss,
                "decode_loss": decode_loss,
                "smooth_loss": smooth_loss,
                "loss": (
                    self.flow_weight * flow_loss
                    + self.repa_weight * repa_loss
                    + self.decode_weight * decode_loss
                    + self.smooth_weight * smooth_loss
                ),
            }
        if not sample:
            return metrics

        def prediction_fn(z: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
            output = self.ema_dit(
                z,
                tau,
                visual_tokens,
                actor_state,
                state_validity=actor_state_valid_mask,
                visual_mask=visual_mask,
                latent_validity=latent_validity,
                task_indices=task_indices,
            )
            return output[
                "prediction" if self.prediction_type == "clean_action" else "velocity"
            ]

        generated = (
            iterative_denoise_clean_prediction(
                noise, prediction_fn, num_steps=self.num_inference_steps
            )
            if self.inference_solver == "clean_prediction"
            else euler_integrate_velocity(
                noise, prediction_fn, num_steps=self.num_inference_steps
            )
        )
        metrics["latent_mse"] = self.target_mse(generated, clean_latent, loss_validity)
        cosine_generated = self.inverse_target(generated,feature_validity=loss_validity).float()
        cosine_target = self.inverse_target(clean_latent,feature_validity=loss_validity).float()
        if loss_validity is not None and loss_validity.shape == clean_latent.shape:
            element_mask = loss_validity.to(dtype=cosine_target.dtype)
            cosine_generated = cosine_generated * element_mask
            cosine_target = cosine_target * element_mask
        cosine = torch.nn.functional.cosine_similarity(
            cosine_generated, cosine_target, dim=-1
        )
        if latent_validity is None:
            metrics["latent_cosine"] = cosine.mean()
        else:
            weight = latent_validity.to(dtype=cosine.dtype)
            metrics["latent_cosine"] = (cosine * weight).sum() / weight.sum().clamp_min(1.0)
        if self.diffusion_target != "action_latent":
            action_prediction = self.inverse_target(generated,feature_validity=loss_validity)
            action_target = self.inverse_target(clean_latent,feature_validity=loss_validity)
            action_valid = (
                torch.ones_like(action_target, dtype=torch.bool)
                if loss_validity is None
                else loss_validity
            )
        else:
            action_prediction = self.codec.decode_normalized(generated, latent_validity)
            action_target = self.decoder.select_target(future_action)
            action_valid = (
                torch.ones_like(action_target, dtype=torch.bool)
                if future_valid is None
                else self.decoder.select_target(future_valid).bool()
            )
        action_error = (action_prediction.float() - action_target.float()).square()
        metrics["action_mse"] = (
            action_error * action_valid.to(action_error.dtype)
        ).sum() / action_valid.sum().clamp_min(1)
        return metrics

    @torch.no_grad()
    def post_optimizer_step(self, *, step: int, total_steps: int) -> float:
        del step, total_steps
        for ema_parameter, parameter in zip(self.ema_dit.parameters(), self.dit.parameters()):
            ema_parameter.lerp_(parameter.detach(), 1.0 - self.ema_decay)
        for ema_buffer, buffer in zip(self.ema_dit.buffers(), self.dit.buffers()):
            ema_buffer.copy_(buffer)
        self.ema_camera_embedding.lerp_(
            self.camera_embedding.detach(), 1.0 - self.ema_decay
        )
        return self.ema_decay

    @torch.no_grad()
    def predict_action(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        *,
        num_inference_steps: int | None = None,
        generator: torch.Generator | None = None,
        use_ema: bool = True,
        camera_validity: torch.Tensor | None = None,
        frame_validity: torch.Tensor | None = None,
        state_validity: torch.Tensor | None = None,
        task_ids: Sequence[object] | None = None,
        task_indices: torch.Tensor | None = None,
        cuda_profile_events: dict[str, torch.cuda.Event] | None = None,
    ) -> torch.Tensor:
        if self.deployment_only and not use_ema:
            raise RuntimeError(
                "deployment-only V3 Stage-2 omits the online DiT; use_ema must be true"
            )
        _record_cuda_profile_event(cuda_profile_events, "model_start")
        visual_tokens, visual_mask = self.encode_visual(
            images,
            frame_validity=frame_validity,
            camera_validity=camera_validity,
            use_ema_camera_embedding=use_ema,
        )
        _record_cuda_profile_event(cuda_profile_events, "visual_end")
        noise = torch.randn(
            state.shape[0],
            self.contract.token_count,
            self.target_dim,
            device=state.device,
            dtype=visual_tokens.dtype,
            generator=generator,
        )
        policy = self.ema_dit if use_ema else self.dit
        if task_ids is not None:
            if task_indices is not None:
                raise ValueError("Provide either task_ids or task_indices, not both")
            normalized = [str(value).strip() for value in task_ids]
            if len(normalized) != state.shape[0]:
                raise ValueError("task_ids must contain one entry per batch row")
            unknown = sorted({
                value for value in normalized if value not in self.task_id_to_index
            })
            if unknown:
                raise ValueError(
                    f"Unknown V3 Stage-2 task ID(s): {unknown}; "
                    f"configured={list(self.task_ids)}"
                )
            task_indices = torch.tensor(
                [self.task_id_to_index[value] for value in normalized],
                device=state.device,
                dtype=torch.long,
            )
        _record_cuda_profile_event(cuda_profile_events, "flow_start")

        def prediction_fn(z: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
            output = policy(
                z,
                tau,
                visual_tokens,
                state,
                state_validity=state_validity,
                visual_mask=visual_mask,
                task_indices=task_indices,
            )
            return output[
                "prediction" if self.prediction_type == "clean_action" else "velocity"
            ]

        def mark_flow_step(step: int) -> None:
            _record_cuda_profile_event(
                cuda_profile_events, f"flow_step_{step + 1:02d}_end"
            )

        step_callback = mark_flow_step if cuda_profile_events is not None else None

        inference_steps = int(num_inference_steps or self.num_inference_steps)
        generated_target = (
            iterative_denoise_clean_prediction(
                noise,
                prediction_fn,
                num_steps=inference_steps,
                step_callback=step_callback,
            )
            if self.inference_solver == "clean_prediction"
            else euler_integrate_velocity(
                noise,
                prediction_fn,
                num_steps=inference_steps,
                step_callback=step_callback,
            )
        )
        _record_cuda_profile_event(cuda_profile_events, "flow_end")
        decoded = (
            self.inverse_target(generated_target,feature_validity=state_validity)
            if self.diffusion_target != "action_latent"
            else self.codec.decode_normalized(generated_target)
        )
        _record_cuda_profile_event(cuda_profile_events, "decode_end")
        return decoded
