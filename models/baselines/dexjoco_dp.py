"""Isolated DexJoCo-style Transformer Diffusion Policy baseline.

This module intentionally has no dependency on the repository's Stage-1
encoders, Q-Formers, DexDiT, or flow-matching runner.  It follows the original
Diffusion Policy design:

* independently initialized ResNet-18 encoders for each camera;
* spatial-softmax pooling and end-to-end visual training;
* a causal time-series Transformer decoder conditioned on observation tokens;
* epsilon-prediction with a squared-cosine DDPM schedule.

The action and proprio dimensions are configurable. The isolated native
DexJoCo configuration uses raw44 robot targets and raw46 proprio, while the
legacy compatibility configuration uses normalized D324.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels: int, requested: int = 32) -> int:
    groups = min(int(requested), int(channels))
    while groups > 1 and channels % groups:
        groups -= 1
    return groups


def _group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(_group_count(channels), channels)


class SpatialSoftmax2d(nn.Module):
    """Convert convolutional maps into expected 2-D keypoint coordinates."""

    def __init__(self, in_channels: int, num_keypoints: int = 32) -> None:
        super().__init__()
        self.project = nn.Conv2d(in_channels, num_keypoints, kernel_size=1)
        self.num_keypoints = int(num_keypoints)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        logits = self.project(feature_map)
        batch, keypoints, height, width = logits.shape
        probs = logits.reshape(batch, keypoints, height * width).softmax(dim=-1)
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=logits.device, dtype=logits.dtype),
            torch.linspace(-1.0, 1.0, width, device=logits.device, dtype=logits.dtype),
            indexing="ij",
        )
        expected_x = torch.sum(probs * xs.reshape(1, 1, -1), dim=-1)
        expected_y = torch.sum(probs * ys.reshape(1, 1, -1), dim=-1)
        return torch.cat((expected_x, expected_y), dim=-1)


class ResNet18SpatialEncoder(nn.Module):
    """Unpretrained ResNet-18 with GroupNorm and spatial-softmax pooling."""

    def __init__(self, num_keypoints: int = 32) -> None:
        super().__init__()
        try:
            from torchvision.models import resnet18
        except ImportError as exc:  # pragma: no cover - deployment dependency
            raise ImportError("DexJoCo DP requires torchvision for ResNet-18") from exc
        backbone = resnet18(weights=None, norm_layer=_group_norm)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.pool = SpatialSoftmax2d(512, num_keypoints=num_keypoints)
        self.output_dim = 2 * int(num_keypoints)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.pool(self.stem(image))


class MultiCameraObservationEncoder(nn.Module):
    """Encode every camera with its own end-to-end ResNet-18."""

    def __init__(
        self,
        *,
        num_cameras: int,
        proprio_dim: int,
        condition_dim: int,
        num_keypoints: int = 32,
        crop_size: Optional[int] = 84,
    ) -> None:
        super().__init__()
        if num_cameras <= 0:
            raise ValueError("num_cameras must be positive")
        self.num_cameras = int(num_cameras)
        self.crop_size = None if crop_size is None else int(crop_size)
        self.camera_encoders = nn.ModuleList(
            ResNet18SpatialEncoder(num_keypoints=num_keypoints)
            for _ in range(self.num_cameras)
        )
        visual_dim = self.num_cameras * self.camera_encoders[0].output_dim
        self.condition_projection = nn.Sequential(
            nn.Linear(visual_dim + int(proprio_dim), condition_dim),
            nn.LayerNorm(condition_dim),
            nn.GELU(),
            nn.Linear(condition_dim, condition_dim),
        )

    def _crop(self, images: torch.Tensor) -> torch.Tensor:
        if self.crop_size is None:
            return images
        height, width = images.shape[-2:]
        crop = self.crop_size
        if crop > height or crop > width:
            raise ValueError(
                f"crop_size={crop} exceeds input resolution {(height, width)}"
            )
        if self.training:
            top = int(torch.randint(height - crop + 1, (), device=images.device).item())
            left = int(torch.randint(width - crop + 1, (), device=images.device).item())
        else:
            top = (height - crop) // 2
            left = (width - crop) // 2
        return images[..., top : top + crop, left : left + crop]

    def forward(self, images: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        if images.dim() == 5:
            images = images.unsqueeze(2)
        if images.dim() != 6:
            raise ValueError(
                "images must be [B,To,V,C,H,W] or [B,To,C,H,W], got "
                f"{tuple(images.shape)}"
            )
        batch, obs_steps, views, channels, _, _ = images.shape
        if views != self.num_cameras or channels != 3:
            raise ValueError(
                f"expected {self.num_cameras} RGB cameras, got shape {tuple(images.shape)}"
            )
        if proprio.dim() == 2:
            proprio = proprio.unsqueeze(1)
        if proprio.shape[:2] != (batch, obs_steps):
            raise ValueError(
                "proprio observation horizon does not match images: "
                f"images={tuple(images.shape)}, proprio={tuple(proprio.shape)}"
            )

        input_is_uint8 = images.dtype == torch.uint8
        images = images.float()
        if input_is_uint8:
            images = images / 255.0
        images = self._crop(images)
        camera_features = []
        for camera_index, encoder in enumerate(self.camera_encoders):
            camera_images = images[:, :, camera_index].reshape(
                batch * obs_steps, 3, images.shape[-2], images.shape[-1]
            )
            encoded = encoder(camera_images).reshape(batch, obs_steps, -1)
            camera_features.append(encoded)
        fused = torch.cat((*camera_features, proprio.float()), dim=-1)
        return self.condition_projection(fused)


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        scale = math.log(10_000.0) / max(half - 1, 1)
        frequencies = torch.exp(
            -scale * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        )
        angles = timesteps.float().unsqueeze(-1) * frequencies.unsqueeze(0)
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        if embedding.shape[-1] < self.dim:
            embedding = F.pad(embedding, (0, self.dim - embedding.shape[-1]))
        return embedding


class TimeSeriesDiffusionTransformer(nn.Module):
    """Causal action decoder with cross-attention to observation tokens."""

    def __init__(
        self,
        *,
        action_dim: int,
        horizon: int,
        model_dim: int = 768,
        depth: int = 8,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if model_dim % num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        self.horizon = int(horizon)
        self.action_projection = nn.Linear(action_dim, model_dim)
        self.action_position = nn.Parameter(torch.zeros(1, horizon + 1, model_dim))
        self.time_embedding = nn.Sequential(
            SinusoidalEmbedding(model_dim),
            nn.Linear(model_dim, model_dim * 4),
            nn.Mish(),
            nn.Linear(model_dim * 4, model_dim),
        )
        layer = nn.TransformerDecoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=int(model_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=depth)
        self.final_norm = nn.LayerNorm(model_dim)
        self.output_projection = nn.Linear(model_dim, action_dim)
        nn.init.normal_(self.action_position, std=0.02)

    def forward(
        self,
        noisy_action: torch.Tensor,
        timesteps: torch.Tensor,
        observation_tokens: torch.Tensor,
        observation_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch, horizon, _ = noisy_action.shape
        if horizon != self.horizon:
            raise ValueError(f"expected action horizon {self.horizon}, got {horizon}")
        time_token = self.time_embedding(timesteps).unsqueeze(1)
        action_tokens = self.action_projection(noisy_action)
        target = torch.cat((time_token, action_tokens), dim=1) + self.action_position
        causal_mask = torch.triu(
            torch.ones(horizon + 1, horizon + 1, device=target.device, dtype=torch.bool),
            diagonal=1,
        )
        memory_padding_mask = None
        if observation_valid_mask is not None:
            memory_padding_mask = ~observation_valid_mask.bool()
        decoded = self.decoder(
            target,
            observation_tokens,
            tgt_mask=causal_mask,
            memory_key_padding_mask=memory_padding_mask,
        )
        return self.output_projection(self.final_norm(decoded[:, 1:]))


def squared_cosine_betas(num_steps: int, offset: float = 0.008) -> torch.Tensor:
    steps = torch.arange(num_steps + 1, dtype=torch.float64)
    alpha_bar = torch.cos(((steps / num_steps + offset) / (1 + offset)) * math.pi / 2) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]
    betas = 1.0 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(1e-4, 0.999).float()


class DexJoCoDiffusionTransformerPolicy(nn.Module):
    """End-to-end DP-T policy with DDPM training and DDIM sampling."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        cfg = dict(config)
        self.action_dim = int(cfg.get("action_dim", 324))
        self.prediction_horizon = int(cfg.get("prediction_horizon", 16))
        self.observation_horizon = int(cfg.get("observation_horizon", 2))
        self.action_horizon = int(cfg.get("action_horizon", 8))
        self.num_cameras = int(cfg.get("num_cameras", 1))
        self.proprio_dim = int(cfg.get("proprio_dim", self.action_dim))
        self.num_diffusion_steps = int(cfg.get("num_diffusion_steps", 100))
        sample_clip_value = cfg.get("sample_clip_value", 1.0)
        self.sample_clip_value = (
            None if sample_clip_value is None else float(sample_clip_value)
        )
        model_dim = int(cfg.get("model_dim", 768))

        self.observation_encoder = MultiCameraObservationEncoder(
            num_cameras=self.num_cameras,
            proprio_dim=self.proprio_dim,
            condition_dim=model_dim,
            num_keypoints=int(cfg.get("spatial_keypoints", 32)),
            crop_size=cfg.get("crop_size", 84),
        )
        self.denoiser = TimeSeriesDiffusionTransformer(
            action_dim=self.action_dim,
            horizon=self.prediction_horizon,
            model_dim=model_dim,
            depth=int(cfg.get("depth", 8)),
            num_heads=int(cfg.get("num_heads", 12)),
            mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
            dropout=float(cfg.get("attention_dropout", 0.3)),
        )
        betas = squared_cosine_betas(self.num_diffusion_steps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", alpha_bars.sqrt())
        self.register_buffer("sqrt_one_minus_alpha_bars", (1.0 - alpha_bars).sqrt())

    def encode_observation(
        self,
        images: torch.Tensor,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        images = images[:, -self.observation_horizon :]
        proprio = proprio[:, -self.observation_horizon :]
        return self.observation_encoder(images, proprio)

    def compute_loss(
        self,
        *,
        images: torch.Tensor,
        proprio: torch.Tensor,
        action: torch.Tensor,
        action_valid_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        if action.shape[1:] != (self.prediction_horizon, self.action_dim):
            raise ValueError(
                "action target shape mismatch: expected "
                f"[B,{self.prediction_horizon},{self.action_dim}], got {tuple(action.shape)}"
            )
        observation_tokens = self.encode_observation(images, proprio)
        batch = action.shape[0]
        timesteps = torch.randint(
            self.num_diffusion_steps, (batch,), device=action.device, dtype=torch.long
        )
        noise = torch.randn_like(action)
        alpha = self.sqrt_alpha_bars[timesteps].view(batch, 1, 1)
        sigma = self.sqrt_one_minus_alpha_bars[timesteps].view(batch, 1, 1)
        noisy_action = alpha * action + sigma * noise
        predicted_noise = self.denoiser(noisy_action, timesteps, observation_tokens)
        squared_error = (predicted_noise.float() - noise.float()).square()
        if action_valid_mask is not None:
            mask = action_valid_mask.to(dtype=squared_error.dtype)
            loss = (squared_error * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            loss = squared_error.mean()
        return {"loss": loss, "noise_mse": loss.detach()}

    @torch.no_grad()
    def predict_action(
        self,
        *,
        images: torch.Tensor,
        proprio: torch.Tensor,
        num_inference_steps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, torch.Tensor]:
        observation_tokens = self.encode_observation(images, proprio)
        batch = images.shape[0]
        sample = torch.randn(
            batch,
            self.prediction_horizon,
            self.action_dim,
            device=images.device,
            dtype=observation_tokens.dtype,
            generator=generator,
        )
        requested = int(num_inference_steps or self.num_diffusion_steps)
        requested = max(1, min(requested, self.num_diffusion_steps))
        schedule = torch.linspace(
            self.num_diffusion_steps - 1,
            0,
            requested,
            device=images.device,
        ).round().long().unique_consecutive()
        for index, timestep in enumerate(schedule):
            time_batch = timestep.expand(batch)
            predicted_noise = self.denoiser(sample, time_batch, observation_tokens)
            alpha_bar = self.alpha_bars[timestep]
            clean = (
                sample - torch.sqrt(1.0 - alpha_bar) * predicted_noise
            ) / torch.sqrt(alpha_bar)
            if self.sample_clip_value is not None:
                clean = clean.clamp(-self.sample_clip_value, self.sample_clip_value)
            if index + 1 == schedule.numel():
                sample = clean
                continue
            previous_alpha_bar = self.alpha_bars[schedule[index + 1]]
            # Deterministic DDIM update (eta=0).
            sample = (
                torch.sqrt(previous_alpha_bar) * clean
                + torch.sqrt(1.0 - previous_alpha_bar) * predicted_noise
            )
        # DexJoCoDPDataset starts its action window at the current observation
        # step. It does not prepend To-1 historical actions as the upstream DP
        # SequenceSampler does, so deployment consumes prediction indices 0:Ta.
        start = 0
        end = min(self.action_horizon, self.prediction_horizon)
        return {
            "action": sample[:, start:end],
            "action_pred": sample,
        }
