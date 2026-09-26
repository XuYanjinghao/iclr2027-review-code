"""Standalone native DexJoCo DP-T with a Stage-1 latent diffusion target."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from models.baselines.dexjoco_dp import DexJoCoDiffusionTransformerPolicy
from models.v2.action import UnifiedActionDecoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


class DexJoCoLatentDiffusionTransformerPolicy(DexJoCoDiffusionTransformerPolicy):
    """Original DP observation/denoiser stack operating on frozen Stage-1 latents.

    The only changes to the standalone native DP policy are the denoised tensor
    shape and the frozen post-diffusion action decoder.  No V2 intent/actor
    condition modules, flow matching, or REPA modules are instantiated.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        cfg = dict(config)
        self.native_action_dim = int(cfg.get("action_dim", 44))
        self.latent_dim = int(cfg.get("latent_dim", 64))
        self.latent_horizon = int(cfg.get("latent_horizon", 30))
        self.decoded_action_horizon = int(
            dict(cfg.get("latent_decoder", {})).get("horizon", self.latent_horizon)
        )
        dp_cfg = dict(cfg)
        dp_cfg["action_dim"] = self.latent_dim
        dp_cfg["prediction_horizon"] = self.latent_horizon
        # Stage-1 fused latents are not quantile-normalized actions and are not
        # bounded to [-1, 1].  Keep native DP clipping as the default elsewhere.
        dp_cfg.setdefault("sample_clip_value", None)
        super().__init__(dp_cfg)
        self.register_buffer(
            "latent_normalizer_mean",
            torch.zeros(self.latent_dim, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "latent_normalizer_std",
            torch.ones(self.latent_dim, dtype=torch.float32),
            persistent=False,
        )
        self.latent_normalizer_enabled = False

        decoder_cfg = dict(cfg.get("latent_decoder", {}))
        checkpoint_value = decoder_cfg.pop("stage1_checkpoint", None)
        if not checkpoint_value:
            raise ValueError("model.latent_decoder.stage1_checkpoint is required")
        self.action_decoder = UnifiedActionDecoder(
            decoder_cfg,
            latent_dim=self.latent_dim,
            horizon=self.decoded_action_horizon,
            human_action_dim=self.native_action_dim,
        )
        self._load_frozen_action_decoder(_resolve_path(checkpoint_value))

    def set_latent_normalizer(self, stats: Mapping[str, Any]) -> None:
        mean = torch.as_tensor(stats.get("mean"), dtype=torch.float32)
        std = torch.as_tensor(stats.get("std"), dtype=torch.float32)
        expected = (self.latent_dim,)
        if mean.shape != expected or std.shape != expected:
            raise ValueError(
                f"latent normalizer mean/std must have shape {expected}, "
                f"got {tuple(mean.shape)} and {tuple(std.shape)}"
            )
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not torch.all(std > 0):
            raise ValueError("latent normalizer mean/std must be finite and std must be positive")
        self.latent_normalizer_mean.copy_(mean.to(self.latent_normalizer_mean))
        self.latent_normalizer_std.copy_(std.to(self.latent_normalizer_std))
        self.latent_normalizer_enabled = True

    def denormalize_latent(self, latent: torch.Tensor) -> torch.Tensor:
        if not self.latent_normalizer_enabled:
            return latent
        mean = self.latent_normalizer_mean.to(device=latent.device, dtype=latent.dtype)
        std = self.latent_normalizer_std.to(device=latent.device, dtype=latent.dtype)
        return latent * std + mean

    def _load_frozen_action_decoder(self, checkpoint_path: Path) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model_state_dict")
        if not isinstance(state, dict):
            raise ValueError(
                f"Stage-1 checkpoint has no model_state_dict: {checkpoint_path}"
            )
        prefix = "action_decoder."
        decoder_state = {
            key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)
        }
        if not decoder_state:
            raise ValueError(
                f"Stage-1 checkpoint has no action_decoder weights: {checkpoint_path}"
            )
        self.action_decoder.load_state_dict(decoder_state, strict=True)
        self.action_decoder.requires_grad_(False)
        self.action_decoder.eval()
        self.stage1_decoder_checkpoint = str(checkpoint_path)
        # The decoder emits actions in the Stage-1 native44 normalized space.
        # Preserve the exact statistics used to train that decoder so the
        # deployment backend cannot accidentally use a different replay-cache
        # normalizer when converting predictions back to robot coordinates.
        checkpoint_cfg = checkpoint.get("config")
        data_cfg = dict(checkpoint_cfg.get("data", {})) if isinstance(checkpoint_cfg, dict) else {}
        stats_path = data_cfg.get("native_action_statistics_path") or data_cfg.get("statistics_path")
        if stats_path:
            self.stage1_action_statistics_path = str(_resolve_path(stats_path))

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen decoder dropout must stay disabled even while the DP denoiser
        # and observation encoder train normally.
        self.action_decoder.eval()
        return self

    def compute_loss(
        self,
        *,
        images: torch.Tensor,
        proprio: torch.Tensor,
        action: torch.Tensor,
        action_valid_mask: Optional[torch.Tensor] = None,
        decoded_action: Optional[torch.Tensor] = None,
        decoded_action_valid_mask: Optional[torch.Tensor] = None,
        loss_weights: Optional[Mapping[str, float]] = None,
    ) -> dict[str, torch.Tensor]:
        if action.shape[1:] != (self.latent_horizon, self.latent_dim):
            raise ValueError(
                f"latent target must be [B,{self.latent_horizon},{self.latent_dim}], "
                f"got {tuple(action.shape)}"
            )
        if decoded_action is None or decoded_action_valid_mask is None:
            raise ValueError("latent DDPM training requires decoded raw44 action targets and masks")
        expected_action = (action.shape[0], self.decoded_action_horizon, self.native_action_dim)
        if tuple(decoded_action.shape) != expected_action:
            raise ValueError(
                f"decoded action target must be {expected_action}, got {tuple(decoded_action.shape)}"
            )

        observation_tokens = self.encode_observation(images, proprio)
        batch = action.shape[0]
        timesteps = torch.randint(
            self.num_diffusion_steps, (batch,), device=action.device, dtype=torch.long
        )
        noise = torch.randn_like(action)
        alpha = self.sqrt_alpha_bars[timesteps].view(batch, 1, 1)
        sigma = self.sqrt_one_minus_alpha_bars[timesteps].view(batch, 1, 1)
        noisy_latent = alpha * action + sigma * noise
        predicted_noise = self.denoiser(noisy_latent, timesteps, observation_tokens)

        noise_error = (predicted_noise.float() - noise.float()).square()
        if action_valid_mask is None:
            noise_mse = noise_error.mean()
            context_validity = None
        else:
            latent_mask = action_valid_mask.to(dtype=noise_error.dtype)
            noise_mse = (noise_error * latent_mask).sum() / latent_mask.sum().clamp_min(1.0)
            context_validity = latent_mask.bool().any(dim=-1)

        clean_standardized = (noisy_latent - sigma * predicted_noise) / alpha
        clean_latent = self.denormalize_latent(clean_standardized)
        action_mask = decoded_action_valid_mask.to(device=clean_latent.device, dtype=torch.float32)
        query_validity = action_mask.bool().any(dim=-1)
        action_pred = self.action_decoder(
            clean_latent,
            horizon=self.decoded_action_horizon,
            context_validity=context_validity,
            query_validity=query_validity,
        )[..., : self.native_action_dim]

        action_error = (action_pred.float() - decoded_action.float()).square()
        action_denominator = action_mask.flatten(1).sum(dim=1).clamp_min(1.0)
        action_mse_per_sample = (action_error * action_mask).flatten(1).sum(dim=1) / action_denominator
        action_rec_loss = action_mse_per_sample.mean()

        if self.decoded_action_horizon > 1:
            velocity_error = (
                (action_pred[:, 1:].float() - action_pred[:, :-1].float())
                - (decoded_action[:, 1:].float() - decoded_action[:, :-1].float())
            ).square()
            velocity_mask = action_mask[:, 1:] * action_mask[:, :-1]
            velocity_denominator = velocity_mask.flatten(1).sum(dim=1).clamp_min(1.0)
            smooth_per_sample = (
                (velocity_error * velocity_mask).flatten(1).sum(dim=1) / velocity_denominator
            )
        else:
            smooth_per_sample = torch.zeros_like(action_mse_per_sample)

        # Epsilon parameterization amplifies x0 gradients by 1/sqrt(alpha_bar).
        # alpha_bar weighting cancels that terminal-SNR amplification while still
        # supervising decoded actions at every diffusion timestep.
        reconstruction_weight = alpha.square().flatten()
        decode_loss = (reconstruction_weight * action_mse_per_sample).mean()
        smooth_loss = (reconstruction_weight * smooth_per_sample).mean()
        weights = dict(loss_weights or {})
        total = (
            float(weights.get("noise", 1.0)) * noise_mse
            + float(weights.get("decode", 1.0)) * decode_loss
            + float(weights.get("smooth", 0.0)) * smooth_loss
        )
        return {
            "loss": total,
            "noise_mse": noise_mse.detach(),
            "action_rec_loss": action_rec_loss.detach(),
            "decode_loss": decode_loss.detach(),
            "smooth_loss": smooth_loss.detach(),
        }

    @torch.no_grad()
    def predict_action(
        self,
        *,
        images: torch.Tensor,
        proprio: torch.Tensor,
        num_inference_steps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, torch.Tensor]:
        latent_output = super().predict_action(
            images=images,
            proprio=proprio,
            num_inference_steps=num_inference_steps,
            generator=generator,
        )
        latent_standardized = latent_output["action_pred"]
        latent = self.denormalize_latent(latent_standardized)
        decoded = self.action_decoder(latent, horizon=self.decoded_action_horizon)
        return {
            "action": decoded[:, : min(self.action_horizon, decoded.shape[1])],
            "action_pred": decoded,
            "latent_pred": latent,
            "latent_pred_standardized": latent_standardized,
        }
