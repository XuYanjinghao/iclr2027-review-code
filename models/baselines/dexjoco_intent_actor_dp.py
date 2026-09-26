"""Native raw44 DP-T conditioned by DexterousMapping V2 intent/actor tokens."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import torch
import torch.nn as nn

from models.baselines.dexjoco_dp import TimeSeriesDiffusionTransformer, squared_cosine_betas
from models.v2.runner import DexterousMappingV2Runner, _cfg
from models.v2.types import ActorContextBatch, IntentDemoBatch, TargetFutureBatch


class DexJoCoIntentActorDiffusionTransformerPolicy(DexterousMappingV2Runner):
    """Reuse V2 condition encoders while diffusing native robot actions.

    The Stage-1 visual-action encoder, intent Q-Former, actor Q-Former and robot
    token are inherited unchanged.  The latent DiT is intentionally bypassed by
    a DP-T epsilon-prediction head operating on raw44 action chunks.
    """

    def __init__(self, config: Mapping) -> None:
        super().__init__(config)
        # The inherited latent generator is not part of this ablation and has
        # no Stage-1 checkpoint keys. Drop it immediately to avoid carrying a
        # second, unused 14-layer DiT in memory.
        self.latent_dit_policy = nn.Identity()
        head_cfg = _cfg(_cfg(config.get("model", {})).get("native_action_diffusion"))
        self.native_action_dim = int(head_cfg.get("action_dim", 44))
        self.native_prediction_horizon = int(head_cfg.get("prediction_horizon", 16))
        self.native_action_horizon = int(head_cfg.get("action_horizon", 8))
        self.native_num_diffusion_steps = int(head_cfg.get("num_diffusion_steps", 100))
        denoiser_dim = int(head_cfg.get("model_dim", 768))

        self.intent_condition_projection = nn.Linear(self.model_dim, denoiser_dim)
        self.actor_condition_projection = nn.Linear(self.model_dim, denoiser_dim)
        self.condition_type_embedding = nn.Parameter(torch.zeros(1, 2, denoiser_dim))
        nn.init.normal_(self.condition_type_embedding, std=0.02)
        self.native_denoiser = TimeSeriesDiffusionTransformer(
            action_dim=self.native_action_dim,
            horizon=self.native_prediction_horizon,
            model_dim=denoiser_dim,
            depth=int(head_cfg.get("depth", 8)),
            num_heads=int(head_cfg.get("num_heads", 12)),
            mlp_ratio=float(head_cfg.get("mlp_ratio", 4.0)),
            dropout=float(head_cfg.get("attention_dropout", 0.3)),
        )
        betas = squared_cosine_betas(self.native_num_diffusion_steps)
        alpha_bars = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("native_betas", betas)
        self.register_buffer("native_alpha_bars", alpha_bars)
        self.register_buffer("native_sqrt_alpha_bars", alpha_bars.sqrt())
        self.register_buffer(
            "native_sqrt_one_minus_alpha_bars", (1.0 - alpha_bars).sqrt()
        )

    @staticmethod
    def _condition_mask(
        mask: Optional[torch.Tensor], tokens: torch.Tensor
    ) -> torch.Tensor:
        if mask is None:
            return torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        mask = mask.to(device=tokens.device).bool()
        if mask.shape != tokens.shape[:2]:
            raise ValueError(
                f"condition mask shape {tuple(mask.shape)} does not match tokens {tuple(tokens.shape[:2])}"
            )
        return mask

    def _native_condition_memory(
        self,
        intent_tokens: torch.Tensor,
        actor_tokens: torch.Tensor,
        intent_mask: Optional[torch.Tensor],
        actor_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        intent = self.intent_condition_projection(intent_tokens)
        actor = self.actor_condition_projection(actor_tokens)
        intent = intent + self.condition_type_embedding[:, 0:1]
        actor = actor + self.condition_type_embedding[:, 1:2]
        return (
            torch.cat([intent, actor], dim=1),
            torch.cat(
                [
                    self._condition_mask(intent_mask, intent),
                    self._condition_mask(actor_mask, actor),
                ],
                dim=1,
            ),
        )

    def setup_stage2_training(
        self,
        *,
        freeze_stage1: bool = True,
        train_decoder_last_layers: bool = False,
        decoder_train_last_n_layers: int = 1,
    ) -> None:
        super().setup_stage2_training(
            freeze_stage1=freeze_stage1,
            train_decoder_last_layers=False,
            decoder_train_last_n_layers=decoder_train_last_n_layers,
        )
        # These inherited generation/decoding modules are retained solely so a
        # Stage-1 checkpoint can be loaded with the exact existing key contract.
        for module in (self.latent_dit_policy, self.action_decoder):
            for parameter in module.parameters():
                parameter.requires_grad = False
            module.eval()
        for module in (
            self.intent_condition_projection,
            self.actor_condition_projection,
            self.native_denoiser,
        ):
            for parameter in module.parameters():
                parameter.requires_grad = True
        self.condition_type_embedding.requires_grad = True

    def compute_loss_stage2(
        self,
        intent: IntentDemoBatch,
        actor: ActorContextBatch,
        target: TargetFutureBatch,
        *,
        task_ids: Optional[Sequence[object]] = None,
        loss_weights: Optional[Mapping[str, float]] = None,
        t_sampling: str = "uniform",
        t_logit_mean: float = 0.0,
        t_logit_std: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        del loss_weights, t_sampling, t_logit_mean, t_logit_std
        action = target.action
        expected = (self.native_prediction_horizon, self.native_action_dim)
        if action.shape[1:] != expected:
            raise ValueError(
                f"native action target must be [B,{expected[0]},{expected[1]}], got {tuple(action.shape)}"
            )
        intent_tokens, intent_mask = self._stage2_intent_condition(
            intent,
            task_ids,
            batch_size=action.shape[0],
            device=action.device,
            dtype=action.dtype,
        )
        actor_tokens, actor_mask = self.encode_actor_condition_with_mask(actor)
        memory, memory_mask = self._native_condition_memory(
            intent_tokens, actor_tokens, intent_mask, actor_mask
        )

        batch = action.shape[0]
        timesteps = torch.randint(
            self.native_num_diffusion_steps,
            (batch,),
            device=action.device,
            dtype=torch.long,
        )
        noise = torch.randn_like(action)
        alpha = self.native_sqrt_alpha_bars[timesteps].view(batch, 1, 1)
        sigma = self.native_sqrt_one_minus_alpha_bars[timesteps].view(batch, 1, 1)
        noisy_action = alpha * action + sigma * noise
        predicted_noise = self.native_denoiser(
            noisy_action,
            timesteps,
            memory,
            observation_valid_mask=memory_mask,
        )
        squared_error = (predicted_noise.float() - noise.float()).square()
        if target.valid_mask is not None:
            mask = target.valid_mask.to(device=action.device, dtype=squared_error.dtype)
            loss = (squared_error * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            loss = squared_error.mean()
        return {
            "loss": loss,
            "noise_mse": loss.detach(),
            "intent_condition_tokens": action.new_tensor(intent_tokens.shape[1]),
            "actor_condition_tokens": action.new_tensor(actor_tokens.shape[1]),
        }

    @torch.no_grad()
    def predict_native_action(
        self,
        intent: IntentDemoBatch,
        actor: ActorContextBatch,
        *,
        task_ids: Optional[Sequence[object]] = None,
        num_inference_steps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, torch.Tensor]:
        intent_tokens, intent_mask = self._stage2_intent_condition(
            intent,
            task_ids,
            batch_size=actor.proprio.shape[0],
            device=actor.proprio.device,
            dtype=actor.proprio.dtype,
        )
        return self.predict_native_action_from_tokens(
            intent_tokens,
            actor,
            intent_mask=intent_mask,
            num_inference_steps=num_inference_steps,
            generator=generator,
        )

    @torch.no_grad()
    def predict_native_action_from_tokens(
        self,
        intent_tokens: torch.Tensor,
        actor: ActorContextBatch,
        *,
        intent_mask: Optional[torch.Tensor] = None,
        num_inference_steps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, torch.Tensor]:
        """Sample raw44 actions from already-encoded demo intent tokens."""
        actor_tokens, actor_mask = self.encode_actor_condition_with_mask(actor)
        memory, memory_mask = self._native_condition_memory(
            intent_tokens, actor_tokens, intent_mask, actor_mask
        )
        sample = torch.randn(
            actor.proprio.shape[0],
            self.native_prediction_horizon,
            self.native_action_dim,
            device=memory.device,
            dtype=memory.dtype,
            generator=generator,
        )
        requested = max(
            1,
            min(
                int(num_inference_steps or self.native_num_diffusion_steps),
                self.native_num_diffusion_steps,
            ),
        )
        schedule = torch.linspace(
            self.native_num_diffusion_steps - 1, 0, requested, device=sample.device
        ).round().long().unique_consecutive()
        for index, timestep in enumerate(schedule):
            predicted_noise = self.native_denoiser(
                sample,
                timestep.expand(sample.shape[0]),
                memory,
                observation_valid_mask=memory_mask,
            )
            alpha_bar = self.native_alpha_bars[timestep]
            clean = (
                sample - torch.sqrt(1.0 - alpha_bar) * predicted_noise
            ) / torch.sqrt(alpha_bar)
            clean = clean.clamp(-1.0, 1.0)
            if index + 1 == len(schedule):
                sample = clean
            else:
                previous_alpha = self.native_alpha_bars[schedule[index + 1]]
                sample = (
                    torch.sqrt(previous_alpha) * clean
                    + torch.sqrt(1.0 - previous_alpha) * predicted_noise
                )
        return {
            "action": sample[:, : self.native_action_horizon],
            "action_pred": sample,
        }
