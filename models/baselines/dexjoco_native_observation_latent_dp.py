"""V2 latent-space generator with original DexJoCo DP observation conditions."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import torch
import torch.nn as nn

from models.baselines.dexjoco_dp import MultiCameraObservationEncoder
from models.v2.runner import DexterousMappingV2Runner, _cfg
from models.v2.types import ActorContextBatch, IntentDemoBatch


class DexJoCoNativeObservationLatentPolicy(DexterousMappingV2Runner):
    """Generate V2 future fused latents from DP-style RGB/raw46 context.

    The generated block, flow-matching objective, REPA head and Stage-1 action
    decoder are inherited from the V2 latent policy and configured for H30.
    Demo intent and encoded actor conditions are bypassed; two original DP observation tokens are used
    as the actor/vision condition instead.
    """

    def __init__(self, config: Mapping) -> None:
        super().__init__(config)
        observation_cfg = _cfg(
            _cfg(config.get("model", {})).get("native_observation_condition")
        )
        self.native_observation_horizon = int(observation_cfg.get("observation_horizon", 2))
        self.native_observation_encoder = MultiCameraObservationEncoder(
            num_cameras=int(observation_cfg.get("num_cameras", 2)),
            proprio_dim=int(observation_cfg.get("proprio_dim", 46)),
            condition_dim=self.model_dim,
            num_keypoints=int(observation_cfg.get("spatial_keypoints", 32)),
            crop_size=observation_cfg.get("crop_size", 84),
        )

    def _stage2_intent_condition(
        self,
        intent: IntentDemoBatch,
        task_ids: Optional[Sequence[object]],
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, None]:
        del intent, task_ids
        # The intent branch is disabled, but DexDiT still contains alternating
        # intent blocks for checkpoint compatibility.  Feed a correctly shaped
        # zero latent so its intent adaptor receives latent_dim (64), while the
        # real DP observation condition remains exclusively on the vision path.
        return torch.zeros(batch_size, 1, self.latent_dim, device=device, dtype=dtype), None

    def encode_actor_condition_with_mask(
        self, actor: ActorContextBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if actor.visual_features is None:
            raise ValueError("native observation latent policy requires raw actor RGB")
        images = actor.visual_features[:, -self.native_observation_horizon :]
        proprio = actor.proprio[:, -self.native_observation_horizon :]
        tokens = self.native_observation_encoder(images, proprio)
        if actor.valid_mask is None:
            mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        else:
            valid = actor.valid_mask.to(device=tokens.device).bool()
            if valid.dim() >= 2:
                valid = valid[:, -self.native_observation_horizon :]
            if valid.dim() == 3:
                mask = valid.any(dim=-1)
            elif valid.dim() == 2 and valid.shape == tokens.shape[:2]:
                mask = valid
            else:
                raise ValueError(
                    "native raw46 valid mask must be [B,T,46] or [B,T], got "
                    f"{tuple(valid.shape)}"
                )
        return tokens, mask

    def _forward_latent_dit(
        self,
        noisy_latent: torch.Tensor,
        proprio: Optional[torch.Tensor],
        t: torch.Tensor,
        intent_tokens: torch.Tensor,
        actor_tokens: torch.Tensor,
        actor_mask: Optional[torch.Tensor] = None,
        proprio_mask: Optional[torch.Tensor] = None,
        intent_mask: Optional[torch.Tensor] = None,
    ):
        # Keep the intent branch as a zero latent for architecture/checkpoint
        # compatibility.  DP RGB/raw46 tokens belong only to the vision path;
        # passing them through intent_adaptor would mismatch latent_dim=64.
        return super()._forward_latent_dit(
            noisy_latent,
            proprio,
            t,
            intent_tokens,
            actor_tokens,
            actor_mask=actor_mask,
            proprio_mask=proprio_mask,
            intent_mask=intent_mask,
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
            train_decoder_last_layers=train_decoder_last_layers,
            decoder_train_last_n_layers=decoder_train_last_n_layers,
        )
        # The V2 intent/actor condition modules remain present for checkpoint
        # compatibility but are not part of this model's forward graph.
        for module in (
            self.intent_qformer,
            self.actor_qformer,
            self.actor_condition_encoder,
        ):
            for parameter in module.parameters():
                parameter.requires_grad = False
            module.eval()
        for parameter in self.native_observation_encoder.parameters():
            parameter.requires_grad = True
