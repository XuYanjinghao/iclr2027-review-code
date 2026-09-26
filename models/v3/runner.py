"""V3 Stage-1 representation and independent decoder runner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Optional

import torch
import torch.nn as nn

from models.v2.action import UnifiedActionDecoder
from models.v2.losses import masked_smooth_l1

from .action import (
    D324_ANATOMICAL_GROUPS,
    StructuredActionMaskGenerator,
    expand_v3_group_mask,
    expand_v3_valid_mask,
    v3_group_validity,
)
from .encoder import DexterousMappingV3Encoder
from .ibot import ActionIBOT


class DexterousMappingV3Runner(nn.Module):
    def __init__(self, config: Mapping):
        super().__init__()
        self.config = dict(config)
        self.stage = str(dict(self.config.get("experiment", {})).get("stage", "v3_stage1_pretrain"))
        model_cfg = dict(self.config.get("model", {}))
        v3_cfg = dict(model_cfg.get("v3_encoder", {}))
        if self.stage == "v3_decoder_train":
            v3_cfg = {**v3_cfg, "visual": {**dict(v3_cfg.get("visual", {})), "feature_source": "precomputed"}}
        common_cfg = dict(self.config.get("common", {}))
        training_cfg = dict(self.config.get("training", {}))
        loss_weights = dict(training_cfg.get("loss_weights", {}))
        self.lambda_siglip = float(loss_weights.get("siglip", 1.0))
        self.lambda_ibot = float(loss_weights.get("ibot", 1.0))
        self.lambda_action_mae = float(loss_weights.get("action_mae", 0.0))
        self.enable_siglip = self.lambda_siglip > 0.0
        self.enable_ibot = self.lambda_ibot > 0.0
        self.enable_action_mae = self.lambda_action_mae > 0.0
        self.encoder_pretraining_objectives = {
            "siglip": self.enable_siglip,
            "ibot": self.enable_ibot,
            "action_mae": self.enable_action_mae,
        }
        self.encoder = DexterousMappingV3Encoder(
            v3_cfg,
            enable_siglip=self.enable_siglip,
        )
        latent_definition = self.encoder.action_student.latent_definition
        if latent_definition["source"] == "last_k_layers":
            latent_tag = f"last{latent_definition['last_k']}_layer_sum_{latent_definition['scale']}"
            self.representation_version = (
                f"dexterous_mapping_v3_action_d324_t30_d512_{latent_tag}_v2"
            )
        else:
            # Preserve strict reload compatibility for explicitly disabled
            # aggregation and legacy final-layer checkpoints.
            self.representation_version = (
                "dexterous_mapping_v3_action_d324_t30_d512_final_layer_v1"
            )
        self.ibot = (
            ActionIBOT(self.encoder.action_student, v3_cfg.get("ibot", {}))
            if self.enable_ibot
            else None
        )
        self.mask_generator = (
            StructuredActionMaskGenerator(dict(v3_cfg.get("ibot", {})).get("mask", {}))
            if self.enable_ibot
            else None
        )
        action_mae_cfg = dict(v3_cfg.get("action_mae", {}))
        self.action_mae_mask_generator = (
            StructuredActionMaskGenerator(action_mae_cfg.get("mask", {}))
            if self.enable_action_mae
            else None
        )
        self.action_mae_velocity_weight = float(action_mae_cfg.get("velocity_weight", 0.05))
        if self.action_mae_velocity_weight < 0.0:
            raise ValueError("V3 action-MAE velocity_weight must be non-negative")
        self.decoder = UnifiedActionDecoder(
            model_cfg.get("action_decoder", {}),
            latent_dim=self.encoder.action_student.embed_dim,
            horizon=int(common_cfg.get("pred_horizon", 30)),
            human_action_dim=int(common_cfg.get("action_dim", 324)),
        )
        self.action_mae_decoder = (
            UnifiedActionDecoder(
                model_cfg.get("action_mae_decoder", {}),
                latent_dim=self.encoder.action_student.embed_dim,
                horizon=int(common_cfg.get("pred_horizon", 30)),
                human_action_dim=int(common_cfg.get("action_dim", 324)),
            )
            if self.enable_action_mae
            else None
        )
        decoder_noise_cfg = dict(training_cfg.get("decoder_latent_noise", {}))
        self.decoder_latent_noise_enabled = bool(decoder_noise_cfg.get("enabled", False))
        self.decoder_latent_noise_normalization = str(
            decoder_noise_cfg.get("normalization", "feature_stats")
        ).lower()
        self.decoder_latent_noise_distribution = str(
            decoder_noise_cfg.get("distribution", "uniform")
        ).lower()
        self.decoder_latent_noise_tau = float(decoder_noise_cfg.get("tau", 0.0))
        self.decoder_latent_clean_probability = float(
            decoder_noise_cfg.get("clean_probability", 0.0)
        )
        self.decoder_latent_noise_warmup_steps = int(
            decoder_noise_cfg.get("warmup_steps", 0)
        )
        self.decoder_latent_noise_eps = float(decoder_noise_cfg.get("eps", 1e-5))
        if self.decoder_latent_noise_normalization != "feature_stats":
            raise ValueError("V3 decoder latent noise normalization must be 'feature_stats'")
        if self.decoder_latent_noise_distribution != "uniform":
            raise ValueError("V3 decoder latent noise distribution must be 'uniform'")
        if self.decoder_latent_noise_tau < 0.0:
            raise ValueError("V3 decoder latent noise tau must be >= 0")
        if not 0.0 <= self.decoder_latent_clean_probability <= 1.0:
            raise ValueError("V3 decoder latent clean_probability must be in [0, 1]")
        if self.decoder_latent_noise_warmup_steps < 0:
            raise ValueError("V3 decoder latent noise warmup_steps must be >= 0")
        if self.decoder_latent_noise_eps <= 0.0:
            raise ValueError("V3 decoder latent noise eps must be > 0")
        self.setup_training_stage(self.stage)

    @property
    def action_student(self):
        return self.encoder.action_student

    def encode_action(self, action: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.encoder.encode_action(action, valid_mask)

    def encode_video(self, video_or_features: torch.Tensor, frame_validity: Optional[torch.Tensor] = None):
        return self.encoder.encode_video(video_or_features, frame_validity)

    def encode_action_global(self, action: torch.Tensor, valid_mask: Optional[torch.Tensor] = None):
        return self.encoder.encode_action_global(action, valid_mask)

    def encode_video_global(self, video_or_features: torch.Tensor, frame_validity: Optional[torch.Tensor] = None):
        return self.encoder.encode_video_global(video_or_features, frame_validity)

    def setup_training_stage(self, stage: str) -> None:
        self.stage = str(stage)
        if self.stage == "v3_stage1_pretrain":
            for parameter in self.parameters():
                parameter.requires_grad = True
            for parameter in self.decoder.parameters():
                parameter.requires_grad = False
            if self.encoder.visual_encoder is not None:
                for parameter in self.encoder.visual_encoder.parameters():
                    parameter.requires_grad = False
            if self.ibot is not None:
                self.ibot._freeze_teacher()
            self.decoder.eval()
        elif self.stage == "v3_decoder_train":
            for parameter in self.parameters():
                parameter.requires_grad = False
            for parameter in self.decoder.parameters():
                parameter.requires_grad = True
            self.encoder.action_student.eval()
            if self.ibot is not None:
                self.ibot.eval()
            if self.action_mae_decoder is not None:
                self.action_mae_decoder.eval()
        else:
            raise ValueError(f"Unsupported V3 stage: {self.stage!r}")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.stage == "v3_stage1_pretrain":
            self.decoder.eval()
        else:
            self.encoder.eval()
            if self.ibot is not None:
                self.ibot.eval()
            if self.action_mae_decoder is not None:
                self.action_mae_decoder.eval()
        return self

    def compute_action_mae(
        self,
        action: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        *,
        group_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Reconstruct masked valid D324 DoFs from action-only V3 latents."""
        if self.action_mae_decoder is None or self.action_mae_mask_generator is None:
            raise RuntimeError("V3 action-MAE objective is disabled")
        dof_validity = expand_v3_valid_mask(valid_mask, action)
        group_validity = v3_group_validity(action, dof_validity)
        if group_mask is None:
            group_mask = self.action_mae_mask_generator(group_validity)
        else:
            group_mask = group_mask.to(device=action.device).bool()
            if group_mask.shape != group_validity.shape:
                raise ValueError(
                    f"action-MAE group_mask must be {tuple(group_validity.shape)}, "
                    f"got {tuple(group_mask.shape)}"
                )
            if (group_mask & ~group_validity).any():
                raise ValueError("action-MAE group_mask targets invalid anatomical groups")

        masked_dofs = expand_v3_group_mask(group_mask, action) & dof_validity
        encoded = self.action_student(
            action, dof_validity, group_mask, return_encoding=True
        )
        prediction = self.action_mae_decoder(
            encoded.tokens,
            horizon=action.shape[1],
            context_validity=encoded.timestep_validity,
            query_validity=encoded.timestep_validity,
        )
        reconstruction_loss = masked_smooth_l1(prediction, action, masked_dofs)

        if action.shape[1] < 2:
            velocity_loss = prediction.new_zeros(())
        else:
            valid_pairs = dof_validity[:, 1:] & dof_validity[:, :-1]
            masked_pairs = masked_dofs[:, 1:] | masked_dofs[:, :-1]
            velocity_loss = masked_smooth_l1(
                prediction[:, 1:] - prediction[:, :-1],
                action[:, 1:] - action[:, :-1],
                valid_pairs & masked_pairs,
            )
        loss = reconstruction_loss + self.action_mae_velocity_weight * velocity_loss
        masked_valid_count = masked_dofs.float().sum()
        valid_count = dof_validity.float().sum().clamp_min(1.0)
        return {
            "loss": loss,
            "action_mae_reconstruction_loss": reconstruction_loss.detach(),
            "action_mae_velocity_loss": velocity_loss.detach(),
            "action_mae_masked_dof_ratio": (masked_valid_count / valid_count).detach(),
            "action_mae_prediction": prediction,
            "action_mae_group_mask": group_mask,
            "action_mae_dof_mask": masked_dofs,
        }

    def compute_loss_stage1(
        self,
        visual_features: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        vision_attention_mask: Optional[torch.Tensor] = None,
        equivalence_ids: Optional[Sequence[object]] = None,
        task_ids: Optional[Sequence[object]] = None,
        optimizer_step: int = 0,
        **_: object,
    ) -> dict[str, torch.Tensor]:
        if action is None:
            raise ValueError("V3 Stage-1 requires action input")
        clean = (
            self.action_student(action, valid_mask, return_encoding=True)
            if self.enable_siglip
            else None
        )
        result: dict[str, torch.Tensor] = {}
        ibot_loss_term: torch.Tensor | None = None
        siglip_loss_term: torch.Tensor | None = None
        action_mae_loss_term: torch.Tensor | None = None

        if self.enable_ibot:
            if self.ibot is None or self.mask_generator is None:
                raise RuntimeError("V3 iBOT objective is enabled but its modules are missing")
            group_validity = (
                clean.group_validity
                if clean is not None
                else v3_group_validity(action, valid_mask)
            )
            group_mask = self.mask_generator(group_validity)
            ibot = self.ibot(
                self.action_student, action, valid_mask, group_mask, step=optimizer_step
            )
            ibot_loss_term = self.lambda_ibot * ibot["loss"]
            result.update({
                "ibot_loss": ibot["loss"].detach(),
                "ibot_masked_timestep_ratio": ibot["masked_timestep_ratio"].detach(),
                "ibot_teacher_entropy": ibot["teacher_entropy"],
                "ibot_student_entropy": ibot["student_entropy"],
                "ibot_teacher_student_agreement": ibot["teacher_student_agreement"],
                "ibot_teacher_temperature": ibot["teacher_temperature"],
            })

        if self.enable_siglip:
            if clean is None or visual_features is None or self.encoder.alignment is None:
                raise ValueError("V3 SigLIP objective requires visual_features and alignment modules")
            frame_validity = None
            if self.encoder.feature_source == "raw_video" and vision_attention_mask is not None:
                frame_validity = vision_attention_mask
            video_tokens = self.encoder.encode_video(
                visual_features, frame_validity=frame_validity
            )
            video_validity = None
            if vision_attention_mask is not None:
                valid = vision_attention_mask.to(device=video_tokens.device).bool()
                if valid.shape[1] == 2:
                    video_validity = valid.unsqueeze(-1).expand(-1, -1, 576).reshape(valid.shape[0], -1)
                elif valid.shape[1] == 4:
                    temporal_valid = valid.reshape(valid.shape[0], 2, 2).any(dim=-1)
                    video_validity = temporal_valid.unsqueeze(-1).expand(-1, -1, 576).reshape(valid.shape[0], -1)
                elif valid.shape[1] == 1152:
                    video_validity = valid
            siglip = self.encoder.alignment(
                video_tokens, clean.tokens,
                video_validity=video_validity,
                action_validity=clean.timestep_validity,
                equivalence_ids=equivalence_ids,
                task_ids=task_ids,
            )
            siglip_loss_term = self.lambda_siglip * siglip["loss"]
            result.update({
                "siglip_loss": siglip["loss"].detach(),
                "action_tokens": clean.tokens,
                "video_global": siglip["video_global"],
                "action_global": siglip["action_global"],
                "siglip_positive_similarity": siglip["positive_similarity"].detach(),
                "siglip_negative_similarity": siglip["negative_similarity"].detach(),
                "siglip_recall_at_1": siglip["video_to_action_recall_at_1"].detach(),
                "siglip_recall_at_5": siglip["video_to_action_recall_at_5"].detach(),
                "siglip_logit_scale": siglip["logit_scale_value"],
                "siglip_logit_bias": siglip["logit_bias_value"],
                "siglip_positive_loss": siglip["positive_loss"],
                "siglip_negative_loss": siglip["negative_loss"],
                "siglip_positive_pairs": siglip["positive_pairs"].detach(),
                "siglip_negative_pairs": siglip["negative_pairs"].detach(),
                "siglip_ignored_same_task_pairs": siglip["ignored_same_task_pairs"].detach(),
            })

        if self.enable_action_mae:
            action_mae = self.compute_action_mae(action, valid_mask)
            action_mae_loss_term = self.lambda_action_mae * action_mae["loss"]
            result["action_mae_loss"] = action_mae["loss"].detach()
            for key in (
                "action_mae_reconstruction_loss",
                "action_mae_velocity_loss",
                "action_mae_masked_dof_ratio",
            ):
                result[key] = action_mae[key]

        if siglip_loss_term is not None and ibot_loss_term is not None:
            # Keep the original full-objective addition order for numerical and
            # resume compatibility with existing experiments.
            total = siglip_loss_term + ibot_loss_term
        elif siglip_loss_term is not None:
            total = siglip_loss_term
        elif ibot_loss_term is not None:
            total = ibot_loss_term
        else:
            total = None
        if action_mae_loss_term is not None:
            total = action_mae_loss_term if total is None else total + action_mae_loss_term
        if total is None:
            raise RuntimeError("V3 Stage-1 requires at least one active objective")
        return {"loss": total, **result}

    def compute_loss_decoder(
        self,
        action: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        optimizer_step: int = 0,
        **_: object,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            encoded = self.action_student(action, valid_mask, return_encoding=True)
        target = self.decoder.select_target(action)
        target_mask = (
            None
            if valid_mask is None
            else self.decoder.select_target(expand_v3_valid_mask(valid_mask, action))
        )
        decoder_latent, noise_stats = self._decoder_latent_input(
            encoded.tokens,
            validity=encoded.timestep_validity,
            optimizer_step=optimizer_step,
        )
        prediction = self.decoder(
            decoder_latent,
            horizon=action.shape[1],
            context_validity=encoded.timestep_validity,
            query_validity=encoded.timestep_validity,
        )
        loss = masked_smooth_l1(prediction, target, target_mask)
        return {
            "loss": loss,
            "decoder_loss": loss.detach(),
            "action_prediction": prediction,
            **noise_stats,
        }

    def _decoder_latent_input(
        self,
        latent: torch.Tensor,
        *,
        validity: Optional[torch.Tensor] = None,
        optimizer_step: int = 0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Perturb valid decoder tokens in normalized per-feature coordinates."""
        zero = latent.new_zeros((), dtype=torch.float32)
        one = latent.new_ones((), dtype=torch.float32)
        clean_stats = {
            "decoder_latent_noise_std": zero,
            "decoder_latent_noise_ratio": zero,
            "decoder_latent_noise_tau": zero,
            "decoder_latent_clean_fraction": one,
            "decoder_latent_feature_std": zero,
        }
        if (
            not self.training
            or not self.decoder_latent_noise_enabled
            or self.decoder_latent_noise_tau <= 0.0
        ):
            return latent, clean_stats

        if latent.ndim != 3:
            raise ValueError(f"decoder latent must be [B,T,D], got {tuple(latent.shape)}")
        if validity is None:
            valid = torch.ones(latent.shape[:2], device=latent.device, dtype=torch.bool)
        else:
            valid = validity.to(device=latent.device).bool()
            if valid.shape != latent.shape[:2]:
                raise ValueError(
                    f"decoder latent validity must be {tuple(latent.shape[:2])}, "
                    f"got {tuple(valid.shape)}"
                )

        latent_float = latent.float()
        valid_float = valid.unsqueeze(-1).float()
        valid_token_count = valid_float.sum(dim=(0, 1)).clamp_min(1.0)
        feature_mean = (latent_float * valid_float).sum(dim=(0, 1)) / valid_token_count
        centered = latent_float - feature_mean.view(1, 1, -1)
        feature_var = (
            centered.square() * valid_float
        ).sum(dim=(0, 1)) / valid_token_count
        feature_std = torch.sqrt(feature_var + self.decoder_latent_noise_eps)
        normalized = centered / feature_std.view(1, 1, -1)

        if self.decoder_latent_noise_warmup_steps > 0:
            warmup_scale = min(
                1.0,
                max(0.0, float(optimizer_step + 1) / self.decoder_latent_noise_warmup_steps),
            )
        else:
            warmup_scale = 1.0
        effective_tau = self.decoder_latent_noise_tau * warmup_scale
        sample_sigma = torch.rand(
            latent.shape[0], 1, 1, device=latent.device, dtype=torch.float32
        ) * effective_tau
        clean_sample = torch.rand(
            latent.shape[0], 1, 1, device=latent.device, dtype=torch.float32
        ) < self.decoder_latent_clean_probability
        sample_sigma = sample_sigma.masked_fill(clean_sample, 0.0)
        normalized_noise = torch.randn_like(latent_float) * sample_sigma
        normalized_noise = normalized_noise * valid_float
        noisy_normalized = normalized + normalized_noise
        noisy_float = (
            noisy_normalized * feature_std.view(1, 1, -1)
            + feature_mean.view(1, 1, -1)
        )
        # Preserve a genuinely clean oracle path; even a normalize/denormalize
        # round trip can introduce small floating-point differences.
        noisy_float = torch.where(clean_sample, latent_float, noisy_float)
        noisy_float = torch.where(valid.unsqueeze(-1), noisy_float, latent_float)

        valid_value_count = (valid_float.sum() * latent.shape[-1]).clamp_min(1.0)
        raw_noise = (noisy_float - latent_float) * valid_float
        noise_rms = torch.sqrt(raw_noise.square().sum() / valid_value_count)
        clean_rms = torch.sqrt(
            (latent_float.square() * valid_float).sum() / valid_value_count
        ).clamp_min(1e-8)
        stats = {
            "decoder_latent_noise_std": sample_sigma.detach().mean(),
            "decoder_latent_noise_ratio": (noise_rms / clean_rms).detach(),
            "decoder_latent_noise_tau": latent_float.new_tensor(effective_tau),
            "decoder_latent_clean_fraction": clean_sample.detach().float().mean(),
            "decoder_latent_feature_std": feature_std.detach().mean(),
        }
        return noisy_float.to(dtype=latent.dtype), stats

    @torch.no_grad()
    def post_optimizer_step(self, *, step: int, total_steps: int) -> float:
        if self.stage != "v3_stage1_pretrain" or self.ibot is None:
            return 0.0
        return self.ibot.update_teacher(self.action_student, step=step, total_steps=total_steps)

    def action_encoder_export(self, normalizer_metadata: Mapping | None = None) -> dict:
        return {
            "checkpoint_format": "dex_v3_action_encoder",
            "checkpoint_version": 2,
            "representation_version": self.representation_version,
            "shape_contract": {"input": [30, 324], "latent": [30, 512]},
            "latent_definition": self.action_student.latent_definition,
            "pretraining_objectives": dict(self.encoder_pretraining_objectives),
            "d324_schema": {
                "semantic": "absolute_d324",
                "group_order": [name for name, _ in D324_ANATOMICAL_GROUPS],
                "groups": [
                    {"name": name, "indices": list(indices), "dimension": len(indices)}
                    for name, indices in D324_ANATOMICAL_GROUPS
                ],
            },
            "action_encoder_state_dict": self.action_student.state_dict(),
            "action_normalizer": dict(normalizer_metadata or {}),
        }

    def encoder_decoder_export(self, normalizer_metadata: Mapping | None = None) -> dict:
        payload = self.action_encoder_export(normalizer_metadata)
        payload.update({
            "checkpoint_format": "dex_v3_action_encoder_decoder",
            "checkpoint_version": 3,
            "action_decoder_state_dict": self.decoder.state_dict(),
            "decoder_shape_contract": {
                "input": [self.decoder.horizon, self.decoder.latent_dim],
                "output": [self.decoder.horizon, self.decoder.action_dim],
            },
            "decoder_target_layout": {
                "name": self.decoder.target_layout,
                "source_hand_dim": self.decoder.source_hand_dim,
                "output_hand_dim": self.decoder.output_hand_dim,
                "hand_count": 2,
            },
            "decoder_latent_noise": {
                "enabled": self.decoder_latent_noise_enabled,
                "normalization": self.decoder_latent_noise_normalization,
                "distribution": self.decoder_latent_noise_distribution,
                "tau": self.decoder_latent_noise_tau,
                "clean_probability": self.decoder_latent_clean_probability,
                "warmup_steps": self.decoder_latent_noise_warmup_steps,
                "eps": self.decoder_latent_noise_eps,
            },
        })
        return payload
