"""DexterousMapping v2 runner.

This runner implements the additive latent-action route described in the v2
PRD. The existing DexterousMappingRunner remains the direct-action baseline.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset.vjepa_feature_cache import (
    checkpoint_file_identity,
    stable_json_hash,
    visual_encoder_metadata,
)
from models.rdt.model import DexDiT
from models.intent_branch.action_mae import ActionTokenBatch, TubeMeta
from .action import UnifiedActionDecoder, UnifiedActionEncoder
from .alignment import (
    SigLIPVideoActionAlignment,
    VideoActionMatchingHead,
    binary_ranking_auc,
    sample_similarity_weighted_negatives,
)
from .actor import ActorConditionEncoder
from .fusion import SharedQueryFusion, SourceBalancedSharedQueryFusion, VisualActionFusion
from .losses import (
    expand_valid_mask,
    masked_mse,
    masked_smooth_l1,
    temporal_smooth_loss,
    temporal_velocity_smooth_l1,
)
from .qformer import ConditionMLP, ConditionQFormer
from .types import ActorContextBatch, IntentDemoBatch, TargetFutureBatch
from .visual import VJEPAMaskGenerator, VisualFeatureDecoder, VisualTokenPooler, VisualTokenProjector


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _cfg(value: Optional[Mapping]) -> dict:
    return dict(value or {})


def build_rtc_prefix_plan(
    delay_steps: torch.Tensor,
    *,
    action_horizon: int,
    t_patch: int,
    token_time_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map runtime delay to full-patch latent prefix and exact action postfix masks."""
    delay = torch.as_tensor(delay_steps, device=token_time_ids.device).long().reshape(-1)
    if action_horizon <= 0 or t_patch <= 0:
        raise ValueError("RTC action_horizon and t_patch must be positive")
    if ((delay < 0) | (delay > int(action_horizon))).any():
        raise ValueError(f"RTC delay must be in [0, {int(action_horizon)}]")
    full_prefix = (delay // int(t_patch)) * int(t_patch)
    token_prefix_mask = (
        token_time_ids.long().reshape(1, -1)
        < (full_prefix // int(t_patch)).reshape(-1, 1)
    ).unsqueeze(-1)
    # Decoder output is overwritten for every action step already known at runtime,
    # including a trailing partial patch.  Supervise only the true postfix here.
    action_postfix_mask = (
        torch.arange(int(action_horizon), device=delay.device).reshape(1, -1, 1)
        >= delay.reshape(-1, 1, 1)
    )
    return full_prefix, token_prefix_mask, action_postfix_mask


def pad_rtc_known_prefix(
    action: torch.Tensor,
    prefix_steps: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Keep known actions and fill the unknown suffix with the last known action."""
    if action.ndim != 3:
        raise ValueError(f"RTC action must be [B,H,D], got {tuple(action.shape)}")
    bsz, horizon, action_dim = action.shape
    prefix = torch.as_tensor(prefix_steps, device=action.device).long().reshape(-1)
    if prefix.shape[0] != bsz:
        raise ValueError(f"RTC prefix batch {prefix.shape[0]} does not match action batch {bsz}")
    if ((prefix < 0) | (prefix > horizon)).any():
        raise ValueError(f"RTC prefix_steps must be in [0, {horizon}]")
    source_steps = torch.arange(horizon, device=action.device).reshape(1, horizon)
    last_known = (prefix - 1).clamp_min(0).reshape(bsz, 1)
    source_steps = torch.minimum(source_steps.expand(bsz, -1), last_known)
    gather_action = source_steps.unsqueeze(-1).expand(bsz, horizon, action_dim)
    padded_action = torch.gather(action, dim=1, index=gather_action)
    if valid_mask is None:
        return padded_action, None
    if valid_mask.shape != action.shape:
        raise ValueError(
            f"RTC valid_mask must match action {tuple(action.shape)}, got {tuple(valid_mask.shape)}"
        )
    padded_valid = torch.gather(valid_mask, dim=1, index=gather_action)
    return padded_action, padded_valid


def apply_repa_guidance(
    full_prediction: torch.Tensor,
    repa_prediction: Optional[torch.Tensor],
    t: torch.Tensor,
    *,
    scale: float,
    t_min: float,
    t_max: float,
) -> torch.Tensor:
    """Apply RAEv2 internal guidance to clean-latent predictions."""
    scale = float(scale)
    if scale < 1.0:
        raise ValueError(f"guidance.ig.scale must be >= 1.0, got {scale}")
    if not 0.0 <= float(t_min) < float(t_max) <= 1.0:
        raise ValueError(
            "guidance.ig requires 0.0 <= t_min < t_max <= 1.0, "
            f"got t_min={t_min}, t_max={t_max}"
        )
    if scale == 1.0:
        return full_prediction
    if repa_prediction is None:
        raise RuntimeError(
            "未训练 REPA head：guidance.ig.scale > 1 requires a checkpoint "
            "trained with model.latent_dit_policy.enable_repa: true"
        )
    if repa_prediction.shape != full_prediction.shape:
        raise ValueError(
            "REPA/full prediction shape mismatch: "
            f"full={tuple(full_prediction.shape)}, repa={tuple(repa_prediction.shape)}"
        )
    apply_mask = ((t >= float(t_min)) & (t <= float(t_max))).view(
        -1, *([1] * (full_prediction.ndim - 1))
    )
    guided = repa_prediction + scale * (full_prediction - repa_prediction)
    return torch.where(apply_mask, guided, full_prediction)


RIGHT_WRIST_ROT_SLICE = slice(90, 96)
RIGHT_WRIST_POS_SLICE = slice(96, 99)
LEFT_WRIST_ROT_SLICE = slice(252, 258)
LEFT_WRIST_POS_SLICE = slice(258, 261)
WRIST_POS_Z_INDICES = (2, 5)
_WRIST_REQUIRED_DIM = 261
_DIT_PROPRIO_MODE_ALIASES = {
    "history": "history",
    "full_history": "history",
    "current": "current",
    "enabled": "current",
    "on": "current",
    "true": "current",
    "null": "null",
    "zero": "null",
    "zeros": "null",
    "none": "null",
    "off": "null",
    "false": "null",
}
_ACTOR_CONDITIONING_MODE_ALIASES = {
    "encoded_actor": "encoded_actor",
    "legacy": "encoded_actor",
    "direct_proprio_current_image": "direct_proprio_current_image",
    "direct": "direct_proprio_current_image",
}
_INTENT_CONDITIONING_MODE_ALIASES = {
    "demo": "demo",
    "demonstration": "demo",
    "task_id": "task_id",
    "task-id": "task_id",
}
_ACTION_GENERATION_SPACE_ALIASES = {
    "latent": "latent",
    "fused_tokens": "latent",
    "fused_token": "latent",
    "normalized_action": "normalized_action",
    "action": "normalized_action",
    "action_space": "normalized_action",
}
_CONDITION_ADAPTER_TYPE_ALIASES = {
    "qformer": "qformer",
    "q-former": "qformer",
    "mlp": "mlp2x_gelu",
    "mlp2x_gelu": "mlp2x_gelu",
    "llava_mlp": "mlp2x_gelu",
}


def _normalize_dit_proprio_conditioning(value: object = "current") -> str:
    if value is None:
        return "null"
    key = str(value).strip().lower()
    if key not in _DIT_PROPRIO_MODE_ALIASES:
        raise ValueError(
            "model.latent_dit_policy.proprio_conditioning must be one of "
            "'history', 'current' or 'null'/'zero'/'off', got "
            f"{value!r}"
        )
    return _DIT_PROPRIO_MODE_ALIASES[key]


def _normalize_actor_conditioning_mode(value: object = "encoded_actor") -> str:
    key = str(value).strip().lower()
    if key not in _ACTOR_CONDITIONING_MODE_ALIASES:
        raise ValueError(
            "experiment.actor_conditioning_mode must be one of "
            "'encoded_actor' or 'direct_proprio_current_image', got "
            f"{value!r}"
        )
    return _ACTOR_CONDITIONING_MODE_ALIASES[key]


def _normalize_intent_conditioning_mode(value: object = "demo") -> str:
    key = str(value).strip().lower()
    if key not in _INTENT_CONDITIONING_MODE_ALIASES:
        raise ValueError(
            "experiment.intent_conditioning_mode must be one of "
            "'demo' or 'task_id', got "
            f"{value!r}"
        )
    return _INTENT_CONDITIONING_MODE_ALIASES[key]


def _normalize_action_generation_space(value: object = "latent") -> str:
    """Normalize the Stage-2 flow variable while retaining legacy config aliases."""
    key = str(value).strip().lower()
    if key not in _ACTION_GENERATION_SPACE_ALIASES:
        raise ValueError(
            "model.action_generator.predict_space must be one of "
            "'latent'/'fused_tokens' or 'normalized_action', got "
            f"{value!r}"
        )
    return _ACTION_GENERATION_SPACE_ALIASES[key]


def _normalize_condition_adapter_type(value: object = "qformer") -> str:
    key = str(value).strip().lower()
    if key not in _CONDITION_ADAPTER_TYPE_ALIASES:
        raise ValueError(
            "condition adapter type must be 'qformer' or 'mlp2x_gelu', "
            f"got {value!r}"
        )
    return _CONDITION_ADAPTER_TYPE_ALIASES[key]


def _build_condition_adapter(cfg: Mapping, *, dim: int, default_queries: int) -> nn.Module:
    adapter_type = _normalize_condition_adapter_type(cfg.get("type", "qformer"))
    if adapter_type == "qformer":
        return ConditionQFormer(
            dim=dim,
            num_queries=int(cfg.get("num_queries", default_queries)),
            depth=int(cfg.get("depth", 2)),
            num_heads=int(cfg.get("num_heads", 8)),
            dropout=float(cfg.get("dropout", 0.1)),
        )
    return ConditionMLP(
        dim=dim,
        hidden_dim=int(cfg.get("hidden_dim", dim)),
        dropout=float(cfg.get("dropout", 0.0)),
        bias=bool(cfg.get("bias", True)),
    )


def _stage2_decoded_wrist_losses(
    pred_action: torch.Tensor,
    target_action: torch.Tensor,
    valid_mask: Optional[torch.Tensor],
    *,
    require_wrist: bool = False,
) -> dict[str, torch.Tensor]:
    """在解码后的 D324 动作空间上计算手腕分项损失。"""
    if pred_action.shape[-1] < _WRIST_REQUIRED_DIM or target_action.shape[-1] < _WRIST_REQUIRED_DIM:
        if require_wrist:
            raise ValueError(
                "Stage-2 wrist loss 需要 D324/MANO 动作维度，"
                f"当前 pred_dim={pred_action.shape[-1]}, target_dim={target_action.shape[-1]}"
            )
        zero = pred_action.new_zeros(())
        return {
            "wrist_pos_loss": zero,
            "wrist_z_loss": zero,
            "wrist_rot_loss": zero,
            "wrist_smooth_loss": zero,
        }

    pred_wrist_pos = torch.cat(
        [
            pred_action[..., RIGHT_WRIST_POS_SLICE],
            pred_action[..., LEFT_WRIST_POS_SLICE],
        ],
        dim=-1,
    )
    target_wrist_pos = torch.cat(
        [
            target_action[..., RIGHT_WRIST_POS_SLICE],
            target_action[..., LEFT_WRIST_POS_SLICE],
        ],
        dim=-1,
    )
    pred_wrist_rot = torch.cat(
        [
            pred_action[..., RIGHT_WRIST_ROT_SLICE],
            pred_action[..., LEFT_WRIST_ROT_SLICE],
        ],
        dim=-1,
    )
    target_wrist_rot = torch.cat(
        [
            target_action[..., RIGHT_WRIST_ROT_SLICE],
            target_action[..., LEFT_WRIST_ROT_SLICE],
        ],
        dim=-1,
    )

    wrist_pos_mask = None
    wrist_rot_mask = None
    if valid_mask is not None:
        wrist_pos_mask = torch.cat(
            [
                valid_mask[..., RIGHT_WRIST_POS_SLICE],
                valid_mask[..., LEFT_WRIST_POS_SLICE],
            ],
            dim=-1,
        )
        wrist_rot_mask = torch.cat(
            [
                valid_mask[..., RIGHT_WRIST_ROT_SLICE],
                valid_mask[..., LEFT_WRIST_ROT_SLICE],
            ],
            dim=-1,
        )

    pred_wrist_z = pred_wrist_pos[..., WRIST_POS_Z_INDICES]
    target_wrist_z = target_wrist_pos[..., WRIST_POS_Z_INDICES]
    wrist_z_mask = wrist_pos_mask[..., WRIST_POS_Z_INDICES] if wrist_pos_mask is not None else None

    return {
        "wrist_pos_loss": masked_mse(pred_wrist_pos, target_wrist_pos, wrist_pos_mask),
        "wrist_z_loss": masked_mse(pred_wrist_z, target_wrist_z, wrist_z_mask),
        "wrist_rot_loss": masked_mse(pred_wrist_rot, target_wrist_rot, wrist_rot_mask),
        "wrist_smooth_loss": temporal_smooth_loss(
            pred_wrist_pos,
            target_wrist_pos,
            valid_mask=wrist_pos_mask,
        ),
    }


class DexterousMappingV2Runner(nn.Module):
    """Unified visual-action latent model for v2 experiments."""

    def __init__(self, config: Mapping):
        super().__init__()
        self.config = _cfg(config)
        experiment_cfg = _cfg(self.config.get("experiment"))
        self.actor_conditioning_mode = _normalize_actor_conditioning_mode(
            experiment_cfg.get("actor_conditioning_mode", "encoded_actor")
        )
        self.intent_conditioning_mode = _normalize_intent_conditioning_mode(
            experiment_cfg.get("intent_conditioning_mode", "demo")
        )
        model_cfg = _cfg(self.config.get("model", self.config))
        common_cfg = _cfg(self.config.get("common", {}))
        training_cfg = _cfg(self.config.get("training"))
        stage1_cfg = _cfg(training_cfg.get("stage1"))
        partial_mask_cfg = _cfg(training_cfg.get("partial_mask", stage1_cfg.get("partial_mask")))
        self.stage1_partial_mask_ratio = float(partial_mask_cfg.get("ratio", 0.5))
        self.stage1_partial_mask_modes = tuple(
            str(mode) for mode in partial_mask_cfg.get("modes", ["temporal_span", "temporal_part_block"])
        )
        valid_partial_modes = {"temporal_span", "temporal_part_block"}
        if not self.stage1_partial_mask_modes or not set(self.stage1_partial_mask_modes) <= valid_partial_modes:
            raise ValueError(
                "training.partial_mask.modes 仅支持 temporal_span 和 temporal_part_block"
            )
        reconstruction_schedule_cfg = _cfg(
            training_cfg.get(
                "stage1_reconstruction_mask_schedule",
                training_cfg.get("stage1_branch_schedule"),
            )
        )
        reconstruction_mask_ratios = _cfg(reconstruction_schedule_cfg.get("mask_ratios"))
        self.stage1_reconstruction_mask_ratios = {
            "partial": float(reconstruction_mask_ratios.get("partial", self.stage1_partial_mask_ratio)),
            "clean": float(reconstruction_mask_ratios.get("clean", 0.0)),
            "video_only": float(reconstruction_mask_ratios.get("video_only", 1.0)),
        }
        if any(not 0.0 <= ratio <= 1.0 for ratio in self.stage1_reconstruction_mask_ratios.values()):
            raise ValueError("Stage-1 重建 mask ratio 必须位于 [0, 1]")
        decoder_noise_cfg = _cfg(stage1_cfg.get("decoder_latent_noise"))
        self.stage1_decoder_latent_noise_enabled = bool(decoder_noise_cfg.get("enabled", False))
        self.stage1_decoder_latent_noise_std = float(decoder_noise_cfg.get("std", 0.0))
        self.stage1_decoder_latent_noise_mode = str(decoder_noise_cfg.get("mode", "relative_norm")).lower()
        if self.stage1_decoder_latent_noise_mode not in {"relative_norm", "fixed"}:
            raise ValueError(
                "training.stage1.decoder_latent_noise.mode must be "
                "'relative_norm' or 'fixed'"
            )
        self.stage1_decoder_latent_noise_detach_scale = bool(decoder_noise_cfg.get("detach_scale", True))

        self.action_dim = int(common_cfg.get("action_dim", model_cfg.get("action_dim", 324)))
        self.pred_horizon = int(common_cfg.get("pred_horizon", model_cfg.get("pred_horizon", 50)))

        intent_encoder_cfg = _cfg(model_cfg.get("intent_encoder"))
        visual_cfg = _cfg(intent_encoder_cfg.get("visual_encoder"))
        action_encoder_cfg = _cfg(intent_encoder_cfg.get("action_encoder"))
        fusion_cfg = _cfg(intent_encoder_cfg.get("fusion"))

        self.encoder_structure = str(
            intent_encoder_cfg.get(
                "structure",
                model_cfg.get("encoder_structure", "dinov3_action_decoder"),
            )
        )
        valid_structures = {"dinov3_action_decoder", "vjepa2_masked_video", "vjepa2_action_query"}
        if self.encoder_structure not in valid_structures:
            raise ValueError(
                f"Unsupported encoder_structure={self.encoder_structure!r}; "
                f"expected one of {sorted(valid_structures)}"
            )
        self.visual_encoder_type = str(visual_cfg.get("type", "dinov3"))
        if self.visual_encoder_type not in {"dinov3", "vjepa2_1"}:
            raise ValueError(f"Unsupported visual encoder type: {self.visual_encoder_type}")
        if self.encoder_structure == "dinov3_action_decoder" and self.visual_encoder_type != "dinov3":
            raise ValueError("dinov3_action_decoder must use visual_encoder.type: dinov3")
        if self.encoder_structure in {"vjepa2_masked_video", "vjepa2_action_query"} and self.visual_encoder_type != "vjepa2_1":
            raise ValueError(f"{self.encoder_structure} must use visual_encoder.type: vjepa2_1")
        self.use_action_query_stage1 = self.encoder_structure == "vjepa2_action_query"
        self.use_visual_masking = self.encoder_structure == "vjepa2_masked_video"
        self.use_visual_prediction = self.encoder_structure == "vjepa2_masked_video"
        self.visual_loss_scope = str(visual_cfg.get("visual_loss_scope", "all"))
        self.visual_masked_weight = float(visual_cfg.get("visual_masked_weight", 1.0))
        self.visual_visible_near_weight = float(visual_cfg.get("visual_visible_near_weight", 0.1))
        self.visual_near_temporal_radius = int(visual_cfg.get("near_temporal_radius", 2))
        self.visual_near_patch_radius = int(visual_cfg.get("near_patch_radius", 8))
        self.visual_distance_tau = float(visual_cfg.get("distance_tau", 1.0))

        self.visual_dim = int(visual_cfg.get("output_dim", model_cfg.get("vision_dim", 768)))
        self.visual_feature_source = str(visual_cfg.get("feature_source", "precomputed"))
        self.visual_encoder_cfg = visual_cfg
        self.vjepa_video_encoder: Optional[nn.Module] = None
        self.model_dim = int(intent_encoder_cfg.get("dim", action_encoder_cfg.get("dim", 256)))
        visual_pooling_cfg = _cfg(visual_cfg.get("visual_token_pooling"))
        data_cfg = _cfg(self.config.get("data", {}))
        visual_cache_cfg = _cfg(data_cfg.get("visual_feature_cache"))
        if (
            self.visual_feature_source == "precomputed"
            and bool(visual_cache_cfg.get("enabled", False))
            and str(visual_cache_cfg.get("format", "")).lower() == "pooled"
            and bool(visual_pooling_cfg.get("enabled", False))
        ):
            # pooled cache 已经在预计算阶段池化过，运行时再次池化会把非方形 token 当作 patch 网格。
            visual_pooling_cfg = {**visual_pooling_cfg, "enabled": False}
            print("[v2] 检测到 pooled V-JEPA cache，已跳过运行时 visual_token_pooling")
        self.visual_token_pooler = VisualTokenPooler(visual_pooling_cfg)
        self.visual_masker = VJEPAMaskGenerator(
            patch_mask_ratio=float(visual_cfg.get("patch_mask_ratio", 0.75)),
            temporal_mask_ratio=float(visual_cfg.get("temporal_mask_ratio", 0.0)),
            max_target_tokens=int(visual_cfg.get("visual_target_max_tokens", 0)),
        )
        self.vision_projector = VisualTokenProjector(
            input_dim=self.visual_dim,
            output_dim=self.model_dim,
            dropout=float(visual_cfg.get("dropout", 0.1)),
        )
        self.camera_names = list(visual_cfg.get("camera_names", self.config.get("data", {}).get("camera_names", ["first_person"])))
        self.max_cameras = max(1, int(visual_cfg.get("max_cameras", len(self.camera_names) or 1)))
        self.visual_camera_embed = nn.Embedding(self.max_cameras, self.model_dim)
        nn.init.normal_(self.visual_camera_embed.weight, std=0.02)
        self.action_encoder = UnifiedActionEncoder(action_encoder_cfg, default_action_dim=self.action_dim)
        if self.use_action_query_stage1 and not self.action_encoder.mask_scaffold_enabled:
            raise ValueError("vjepa2_action_query requires action_encoder.mask_scaffold_enabled: true")
        if self.action_encoder.embed_dim != self.model_dim:
            self.action_to_model = nn.Linear(self.action_encoder.embed_dim, self.model_dim)
        else:
            self.action_to_model = nn.Identity()

        self.fusion_type = str(fusion_cfg.get("type", "cross_attention"))
        if self.fusion_type == "shared_query_cross_attention":
            self.num_shared_queries = int(fusion_cfg.get("num_shared_queries", 32))
            self.visual_action_fusion = SharedQueryFusion(
                dim=self.model_dim,
                num_shared_queries=self.num_shared_queries,
                depth=int(fusion_cfg.get("depth", 2)),
                num_heads=int(fusion_cfg.get("num_heads", 8)),
                dropout=float(fusion_cfg.get("dropout", 0.1)),
            )
        elif self.fusion_type == "source_balanced_shared_query":
            self.num_shared_queries = int(fusion_cfg.get("num_shared_queries", 256))
            self.visual_action_fusion = SourceBalancedSharedQueryFusion(
                dim=self.model_dim,
                num_shared_queries=self.num_shared_queries,
                depth=int(fusion_cfg.get("depth", 3)),
                num_heads=int(fusion_cfg.get("num_heads", 8)),
                dropout=float(fusion_cfg.get("dropout", 0.1)),
            )
        elif self.fusion_type in {"cross_attention", "action_query_cross_attention"}:
            self.num_shared_queries = 0
            self.visual_action_fusion = VisualActionFusion(
                dim=self.model_dim,
                depth=int(fusion_cfg.get("depth", 2)),
                num_heads=int(fusion_cfg.get("num_heads", 8)),
                dropout=float(fusion_cfg.get("dropout", 0.1)),
                normalize_output=self.fusion_type == "action_query_cross_attention",
            )
        else:
            raise ValueError(
                f"Unsupported fusion.type={self.fusion_type!r}; expected "
                "'cross_attention', 'action_query_cross_attention', 'shared_query_cross_attention', or "
                "'source_balanced_shared_query'"
            )
        self.use_shared_query_fusion = self.fusion_type in {
            "shared_query_cross_attention",
            "source_balanced_shared_query",
        }
        self.use_source_balanced_fusion = self.fusion_type == "source_balanced_shared_query"
        if self.use_action_query_stage1 and self.fusion_type != "action_query_cross_attention":
            raise ValueError("vjepa2_action_query requires fusion.type: action_query_cross_attention")
        self.packed_attention_mode = str(fusion_cfg.get("packed_attention_mode", "full")).lower()
        if self.packed_attention_mode not in {"full", "compact"}:
            raise ValueError(
                "model.intent_encoder.fusion.packed_attention_mode must be "
                f"'full' or 'compact', got {self.packed_attention_mode!r}"
            )
        self.action_token_mask_ratio = float(action_encoder_cfg.get("token_mask_ratio", 0.0))

        latent_cfg = _cfg(model_cfg.get("latent_bottleneck"))
        self.latent_bottleneck_enabled = bool(latent_cfg.get("enabled", False))
        self.latent_dim = (
            int(latent_cfg.get("output_dim", self.model_dim))
            if self.latent_bottleneck_enabled
            else self.model_dim
        )
        if self.latent_dim <= 0:
            raise ValueError("model.latent_bottleneck.output_dim must be > 0")
        if self.latent_bottleneck_enabled:
            projection_layers: list[nn.Module] = []
            if bool(latent_cfg.get("pre_norm", True)):
                projection_layers.append(nn.LayerNorm(self.model_dim))
            projection_layers.append(nn.Linear(self.model_dim, self.latent_dim))
            if bool(latent_cfg.get("post_norm", False)):
                projection_layers.append(nn.LayerNorm(self.latent_dim))
            self.latent_projection = nn.Sequential(*projection_layers)
        else:
            self.latent_projection = nn.Identity()

        target_cfg = _cfg(model_cfg.get("target_encoder"))
        self.target_encoder_enabled = bool(target_cfg)
        if self.target_encoder_enabled:
            target_action_cfg = _cfg(target_cfg.get("action_encoder", action_encoder_cfg))
            self.target_action_encoder_cfg = target_action_cfg
            self.target_action_encoder = UnifiedActionEncoder(target_action_cfg, default_action_dim=self.action_dim)
            target_model_dim = int(target_cfg.get("dim", self.model_dim))
            self.target_action_to_model = (
                nn.Linear(self.target_action_encoder.embed_dim, target_model_dim)
                if self.target_action_encoder.embed_dim != target_model_dim else nn.Identity()
            )
            target_fusion_cfg = _cfg(target_cfg.get("fusion", fusion_cfg))
            self.target_visual_action_fusion = VisualActionFusion(
                dim=target_model_dim,
                depth=int(target_fusion_cfg.get("depth", 2)),
                num_heads=int(target_fusion_cfg.get("num_heads", 8)),
                dropout=float(target_fusion_cfg.get("dropout", 0.1)),
                normalize_output=True,
            )
            target_latent_cfg = _cfg(target_cfg.get("latent_bottleneck"))
            target_latent_dim = int(target_latent_cfg.get("output_dim", target_model_dim))
            target_layers: list[nn.Module] = []
            if bool(target_latent_cfg.get("pre_norm", True)):
                target_layers.append(nn.LayerNorm(target_model_dim))
            target_layers.append(nn.Linear(target_model_dim, target_latent_dim))
            if bool(target_latent_cfg.get("post_norm", False)):
                target_layers.append(nn.LayerNorm(target_latent_dim))
            self.target_latent_projection = nn.Sequential(*target_layers)
            target_policy_tokens = target_cfg.get("policy_tokens", "auto")
            self.target_policy_tokens = (
                self._default_policy_tokens(target_action_cfg)
                if str(target_policy_tokens).lower() == "auto" else int(target_policy_tokens)
            )
            self.target_generation_dim = target_latent_dim
        else:
            self.target_action_encoder_cfg = None
            self.target_action_encoder = None
            self.target_action_to_model = None
            self.target_visual_action_fusion = None
            self.target_latent_projection = None
            self.target_policy_tokens = None
            self.target_generation_dim = None

        action_decoder_cfg = _cfg(model_cfg.get("action_decoder"))
        self.action_decoder = UnifiedActionDecoder(
            action_decoder_cfg,
            latent_dim=(self.target_generation_dim if self.target_encoder_enabled else self.latent_dim),
            horizon=self.pred_horizon,
            human_action_dim=self.action_dim,
        )
        self.visual_feature_decoder = (
            None
            if self.use_action_query_stage1
            else VisualFeatureDecoder(
                _cfg(model_cfg.get("visual_feature_decoder")),
                latent_dim=self.model_dim,
                target_dim=self.visual_dim,
            )
        )
        global_cfg = _cfg(model_cfg.get("global_alignment"))
        vam_cfg = _cfg(model_cfg.get("vam"))
        configured_num_negatives = global_cfg.get("num_negatives")
        if configured_num_negatives is None:
            global_num_negatives = None
        elif str(configured_num_negatives).strip().lower() == "auto":
            reference_batch_size = int(training_cfg.get("batch_size", 0))
            if reference_batch_size < 2:
                raise ValueError(
                    "global_alignment.num_negatives=auto 要求 training.batch_size >= 2"
                )
            global_num_negatives = reference_batch_size - 1
        else:
            global_num_negatives = int(configured_num_negatives)
            if global_num_negatives <= 0:
                raise ValueError("model.global_alignment.num_negatives 必须大于 0 或设为 auto")

        configured_logit_bias = global_cfg.get("logit_bias_init", -10.0)
        if str(configured_logit_bias).strip().lower() == "auto":
            if global_num_negatives is None:
                raise ValueError(
                    "global_alignment.logit_bias_init=auto 要求显式配置 num_negatives 或设为 auto"
                )
            global_logit_bias_init = -math.log(float(global_num_negatives))
        else:
            global_logit_bias_init = float(configured_logit_bias)
        if self.use_action_query_stage1:
            global_pooling = str(global_cfg.get("pooling", "map")).lower()
            global_loss_type = str(global_cfg.get("loss", "pairwise_sigmoid")).lower()
            vam_level = str(vam_cfg.get("level", "full_demonstration")).lower()
            vam_pooling = str(vam_cfg.get("pooling", "map")).lower()
            if global_pooling != "map":
                raise ValueError("vjepa2_action_query 的 global_alignment.pooling 当前仅支持 map")
            if global_loss_type != "pairwise_sigmoid":
                raise ValueError(
                    "vjepa2_action_query 的 global_alignment.loss 当前仅支持 pairwise_sigmoid"
                )
            if vam_level != "full_demonstration":
                raise ValueError("vjepa2_action_query 的 vam.level 当前仅支持 full_demonstration")
            if vam_pooling != "map":
                raise ValueError("vjepa2_action_query 的 vam.pooling 当前仅支持 map")
        self.global_alignment = (
            SigLIPVideoActionAlignment(
                self.model_dim,
                projection_dim=int(global_cfg.get("projection_dim", self.model_dim)),
                num_heads=int(global_cfg.get("num_heads", fusion_cfg.get("num_heads", 8))),
                dropout=float(global_cfg.get("dropout", 0.0)),
                logit_scale_init=float(global_cfg.get("logit_scale_init", 10.0)),
                logit_bias_init=global_logit_bias_init,
                num_negatives=global_num_negatives,
                ignore_same_task_negatives=bool(global_cfg.get("ignore_same_task_negatives", False)),
            )
            if self.use_action_query_stage1
            else None
        )
        self.vam_head = (
            VideoActionMatchingHead(
                self.model_dim,
                num_heads=int(vam_cfg.get("num_heads", fusion_cfg.get("num_heads", 8))),
                dropout=float(vam_cfg.get("dropout", 0.0)),
            )
            if self.use_action_query_stage1
            else None
        )
        self.vam_top_k = int(vam_cfg.get("top_k", 8))
        self.vam_temperature = float(vam_cfg.get("hard_negative_temperature", 0.07))
        self.vam_random_warmup_ratio = float(vam_cfg.get("random_negative_warmup_ratio", 0.10))
        adapters_cfg = _cfg(model_cfg.get("condition_adapters"))
        intent_qformer_cfg = _cfg(
            adapters_cfg.get("intent_adapter", adapters_cfg.get("intent_qformer"))
        )
        actor_qformer_cfg = _cfg(
            adapters_cfg.get("actor_adapter", adapters_cfg.get("actor_qformer"))
        )
        self.intent_qformer_enabled = bool(intent_qformer_cfg.get("enabled", True))
        self.actor_qformer_enabled = bool(actor_qformer_cfg.get("enabled", True))
        self.intent_condition_adapter_type = _normalize_condition_adapter_type(
            intent_qformer_cfg.get("type", "qformer")
        )
        self.actor_condition_adapter_type = _normalize_condition_adapter_type(
            actor_qformer_cfg.get("type", "qformer")
        )
        self.actor_qformer_append_robot_token = bool(actor_qformer_cfg.get("append_robot_token", True))
        default_intent_queries = self.num_shared_queries if self.num_shared_queries > 0 else 256
        self.intent_qformer = (
            _build_condition_adapter(
                intent_qformer_cfg,
                dim=self.latent_dim,
                default_queries=default_intent_queries,
            )
            if self.intent_qformer_enabled
            else nn.Identity()
        )
        self.actor_qformer = (
            _build_condition_adapter(
                actor_qformer_cfg,
                dim=self.model_dim,
                default_queries=64,
            )
            if self.actor_qformer_enabled
            else nn.Identity()
        )
        self.task_id_prompt: Optional[nn.Embedding] = None
        self.task_id_to_index: dict[str, int] = {}
        self.task_id_prompt_tokens = 0
        if self.intent_conditioning_mode == "task_id":
            task_cfg = _cfg(model_cfg.get("task_id_conditioning"))
            task_ids = [str(task_id).strip() for task_id in task_cfg.get("task_ids", [])]
            if not task_ids or any(not task_id for task_id in task_ids):
                raise ValueError(
                    "model.task_id_conditioning.task_ids must contain at least one non-empty task ID"
                )
            if len(set(task_ids)) != len(task_ids):
                raise ValueError("model.task_id_conditioning.task_ids must be unique")
            self.task_id_prompt_tokens = int(task_cfg.get("num_tokens", 1))
            if self.task_id_prompt_tokens <= 0:
                raise ValueError("model.task_id_conditioning.num_tokens must be > 0")
            self.task_id_to_index = {task_id: index for index, task_id in enumerate(task_ids)}
            self.task_id_prompt = nn.Embedding(
                len(task_ids),
                self.task_id_prompt_tokens * self.latent_dim,
            )
            nn.init.normal_(self.task_id_prompt.weight, std=0.02)
        actor_cfg = _cfg(model_cfg.get("actor_condition_encoder"))
        actor_condition_dim = self.model_dim if self.actor_qformer_enabled else int(actor_cfg.get("dim", self.model_dim))
        self.actor_condition_encoder = ActorConditionEncoder(
            actor_cfg,
            visual_dim=int(actor_cfg.get("visual_dim", self.visual_dim)),
            dim=actor_condition_dim,
        )

        action_generator_cfg = _cfg(model_cfg.get("action_generator"))
        self.action_generation_space = _normalize_action_generation_space(
            action_generator_cfg.get("predict_space", "latent")
        )
        dit_cfg = _cfg(model_cfg.get("latent_dit_policy"))
        self.rtc_model_cfg = _cfg(dit_cfg.get("rtc"))
        self.rtc_supported = bool(self.rtc_model_cfg.get("prefix_conditioning", False))
        self.rtc_training_cfg = _cfg(self.config.get("training", {}).get("rtc"))
        self.dit_proprio_conditioning = _normalize_dit_proprio_conditioning(
            dit_cfg.get("proprio_conditioning", "current")
        )
        default_policy_tokens = (
            self.pred_horizon
            if self.action_generation_space == "normalized_action"
            else (
                self.num_shared_queries
                if self.use_shared_query_fusion
                else self._default_policy_tokens(action_encoder_cfg)
            )
        )
        configured_policy_tokens = dit_cfg.get("policy_tokens", default_policy_tokens)
        self.policy_tokens = (
            default_policy_tokens
            if str(configured_policy_tokens).strip().lower() == "auto"
            else int(configured_policy_tokens)
        )
        if (
            self.action_generation_space == "normalized_action"
            and self.policy_tokens != self.pred_horizon
        ):
            raise ValueError(
                "normalized_action generation requires "
                "model.latent_dit_policy.policy_tokens == common.pred_horizon; "
                f"got policy_tokens={self.policy_tokens}, pred_horizon={self.pred_horizon}"
            )
        self.generation_dim = (
            self.action_dim
            if self.action_generation_space == "normalized_action"
            else self.latent_dim
        )
        if self.target_encoder_enabled and self.action_generation_space == "latent":
            self.policy_tokens = self.target_policy_tokens
            self.generation_dim = self.target_generation_dim
        latent_norm_cfg = _cfg(model_cfg.get("latent_normalization"))
        self.latent_normalization_enabled = bool(latent_norm_cfg.get("enabled", False))
        self.latent_normalization_eps = float(latent_norm_cfg.get("eps", 1e-5))
        if self.latent_normalization_eps <= 0.0:
            raise ValueError("model.latent_normalization.eps must be > 0")
        if self.latent_normalization_enabled:
            if self.action_generation_space != "latent":
                raise ValueError(
                    "RAE-style latent normalization is only supported for fused-latent generation"
                )
            statistics_path = latent_norm_cfg.get("statistics_path")
            if not statistics_path:
                raise ValueError(
                    "model.latent_normalization.statistics_path is required when normalization is enabled"
                )
            resolved_statistics_path = Path(str(statistics_path)).expanduser()
            if not resolved_statistics_path.is_absolute():
                resolved_statistics_path = PROJECT_ROOT / resolved_statistics_path
            if not resolved_statistics_path.is_file():
                raise FileNotFoundError(
                    f"RAE latent normalization statistics do not exist: {resolved_statistics_path}"
                )
            statistics = torch.load(
                resolved_statistics_path,
                map_location="cpu",
                weights_only=False,
            )
            if not isinstance(statistics, Mapping):
                raise ValueError("RAE latent normalization statistics must be a mapping")
            mean = torch.as_tensor(statistics.get("mean"), dtype=torch.float32)
            variance_value = statistics.get("var")
            if variance_value is None and statistics.get("std") is not None:
                variance_value = torch.as_tensor(statistics["std"], dtype=torch.float32).square()
            variance = torch.as_tensor(variance_value, dtype=torch.float32)
            expected_shape = (self.policy_tokens, self.generation_dim)
            if tuple(mean.shape) != expected_shape or tuple(variance.shape) != expected_shape:
                raise ValueError(
                    "RAE latent normalization mean/var must match the complete Stage-2 latent shape "
                    f"{expected_shape}, got {tuple(mean.shape)} and {tuple(variance.shape)}"
                )
            if not torch.isfinite(mean).all() or not torch.isfinite(variance).all():
                raise ValueError("RAE latent normalization statistics must be finite")
            if (variance < 0).any():
                raise ValueError("RAE latent normalization variance must be non-negative")
            statistics_stage1_fingerprint = statistics.get("stage1_checkpoint_fingerprint")
            stage2_training_cfg = _cfg(_cfg(self.config.get("training")).get("stage2"))
            stage1_checkpoint = stage2_training_cfg.get("stage1_checkpoint")
            if statistics_stage1_fingerprint and stage1_checkpoint:
                expected_stage1_fingerprint = stable_json_hash(
                    checkpoint_file_identity(stage1_checkpoint, project_root=PROJECT_ROOT)
                )
                if str(statistics_stage1_fingerprint) != expected_stage1_fingerprint:
                    raise ValueError(
                        "RAE latent statistics were computed from a different Stage-1 checkpoint: "
                        f"statistics={statistics_stage1_fingerprint}, "
                        f"configured={expected_stage1_fingerprint}"
                    )
            statistics_visual_fingerprint = statistics.get("visual_encoder_fingerprint")
            if statistics_visual_fingerprint:
                expected_visual_fingerprint = stable_json_hash(
                    visual_encoder_metadata(visual_cfg, project_root=PROJECT_ROOT)
                )
                if str(statistics_visual_fingerprint) != expected_visual_fingerprint:
                    raise ValueError(
                        "RAE latent statistics were computed from a different visual encoder: "
                        f"statistics={statistics_visual_fingerprint}, "
                        f"configured={expected_visual_fingerprint}"
                    )
            self.latent_normalization_statistics_path = str(resolved_statistics_path)
        else:
            mean = torch.zeros(1, 1, dtype=torch.float32)
            variance = torch.ones(1, 1, dtype=torch.float32)
            self.latent_normalization_statistics_path = None
        # Statistics are external Stage-1 artifacts, matching RAE's encode/decode
        # contract. They intentionally do not become Stage-2 checkpoint state.
        self.register_buffer("latent_normalization_mean", mean, persistent=False)
        self.register_buffer("latent_normalization_var", variance, persistent=False)
        self.enable_repa = bool(dit_cfg.get("enable_repa", False))
        self.repa_layer_depth = int(dit_cfg.get("repa_layer_depth", 4))
        self.action_position_encoding = str(
            dit_cfg.get("action_position_encoding", "legacy_linear_rope")
        ).lower()
        # The generated latent topology follows the target encoder when a
        # target-specific Stage-1 graph is configured; intent/actor keep the
        # shared encoder topology independently.
        position_action_cfg = (
            self.target_action_encoder_cfg
            if self.target_encoder_enabled and self.action_generation_space == "latent"
            else action_encoder_cfg
        )
        action_num_groups = self._action_num_groups(position_action_cfg)
        action_num_time_tokens = (
            self.pred_horizon + int(position_action_cfg.get("t_patch", 4)) - 1
        ) // int(position_action_cfg.get("t_patch", 4))
        if self.action_position_encoding == "factorized_temporal_rope_group_embedding":
            if self.action_generation_space != "latent":
                raise ValueError(
                    "factorized temporal/group action position encoding is only supported "
                    "for fused-latent generation"
                )
            expected_policy_tokens = action_num_groups * action_num_time_tokens
            if self.policy_tokens != expected_policy_tokens:
                raise ValueError(
                    "factorized temporal/group action position encoding requires "
                    "policy_tokens == num_groups * ceil(pred_horizon / t_patch); "
                    f"got policy_tokens={self.policy_tokens}, num_groups={action_num_groups}, "
                    f"time_tokens={action_num_time_tokens}"
                )
        if self.enable_repa and self.action_generation_space != "latent":
            raise ValueError(
                "REPA is only supported for the fused-latent Stage-2 route; "
                f"got predict_space={self.action_generation_space!r}"
            )
        default_actor_cond_len = (
            int(actor_qformer_cfg.get("num_queries", 64)) + int(self.actor_qformer_append_robot_token)
            if self.actor_qformer_enabled and self.actor_condition_adapter_type == "qformer"
            else 198
        )
        self.latent_dit_policy = DexDiT(
            output_dim=self.generation_dim,
            horizon=self.policy_tokens,
            hidden_size=int(dit_cfg.get("dim", self.model_dim)),
            depth=int(dit_cfg.get("depth", 8)),
            num_heads=int(dit_cfg.get("heads", dit_cfg.get("num_heads", 8))),
            intent_cond_len=int(dit_cfg.get("intent_cond_len", self.policy_tokens)),
            vision_cond_len=int(dit_cfg.get("actor_cond_len", default_actor_cond_len)),
            proprio_dim=int(actor_cfg.get("proprio_dim", action_decoder_cfg.get("proprio_dim", self.action_dim))),
            intent_dim=self.latent_dim,
            vision_dim=actor_condition_dim,
            dtype=getattr(torch, str(dit_cfg.get("dtype", "float32"))),
            use_proprio_token=self.dit_proprio_conditioning in {"current", "history"},
            enable_repa=self.enable_repa,
            repa_layer_depth=self.repa_layer_depth,
            action_position_encoding=self.action_position_encoding,
            action_num_groups=action_num_groups,
            action_num_time_tokens=action_num_time_tokens,
        )
        flow_cfg = _cfg(model_cfg.get("flow_matching"))
        self.x0_sigma = float(flow_cfg.get("x0_sigma", 1.0))
        self.num_inference_steps = int(flow_cfg.get("num_inference_steps", 10))
        self.flow_prediction = str(flow_cfg.get("prediction", "velocity")).lower()
        if self.flow_prediction not in {"velocity", "x"}:
            raise ValueError("model.flow_matching.prediction 只支持 velocity 或 x")
        if self.enable_repa and self.flow_prediction != "x":
            raise ValueError(
                "REPA requires model.flow_matching.prediction: x; "
                f"got {self.flow_prediction!r}"
            )
        self.flow_t_eps = float(flow_cfg.get("t_eps", 0.05))
        guidance_cfg = _cfg(self.config.get("guidance"))
        ig_cfg = _cfg(guidance_cfg.get("ig"))
        self.repa_guidance_scale = float(ig_cfg.get("scale", 1.0))
        self.repa_guidance_t_min = float(ig_cfg.get("t_min", 0.0))
        self.repa_guidance_t_max = float(ig_cfg.get("t_max", 0.9))
        if self.repa_guidance_scale < 1.0:
            raise ValueError(
                f"guidance.ig.scale must be >= 1.0, got {self.repa_guidance_scale}"
            )
        if not 0.0 <= self.repa_guidance_t_min < self.repa_guidance_t_max <= 1.0:
            raise ValueError(
                "guidance.ig requires 0.0 <= t_min < t_max <= 1.0, "
                f"got t_min={self.repa_guidance_t_min}, t_max={self.repa_guidance_t_max}"
            )
        if self.repa_guidance_scale > 1.0 and not self.enable_repa:
            raise RuntimeError(
                "未训练 REPA head：guidance.ig.scale > 1 requires a checkpoint "
                "trained with model.latent_dit_policy.enable_repa: true"
            )
        time_shift_cfg = _cfg(flow_cfg.get("time_shift"))
        self.flow_time_shift_enabled = bool(time_shift_cfg.get("enabled", False))
        self.flow_time_shift_apply_to = str(time_shift_cfg.get("apply_to", "noise")).lower()
        if self.flow_time_shift_apply_to != "noise":
            raise ValueError("model.flow_matching.time_shift.apply_to 目前只支持 noise")
        self.flow_time_shift_base_dim = float(time_shift_cfg.get("base_dim", 4096.0))
        effective_dim_cfg = time_shift_cfg.get("effective_dim", "auto")
        if isinstance(effective_dim_cfg, str) and effective_dim_cfg.lower() == "auto":
            self.flow_time_shift_effective_dim = float(self.policy_tokens * self.generation_dim)
        else:
            self.flow_time_shift_effective_dim = float(effective_dim_cfg)
        if self.flow_time_shift_base_dim <= 0:
            raise ValueError("model.flow_matching.time_shift.base_dim 必须为正数")
        if self.flow_time_shift_effective_dim <= 0:
            raise ValueError("model.flow_matching.time_shift.effective_dim 必须为正数或 auto")
        alpha = (self.flow_time_shift_effective_dim / self.flow_time_shift_base_dim) ** 0.5
        max_alpha = time_shift_cfg.get("max_alpha")
        if max_alpha is not None:
            max_alpha = float(max_alpha)
            if max_alpha <= 0:
                raise ValueError("model.flow_matching.time_shift.max_alpha 必须为正数")
            alpha = min(alpha, max_alpha)
        self.flow_time_shift_alpha = float(alpha)
        self._stage1_keep_stage2_eval = False
        self._stage2_keep_stage1_eval = False

    def _time_tensor(
        self,
        value: int | torch.Tensor,
        *,
        batch_size: int,
        device: torch.device,
        name: str,
    ) -> torch.Tensor:
        if value is None:
            raise ValueError(f"{name} is required for v2 Stage-2 temporal leakage checks")
        tensor = torch.as_tensor(value, device=device)
        if tensor.dim() == 0:
            tensor = tensor.expand(batch_size)
        if tensor.shape[0] != batch_size:
            raise ValueError(f"{name}.shape[0]={tensor.shape[0]} does not match batch_size={batch_size}")
        return tensor.long()

    def _validate_actor_context(self, actor: ActorContextBatch) -> None:
        bsz = actor.proprio.shape[0]
        device = actor.proprio.device
        current_t = self._time_tensor(actor.current_t, batch_size=bsz, device=device, name="actor.current_t")
        visual_start_t = self._time_tensor(
            actor.visual_start_t,
            batch_size=bsz,
            device=device,
            name="actor.visual_start_t",
        )
        visual_end_t = self._time_tensor(
            actor.visual_end_t,
            batch_size=bsz,
            device=device,
            name="actor.visual_end_t",
        )
        proprio_t = self._time_tensor(actor.proprio_t, batch_size=bsz, device=device, name="actor.proprio_t")
        if (visual_start_t > visual_end_t).any():
            raise ValueError("actor visual window has visual_start_t > visual_end_t")
        if (visual_end_t > current_t).any():
            raise ValueError("actor_visual_features must not include frames after current_t")
        if (proprio_t > current_t).any():
            raise ValueError("actor_proprio must not come from after current_t")

    def _validate_stage2_windows(self, actor: ActorContextBatch, target: TargetFutureBatch) -> None:
        self._validate_actor_context(actor)
        bsz = actor.proprio.shape[0]
        device = actor.proprio.device
        current_t = self._time_tensor(actor.current_t, batch_size=bsz, device=device, name="actor.current_t")
        action_start_t = self._time_tensor(
            target.action_start_t,
            batch_size=bsz,
            device=device,
            name="target.action_start_t",
        )
        action_end_t = self._time_tensor(
            target.action_end_t,
            batch_size=bsz,
            device=device,
            name="target.action_end_t",
        )
        if (action_start_t > action_end_t).any():
            raise ValueError("target action window has action_start_t > action_end_t")
        if (action_start_t < current_t).any():
            raise ValueError("target.action_start_t must not be before actor.current_t")

    def _action_num_groups(self, action_encoder_cfg: Mapping) -> int:
        """Return the spatial group count used by UnifiedActionEncoder."""
        action_space = str(action_encoder_cfg.get("action_space", "human_mano"))
        action_dim = int(action_encoder_cfg.get("action_dim", self.action_dim))
        if action_space == "human_mano":
            return 12 if action_dim == 324 and bool(action_encoder_cfg.get("support_bimanual", True)) else 6
        group_size = int(action_encoder_cfg.get("robot_group_size", 16))
        return (action_dim + group_size - 1) // group_size

    def _default_policy_tokens(self, action_encoder_cfg: Mapping) -> int:
        t_patch = int(action_encoder_cfg.get("t_patch", 4))
        n_time = (self.pred_horizon + t_patch - 1) // t_patch
        n_groups = self._action_num_groups(action_encoder_cfg)
        return n_groups * n_time

    def _shift_flow_time(self, t: torch.Tensor) -> torch.Tensor:
        """按 RAE 高维 latent 的噪声比例 shift 时间步。

        本项目的 Stage-2 约定 t=0 是纯噪声、t=1 是 clean latent，
        因此需要对噪声比例 s=1-t 做 RAE 公式，而不是直接 shift t。
        """
        if not self.flow_time_shift_enabled or self.flow_time_shift_alpha == 1.0:
            return t

        alpha = self.flow_time_shift_alpha
        noise_level = (1.0 - t).clamp(1e-5, 1.0 - 1e-5)
        shifted_noise = alpha * noise_level / (1.0 + (alpha - 1.0) * noise_level)
        return (1.0 - shifted_noise).clamp(1e-5, 1.0 - 1e-5)

    def _flow_sampling_time_grid(
        self,
        num_steps: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return the inference time grid in the same shifted time domain used by training."""
        steps = max(1, int(num_steps))
        raw = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=dtype)
        return self._shift_flow_time(raw)

    def _flow_policy_output(
        self,
        policy_output: torch.Tensor,
        zt: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.flow_prediction == "velocity":
            velocity = policy_output
            z1 = zt + (1.0 - t.view(t.shape[0], 1, 1)) * velocity
            return velocity, z1

        z1 = policy_output
        denom = (1.0 - t).view(t.shape[0], 1, 1).clamp_min(self.flow_t_eps)
        velocity = (z1 - zt) / denom
        return velocity, z1

    @staticmethod
    def _split_repa_output(
        policy_output: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if isinstance(policy_output, tuple):
            if len(policy_output) != 2:
                raise ValueError(f"REPA policy output must contain 2 tensors, got {len(policy_output)}")
            return policy_output
        return policy_output, None

    def _apply_repa_guidance(
        self,
        policy_output: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        t: torch.Tensor,
    ) -> torch.Tensor:
        full_prediction, repa_prediction = self._split_repa_output(policy_output)
        return apply_repa_guidance(
            full_prediction,
            repa_prediction,
            t,
            scale=self.repa_guidance_scale,
            t_min=self.repa_guidance_t_min,
            t_max=self.repa_guidance_t_max,
        )

    def _get_vjepa_video_encoder(self, device: torch.device) -> nn.Module:
        if self.vjepa_video_encoder is None:
            from .vjepa2 import FrozenVJEPA2VideoEncoder

            repo_path = self.visual_encoder_cfg.get("repo_path")
            weights_path = self.visual_encoder_cfg.get("weights_path")
            if not repo_path or not weights_path:
                raise ValueError(
                    "raw_video V-JEPA2.1 requires visual_encoder.repo_path and visual_encoder.weights_path"
                )
            self.vjepa_video_encoder = FrozenVJEPA2VideoEncoder(
                repo_path=repo_path,
                weights_path=weights_path,
                checkpoint_key=str(self.visual_encoder_cfg.get("checkpoint_key", "ema_encoder")),
                image_size=int(self.visual_encoder_cfg.get("image_size", 384)),
                patch_size=int(self.visual_encoder_cfg.get("patch_size", 16)),
                tubelet_size=int(self.visual_encoder_cfg.get("tubelet_size", 2)),
                max_frames_per_forward=self.visual_encoder_cfg.get("max_frames_per_forward", 16),
                frames_per_forward_stride=self.visual_encoder_cfg.get("frames_per_forward_stride"),
                freeze_backbone=bool(self.visual_encoder_cfg.get("freeze_backbone", True)),
                strict_load=bool(self.visual_encoder_cfg.get("strict_load", True)),
                layer_aggregation=_cfg(self.visual_encoder_cfg.get("layer_aggregation")),
            ).to(device)
            if self._stage2_keep_stage1_eval:
                self.vjepa_video_encoder.eval()
        return self.vjepa_video_encoder

    def _stage1_decoder_latent_input(
        self,
        fused_tokens: torch.Tensor,
        *,
        validity: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        zero = fused_tokens.new_zeros(())
        stats = {
            "decoder_latent_noise_std": zero,
            "decoder_latent_noise_ratio": zero,
        }
        if (
            not self.training
            or not self.stage1_decoder_latent_noise_enabled
            or self.stage1_decoder_latent_noise_std <= 0.0
        ):
            return fused_tokens, stats

        if self.stage1_decoder_latent_noise_mode == "fixed":
            noise_std = fused_tokens.new_full((fused_tokens.shape[0], 1, 1), self.stage1_decoder_latent_noise_std)
        else:
            scale_source = fused_tokens.detach() if self.stage1_decoder_latent_noise_detach_scale else fused_tokens
            if validity is not None:
                valid = validity.to(device=fused_tokens.device).bool()
                if valid.shape != fused_tokens.shape[:2]:
                    raise ValueError(
                        f"decoder latent validity must be {tuple(fused_tokens.shape[:2])}, "
                        f"got {tuple(valid.shape)}"
                    )
                valid_f = valid.unsqueeze(-1).to(dtype=scale_source.dtype)
                denom = valid_f.sum(dim=(1, 2), keepdim=True).clamp_min(1.0) * fused_tokens.shape[-1]
                rms = (scale_source.float().pow(2) * valid_f.float()).sum(dim=(1, 2), keepdim=True)
                rms = (rms / denom.float()).sqrt().to(dtype=fused_tokens.dtype)
            else:
                rms = scale_source.float().pow(2).mean(dim=(1, 2), keepdim=True).sqrt().to(dtype=fused_tokens.dtype)
            noise_std = rms * self.stage1_decoder_latent_noise_std

        noise = torch.randn_like(fused_tokens) * noise_std
        if validity is not None:
            valid = validity.to(device=fused_tokens.device).bool()
            noise = noise * valid.unsqueeze(-1).to(dtype=noise.dtype)
        noisy = fused_tokens + noise
        clean_norm = fused_tokens.detach().float().norm(dim=-1).mean().clamp_min(1e-8)
        noise_norm = noise.detach().float().norm(dim=-1).mean()
        stats = {
            "decoder_latent_noise_std": noise_std.detach().float().mean(),
            "decoder_latent_noise_ratio": noise_norm / clean_norm,
        }
        return noisy, stats

    def _prepare_visual_features(
        self,
        visual_features: torch.Tensor,
        *,
        vision_attention_mask: Optional[torch.Tensor] = None,
        camera_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if visual_features.dim() == 6:
            encoder = self._get_vjepa_video_encoder(visual_features.device)
            return encoder(
                visual_features,
                frame_validity=vision_attention_mask,
                camera_validity=camera_valid_mask,
            )
        is_single_camera_rgb = (
            visual_features.dim() == 5
            and visual_features.shape[2] == 3
            and visual_features.shape[3] == visual_features.shape[4]
        )
        if visual_features.dim() == 5 and (
            self.visual_feature_source == "raw_video" or is_single_camera_rgb
        ):
            encoder = self._get_vjepa_video_encoder(visual_features.device)
            return encoder(visual_features, frame_validity=vision_attention_mask)
        return visual_features

    def _visual_context_validity(
        self,
        visual_features: torch.Tensor,
        vision_attention_mask: Optional[torch.Tensor],
        camera_valid_mask: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if vision_attention_mask is None and camera_valid_mask is None:
            return None
        frame_valid = vision_attention_mask.to(device=visual_features.device).bool() if vision_attention_mask is not None else None

        def _temporal_valid(bsz: int, t_tokens: int) -> torch.Tensor:
            if frame_valid is None:
                return torch.ones(bsz, t_tokens, device=visual_features.device, dtype=torch.bool)
            if frame_valid.shape[0] != bsz:
                raise ValueError(
                    f"vision_attention_mask batch {frame_valid.shape[0]} does not match visual batch {bsz}"
                )
            if frame_valid.shape[1] == t_tokens:
                return frame_valid
            elif frame_valid.shape[1] < t_tokens:
                pad = torch.zeros(
                    bsz,
                    t_tokens - frame_valid.shape[1],
                    device=visual_features.device,
                    dtype=torch.bool,
                )
                return torch.cat([frame_valid, pad], dim=1)
            else:
                group = (frame_valid.shape[1] + t_tokens - 1) // t_tokens
                pad_len = t_tokens * group - frame_valid.shape[1]
                working = frame_valid
                if pad_len > 0:
                    pad = torch.zeros(bsz, pad_len, device=visual_features.device, dtype=torch.bool)
                    working = torch.cat([working, pad], dim=1)
                return working.reshape(bsz, t_tokens, group).any(dim=-1)

        if visual_features.dim() == 5:
            bsz, n_camera, t_tokens, n_patch, _ = visual_features.shape
            temporal_valid = _temporal_valid(bsz, t_tokens)
            if camera_valid_mask is None:
                camera_valid = torch.ones(bsz, n_camera, device=visual_features.device, dtype=torch.bool)
            else:
                camera_valid = camera_valid_mask.to(device=visual_features.device).bool()
                if camera_valid.shape != (bsz, n_camera):
                    raise ValueError(f"camera_valid_mask must be {(bsz, n_camera)}, got {tuple(camera_valid.shape)}")
            valid = camera_valid[:, :, None, None] & temporal_valid[:, None, :, None]
            return valid.expand(bsz, n_camera, t_tokens, n_patch).reshape(bsz, n_camera * t_tokens * n_patch)
        if visual_features.dim() == 4:
            bsz, t_tokens, n_patch, _ = visual_features.shape
            temporal_valid = _temporal_valid(bsz, t_tokens)
            return temporal_valid.unsqueeze(-1).expand(bsz, t_tokens, n_patch).reshape(bsz, t_tokens * n_patch)
        if visual_features.dim() == 3 and frame_valid is not None and frame_valid.shape[1] == visual_features.shape[1]:
            return frame_valid
        return None

    def _packed_visual_segments(
        self,
        visual_features: torch.Tensor,
        *,
        vision_segment_ids: Optional[torch.Tensor],
        vision_local_time_ids: Optional[torch.Tensor] = None,
        vision_attention_mask: Optional[torch.Tensor] = None,
        segment_camera_valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if vision_segment_ids is None:
            return None, None, None
        if visual_features.dim() != 5:
            raise ValueError("packed vision_segment_ids requires visual_features [B,V,T,P,D]")
        bsz, n_camera, t_steps, n_patch, _ = visual_features.shape
        seg_t = vision_segment_ids.to(device=visual_features.device).long()
        if seg_t.shape != (bsz, t_steps):
            raise ValueError(f"vision_segment_ids must be {(bsz, t_steps)}, got {tuple(seg_t.shape)}")
        valid_t = seg_t >= 0
        if vision_attention_mask is not None:
            valid_t = valid_t & vision_attention_mask.to(device=visual_features.device).bool()

        seg = seg_t[:, None, :, None].expand(bsz, n_camera, t_steps, n_patch)
        valid = valid_t[:, None, :, None].expand(bsz, n_camera, t_steps, n_patch).clone()
        if segment_camera_valid_mask is not None:
            cam_mask = segment_camera_valid_mask.to(device=visual_features.device).bool()
            if cam_mask.dim() != 3 or cam_mask.shape[0] != bsz or cam_mask.shape[2] != n_camera:
                raise ValueError(
                    f"segment_camera_valid_mask must be [B,S,{n_camera}], got {tuple(cam_mask.shape)}"
                )
            camera_valid_by_time = torch.zeros(bsz, n_camera, t_steps, device=visual_features.device, dtype=torch.bool)
            for seg_id in range(cam_mask.shape[1]):
                camera_valid_by_time |= (seg_t == seg_id)[:, None, :] & cam_mask[:, seg_id, :, None]
            valid = valid & camera_valid_by_time[:, :, :, None]

        if vision_local_time_ids is None:
            local_t = torch.arange(t_steps, device=visual_features.device).view(1, 1, t_steps, 1).expand(bsz, n_camera, t_steps, n_patch)
        else:
            local = vision_local_time_ids.to(device=visual_features.device).long()
            if local.shape != (bsz, t_steps):
                raise ValueError(f"vision_local_time_ids must be {(bsz, t_steps)}, got {tuple(local.shape)}")
            local_t = local[:, None, :, None].expand(bsz, n_camera, t_steps, n_patch)
        return (
            seg.reshape(bsz, n_camera * t_steps * n_patch),
            valid.reshape(bsz, n_camera * t_steps * n_patch),
            local_t.reshape(bsz, n_camera * t_steps * n_patch),
        )

    @staticmethod
    def _segment_block_attention_mask(
        segment_ids: torch.Tensor,
        token_validity: Optional[torch.Tensor],
    ) -> torch.Tensor:
        seg = segment_ids.long()
        if token_validity is None:
            valid = seg >= 0
        else:
            valid = token_validity.to(device=seg.device).bool() & (seg >= 0)
        same_segment = seg[:, :, None] == seg[:, None, :]
        key_valid = valid[:, None, :]
        query_valid = valid[:, :, None]
        allowed = same_segment & key_valid
        fallback = key_valid.expand_as(allowed)
        allowed = torch.where(query_valid, allowed, fallback)
        no_key = ~valid.any(dim=1)
        if no_key.any():
            allowed[no_key] = True
        return allowed

    def _action_token_segment_metadata(
        self,
        batch: ActionTokenBatch,
        *,
        action_segment_ids: Optional[torch.Tensor],
        action_local_time_ids: Optional[torch.Tensor],
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if action_segment_ids is None:
            return None, None, None
        seg_frames = action_segment_ids.to(device=batch.tokens.device).long()
        bsz, n_tokens = batch.tokens.shape[:2]
        t_steps = seg_frames.shape[1]
        starts = batch.meta.t_start.long().clamp(0, max(t_steps - 1, 0))
        ends = batch.meta.t_end.long().clamp(0, max(t_steps - 1, 0))
        token_segments = torch.gather(seg_frames, dim=1, index=starts)
        token_end_segments = torch.gather(seg_frames, dim=1, index=ends)
        token_validity = batch.token_validity
        if token_validity is None:
            token_validity = (token_segments >= 0).to(batch.tokens.dtype)
        else:
            token_validity = token_validity.to(device=batch.tokens.device) * (token_segments >= 0).to(token_validity.dtype)
        crosses_segment = (
            (token_segments != token_end_segments)
            & (token_segments >= 0)
            & (token_end_segments >= 0)
            & (token_validity > 0)
        )
        if crosses_segment.any():
            raise ValueError("packed action token crosses segment boundary; check t_patch-aligned packing")

        if action_local_time_ids is None:
            token_positions = (batch.meta.t_start.long() // max(self.action_encoder.t_patch, 1)).clamp_min(0)
        else:
            local_frames = action_local_time_ids.to(device=batch.tokens.device).long()
            local_starts = torch.gather(local_frames.clamp_min(0), dim=1, index=starts)
            token_positions = (local_starts // max(self.action_encoder.t_patch, 1)).clamp_min(0)
        if token_segments.shape != (bsz, n_tokens):
            raise RuntimeError("action token segment metadata shape mismatch")
        return token_segments, token_positions, token_validity

    def _packed_visual_masker(
        self,
        visual_features: torch.Tensor,
        visual_validity: torch.Tensor,
        visual_segment_ids: torch.Tensor,
        visual_local_time_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        flat = self._visual_target_tokens(visual_features)
        bsz, total_tokens, _ = flat.shape
        device = flat.device
        ratio = self.visual_masker._mask_ratio(visual_features)
        max_target_tokens = int(getattr(self.visual_masker, "max_target_tokens", 0) or 0)

        context_lists: list[list[torch.Tensor]] = []
        target_lists: list[list[torch.Tensor]] = []
        for bidx in range(bsz):
            row_context = []
            row_target = []
            target_budget: Optional[int] = max_target_tokens if max_target_tokens > 0 else None
            seg_values = torch.unique(visual_segment_ids[bidx][visual_validity[bidx]], sorted=True)
            for seg_id in seg_values.tolist():
                if seg_id < 0:
                    continue
                valid_idx = torch.nonzero(
                    visual_validity[bidx] & (visual_segment_ids[bidx] == int(seg_id)),
                    as_tuple=False,
                ).flatten()
                count = int(valid_idx.numel())
                if count == 0:
                    continue
                if count <= 1 or ratio <= 0:
                    target = valid_idx[:0]
                    context = valid_idx
                else:
                    target_count = min(count - 1, max(1, int(round(count * ratio))))
                    if target_budget is not None:
                        target_count = min(target_count, max(target_budget, 0))
                    if target_count <= 0:
                        target = valid_idx[:0]
                        context = valid_idx
                    else:
                        order = valid_idx[torch.randperm(count, device=device)]
                        target = torch.sort(order[:target_count]).values
                        context = torch.sort(order[target_count:]).values
                    if target_budget is not None:
                        target_budget -= int(target.numel())
                row_context.append(context)
                row_target.append(target)
            context_lists.append(row_context)
            target_lists.append(row_target)

        context_cat = [
            torch.cat(items, dim=0) if items else torch.zeros(0, device=device, dtype=torch.long)
            for items in context_lists
        ]
        target_cat = [
            torch.cat(items, dim=0) if items else torch.zeros(0, device=device, dtype=torch.long)
            for items in target_lists
        ]
        max_context = max(1, max((int(x.numel()) for x in context_cat), default=0))
        max_target = max((int(x.numel()) for x in target_cat), default=0)
        context_indices = torch.zeros(bsz, max_context, device=device, dtype=torch.long)
        context_validity = torch.zeros(bsz, max_context, device=device, dtype=torch.bool)
        target_indices = torch.zeros(bsz, max_target, device=device, dtype=torch.long)
        target_validity = torch.zeros(bsz, max_target, device=device, dtype=torch.bool)
        for bidx, indices in enumerate(context_cat):
            if indices.numel() > 0:
                context_indices[bidx, : indices.numel()] = indices
                context_validity[bidx, : indices.numel()] = True
        for bidx, indices in enumerate(target_cat):
            if indices.numel() > 0:
                target_indices[bidx, : indices.numel()] = indices
                target_validity[bidx, : indices.numel()] = True

        context_features = torch.gather(flat, dim=1, index=context_indices.unsqueeze(-1).expand(-1, -1, flat.shape[-1]))
        target_mask = torch.zeros(bsz, total_tokens, device=device, dtype=torch.bool)
        if max_target > 0:
            target_mask.scatter_(1, target_indices, target_validity)

        def gather_meta(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
            return torch.gather(values, dim=1, index=indices)

        return {
            "context_features": context_features,
            "context_indices": context_indices,
            "target_indices": target_indices,
            "target_mask": target_mask,
            "context_validity": context_validity,
            "target_validity": target_validity,
            "context_segment_ids": gather_meta(visual_segment_ids, context_indices),
            "target_segment_ids": gather_meta(visual_segment_ids, target_indices) if max_target > 0 else target_indices,
            "context_local_time_ids": gather_meta(visual_local_time_ids, context_indices),
            "target_local_time_ids": gather_meta(visual_local_time_ids, target_indices) if max_target > 0 else target_indices,
        }

    def _segmented_shared_query_fusion(
        self,
        visual_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        *,
        visual_validity: torch.Tensor,
        action_validity: torch.Tensor,
        visual_segment_ids: torch.Tensor,
        action_segment_ids: torch.Tensor,
        segment_valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.use_shared_query_fusion:
            raise ValueError("segment packing requires shared-query fusion")
        if self.packed_attention_mode == "compact":
            return self._segmented_shared_query_fusion_compact(
                visual_tokens,
                action_tokens,
                visual_validity=visual_validity,
                action_validity=action_validity,
                visual_segment_ids=visual_segment_ids,
                action_segment_ids=action_segment_ids,
                segment_valid_mask=segment_valid_mask,
            )
        bsz, n_visual, dim = visual_tokens.shape
        n_action = action_tokens.shape[1]
        n_segments = int(segment_valid_mask.shape[1])
        seg_values = torch.arange(n_segments, device=visual_tokens.device)

        visual_rep = visual_tokens[:, None].expand(bsz, n_segments, n_visual, dim).reshape(bsz * n_segments, n_visual, dim)
        action_rep = action_tokens[:, None].expand(bsz, n_segments, n_action, dim).reshape(bsz * n_segments, n_action, dim)
        visual_valid = (
            visual_validity[:, None, :]
            & (visual_segment_ids[:, None, :] == seg_values.view(1, n_segments, 1))
            & segment_valid_mask[:, :, None].to(device=visual_tokens.device).bool()
        ).reshape(bsz * n_segments, n_visual)
        action_valid = (
            action_validity[:, None, :]
            & (action_segment_ids[:, None, :] == seg_values.view(1, n_segments, 1))
            & segment_valid_mask[:, :, None].to(device=visual_tokens.device).bool()
        ).reshape(bsz * n_segments, n_action)

        if self.use_source_balanced_fusion:
            fused = self.visual_action_fusion(
                visual_rep,
                action_rep,
                visual_validity=visual_valid,
                action_validity=action_valid,
            )
        else:
            context = torch.cat([visual_rep, action_rep], dim=1)
            validity = torch.cat([visual_valid, action_valid], dim=1)
            fused = self.visual_action_fusion(context, context_validity=validity)

        query_count = fused.shape[1]
        fused = fused.reshape(bsz, n_segments, query_count, dim)
        fused_segment_ids = seg_values.view(1, n_segments, 1).expand(bsz, n_segments, query_count)
        fused_validity = segment_valid_mask.to(device=visual_tokens.device).bool().unsqueeze(-1).expand_as(fused_segment_ids)
        return (
            fused.reshape(bsz, n_segments * query_count, dim),
            fused_validity.reshape(bsz, n_segments * query_count),
            fused_segment_ids.reshape(bsz, n_segments * query_count),
        )

    @staticmethod
    def _compact_segment_source(
        tokens: torch.Tensor,
        *,
        validity: torch.Tensor,
        segment_ids: torch.Tensor,
        segment_valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """把 packed row 中每个 segment 的 token 压紧成独立 attention row。"""
        bsz, n_tokens, dim = tokens.shape
        n_segments = int(segment_valid_mask.shape[1])
        row_count = bsz * n_segments
        device = tokens.device
        valid = validity.to(device=device).bool()
        seg_ids = segment_ids.to(device=device).long()
        seg_values = torch.arange(n_segments, device=device)
        membership = (
            valid[:, None, :]
            & (seg_ids[:, None, :] == seg_values.view(1, n_segments, 1))
            & segment_valid_mask.to(device=device).bool()[:, :, None]
        ).reshape(row_count, n_tokens)

        counts = membership.sum(dim=1)
        if n_tokens == 0:
            return (
                tokens.new_zeros(row_count, 1, dim),
                torch.zeros(row_count, 1, device=device, dtype=torch.bool),
            )

        max_len = max(1, int(counts.max().item()) if counts.numel() > 0 else 0)
        compact = tokens.new_zeros(row_count, max_len, dim)
        compact_validity = torch.arange(max_len, device=device).view(1, max_len) < counts.view(row_count, 1)
        if bool((counts > 0).any().item()):
            positions = membership.cumsum(dim=1) - 1
            row_idx, token_idx = torch.nonzero(membership, as_tuple=True)
            dst_idx = positions[row_idx, token_idx].long()
            batch_idx = row_idx // n_segments
            compact[row_idx, dst_idx] = tokens[batch_idx, token_idx]
        return compact, compact_validity

    def _segmented_shared_query_fusion_compact(
        self,
        visual_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        *,
        visual_validity: torch.Tensor,
        action_validity: torch.Tensor,
        visual_segment_ids: torch.Tensor,
        action_segment_ids: torch.Tensor,
        segment_valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, _, dim = visual_tokens.shape
        n_segments = int(segment_valid_mask.shape[1])
        compact_visual, compact_visual_valid = self._compact_segment_source(
            visual_tokens,
            validity=visual_validity,
            segment_ids=visual_segment_ids,
            segment_valid_mask=segment_valid_mask,
        )
        compact_action, compact_action_valid = self._compact_segment_source(
            action_tokens,
            validity=action_validity,
            segment_ids=action_segment_ids,
            segment_valid_mask=segment_valid_mask,
        )

        if self.use_source_balanced_fusion:
            fused = self.visual_action_fusion(
                compact_visual,
                compact_action,
                visual_validity=compact_visual_valid,
                action_validity=compact_action_valid,
            )
        else:
            context = torch.cat([compact_visual, compact_action], dim=1)
            context_validity = torch.cat([compact_visual_valid, compact_action_valid], dim=1)
            fused = self.visual_action_fusion(context, context_validity=context_validity)

        query_count = fused.shape[1]
        fused = fused.reshape(bsz, n_segments, query_count, dim)
        seg_values = torch.arange(n_segments, device=visual_tokens.device)
        fused_segment_ids = seg_values.view(1, n_segments, 1).expand(bsz, n_segments, query_count)
        fused_validity = segment_valid_mask.to(device=visual_tokens.device).bool().unsqueeze(-1).expand_as(fused_segment_ids)
        return (
            fused.reshape(bsz, n_segments * query_count, dim),
            fused_validity.reshape(bsz, n_segments * query_count),
            fused_segment_ids.reshape(bsz, n_segments * query_count),
        )

    @staticmethod
    def _select_segment_padded(
        values: torch.Tensor,
        *,
        segment_ids: torch.Tensor,
        validity: torch.Tensor,
        segment_id: int,
        pad_value: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = values.device
        selected = []
        for bidx in range(values.shape[0]):
            slots = torch.nonzero(validity[bidx] & (segment_ids[bidx] == int(segment_id)), as_tuple=False).flatten()
            selected.append(values[bidx, slots])
        max_len = max((int(item.numel()) for item in selected), default=0)
        out = torch.full((values.shape[0], max_len), pad_value, device=device, dtype=values.dtype)
        mask = torch.zeros(values.shape[0], max_len, device=device, dtype=torch.bool)
        for bidx, item in enumerate(selected):
            if item.numel() > 0:
                out[bidx, : item.numel()] = item
                mask[bidx, : item.numel()] = True
        return out, mask

    @staticmethod
    def _select_segment_values_padded(
        values: torch.Tensor,
        *,
        segment_ids: torch.Tensor,
        validity: torch.Tensor,
        segment_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = values.device
        selected = []
        for bidx in range(values.shape[0]):
            slots = torch.nonzero(validity[bidx] & (segment_ids[bidx] == int(segment_id)), as_tuple=False).flatten()
            selected.append(values[bidx, slots])
        max_len = max((int(item.shape[0]) for item in selected), default=0)
        out = values.new_zeros(values.shape[0], max_len, values.shape[-1])
        mask = torch.zeros(values.shape[0], max_len, device=device, dtype=torch.bool)
        for bidx, item in enumerate(selected):
            if item.shape[0] > 0:
                out[bidx, : item.shape[0]] = item
                mask[bidx, : item.shape[0]] = True
        return out, mask

    def _decode_packed_actions(
        self,
        fused_tokens: torch.Tensor,
        *,
        fused_token_validity: torch.Tensor,
        fused_segment_ids: torch.Tensor,
        action_segment_ids: torch.Tensor,
        action_local_time_ids: Optional[torch.Tensor],
        action_attention_mask: Optional[torch.Tensor],
        segment_valid_mask: torch.Tensor,
        horizon: int,
        action_dim: int,
    ) -> torch.Tensor:
        bsz, _, dim = fused_tokens.shape
        device = fused_tokens.device
        segment_frames = action_segment_ids.to(device=device)
        pred: Optional[torch.Tensor] = None
        if action_attention_mask is None:
            action_attention_mask = segment_frames >= 0
        else:
            action_attention_mask = action_attention_mask.to(device=device).bool() & (segment_frames >= 0)
        if action_local_time_ids is None:
            action_local_time_ids = torch.arange(horizon, device=device).view(1, -1).expand(bsz, -1)
        else:
            action_local_time_ids = action_local_time_ids.to(device=device).long()

        n_segments = int(segment_valid_mask.shape[1])
        for seg_id in range(n_segments):
            frame_mask = action_attention_mask & (segment_frames == seg_id)
            if not frame_mask.any():
                continue
            local_ids = torch.where(frame_mask, action_local_time_ids, torch.zeros_like(action_local_time_ids))
            local_horizon = int(local_ids[frame_mask].max().item()) + 1
            query_validity = torch.zeros(bsz, local_horizon, device=device, dtype=torch.bool)
            for bidx in range(bsz):
                ids = action_local_time_ids[bidx, frame_mask[bidx]]
                if ids.numel() > 0:
                    query_validity[bidx, ids.long()] = True

            context_mask = (fused_segment_ids == seg_id) & fused_token_validity
            context_len = int(context_mask.sum(dim=1).max().item())
            context_len = max(context_len, 1)
            context = fused_tokens.new_zeros(bsz, context_len, dim)
            context_validity = torch.zeros(bsz, context_len, device=device, dtype=torch.bool)
            for bidx in range(bsz):
                slots = torch.nonzero(context_mask[bidx], as_tuple=False).flatten()
                if slots.numel() > 0:
                    context[bidx, : slots.numel()] = fused_tokens[bidx, slots]
                    context_validity[bidx, : slots.numel()] = True

            decoded = self.action_decoder(
                context,
                horizon=local_horizon,
                context_validity=context_validity,
                query_validity=query_validity,
            )[..., :action_dim]
            if pred is None:
                pred = decoded.new_zeros(bsz, horizon, action_dim)
            for bidx in range(bsz):
                positions = torch.nonzero(frame_mask[bidx], as_tuple=False).flatten()
                if positions.numel() > 0:
                    pred[bidx, positions] = decoded[bidx, action_local_time_ids[bidx, positions].long()]
        if pred is None:
            pred = fused_tokens.new_zeros(bsz, horizon, action_dim)
        return pred

    def _segment_temporal_smooth_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor],
        action_segment_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if action_segment_ids is None:
            return temporal_smooth_loss(pred, target, valid_mask=valid_mask)
        if pred.shape[1] < 2:
            return pred.new_zeros(())
        pred_delta = pred[:, 1:] - pred[:, :-1]
        target_delta = target[:, 1:] - target[:, :-1]
        err = (pred_delta.float() - target_delta.float()) ** 2
        if valid_mask is None:
            pair_mask = torch.ones_like(err)
        else:
            mask = valid_mask.float().to(device=err.device)
            pair_mask = mask[:, 1:] * mask[:, :-1]
        segment_frames = action_segment_ids.to(device=err.device)
        same_segment = (
            (segment_frames[:, 1:] == segment_frames[:, :-1])
            & (segment_frames[:, 1:] >= 0)
        )
        pair_mask = pair_mask * same_segment.unsqueeze(-1).to(pair_mask.dtype)
        return (err * pair_mask).sum() / pair_mask.sum().clamp_min(1e-8)

    def _add_visual_camera_embedding(
        self,
        visual_tokens: torch.Tensor,
        visual_indices: torch.Tensor,
        visual_shape: torch.Size | Sequence[int],
    ) -> torch.Tensor:
        if len(visual_shape) != 5:
            return visual_tokens
        n_camera = int(visual_shape[1])
        t_steps = int(visual_shape[2])
        n_patch = int(visual_shape[3])
        if n_camera > self.max_cameras:
            raise ValueError(f"visual camera count {n_camera} exceeds max_cameras={self.max_cameras}")
        tokens_per_camera = max(t_steps * n_patch, 1)
        camera_idx = (visual_indices // tokens_per_camera).clamp(min=0, max=self.max_cameras - 1)
        return visual_tokens + self.visual_camera_embed(camera_idx.to(device=visual_tokens.device))

    def _mask_action_tokens(self, batch: ActionTokenBatch) -> dict[str, torch.Tensor | ActionTokenBatch]:
        tokens = batch.tokens
        bsz, total_tokens, _ = tokens.shape
        device = tokens.device
        if batch.token_validity is None:
            valid = torch.ones(bsz, total_tokens, device=device, dtype=torch.bool)
        else:
            valid = batch.token_validity.to(device=device) > 0

        if total_tokens == 0:
            empty = torch.zeros(bsz, 0, device=device, dtype=torch.long)
            empty_bool = torch.zeros(bsz, 0, device=device, dtype=torch.bool)
            return {
                "context_batch": batch,
                "context_indices": empty,
                "context_validity": empty_bool,
                "target_indices": empty,
                "target_validity": empty_bool,
                "target_meta": batch.meta,
            }

        ratio = min(max(self.action_token_mask_ratio, 0.0), 1.0)
        context_indices_list = []
        target_indices_list = []
        for bidx in range(bsz):
            valid_indices = torch.nonzero(valid[bidx], as_tuple=False).flatten()
            valid_count = int(valid_indices.numel())
            if valid_count <= 1 or ratio <= 0:
                target = valid_indices[:0]
                context = valid_indices if valid_count > 0 else torch.zeros(1, device=device, dtype=torch.long)
            else:
                target_count = min(valid_count - 1, max(1, int(round(valid_count * ratio))))
                order = valid_indices[torch.randperm(valid_count, device=device)]
                target = torch.sort(order[:target_count]).values
                context = torch.sort(order[target_count:]).values
            context_indices_list.append(context)
            target_indices_list.append(target)

        max_context = max(1, max(int(x.numel()) for x in context_indices_list))
        max_target = max(int(x.numel()) for x in target_indices_list)
        context_indices = torch.zeros(bsz, max_context, device=device, dtype=torch.long)
        context_validity = torch.zeros(bsz, max_context, device=device, dtype=torch.bool)
        target_indices = torch.zeros(bsz, max_target, device=device, dtype=torch.long)
        target_validity = torch.zeros(bsz, max_target, device=device, dtype=torch.bool)
        for bidx, indices in enumerate(context_indices_list):
            if indices.numel() > 0:
                context_indices[bidx, : indices.numel()] = indices
                context_validity[bidx, : indices.numel()] = valid[bidx, indices]
        for bidx, indices in enumerate(target_indices_list):
            if indices.numel() > 0:
                target_indices[bidx, : indices.numel()] = indices
                target_validity[bidx, : indices.numel()] = valid[bidx, indices]

        context_batch = self.action_encoder.gather_token_batch(
            batch,
            context_indices,
            token_validity=context_validity.to(tokens.dtype),
        )
        if max_target > 0:
            target_batch = self.action_encoder.gather_token_batch(
                batch,
                target_indices,
                token_validity=target_validity.to(tokens.dtype),
            )
            target_meta = target_batch.meta
        else:
            target_meta = TubeMeta(
                target_indices,
                target_indices,
                target_indices,
                target_indices,
                target_indices,
                target_indices,
            )
        return {
            "context_batch": context_batch,
            "context_indices": context_indices,
            "context_validity": context_validity,
            "target_indices": target_indices,
            "target_validity": target_validity,
            "target_meta": target_meta,
        }

    def _stage1_action_view_mask(
        self,
        batch: ActionTokenBatch,
        view: str,
    ) -> torch.Tensor:
        """为新 Action-Query 主线构造保留完整 token 拓扑的动作内容 mask。"""
        view = str(view).strip().lower()
        if view not in {"clean", "partial", "video_only"}:
            raise ValueError(f"Stage-1 action view 仅支持 clean/partial/video_only，实际为 {view!r}")
        if batch.token_validity is None:
            valid = torch.ones(batch.tokens.shape[:2], device=batch.tokens.device, dtype=torch.bool)
        else:
            valid = batch.token_validity.to(device=batch.tokens.device) > 0
        ratio = self.stage1_reconstruction_mask_ratios[view]
        if ratio <= 0.0:
            return torch.zeros_like(valid)
        if ratio >= 1.0:
            return valid

        result = torch.zeros_like(valid)
        time_ids = batch.meta.t_start.long() // max(self.action_encoder.t_patch, 1)
        group_ids = batch.meta.group_idx.long()
        for batch_index in range(valid.shape[0]):
            valid_indices = torch.nonzero(valid[batch_index], as_tuple=False).flatten()
            valid_count = int(valid_indices.numel())
            if valid_count <= 1 or ratio <= 0:
                continue
            target_count = min(valid_count - 1, max(1, int(round(valid_count * ratio))))
            mode_index = int(torch.randint(len(self.stage1_partial_mask_modes), (1,), device=valid.device).item())
            mode = self.stage1_partial_mask_modes[mode_index]
            row_time = time_ids[batch_index]
            row_group = group_ids[batch_index]
            unique_times = torch.unique(row_time[valid_indices], sorted=True)
            unique_groups = torch.unique(row_group[valid_indices], sorted=True)

            if mode == "temporal_span":
                groups_per_time = max(1, int(unique_groups.numel()))
                span_count = min(
                    int(unique_times.numel()),
                    max(1, (target_count + groups_per_time - 1) // groups_per_time),
                )
                max_start = max(0, int(unique_times.numel()) - span_count)
                start = int(torch.randint(max_start + 1, (1,), device=valid.device).item())
                ordered_times = unique_times[start : start + span_count]
                ordered_parts = [
                    torch.nonzero(valid[batch_index] & (row_time == time_id), as_tuple=False).flatten()
                    for time_id in ordered_times
                ]
                candidates = torch.cat(ordered_parts) if ordered_parts else valid_indices[:0]
            else:
                n_times = max(1, int(unique_times.numel()))
                n_groups = max(1, int(unique_groups.numel()))
                time_span = min(n_times, max(1, int(round((target_count * n_times / n_groups) ** 0.5))))
                group_count = min(n_groups, max(1, (target_count + time_span - 1) // time_span))
                max_start = max(0, n_times - time_span)
                start = int(torch.randint(max_start + 1, (1,), device=valid.device).item())
                selected_times = unique_times[start : start + time_span]
                selected_groups = unique_groups[
                    torch.randperm(n_groups, device=valid.device)[:group_count]
                ]
                candidates = torch.nonzero(
                    valid[batch_index]
                    & torch.isin(row_time, selected_times)
                    & torch.isin(row_group, selected_groups),
                    as_tuple=False,
                ).flatten()
                if candidates.numel() > 1:
                    candidates = candidates[torch.randperm(candidates.numel(), device=valid.device)]

            selected = candidates[:target_count]
            if selected.numel() < target_count:
                remaining = valid_indices[~torch.isin(valid_indices, selected)]
                if remaining.numel() > 1:
                    remaining = remaining[torch.randperm(remaining.numel(), device=valid.device)]
                selected = torch.cat([selected, remaining[: target_count - selected.numel()]])
            result[batch_index, selected] = True
        return result

    def _action_target_dof_mask(
        self,
        target_meta: TubeMeta,
        target_validity: torch.Tensor,
        action_shape: torch.Size | Sequence[int],
    ) -> torch.Tensor:
        bsz, t_steps, action_dim = int(action_shape[0]), int(action_shape[1]), int(action_shape[2])
        device = target_validity.device
        mask = torch.zeros(bsz, t_steps, action_dim, device=device, dtype=torch.float32)
        if target_validity.numel() == 0:
            return mask

        if self.action_encoder.human_tokenizer is not None:
            groups = list(self.action_encoder.human_tokenizer.group_to_indices.values())
        else:
            groups = [
                list(range(i * self.action_encoder.robot_group_size, min((i + 1) * self.action_encoder.robot_group_size, action_dim)))
                for i in range(self.action_encoder.num_robot_groups)
            ]

        for bidx in range(bsz):
            valid_slots = torch.nonzero(target_validity[bidx], as_tuple=False).flatten()
            for slot in valid_slots.tolist():
                group_idx = int(target_meta.group_idx[bidx, slot].item())
                if group_idx < 0 or group_idx >= len(groups):
                    continue
                t_start = max(0, int(target_meta.t_start[bidx, slot].item()))
                t_end = min(t_steps - 1, int(target_meta.t_end[bidx, slot].item()))
                if t_start > t_end:
                    continue
                dof_idx = torch.as_tensor(groups[group_idx], device=device, dtype=torch.long)
                dof_idx = dof_idx[dof_idx < action_dim]
                if dof_idx.numel() > 0:
                    mask[bidx, t_start : t_end + 1, dof_idx] = 1.0
        return mask

    def _visual_target_tokens(self, visual_features: torch.Tensor) -> torch.Tensor:
        if visual_features.dim() == 5:
            bsz, n_camera, t_steps, n_patch, dim = visual_features.shape
            return visual_features.reshape(bsz, n_camera * t_steps * n_patch, dim)
        if visual_features.dim() == 4:
            bsz, t_steps, n_patch, dim = visual_features.shape
            return visual_features.reshape(bsz, t_steps * n_patch, dim)
        if visual_features.dim() == 3:
            return visual_features
        raise ValueError(f"Unsupported visual feature shape: {tuple(visual_features.shape)}")

    def _all_visual_indices(self, visual_features: torch.Tensor) -> torch.Tensor:
        tokens = self._visual_target_tokens(visual_features)
        return torch.arange(tokens.shape[1], device=visual_features.device).unsqueeze(0).expand(tokens.shape[0], -1)

    def _gather_visual_targets(self, visual_features: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        target_tokens = self._visual_target_tokens(visual_features).detach()
        gather_idx = indices.unsqueeze(-1).expand(-1, -1, target_tokens.shape[-1])
        gathered = torch.gather(target_tokens, dim=1, index=gather_idx)
        # V-JEPA2.1 normalizes every teacher target token before applying the
        # prediction loss. Gathering first is equivalent and avoids
        # materializing a normalized copy of all dense video tokens.
        return F.layer_norm(gathered, (gathered.shape[-1],))

    def _visual_l1_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        err = (pred.float() - target.float()).abs().mean(dim=-1)
        if weights is None:
            return err.mean() if err.numel() > 0 else pred.new_zeros(())
        weights = weights.to(device=err.device, dtype=err.dtype)
        return (err * weights).sum() / weights.sum().clamp_min(1e-8)

    def _latent_balance_losses(self, fused_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        zero = fused_tokens.new_zeros(())
        if fused_tokens.shape[1] <= 1:
            token_diversity_loss = zero
        else:
            normalized = F.normalize(fused_tokens.float(), dim=-1, eps=1e-6)
            similarity = torch.matmul(normalized, normalized.transpose(1, 2))
            offdiag_mask = ~torch.eye(
                fused_tokens.shape[1],
                device=fused_tokens.device,
                dtype=torch.bool,
            )
            token_diversity_loss = similarity[:, offdiag_mask].pow(2).mean()

        source_gate_balance_loss = zero
        source_gate_visual_mean = zero
        source_gate_action_mean = zero
        gate_fn = getattr(self.visual_action_fusion, "source_gate_probs", None)
        if callable(gate_fn):
            gate_probs = gate_fn().to(device=fused_tokens.device, dtype=fused_tokens.dtype)
            source_gate_balance_loss = (gate_probs - 0.5).pow(2).mean()
            source_gate_visual_mean = gate_probs[:, 0].mean()
            source_gate_action_mean = gate_probs[:, 1].mean()

        latent_balance_loss = token_diversity_loss + source_gate_balance_loss
        return {
            "latent_balance_loss": latent_balance_loss,
            "latent_token_diversity_loss": token_diversity_loss,
            "source_gate_balance_loss": source_gate_balance_loss,
            "source_gate_visual_mean": source_gate_visual_mean,
            "source_gate_action_mean": source_gate_action_mean,
        }

    def _near_visible_weights(
        self,
        visible_indices: torch.Tensor,
        masked_indices: torch.Tensor,
        visual_shape: torch.Size | Sequence[int],
    ) -> torch.Tensor:
        if visible_indices.numel() == 0 or masked_indices.numel() == 0:
            return torch.zeros_like(visible_indices, dtype=torch.float32)

        if len(visual_shape) == 5:
            n_camera = int(visual_shape[1])
            t_steps = int(visual_shape[2])
            n_patch = int(visual_shape[3])
        elif len(visual_shape) == 4:
            n_camera = 1
            n_patch = int(visual_shape[2])
            t_steps = int(visual_shape[1])
        else:
            n_camera = 1
            t_steps = 1
            max_idx = int(torch.cat([visible_indices, masked_indices], dim=1).max().item()) if (
                visible_indices.numel() + masked_indices.numel()
            ) > 0 else 0
            n_patch = max(max_idx + 1, 1)

        tokens_per_camera = max(t_steps * n_patch, 1)
        visible_c = (visible_indices // tokens_per_camera).float() if n_camera > 1 else torch.zeros_like(visible_indices, dtype=torch.float32)
        masked_c = (masked_indices // tokens_per_camera).float() if n_camera > 1 else torch.zeros_like(masked_indices, dtype=torch.float32)
        visible_rem = visible_indices % tokens_per_camera
        masked_rem = masked_indices % tokens_per_camera
        visible_t = (visible_rem // n_patch).float()
        visible_p = (visible_rem % n_patch).float()
        masked_t = (masked_rem // n_patch).float()
        masked_p = (masked_rem % n_patch).float()

        dc = (visible_c.unsqueeze(2) - masked_c.unsqueeze(1)).abs()
        dt = (visible_t.unsqueeze(2) - masked_t.unsqueeze(1)).abs()
        dp = (visible_p.unsqueeze(2) - masked_p.unsqueeze(1)).abs()
        near = (dc == 0) & (dt <= max(self.visual_near_temporal_radius, 0)) & (dp <= max(self.visual_near_patch_radius, 0))
        scaled_dt = dt / max(float(self.visual_near_temporal_radius), 1.0)
        scaled_dp = dp / max(float(self.visual_near_patch_radius), 1.0)
        dist = scaled_dt + scaled_dp
        dist = dist.masked_fill(~near, float("inf"))
        min_dist = dist.min(dim=2).values
        weights = torch.exp(-min_dist / max(self.visual_distance_tau, 1e-6))
        return torch.where(torch.isfinite(min_dist), weights, torch.zeros_like(weights))

    def _compute_visual_prediction_loss(
        self,
        visual_features: torch.Tensor,
        fused_tokens: torch.Tensor,
        masked_indices: torch.Tensor,
        visible_indices: torch.Tensor,
        context_validity: Optional[torch.Tensor] = None,
        masked_validity: Optional[torch.Tensor] = None,
        visible_validity: Optional[torch.Tensor] = None,
        visible_context_tokens: Optional[torch.Tensor] = None,
        visible_context_validity: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        zero = fused_tokens.new_zeros(())
        masked_loss = zero
        visible_loss = zero

        if masked_indices.shape[1] > 0:
            masked_target = self._gather_visual_targets(visual_features, masked_indices)
            masked_pred = self.visual_feature_decoder(
                fused_tokens,
                masked_indices,
                visual_shape=visual_features.shape,
                context_validity=context_validity,
                visible_context_tokens=visible_context_tokens,
                visible_context_validity=visible_context_validity,
            )
            masked_loss = self._visual_l1_loss(masked_pred, masked_target, masked_validity)

        use_visible = self.visual_loss_scope in {"all", "masked_heavy", "visible_near"}
        if use_visible and self.visual_visible_near_weight > 0 and visible_indices.shape[1] > 0:
            visible_weights = self._near_visible_weights(visible_indices, masked_indices, visual_features.shape)
            if visible_validity is not None:
                visible_weights = visible_weights * visible_validity.to(device=visible_weights.device, dtype=visible_weights.dtype)
            if visible_weights.sum() > 0:
                visible_target = self._gather_visual_targets(visual_features, visible_indices)
                visible_pred = self.visual_feature_decoder(
                    fused_tokens,
                    visible_indices,
                    visual_shape=visual_features.shape,
                    context_validity=context_validity,
                    visible_context_tokens=visible_context_tokens,
                    visible_context_validity=visible_context_validity,
                )
                visible_loss = self._visual_l1_loss(visible_pred, visible_target, visible_weights)

        total = self.visual_masked_weight * masked_loss + self.visual_visible_near_weight * visible_loss
        return {
            "visual_pred_loss": total,
            "visual_masked_loss": masked_loss,
            "visual_visible_near_loss": visible_loss,
        }

    def _compute_visual_prediction_loss_packed(
        self,
        visual_features: torch.Tensor,
        *,
        fused_tokens: torch.Tensor,
        fused_token_validity: torch.Tensor,
        fused_segment_ids: torch.Tensor,
        masked_indices: torch.Tensor,
        masked_segment_ids: torch.Tensor,
        masked_local_time_ids: torch.Tensor,
        masked_validity: torch.Tensor,
        visible_indices: torch.Tensor,
        visible_segment_ids: torch.Tensor,
        visible_local_time_ids: torch.Tensor,
        visible_validity: torch.Tensor,
        visible_context_tokens: torch.Tensor,
        segment_valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        zero = fused_tokens.new_zeros(())
        masked_sum = zero
        masked_weight = zero
        visible_sum = zero
        visible_weight = zero
        n_segments = int(segment_valid_mask.shape[1])

        for seg_id in range(n_segments):
            target_idx, target_valid = self._select_segment_padded(
                masked_indices,
                segment_ids=masked_segment_ids,
                validity=masked_validity,
                segment_id=seg_id,
            )
            target_time, _ = self._select_segment_padded(
                masked_local_time_ids,
                segment_ids=masked_segment_ids,
                validity=masked_validity,
                segment_id=seg_id,
            )
            if target_idx.shape[1] > 0:
                context_mask = (fused_segment_ids == seg_id) & fused_token_validity
                context_len = max(1, int(context_mask.sum(dim=1).max().item()))
                context = fused_tokens.new_zeros(fused_tokens.shape[0], context_len, fused_tokens.shape[-1])
                context_valid = torch.zeros(fused_tokens.shape[0], context_len, device=fused_tokens.device, dtype=torch.bool)
                for bidx in range(fused_tokens.shape[0]):
                    slots = torch.nonzero(context_mask[bidx], as_tuple=False).flatten()
                    if slots.numel() > 0:
                        context[bidx, : slots.numel()] = fused_tokens[bidx, slots]
                        context_valid[bidx, : slots.numel()] = True

                visible_idx_s, visible_valid_s = self._select_segment_padded(
                    visible_indices,
                    segment_ids=visible_segment_ids,
                    validity=visible_validity,
                    segment_id=seg_id,
                )
                visible_time_s, _ = self._select_segment_padded(
                    visible_local_time_ids,
                    segment_ids=visible_segment_ids,
                    validity=visible_validity,
                    segment_id=seg_id,
                )
                visible_tokens_s = None
                if visible_idx_s.shape[1] > 0:
                    visible_tokens_s, visible_valid_s = self._select_segment_values_padded(
                        visible_context_tokens,
                        segment_ids=visible_segment_ids,
                        validity=visible_validity,
                        segment_id=seg_id,
                    )

                pred = self.visual_feature_decoder(
                    context,
                    target_idx,
                    visual_shape=visual_features.shape,
                    context_validity=context_valid,
                    visible_context_tokens=visible_tokens_s,
                    visible_context_validity=visible_valid_s if visible_idx_s.shape[1] > 0 else None,
                    target_temporal_ids=target_time,
                )
                target = self._gather_visual_targets(visual_features, target_idx)
                err = (pred.float() - target.float()).abs().mean(dim=-1)
                weights = target_valid.to(device=err.device, dtype=err.dtype)
                masked_sum = masked_sum + (err * weights).sum()
                masked_weight = masked_weight + weights.sum()

                use_visible = self.visual_loss_scope in {"all", "masked_heavy", "visible_near"}
                if use_visible and self.visual_visible_near_weight > 0 and visible_idx_s.shape[1] > 0:
                    near_weights = self._near_visible_weights(visible_idx_s, target_idx, visual_features.shape)
                    near_weights = near_weights * visible_valid_s.to(device=near_weights.device, dtype=near_weights.dtype)
                    if bool((near_weights.sum() > 0).item()):
                        visible_pred = self.visual_feature_decoder(
                            context,
                            visible_idx_s,
                            visual_shape=visual_features.shape,
                            context_validity=context_valid,
                            visible_context_tokens=visible_tokens_s,
                            visible_context_validity=visible_valid_s,
                            target_temporal_ids=visible_time_s,
                        )
                        visible_target = self._gather_visual_targets(visual_features, visible_idx_s)
                        visible_err = (visible_pred.float() - visible_target.float()).abs().mean(dim=-1)
                        visible_sum = visible_sum + (visible_err * near_weights).sum()
                        visible_weight = visible_weight + near_weights.sum()

        masked_loss = masked_sum / masked_weight.clamp_min(1e-8)
        visible_loss = visible_sum / visible_weight.clamp_min(1e-8) if bool((visible_weight > 0).item()) else zero
        total = self.visual_masked_weight * masked_loss + self.visual_visible_near_weight * visible_loss
        return {
            "visual_pred_loss": total,
            "visual_masked_loss": masked_loss,
            "visual_visible_near_loss": visible_loss,
        }

    def _encode_visual_action_packed(
        self,
        visual_features: torch.Tensor,
        action: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor],
        vision_attention_mask: Optional[torch.Tensor],
        camera_valid_mask: Optional[torch.Tensor],
        apply_visual_mask: bool,
        apply_action_mask: bool,
        vision_segment_ids: torch.Tensor,
        action_segment_ids: torch.Tensor,
        vision_local_time_ids: Optional[torch.Tensor],
        action_local_time_ids: Optional[torch.Tensor],
        segment_valid_mask: torch.Tensor,
        segment_camera_valid_mask: Optional[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        if not self.use_shared_query_fusion:
            raise ValueError("segment packing only supports shared-query fusion")

        visual_features = self._prepare_visual_features(
            visual_features,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
        )
        visual_features = self.visual_token_pooler(visual_features)
        visual_segment_flat, visual_validity, visual_local_flat = self._packed_visual_segments(
            visual_features,
            vision_segment_ids=vision_segment_ids,
            vision_local_time_ids=vision_local_time_ids,
            vision_attention_mask=vision_attention_mask,
            segment_camera_valid_mask=segment_camera_valid_mask,
        )
        if visual_segment_flat is None or visual_validity is None or visual_local_flat is None:
            raise ValueError("packed mode requires vision_segment_ids")

        if apply_visual_mask and self.use_visual_masking:
            mask_info = self._packed_visual_masker(
                visual_features,
                visual_validity=visual_validity,
                visual_segment_ids=visual_segment_flat,
                visual_local_time_ids=visual_local_flat,
            )
            context_visual = mask_info["context_features"]
            visual_mask = mask_info["target_mask"]
            target_indices = mask_info["target_indices"]
            context_indices = mask_info["context_indices"]
            visual_context_validity = mask_info["context_validity"]
            visual_target_validity = mask_info["target_validity"]
            visual_context_segment_ids = mask_info["context_segment_ids"]
            visual_target_segment_ids = mask_info["target_segment_ids"]
            visual_context_local_time_ids = mask_info["context_local_time_ids"]
            visual_target_local_time_ids = mask_info["target_local_time_ids"]
        else:
            context_visual = self._visual_target_tokens(visual_features)
            context_indices = self._all_visual_indices(visual_features)
            target_indices = context_indices
            visual_mask = torch.zeros_like(visual_validity)
            visual_context_validity = visual_validity
            visual_target_validity = visual_validity
            visual_context_segment_ids = visual_segment_flat
            visual_target_segment_ids = visual_segment_flat
            visual_context_local_time_ids = visual_local_flat
            visual_target_local_time_ids = visual_local_flat

        visual_tokens = self.vision_projector(context_visual)
        visual_tokens = self._add_visual_camera_embedding(visual_tokens, context_indices, visual_features.shape)
        visual_context_validity = visual_context_validity.to(device=visual_tokens.device).bool()

        raw_action_batch = self.action_encoder.tokenize_with_metadata(action, valid_mask=valid_mask)
        token_segment_ids, token_positions, token_validity = self._action_token_segment_metadata(
            raw_action_batch,
            action_segment_ids=action_segment_ids,
            action_local_time_ids=action_local_time_ids,
        )
        if token_segment_ids is None or token_positions is None or token_validity is None:
            raise ValueError("packed mode requires action_segment_ids")
        raw_action_batch = raw_action_batch._replace(
            token_validity=token_validity,
            attention_mask=self._segment_block_attention_mask(token_segment_ids, token_validity),
        )

        action_target_validity = None
        action_target_meta = None
        if apply_action_mask:
            action_mask_info = self._mask_action_tokens(raw_action_batch)
            context_batch = action_mask_info["context_batch"]
            context_indices_action = action_mask_info["context_indices"]
            action_context_segment_ids = torch.gather(token_segment_ids, dim=1, index=context_indices_action)
            action_context_positions = torch.gather(token_positions, dim=1, index=context_indices_action)
            context_validity = action_mask_info["context_validity"].to(
                device=context_batch.tokens.device,
                dtype=token_validity.dtype,
            )
            action_attention = self._segment_block_attention_mask(action_context_segment_ids, context_validity)
            action_batch = self.action_encoder.encode_token_batch(
                context_batch,
                token_positions=action_context_positions,
                attention_mask=action_attention,
            )
            action_target_validity = action_mask_info["target_validity"]
            action_target_meta = action_mask_info["target_meta"]
        else:
            action_context_segment_ids = token_segment_ids
            action_batch = self.action_encoder.encode_token_batch(
                raw_action_batch,
                token_positions=token_positions,
                attention_mask=raw_action_batch.attention_mask,
            )

        action_tokens = self.action_to_model(action_batch.tokens)
        if action_batch.token_validity is None:
            action_validity = torch.ones(action_tokens.shape[:2], device=action_tokens.device, dtype=torch.bool)
        else:
            action_validity = action_batch.token_validity.to(device=action_tokens.device) > 0
            action_tokens = action_tokens * action_validity.unsqueeze(-1).to(action_tokens.dtype)

        segment_valid = segment_valid_mask.to(device=visual_tokens.device).bool()
        fused_tokens, fused_token_validity, fused_segment_ids = self._segmented_shared_query_fusion(
            visual_tokens,
            action_tokens,
            visual_validity=visual_context_validity,
            action_validity=action_validity,
            visual_segment_ids=visual_context_segment_ids.to(device=visual_tokens.device),
            action_segment_ids=action_context_segment_ids.to(device=action_tokens.device),
            segment_valid_mask=segment_valid,
        )

        fusion_tokens = fused_tokens
        fused_tokens = self.latent_projection(fusion_tokens)
        if fused_token_validity is not None:
            fused_tokens = fused_tokens * fused_token_validity.unsqueeze(-1).to(fused_tokens.dtype)

        return {
            "visual_features": visual_features,
            "visual_tokens": visual_tokens,
            "visual_mask": visual_mask,
            "visual_context_indices": context_indices,
            "visual_target_indices": target_indices,
            "visual_context_validity": visual_context_validity,
            "visual_target_validity": visual_target_validity,
            "visual_context_segment_ids": visual_context_segment_ids.to(device=fused_tokens.device),
            "visual_target_segment_ids": visual_target_segment_ids.to(device=fused_tokens.device),
            "visual_context_local_time_ids": visual_context_local_time_ids.to(device=fused_tokens.device),
            "visual_target_local_time_ids": visual_target_local_time_ids.to(device=fused_tokens.device),
            "action_token_validity": action_batch.token_validity,
            "action_token_segment_ids": action_context_segment_ids.to(device=fused_tokens.device),
            "action_target_validity": action_target_validity,
            "action_target_meta": action_target_meta,
            "fusion_tokens": fusion_tokens,
            "fused_tokens": fused_tokens,
            "fused_token_validity": fused_token_validity,
            "fused_segment_ids": fused_segment_ids,
            "segment_valid_mask": segment_valid,
        }

    def encode_visual_action(
        self,
        visual_features: torch.Tensor,
        action: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        vision_attention_mask: Optional[torch.Tensor] = None,
        camera_valid_mask: Optional[torch.Tensor] = None,
        apply_visual_mask: bool = False,
        apply_action_mask: bool = False,
        action_view: str = "clean",
        vision_segment_ids: Optional[torch.Tensor] = None,
        action_segment_ids: Optional[torch.Tensor] = None,
        vision_local_time_ids: Optional[torch.Tensor] = None,
        action_local_time_ids: Optional[torch.Tensor] = None,
        segment_valid_mask: Optional[torch.Tensor] = None,
        segment_camera_valid_mask: Optional[torch.Tensor] = None,
        visual_features_prepared: bool = False,
    ) -> dict[str, torch.Tensor]:
        if vision_segment_ids is not None or action_segment_ids is not None:
            if self.use_action_query_stage1 and action_view != "clean":
                raise ValueError("vjepa2_action_query 暂不支持 packed segment 的 masked action view")
            if vision_segment_ids is None or action_segment_ids is None or segment_valid_mask is None:
                raise ValueError(
                    "segment packing requires vision_segment_ids, action_segment_ids and segment_valid_mask"
                )
            return self._encode_visual_action_packed(
                visual_features,
                action,
                valid_mask=valid_mask,
                vision_attention_mask=vision_attention_mask,
                camera_valid_mask=camera_valid_mask,
                apply_visual_mask=apply_visual_mask,
                apply_action_mask=apply_action_mask,
                vision_segment_ids=vision_segment_ids,
                action_segment_ids=action_segment_ids,
                vision_local_time_ids=vision_local_time_ids,
                action_local_time_ids=action_local_time_ids,
                segment_valid_mask=segment_valid_mask,
                segment_camera_valid_mask=segment_camera_valid_mask,
            )

        if not visual_features_prepared:
            visual_features = self._prepare_visual_features(
                visual_features,
                vision_attention_mask=vision_attention_mask,
                camera_valid_mask=camera_valid_mask,
            )
        visual_features = self.visual_token_pooler(visual_features)
        visual_validity = self._visual_context_validity(
            visual_features,
            vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
        )
        if apply_visual_mask and self.use_visual_masking:
            if visual_validity is None:
                mask_info = self.visual_masker(visual_features)
            else:
                mask_info = self.visual_masker(visual_features, token_validity=visual_validity)
            context_visual = mask_info["context_features"]
            visual_mask = mask_info["target_mask"]
            target_indices = mask_info["target_indices"]
            context_indices = mask_info["context_indices"]
            visual_context_validity = mask_info.get("context_validity")
            visual_target_validity = mask_info.get("target_validity")
        else:
            target_tokens = self._visual_target_tokens(visual_features)
            context_visual = visual_features
            visual_mask = torch.zeros(target_tokens.shape[:2], device=visual_features.device, dtype=torch.bool)
            target_indices = self._all_visual_indices(visual_features)
            context_indices = target_indices
            visual_context_validity = visual_validity
            visual_target_validity = torch.ones_like(target_indices, dtype=torch.bool)

        visual_tokens = self.vision_projector(context_visual)
        visual_tokens = self._add_visual_camera_embedding(visual_tokens, context_indices, visual_features.shape)

        action_target_validity = None
        action_target_meta = None
        action_view_mask = None
        if self.use_action_query_stage1:
            raw_action_batch = self.action_encoder.tokenize_with_metadata(action, valid_mask=valid_mask)
            action_view_mask = self._stage1_action_view_mask(raw_action_batch, action_view)
            view_action_batch = self.action_encoder.apply_mask_scaffold(raw_action_batch, action_view_mask)
            action_batch = self.action_encoder.encode_token_batch(view_action_batch)
            action_target_validity = action_view_mask
            action_target_meta = raw_action_batch.meta
        elif self.use_shared_query_fusion and apply_action_mask:
            raw_action_batch = self.action_encoder.tokenize_with_metadata(action, valid_mask=valid_mask)
            action_mask_info = self._mask_action_tokens(raw_action_batch)
            action_batch = self.action_encoder.encode_token_batch(action_mask_info["context_batch"])
            action_target_validity = action_mask_info["target_validity"]
            action_target_meta = action_mask_info["target_meta"]
        else:
            action_batch = self.action_encoder.encode_with_metadata(action, valid_mask=valid_mask)

        action_tokens = self.action_to_model(action_batch.tokens)
        if action_batch.token_validity is not None:
            action_tokens = action_tokens * action_batch.token_validity.unsqueeze(-1).to(action_tokens.dtype)
        action_query_validity = (
            torch.ones(action_tokens.shape[:2], device=action_tokens.device, dtype=torch.bool)
            if action_batch.token_validity is None
            else action_batch.token_validity.to(device=action_tokens.device) > 0
        )
        if self.use_action_query_stage1 and visual_context_validity is None:
            visual_context_validity = torch.ones(
                visual_tokens.shape[:2], device=visual_tokens.device, dtype=torch.bool
            )

        if self.use_shared_query_fusion:
            if visual_context_validity is None:
                visual_context_validity = torch.ones(
                    visual_tokens.shape[:2],
                    device=visual_tokens.device,
                    dtype=torch.bool,
                )
            else:
                visual_context_validity = visual_context_validity.to(device=visual_tokens.device).bool()
            if action_batch.token_validity is None:
                action_validity = torch.ones(action_tokens.shape[:2], device=action_tokens.device, dtype=torch.bool)
            else:
                action_validity = action_batch.token_validity.to(device=action_tokens.device) > 0
            if self.use_source_balanced_fusion:
                fused_tokens = self.visual_action_fusion(
                    visual_tokens,
                    action_tokens,
                    visual_validity=visual_context_validity,
                    action_validity=action_validity,
                )
            else:
                context_tokens = torch.cat([visual_tokens, action_tokens], dim=1)
                context_validity = torch.cat([visual_context_validity, action_validity], dim=1)
                fused_tokens = self.visual_action_fusion(context_tokens, context_validity=context_validity)
            fused_token_validity = torch.ones(fused_tokens.shape[:2], device=fused_tokens.device, dtype=torch.bool)
        else:
            if self.use_action_query_stage1:
                fused_tokens = self.visual_action_fusion(
                    action_tokens,
                    visual_tokens,
                    action_validity=action_query_validity,
                    visual_validity=visual_context_validity,
                )
            else:
                fused_tokens = self.visual_action_fusion(action_tokens, visual_tokens)
            if action_batch.token_validity is not None:
                fused_tokens = fused_tokens * action_batch.token_validity.unsqueeze(-1).to(fused_tokens.dtype)
            fused_token_validity = action_query_validity if self.use_action_query_stage1 else action_batch.token_validity

        fusion_tokens = fused_tokens
        fused_tokens = self.latent_projection(fusion_tokens)
        if fused_token_validity is not None:
            fused_tokens = fused_tokens * fused_token_validity.unsqueeze(-1).to(fused_tokens.dtype)

        return {
            "visual_features": visual_features,
            "visual_tokens": visual_tokens,
            "visual_mask": visual_mask,
            "visual_context_indices": context_indices,
            "visual_target_indices": target_indices,
            "visual_context_validity": visual_context_validity,
            "visual_target_validity": visual_target_validity,
            "action_token_validity": action_query_validity if self.use_action_query_stage1 else action_batch.token_validity,
            "action_tokens": action_tokens,
            "action_view_mask": action_view_mask,
            "action_time_ids": action_batch.meta.t_start.long() // max(self.action_encoder.t_patch, 1),
            "action_group_ids": action_batch.meta.group_idx.long(),
            "action_part_ids": action_batch.meta.part_idx.long(),
            "action_target_validity": action_target_validity,
            "action_target_meta": action_target_meta,
            "fusion_tokens": fusion_tokens,
            "fused_tokens": fused_tokens,
            "fused_token_validity": fused_token_validity,
        }

    def encode_intent(
        self,
        visual_features: torch.Tensor,
        action: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        vision_attention_mask: Optional[torch.Tensor] = None,
        camera_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.encode_visual_action(
            visual_features,
            action,
            valid_mask=valid_mask,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
            apply_visual_mask=False,
        )["fused_tokens"]

    def encode_intent_condition_with_mask(
        self,
        intent: IntentDemoBatch,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if intent.fused_tokens is not None:
            enc = {
                "fused_tokens": intent.fused_tokens,
                "fused_token_validity": intent.fused_token_validity,
            }
        else:
            if intent.visual_features is None or intent.action is None:
                raise ValueError("IntentDemoBatch 需要 visual/action 或离线 fused_tokens。")
            enc = self.encode_visual_action(
                intent.visual_features,
                intent.action,
                valid_mask=intent.valid_mask,
                vision_attention_mask=intent.vision_attention_mask,
                camera_valid_mask=intent.camera_valid_mask,
                apply_visual_mask=False,
            )
        if not self.intent_qformer_enabled:
            return enc["fused_tokens"], enc.get("fused_token_validity")
        tokens = self.intent_qformer(
            enc["fused_tokens"],
            context_validity=enc.get("fused_token_validity"),
        )
        validity = (
            enc.get("fused_token_validity")
            if self.intent_condition_adapter_type == "mlp2x_gelu"
            else None
        )
        return tokens, validity

    def encode_intent_condition(self, intent: IntentDemoBatch) -> torch.Tensor:
        tokens, _ = self.encode_intent_condition_with_mask(intent)
        return tokens

    def encode_task_id_condition(
        self,
        task_ids: Optional[Sequence[object]],
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, None]:
        if self.task_id_prompt is None:
            raise RuntimeError("task-ID intent conditioning is not enabled for this model")
        if task_ids is None or isinstance(task_ids, (str, bytes)):
            raise ValueError("task-ID intent conditioning requires one task ID per batch row")
        normalized = [str(task_id).strip() for task_id in task_ids]
        if len(normalized) != int(batch_size):
            raise ValueError(
                "task-ID batch size does not match Stage-2 inputs: "
                f"task_ids={len(normalized)}, batch_size={int(batch_size)}"
            )
        unknown = sorted({task_id for task_id in normalized if task_id not in self.task_id_to_index})
        if unknown:
            raise ValueError(
                "Unknown task ID(s) for task-ID intent conditioning: "
                f"{unknown}; configured={list(self.task_id_to_index)}"
            )
        indices = torch.tensor(
            [self.task_id_to_index[task_id] for task_id in normalized],
            device=device,
            dtype=torch.long,
        )
        tokens = self.task_id_prompt(indices).reshape(
            int(batch_size),
            self.task_id_prompt_tokens,
            self.latent_dim,
        )
        return tokens.to(dtype=dtype), None

    def _stage2_intent_condition(
        self,
        intent: IntentDemoBatch,
        task_ids: Optional[Sequence[object]],
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.intent_conditioning_mode == "task_id":
            return self.encode_task_id_condition(
                task_ids,
                batch_size=batch_size,
                device=device,
                dtype=dtype,
            )
        return self.encode_intent_condition_with_mask(intent)

    def _current_proprio(self, proprio: torch.Tensor) -> torch.Tensor:
        if proprio.dim() == 2:
            return proprio.unsqueeze(1)
        if proprio.dim() == 3:
            return proprio[:, -1:]
        raise ValueError(f"actor proprio must be [B,D] or [B,T,D], got {tuple(proprio.shape)}")

    def _dit_proprio(self, proprio: torch.Tensor) -> Optional[torch.Tensor]:
        if self.dit_proprio_conditioning == "history":
            if proprio.dim() == 2:
                return proprio.unsqueeze(1)
            if proprio.dim() == 3:
                return proprio
            raise ValueError(f"actor proprio must be [B,D] or [B,T,D], got {tuple(proprio.shape)}")
        current = self._current_proprio(proprio)
        if self.dit_proprio_conditioning == "current":
            return current
        if self.dit_proprio_conditioning == "null":
            return None
        raise RuntimeError(f"Unsupported dit_proprio_conditioning={self.dit_proprio_conditioning!r}")

    def _dit_proprio_mask(
        self,
        valid_mask: Optional[torch.Tensor],
        proprio: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Reduce the D-dimensional actor mask to the DiT proprio token axis."""
        if self.dit_proprio_conditioning == "null" or valid_mask is None:
            return None

        mask = valid_mask.to(device=proprio.device).bool()
        if mask.dim() == 3:
            mask = mask.any(dim=-1)
        elif mask.dim() == 2:
            if proprio.dim() != 3 or mask.shape != proprio.shape[:2]:
                mask = mask.any(dim=-1, keepdim=True)
        elif mask.dim() == 1:
            mask = mask.unsqueeze(1)
        else:
            raise ValueError(
                "actor valid_mask must be [B,D], [B,T], or [B,T,D], "
                f"got {tuple(valid_mask.shape)}"
            )

        expected_history = 1 if proprio.dim() == 2 else int(proprio.shape[1])
        if mask.shape != (proprio.shape[0], expected_history):
            raise ValueError(
                "actor valid_mask does not align with actor proprio history: "
                f"mask={tuple(mask.shape)}, proprio={tuple(proprio.shape)}"
            )
        if self.dit_proprio_conditioning == "current":
            return mask[:, -1:]
        if self.dit_proprio_conditioning == "history":
            return mask
        raise RuntimeError(f"Unsupported dit_proprio_conditioning={self.dit_proprio_conditioning!r}")

    def _actor_robot_token(
        self,
        robot_id: Optional[Sequence[str] | torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        indices = self.actor_condition_encoder._robot_indices(robot_id, batch_size, device)
        return self.actor_condition_encoder.robot_embed(indices).to(dtype=dtype).unsqueeze(1)

    def _encode_current_image_condition(
        self,
        actor: ActorContextBatch,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if actor.visual_features is None:
            raise ValueError(
                "direct_proprio_current_image requires actor.visual_features; "
                "actor fused latent cannot replace the current image"
            )
        visual_features = self._prepare_visual_features(
            actor.visual_features,
            vision_attention_mask=actor.vision_attention_mask,
            camera_valid_mask=actor.camera_valid_mask,
        )
        visual_features = self.visual_token_pooler(visual_features)
        visual_validity = self._visual_context_validity(
            visual_features,
            actor.vision_attention_mask,
            camera_valid_mask=actor.camera_valid_mask,
        )
        visual_indices = self._all_visual_indices(visual_features)
        visual_tokens = self.vision_projector(visual_features)
        visual_tokens = self._add_visual_camera_embedding(
            visual_tokens,
            visual_indices,
            visual_features.shape,
        )
        if visual_validity is not None:
            visual_validity = visual_validity.to(device=visual_tokens.device).bool()
            has_valid = visual_validity.any(dim=1)
            if not has_valid.all():
                bad = torch.nonzero(~has_valid, as_tuple=False).flatten().tolist()
                raise ValueError(f"actor current image has no valid camera tokens for batch rows {bad}")
            visual_tokens = visual_tokens * visual_validity.unsqueeze(-1).to(visual_tokens.dtype)
        return visual_tokens, visual_validity

    def encode_actor_condition_with_mask(
        self,
        actor: ActorContextBatch,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.actor_conditioning_mode == "direct_proprio_current_image":
            return self._encode_current_image_condition(actor)

        if not self.actor_qformer_enabled:
            if actor.visual_features is None:
                raise ValueError("actor_qformer 关闭时不能只使用离线 actor fused latent。")
            return self.actor_condition_encoder(
                actor.visual_features,
                actor.proprio,
                robot_id=actor.robot_id,
            ), None

        if actor.fused_tokens is not None:
            enc = {
                "fused_tokens": actor.fused_tokens,
                "fused_token_validity": actor.fused_token_validity,
            }
        else:
            if actor.visual_features is None:
                raise ValueError("ActorContextBatch 需要 visual_features 或离线 fused_tokens。")
            enc = self.encode_visual_action(
                actor.visual_features,
                actor.proprio,
                valid_mask=actor.valid_mask,
                vision_attention_mask=actor.vision_attention_mask,
                camera_valid_mask=actor.camera_valid_mask,
                apply_visual_mask=False,
            )
        actor_tokens = self.actor_qformer(
            enc["fused_tokens"],
            context_validity=enc.get("fused_token_validity"),
        )
        actor_mask = (
            enc.get("fused_token_validity")
            if self.actor_condition_adapter_type == "mlp2x_gelu"
            else None
        )
        if self.actor_qformer_append_robot_token:
            robot_token = self._actor_robot_token(
                actor.robot_id,
                actor_tokens.shape[0],
                actor_tokens.device,
                actor_tokens.dtype,
            )
            actor_tokens = torch.cat([actor_tokens, robot_token], dim=1)
            if actor_mask is not None:
                robot_valid = torch.ones(
                    actor_tokens.shape[0],
                    1,
                    device=actor_tokens.device,
                    dtype=torch.bool,
                )
                actor_mask = torch.cat(
                    [actor_mask.to(device=actor_tokens.device).bool(), robot_valid],
                    dim=1,
                )
        return actor_tokens, actor_mask

    def encode_actor_condition(self, actor: ActorContextBatch) -> torch.Tensor:
        actor_tokens, _ = self.encode_actor_condition_with_mask(actor)
        return actor_tokens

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
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if intent_mask is None and actor_mask is None and proprio_mask is None:
            return self.latent_dit_policy(noisy_latent, proprio, t, intent_tokens, actor_tokens)
        return self.latent_dit_policy(
            noisy_latent,
            proprio,
            t,
            intent_tokens,
            actor_tokens,
            intent_mask=intent_mask,
            vision_mask=actor_mask,
            proprio_mask=proprio_mask,
        )

    def normalize_generation_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Apply the fixed RAE Stage-1 latent statistics before DiT."""
        if not self.latent_normalization_enabled:
            return latent
        mean = self.latent_normalization_mean.to(device=latent.device, dtype=latent.dtype)
        variance = self.latent_normalization_var.to(device=latent.device, dtype=latent.dtype)
        return (latent - mean) / torch.sqrt(variance + self.latent_normalization_eps)

    def denormalize_generation_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Invert RAE normalization before passing a generated latent to Stage-1."""
        if not self.latent_normalization_enabled:
            return latent
        mean = self.latent_normalization_mean.to(device=latent.device, dtype=latent.dtype)
        variance = self.latent_normalization_var.to(device=latent.device, dtype=latent.dtype)
        return latent * torch.sqrt(variance + self.latent_normalization_eps) + mean

    def generation_context_validity(
        self,
        actor: ActorContextBatch,
        *,
        horizon: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Build the decoder memory mask used for generated action latents.

        Future targets are unavailable at inference, but the active/inactive DoF
        layout is observable from the current proprio validity mask. Tokenizing a
        zero action with that mask preserves the exact group/time ordering of the
        generation encoder, including padded time blocks.
        """
        if actor.valid_mask is None:
            return None
        valid_mask = actor.valid_mask.to(device=actor.proprio.device)
        if valid_mask.ndim != 3 or valid_mask.shape[0] != actor.proprio.shape[0]:
            raise ValueError(
                "actor.valid_mask must be [B,T,D] to build generation context validity, "
                f"got {tuple(valid_mask.shape)}"
            )
        target_horizon = int(horizon or self.pred_horizon)
        encoder = self.target_action_encoder if self.target_encoder_enabled else self.action_encoder
        if encoder is None:
            return None
        current_valid = valid_mask[:, -1:, :].bool()
        repeated_valid = current_valid.expand(-1, target_horizon, -1)
        dummy_action = torch.zeros(
            repeated_valid.shape,
            device=actor.proprio.device,
            dtype=actor.proprio.dtype,
        )
        token_batch = encoder.tokenize_with_metadata(dummy_action, valid_mask=repeated_valid)
        token_validity = token_batch.token_validity
        if token_validity is None:
            return None
        token_validity = token_validity.bool()
        if token_validity.shape[1] != self.policy_tokens:
            raise ValueError(
                "Generated latent validity topology mismatch: "
                f"got {tuple(token_validity.shape)}, expected token count {self.policy_tokens}"
            )
        return token_validity

    def encode_action_latent(
        self,
        visual_features: torch.Tensor,
        action: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.encode_visual_action(
            visual_features,
            action,
            valid_mask=valid_mask,
            apply_visual_mask=False,
        )["fused_tokens"]

    def encode_target_visual_action(self, visual_features: torch.Tensor, action: torch.Tensor, **kwargs):
        """Encode target windows with the optional native44/action-block graph."""
        if not self.target_encoder_enabled:
            return self.encode_visual_action(visual_features, action, **kwargs)
        original = (self.action_encoder, self.action_to_model, self.visual_action_fusion, self.latent_projection)
        self.action_encoder, self.action_to_model = self.target_action_encoder, self.target_action_to_model
        self.visual_action_fusion, self.latent_projection = self.target_visual_action_fusion, self.target_latent_projection
        try:
            return self.encode_visual_action(visual_features, action, **kwargs)
        finally:
            self.action_encoder, self.action_to_model, self.visual_action_fusion, self.latent_projection = original

    def encode_rtc_prefix_latent(
        self,
        action: torch.Tensor,
        prefix_steps: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode only runtime-known prefix actions without future visual/action leakage."""
        if self.action_generation_space != "latent":
            raise RuntimeError("RTC prefix latent requires latent action generation")
        padded_action, padded_valid = pad_rtc_known_prefix(
            action,
            prefix_steps,
            valid_mask=valid_mask,
        )
        action_batch = self.action_encoder.encode_with_metadata(
            padded_action,
            valid_mask=padded_valid,
        )
        prefix_latent = self.latent_projection(self.action_to_model(action_batch.tokens))
        if prefix_latent.shape[1:] != (self.policy_tokens, self.generation_dim):
            raise ValueError(
                "RTC action-only prefix latent topology mismatch: "
                f"got {tuple(prefix_latent.shape[1:])}, "
                f"expected {(self.policy_tokens, self.generation_dim)}"
            )
        return prefix_latent

    def _compute_vam_action_query(
        self,
        enc: Mapping[str, torch.Tensor],
        alignment: Mapping[str, torch.Tensor],
        *,
        training_progress: float,
    ) -> dict[str, torch.Tensor]:
        """按 ITM 方式从双塔相似度中采样双向困难负样本。"""
        fused_tokens = enc["fused_tokens"]
        fusion_tokens = enc.get("fusion_tokens", fused_tokens)
        zero = fusion_tokens.sum() * 0.0
        if self.vam_head is None:
            return {
                "loss": zero,
                "accuracy": zero.detach(),
                "auc": zero.detach(),
                "negative_similarity": zero.detach(),
                "video_negative_candidates": zero.detach(),
                "action_negative_candidates": zero.detach(),
                "skipped_fraction": zero.detach(),
                "participating_anchors": zero.detach(),
            }

        similarity = alignment["cosine_similarity"]
        legal = alignment.get(
            "negative_candidate_mask",
            alignment["pair_validity"] & ~alignment["positive_mask"],
        )
        random_only = float(training_progress) < self.vam_random_warmup_ratio
        negative_actions = sample_similarity_weighted_negatives(
            similarity,
            legal,
            top_k=self.vam_top_k,
            temperature=self.vam_temperature,
            random_only=random_only,
        )
        negative_videos = sample_similarity_weighted_negatives(
            similarity.transpose(0, 1),
            legal.transpose(0, 1),
            top_k=self.vam_top_k,
            temperature=self.vam_temperature,
            random_only=random_only,
        )
        anchor_valid = alignment["video_row_validity"] & alignment["action_row_validity"]
        participating = anchor_valid & ((negative_actions >= 0) | (negative_videos >= 0))
        anchors = torch.nonzero(participating, as_tuple=False).flatten()
        if anchors.numel() == 0:
            skipped = (
                anchor_valid.new_ones((), dtype=fused_tokens.dtype)
                if anchor_valid.any()
                else zero.detach()
            )
            return {
                "loss": zero,
                "accuracy": zero.detach(),
                "auc": zero.detach(),
                "negative_similarity": zero.detach(),
                "video_negative_candidates": legal.transpose(0, 1).sum(dim=1).float().mean().detach(),
                "action_negative_candidates": legal.sum(dim=1).float().mean().detach(),
                "skipped_fraction": skipped.detach(),
                "participating_anchors": zero.detach(),
            }

        candidate_tokens = [fusion_tokens[anchors]]
        candidate_validity = [enc["fused_token_validity"][anchors]]
        candidate_labels = [torch.ones(anchors.numel(), device=fused_tokens.device, dtype=fused_tokens.dtype)]
        negative_similarities = []

        action_anchors = torch.nonzero(anchor_valid & (negative_actions >= 0), as_tuple=False).flatten()
        if action_anchors.numel() > 0:
            action_indices = negative_actions[action_anchors]
            negative_fused = self.visual_action_fusion(
                enc["action_tokens"][action_indices],
                enc["visual_tokens"][action_anchors],
                action_validity=enc["action_token_validity"][action_indices],
                visual_validity=enc["visual_context_validity"][action_anchors],
            )
            candidate_tokens.append(negative_fused)
            candidate_validity.append(enc["action_token_validity"][action_indices])
            candidate_labels.append(
                torch.zeros(action_anchors.numel(), device=fused_tokens.device, dtype=fused_tokens.dtype)
            )
            negative_similarities.append(similarity[action_anchors, action_indices])

        video_anchors = torch.nonzero(anchor_valid & (negative_videos >= 0), as_tuple=False).flatten()
        if video_anchors.numel() > 0:
            video_indices = negative_videos[video_anchors]
            negative_fused = self.visual_action_fusion(
                enc["action_tokens"][video_anchors],
                enc["visual_tokens"][video_indices],
                action_validity=enc["action_token_validity"][video_anchors],
                visual_validity=enc["visual_context_validity"][video_indices],
            )
            candidate_tokens.append(negative_fused)
            candidate_validity.append(enc["action_token_validity"][video_anchors])
            candidate_labels.append(
                torch.zeros(video_anchors.numel(), device=fused_tokens.device, dtype=fused_tokens.dtype)
            )
            negative_similarities.append(similarity[video_indices, video_anchors])

        logits, row_valid = self.vam_head(
            torch.cat(candidate_tokens, dim=0),
            torch.cat(candidate_validity, dim=0),
        )
        labels = torch.cat(candidate_labels, dim=0)
        loss_items = F.binary_cross_entropy_with_logits(logits.float(), labels.float(), reduction="none")
        valid_f = row_valid.to(dtype=loss_items.dtype)
        loss = (loss_items * valid_f).sum() / valid_f.sum().clamp_min(1.0)
        predictions = logits >= 0
        accuracy = (predictions == (labels > 0.5))[row_valid].float().mean()
        negative_similarity = (
            torch.cat(negative_similarities).detach().float().mean()
            if negative_similarities
            else zero.detach()
        )
        skipped_fraction = (~participating & anchor_valid).float().sum() / anchor_valid.float().sum().clamp_min(1.0)
        return {
            "loss": loss,
            "accuracy": accuracy.detach(),
            "auc": binary_ranking_auc(logits[row_valid].detach(), labels[row_valid].detach()),
            "negative_similarity": negative_similarity,
            "video_negative_candidates": legal.transpose(0, 1).sum(dim=1).float().mean().detach(),
            "action_negative_candidates": legal.sum(dim=1).float().mean().detach(),
            "skipped_fraction": skipped_fraction.detach(),
            "participating_anchors": participating.sum().to(dtype=fused_tokens.dtype).detach(),
        }

    def _compute_loss_stage1_action_query(
        self,
        visual_features: torch.Tensor,
        action: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor],
        action_attention_mask: Optional[torch.Tensor],
        vision_attention_mask: Optional[torch.Tensor],
        camera_valid_mask: Optional[torch.Tensor],
        branch: str,
        equivalence_ids: Optional[Sequence[object]],
        task_ids: Optional[Sequence[object]],
        training_progress: float,
        loss_weights: Optional[Mapping[str, float]],
    ) -> dict[str, torch.Tensor]:
        branch = str(branch).strip().lower()
        if branch not in {"clean", "partial", "video_only"}:
            raise ValueError(f"未知 Stage-1 分支：{branch!r}")
        weights = _cfg(loss_weights)
        # 两路多模态前向共用一次视频 backbone 计算；后续投影、动作编码与融合仍各自前向。
        prepared_visual_features = self._prepare_visual_features(
            visual_features,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
        )
        alignment_weight = float(weights.get("global_alignment", 0.1))
        vam_weight = float(weights.get("vam", 0.1))

        def zero_vam_metrics(zero: torch.Tensor) -> dict[str, torch.Tensor]:
            return {
                "loss": zero,
                "accuracy": zero.detach(),
                "auc": zero.detach(),
                "negative_similarity": zero.detach(),
                "video_negative_candidates": zero.detach(),
                "action_negative_candidates": zero.detach(),
                "skipped_fraction": zero.detach(),
                "participating_anchors": zero.detach(),
            }

        if alignment_weight > 0.0 or vam_weight > 0.0:
            # Alignment/VAM 需要 clean 动作视图，独立于随后采样的重建视图。
            clean_enc = self.encode_visual_action(
                prepared_visual_features,
                action,
                valid_mask=valid_mask,
                vision_attention_mask=vision_attention_mask,
                camera_valid_mask=camera_valid_mask,
                apply_visual_mask=False,
                action_view="clean",
                visual_features_prepared=True,
            )
            if self.global_alignment is None:
                raise RuntimeError("vjepa2_action_query 缺少 Global Alignment 模块")
            global_metrics = self.global_alignment(
                clean_enc["visual_tokens"],
                clean_enc["action_tokens"],
                video_validity=clean_enc["visual_context_validity"],
                action_validity=clean_enc["action_token_validity"],
                equivalence_ids=equivalence_ids,
                task_ids=task_ids,
            )
            global_loss = global_metrics["loss"]
            if vam_weight > 0.0:
                vam_metrics = self._compute_vam_action_query(
                    clean_enc,
                    global_metrics,
                    training_progress=training_progress,
                )
            else:
                vam_metrics = zero_vam_metrics(clean_enc["fusion_tokens"].sum() * 0.0)
        else:
            # Pure action-reconstruction runs must not pay for a second clean
            # encoder pass or construct unused alignment/VAM graphs.
            auxiliary_zero = action.sum() * 0.0
            global_metrics = {}
            global_loss = auxiliary_zero
            vam_metrics = zero_vam_metrics(auxiliary_zero)

        # 第二次前向独立采样重建 mask；即使 mask=0，重建梯度也正常返回编码器。
        enc = self.encode_visual_action(
            prepared_visual_features,
            action,
            valid_mask=valid_mask,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
            apply_visual_mask=False,
            action_view=branch,
            visual_features_prepared=True,
        )
        decoder_source = enc["fused_tokens"]
        decoder_fused_tokens, decoder_noise_stats = self._stage1_decoder_latent_input(
            decoder_source,
            validity=enc["fused_token_validity"],
        )
        full_action_mask = expand_valid_mask(valid_mask, action.shape[-1])
        if action_attention_mask is None and full_action_mask is not None:
            action_attention_mask = full_action_mask.any(dim=-1)
        target_action = self.action_decoder.select_target(action)
        action_mask = (
            None
            if full_action_mask is None
            else self.action_decoder.select_target(full_action_mask)
        )
        action_pred = self.action_decoder(
            decoder_fused_tokens,
            horizon=action.shape[1],
            context_validity=enc["fused_token_validity"],
            query_validity=action_attention_mask,
        )
        action_rec_loss = masked_smooth_l1(action_pred, target_action, action_mask)
        velocity_loss = temporal_velocity_smooth_l1(
            action_pred, target_action, action_mask
        )

        zero = action_pred.sum() * 0.0
        reconstruction = action_rec_loss + float(weights.get("action_velocity", 0.05)) * velocity_loss
        legacy_rec_key = {
            "partial": "partial_action_rec",
            "clean": "clean_action_rec",
            "video_only": "video_only_action_rec",
        }[branch]
        reconstruction_weight = float(weights.get("action_rec", weights.get(legacy_rec_key, 1.0)))
        total = (
            reconstruction_weight * reconstruction
            + alignment_weight * global_loss
            + vam_weight * vam_metrics["loss"]
        )

        def global_stat(name: str) -> torch.Tensor:
            value = global_metrics.get(name)
            return zero.detach() if value is None else value.detach()

        view_mask = enc["action_view_mask"]
        valid_tokens = enc["action_token_validity"] > 0
        mask_fraction = (
            (view_mask & valid_tokens).float().sum() / valid_tokens.float().sum().clamp_min(1.0)
            if view_mask is not None
            else zero.detach()
        )
        return {
            "loss": total,
            "action_rec_loss": action_rec_loss.detach(),
            "smooth_loss": velocity_loss.detach(),
            "action_velocity_loss": velocity_loss.detach(),
            "clean_action_rec_loss": action_rec_loss.detach() if branch == "clean" else zero.detach(),
            "partial_action_rec_loss": action_rec_loss.detach() if branch == "partial" else zero.detach(),
            "video_only_action_rec_loss": action_rec_loss.detach() if branch == "video_only" else zero.detach(),
            "global_alignment_loss": global_loss.detach(),
            "global_positive_pairs": global_stat("positive_pairs"),
            "global_negative_pairs": global_stat("negative_pairs"),
            "global_valid_rows": global_stat("valid_rows"),
            "global_negative_pairs_per_valid_row": global_stat("negative_pairs_per_valid_row"),
            "global_sampled_negative_pairs": global_stat("sampled_negative_pairs"),
            "global_sampled_negative_pairs_per_valid_row": global_stat("sampled_negative_pairs_per_valid_row"),
            "global_effective_negative_pairs_per_valid_row": global_stat("effective_negative_pairs_per_valid_row"),
            "global_target_negative_pairs_per_row": global_stat("target_negative_pairs_per_row"),
            "global_ignored_same_task_pairs": global_stat("ignored_same_task_pairs"),
            "global_equivalent_positive_pairs": global_stat("equivalent_positive_pairs"),
            "global_equivalence_id_coverage": global_stat("equivalence_id_coverage"),
            "global_logit_scale": global_stat("logit_scale_value"),
            "global_logit_bias": global_stat("logit_bias_value"),
            "video_to_action_recall_at_1": global_stat("video_to_action_recall_at_1"),
            "video_to_action_recall_at_5": global_stat("video_to_action_recall_at_5"),
            "action_to_video_recall_at_1": global_stat("action_to_video_recall_at_1"),
            "action_to_video_recall_at_5": global_stat("action_to_video_recall_at_5"),
            "vam_loss": vam_metrics["loss"].detach(),
            "vam_accuracy": vam_metrics["accuracy"],
            "vam_batch_auc": vam_metrics["auc"],
            "vam_negative_similarity": vam_metrics["negative_similarity"],
            "vam_video_negative_candidates": vam_metrics["video_negative_candidates"],
            "vam_action_negative_candidates": vam_metrics["action_negative_candidates"],
            "vam_skipped_fraction": vam_metrics["skipped_fraction"],
            "vam_participating_anchors": vam_metrics["participating_anchors"],
            "branch_clean": action_pred.new_tensor(float(branch == "clean")),
            "branch_partial": action_pred.new_tensor(float(branch == "partial")),
            "branch_video_only": action_pred.new_tensor(float(branch == "video_only")),
            "action_mask_fraction": mask_fraction.detach(),
            "fused_token_norm": enc["fused_tokens"].detach().float().norm(dim=-1).mean(),
            "decoder_latent_noise_std": decoder_noise_stats["decoder_latent_noise_std"].detach(),
            "decoder_latent_noise_ratio": decoder_noise_stats["decoder_latent_noise_ratio"].detach(),
        }

    def compute_loss_stage1(
        self,
        visual_features: torch.Tensor,
        action: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        action_attention_mask: Optional[torch.Tensor] = None,
        vision_attention_mask: Optional[torch.Tensor] = None,
        camera_valid_mask: Optional[torch.Tensor] = None,
        vision_segment_ids: Optional[torch.Tensor] = None,
        action_segment_ids: Optional[torch.Tensor] = None,
        vision_local_time_ids: Optional[torch.Tensor] = None,
        action_local_time_ids: Optional[torch.Tensor] = None,
        segment_valid_mask: Optional[torch.Tensor] = None,
        segment_camera_valid_mask: Optional[torch.Tensor] = None,
        robot_id: Optional[Sequence[str] | torch.Tensor] = None,
        current_proprio: Optional[torch.Tensor] = None,
        branch: str = "partial",
        equivalence_ids: Optional[Sequence[object]] = None,
        task_ids: Optional[Sequence[object]] = None,
        training_progress: float = 1.0,
        loss_weights: Optional[Mapping[str, float]] = None,
    ) -> dict[str, torch.Tensor]:
        if self.use_action_query_stage1:
            if action_segment_ids is not None or vision_segment_ids is not None:
                raise ValueError("vjepa2_action_query 暂不支持真正的 segment-packed Stage-1 batch")
            return self._compute_loss_stage1_action_query(
                visual_features,
                action,
                valid_mask=valid_mask,
                action_attention_mask=action_attention_mask,
                vision_attention_mask=vision_attention_mask,
                camera_valid_mask=camera_valid_mask,
                branch=branch,
                equivalence_ids=equivalence_ids,
                task_ids=task_ids,
                training_progress=training_progress,
                loss_weights=loss_weights,
            )
        weights = _cfg(loss_weights)
        is_packed = action_segment_ids is not None
        enc = self.encode_visual_action(
            visual_features,
            action,
            valid_mask=valid_mask,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
            apply_visual_mask=True,
            apply_action_mask=self.use_shared_query_fusion and self.action_token_mask_ratio > 0,
            vision_segment_ids=vision_segment_ids,
            action_segment_ids=action_segment_ids,
            vision_local_time_ids=vision_local_time_ids,
            action_local_time_ids=action_local_time_ids,
            segment_valid_mask=segment_valid_mask,
            segment_camera_valid_mask=segment_camera_valid_mask,
        )
        decoder_fused_tokens, decoder_noise_stats = self._stage1_decoder_latent_input(
            enc["fused_tokens"],
            validity=enc["fused_token_validity"],
        )
        full_action_mask = expand_valid_mask(valid_mask, action.shape[-1])
        if action_attention_mask is None and full_action_mask is not None:
            action_attention_mask = full_action_mask.any(dim=-1)
        target_action = self.action_decoder.select_target(action)
        action_mask = (
            None
            if full_action_mask is None
            else self.action_decoder.select_target(full_action_mask)
        )
        if is_packed:
            if segment_valid_mask is None:
                raise ValueError("packed Stage-1 loss requires segment_valid_mask")
            action_pred = self._decode_packed_actions(
                decoder_fused_tokens,
                fused_token_validity=enc["fused_token_validity"],
                fused_segment_ids=enc["fused_segment_ids"],
                action_segment_ids=action_segment_ids,
                action_local_time_ids=action_local_time_ids,
                action_attention_mask=action_attention_mask,
                segment_valid_mask=segment_valid_mask,
                horizon=action.shape[1],
                action_dim=self.action_decoder.action_dim,
            )
        else:
            action_pred_full = self.action_decoder(
                decoder_fused_tokens,
                horizon=action.shape[1],
                context_validity=enc["fused_token_validity"],
                query_validity=action_attention_mask,
            )
            action_pred = action_pred_full
        masked_action_token_loss = (
            self.use_shared_query_fusion
            and enc["action_target_validity"] is not None
            and enc["action_target_validity"].numel() > 0
        )
        if masked_action_token_loss:
            target_mask = self._action_target_dof_mask(
                enc["action_target_meta"],
                enc["action_target_validity"],
                action.shape,
            )
            target_mask = self.action_decoder.select_target(target_mask)
            if action_mask is not None:
                target_mask = target_mask * action_mask.to(device=target_mask.device, dtype=target_mask.dtype)
            action_rec_loss = masked_mse(action_pred, target_action, target_mask)
        else:
            action_rec_loss = masked_mse(action_pred, target_action, action_mask)

        if self.use_visual_prediction:
            if is_packed:
                visual_losses = self._compute_visual_prediction_loss_packed(
                    visual_features=enc["visual_features"],
                    fused_tokens=decoder_fused_tokens,
                    fused_token_validity=enc["fused_token_validity"],
                    fused_segment_ids=enc["fused_segment_ids"],
                    masked_indices=enc["visual_target_indices"],
                    masked_segment_ids=enc["visual_target_segment_ids"],
                    masked_local_time_ids=enc["visual_target_local_time_ids"],
                    masked_validity=enc["visual_target_validity"],
                    visible_indices=enc["visual_context_indices"],
                    visible_segment_ids=enc["visual_context_segment_ids"],
                    visible_local_time_ids=enc["visual_context_local_time_ids"],
                    visible_validity=enc["visual_context_validity"],
                    visible_context_tokens=enc["visual_tokens"],
                    segment_valid_mask=enc["segment_valid_mask"],
                )
            else:
                visual_losses = self._compute_visual_prediction_loss(
                    visual_features=enc["visual_features"],
                    fused_tokens=decoder_fused_tokens,
                    masked_indices=enc["visual_target_indices"],
                    visible_indices=enc["visual_context_indices"],
                    context_validity=enc["fused_token_validity"],
                    masked_validity=enc["visual_target_validity"],
                    visible_validity=enc["visual_context_validity"],
                    visible_context_tokens=enc["visual_tokens"],
                    visible_context_validity=enc["visual_context_validity"],
                )
            visual_loss = visual_losses["visual_pred_loss"]
        else:
            visual_loss = action_pred.new_zeros(())
            visual_losses = {
                "visual_pred_loss": visual_loss,
                "visual_masked_loss": visual_loss,
                "visual_visible_near_loss": visual_loss,
            }

        smooth_loss = self._segment_temporal_smooth_loss(
            action_pred,
            target_action,
            valid_mask=action_mask,
            action_segment_ids=action_segment_ids if is_packed else None,
        )
        latent_balance_losses = self._latent_balance_losses(enc["fused_tokens"])
        latent_balance_loss = latent_balance_losses["latent_balance_loss"]

        total = (
            float(weights.get("action_rec", 1.0)) * action_rec_loss
            + float(weights.get("visual_pred", 1.0)) * visual_loss
            + float(weights.get("smooth", 0.0)) * smooth_loss
            + float(weights.get("latent_balance", 0.0)) * latent_balance_loss
        )
        return {
            "loss": total,
            "action_rec_loss": action_rec_loss.detach(),
            "action_masked_rec_loss": action_rec_loss.detach(),
            "visual_pred_loss": visual_loss.detach(),
            "visual_masked_loss": visual_losses["visual_masked_loss"].detach(),
            "visual_visible_near_loss": visual_losses["visual_visible_near_loss"].detach(),
            "smooth_loss": smooth_loss.detach(),
            "latent_balance_loss": latent_balance_loss.detach(),
            "latent_token_diversity_loss": latent_balance_losses["latent_token_diversity_loss"].detach(),
            "source_gate_balance_loss": latent_balance_losses["source_gate_balance_loss"].detach(),
            "source_gate_visual_mean": latent_balance_losses["source_gate_visual_mean"].detach(),
            "source_gate_action_mean": latent_balance_losses["source_gate_action_mean"].detach(),
            "fused_token_norm": enc["fused_tokens"].detach().float().norm(dim=-1).mean(),
            "decoder_latent_noise_std": decoder_noise_stats["decoder_latent_noise_std"].detach(),
            "decoder_latent_noise_ratio": decoder_noise_stats["decoder_latent_noise_ratio"].detach(),
        }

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
        self._validate_stage2_windows(actor, target)
        weights = _cfg(loss_weights)
        intent_tokens, intent_mask = self._stage2_intent_condition(
            intent,
            task_ids,
            batch_size=target.action.shape[0],
            device=target.action.device,
            dtype=target.action.dtype,
        )
        if self.action_generation_space == "normalized_action":
            # target.action is the normalized absolute D324 action.  It preserves
            # the original action-space semantics without the Stage-1 action encoder.
            z_target = target.action
            target_validity = None
            flow_mask = expand_valid_mask(target.valid_mask, z_target.shape[-1])
        else:
            if target.fused_tokens is not None:
                target_enc = {
                    "fused_tokens": target.fused_tokens,
                    "fused_token_validity": target.fused_token_validity,
                }
            else:
                if target.visual_features is None:
                    raise ValueError("TargetFutureBatch 需要 visual_features 或离线 fused_tokens 来构造 z_target。")
                target_enc = self.encode_target_visual_action(
                    target.visual_features,
                    target.action,
                    valid_mask=target.valid_mask,
                    vision_attention_mask=target.vision_attention_mask,
                    camera_valid_mask=target.camera_valid_mask,
                    apply_visual_mask=False,
                )
            z_target = target_enc["fused_tokens"]
            target_validity = target_enc["fused_token_validity"]
            flow_mask = None
        if z_target.shape[1] != self.policy_tokens:
            raise ValueError(
                "Stage-2 target token 数与 DiT policy_tokens 不一致："
                f"target={z_target.shape[1]}, policy_tokens={self.policy_tokens}。"
                "请检查 pred_horizon、t_patch、动作分组数和 policy_tokens:auto。"
            )
        if z_target.shape[-1] != self.generation_dim:
            raise ValueError(
                "Stage-2 target dimension does not match the configured generation space: "
                f"target_dim={z_target.shape[-1]}, generation_dim={self.generation_dim}, "
                f"predict_space={self.action_generation_space}"
            )
        z_target = self.normalize_generation_latent(z_target)
        actor_tokens, actor_mask = self.encode_actor_condition_with_mask(actor)
        current_proprio = self._dit_proprio(actor.proprio)
        proprio_mask = self._dit_proprio_mask(actor.valid_mask, actor.proprio)
        bsz = z_target.shape[0]
        dtype = z_target.dtype
        device = z_target.device
        z0 = torch.randn_like(z_target) * self.x0_sigma
        if t_sampling == "logit_normal":
            sample = torch.randn(bsz, device=device, dtype=dtype) * float(t_logit_std) + float(t_logit_mean)
            t = torch.sigmoid(sample).clamp(1e-5, 1.0 - 1e-5)
        else:
            t = torch.rand(bsz, device=device, dtype=dtype)
        t = self._shift_flow_time(t)
        rtc_enabled = bool(self.rtc_training_cfg.get("enabled", False)) and self.rtc_supported
        rtc_token_mask = None
        rtc_action_mask = None
        rtc_delay_mean = z_target.new_zeros(())
        rtc_full_prefix_mean = z_target.new_zeros(())
        rtc_prefix_token_fraction = z_target.new_zeros(())
        rtc_action_postfix_fraction = z_target.new_ones(())
        if rtc_enabled:
            delay_cfg = _cfg(self.rtc_training_cfg.get("delay_distribution"))
            min_delay = max(0, int(delay_cfg.get("min_policy_steps", 0)))
            max_delay = min(12, max(min_delay, int(delay_cfg.get("max_policy_steps", 12))))
            # Sample delay independently per example.  A shared batch delay
            # would train only one prefix length per optimizer step and does
            # not represent the runtime latency distribution.
            delay = torch.randint(min_delay, max_delay + 1, (bsz,), device=device) if max_delay else torch.zeros(bsz, device=device, dtype=torch.long)
            t_patch = max(1, int(getattr(self.action_encoder, "t_patch", 1)))
            token_times = self.latent_dit_policy.action_time_ids.to(device=device)
            full_prefix, rtc_token_mask, rtc_action_mask = build_rtc_prefix_plan(
                delay,
                action_horizon=target.action.shape[1],
                t_patch=t_patch,
                token_time_ids=token_times,
            )
            rtc_delay_mean = delay.float().mean()
            rtc_full_prefix_mean = full_prefix.float().mean()
            rtc_prefix_token_fraction = rtc_token_mask.float().mean()
            rtc_action_postfix_fraction = rtc_action_mask.float().mean()
            rtc_prefix_latent = self.encode_rtc_prefix_latent(
                target.action,
                delay,
                valid_mask=expand_valid_mask(target.valid_mask, target.action.shape[-1]),
            )
            rtc_prefix_latent = self.normalize_generation_latent(rtc_prefix_latent)
            t_tokens = t.view(bsz, 1).expand(bsz, self.policy_tokens).clone()
            prefix_flow_time = float(self.rtc_training_cfg.get("prefix_flow_time", 1.0))
            if not 0.0 <= prefix_flow_time <= 1.0:
                raise ValueError("training.rtc.prefix_flow_time must be in [0, 1]")
            clean_t = torch.full_like(t_tokens, prefix_flow_time)
            t_tokens = torch.where(rtc_token_mask[:, :, 0], clean_t, t_tokens)
            t_view = t.view(bsz, 1, 1)
            zt = t_view * z_target + (1.0 - t_view) * z0
            zt = torch.where(rtc_token_mask, rtc_prefix_latent.to(dtype=zt.dtype), zt)
            flow_mask = (~rtc_token_mask).to(dtype=z_target.dtype)
        else:
            t_tokens = t
            t_view = t.view(bsz, 1, 1)
            zt = t_view * z_target + (1.0 - t_view) * z0
        velocity_target = z_target - z0
        policy_output = self._forward_latent_dit(
            zt,
            current_proprio,
            t_tokens,
            intent_tokens,
            actor_tokens,
            actor_mask,
            proprio_mask,
            intent_mask,
        )
        full_prediction, repa_prediction = self._split_repa_output(policy_output)
        velocity_pred, z1_pred = self._flow_policy_output(full_prediction, zt, t)
        repa_loss = (
            masked_mse(repa_prediction.float(), z_target.float(), flow_mask)
            if repa_prediction is not None
            else z_target.new_zeros(())
        )
        if self.flow_prediction == "x":
            flow_loss = masked_mse(z1_pred.float(), z_target.float(), flow_mask)
            metric_target_float = z_target.float()
            metric_pred_float = z1_pred.float()
        else:
            flow_loss = masked_mse(velocity_pred.float(), velocity_target.float(), flow_mask)
            metric_target_float = velocity_target.float()
            metric_pred_float = velocity_pred.float()
        with torch.no_grad():
            flow_target_mse = masked_mse(
                metric_target_float,
                torch.zeros_like(metric_target_float),
                flow_mask,
            )
            flow_pred_mse = masked_mse(
                metric_pred_float,
                torch.zeros_like(metric_pred_float),
                flow_mask,
            )
            flow_rel_loss = flow_loss.detach().float() / flow_target_mse.clamp_min(1e-8)
            cosine_target = metric_target_float
            cosine_pred = metric_pred_float
            if flow_mask is not None:
                cosine_mask = flow_mask.to(device=metric_target_float.device, dtype=metric_target_float.dtype)
                cosine_target = cosine_target * cosine_mask
                cosine_pred = cosine_pred * cosine_mask
            flow_cosine = F.cosine_similarity(
                cosine_pred.flatten(1),
                cosine_target.flatten(1),
                dim=-1,
            ).mean()
            z_target_float = z_target.float()
            z0_float = z0.float()
            z_target_norm = z_target_float.norm(dim=-1).mean()
            z_target_std = z_target_float.std()
            z0_std = z0_float.std()

        if self.action_generation_space == "normalized_action":
            decoded = z1_pred
            decode_target = target.action
            decode_mask = expand_valid_mask(target.valid_mask, target.action.shape[-1])
        else:
            decoded = self.action_decoder(
                self.denormalize_generation_latent(z1_pred),
                horizon=target.action.shape[1],
                context_validity=target_validity,
            )
            decode_target = self.action_decoder.select_target(target.action)
            full_decode_mask = expand_valid_mask(
                target.valid_mask, target.action.shape[-1]
            )
            decode_mask = (
                None
                if full_decode_mask is None
                else self.action_decoder.select_target(full_decode_mask)
            )
        if rtc_action_mask is not None:
            decode_mask = decode_mask * rtc_action_mask.to(dtype=decode_mask.dtype)
        decode_loss = masked_mse(decoded, decode_target, decode_mask)
        # Keep auxiliary temporal supervision on the same postfix-only scope
        # during RTC; for non-RTC decode_mask is simply the original validity mask.
        smooth_mask = decode_mask
        smooth_loss = temporal_smooth_loss(
            decoded,
            decode_target,
            valid_mask=smooth_mask,
        )
        wrist_pos_weight = float(weights.get("wrist_pos", 0.0))
        wrist_z_weight = float(weights.get("wrist_z", 0.0))
        wrist_rot_weight = float(weights.get("wrist_rot", 0.0))
        wrist_smooth_weight = float(weights.get("wrist_smooth", 0.0))
        wrist_losses = _stage2_decoded_wrist_losses(
            decoded,
            decode_target,
            decode_mask,
            require_wrist=any(
                weight > 0.0
                for weight in (wrist_pos_weight, wrist_z_weight, wrist_rot_weight, wrist_smooth_weight)
            ),
        )
        wrist_pos_weighted_loss = wrist_pos_weight * wrist_losses["wrist_pos_loss"]
        wrist_z_weighted_loss = wrist_z_weight * wrist_losses["wrist_z_loss"]
        wrist_rot_weighted_loss = wrist_rot_weight * wrist_losses["wrist_rot_loss"]
        wrist_smooth_weighted_loss = wrist_smooth_weight * wrist_losses["wrist_smooth_loss"]
        sample_decode_weight = float(weights.get("sample_decode", 0.0))
        if sample_decode_weight > 0.0:
            sample_z0 = torch.randn_like(z_target) * self.x0_sigma
            sample_t = torch.zeros(bsz, device=device, dtype=dtype)
            sample_output = self._forward_latent_dit(
                sample_z0,
                current_proprio,
                sample_t,
                intent_tokens,
                actor_tokens,
                actor_mask,
                proprio_mask,
                intent_mask,
            )
            sample_full_prediction, _ = self._split_repa_output(sample_output)
            _, sample_z1 = self._flow_policy_output(sample_full_prediction, sample_z0, sample_t)
            if self.action_generation_space == "normalized_action":
                sample_decoded = sample_z1
            else:
                sample_decoded = self.action_decoder(
                    self.denormalize_generation_latent(sample_z1),
                    horizon=target.action.shape[1],
                    context_validity=target_validity,
                )
            sample_decode_loss = masked_mse(
                sample_decoded, decode_target, decode_mask
            )
        else:
            sample_decode_loss = decoded.new_zeros(())

        total = (
            float(weights.get("flow", 1.0)) * flow_loss
            + float(weights.get("repa", 0.5)) * repa_loss
            + float(weights.get("decode", 0.0)) * decode_loss
            + sample_decode_weight * sample_decode_loss
            + float(weights.get("smooth", 0.0)) * smooth_loss
            + wrist_pos_weighted_loss
            + wrist_z_weighted_loss
            + wrist_rot_weighted_loss
            + wrist_smooth_weighted_loss
        )
        return {
            "loss": total,
            "flow_loss": flow_loss.detach(),
            "repa_loss": repa_loss.detach(),
            "flow_target_mse": flow_target_mse.detach(),
            "flow_pred_mse": flow_pred_mse.detach(),
            "flow_rel_loss": flow_rel_loss.detach(),
            "flow_cosine": flow_cosine.detach(),
            "z_target_norm": z_target_norm.detach(),
            "z_target_std": z_target_std.detach(),
            "z0_std": z0_std.detach(),
            "rtc_delay_mean": rtc_delay_mean.detach(),
            "rtc_full_prefix_mean": rtc_full_prefix_mean.detach(),
            "rtc_prefix_token_fraction": rtc_prefix_token_fraction.detach(),
            "rtc_action_postfix_fraction": rtc_action_postfix_fraction.detach(),
            "decode_loss": decode_loss.detach(),
            "sample_decode_loss": sample_decode_loss.detach(),
            "smooth_loss": smooth_loss.detach(),
            "wrist_pos_loss": wrist_losses["wrist_pos_loss"].detach(),
            "wrist_z_loss": wrist_losses["wrist_z_loss"].detach(),
            "wrist_rot_loss": wrist_losses["wrist_rot_loss"].detach(),
            "wrist_smooth_loss": wrist_losses["wrist_smooth_loss"].detach(),
            "wrist_pos_weighted_loss": wrist_pos_weighted_loss.detach(),
            "wrist_z_weighted_loss": wrist_z_weighted_loss.detach(),
            "wrist_rot_weighted_loss": wrist_rot_weighted_loss.detach(),
            "wrist_smooth_weighted_loss": wrist_smooth_weighted_loss.detach(),
        }

    @torch.no_grad()
    def predict_action(
        self,
        intent: IntentDemoBatch,
        actor: ActorContextBatch,
        *,
        task_ids: Optional[Sequence[object]] = None,
        num_steps: Optional[int] = None,
    ) -> torch.Tensor:
        self._validate_actor_context(actor)
        intent_tokens, intent_mask = self._stage2_intent_condition(
            intent,
            task_ids,
            batch_size=actor.proprio.shape[0],
            device=actor.proprio.device,
            dtype=actor.proprio.dtype,
        )
        actor_tokens, actor_mask = self.encode_actor_condition_with_mask(actor)
        current_proprio = self._dit_proprio(actor.proprio)
        proprio_mask = self._dit_proprio_mask(actor.valid_mask, actor.proprio)
        generation_validity = self.generation_context_validity(actor)
        bsz = intent_tokens.shape[0]
        num_steps = int(num_steps or self.num_inference_steps)
        z = torch.randn(
            bsz,
            self.policy_tokens,
            self.generation_dim,
            device=intent_tokens.device,
            dtype=intent_tokens.dtype,
        ) * self.x0_sigma
        time_grid = self._flow_sampling_time_grid(
            num_steps,
            device=intent_tokens.device,
            dtype=intent_tokens.dtype,
        )
        for step in range(num_steps):
            t = time_grid[step].expand(bsz)
            dt = time_grid[step + 1] - time_grid[step]
            policy_output = self._forward_latent_dit(
                z,
                current_proprio,
                t,
                intent_tokens,
                actor_tokens,
                actor_mask,
                proprio_mask,
                intent_mask,
            )
            guided_prediction = self._apply_repa_guidance(policy_output, t)
            v, _ = self._flow_policy_output(guided_prediction, z, t)
            z = z + v * dt
        if self.action_generation_space == "normalized_action":
            return z
        return self.action_decoder(
            self.denormalize_generation_latent(z),
            horizon=self.pred_horizon,
            context_validity=generation_validity,
        )

    def setup_stage1_training(self) -> None:
        self._stage1_keep_stage2_eval = True
        self._stage2_keep_stage1_eval = False
        for param in self.parameters():
            param.requires_grad = True
        for module in self._stage1_stage2_only_modules():
            for param in module.parameters():
                param.requires_grad = False
            module.eval()

    def _stage1_stage2_only_modules(self) -> tuple[nn.Module, ...]:
        """Return modules kept for Stage-2/checkpoint compatibility but unused in Stage-1."""
        modules: list[nn.Module] = [
            self.latent_dit_policy,
            self.actor_condition_encoder,
            self.intent_qformer,
            self.actor_qformer,
        ]
        if self.target_encoder_enabled:
            modules.extend([self.target_action_encoder, self.target_action_to_model,
                            self.target_visual_action_fusion, self.target_latent_projection])
        if self.task_id_prompt is not None:
            modules.append(self.task_id_prompt)
        return tuple(modules)

    def move_stage1_to_device(
        self,
        device: torch.device | str,
        *,
        offload_device: torch.device | str = "cpu",
    ) -> "DexterousMappingV2Runner":
        """Place Stage-1 modules on ``device`` without ever moving Stage-2-only modules there."""
        device = torch.device(device)
        offload_device = torch.device(offload_device)
        stage2_only_ids = {id(module) for module in self._stage1_stage2_only_modules()}

        # The runner currently owns all state through child modules. Keep direct
        # state handling here so future root-level parameters/buffers are not
        # silently left on the construction device.
        for parameter in self._parameters.values():
            if parameter is None:
                continue
            parameter.data = parameter.data.to(device)
            if parameter.grad is not None:
                parameter.grad.data = parameter.grad.data.to(device)
        for name, buffer in self._buffers.items():
            if buffer is not None:
                self._buffers[name] = buffer.to(device)

        for _, module in self.named_children():
            target = offload_device if id(module) in stage2_only_ids else device
            module.to(target)
        for module in self._stage1_stage2_only_modules():
            module.eval()
        return self

    def _keep_stage1_stage2_only_eval(self) -> None:
        if not self._stage1_keep_stage2_eval:
            return
        for module in self._stage1_stage2_only_modules():
            module.eval()

    def _set_action_decoder_stage2_trainable(
        self,
        *,
        train_last_layers: bool,
        last_n_layers: int = 1,
    ) -> None:
        for param in self.action_decoder.parameters():
            param.requires_grad = False
        if not train_last_layers:
            return

        layers = getattr(getattr(self.action_decoder, "decoder", None), "layers", None)
        if layers is not None and len(layers) > 0:
            train_count = min(max(1, int(last_n_layers)), len(layers))
            for layer in list(layers)[-train_count:]:
                for param in layer.parameters():
                    param.requires_grad = True

        # 输出头需要跟随最后的 decoder block 微调；query/time embedding 保持 Stage-1 语义。
        for module_name in ("norm", "pred"):
            module = getattr(self.action_decoder, module_name, None)
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad = True

    def _stage2_frozen_stage1_modules(self) -> tuple[nn.Module, ...]:
        optional_modules = [
            self.vision_projector,
            self.action_encoder,
            self.action_to_model,
            self.visual_action_fusion,
            self.visual_feature_decoder,
            self.visual_camera_embed,
            self.global_alignment,
            self.vam_head,
        ]
        if self.target_encoder_enabled:
            optional_modules.extend([self.target_action_encoder, self.target_action_to_model,
                                     self.target_visual_action_fusion, self.target_latent_projection])
        if self.actor_conditioning_mode == "direct_proprio_current_image":
            # 直连路线完全绕过旧 actor encoder / actor Q-Former。
            optional_modules.extend([self.actor_condition_encoder, self.actor_qformer])
        if self.intent_conditioning_mode == "task_id":
            # Task-ID ablation bypasses the demonstration Q-Former completely.
            optional_modules.append(self.intent_qformer)
        modules: list[nn.Module] = [module for module in optional_modules if module is not None]
        if self.vjepa_video_encoder is not None:
            modules.append(self.vjepa_video_encoder)
        return tuple(modules)

    def _keep_stage2_frozen_stage1_eval(self) -> None:
        if not self._stage2_keep_stage1_eval:
            return
        for module in self._stage2_frozen_stage1_modules():
            module.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self._keep_stage1_stage2_only_eval()
            self._keep_stage2_frozen_stage1_eval()
        return self

    def setup_stage2_training(
        self,
        *,
        freeze_stage1: bool = True,
        train_decoder_last_layers: bool = False,
        decoder_train_last_n_layers: int = 1,
    ) -> None:
        self._stage1_keep_stage2_eval = False
        self._stage2_keep_stage1_eval = bool(freeze_stage1)
        if freeze_stage1:
            for module in self._stage2_frozen_stage1_modules():
                for param in module.parameters():
                    param.requires_grad = False
                module.eval()
        for param in self.latent_dit_policy.parameters():
            param.requires_grad = True
        train_encoded_actor = self.actor_conditioning_mode == "encoded_actor"
        for param in self.actor_condition_encoder.parameters():
            param.requires_grad = train_encoded_actor
        train_demo_intent = self.intent_conditioning_mode == "demo"
        for param in self.intent_qformer.parameters():
            param.requires_grad = train_demo_intent
        if self.task_id_prompt is not None:
            for param in self.task_id_prompt.parameters():
                param.requires_grad = True
        for param in self.actor_qformer.parameters():
            param.requires_grad = train_encoded_actor
        self._set_action_decoder_stage2_trainable(
            train_last_layers=bool(train_decoder_last_layers),
            last_n_layers=decoder_train_last_n_layers,
        )
        self._keep_stage2_frozen_stage1_eval()
