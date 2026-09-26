"""Core visual-supervised action representation encoder for V3."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

import torch
import torch.nn as nn

from models.v2.vjepa2 import FrozenVJEPA2VideoEncoder

from .action import V3ActionEncoder
from .alignment import V3SigLIPVideoActionAlignment


class DexterousMappingV3Encoder(nn.Module):
    def __init__(self, cfg: Mapping | None = None, *, enable_siglip: bool = True):
        super().__init__()
        cfg = dict(cfg or {})
        self.cfg = cfg
        self.visual_cfg = dict(cfg.get("visual", {}))
        self.feature_source = str(self.visual_cfg.get("feature_source", "raw_video"))
        self.enable_siglip = bool(enable_siglip)
        self.action_student = V3ActionEncoder(cfg.get("action", {}))
        self.alignment = (
            V3SigLIPVideoActionAlignment(cfg.get("alignment", {}))
            if self.enable_siglip
            else None
        )
        self.visual_encoder: FrozenVJEPA2VideoEncoder | None = None
        if self.enable_siglip and self.feature_source == "raw_video":
            self.visual_encoder = FrozenVJEPA2VideoEncoder(
                repo_path=self.visual_cfg["repo_path"],
                weights_path=self.visual_cfg["weights_path"],
                checkpoint_key=self.visual_cfg.get("checkpoint_key", "ema_encoder"),
                image_size=int(self.visual_cfg.get("image_size", 384)),
                patch_size=int(self.visual_cfg.get("patch_size", 16)),
                tubelet_size=int(self.visual_cfg.get("tubelet_size", 2)),
                max_frames_per_forward=self.visual_cfg.get("max_frames_per_forward", 4),
                frames_per_forward_stride=self.visual_cfg.get("frames_per_forward_stride", 0),
                freeze_backbone=True,
                strict_load=bool(self.visual_cfg.get("strict_load", True)),
                layer_aggregation=self.visual_cfg.get("layer_aggregation"),
            )
        elif self.enable_siglip and self.feature_source not in {"precomputed", "dense_cache"}:
            raise ValueError(f"Unsupported V3 visual feature_source: {self.feature_source!r}")

    def encode_action(self, action: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.action_student(action, valid_mask)

    @staticmethod
    def _flatten_dense(features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 5:
            if features.shape[1] != 1:
                raise ValueError(f"V3 only supports one first-person camera, got {features.shape[1]}")
            features = features[:, 0]
        if features.ndim == 4:
            if features.shape[1:3] != (2, 576) or features.shape[-1] != 1024:
                raise ValueError(f"V3 dense V-JEPA features must be [B,2,576,1024], got {tuple(features.shape)}")
            return features.flatten(start_dim=1, end_dim=2)
        if features.ndim == 3 and features.shape[1:] == (1152, 1024):
            return features
        raise ValueError(f"Unsupported V3 dense feature shape: {tuple(features.shape)}")

    def encode_video(
        self,
        video_or_features: torch.Tensor,
        frame_validity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.enable_siglip:
            raise RuntimeError("V3 video encoding is unavailable when the SigLIP objective is disabled")
        if self.feature_source == "raw_video":
            if self.visual_encoder is None:
                raise RuntimeError("raw-video V3 encoder has no V-JEPA backbone")
            video = video_or_features
            if video.ndim == 6:
                if video.shape[2] != 1:
                    raise ValueError("V3 raw video requires exactly one first-person camera")
                video = video[:, :, 0]
            expected_size = int(self.visual_cfg.get("image_size", 384))
            if video.ndim != 5 or video.shape[1:] != (4, 3, expected_size, expected_size):
                raise ValueError(
                    f"V3 raw video must be [B,4,3,{expected_size},{expected_size}], got {tuple(video.shape)}"
                )
            features = self.visual_encoder(video, frame_validity=frame_validity)
        else:
            features = video_or_features
        return self._flatten_dense(features)

    def encode_action_global(self, action: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.alignment is None:
            raise RuntimeError("V3 global action projection is unavailable when SigLIP is disabled")
        encoded = self.action_student(action, valid_mask, return_encoding=True)
        return self.alignment.project_action(encoded.tokens, encoded.timestep_validity)[0]

    def encode_video_global(
        self,
        video_or_features: torch.Tensor,
        frame_validity: Optional[torch.Tensor] = None,
        token_validity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.alignment is None:
            raise RuntimeError("V3 global video projection is unavailable when SigLIP is disabled")
        tokens = self.encode_video(video_or_features, frame_validity)
        return self.alignment.project_video(tokens, token_validity)[0]

    def train(self, mode: bool = True):
        super().train(mode)
        if self.visual_encoder is not None:
            self.visual_encoder.eval()
        return self
