"""Local official DINOv3 image backbone for two-frame Stage-2 RGB inputs."""
from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn

from models.v2.vjepa2 import FrozenVJEPA2VideoEncoder


def two_frame_validity(video, frame_validity=None, camera_validity=None):
    """Return [B,camera,time] validity shared by the encoder and DiT mask."""
    batch, _, cameras = video.shape[:3]
    cam_valid = torch.ones(batch, cameras, device=video.device, dtype=torch.bool)
    if camera_validity is not None:
        if camera_validity.shape != (batch, cameras):
            raise ValueError("camera_validity must be [B,cameras]")
        cam_valid = camera_validity.to(device=video.device, dtype=torch.bool)
    valid = torch.ones(batch, cameras, 2, device=video.device, dtype=torch.bool)
    if frame_validity is not None:
        valid = frame_validity.to(device=video.device, dtype=torch.bool)
        if valid.shape == (batch, 2):
            valid = valid[:, None, :].expand(batch, cameras, 2)
        elif valid.shape == (batch, 2, cameras):
            valid = valid.permute(0, 2, 1)
        elif valid.shape != (batch, cameras, 2):
            raise ValueError("frame_validity must be [B,2], [B,2,cameras] or [B,cameras,2]")
    torch._assert_async((valid.any(dim=-1) | ~cam_valid).all(), "Each valid camera needs a real frame")
    return valid & cam_valid[..., None]


class DINOv3VideoEncoder(nn.Module):
    """Encode both frames with explicit time identity, retaining spatial tokens.

    CLS/storage tokens stay inside DINO attention, but are excluded from the
    policy condition. No learned temporal projection or spatial pooling is used.
    """

    # Keep RGB range, ImageNet normalization, resize and crop identical to the
    # previous visual condition; only the backbone/temporal aggregation change.
    _resize_center_crop = FrozenVJEPA2VideoEncoder._resize_center_crop
    _preprocess = FrozenVJEPA2VideoEncoder._preprocess

    def __init__(self, *, repo_path, weights_path, image_size=384,
                 patch_size=16, freeze_backbone=False, strict_load=True,
                 temporal_aggregation="concat"):
        super().__init__()
        self.repo_path = Path(repo_path).expanduser().resolve()
        self.weights_path = Path(weights_path).expanduser().resolve()
        if not (self.repo_path / "dinov3/hub/backbones.py").is_file():
            raise FileNotFoundError(f"Official DINOv3 repository missing: {self.repo_path}")
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"DINOv3 weights missing: {self.weights_path}")
        if patch_size != 16 or image_size % patch_size:
            raise ValueError("DINOv3 ViT-B/16 requires patch_size=16 and aligned images")
        if str(self.repo_path) not in sys.path:
            sys.path.insert(0, str(self.repo_path))
        from dinov3.hub.backbones import dinov3_vitb16

        self.encoder = dinov3_vitb16(pretrained=False)
        state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(state, strict=bool(strict_load))
        self.output_dim = int(self.encoder.embed_dim)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.tubelet_size = 2
        self.fixed_shape_two_frame = True
        self.freeze_backbone = bool(freeze_backbone)
        if temporal_aggregation not in {"concat", "valid_frame_mean"}:
            raise ValueError("Unsupported DINOv3 temporal aggregation")
        self.temporal_aggregation = temporal_aggregation
        # Fixed sinusoidal encoding distinguishes old/current frames without
        # adding learned parameters or a separate EMA positional table.
        position = torch.arange(2, dtype=torch.float32)[:, None]
        frequency = torch.exp(-torch.arange(0, self.output_dim, 2).float() * (torch.log(torch.tensor(10000.0)) / self.output_dim))
        temporal = torch.zeros(2, self.output_dim)
        temporal[:, 0::2] = torch.sin(position * frequency)
        temporal[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("temporal_embedding", temporal)
        self.encoder.requires_grad_(not self.freeze_backbone)
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1), persistent=False)
        if self.freeze_backbone:
            self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.encoder.eval()
        return self

    def forward(self, video, *, frame_validity=None, camera_validity=None):
        if video.ndim != 6 or video.shape[1] != 2 or video.shape[3] != 3:
            raise ValueError("DINOv3 Stage-2 expects [B,2,cameras,3,H,W]")
        batch, _, cameras, channels, height, width = video.shape
        valid = two_frame_validity(video, frame_validity, camera_validity)
        flat = video.permute(0, 2, 1, 3, 4, 5).reshape(batch * cameras, 2, channels, height, width)
        images = self._preprocess(flat).flatten(0, 1)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            tokens = self.encoder.forward_features(images)["x_norm_patchtokens"]
        spatial = (self.image_size // self.patch_size) ** 2
        tokens = tokens.reshape(batch, cameras, 2, spatial, self.output_dim)
        if self.temporal_aggregation == "concat":
            tokens = tokens + self.temporal_embedding[None, None, :, None, :].to(tokens.dtype)
            return tokens * valid[..., None, None].to(tokens.dtype)
        weights = valid.to(tokens.dtype)
        dense = (tokens * weights[..., None, None]).sum(dim=2)
        dense = dense / weights.sum(dim=2).clamp_min(1)[..., None, None]
        return dense.unsqueeze(2)
