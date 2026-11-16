"""Local V-JEPA2.1 video feature wrapper for v2 Stage-1."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrozenVJEPA2VideoEncoder(nn.Module):
    """Load a local V-JEPA2.1 backbone and expose dense video features."""

    def __init__(
        self,
        *,
        repo_path: str | Path,
        weights_path: str | Path,
        checkpoint_key: str = "ema_encoder",
        image_size: int = 384,
        patch_size: int = 16,
        tubelet_size: int = 2,
        max_frames_per_forward: Optional[int] = 16,
        frames_per_forward_stride: Optional[int] = None,
        freeze_backbone: bool = True,
        backbone: str = "vit_large",
        use_activation_checkpointing: bool = False,
        fixed_shape_two_frame: bool = False,
        strict_load: bool = True,
        layer_aggregation: Optional[Mapping] = None,
    ):
        super().__init__()
        self.repo_path = Path(repo_path).expanduser()
        self.weights_path = Path(weights_path).expanduser()
        self.checkpoint_key = str(checkpoint_key)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.tubelet_size = int(tubelet_size)
        self.max_frames_per_forward = int(max_frames_per_forward or 0)
        self.frames_per_forward_stride = int(frames_per_forward_stride or 0)
        self.freeze_backbone = bool(freeze_backbone)
        self.fixed_shape_two_frame = bool(fixed_shape_two_frame)
        layer_aggregation = dict(layer_aggregation or {})
        self.layer_aggregation_enabled = bool(layer_aggregation.get("enabled", False))
        self.layer_aggregation_last_k = int(layer_aggregation.get("last_k", 1))
        self.layer_aggregation_mode = str(layer_aggregation.get("mode", "sum")).lower()
        self.layer_aggregation_normalize_each_layer = bool(layer_aggregation.get("normalize_each_layer", True))
        self.layer_aggregation_scale = str(layer_aggregation.get("scale", "mean")).lower()
        if self.layer_aggregation_last_k <= 0:
            raise ValueError("visual_encoder.layer_aggregation.last_k must be > 0")
        if self.layer_aggregation_mode != "sum":
            raise ValueError("visual_encoder.layer_aggregation.mode currently only supports 'sum'")
        if self.layer_aggregation_scale not in {"mean", "sqrt_k"}:
            raise ValueError("visual_encoder.layer_aggregation.scale must be 'mean' or 'sqrt_k'")

        if not self.repo_path.exists():
            raise FileNotFoundError(f"V-JEPA2 repo_path does not exist: {self.repo_path}")
        if not self.weights_path.exists():
            raise FileNotFoundError(f"V-JEPA2 weights_path does not exist: {self.weights_path}")
        if str(self.repo_path) not in sys.path:
            sys.path.insert(0, str(self.repo_path))

        try:
            from src.hub import backbones
        except Exception as exc:  # pragma: no cover - depends on local V-JEPA env
            raise ImportError(
                "Failed to import the local V-JEPA2.1 repo. Install its minimal requirements "
                "(for example einops/beartype) or check visual_encoder.repo_path."
            ) from exc

        factories = {
            "vit_base": "vjepa2_1_vit_base_384",
            "vit_large": "vjepa2_1_vit_large_384",
        }
        if backbone not in factories:
            raise ValueError(f"Unsupported V-JEPA2.1 backbone: {backbone!r}")
        encoder, predictor = getattr(backbones, factories[backbone])(pretrained=False)
        del predictor
        encoder.use_activation_checkpointing = bool(use_activation_checkpointing)
        checkpoint = torch.load(self.weights_path, map_location="cpu")
        if self.checkpoint_key not in checkpoint:
            raise KeyError(
                f"Checkpoint {self.weights_path} has no key {self.checkpoint_key!r}; "
                f"available keys: {sorted(checkpoint.keys())}"
            )
        state_dict = backbones._clean_backbone_key(dict(checkpoint[self.checkpoint_key]))
        encoder.load_state_dict(state_dict, strict=bool(strict_load))

        self.encoder = encoder
        self.output_dim = int(getattr(encoder, "embed_dim", 1024))
        if self.layer_aggregation_enabled:
            blocks = getattr(self.encoder, "blocks", None)
            if blocks is None:
                raise ValueError("V-JEPA layer aggregation requires encoder.blocks")
            if self.layer_aggregation_last_k > len(blocks):
                raise ValueError(
                    "visual_encoder.layer_aggregation.last_k exceeds encoder depth: "
                    f"last_k={self.layer_aggregation_last_k}, depth={len(blocks)}"
                )
        if self.freeze_backbone:
            for param in self.encoder.parameters():
                param.requires_grad = False
            self.encoder.eval()

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)
        self.register_buffer("image_mean", mean.view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", std.view(1, 1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.encoder.eval()
        return self

    def _resize_center_crop(self, video: torch.Tensor) -> torch.Tensor:
        bsz, t_steps, channels, height, width = video.shape
        frames = video.reshape(bsz * t_steps, channels, height, width)
        if height != self.image_size or width != self.image_size:
            if height == width:
                frames = F.interpolate(
                    frames,
                    size=(self.image_size, self.image_size),
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                if height < width:
                    new_height = self.image_size
                    new_width = int(round(width * self.image_size / height))
                else:
                    new_width = self.image_size
                    new_height = int(round(height * self.image_size / width))
                frames = F.interpolate(
                    frames,
                    size=(new_height, new_width),
                    mode="bilinear",
                    align_corners=False,
                )
                top = max((new_height - self.image_size) // 2, 0)
                left = max((new_width - self.image_size) // 2, 0)
                frames = frames[:, :, top : top + self.image_size, left : left + self.image_size]
        return frames.reshape(bsz, t_steps, channels, self.image_size, self.image_size)

    def _preprocess(
        self,
        video: torch.Tensor,
        frame_validity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if video.dim() != 5:
            raise ValueError(f"V-JEPA2 expects raw video [B,T,C,H,W], got {tuple(video.shape)}")
        if video.shape[2] != 3:
            raise ValueError(f"V-JEPA2 expects RGB channel dimension at index 2, got {tuple(video.shape)}")

        x = video.float()
        if video.dtype == torch.uint8 or x.detach().amax() > 2.0:
            x = x / 255.0
        x = self._resize_center_crop(x)
        x = (x - self.image_mean.to(dtype=x.dtype)) / self.image_std.to(dtype=x.dtype)
        if frame_validity is not None:
            valid = frame_validity.to(device=x.device).bool()
            if valid.shape != x.shape[:2]:
                raise ValueError(f"frame_validity must be {tuple(x.shape[:2])}, got {tuple(valid.shape)}")
            x = x * valid[:, :, None, None, None].to(x.dtype)

        if x.shape[1] < self.tubelet_size:
            x = torch.cat([x, x[:, -1:].expand(-1, self.tubelet_size - x.shape[1], -1, -1, -1)], dim=1)
        elif x.shape[1] % self.tubelet_size != 0:
            x = torch.cat([x, x[:, -1:]], dim=1)
        return x

    def _encode_preprocessed(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        grad_enabled = torch.is_grad_enabled() and not self.freeze_backbone
        with torch.set_grad_enabled(grad_enabled):
            tokens = self._encode_tokens(x)
        spatial_tokens = (self.image_size // self.patch_size) ** 2
        if tokens.shape[1] % spatial_tokens != 0:
            raise RuntimeError(
                f"V-JEPA output token count {tokens.shape[1]} is not divisible by "
                f"spatial patch count {spatial_tokens}"
            )
        temporal_tokens = tokens.shape[1] // spatial_tokens
        return tokens.reshape(tokens.shape[0], temporal_tokens, spatial_tokens, tokens.shape[-1])

    def _layer_normalizer(self, layer_idx: int) -> Optional[nn.Module]:
        norms_block = getattr(self.encoder, "norms_block", None)
        hierarchical_layers = list(getattr(self.encoder, "hierarchical_layers", []) or [])
        if norms_block is not None and hierarchical_layers and layer_idx in hierarchical_layers:
            return norms_block[hierarchical_layers.index(layer_idx)]
        norm = getattr(self.encoder, "norm", None)
        if norm is not None:
            return norm
        if norms_block is not None and len(norms_block) > 0:
            return norms_block[-1]
        return None

    def _normalize_layer_tokens(self, tokens: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if not self.layer_aggregation_normalize_each_layer:
            return tokens
        normalizer = self._layer_normalizer(layer_idx)
        if normalizer is None:
            return F.layer_norm(tokens, (tokens.shape[-1],))
        return normalizer(tokens)

    def _encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if not self.layer_aggregation_enabled:
            return self.encoder(x)

        blocks = list(getattr(self.encoder, "blocks"))
        depth = len(blocks)
        start = depth - self.layer_aggregation_last_k
        captured: dict[int, torch.Tensor] = {}
        hooks = []

        def make_hook(layer_idx: int):
            def hook(_module, _inputs, output):
                tokens = output[0] if isinstance(output, (tuple, list)) else output
                captured[layer_idx] = tokens

            return hook

        for layer_idx in range(start, depth):
            hooks.append(blocks[layer_idx].register_forward_hook(make_hook(layer_idx)))
        try:
            _ = self.encoder(x)
        finally:
            for handle in hooks:
                handle.remove()

        missing = [layer_idx for layer_idx in range(start, depth) if layer_idx not in captured]
        if missing:
            raise RuntimeError(f"V-JEPA layer aggregation failed to capture layers: {missing}")

        merged: Optional[torch.Tensor] = None
        for layer_idx in range(start, depth):
            tokens = self._normalize_layer_tokens(captured[layer_idx], layer_idx)
            merged = tokens if merged is None else merged + tokens
        if merged is None:
            raise RuntimeError("V-JEPA layer aggregation produced no tokens")
        if self.layer_aggregation_scale == "mean":
            merged = merged / float(self.layer_aggregation_last_k)
        elif self.layer_aggregation_scale == "sqrt_k":
            merged = merged / float(self.layer_aggregation_last_k) ** 0.5
        return merged

    def _aligned_frame_count(self, value: int) -> int:
        value = int(value)
        if value <= 0:
            return 0
        return max(self.tubelet_size, value - (value % self.tubelet_size))

    def _chunk_starts(self, total_frames: int, chunk_frames: int, stride_frames: int) -> list[int]:
        if total_frames <= chunk_frames:
            return [0]
        if stride_frames >= chunk_frames:
            return list(range(0, total_frames, chunk_frames))
        starts = list(range(0, total_frames - chunk_frames + 1, stride_frames))
        tail_start = total_frames - chunk_frames
        if starts[-1] != tail_start:
            starts.append(tail_start)
        return starts

    def _encode_preprocessed_in_chunks(self, x: torch.Tensor, chunk_frames: int, stride_frames: int) -> torch.Tensor:
        chunk_frames = self._aligned_frame_count(chunk_frames)
        stride_frames = self._aligned_frame_count(stride_frames) or chunk_frames
        if chunk_frames <= 0 or x.shape[1] <= chunk_frames:
            return self._encode_preprocessed(x)

        total_temporal_tokens = x.shape[1] // self.tubelet_size
        starts = self._chunk_starts(x.shape[1], chunk_frames, stride_frames)
        accum: Optional[torch.Tensor] = None
        counts = x.new_zeros(total_temporal_tokens)

        for start in starts:
            chunk = x[:, start : start + chunk_frames]
            encoded = self._encode_preprocessed(chunk)
            start_token = start // self.tubelet_size
            end_token = min(start_token + encoded.shape[1], total_temporal_tokens)
            encoded = encoded[:, : end_token - start_token]

            if accum is None:
                accum = encoded.new_zeros(
                    encoded.shape[0],
                    total_temporal_tokens,
                    encoded.shape[2],
                    encoded.shape[3],
                )
            accum[:, start_token:end_token] += encoded
            counts[start_token:end_token] += 1

        if accum is None:
            return self._encode_preprocessed(x)
        counts = counts.clamp_min(1).view(1, total_temporal_tokens, 1, 1)
        return accum / counts

    def forward(
        self,
        video: torch.Tensor,
        *,
        frame_validity: Optional[torch.Tensor] = None,
        camera_validity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.fixed_shape_two_frame and video.dim() == 6 and video.shape[1] == 2:
            return self._forward_fixed_two_frame(video, frame_validity, camera_validity)
        if video.dim() == 6:
            bsz, t_steps, n_camera, channels, height, width = video.shape
            flat_video = video.permute(0, 2, 1, 3, 4, 5).reshape(
                bsz * n_camera,
                t_steps,
                channels,
                height,
                width,
            )
            flat_frame_validity = None
            if frame_validity is not None:
                valid = frame_validity.to(device=video.device).bool()
                if valid.dim() == 2:
                    if valid.shape != (bsz, t_steps):
                        raise ValueError(f"frame_validity must be {(bsz, t_steps)}, got {tuple(valid.shape)}")
                    flat_frame_validity = valid[:, None, :].expand(bsz, n_camera, t_steps).reshape(bsz * n_camera, t_steps)
                elif valid.dim() == 3:
                    if valid.shape == (bsz, t_steps, n_camera):
                        flat_frame_validity = valid.permute(0, 2, 1).reshape(bsz * n_camera, t_steps)
                    elif valid.shape == (bsz, n_camera, t_steps):
                        flat_frame_validity = valid.reshape(bsz * n_camera, t_steps)
                    else:
                        raise ValueError(
                            f"3D frame_validity must be {(bsz, t_steps, n_camera)} or {(bsz, n_camera, t_steps)}, "
                            f"got {tuple(valid.shape)}"
                        )
                else:
                    raise ValueError(f"frame_validity must be 2D or 3D for multi-camera video, got {tuple(valid.shape)}")

            if camera_validity is None:
                flat_camera_validity = torch.ones(bsz * n_camera, device=video.device, dtype=torch.bool)
            else:
                cam_valid = camera_validity.to(device=video.device).bool()
                if cam_valid.shape != (bsz, n_camera):
                    raise ValueError(f"camera_validity must be {(bsz, n_camera)}, got {tuple(cam_valid.shape)}")
                flat_camera_validity = cam_valid.reshape(bsz * n_camera)

            if not flat_camera_validity.any():
                # Degenerate defensive path: encode one dummy stream only to
                # learn output token geometry, then mask everything back out.
                encode_indices = torch.zeros(1, device=video.device, dtype=torch.long)
            else:
                encode_indices = torch.nonzero(flat_camera_validity, as_tuple=False).flatten()

            encoded_valid = self.forward(
                flat_video.index_select(0, encode_indices),
                frame_validity=flat_frame_validity.index_select(0, encode_indices) if flat_frame_validity is not None else None,
            )
            flat_out = encoded_valid.new_zeros(
                bsz * n_camera,
                encoded_valid.shape[1],
                encoded_valid.shape[2],
                encoded_valid.shape[3],
            )
            if flat_camera_validity.any():
                flat_out.index_copy_(0, encode_indices, encoded_valid)
            return flat_out.reshape(bsz, n_camera, encoded_valid.shape[1], encoded_valid.shape[2], encoded_valid.shape[3])

        if frame_validity is not None:
            valid = frame_validity.to(device=video.device).bool()
            if valid.shape != video.shape[:2]:
                raise ValueError(f"frame_validity must be {tuple(video.shape[:2])}, got {tuple(valid.shape)}")
            if not valid.all():
                return self._forward_variable_lengths(video, valid)

        x = self._preprocess(video)
        max_frames = self.max_frames_per_forward
        if max_frames > 0 and x.shape[1] > max_frames:
            return self._encode_preprocessed_in_chunks(
                x,
                chunk_frames=max_frames,
                stride_frames=self.frames_per_forward_stride,
            )
        return self._encode_preprocessed(x)

    def _forward_fixed_two_frame(
        self,
        video: torch.Tensor,
        frame_validity: Optional[torch.Tensor],
        camera_validity: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Keep a static B*camera batch; duplicate a lone real frame on device.

        LayerNorm/attention never mixes video streams, so encoding a masked
        camera cannot change a valid camera's output or parameter gradient.
        This avoids nonzero/unique/tolist and data-dependent Python groups.
        """
        bsz, _, cameras, channels, height, width = video.shape
        flat = video.permute(0, 2, 1, 3, 4, 5).reshape(bsz * cameras, 2, channels, height, width)
        camera_valid = (
            torch.ones(bsz * cameras, device=video.device, dtype=torch.bool)
            if camera_validity is None else camera_validity.to(device=video.device, dtype=torch.bool).reshape(-1)
        )
        if frame_validity is not None:
            valid = frame_validity.to(device=video.device, dtype=torch.bool)
            if valid.ndim == 2 and valid.shape == (bsz, 2):
                valid = valid[:, None, :].expand(bsz, cameras, 2)
            elif valid.ndim == 3 and valid.shape == (bsz, 2, cameras):
                valid = valid.permute(0, 2, 1)
            elif valid.ndim != 3 or valid.shape != (bsz, cameras, 2):
                raise ValueError("Two-frame validity must be [B,2], [B,2,cameras], or [B,cameras,2]")
            valid = valid.reshape(bsz * cameras, 2)
            torch._assert_async((valid.any(dim=1) | ~camera_valid).all(), "Every valid camera needs at least one real frame")
            first = torch.where(valid[:, 0, None, None, None], flat[:, 0], flat[:, 1])
            second = torch.where(valid[:, 1, None, None, None], flat[:, 1], flat[:, 0])
            flat = torch.stack((first, second), dim=1)
        encoded = self._encode_preprocessed(self._preprocess(flat))
        encoded = encoded * camera_valid[:, None, None, None].to(encoded.dtype)
        return encoded.reshape(bsz, cameras, *encoded.shape[1:])

    def _forward_variable_lengths(
        self,
        video: torch.Tensor,
        frame_validity: torch.Tensor,
    ) -> torch.Tensor:
        """Encode only real frames, grouping equal lengths for efficient V-JEPA calls."""
        valid_counts = frame_validity.sum(dim=1)
        if (valid_counts <= 0).any():
            raise ValueError("Every video sample must contain at least one valid frame")

        encoded_samples: list[Optional[torch.Tensor]] = [None] * video.shape[0]
        for count in torch.unique(valid_counts, sorted=True).tolist():
            sample_indices = torch.nonzero(valid_counts == count, as_tuple=False).flatten()
            grouped_video = torch.stack(
                [video[index, frame_validity[index]] for index in sample_indices.tolist()],
                dim=0,
            )
            x = self._preprocess(grouped_video)
            if self.max_frames_per_forward > 0 and x.shape[1] > self.max_frames_per_forward:
                encoded = self._encode_preprocessed_in_chunks(
                    x,
                    chunk_frames=self.max_frames_per_forward,
                    stride_frames=self.frames_per_forward_stride,
                )
            else:
                encoded = self._encode_preprocessed(x)
            for row, sample_index in enumerate(sample_indices.tolist()):
                encoded_samples[sample_index] = encoded[row : row + 1]

        if any(sample is None for sample in encoded_samples):
            raise RuntimeError("V-JEPA variable-length grouping failed to encode every sample")
        typed_samples = [sample for sample in encoded_samples if sample is not None]
        max_tokens = max(sample.shape[1] for sample in typed_samples)
        padded = [
            F.pad(sample, (0, 0, 0, 0, 0, max_tokens - sample.shape[1]))
            for sample in typed_samples
        ]
        return torch.cat(padded, dim=0)
