"""v2 视觉 token 投影、池化、mask 和 V-JEPA feature 预测模块。"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_config(value: Optional[Mapping]) -> dict:
    return dict(value or {})


class VisualTokenProjector(nn.Module):
    """把帧/patch 级视觉特征投影到统一模型维度。"""

    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.0):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.proj = nn.Sequential(
            nn.Linear(self.input_dim, self.output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.output_dim, self.output_dim),
        )

    def forward(self, visual_features: torch.Tensor) -> torch.Tensor:
        if visual_features.dim() == 5:
            bsz, n_camera, t_steps, n_patch, feat_dim = visual_features.shape
            flat = visual_features.reshape(bsz, n_camera * t_steps * n_patch, feat_dim)
        elif visual_features.dim() == 4:
            bsz, t_steps, n_patch, feat_dim = visual_features.shape
            flat = visual_features.reshape(bsz, t_steps * n_patch, feat_dim)
        elif visual_features.dim() == 3:
            flat = visual_features
        else:
            raise ValueError(f"Unsupported visual feature shape: {tuple(visual_features.shape)}")
        return self.proj(flat)


class VisualTokenPooler(nn.Module):
    """在 mask 之前对 V-JEPA patch tokens 做轻量空间池化。

    该模块只处理已经抽出的 V-JEPA feature，不碰 raw video。默认把每个时间步的
    patch 网格从 24x24 自适应平均池化到 12x12，从源头降低后续 fusion 和 visual
    decoder 的 token 数。
    """

    def __init__(self, cfg: Mapping):
        super().__init__()
        cfg = _as_config(cfg)
        self.enabled = bool(cfg.get("enabled", False))
        self.spatial_grid = int(cfg.get("spatial_grid", 12))
        self.mode = str(cfg.get("mode", "adaptive_avg"))
        self.temporal_stride = int(cfg.get("temporal_stride", 1))
        if self.spatial_grid <= 0:
            raise ValueError("visual_token_pooling.spatial_grid must be > 0")
        if self.temporal_stride != 1:
            raise ValueError("visual_token_pooling.temporal_stride currently only supports 1")
        if self.mode != "adaptive_avg":
            raise ValueError("visual_token_pooling.mode currently only supports 'adaptive_avg'")

    def _pool_flat_grid(self, visual_features: torch.Tensor, *, has_camera: bool) -> torch.Tensor:
        if has_camera:
            bsz, n_camera, t_steps, n_patch, feat_dim = visual_features.shape
            leading = bsz * n_camera * t_steps
            flat = visual_features.reshape(leading, n_patch, feat_dim)
        else:
            bsz, t_steps, n_patch, feat_dim = visual_features.shape
            leading = bsz * t_steps
            flat = visual_features.reshape(leading, n_patch, feat_dim)

        grid_in = int(n_patch**0.5)
        if grid_in * grid_in != n_patch:
            raise ValueError(
                "visual_token_pooling requires square patch tokens, "
                f"got n_patch={n_patch}"
            )
        if grid_in == self.spatial_grid:
            return visual_features

        x = flat.reshape(leading, grid_in, grid_in, feat_dim).permute(0, 3, 1, 2)
        pooled = F.adaptive_avg_pool2d(x.float(), (self.spatial_grid, self.spatial_grid)).to(dtype=visual_features.dtype)
        pooled = pooled.permute(0, 2, 3, 1).reshape(leading, self.spatial_grid * self.spatial_grid, feat_dim)
        if has_camera:
            return pooled.reshape(bsz, n_camera, t_steps, self.spatial_grid * self.spatial_grid, feat_dim)
        return pooled.reshape(bsz, t_steps, self.spatial_grid * self.spatial_grid, feat_dim)

    def forward(self, visual_features: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return visual_features
        if visual_features.dim() == 5:
            return self._pool_flat_grid(visual_features, has_camera=True)
        if visual_features.dim() == 4:
            return self._pool_flat_grid(visual_features, has_camera=False)
        return visual_features


class VJEPAMaskGenerator(nn.Module):
    """生成 V-JEPA 风格的视觉 context/target mask。"""

    def __init__(
        self,
        patch_mask_ratio: float = 0.75,
        temporal_mask_ratio: float = 0.0,
        max_target_tokens: Optional[int] = None,
    ):
        super().__init__()
        self.patch_mask_ratio = float(patch_mask_ratio)
        self.temporal_mask_ratio = float(temporal_mask_ratio)
        self.max_target_tokens = int(max_target_tokens or 0)

    @staticmethod
    def flatten(visual_features: torch.Tensor) -> torch.Tensor:
        if visual_features.dim() == 5:
            bsz, n_camera, t_steps, n_patch, feat_dim = visual_features.shape
            return visual_features.reshape(bsz, n_camera * t_steps * n_patch, feat_dim)
        if visual_features.dim() == 4:
            bsz, t_steps, n_patch, feat_dim = visual_features.shape
            return visual_features.reshape(bsz, t_steps * n_patch, feat_dim)
        if visual_features.dim() == 3:
            return visual_features
        raise ValueError(f"Unsupported visual feature shape: {tuple(visual_features.shape)}")

    @staticmethod
    def gather(tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        gather_idx = indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
        return torch.gather(tokens, dim=1, index=gather_idx)

    def _mask_count(self, visual_features: torch.Tensor, total_tokens: int) -> int:
        if total_tokens <= 1:
            return 0
        ratio = self._mask_ratio(visual_features)
        count = min(total_tokens - 1, max(1, int(round(total_tokens * ratio))))
        if self.max_target_tokens > 0:
            count = min(count, self.max_target_tokens)
        return count

    def _mask_ratio(self, visual_features: torch.Tensor) -> float:
        if visual_features.dim() in {4, 5}:
            return 1.0 - (1.0 - self.patch_mask_ratio) * (1.0 - self.temporal_mask_ratio)
        return self.patch_mask_ratio

    def _block_biased_scores(self, visual_features: torch.Tensor, total_tokens: int) -> torch.Tensor:
        bsz = visual_features.shape[0]
        device = visual_features.device
        scores = torch.rand(bsz, total_tokens, device=device) * 0.01
        if visual_features.dim() not in {4, 5}:
            span = min(total_tokens, max(1, int(round(total_tokens * self.patch_mask_ratio))))
            starts = torch.randint(0, max(total_tokens - span + 1, 1), (bsz,), device=device)
            positions = torch.arange(total_tokens, device=device).unsqueeze(0)
            in_span = (positions >= starts.unsqueeze(1)) & (positions < (starts + span).unsqueeze(1))
            return scores + in_span.float()

        if visual_features.dim() == 5:
            n_camera = int(visual_features.shape[1])
            t_steps = int(visual_features.shape[2])
            n_patch = int(visual_features.shape[3])
        else:
            n_camera = 1
            t_steps = int(visual_features.shape[1])
            n_patch = int(visual_features.shape[2])
        patch_span = min(n_patch, max(1, int(round(n_patch * self.patch_mask_ratio))))
        temporal_span = (
            min(t_steps, max(1, int(round(t_steps * self.temporal_mask_ratio))))
            if self.temporal_mask_ratio > 0
            else t_steps
        )
        t_starts = torch.randint(0, max(t_steps - temporal_span + 1, 1), (bsz,), device=device)
        p_starts = torch.randint(0, max(n_patch - patch_span + 1, 1), (bsz,), device=device)
        t_pos = torch.arange(t_steps, device=device).unsqueeze(0)
        p_pos = torch.arange(n_patch, device=device).unsqueeze(0)
        in_t = (t_pos >= t_starts.unsqueeze(1)) & (t_pos < (t_starts + temporal_span).unsqueeze(1))
        in_p = (p_pos >= p_starts.unsqueeze(1)) & (p_pos < (p_starts + patch_span).unsqueeze(1))
        temporal_scores = in_t.float().repeat_interleave(n_patch, dim=1)
        patch_scores = in_p.float().repeat(1, t_steps)
        camera_repeat = max(n_camera, 1)
        return scores + (temporal_scores + patch_scores).repeat(1, camera_repeat)

    def forward(
        self,
        visual_features: torch.Tensor,
        token_validity: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        flat = self.flatten(visual_features)
        bsz, total_tokens, _ = flat.shape
        device = flat.device
        valid = None
        if token_validity is not None:
            valid = token_validity.to(device=device).bool()
            if valid.shape != (bsz, total_tokens):
                raise ValueError(
                    f"token_validity must be {(bsz, total_tokens)}, got {tuple(valid.shape)}"
                )
            min_valid = int(valid.sum(dim=1).min().item()) if valid.numel() > 0 else 0
            mask_ratio = self._mask_ratio(visual_features)
            target_count = 0 if min_valid <= 1 else min(
                min_valid - 1,
                max(1, int(round(min_valid * mask_ratio))),
            )
            if self.max_target_tokens > 0:
                target_count = min(target_count, self.max_target_tokens)
        else:
            target_count = self._mask_count(visual_features, total_tokens)
        if target_count == 0:
            all_indices = torch.arange(total_tokens, device=device).unsqueeze(0).expand(bsz, -1)
            target_mask = torch.zeros(bsz, total_tokens, device=device, dtype=torch.bool)
            context_validity = valid if valid is not None else torch.ones_like(target_mask)
            return {
                "context_features": flat,
                "context_indices": all_indices,
                "target_indices": all_indices[:, :0],
                "target_mask": target_mask,
                "context_mask": ~target_mask,
                "context_validity": context_validity,
                "target_validity": target_mask[:, :0],
            }

        scores = self._block_biased_scores(visual_features, total_tokens)
        if valid is not None:
            scores = scores.masked_fill(~valid, -1.0e9)
        order = scores.argsort(dim=1, descending=True)
        target_indices = torch.sort(order[:, :target_count], dim=1).values
        context_indices = torch.sort(order[:, target_count:], dim=1).values
        target_mask = torch.zeros(bsz, total_tokens, device=device, dtype=torch.bool)
        target_mask.scatter_(1, target_indices, True)
        context_validity = torch.gather(
            valid if valid is not None else torch.ones_like(target_mask),
            dim=1,
            index=context_indices,
        )
        return {
            "context_features": self.gather(flat, context_indices),
            "context_indices": context_indices,
            "target_indices": target_indices,
            "target_mask": target_mask,
            "context_mask": ~target_mask,
            "context_validity": context_validity,
            "target_validity": torch.ones(bsz, target_count, device=device, dtype=torch.bool),
        }


class VisualFeatureDecoder(nn.Module):
    """V-JEPA feature predictor.

    默认保留旧 self_attention 路径；主线配置使用 cross_attention，让 target
    queries 读取 visible context + fused tokens，避免巨大 context 和 target
    queries 拼成一个全量自注意力序列。
    """

    def __init__(self, cfg: Mapping, *, latent_dim: int, target_dim: int):
        super().__init__()
        cfg = _as_config(cfg)
        self.latent_dim = int(latent_dim)
        self.decoder_dim = int(cfg.get("decoder_dim", cfg.get("hidden_dim", latent_dim)))
        self.target_dim = int(cfg.get("target_dim", target_dim))
        self.max_cameras = int(cfg.get("max_cameras", cfg.get("max_camera_tokens", 8)))
        self.max_temporal_tokens = int(cfg.get("max_temporal_tokens", 256))
        self.max_patch_tokens = int(cfg.get("max_patch_tokens", 1024))
        self.attention_type = str(cfg.get("attention_type", "self_attention"))
        if self.attention_type not in {"self_attention", "cross_attention"}:
            raise ValueError(
                "visual_feature_decoder.attention_type must be 'self_attention' "
                f"or 'cross_attention', got {self.attention_type!r}"
            )
        self.context_proj = nn.Identity() if self.latent_dim == self.decoder_dim else nn.Linear(self.latent_dim, self.decoder_dim)
        self.query_token = nn.Parameter(torch.zeros(1, 1, self.decoder_dim))
        self.camera_embed = nn.Embedding(self.max_cameras, self.decoder_dim)
        self.temporal_embed = nn.Embedding(self.max_temporal_tokens, self.decoder_dim)
        self.patch_embed = nn.Embedding(self.max_patch_tokens, self.decoder_dim)
        self.context_type_embed = nn.Parameter(torch.zeros(1, 1, self.decoder_dim))
        self.query_type_embed = nn.Parameter(torch.zeros(1, 1, self.decoder_dim))
        num_heads = int(cfg.get("num_heads", 8))
        mlp_ratio = float(cfg.get("mlp_ratio", 4.0))
        dropout = float(cfg.get("dropout", 0.1))
        depth = int(cfg.get("depth", 4))
        if self.attention_type == "self_attention":
            layer = nn.TransformerEncoderLayer(
                d_model=self.decoder_dim,
                nhead=num_heads,
                dim_feedforward=int(self.decoder_dim * mlp_ratio),
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.predictor = nn.TransformerEncoder(layer, num_layers=depth)
            self.cross_layers = None
        else:
            self.predictor = None
            self.cross_layers = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "norm_self": nn.LayerNorm(self.decoder_dim),
                            "self_attn": nn.MultiheadAttention(
                                self.decoder_dim,
                                num_heads,
                                dropout=dropout,
                                batch_first=True,
                            ),
                            "norm_cross_q": nn.LayerNorm(self.decoder_dim),
                            "norm_cross_kv": nn.LayerNorm(self.decoder_dim),
                            "cross_attn": nn.MultiheadAttention(
                                self.decoder_dim,
                                num_heads,
                                dropout=dropout,
                                batch_first=True,
                            ),
                            "norm_ffn": nn.LayerNorm(self.decoder_dim),
                            "ffn": nn.Sequential(
                                nn.Linear(self.decoder_dim, int(self.decoder_dim * mlp_ratio)),
                                nn.GELU(),
                                nn.Dropout(dropout),
                                nn.Linear(int(self.decoder_dim * mlp_ratio), self.decoder_dim),
                                nn.Dropout(dropout),
                            ),
                        }
                    )
                    for _ in range(depth)
                ]
            )
        self.norm = nn.LayerNorm(self.decoder_dim)
        self.pred = nn.Linear(self.decoder_dim, self.target_dim)
        nn.init.normal_(self.query_token, std=0.02)
        nn.init.normal_(self.camera_embed.weight, std=0.02)
        nn.init.normal_(self.temporal_embed.weight, std=0.02)
        nn.init.normal_(self.patch_embed.weight, std=0.02)
        nn.init.normal_(self.context_type_embed, std=0.02)
        nn.init.normal_(self.query_type_embed, std=0.02)

    def _target_grid(
        self,
        target_indices: torch.Tensor,
        visual_shape: Optional[torch.Size | Sequence[int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if target_indices.dim() != 2:
            raise ValueError(f"target_indices must be [B,N], got {tuple(target_indices.shape)}")
        if visual_shape is not None and len(visual_shape) == 5:
            n_camera = int(visual_shape[1])
            t_steps = int(visual_shape[2])
            n_patch = int(visual_shape[3])
            tokens_per_camera = max(t_steps * n_patch, 1)
            camera_idx = target_indices // tokens_per_camera
            rem = target_indices % tokens_per_camera
            temporal_idx = rem // max(n_patch, 1)
            patch_idx = rem % max(n_patch, 1)
        elif visual_shape is not None and len(visual_shape) == 4:
            n_camera = 1
            t_steps = int(visual_shape[1])
            n_patch = int(visual_shape[2])
            camera_idx = torch.zeros_like(target_indices)
            temporal_idx = target_indices // max(n_patch, 1)
            patch_idx = target_indices % max(n_patch, 1)
        else:
            n_camera = 1
            t_steps = 1
            n_patch = int(target_indices.max().item() + 1) if target_indices.numel() > 0 else 1
            camera_idx = torch.zeros_like(target_indices)
            temporal_idx = torch.zeros_like(target_indices)
            patch_idx = target_indices
        if n_camera > self.max_cameras:
            raise ValueError(f"visual camera tokens {n_camera} exceed max_cameras={self.max_cameras}")
        if t_steps > self.max_temporal_tokens:
            raise ValueError(f"visual temporal tokens {t_steps} exceed max_temporal_tokens={self.max_temporal_tokens}")
        if n_patch > self.max_patch_tokens:
            raise ValueError(f"visual patch tokens {n_patch} exceed max_patch_tokens={self.max_patch_tokens}")
        return camera_idx, temporal_idx, patch_idx

    def _build_context(
        self,
        fused_tokens: torch.Tensor,
        *,
        context_validity: Optional[torch.Tensor] = None,
        visible_context_tokens: Optional[torch.Tensor] = None,
        visible_context_validity: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if visible_context_tokens is not None:
            context = torch.cat([visible_context_tokens, fused_tokens], dim=1)
            visible_valid = (
                visible_context_validity.to(device=fused_tokens.device).bool()
                if visible_context_validity is not None
                else torch.ones(visible_context_tokens.shape[:2], device=fused_tokens.device, dtype=torch.bool)
            )
            fused_valid = (
                context_validity.to(device=fused_tokens.device).bool()
                if context_validity is not None
                else torch.ones(fused_tokens.shape[:2], device=fused_tokens.device, dtype=torch.bool)
            )
            validity = torch.cat([visible_valid, fused_valid], dim=1)
        else:
            context = fused_tokens
            validity = (
                context_validity.to(device=fused_tokens.device).bool()
                if context_validity is not None
                else None
            )

        context = self.context_proj(context)
        if validity is not None:
            context = context * validity.unsqueeze(-1).to(context.dtype)
            context = context + self.context_type_embed.to(dtype=context.dtype) * validity.unsqueeze(-1).to(context.dtype)
            key_padding_mask = ~validity
        else:
            context = context + self.context_type_embed.to(dtype=context.dtype)
            key_padding_mask = None
        return context, key_padding_mask

    def _forward_self_attention(
        self,
        fused_tokens: torch.Tensor,
        target_indices: torch.Tensor,
        query: torch.Tensor,
        *,
        context_validity: Optional[torch.Tensor] = None,
        visible_context_tokens: Optional[torch.Tensor] = None,
        visible_context_validity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        context, key_padding_mask = self._build_context(
            fused_tokens,
            context_validity=context_validity,
            visible_context_tokens=visible_context_tokens,
            visible_context_validity=visible_context_validity,
        )
        if key_padding_mask is not None:
            query_padding = torch.zeros(
                fused_tokens.shape[0],
                target_indices.shape[1],
                device=context.device,
                dtype=torch.bool,
            )
            src_key_padding_mask = torch.cat([key_padding_mask, query_padding], dim=1)
        else:
            src_key_padding_mask = None
        seq = torch.cat([context, query], dim=1)
        assert self.predictor is not None
        decoded = self.predictor(seq, src_key_padding_mask=src_key_padding_mask)[:, context.shape[1] :]
        return decoded

    def _forward_cross_attention(
        self,
        fused_tokens: torch.Tensor,
        query: torch.Tensor,
        *,
        context_validity: Optional[torch.Tensor] = None,
        visible_context_tokens: Optional[torch.Tensor] = None,
        visible_context_validity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        context, key_padding_mask = self._build_context(
            fused_tokens,
            context_validity=context_validity,
            visible_context_tokens=visible_context_tokens,
            visible_context_validity=visible_context_validity,
        )
        x = query
        assert self.cross_layers is not None
        for layer in self.cross_layers:
            self_out, _ = layer["self_attn"](
                query=layer["norm_self"](x),
                key=layer["norm_self"](x),
                value=layer["norm_self"](x),
                need_weights=False,
            )
            x = x + self_out
            context_norm = layer["norm_cross_kv"](context)
            cross_out, _ = layer["cross_attn"](
                query=layer["norm_cross_q"](x),
                key=context_norm,
                value=context_norm,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            x = x + cross_out
            x = x + layer["ffn"](layer["norm_ffn"](x))
        return x

    def forward(
        self,
        fused_tokens: torch.Tensor,
        target_indices: torch.Tensor,
        visual_shape: Optional[torch.Size | Sequence[int]] = None,
        context_validity: Optional[torch.Tensor] = None,
        visible_context_tokens: Optional[torch.Tensor] = None,
        visible_context_validity: Optional[torch.Tensor] = None,
        target_temporal_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz = fused_tokens.shape[0]
        if target_indices.shape[0] != bsz:
            raise ValueError(f"target_indices batch {target_indices.shape[0]} does not match fused_tokens batch {bsz}")
        if target_indices.shape[1] == 0:
            return fused_tokens.new_zeros(bsz, 0, self.target_dim)
        dtype = fused_tokens.dtype
        camera_idx, temporal_idx, patch_idx = self._target_grid(target_indices, visual_shape)
        if target_temporal_ids is not None:
            temporal_override = target_temporal_ids.to(device=target_indices.device).long()
            if temporal_override.shape != target_indices.shape:
                raise ValueError(
                    f"target_temporal_ids must be {tuple(target_indices.shape)}, got {tuple(temporal_override.shape)}"
                )
            temporal_idx = temporal_override.clamp_min(0)
        pos = self.camera_embed(camera_idx) + self.temporal_embed(temporal_idx) + self.patch_embed(patch_idx)
        query = (
            self.query_token.to(dtype=dtype).expand(bsz, target_indices.shape[1], -1)
            + pos.to(dtype=dtype)
            + self.query_type_embed.to(dtype=dtype)
        )
        if self.attention_type == "cross_attention":
            decoded = self._forward_cross_attention(
                fused_tokens,
                query,
                context_validity=context_validity,
                visible_context_tokens=visible_context_tokens,
                visible_context_validity=visible_context_validity,
            )
        else:
            decoded = self._forward_self_attention(
                fused_tokens,
                target_indices,
                query,
                context_validity=context_validity,
                visible_context_tokens=visible_context_tokens,
                visible_context_validity=visible_context_validity,
            )
        return self.pred(self.norm(decoded))
