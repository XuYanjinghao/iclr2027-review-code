"""Frame-token action encoder for DexterousMapping V3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from models.intent_branch.action_mae import BIMANUAL_ANATOMICAL_GROUPS
from models.rotary import RotaryTransformerEncoderLayer


D324_ANATOMICAL_GROUPS: tuple[tuple[str, tuple[int, ...]], ...] = tuple(
    (name, tuple(indices)) for name, indices in BIMANUAL_ANATOMICAL_GROUPS.items()
)


def expand_v3_valid_mask(valid_mask: Optional[torch.Tensor], action: torch.Tensor) -> torch.Tensor:
    """Return per-DoF validity without conflating padding with iBOT masking."""
    if action.ndim != 3 or action.shape[-1] != 324:
        raise ValueError(f"V3 action must be [B,T,324], got {tuple(action.shape)}")
    if valid_mask is None:
        return torch.ones_like(action, dtype=torch.bool)
    mask = valid_mask.to(device=action.device).bool()
    if mask.ndim == 2 and mask.shape == action.shape[:2]:
        return mask.unsqueeze(-1).expand_as(action)
    if mask.ndim == 3 and mask.shape[:-1] == action.shape[:-1]:
        if mask.shape[-1] == 324:
            return mask
        if mask.shape[-1] == 2:
            return torch.cat(
                [mask[..., 0:1].expand(*mask.shape[:-1], 162),
                 mask[..., 1:2].expand(*mask.shape[:-1], 162)],
                dim=-1,
            )
        if mask.shape[-1] == 1:
            return mask.expand_as(action)
    raise ValueError(f"valid_mask cannot expand to {tuple(action.shape)}: {tuple(mask.shape)}")


def v3_group_validity(
    action: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Derive anatomical-group validity without running the action encoder."""
    dof_validity = expand_v3_valid_mask(valid_mask, action)
    return torch.stack(
        [dof_validity[..., list(indices)].any(dim=-1) for _, indices in D324_ANATOMICAL_GROUPS],
        dim=-1,
    )


def expand_v3_group_mask(group_mask: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Expand a ``[B,T,12]`` anatomical mask to the D324 action layout."""
    if action.ndim != 3 or action.shape[-1] != 324:
        raise ValueError(f"V3 action must be [B,T,324], got {tuple(action.shape)}")
    mask = group_mask.to(device=action.device).bool()
    expected = (*action.shape[:2], len(D324_ANATOMICAL_GROUPS))
    if tuple(mask.shape) != expected:
        raise ValueError(f"group_mask must be {expected}, got {tuple(mask.shape)}")
    dof_mask = torch.zeros_like(action, dtype=torch.bool)
    for group_index, (_, indices) in enumerate(D324_ANATOMICAL_GROUPS):
        dof_mask[..., list(indices)] = mask[..., group_index : group_index + 1]
    return dof_mask


@dataclass(frozen=True)
class ActionEncoding:
    tokens: torch.Tensor
    timestep_validity: torch.Tensor
    group_validity: torch.Tensor
    group_embeddings: Optional[torch.Tensor] = None


class AnatomicalFrameEmbedder(nn.Module):
    """Embed twelve anatomical groups inside each frame, then fuse one frame token."""

    def __init__(self, *, action_dim: int = 324, part_embed_dim: int = 32, embed_dim: int = 512):
        super().__init__()
        if int(action_dim) != 324:
            raise ValueError("V3 AnatomicalFrameEmbedder requires action_dim=324")
        self.action_dim = 324
        self.part_embed_dim = int(part_embed_dim)
        self.embed_dim = int(embed_dim)
        self.group_names = tuple(name for name, _ in D324_ANATOMICAL_GROUPS)
        self.group_indices = tuple(indices for _, indices in D324_ANATOMICAL_GROUPS)
        self._group_index_buffer_names = tuple(
            f"_group_indices_{group_index}" for group_index in range(len(self.group_indices))
        )
        for buffer_name, indices in zip(self._group_index_buffer_names, self.group_indices):
            # These indices are architecture metadata, not checkpoint state.  Keeping
            # them as non-persistent buffers avoids rebuilding and copying twelve
            # CUDA index tensors on every encoder invocation.
            self.register_buffer(
                buffer_name,
                torch.tensor(indices, dtype=torch.long),
                persistent=False,
            )
        self.group_projections = nn.ModuleList(
            [nn.Sequential(nn.Linear(len(indices), self.part_embed_dim), nn.GELU())
             for indices in self.group_indices]
        )
        self.group_mask_tokens = nn.Parameter(torch.empty(len(self.group_indices), self.part_embed_dim))
        self.frame_fuse = nn.Linear(len(self.group_indices) * self.part_embed_dim, self.embed_dim)
        self.frame_norm = nn.LayerNorm(self.embed_dim)
        nn.init.normal_(self.group_mask_tokens, std=0.02)

    @property
    def num_groups(self) -> int:
        return len(self.group_indices)

    def forward(
        self,
        action: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        group_mask: Optional[torch.Tensor] = None,
        *,
        return_group_embeddings: bool = False,
    ) -> ActionEncoding:
        dof_validity = expand_v3_valid_mask(valid_mask, action)
        if group_mask is None:
            requested_mask = torch.zeros(
                *action.shape[:2], self.num_groups, device=action.device, dtype=torch.bool
            )
        else:
            requested_mask = group_mask.to(device=action.device).bool()
            expected = (*action.shape[:2], self.num_groups)
            if requested_mask.shape != expected:
                raise ValueError(f"group_mask must be {expected}, got {tuple(requested_mask.shape)}")

        projected: list[torch.Tensor] = []
        group_validity: list[torch.Tensor] = []
        group_index_tensors = (
            getattr(self, buffer_name) for buffer_name in self._group_index_buffer_names
        )
        for group_index, (index, projection) in enumerate(zip(group_index_tensors, self.group_projections)):
            raw = action.index_select(-1, index)
            validity = dof_validity.index_select(-1, index)
            raw = raw * validity.to(dtype=raw.dtype)
            embedded = projection(raw)
            valid_group = validity.any(dim=-1)
            apply_mask = requested_mask[..., group_index] & valid_group
            mask_token = self.group_mask_tokens[group_index].to(dtype=embedded.dtype)
            embedded = torch.where(apply_mask.unsqueeze(-1), mask_token, embedded)
            embedded = embedded * valid_group.unsqueeze(-1).to(dtype=embedded.dtype)
            projected.append(embedded)
            group_validity.append(valid_group)

        groups = torch.stack(projected, dim=2)
        groups_valid = torch.stack(group_validity, dim=2)
        timestep_validity = groups_valid.any(dim=-1)
        token = self.frame_norm(self.frame_fuse(groups.flatten(start_dim=2)))
        token = token * timestep_validity.unsqueeze(-1).to(dtype=token.dtype)
        return ActionEncoding(
            tokens=token,
            timestep_validity=timestep_validity,
            group_validity=groups_valid,
            group_embeddings=groups if return_group_embeddings else None,
        )


class V3ActionEncoder(nn.Module):
    """Temporal action Transformer with a fixed-width representation output."""

    def __init__(self, cfg: Mapping | None = None):
        super().__init__()
        cfg = dict(cfg or {})
        self.action_dim = int(cfg.get("action_dim", 324))
        self.horizon = int(cfg.get("horizon", 30))
        # ``embed_dim`` is the public latent contract consumed by alignment,
        # decoders, and downstream policies.  ``transformer_dim`` may be
        # scaled independently for encoder-capacity ablations while preserving
        # that representation contract.  The default keeps legacy checkpoints
        # byte-for-byte compatible (Identity adds no state-dict entries).
        self.embed_dim = int(cfg.get("embed_dim", cfg.get("dim", 512)))
        self.transformer_dim = int(cfg.get("transformer_dim", self.embed_dim))
        self.depth = int(cfg.get("depth", 8))
        self.output_layer = str(cfg.get("output_layer", "final")).lower()
        layer_aggregation = dict(cfg.get("layer_aggregation", {}))
        if self.output_layer != "final":
            raise ValueError("V3 Stage-1 action representation must use output_layer='final'")
        self.layer_aggregation_enabled = bool(layer_aggregation.get("enabled", False))
        self.layer_aggregation_last_k = int(layer_aggregation.get("last_k", 1))
        self.layer_aggregation_mode = str(layer_aggregation.get("mode", "sum")).lower()
        self.layer_aggregation_normalize_each_layer = bool(
            layer_aggregation.get("normalize_each_layer", True)
        )
        self.layer_aggregation_scale = str(layer_aggregation.get("scale", "mean")).lower()
        if self.layer_aggregation_last_k <= 0:
            raise ValueError("action.layer_aggregation.last_k must be > 0")
        if self.layer_aggregation_last_k > self.depth:
            raise ValueError(
                "action.layer_aggregation.last_k exceeds action tower depth: "
                f"last_k={self.layer_aggregation_last_k}, depth={self.depth}"
            )
        if self.layer_aggregation_mode != "sum":
            raise ValueError("action.layer_aggregation.mode currently only supports 'sum'")
        if self.layer_aggregation_scale not in {"mean", "sqrt_k"}:
            raise ValueError("action.layer_aggregation.scale must be 'mean' or 'sqrt_k'")
        self.frame_embedder = AnatomicalFrameEmbedder(
            action_dim=self.action_dim,
            part_embed_dim=int(cfg.get("part_embed_dim", 32)),
            embed_dim=self.transformer_dim,
        )
        self.layers = nn.ModuleList(
            [RotaryTransformerEncoderLayer(
                embed_dim=self.transformer_dim,
                num_heads=int(cfg.get("num_heads", 8)),
                mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
                dropout=float(cfg.get("dropout", 0.1)),
                norm_layer=nn.LayerNorm,
                qkv_bias=True,
                qk_norm=False,
            ) for _ in range(self.depth)]
        )
        self.output_norm = nn.LayerNorm(self.transformer_dim)
        self.representation_projection = (
            nn.Identity()
            if self.transformer_dim == self.embed_dim
            else nn.Linear(self.transformer_dim, self.embed_dim)
        )

    @property
    def latent_definition(self) -> dict[str, object]:
        if self.layer_aggregation_enabled:
            first_layer = self.depth - self.layer_aggregation_last_k + 1
            return {
                "source": "last_k_layers",
                "layer_indices": list(range(first_layer, self.depth + 1)),
                "last_k": self.layer_aggregation_last_k,
                "post_norm": self.layer_aggregation_normalize_each_layer,
                "aggregation": self.layer_aggregation_mode,
                "scale": self.layer_aggregation_scale,
            }
        return {
            "source": "final_layer",
            "layer_index": self.depth,
            "post_norm": True,
            "aggregation": "none",
        }

    def forward(
        self,
        action: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        group_mask: Optional[torch.Tensor] = None,
        *,
        return_encoding: bool = False,
    ) -> torch.Tensor | ActionEncoding:
        if action.shape[1] != self.horizon:
            raise ValueError(f"V3 action horizon must be {self.horizon}, got {action.shape[1]}")
        encoding = self.frame_embedder(action, valid_mask, group_mask)
        valid = encoding.timestep_validity
        safe_valid = torch.where(valid.any(dim=1, keepdim=True), valid, torch.ones_like(valid))
        attention_mask = safe_valid[:, None, :].expand(-1, action.shape[1], -1)
        positions = torch.arange(action.shape[1], device=action.device).unsqueeze(0).expand(action.shape[0], -1)
        x = encoding.tokens
        captured: list[torch.Tensor] = []
        capture_from = self.depth - self.layer_aggregation_last_k
        for layer_index, layer in enumerate(self.layers):
            x = layer(x, token_positions=positions, attention_mask=attention_mask)
            x = x * valid.unsqueeze(-1).to(dtype=x.dtype)
            if self.layer_aggregation_enabled and layer_index >= capture_from:
                captured.append(x)
        if self.layer_aggregation_enabled:
            if len(captured) != self.layer_aggregation_last_k:
                raise RuntimeError(
                    "V3 action layer aggregation captured an unexpected number of layers: "
                    f"expected={self.layer_aggregation_last_k}, actual={len(captured)}"
                )
            if self.layer_aggregation_normalize_each_layer:
                captured = [self.output_norm(tokens) for tokens in captured]
            x = torch.stack(captured, dim=0).sum(dim=0)
            if self.layer_aggregation_scale == "mean":
                x = x / float(self.layer_aggregation_last_k)
            elif self.layer_aggregation_scale == "sqrt_k":
                x = x / float(self.layer_aggregation_last_k) ** 0.5
        else:
            x = self.output_norm(x)
        x = self.representation_projection(x)
        x = x * valid.unsqueeze(-1).to(dtype=x.dtype)
        output = ActionEncoding(x, valid, encoding.group_validity)
        return output if return_encoding else output.tokens


class StructuredActionMaskGenerator:
    """Generate continuous anatomical-part × time masks over valid groups."""

    VALID_MODES = {"temporal_span", "temporal_part_block"}

    def __init__(self, cfg: Mapping | None = None):
        cfg = dict(cfg or {})
        self.ratio = float(cfg.get("ratio", 0.5))
        self.temporal_span_frames = int(cfg.get("temporal_span_frames", 4))
        self.modes: tuple[str, ...] = tuple(cfg.get("modes", ("temporal_span", "temporal_part_block")))
        if not 0.0 < self.ratio <= 1.0:
            raise ValueError("ibot mask ratio must be in (0, 1]")
        if self.temporal_span_frames <= 0:
            raise ValueError("temporal_span_frames must be positive")
        if not self.modes or not set(self.modes) <= self.VALID_MODES:
            raise ValueError(f"mask modes must be a non-empty subset of {sorted(self.VALID_MODES)}")

    def __call__(self, group_validity: torch.Tensor) -> torch.Tensor:
        valid = group_validity.bool()
        if valid.ndim != 3:
            raise ValueError(f"group_validity must be [B,T,G], got {tuple(valid.shape)}")
        batch_size, time_steps, num_groups = valid.shape
        if batch_size == 0:
            return torch.zeros_like(valid)

        flat_valid = valid.flatten(start_dim=1)
        valid_count = flat_valid.sum(dim=1)
        target = torch.round(valid_count.to(torch.float32) * self.ratio).to(torch.long)
        target = torch.where(valid_count > 0, target.clamp_min(1), torch.zeros_like(target))
        target = torch.minimum(target, valid_count)

        mode_lookup = torch.tensor(
            [mode == "temporal_span" for mode in self.modes],
            device=valid.device,
            dtype=torch.bool,
        )
        if len(self.modes) == 1:
            temporal_mode = mode_lookup.expand(batch_size)
        else:
            mode_index = torch.randint(len(self.modes), (batch_size,), device=valid.device)
            temporal_mode = mode_lookup[mode_index]

        span = torch.div(target + num_groups - 1, num_groups, rounding_mode="floor")
        span = span.clamp_min(self.temporal_span_frames).clamp_max(time_steps)
        start_options = time_steps - span + 1
        start = torch.floor(
            torch.rand(batch_size, device=valid.device) * start_options.to(torch.float32)
        ).to(torch.long)

        time_index = torch.arange(time_steps, device=valid.device).view(1, time_steps, 1)
        in_span = (time_index >= start[:, None, None]) & (
            time_index < (start + span)[:, None, None]
        )

        # Sorting IID random scores gives a uniform random group permutation for
        # every row without launching one randperm and several indexing kernels
        # per sample.
        group_order = torch.rand(batch_size, num_groups, device=valid.device).argsort(dim=1)
        group_rank = torch.empty_like(group_order)
        group_rank.scatter_(
            1,
            group_order,
            torch.arange(num_groups, device=valid.device).expand(batch_size, -1),
        )
        group_count = torch.div(target + span - 1, span, rounding_mode="floor")
        group_count = torch.where(target > 0, group_count.clamp(min=1, max=num_groups), target)
        part_preferred = in_span & (group_rank[:, None, :] < group_count[:, None, None])
        temporal_preferred = in_span.expand(-1, -1, num_groups)
        preferred = torch.where(
            temporal_mode[:, None, None], temporal_preferred, part_preferred
        ) & valid

        flat_index = torch.arange(
            time_steps * num_groups, device=valid.device, dtype=torch.long
        ).expand(batch_size, -1)
        temporal_priority = flat_index
        part_priority = (
            group_rank[:, None, :] * time_steps + time_index
        ).expand(-1, -1, num_groups).flatten(start_dim=1)
        preferred_priority = torch.where(
            temporal_mode[:, None], temporal_priority, part_priority
        )
        priority = torch.where(
            preferred.flatten(start_dim=1),
            preferred_priority,
            time_steps * num_groups + flat_index,
        )
        priority = torch.where(
            flat_valid,
            priority,
            3 * time_steps * num_groups + flat_index,
        )

        # Ranking all 360 anatomical-time positions keeps tensor shapes fixed.
        # The first `target` valid entries are the preferred block followed by
        # the same stable time-major fallback used by the scalar implementation.
        order = priority.argsort(dim=1)
        rank = torch.empty_like(order)
        rank.scatter_(
            1,
            order,
            torch.arange(time_steps * num_groups, device=valid.device).expand(batch_size, -1),
        )
        return ((rank < target[:, None]) & flat_valid).view_as(valid)
