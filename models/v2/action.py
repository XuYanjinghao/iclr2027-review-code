"""Action encoder/decoder modules for the v2 latent-action path."""

from __future__ import annotations

from typing import Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.intent_branch.action_mae import (
    ActionEncoder,
    ActionTokenBatch,
    ActionTokenizer,
    TubeMeta,
    token_key_attention_mask,
    tokenize_action_with_validity,
)


NATIVE44_ANATOMICAL_GROUPS = (
    ("right_tcp", tuple(range(0, 6)), 0, 0),
    ("right_index", tuple(range(6, 10)), 1, 0),
    ("right_middle", tuple(range(10, 14)), 2, 0),
    ("right_ring", tuple(range(14, 18)), 3, 0),
    ("right_thumb", tuple(range(18, 22)), 4, 0),
    ("left_tcp", tuple(range(22, 28)), 0, 1),
    ("left_index", tuple(range(28, 32)), 1, 1),
    ("left_middle", tuple(range(32, 36)), 2, 1),
    ("left_ring", tuple(range(36, 40)), 3, 1),
    ("left_thumb", tuple(range(40, 44)), 4, 1),
)

UNIVERSAL_RAW52_ANATOMICAL_GROUPS = tuple(
    (name, tuple(range(offset + start, offset + end)), part, hand)
    for hand, (side, offset) in enumerate((("left", 0), ("right", 26)))
    for name, start, end, part in (
        (f"{side}_wrist", 0, 6, 0),
        (f"{side}_index", 6, 10, 1),
        (f"{side}_middle", 10, 14, 2),
        (f"{side}_ring", 14, 18, 3),
        (f"{side}_thumb", 18, 22, 4),
        (f"{side}_little", 22, 26, 5),
    )
)


def _as_config(value: Optional[Mapping]) -> dict:
    return dict(value or {})


class UnifiedActionEncoder(nn.Module):
    """Thin v2 wrapper around the shared action tokenizer + Transformer encoder."""

    def __init__(self, cfg: Mapping, *, default_action_dim: int):
        super().__init__()
        cfg = _as_config(cfg)
        self.action_dim = int(cfg.get("action_dim", default_action_dim))
        self.embed_dim = int(cfg.get("dim", cfg.get("embed_dim", 256)))
        self.t_patch = int(cfg.get("t_patch", 4))
        self.support_bimanual = bool(cfg.get("support_bimanual", self.action_dim == 324))
        self.robot_group_size = int(cfg.get("robot_group_size", 16))
        self.action_space = str(cfg.get("action_space", "human_mano"))
        self.grouping = str(cfg.get("grouping", "uniform_contiguous")).lower()
        self.use_native44_anatomical_grouping = self.grouping == "native44_anatomical"
        self.use_universal_raw52_grouping = self.grouping == "universal_raw52_anatomical"
        self.use_anatomical_grouping = (
            self.use_native44_anatomical_grouping or self.use_universal_raw52_grouping
        )
        self.mask_scaffold_enabled = bool(cfg.get("mask_scaffold_enabled", False))

        if self.use_anatomical_grouping:
            if self.use_native44_anatomical_grouping and (
                self.action_space != "dexjoco_native44" or self.action_dim != 44
            ):
                raise ValueError(
                    "native44_anatomical grouping requires "
                    "action_space='dexjoco_native44' and action_dim=44"
                )
            if self.use_universal_raw52_grouping and (
                self.action_space != "universal_raw52_v1" or self.action_dim != 52
            ):
                raise ValueError(
                    "universal_raw52_anatomical grouping requires "
                    "action_space='universal_raw52_v1' and action_dim=52"
                )
            if self.t_patch != 1:
                raise ValueError("native44_anatomical grouping requires t_patch=1")
            grouping_cfg = _as_config(
                cfg.get("universal_raw52_part_fusion", cfg.get("native44_part_fusion"))
            )
            self.anatomical_groups = (
                UNIVERSAL_RAW52_ANATOMICAL_GROUPS
                if self.use_universal_raw52_grouping
                else NATIVE44_ANATOMICAL_GROUPS
            )
            part_heads = int(grouping_cfg.get("num_heads", cfg.get("num_heads", 8)))
            if self.embed_dim % part_heads != 0:
                raise ValueError(
                    "native44 part fusion embed dim must be divisible by num_heads: "
                    f"dim={self.embed_dim}, heads={part_heads}"
                )
            self.native44_group_width = max(
                len(indices) for _, indices, _, _ in self.anatomical_groups
            )
            self.native44_group_embed = nn.Sequential(
                nn.Linear(self.native44_group_width, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
            )
            self.native44_part_embed = nn.Embedding(
                max(part for _, _, part, _ in self.anatomical_groups) + 1,
                self.embed_dim,
            )
            self.native44_hand_embed = nn.Embedding(2, self.embed_dim)
            self.native44_temporal_query = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            part_layer = nn.TransformerEncoderLayer(
                d_model=self.embed_dim,
                nhead=part_heads,
                dim_feedforward=int(
                    self.embed_dim * float(grouping_cfg.get("mlp_ratio", 4.0))
                ),
                dropout=float(grouping_cfg.get("dropout", cfg.get("dropout", 0.1))),
                batch_first=True,
                norm_first=True,
            )
            self.native44_part_fusion = nn.TransformerEncoder(
                part_layer,
                num_layers=int(grouping_cfg.get("depth", 2)),
                enable_nested_tensor=False,
            )
            self.native44_part_norm = nn.LayerNorm(self.embed_dim)
            nn.init.normal_(self.native44_part_embed.weight, std=0.02)
            nn.init.normal_(self.native44_hand_embed.weight, std=0.02)
            nn.init.normal_(self.native44_temporal_query, std=0.02)
            self.human_tokenizer = None
            self.robot_embed = None
            self.robot_group_embed = None
            self._is_human_tokenizer = False
        elif self.action_space == "human_mano" and self.action_dim in {162, 324}:
            self.human_tokenizer = ActionTokenizer(
                d_h=self.action_dim,
                t_patch=self.t_patch,
                embed_dim=self.embed_dim,
                support_bimanual=self.support_bimanual,
            )
            self.robot_embed = None
            self._is_human_tokenizer = True
        else:
            self.human_tokenizer = None
            self._is_human_tokenizer = False
            flat_dim = self.robot_group_size * self.t_patch
            self.robot_embed = nn.Sequential(
                nn.Linear(flat_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
            )
            self.robot_group_embed = nn.Embedding(self.num_robot_groups, self.embed_dim)

        self.encoder = ActionEncoder(
            embed_dim=self.embed_dim,
            depth=int(cfg.get("depth", 4)),
            num_heads=int(cfg.get("num_heads", 8)),
            mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
            dropout=float(cfg.get("dropout", 0.1)),
        )
        if self.mask_scaffold_enabled:
            self.action_mask_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            nn.init.normal_(self.action_mask_token, std=0.02)
        else:
            self.register_parameter("action_mask_token", None)

    @property
    def num_robot_groups(self) -> int:
        if self.use_anatomical_grouping:
            return 1
        return (self.action_dim + self.robot_group_size - 1) // self.robot_group_size

    def _tokenize_native44_parts(
        self,
        action: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse ten hand/part tokens into one action query per control step."""
        if action.shape[-1] != self.action_dim:
            raise ValueError(
                f"anatomical action must end in {self.action_dim} dims, got {tuple(action.shape)}"
            )
        if valid_mask is None:
            action_valid_mask = torch.ones_like(action)
        else:
            if valid_mask.shape != action.shape:
                raise ValueError(
                    f"anatomical valid_mask must be {tuple(action.shape)}, got {tuple(valid_mask.shape)}"
                )
            action_valid_mask = valid_mask.to(device=action.device)
        masked_action = action * action_valid_mask.to(dtype=action.dtype)
        group_values = []
        group_validity = []
        part_ids = []
        hand_ids = []
        for _, indices, part_idx, hand_idx in self.anatomical_groups:
            index = torch.as_tensor(indices, device=action.device, dtype=torch.long)
            values = masked_action.index_select(-1, index)
            validity = action_valid_mask.index_select(-1, index).bool().all(dim=-1)
            if values.shape[-1] < self.native44_group_width:
                values = F.pad(values, (0, self.native44_group_width - values.shape[-1]))
            group_values.append(values)
            group_validity.append(validity)
            part_ids.append(part_idx)
            hand_ids.append(hand_idx)

        values = torch.stack(group_values, dim=2)
        groups_valid = torch.stack(group_validity, dim=2)
        bsz, time_steps, num_groups, _ = values.shape
        flat_values = values.reshape(bsz * time_steps, num_groups, self.native44_group_width)
        part_index = torch.tensor(part_ids, device=action.device, dtype=torch.long)
        hand_index = torch.tensor(hand_ids, device=action.device, dtype=torch.long)
        part_tokens = self.native44_group_embed(flat_values)
        part_tokens = (
            part_tokens
            + self.native44_part_embed(part_index).unsqueeze(0)
            + self.native44_hand_embed(hand_index).unsqueeze(0)
        )
        flat_group_validity = groups_valid.reshape(bsz * time_steps, num_groups)
        part_tokens = part_tokens * flat_group_validity.unsqueeze(-1).to(part_tokens.dtype)
        query = self.native44_temporal_query.to(dtype=part_tokens.dtype).expand(
            bsz * time_steps, -1, -1
        )
        sequence = torch.cat([query, part_tokens], dim=1)
        query_validity = torch.ones(
            bsz * time_steps, 1, device=action.device, dtype=torch.bool
        )
        padding_mask = ~torch.cat([query_validity, flat_group_validity], dim=1)
        fused = self.native44_part_fusion(
            sequence,
            src_key_padding_mask=padding_mask,
        )[:, 0]
        time_validity = groups_valid.any(dim=2)
        fused = self.native44_part_norm(fused).reshape(bsz, time_steps, self.embed_dim)
        fused = fused * time_validity.unsqueeze(-1).to(fused.dtype)
        return fused, time_validity, groups_valid

    def _tokenize_robot(self, action: torch.Tensor) -> torch.Tensor:
        bsz, t_steps, dim = action.shape
        pad_t = (self.t_patch - t_steps % self.t_patch) % self.t_patch
        if pad_t > 0:
            action = torch.cat([action, action[:, -1:].expand(bsz, pad_t, dim)], dim=1)
        t_aligned = action.shape[1]
        pad_d = self.num_robot_groups * self.robot_group_size - dim
        if pad_d > 0:
            action = F.pad(action, (0, pad_d), value=0.0)

        tokens = []
        group_ids = []
        for group_idx in range(self.num_robot_groups):
            start = group_idx * self.robot_group_size
            end = start + self.robot_group_size
            group = action[..., start:end]
            chunks = group.reshape(bsz, t_aligned // self.t_patch, self.t_patch, self.robot_group_size)
            flat = chunks.reshape(bsz, t_aligned // self.t_patch, self.t_patch * self.robot_group_size)
            tokens.append(flat)
            group_ids.append(torch.full((bsz, flat.shape[1]), group_idx, device=action.device, dtype=torch.long))
        flat_tokens = torch.cat(tokens, dim=1)
        group_idx_t = torch.cat(group_ids, dim=1)
        assert self.robot_embed is not None
        return self.robot_embed(flat_tokens) + self.robot_group_embed(group_idx_t)

    def tokenize(self, action: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.tokenize_with_metadata(action, valid_mask=valid_mask).tokens

    def tokenize_with_metadata(
        self,
        action: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> ActionTokenBatch:
        if self.use_anatomical_grouping:
            tokens, token_validity, _ = self._tokenize_native44_parts(action, valid_mask)
            bsz, time_steps, _ = tokens.shape
            time_idx = torch.arange(time_steps, device=tokens.device, dtype=torch.long)
            time_idx = time_idx.unsqueeze(0).expand(bsz, -1)
            zeros = torch.zeros_like(time_idx)
            meta = TubeMeta(zeros, time_idx, time_idx, time_idx + 1, zeros, zeros)
            action_valid_mask = (
                torch.ones_like(action)
                if valid_mask is None
                else valid_mask.to(device=action.device)
            )
            return ActionTokenBatch(
                tokens,
                meta,
                0,
                token_validity,
                token_key_attention_mask(token_validity),
                action_valid_mask,
            )

        if self._is_human_tokenizer:
            assert self.human_tokenizer is not None
            return tokenize_action_with_validity(self.human_tokenizer, action, valid_mask)

        bsz, t_steps, _ = action.shape
        if valid_mask is not None and valid_mask.shape != action.shape:
            raise ValueError(
                f"robot valid_mask must be {tuple(action.shape)}, got {tuple(valid_mask.shape)}"
            )
        token_action = action if valid_mask is None else action * valid_mask.to(action)
        tokens = self._tokenize_robot(token_action)
        pad_frames = (self.t_patch - t_steps % self.t_patch) % self.t_patch
        time_tokens = (t_steps + pad_frames) // self.t_patch
        group_idx = torch.arange(self.num_robot_groups, device=tokens.device).repeat_interleave(time_tokens)
        tube_idx = torch.arange(time_tokens, device=tokens.device).repeat(self.num_robot_groups)
        group_idx = group_idx.unsqueeze(0).expand(bsz, -1)
        tube_idx = tube_idx.unsqueeze(0).expand(bsz, -1)
        t_start = tube_idx * self.t_patch
        t_end = t_start + self.t_patch
        zeros = torch.zeros_like(group_idx)
        meta = TubeMeta(group_idx, tube_idx, t_start, t_end, group_idx, zeros)

        if valid_mask is None:
            action_valid_mask = torch.ones_like(action)
        else:
            action_valid_mask = valid_mask.to(device=action.device)
        if pad_frames > 0:
            action_valid_mask = torch.cat(
                [
                    action_valid_mask,
                    torch.zeros(
                        bsz,
                        pad_frames,
                        action.shape[-1],
                        device=action.device,
                        dtype=action_valid_mask.dtype,
                    ),
                ],
                dim=1,
            )
        pad_dims = self.num_robot_groups * self.robot_group_size - action.shape[-1]
        if pad_dims > 0:
            action_valid_mask = F.pad(action_valid_mask, (0, pad_dims), value=0.0)
        group_validity = []
        for group in range(self.num_robot_groups):
            start = group * self.robot_group_size
            end = start + self.robot_group_size
            validity = action_valid_mask[..., start:end].reshape(
                bsz, time_tokens, self.t_patch, self.robot_group_size
            )
            group_validity.append(validity.any(dim=(2, 3)))
        token_validity = torch.cat(group_validity, dim=1)
        return ActionTokenBatch(
            tokens,
            meta,
            pad_frames,
            token_validity,
            token_key_attention_mask(token_validity),
            action_valid_mask,
        )

    @staticmethod
    def gather_token_batch(
        batch: ActionTokenBatch,
        indices: torch.Tensor,
        *,
        token_validity: Optional[torch.Tensor] = None,
    ) -> ActionTokenBatch:
        gather_idx = indices.unsqueeze(-1).expand(-1, -1, batch.tokens.shape[-1])
        tokens = torch.gather(batch.tokens, dim=1, index=gather_idx)

        def gather_meta(value: torch.Tensor) -> torch.Tensor:
            return torch.gather(value, dim=1, index=indices)

        meta = TubeMeta(
            gather_meta(batch.meta.group_idx),
            gather_meta(batch.meta.tube_idx),
            gather_meta(batch.meta.t_start),
            gather_meta(batch.meta.t_end),
            gather_meta(batch.meta.part_idx),
            gather_meta(batch.meta.hand_idx),
        )
        if token_validity is None and batch.token_validity is not None:
            token_validity = torch.gather(batch.token_validity, dim=1, index=indices)
        attention_mask = token_key_attention_mask(token_validity)
        return ActionTokenBatch(
            tokens=tokens,
            meta=meta,
            pad_frames=batch.pad_frames,
            token_validity=token_validity,
            attention_mask=attention_mask,
            action_valid_mask=batch.action_valid_mask,
        )

    def encode_token_batch(
        self,
        batch: ActionTokenBatch,
        *,
        token_positions: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> ActionTokenBatch:
        if token_positions is None:
            token_positions = (batch.meta.t_start.long() // max(self.t_patch, 1)).clamp_min(0)
        if attention_mask is None:
            attention_mask = batch.attention_mask
        encoded = self.encoder(
            batch.tokens,
            token_positions=token_positions,
            attention_mask=attention_mask,
        )
        if batch.token_validity is not None:
            encoded = encoded * batch.token_validity.unsqueeze(-1).to(encoded.dtype)
        return batch._replace(tokens=encoded)

    def apply_mask_scaffold(
        self,
        batch: ActionTokenBatch,
        mask: torch.Tensor,
    ) -> ActionTokenBatch:
        """以可学习 mask 内容替换动作值，同时保留部位、手别和时间拓扑。"""
        if self.action_mask_token is None:
            raise RuntimeError("当前 Action Encoder 未启用 mask_scaffold_enabled")
        mask_bool = mask.to(device=batch.tokens.device).bool()
        if mask_bool.shape != batch.tokens.shape[:2]:
            raise ValueError(
                f"动作 token mask 必须为 {tuple(batch.tokens.shape[:2])}，实际为 {tuple(mask_bool.shape)}"
            )
        scaffold = self.action_mask_token.to(dtype=batch.tokens.dtype).expand_as(batch.tokens)
        if self._is_human_tokenizer:
            assert self.human_tokenizer is not None
            scaffold = (
                scaffold
                + self.human_tokenizer.part_embed(batch.meta.part_idx.long())
                + self.human_tokenizer.hand_embed(batch.meta.hand_idx.long())
            )
        elif self.robot_embed is not None:
            scaffold = scaffold + self.robot_group_embed(batch.meta.group_idx.long())
        tokens = torch.where(mask_bool.unsqueeze(-1), scaffold, batch.tokens)
        if batch.token_validity is not None:
            tokens = tokens * batch.token_validity.unsqueeze(-1).to(tokens.dtype)
        return batch._replace(tokens=tokens)

    def encode_with_metadata(
        self,
        action: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> ActionTokenBatch:
        batch = self.tokenize_with_metadata(action, valid_mask=valid_mask)
        return self.encode_token_batch(batch)

    def forward(self, action: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.encode_with_metadata(action, valid_mask=valid_mask).tokens


class UnifiedActionDecoder(nn.Module):
    """Unified self-attention action decoder with configurable target layout."""

    def __init__(self, cfg: Mapping, *, latent_dim: int, horizon: int, human_action_dim: int):
        super().__init__()
        cfg = _as_config(cfg)
        self.latent_dim = int(latent_dim)
        self.horizon = int(cfg.get("horizon", horizon))
        self.action_dim = int(cfg.get("action_dim", cfg.get("human_action_dim", human_action_dim)))
        self.target_layout = str(cfg.get("target_layout", "full")).strip().lower()
        if self.target_layout not in {"full", "bimanual_prefix"}:
            raise ValueError(
                "action_decoder.target_layout must be 'full' or 'bimanual_prefix', "
                f"got {self.target_layout!r}"
            )
        self.source_hand_dim = int(cfg.get("source_hand_dim", 162))
        self.output_hand_dim = int(cfg.get("output_hand_dim", self.source_hand_dim))
        if self.target_layout == "bimanual_prefix":
            if not 0 < self.output_hand_dim <= self.source_hand_dim:
                raise ValueError(
                    "bimanual_prefix requires 0 < output_hand_dim <= source_hand_dim, "
                    f"got {self.output_hand_dim}/{self.source_hand_dim}"
                )
            expected_action_dim = 2 * self.output_hand_dim
            if self.action_dim != expected_action_dim:
                raise ValueError(
                    "bimanual_prefix decoder action_dim must equal 2 * output_hand_dim, "
                    f"got action_dim={self.action_dim}, output_hand_dim={self.output_hand_dim}"
                )
        self.decoder_dim = int(cfg.get("decoder_dim", self.latent_dim))
        self.max_horizon = int(cfg.get("max_horizon", cfg.get("max_action_steps", 4096)))
        self.memory_proj = nn.Identity() if self.latent_dim == self.decoder_dim else nn.Linear(self.latent_dim, self.decoder_dim)
        self.query_token = nn.Parameter(torch.zeros(1, 1, self.decoder_dim))
        self.time_embed = nn.Embedding(self.max_horizon, self.decoder_dim)
        self.context_type_embed = nn.Parameter(torch.zeros(1, 1, self.decoder_dim))
        self.query_type_embed = nn.Parameter(torch.zeros(1, 1, self.decoder_dim))
        nn.init.normal_(self.query_token, std=0.02)
        nn.init.normal_(self.time_embed.weight, std=0.02)
        nn.init.normal_(self.context_type_embed, std=0.02)
        nn.init.normal_(self.query_type_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=self.decoder_dim,
            nhead=int(cfg.get("num_heads", 8)),
            dim_feedforward=int(self.decoder_dim * float(cfg.get("mlp_ratio", 4.0))),
            dropout=float(cfg.get("dropout", 0.1)),
            batch_first=True,
            norm_first=True,
        )
        # norm_first=True already disables PyTorch's nested-tensor fast path. Make
        # that explicit so construction does not emit a misleading UserWarning.
        self.decoder = nn.TransformerEncoder(
            layer,
            num_layers=int(cfg.get("depth", cfg.get("shared_depth", 2))),
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(self.decoder_dim)
        self.pred = nn.Linear(self.decoder_dim, self.action_dim)

    def select_target(self, value: torch.Tensor) -> torch.Tensor:
        """Map a full action packet or mask to the decoder output layout."""
        if self.target_layout == "full":
            if value.shape[-1] != self.action_dim:
                raise ValueError(
                    f"full decoder target must end in {self.action_dim} dims, "
                    f"got {tuple(value.shape)}"
                )
            return value

        if value.shape[-1] == self.action_dim:
            return value
        source_dim = 2 * self.source_hand_dim
        if value.shape[-1] != source_dim:
            raise ValueError(
                f"bimanual_prefix target must end in {source_dim} source dims or "
                f"{self.action_dim} output dims, got {tuple(value.shape)}"
            )
        left = value[..., : self.output_hand_dim]
        right_start = self.source_hand_dim
        right = value[..., right_start : right_start + self.output_hand_dim]
        return torch.cat([left, right], dim=-1)

    def _make_queries(self, batch_size: int, horizon: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if horizon > self.max_horizon:
            raise ValueError(f"Requested action horizon {horizon} exceeds max_horizon={self.max_horizon}")
        time_idx = torch.arange(horizon, device=device)
        query = self.query_token.to(dtype=dtype).expand(batch_size, horizon, -1)
        return query + self.time_embed(time_idx).unsqueeze(0).to(dtype=dtype) + self.query_type_embed.to(dtype=dtype)

    def forward(
        self,
        encoder_tokens: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        context_validity: Optional[torch.Tensor] = None,
        query_validity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz = encoder_tokens.shape[0]
        target_horizon = int(horizon or self.horizon)
        memory = self.memory_proj(encoder_tokens)
        src_key_padding_mask = None
        query_padding = torch.zeros(bsz, target_horizon, device=memory.device, dtype=torch.bool)
        if query_validity is not None:
            query_valid = query_validity.to(device=memory.device).bool()
            if query_valid.shape != (bsz, target_horizon):
                raise ValueError(
                    f"query_validity must be {(bsz, target_horizon)}, got {tuple(query_valid.shape)}"
                )
            query_padding = ~query_valid
        else:
            query_valid = None
        if context_validity is not None:
            valid = context_validity.to(device=memory.device).bool()
            memory = memory * valid.unsqueeze(-1).to(memory.dtype)
            memory = memory + self.context_type_embed.to(dtype=memory.dtype) * valid.unsqueeze(-1).to(memory.dtype)
            src_key_padding_mask = torch.cat([~valid, query_padding], dim=1)
        else:
            memory = memory + self.context_type_embed.to(dtype=memory.dtype)
            if query_valid is not None:
                memory_padding = torch.zeros(bsz, memory.shape[1], device=memory.device, dtype=torch.bool)
                src_key_padding_mask = torch.cat([memory_padding, query_padding], dim=1)
        query = self._make_queries(bsz, target_horizon, encoder_tokens.device, encoder_tokens.dtype)
        seq = torch.cat([memory, query], dim=1)
        decoded = self.decoder(seq, src_key_padding_mask=src_key_padding_mask)[:, memory.shape[1] :]
        output = self.pred(self.norm(decoded))
        if query_valid is not None:
            output = output * query_valid.unsqueeze(-1).to(output.dtype)
        return output
