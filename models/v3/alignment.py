"""Asymmetric V3 SigLIP alignment without changing V2 parameter shapes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.v2.alignment import (
    MaskedMAPPool,
    explicit_equivalence_mask,
    matching_nonempty_id_mask,
    sample_fixed_negative_mask,
)


class V3SigLIPVideoActionAlignment(nn.Module):
    def __init__(self, cfg: Mapping | None = None):
        super().__init__()
        cfg = dict(cfg or {})
        self.video_dim = int(cfg.get("video_dim", 1024))
        self.action_dim = int(cfg.get("action_dim", 512))
        self.projection_dim = int(cfg.get("projection_dim", 512))
        heads = int(cfg.get("num_heads", 8))
        dropout = float(cfg.get("dropout", 0.0))
        self.num_negatives = cfg.get("num_negatives")
        self.num_negatives = None if self.num_negatives in (None, "all") else int(self.num_negatives)
        self.ignore_same_task_negatives = bool(cfg.get("ignore_same_task_negatives", False))
        self.logit_scale_init = float(cfg.get("logit_scale_init", 10.0))
        self.logit_bias_init = float(cfg.get("logit_bias_init", -10.0))
        self.video_pool = MaskedMAPPool(self.video_dim, num_heads=heads, dropout=dropout)
        self.action_pool = MaskedMAPPool(self.action_dim, num_heads=heads, dropout=dropout)
        self.video_projection = nn.Linear(self.video_dim, self.projection_dim)
        self.action_projection = nn.Linear(self.action_dim, self.projection_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(max(self.logit_scale_init, 1e-6))))
        self.logit_bias = nn.Parameter(torch.tensor(self.logit_bias_init))

    @staticmethod
    @torch.no_grad()
    def _recall(similarity: torch.Tensor, positives: torch.Tensor, validity: torch.Tensor, k: int) -> torch.Tensor:
        rows = positives.any(1) & validity.any(1)
        indices = similarity.masked_fill(~validity, -torch.inf).topk(min(k, similarity.shape[1]), 1).indices
        hits = torch.gather(positives, 1, indices).any(1)
        return (hits & rows).float().sum() / rows.sum().clamp_min(1)

    def project_video(self, tokens: torch.Tensor, validity: Optional[torch.Tensor] = None):
        pooled, row_valid = self.video_pool(tokens, validity)
        return F.normalize(self.video_projection(pooled), dim=-1, eps=1e-6), row_valid

    def project_action(self, tokens: torch.Tensor, validity: Optional[torch.Tensor] = None):
        pooled, row_valid = self.action_pool(tokens, validity)
        return F.normalize(self.action_projection(pooled), dim=-1, eps=1e-6), row_valid

    def forward(
        self,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        *,
        video_validity: Optional[torch.Tensor] = None,
        action_validity: Optional[torch.Tensor] = None,
        equivalence_ids: Optional[Sequence[object]] = None,
        task_ids: Optional[Sequence[object]] = None,
    ) -> dict[str, torch.Tensor]:
        video_global, video_rows = self.project_video(video_tokens, video_validity)
        action_global, action_rows = self.project_action(action_tokens, action_validity)
        cosine = video_global @ action_global.T
        logits = self.logit_scale.exp().clamp(max=100.0) * cosine + self.logit_bias
        batch_size = cosine.shape[0]
        pair_validity = video_rows[:, None] & action_rows[None, :]
        positives = torch.eye(batch_size, device=cosine.device, dtype=torch.bool)
        positives |= explicit_equivalence_mask(equivalence_ids, batch_size=batch_size, device=cosine.device)
        positives &= pair_validity
        same_task = matching_nonempty_id_mask(task_ids, batch_size=batch_size, device=cosine.device)
        ignored = same_task & pair_validity & ~positives if self.ignore_same_task_negatives else torch.zeros_like(positives)
        negatives = pair_validity & ~positives & ~ignored
        labels = positives.to(dtype=logits.dtype)
        pair_loss = F.binary_cross_entropy_with_logits(logits.float(), labels.float(), reduction="none")
        sampled = sample_fixed_negative_mask(negatives, self.num_negatives)
        positive_loss = (pair_loss * positives).sum(1)
        sampled_count = sampled.sum(1).to(pair_loss.dtype)
        sampled_negative_loss = (pair_loss * sampled).sum(1)
        if self.num_negatives is None:
            negative_loss = sampled_negative_loss
        else:
            target = pair_loss.new_full(sampled_count.shape, float(self.num_negatives))
            negative_loss = torch.where(
                sampled_count > 0,
                sampled_negative_loss / sampled_count.clamp_min(1.0) * target,
                sampled_negative_loss,
            )
        row_loss = positive_loss + negative_loss
        valid_rows = positives.any(1)
        loss = (row_loss * valid_rows).sum() / valid_rows.sum().clamp_min(1)
        positive_loss_mean = (positive_loss * valid_rows).sum() / valid_rows.sum().clamp_min(1)
        negative_loss_mean = (negative_loss * valid_rows).sum() / valid_rows.sum().clamp_min(1)
        with torch.no_grad():
            detached_cosine = cosine.detach()
            positive_weight = positives.to(dtype=detached_cosine.dtype)
            negative_weight = negatives.to(dtype=detached_cosine.dtype)
            positive_similarity = (
                detached_cosine * positive_weight
            ).sum() / positive_weight.sum().clamp_min(1.0)
            negative_similarity = (
                detached_cosine * negative_weight
            ).sum() / negative_weight.sum().clamp_min(1.0)
        return {
            "loss": loss,
            "video_global": video_global,
            "action_global": action_global,
            "cosine_similarity": cosine,
            "positive_similarity": positive_similarity,
            "negative_similarity": negative_similarity,
            "positive_mask": positives,
            "pair_validity": pair_validity,
            "ignored_same_task_pairs": ignored.sum().to(loss.dtype),
            "positive_pairs": positives.sum().to(loss.dtype),
            "negative_pairs": negatives.sum().to(loss.dtype),
            "positive_loss": positive_loss_mean.detach(),
            "negative_loss": negative_loss_mean.detach(),
            "logit_scale_value": self.logit_scale.exp().clamp(max=100.0).detach(),
            "logit_bias_value": self.logit_bias.detach(),
            "video_to_action_recall_at_1": self._recall(cosine, positives, pair_validity, 1),
            "video_to_action_recall_at_5": self._recall(cosine, positives, pair_validity, 5),
            "action_to_video_recall_at_1": self._recall(cosine.T, positives.T, pair_validity.T, 1),
            "action_to_video_recall_at_5": self._recall(cosine.T, positives.T, pair_validity.T, 5),
        }
