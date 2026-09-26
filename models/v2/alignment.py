"""Stage-1 视频—动作全局对齐与匹配头。"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedMAPPool(nn.Module):
    """用单个可学习 query 对变长 token 序列进行带 mask 的注意力池化。"""

    def __init__(self, dim: int, *, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.output_norm = nn.LayerNorm(dim)
        nn.init.normal_(self.query, std=0.02)

    def forward(
        self,
        tokens: torch.Tensor,
        validity: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if validity is None:
            valid = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
        else:
            valid = validity.to(device=tokens.device).bool()
            if valid.shape != tokens.shape[:2]:
                raise ValueError(
                    f"MAP validity 必须为 {tuple(tokens.shape[:2])}，实际为 {tuple(valid.shape)}"
                )
        row_valid = valid.any(dim=1)
        safe_valid = torch.where(row_valid[:, None], valid, torch.ones_like(valid))
        context = tokens * valid.unsqueeze(-1).to(tokens.dtype)
        query = self.query.to(dtype=tokens.dtype).expand(tokens.shape[0], -1, -1)
        pooled, _ = self.attn(
            query=self.query_norm(query),
            key=self.context_norm(context),
            value=self.context_norm(context),
            key_padding_mask=~safe_valid,
            need_weights=False,
        )
        pooled = self.output_norm(pooled[:, 0])
        pooled = pooled * row_valid.unsqueeze(-1).to(pooled.dtype)
        return pooled, row_valid


def explicit_equivalence_mask(
    equivalence_ids: Optional[Sequence[object]],
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """仅把显式且非空的等价标识转成 pair mask；不会使用 task_id 推断。"""
    if equivalence_ids is None:
        return torch.zeros(batch_size, batch_size, device=device, dtype=torch.bool)
    if len(equivalence_ids) != batch_size:
        raise ValueError(f"equivalence_ids 长度应为 {batch_size}，实际为 {len(equivalence_ids)}")
    return _matching_nonempty_labels(equivalence_ids, batch_size=batch_size, device=device)


def matching_nonempty_id_mask(
    ids: Optional[Sequence[object]],
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """返回非空且相同 ID 的非对角 pair mask。"""
    if ids is None:
        return torch.zeros(batch_size, batch_size, device=device, dtype=torch.bool)
    if len(ids) != batch_size:
        raise ValueError(f"pair ids 长度应为 {batch_size}，实际为 {len(ids)}")
    return _matching_nonempty_labels(ids, batch_size=batch_size, device=device)


def _matching_nonempty_labels(
    ids: Sequence[object],
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Encode Python IDs once, then construct the pair mask in one broadcast."""
    vocabulary: dict[str, int] = {}
    labels: list[int] = []
    for value in ids:
        if value in (None, ""):
            labels.append(-1)
            continue
        normalized = str(value)
        labels.append(vocabulary.setdefault(normalized, len(vocabulary)))
    encoded = torch.tensor(labels, device=device, dtype=torch.long)
    matches = encoded[:, None].eq(encoded[None, :]) & encoded[:, None].ge(0)
    return matches & ~torch.eye(batch_size, device=device, dtype=torch.bool)


def sample_fixed_negative_mask(legal_mask: torch.Tensor, num_negatives: Optional[int]) -> torch.Tensor:
    """逐行无放回采样固定数量负样本；候选不足时保留全部候选。"""
    if legal_mask.dim() != 2:
        raise ValueError(f"legal_mask 必须为二维矩阵，实际 shape={tuple(legal_mask.shape)}")
    if num_negatives is None:
        return legal_mask.clone()
    target = int(num_negatives)
    if target <= 0:
        raise ValueError("num_negatives 必须大于 0")
    sampled = torch.zeros_like(legal_mask)
    for row in range(legal_mask.shape[0]):
        candidates = torch.nonzero(legal_mask[row], as_tuple=False).flatten()
        if candidates.numel() <= target:
            sampled[row, candidates] = True
            continue
        chosen = candidates[torch.randperm(candidates.numel(), device=candidates.device)[:target]]
        sampled[row, chosen] = True
    return sampled


class SigLIPVideoActionAlignment(nn.Module):
    """双塔 MAP pooling 与 SigLIP-style pairwise sigmoid 对齐。"""

    def __init__(
        self,
        dim: int,
        *,
        projection_dim: Optional[int] = None,
        num_heads: int = 8,
        dropout: float = 0.0,
        logit_scale_init: float = 10.0,
        logit_bias_init: float = -10.0,
        num_negatives: Optional[int] = None,
        ignore_same_task_negatives: bool = False,
    ):
        super().__init__()
        if num_negatives is not None and int(num_negatives) <= 0:
            raise ValueError("num_negatives 必须大于 0，或设为 None 使用全部合法负样本")
        out_dim = int(projection_dim or dim)
        self.logit_scale_init = float(logit_scale_init)
        self.logit_bias_init = float(logit_bias_init)
        self.num_negatives = None if num_negatives is None else int(num_negatives)
        self.ignore_same_task_negatives = bool(ignore_same_task_negatives)
        self.video_pool = MaskedMAPPool(dim, num_heads=num_heads, dropout=dropout)
        self.action_pool = MaskedMAPPool(dim, num_heads=num_heads, dropout=dropout)
        self.video_projection = nn.Linear(dim, out_dim)
        self.action_projection = nn.Linear(dim, out_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(max(self.logit_scale_init, 1e-6))))
        self.logit_bias = nn.Parameter(torch.tensor(self.logit_bias_init))

    @torch.no_grad()
    def reset_logit_parameters(self) -> None:
        """按当前配置重置温度与偏置，供新训练和显式 resume 重置共用。"""
        self.logit_scale.fill_(math.log(max(self.logit_scale_init, 1e-6)))
        self.logit_bias.fill_(self.logit_bias_init)

    @staticmethod
    def _recall_at_k(
        similarities: torch.Tensor,
        positives: torch.Tensor,
        pair_validity: torch.Tensor,
        *,
        k: int,
    ) -> torch.Tensor:
        row_valid = positives.any(dim=1) & pair_validity.any(dim=1)
        if not row_valid.any():
            return similarities.new_zeros(())
        scores = similarities.masked_fill(~pair_validity, -torch.inf)
        topk = scores.topk(min(k, scores.shape[1]), dim=1).indices
        hits = torch.gather(positives, dim=1, index=topk).any(dim=1)
        return hits[row_valid].float().mean()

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
        video_global, video_row_valid = self.video_pool(video_tokens, video_validity)
        action_global, action_row_valid = self.action_pool(action_tokens, action_validity)
        video_global = F.normalize(self.video_projection(video_global), dim=-1, eps=1e-6)
        action_global = F.normalize(self.action_projection(action_global), dim=-1, eps=1e-6)
        cosine = video_global @ action_global.transpose(0, 1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * cosine + self.logit_bias

        batch_size = cosine.shape[0]
        pair_validity = video_row_valid[:, None] & action_row_valid[None, :]
        positives = torch.eye(batch_size, device=cosine.device, dtype=torch.bool)
        equivalence_mask = explicit_equivalence_mask(
            equivalence_ids,
            batch_size=batch_size,
            device=cosine.device,
        )
        positives |= equivalence_mask
        positives &= pair_validity
        same_task_mask = (
            matching_nonempty_id_mask(task_ids, batch_size=batch_size, device=cosine.device)
            if self.ignore_same_task_negatives
            else torch.zeros_like(pair_validity)
        )
        ignored_same_task = same_task_mask & pair_validity & ~positives
        negative_candidates = pair_validity & ~positives & ~ignored_same_task
        sampled_negatives = sample_fixed_negative_mask(negative_candidates, self.num_negatives)
        labels = positives.to(dtype=logits.dtype)
        pair_loss = F.binary_cross_entropy_with_logits(logits.float(), labels.float(), reduction="none")
        positive_loss = (pair_loss * positives.to(dtype=pair_loss.dtype)).sum(dim=1)
        sampled_negative_f = sampled_negatives.to(dtype=pair_loss.dtype)
        sampled_negative_count = sampled_negative_f.sum(dim=1)
        sampled_negative_loss = (pair_loss * sampled_negative_f).sum(dim=1)
        if self.num_negatives is None:
            effective_negative_count = sampled_negative_count
            negative_loss = sampled_negative_loss
        else:
            # 候选少于 K 时不重复抽取同一个 pair，而是把合法负样本均值按 K 加权，
            # 从而保持不同动态 batch 的负样本梯度尺度一致。
            target = pair_loss.new_full(sampled_negative_count.shape, float(self.num_negatives))
            effective_negative_count = torch.where(sampled_negative_count > 0, target, target.new_zeros(()))
            negative_loss = torch.where(
                sampled_negative_count > 0,
                sampled_negative_loss / sampled_negative_count.clamp_min(1.0) * target,
                sampled_negative_loss,
            )
        valid_rows = positives.any(dim=1)
        row_loss = positive_loss + negative_loss
        loss = (row_loss * valid_rows.to(row_loss.dtype)).sum() / valid_rows.sum().clamp_min(1)

        equivalence_valid = equivalence_mask & pair_validity
        if equivalence_ids is None:
            equivalence_id_coverage = loss.new_zeros(())
        else:
            nonempty = sum(value not in (None, "") for value in equivalence_ids)
            equivalence_id_coverage = loss.new_tensor(nonempty / max(batch_size, 1))
        valid_row_count = valid_rows.sum().to(dtype=loss.dtype)
        negative_pairs = negative_candidates.sum().to(dtype=loss.dtype)
        sampled_negative_pairs = sampled_negatives.sum().to(dtype=loss.dtype)
        effective_negative_pairs = effective_negative_count.sum().to(dtype=loss.dtype)

        return {
            "loss": loss,
            "video_global": video_global,
            "action_global": action_global,
            "cosine_similarity": cosine,
            "logits": logits,
            "positive_mask": positives,
            "pair_validity": pair_validity,
            "negative_candidate_mask": negative_candidates,
            "sampled_negative_mask": sampled_negatives,
            "loss_pair_validity": positives | sampled_negatives,
            "video_row_validity": video_row_valid,
            "action_row_validity": action_row_valid,
            "positive_pairs": positives.sum().to(dtype=loss.dtype),
            "negative_pairs": negative_pairs,
            "valid_rows": valid_row_count,
            "negative_pairs_per_valid_row": negative_pairs / valid_row_count.clamp_min(1.0),
            "sampled_negative_pairs": sampled_negative_pairs,
            "sampled_negative_pairs_per_valid_row": sampled_negative_pairs / valid_row_count.clamp_min(1.0),
            "effective_negative_pairs_per_valid_row": effective_negative_pairs / valid_row_count.clamp_min(1.0),
            "target_negative_pairs_per_row": loss.new_tensor(float(self.num_negatives or 0)),
            "ignored_same_task_pairs": ignored_same_task.sum().to(dtype=loss.dtype),
            "equivalent_positive_pairs": equivalence_valid.sum().to(dtype=loss.dtype),
            "equivalence_id_coverage": equivalence_id_coverage,
            "logit_scale_value": scale.detach().to(dtype=loss.dtype),
            "logit_bias_value": self.logit_bias.detach().to(dtype=loss.dtype),
            "video_to_action_recall_at_1": self._recall_at_k(cosine, positives, pair_validity, k=1),
            "video_to_action_recall_at_5": self._recall_at_k(cosine, positives, pair_validity, k=5),
            "action_to_video_recall_at_1": self._recall_at_k(
                cosine.transpose(0, 1), positives.transpose(0, 1), pair_validity.transpose(0, 1), k=1
            ),
            "action_to_video_recall_at_5": self._recall_at_k(
                cosine.transpose(0, 1), positives.transpose(0, 1), pair_validity.transpose(0, 1), k=5
            ),
        }


class VideoActionMatchingHead(nn.Module):
    """对融合后的完整演示表示执行 matched/unmatched 二分类。"""

    def __init__(self, dim: int, *, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.pool = MaskedMAPPool(dim, num_heads=num_heads, dropout=dropout)
        self.classifier = nn.Linear(dim, 1)

    def forward(
        self,
        fused_tokens: torch.Tensor,
        validity: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, row_valid = self.pool(fused_tokens, validity)
        return self.classifier(pooled).squeeze(-1), row_valid


def sample_similarity_weighted_negatives(
    similarities: torch.Tensor,
    legal_mask: torch.Tensor,
    *,
    top_k: int,
    temperature: float,
    random_only: bool,
) -> torch.Tensor:
    """逐行从合法候选中采一个负样本；无候选的行返回 -1。"""
    if similarities.shape != legal_mask.shape:
        raise ValueError("similarities 与 legal_mask 形状必须一致")
    sampled = torch.full(
        (similarities.shape[0],),
        -1,
        device=similarities.device,
        dtype=torch.long,
    )
    detached = similarities.detach().float()
    for row in range(similarities.shape[0]):
        candidates = torch.nonzero(legal_mask[row], as_tuple=False).flatten()
        if candidates.numel() == 0:
            continue
        if random_only:
            chosen = candidates[torch.randint(candidates.numel(), (1,), device=candidates.device)]
        else:
            # top_k<=0 表示按 ALBEF 风格从所有合法 batch negatives 中按相似度采样。
            count = (
                int(candidates.numel())
                if int(top_k) <= 0
                else min(int(top_k), int(candidates.numel()))
            )
            candidate_scores = detached[row, candidates]
            top_positions = candidate_scores.topk(count).indices
            top_candidates = candidates[top_positions]
            probs = torch.softmax(detached[row, top_candidates] / max(float(temperature), 1e-6), dim=0)
            chosen = top_candidates[torch.multinomial(probs, num_samples=1)]
        sampled[row] = chosen.reshape(())
    return sampled


def binary_ranking_auc(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """以正负 logit 两两排序计算无依赖的二分类 AUROC。"""
    positive = logits[labels > 0.5]
    negative = logits[labels <= 0.5]
    if positive.numel() == 0 or negative.numel() == 0:
        return logits.new_zeros(())
    comparisons = positive[:, None] - negative[None, :]
    return ((comparisons > 0).float() + 0.5 * (comparisons == 0).float()).mean()
