"""Loss and mask helpers for v2 modules."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def expand_valid_mask(valid_mask: Optional[torch.Tensor], target_dim: int) -> Optional[torch.Tensor]:
    """Expand frame/hand/DoF masks to a per-DoF mask."""
    if valid_mask is None:
        return None
    mask = valid_mask.float()
    if mask.dim() == 2:
        return mask.unsqueeze(-1).expand(*mask.shape, target_dim)
    if mask.dim() == 3:
        if mask.shape[-1] == target_dim:
            return mask
        if mask.shape[-1] == 2 and target_dim % 2 == 0:
            half_dim = target_dim // 2
            return torch.cat(
                [
                    mask[..., 0:1].expand(*mask.shape[:-1], half_dim),
                    mask[..., 1:2].expand(*mask.shape[:-1], half_dim),
                ],
                dim=-1,
            )
        if mask.shape[-1] == 1:
            return mask.expand(*mask.shape[:-1], target_dim)
    raise ValueError(f"Cannot expand valid_mask.shape={tuple(mask.shape)} to {target_dim}")


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    err = (pred.float() - target.float()) ** 2
    if mask is None:
        return err.mean()
    mask_f = mask.float().to(device=err.device)
    if mask_f.ndim == err.ndim - 1 and mask_f.shape == err.shape[:-1]:
        mask_f = mask_f.unsqueeze(-1)
    try:
        mask_f = torch.broadcast_to(mask_f, err.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"mask.shape={tuple(mask.shape)} cannot broadcast to error.shape={tuple(err.shape)}"
        ) from exc
    return (err * mask_f).sum() / mask_f.sum().clamp_min(1e-8)


def masked_smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    beta: float = 1.0,
) -> torch.Tensor:
    """在有效动作维度上计算 SmoothL1，空 mask 时安全返回零。"""
    err = F.smooth_l1_loss(pred.float(), target.float(), reduction="none", beta=float(beta))
    if mask is None:
        return err.mean()
    mask_f = mask.float().to(device=err.device)
    if mask_f.ndim == err.ndim - 1 and mask_f.shape == err.shape[:-1]:
        mask_f = mask_f.unsqueeze(-1)
    try:
        mask_f = torch.broadcast_to(mask_f, err.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"mask.shape={tuple(mask.shape)} cannot broadcast to error.shape={tuple(err.shape)}"
        ) from exc
    return (err * mask_f).sum() / mask_f.sum().clamp_min(1e-8)


def temporal_velocity_smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """比较相邻帧动作速度，并避免跨 padding 边界计算损失。"""
    if pred.shape[1] < 2:
        return pred.new_zeros(())
    pred_delta = pred[:, 1:] - pred[:, :-1]
    target_delta = target[:, 1:] - target[:, :-1]
    if valid_mask is None:
        return F.smooth_l1_loss(pred_delta.float(), target_delta.float())
    mask = valid_mask.float().to(device=pred.device)
    if mask.dim() == 2:
        mask = mask.unsqueeze(-1)
    pair_mask = mask[:, 1:] * mask[:, :-1]
    if pair_mask.shape[-1] == 1 and pred_delta.shape[-1] != 1:
        pair_mask = pair_mask.expand_as(pred_delta)
    return masked_smooth_l1(pred_delta, target_delta, pair_mask)


def temporal_smooth_loss(
    pred: torch.Tensor,
    target: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if pred.shape[1] < 2:
        return pred.new_zeros(())
    pred_delta = pred[:, 1:] - pred[:, :-1]
    if target is None:
        err = pred_delta.float() ** 2
    else:
        target_delta = target[:, 1:] - target[:, :-1]
        err = (pred_delta.float() - target_delta.float()) ** 2
    if valid_mask is None:
        return err.mean()
    mask = valid_mask.float().to(device=err.device)
    if mask.dim() == 2:
        mask = mask.unsqueeze(-1)
    pair_mask = mask[:, 1:] * mask[:, :-1]
    if pair_mask.shape[-1] == 1 and err.shape[-1] != 1:
        pair_mask = pair_mask.expand_as(err)
    return (err * pair_mask).sum() / pair_mask.sum().clamp_min(1e-8)
