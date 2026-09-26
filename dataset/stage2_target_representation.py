from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch


RIGHT_WRIST_SLICE = slice(96, 99)
LEFT_WRIST_SLICE = slice(258, 261)
SUPPORTED_FUTURE_WRIST_TARGET_MODES = {"absolute", "residual_to_actor", "camera_delta"}


def resolve_future_wrist_target_mode(value: Any) -> str:
    """标准化 Stage-2 future wrist target mode 配置值。"""
    if isinstance(value, Mapping):
        dataset_cfg = value.get("dataset", value)
        value = dataset_cfg.get("future_wrist_target_mode", "absolute")

    raw_mode = str(value or "absolute").strip().lower()
    aliases = {
        "absolute": "absolute",
        "abs": "absolute",
        "residual": "residual_to_actor",
        "residual_to_actor": "residual_to_actor",
        "relative_to_actor": "residual_to_actor",
        "actor_residual": "residual_to_actor",
        "camera_delta": "camera_delta",
        "camera_delta_d324_v1": "camera_delta",
    }
    mode = aliases.get(raw_mode)
    if mode is None:
        raise ValueError(
            "future_wrist_target_mode 必须是 "
            f"{sorted(SUPPORTED_FUTURE_WRIST_TARGET_MODES)} 之一，收到: {value!r}"
        )
    return mode


def clone_stats_dict(stats: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """复制统计量字典，确保数组值可安全原地修改。"""
    if stats is None:
        return None

    cloned: dict[str, Any] = {}
    for key, value in stats.items():
        if isinstance(value, (str, bool)):
            cloned[key] = value
        elif np.isscalar(value):
            cloned[key] = np.asarray(value)
        else:
            try:
                cloned[key] = np.asarray(value, dtype=np.float32).copy()
            except (ValueError, TypeError):
                # 非数值容器（如 dataset_paths: list[str]）原样保留
                cloned[key] = value
    return cloned


def _build_stats_view_from_keys(
    stats: Mapping[str, Any],
    *,
    mean_key: str,
    std_key: str,
) -> dict[str, Any] | None:
    if mean_key not in stats or std_key not in stats:
        return None

    view = clone_stats_dict(stats)
    if view is None:
        return None
    view["action_mean"] = np.asarray(stats[mean_key], dtype=np.float32).copy()
    view["action_std"] = np.asarray(stats[std_key], dtype=np.float32).copy()
    return view


def build_stage2_actor_proprio_stats(
    base_stats: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """返回 actor_proprio 的统计量视图。

    优先使用专用的 actor_proprio_mean/std；若不存在则回退到 action_mean/std。
    """
    if base_stats is None:
        return None

    dedicated = _build_stats_view_from_keys(
        base_stats,
        mean_key="actor_proprio_mean",
        std_key="actor_proprio_std",
    )
    if dedicated is not None:
        dedicated["actor_proprio_statistics_source"] = "actor_proprio_mean/std"
        return dedicated

    fallback = clone_stats_dict(base_stats)
    if fallback is not None:
        fallback["actor_proprio_statistics_source"] = "action_mean/std"
    return fallback


def build_stage2_target_stats(
    base_stats: Mapping[str, Any] | None,
    future_wrist_target_mode: Any,
) -> dict[str, Any] | None:
    """基于绝对量 stats 构造 Stage-2 目标动作统计量。

    优先使用 stats 文件中与当前模式匹配的专用 target_action_mean/std；
    若不存在，则退回到基于 action_mean/std 的兼容视图。

    当前仅改动 future wrist target 的语义：
    - ``absolute``: 完全沿用原始 absolute wrist 统计量
    - ``residual_to_actor``: fallback 路径下仅将 wrist mean 置零，其余维度沿用原统计量
    """
    if base_stats is None:
        return None

    mode = resolve_future_wrist_target_mode(future_wrist_target_mode)
    stats_declared_mode = resolve_future_wrist_target_mode(
        base_stats.get("future_wrist_target_mode", "absolute")
    )

    dedicated = _build_stats_view_from_keys(
        base_stats,
        mean_key="target_action_mean",
        std_key="target_action_std",
    )
    if dedicated is not None and stats_declared_mode == mode:
        dedicated["target_statistics_source"] = "target_action_mean/std"
        dedicated["future_wrist_target_mode"] = mode
        return dedicated

    target_stats = clone_stats_dict(base_stats)
    if target_stats is None:
        return None

    if "action_mean" not in target_stats or "action_std" not in target_stats:
        raise ValueError(
            "Stage-2 target stats 需要 action_mean/action_std，"
            f"收到键: {sorted(target_stats.keys())}"
        )

    if mode == "residual_to_actor":
        action_mean = np.asarray(target_stats["action_mean"], dtype=np.float32).copy()
        action_mean[RIGHT_WRIST_SLICE] = 0.0
        action_mean[LEFT_WRIST_SLICE] = 0.0
        target_stats["action_mean"] = action_mean
        target_stats["wrist_position_semantics"] = "residual-to-actor-wrist"

    target_stats["future_wrist_target_mode"] = mode
    target_stats["target_statistics_source"] = "action_mean/std_fallback"
    return target_stats


def _broadcast_actor_anchor(
    actor_proprio_abs: torch.Tensor,
    action_like: torch.Tensor,
) -> torch.Tensor:
    """将 actor 当前绝对状态扩展到和动作张量相同的批量/时间维。"""
    actor_anchor = actor_proprio_abs
    while actor_anchor.dim() < action_like.dim():
        actor_anchor = actor_anchor.unsqueeze(-2)
    return actor_anchor


def future_action_absolute_to_target(
    action_abs: torch.Tensor,
    actor_proprio_abs: torch.Tensor,
    future_wrist_target_mode: Any,
) -> torch.Tensor:
    """将 future action 从 absolute wrist 表示转换到目标表示。"""
    mode = resolve_future_wrist_target_mode(future_wrist_target_mode)
    action_target = action_abs.clone()
    if mode == "absolute":
        return action_target
    if mode == "camera_delta":
        raise ValueError(
            "camera_delta requires camera poses and must be derived by "
            "Stage2CrossCombinationDataset, not the wrist-only compatibility helper."
        )

    actor_anchor = _broadcast_actor_anchor(actor_proprio_abs, action_target)
    action_target[..., RIGHT_WRIST_SLICE] = (
        action_target[..., RIGHT_WRIST_SLICE] - actor_anchor[..., RIGHT_WRIST_SLICE]
    )
    action_target[..., LEFT_WRIST_SLICE] = (
        action_target[..., LEFT_WRIST_SLICE] - actor_anchor[..., LEFT_WRIST_SLICE]
    )
    return action_target


def future_action_target_to_absolute(
    action_target: torch.Tensor,
    actor_proprio_abs: torch.Tensor,
    future_wrist_target_mode: Any,
) -> torch.Tensor:
    """将 Stage-2 目标表示恢复成 absolute wrist 表示。"""
    mode = resolve_future_wrist_target_mode(future_wrist_target_mode)
    action_abs = action_target.clone()
    if mode == "absolute":
        return action_abs
    if mode == "camera_delta":
        raise ValueError(
            "camera_delta inversion requires camera poses; use "
            "dataset.camera_delta.camera_delta_d324_to_absolute."
        )

    actor_anchor = _broadcast_actor_anchor(actor_proprio_abs, action_abs)
    action_abs[..., RIGHT_WRIST_SLICE] = (
        action_abs[..., RIGHT_WRIST_SLICE] + actor_anchor[..., RIGHT_WRIST_SLICE]
    )
    action_abs[..., LEFT_WRIST_SLICE] = (
        action_abs[..., LEFT_WRIST_SLICE] + actor_anchor[..., LEFT_WRIST_SLICE]
    )
    return action_abs


def _stats_mean_std(
    stats: Mapping[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    if "action_mean" not in stats or "action_std" not in stats:
        raise ValueError(
            "z-score 归一化需要 action_mean/action_std，"
            f"收到键: {sorted(stats.keys())}"
        )

    mean = torch.as_tensor(stats["action_mean"], device=device, dtype=dtype)
    std = torch.as_tensor(stats["action_std"], device=device, dtype=dtype)
    return mean, std


def zscore_denormalize_action(
    action_norm: torch.Tensor,
    stats: Mapping[str, Any],
) -> torch.Tensor:
    """对 flat D324 z-score 动作做反归一化。"""
    mean, std = _stats_mean_std(stats, device=action_norm.device, dtype=action_norm.dtype)
    return action_norm * torch.clamp(std, min=1e-6) + mean


def zscore_normalize_action(
    action_abs: torch.Tensor,
    stats: Mapping[str, Any],
) -> torch.Tensor:
    """对 flat D324 动作做 z-score 归一化。"""
    mean, std = _stats_mean_std(stats, device=action_abs.device, dtype=action_abs.dtype)
    return (action_abs - mean) / torch.clamp(std, min=1e-6)


def future_action_target_norm_to_absolute_norm(
    action_target_norm: torch.Tensor,
    actor_proprio_norm: torch.Tensor,
    *,
    actor_stats: Mapping[str, Any],
    target_stats: Mapping[str, Any],
    future_wrist_target_mode: Any,
) -> torch.Tensor:
    """将模型输出的 target-normalized future action 恢复成 absolute-normalized。"""
    mode = resolve_future_wrist_target_mode(future_wrist_target_mode)
    if mode == "absolute":
        return action_target_norm.clone()

    action_target = zscore_denormalize_action(action_target_norm, target_stats)
    actor_proprio_abs = zscore_denormalize_action(actor_proprio_norm, actor_stats)
    action_abs = future_action_target_to_absolute(
        action_target,
        actor_proprio_abs,
        mode,
    )
    return zscore_normalize_action(action_abs, actor_stats)
