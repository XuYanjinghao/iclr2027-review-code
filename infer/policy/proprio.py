"""Proprioception conversion helpers for policy inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def as_float32_vector(values: list[float] | np.ndarray, *, target_dim: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if target_dim is None:
        return arr
    if arr.size < target_dim:
        arr = np.pad(arr, (0, target_dim - arr.size))
    elif arr.size > target_dim:
        arr = arr[:target_dim]
    return arr.astype(np.float32, copy=False)


def load_stats(stats_path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not stats_path:
        return None
    path = Path(stats_path)
    if not path.exists():
        raise FileNotFoundError(f"stats file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def stats_are_relative_quantile(stats: Optional[Dict[str, Any]]) -> bool:
    if not stats:
        return False
    return (
        stats.get("statistics_version") == "relative_quantile_v1"
        or stats.get("normalization") == "quantile"
        or stats.get("representation") == "relative_to_anchor"
        or ("action_q01" in stats and "action_q99" in stats)
    )


def require_legacy_stage2_stats(stats: Optional[Dict[str, Any]], *, stats_path: Optional[str] = None) -> None:
    """Reject v2 relative-quantile stats on the legacy Stage-2 inference path."""
    if not stats_are_relative_quantile(stats):
        return
    location = f" ({stats_path})" if stats_path else ""
    raise ValueError(
        "Legacy stage2 runner/infer_stage2 cannot denormalize relative-quantile "
        f"action stats{location}. These stats encode actions relative to the current "
        "actor anchor and must be inverted with dataset.action_preprocessing."
        "action_norm_to_absolute(..., anchor_state=...). Use runner mode 'v2_stage2' "
        "for configs/train/v2_stage2_latent_policy.yaml and "
        "dataset/action_normalizer_relative_quantile.json."
    )


def normalize_actor_proprio(proprio: np.ndarray, stats: Optional[Dict[str, Any]]) -> np.ndarray:
    """Normalize actor proprio for Stage-2 inference when stats are available."""
    if stats is None:
        return proprio.astype(np.float32, copy=False)

    try:
        from dataset.stage2_target_representation import (
            build_stage2_actor_proprio_stats,
            zscore_normalize_action,
        )

        actor_stats = build_stage2_actor_proprio_stats(stats)
        x = torch.as_tensor(proprio, dtype=torch.float32).reshape(1, -1)
        y = zscore_normalize_action(x, actor_stats)
        return y.reshape(-1).detach().cpu().numpy().astype(np.float32)
    except Exception:
        mean = stats.get("action_mean")
        std = stats.get("action_std")
        if mean is None or std is None:
            return proprio.astype(np.float32, copy=False)
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(-1)
        std_arr = np.asarray(std, dtype=np.float32).reshape(-1)
        dim = min(proprio.size, mean_arr.size, std_arr.size)
        out = proprio.astype(np.float32, copy=True)
        out[:dim] = (out[:dim] - mean_arr[:dim]) / np.maximum(std_arr[:dim], 1e-6)
        return out
