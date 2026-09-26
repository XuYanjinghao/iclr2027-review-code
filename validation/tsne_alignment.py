#!/usr/bin/env python
"""人类/灵巧手表征对齐的 t-SNE 可视化脚本。

脚本对比 raw action 空间和 v2 编码器空间，目标和 UniT 页面中的
Representation Alignment 面板一致：raw action 应该暴露跨 embodiment 分布差异，
而视觉锚定后的 latent/token 表征应更接近共享流形。

支持三类输入：

1. 直接读取 LeRobot 风格 processed 目录中的 parquet action。
2. 读取 NPZ/PT/PTH 中预打包的 action/actions、valid_mask、visual_features。
3. 若配置启用 data.visual_feature_cache，则必须读到离线 V-JEPA 特征；
   未启用时才会用零视觉 token 占位。

示例：
    python validation/tsne_alignment.py \
        --vis_config configs/train/tsne_alignment.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

_mpl_config_dir = os.environ.get("MPLCONFIGDIR")
if not _mpl_config_dir or not os.access(_mpl_config_dir, os.W_OK):
    os.environ["MPLCONFIGDIR"] = "/tmp/dex_matplotlib_cache"
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.common.config import build_model_from_config, load_config, validate_experiment_config
from dataset.action_preprocessing import make_processed_action_sample, validate_action_normalizer_stats
from dataset.temporal_sampling import normalize_temporal_sampling_config
from dataset.vjepa_feature_cache import (
    build_vjepa_feature_metadata,
    normalize_visual_feature_cache_config,
    with_visual_feature_cache_namespace,
    validate_vjepa_feature_metadata,
    vjepa_feature_cache_path,
)

FEATURE_ALIASES = {
    "z_action": "action_tokens",
    "z_intent": "fused_tokens",
    "unit_tokens": "fused_tokens",
    "encoded_tokens": "fused_tokens",
}
SUPPORTED_FEATURES = {
    "fused_tokens",
    "visual_tokens",
    "action_tokens",
    "action_global",
    *FEATURE_ALIASES.keys(),
}
CANONICAL_FEATURES = {"fused_tokens", "visual_tokens", "action_tokens", "action_global"}


@dataclass
class Sample:
    action: np.ndarray
    valid_mask: np.ndarray | None
    visual_features: np.ndarray | None
    domain: str
    task_id: str
    source: str
    vision_attention_mask: np.ndarray | None = None
    camera_valid_mask: np.ndarray | None = None
    visual_cache_path: str | None = None
    parquet_path: str | None = None
    dataset_root_path: str | None = None
    episode_index: int | None = None


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _load_optional_config(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    config_path = _resolve_path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Visualization config not found: {config_path}")
    return load_config(config_path)


def _get_nested(mapping: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    current: Any = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _arg_or_config(cli_value: Any, config: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    if cli_value is not None:
        return cli_value
    value = _get_nested(config, keys, default)
    return default if value is None else value


def _coerce_bool(value: Any, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "y", "1", "on"}:
            return True
        if normalized in {"false", "no", "n", "0", "off"}:
            return False
        if normalized == "flase":
            print(f"[warn] {name} 写成了 'flase'，已按 false 处理；建议改成 false。")
            return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _as_path_list(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        return [str(value)]
    return [str(item) for item in value]


def _normalize_feature_name(feature: str) -> str:
    canonical = FEATURE_ALIASES.get(feature, feature)
    if canonical not in CANONICAL_FEATURES:
        raise ValueError(f"Unsupported feature={feature!r}; expected one of {sorted(SUPPORTED_FEATURES)}")
    if canonical != feature:
        print(f"[info] feature alias {feature!r} -> {canonical!r}")
    return canonical


def _prepare_model_config(cfg: dict[str, Any], *, allow_missing_visual_weights: bool) -> dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    if allow_missing_visual_weights:
        visual_cfg = (
            cfg.setdefault("model", {})
            .setdefault("intent_encoder", {})
            .setdefault("visual_encoder", {})
        )
        visual_cfg["allow_missing_weights"] = True
    return cfg


def _as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _candidate_key(mapping: dict[str, Any], names: Iterable[str]) -> str | None:
    for name in names:
        if name in mapping:
            return name
    return None


def _pad_or_trim_last_dim(array: np.ndarray, target_dim: int, *, fill_value: float = 0.0) -> np.ndarray:
    if array.shape[-1] == target_dim:
        return array
    if array.shape[-1] > target_dim:
        return array[..., :target_dim]
    pad_width = [(0, 0)] * array.ndim
    pad_width[-1] = (0, target_dim - array.shape[-1])
    return np.pad(array, pad_width, constant_values=fill_value)


def _load_preprocess_stats(path: str | None, action_dim: int) -> dict[str, Any] | None:
    if not path:
        return None
    stats_path = _resolve_path(path)
    if not stats_path.exists():
        print(f"[warn] preprocess stats not found: {stats_path}")
        return None
    with stats_path.open("r", encoding="utf-8") as fp:
        stats = json.load(fp)
    if "action_q01" in stats and "action_q99" in stats:
        return {
            "kind": "relative_quantile",
            "path": str(stats_path),
            "stats": validate_action_normalizer_stats(stats),
        }
    if "action_mean" in stats and "action_std" in stats:
        mean = np.asarray(stats["action_mean"], dtype=np.float32)
        std = np.asarray(stats["action_std"], dtype=np.float32)
        mean = _pad_or_trim_last_dim(mean, action_dim)
        std = _pad_or_trim_last_dim(std, action_dim)
        std = np.maximum(std, 1e-6)
        return {"kind": "mean_std", "path": str(stats_path), "mean": mean, "std": std}
    print(f"[warn] preprocess stats missing action_mean/action_std or action_q01/action_q99: {stats_path}")
    return None


def _normalize_action(
    action: np.ndarray,
    valid_mask: np.ndarray | None,
    stats: dict[str, Any] | None,
) -> np.ndarray:
    action = action.astype(np.float32, copy=False)
    if stats is None:
        return action
    if stats["kind"] == "mean_std":
        return (action - stats["mean"]) / stats["std"]
    if stats["kind"] == "relative_quantile":
        processed = make_processed_action_sample(action, valid_mask, stats["stats"])
        return processed["action_norm"].astype(np.float32, copy=False)
    raise ValueError(f"Unsupported action stats kind: {stats['kind']!r}")


def _infer_valid_mask(action: np.ndarray, valid_mask: np.ndarray | None, action_dim: int) -> np.ndarray:
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=np.float32)
        if valid_mask.ndim == 1:
            valid_mask = np.broadcast_to(valid_mask[None, :], action.shape).copy()
        valid_mask = _pad_or_trim_last_dim(valid_mask, action_dim)
        if valid_mask.shape[0] != action.shape[0]:
            valid_mask = _resize_sequence_np(valid_mask, action.shape[0])
        return valid_mask.astype(np.float32, copy=False)

    mask = (np.abs(action) > 1e-8).astype(np.float32)
    if mask.shape[-1] == 324:
        left = (mask[:, :162].sum(axis=1, keepdims=True) > 0).astype(np.float32)
        right = (mask[:, 162:].sum(axis=1, keepdims=True) > 0).astype(np.float32)
        return np.concatenate([np.repeat(left, 162, axis=1), np.repeat(right, 162, axis=1)], axis=1)
    return np.ones_like(action, dtype=np.float32)


def _resize_sequence_np(x: np.ndarray, length: int) -> np.ndarray:
    if x.shape[0] == length:
        return x
    tensor = torch.from_numpy(x.astype(np.float32)).transpose(0, 1).unsqueeze(0)
    resized = F.interpolate(tensor, size=length, mode="linear", align_corners=False)
    return resized.squeeze(0).transpose(0, 1).numpy()


def _window_or_resize(action: np.ndarray, valid_mask: np.ndarray | None, obs_steps: int) -> tuple[np.ndarray, np.ndarray | None]:
    if action.shape[0] == obs_steps:
        return action, valid_mask
    if action.shape[0] > obs_steps:
        start = max(0, (action.shape[0] - obs_steps) // 2)
        end = start + obs_steps
        return action[start:end], None if valid_mask is None else valid_mask[start:end]
    action = _resize_sequence_np(action, obs_steps)
    valid_mask = None if valid_mask is None else _resize_sequence_np(valid_mask, obs_steps)
    if valid_mask is not None:
        valid_mask = (valid_mask > 0.5).astype(np.float32)
    return action, valid_mask


def _read_actions_from_parquet(parquet_path: Path) -> list[tuple[np.ndarray, np.ndarray | None, int]]:
    try:
        import pyarrow.parquet as pq

        schema_names = pq.read_schema(parquet_path).names
        columns = [
            name
            for name in schema_names
            if name in {"episode_index", "frame_index", "observation.state", "action", "valid_mask"}
            or name.startswith("observation.state.")
            or name.startswith("observation.valid_mask.")
        ]
    except (ImportError, OSError):
        columns = None
    df = pd.read_parquet(parquet_path, columns=columns)
    if "episode_index" not in df.columns:
        df = df.copy()
        df["episode_index"] = 0
    if "frame_index" in df.columns:
        df = df.sort_values(["episode_index", "frame_index"])

    state_cols = [c for c in df.columns if c.startswith("observation.state.")]
    mask_cols = [c for c in df.columns if c.startswith("observation.valid_mask.")]
    out: list[tuple[np.ndarray, np.ndarray | None, int]] = []
    for ep_idx, ep_df in df.groupby("episode_index", sort=False):
        if "observation.state" in ep_df.columns:
            action = np.stack(ep_df["observation.state"].values).astype(np.float32)
        elif "action" in ep_df.columns and len(state_cols) == 0:
            action = np.stack(ep_df["action"].values).astype(np.float32)
        elif state_cols:
            state_cols_sorted = sorted(state_cols, key=lambda c: int(c.rsplit(".", 1)[-1]))
            action = ep_df[state_cols_sorted].to_numpy(dtype=np.float32)
        else:
            continue

        valid_mask = None
        if "valid_mask" in ep_df.columns:
            valid_mask = np.stack(ep_df["valid_mask"].values).astype(np.float32)
        elif mask_cols:
            mask_cols_sorted = sorted(mask_cols, key=lambda c: int(c.rsplit(".", 1)[-1]))
            valid_mask = ep_df[mask_cols_sorted].to_numpy(dtype=np.float32)
        out.append((action, valid_mask, int(ep_idx)))
    return out


def _task_id_from_parquet(parquet_path: Path) -> str:
    for parent in parquet_path.parents:
        if parent.name == "data":
            return parent.parent.name
        if parent.name.startswith("task_"):
            return parent.name
    return parquet_path.parent.name


def _dataset_path_from_parquet(parquet_path: Path) -> Path:
    for parent in parquet_path.parents:
        if parent.name == "data":
            return parent.parent
    return parquet_path.parent


def _make_visual_cache_context(
    *,
    cache_cfg_raw: dict[str, Any],
    common_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
    visual_cfg: dict[str, Any],
) -> dict[str, Any] | None:
    cache_cfg_raw = dict(cache_cfg_raw)
    if "enabled" in cache_cfg_raw:
        cache_cfg_raw["enabled"] = _coerce_bool(cache_cfg_raw["enabled"], name="data.visual_feature_cache.enabled")
    if "strict_metadata" in cache_cfg_raw:
        cache_cfg_raw["strict_metadata"] = _coerce_bool(
            cache_cfg_raw["strict_metadata"],
            name="data.visual_feature_cache.strict_metadata",
        )
    cache_cfg = normalize_visual_feature_cache_config(
        with_visual_feature_cache_namespace(
            cache_cfg_raw,
            visual_cfg,
            project_root=PROJECT_ROOT,
        ),
        project_root=PROJECT_ROOT,
    )
    if not cache_cfg["enabled"]:
        return None
    return {
        "cache_cfg": cache_cfg,
        "camera_names": list(data_cfg.get("camera_names", visual_cfg.get("camera_names", ["first_person"]))),
        "temporal_sampling": normalize_temporal_sampling_config(data_cfg.get("temporal_sampling")),
        "image_size": int(common_cfg.get("image_size", visual_cfg.get("image_size", 224))),
        "sparse_sample_rate": int(data_cfg.get("sparse_sample_rate", 1)),
        "max_episode_frames": int(data_cfg.get("max_episode_frames", 0)),
    }


def _load_cached_visual_features(
    *,
    cache_context: dict[str, Any] | None,
    parquet_path: Path,
    dataset_root_path: Path,
    episode_index: int,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, str | None]:
    if cache_context is None:
        return None, None, None, None

    cache_cfg = cache_context["cache_cfg"]
    dataset_path = _dataset_path_from_parquet(parquet_path)
    cache_path = _cached_visual_cache_path(
        cache_context=cache_context,
        parquet_path=parquet_path,
        dataset_root_path=dataset_root_path,
        episode_index=episode_index,
    )
    if not cache_path.exists():
        raise FileNotFoundError(
            "缺少离线 V-JEPA 特征缓存: "
            f"{cache_path}. 请确认 configs/train/tsne_alignment.yaml 使用 cached 配置，"
            "并先运行 scripts/precompute_vjepa_features.py。"
        )

    return (*_load_cached_visual_payload(cache_context, cache_path, dataset_path, episode_index), str(cache_path))


def _cached_visual_cache_path(
    *,
    cache_context: dict[str, Any],
    parquet_path: Path,
    dataset_root_path: Path,
    episode_index: int,
) -> Path:
    cache_cfg = cache_context["cache_cfg"]
    dataset_path = _dataset_path_from_parquet(parquet_path)
    return vjepa_feature_cache_path(
        cache_cfg["cache_dir"],
        dataset_path=dataset_path,
        episode_index=episode_index,
        feature_format=cache_cfg["format"],
        cache_layout=cache_cfg["cache_layout"],
        dataset_root_path=dataset_root_path,
    )


def _load_cached_visual_payload(
    cache_context: dict[str, Any],
    cache_path: Path,
    dataset_path: Path,
    episode_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cache_cfg = cache_context["cache_cfg"]
    payload = torch.load(cache_path, map_location="cpu")
    if not isinstance(payload, dict) or "features" not in payload:
        raise ValueError(f"V-JEPA feature cache payload invalid: {cache_path}")

    expected_metadata = build_vjepa_feature_metadata(
        dataset_path=dataset_path,
        episode_index=episode_index,
        camera_names=cache_context["camera_names"],
        temporal_sampling=cache_context["temporal_sampling"],
        image_size=cache_context["image_size"],
        sparse_sample_rate=cache_context["sparse_sample_rate"],
        max_episode_frames=cache_context["max_episode_frames"],
        feature_format=cache_cfg["format"],
    )
    validate_vjepa_feature_metadata(
        payload.get("metadata"),
        expected_metadata,
        strict=bool(cache_cfg["strict_metadata"]),
    )

    features = payload["features"]
    if not isinstance(features, torch.Tensor):
        raise ValueError(f"V-JEPA features must be a tensor: {cache_path}")
    if features.dim() == 5 and features.shape[0] == 1:
        features = features.squeeze(0)
    if features.dim() != 4:
        raise ValueError(
            "V-JEPA cached features must be [V,T_token,P,D], "
            f"got {tuple(features.shape)} from {cache_path}"
        )

    token_count = int(features.shape[1])
    vision_mask = payload.get("vision_attention_mask")
    if vision_mask is None:
        vision_mask = torch.ones(token_count, dtype=torch.bool)
    else:
        vision_mask = torch.as_tensor(vision_mask, dtype=torch.bool).reshape(-1)
        if vision_mask.numel() != token_count:
            raise ValueError(
                f"vision_attention_mask length {vision_mask.numel()} "
                f"does not match cached token length {token_count}: {cache_path}"
            )

    camera_valid = payload.get("camera_valid_mask")
    if camera_valid is None:
        camera_valid = torch.ones(features.shape[0], dtype=torch.bool)
    else:
        camera_valid = torch.as_tensor(camera_valid, dtype=torch.bool).reshape(-1)
        if camera_valid.numel() != features.shape[0]:
            raise ValueError(
                f"camera_valid_mask length {camera_valid.numel()} "
                f"does not match cached camera count {features.shape[0]}: {cache_path}"
            )

    return (
        features.detach().cpu().float().numpy(),
        vision_mask.cpu().numpy(),
        camera_valid.cpu().numpy(),
    )


def collect_lerobot_samples(
    dataset_paths: list[str],
    *,
    domain: str,
    max_samples: int,
    max_tasks: int,
    action_dim: int,
    obs_steps: int,
    stats: dict[str, Any] | None,
    cache_context: dict[str, Any] | None,
    lazy_visual_cache: bool,
    rng: random.Random,
) -> list[Sample]:
    parquet_roots: dict[Path, Path] = {}
    for raw_path in dataset_paths:
        root = _resolve_path(raw_path)
        if not root.exists():
            print(f"[warn] dataset path not found: {root}")
            continue
        if (root / "data").exists():
            for parquet_path in sorted(root.glob("data/**/*.parquet")):
                parquet_roots[parquet_path] = root
        else:
            for parquet_path in sorted(root.glob("task_*/data/**/*.parquet")):
                parquet_roots[parquet_path] = root
            for parquet_path in sorted(root.glob("*/data/**/*.parquet")):
                parquet_roots[parquet_path] = root
    parquets_by_task: dict[str, list[Path]] = {}
    for parquet_path in sorted(parquet_roots):
        parquets_by_task.setdefault(_task_id_from_parquet(parquet_path), []).append(parquet_path)
    task_ids = list(parquets_by_task)
    rng.shuffle(task_ids)
    selected_tasks = task_ids[:max_tasks]
    parquets = []
    for task_id in selected_tasks:
        candidates = parquets_by_task[task_id]
        parquets.append(candidates[rng.randrange(len(candidates))])
    samples: list[Sample] = []
    samples_per_parquet = max(1, math.ceil(max_samples / max(1, len(parquets))))
    for parquet_path in parquets:
        if len(samples) >= max_samples:
            break
        try:
            episodes = _read_actions_from_parquet(parquet_path)
        except Exception as exc:
            print(f"[warn] failed to read {parquet_path}: {exc}")
            continue
        rng.shuffle(episodes)
        for action, valid_mask, ep_idx in episodes[:samples_per_parquet]:
            action = _pad_or_trim_last_dim(action, action_dim)
            action, valid_mask = _window_or_resize(action, valid_mask, obs_steps)
            valid_mask = _infer_valid_mask(action, valid_mask, action_dim)
            action = _normalize_action(action, valid_mask, stats)
            task_id = _task_id_from_parquet(parquet_path)
            visual = None
            vision_mask = None
            camera_valid = None
            cache_path = None
            if cache_context is not None:
                if lazy_visual_cache:
                    lazy_cache_path = _cached_visual_cache_path(
                        cache_context=cache_context,
                        parquet_path=parquet_path,
                        dataset_root_path=parquet_roots[parquet_path],
                        episode_index=ep_idx,
                    )
                    if not lazy_cache_path.exists():
                        raise FileNotFoundError(
                            "缺少离线 V-JEPA 特征缓存: "
                            f"{lazy_cache_path}. 请确认 configs/train/tsne_alignment.yaml 使用 cached 配置，"
                            "并先运行 scripts/precompute_vjepa_features.py。"
                        )
                    cache_path = str(lazy_cache_path)
                else:
                    visual, vision_mask, camera_valid, cache_path = _load_cached_visual_features(
                        cache_context=cache_context,
                        parquet_path=parquet_path,
                        dataset_root_path=parquet_roots[parquet_path],
                        episode_index=ep_idx,
                    )
            samples.append(
                Sample(
                    action=action,
                    valid_mask=valid_mask,
                    visual_features=visual,
                    domain=domain,
                    task_id=task_id,
                    source=f"{parquet_path}::episode_{ep_idx}",
                    vision_attention_mask=vision_mask,
                    camera_valid_mask=camera_valid,
                    visual_cache_path=cache_path,
                    parquet_path=str(parquet_path),
                    dataset_root_path=str(parquet_roots[parquet_path]),
                    episode_index=int(ep_idx),
                )
            )
            if len(samples) >= max_samples:
                break
    return samples


def _load_array_file(path: str) -> dict[str, Any]:
    file_path = _resolve_path(path)
    if file_path.suffix.lower() == ".npz":
        data = np.load(file_path, allow_pickle=True)
        return {key: data[key] for key in data.files}
    if file_path.suffix.lower() in {".pt", ".pth"}:
        obj = torch.load(file_path, map_location="cpu")
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Unsupported array file: {file_path}")


def collect_array_samples(
    path: str,
    *,
    domain: str,
    max_samples: int,
    action_dim: int,
    obs_steps: int,
    stats: dict[str, Any] | None,
    rng: random.Random,
) -> list[Sample]:
    data = _load_array_file(path)
    action_key = _candidate_key(data, ["actions", "action", "intent_action", "demo_action"])
    if action_key is None:
        raise KeyError(f"{path} must contain one of: actions, action, intent_action, demo_action")
    actions = _as_numpy(data[action_key])
    if actions.ndim == 2:
        actions = actions[None]
    valid_key = _candidate_key(data, ["valid_mask", "valid_masks", "intent_valid_mask", "demo_valid_mask"])
    masks = None if valid_key is None else _as_numpy(data[valid_key])
    if masks is not None and masks.ndim == 2:
        masks = masks[None]

    visual_key = _candidate_key(data, ["visual_features", "video", "videos", "vision", "demo_vision_features"])
    visuals = None if visual_key is None else _as_numpy(data[visual_key])
    if visuals is not None and visuals.ndim in {2, 3}:
        visuals = visuals[None]

    task_ids = data.get("task_id", data.get("task_ids", None))
    indices = list(range(actions.shape[0]))
    rng.shuffle(indices)
    samples: list[Sample] = []
    for idx in indices[:max_samples]:
        action = _pad_or_trim_last_dim(np.asarray(actions[idx], dtype=np.float32), action_dim)
        valid_mask = None if masks is None else np.asarray(masks[idx], dtype=np.float32)
        action, valid_mask = _window_or_resize(action, valid_mask, obs_steps)
        valid_mask = _infer_valid_mask(action, valid_mask, action_dim)
        action = _normalize_action(action, valid_mask, stats)
        visual = None
        if visuals is not None:
            visual = np.asarray(visuals[idx], dtype=np.float32)
        task_id = ""
        if task_ids is not None:
            try:
                task_id = str(task_ids[idx])
            except Exception:
                task_id = str(task_ids)
        samples.append(
            Sample(
                action=action,
                valid_mask=valid_mask,
                visual_features=visual,
                domain=domain,
                task_id=task_id,
                source=f"{_resolve_path(path)}::{idx}",
            )
        )
    return samples


def _default_visual_features(
    batch_size: int,
    *,
    visual_steps: int,
    visual_tokens: int,
    visual_dim: int,
    device: torch.device,
) -> torch.Tensor:
    return torch.zeros(batch_size, visual_steps, visual_tokens, visual_dim, device=device)


def _collate_visual_features(
    samples: list[Sample],
    *,
    cache_context: dict[str, Any] | None,
    visual_steps: int,
    visual_tokens: int,
    visual_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    visual_items: list[tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]] = []
    for sample in samples:
        visual = sample.visual_features
        vision_mask = sample.vision_attention_mask
        camera_mask = sample.camera_valid_mask
        if (
            visual is None
            and cache_context is not None
            and sample.parquet_path is not None
            and sample.dataset_root_path is not None
            and sample.episode_index is not None
        ):
            visual, vision_mask, camera_mask, _ = _load_cached_visual_features(
                cache_context=cache_context,
                parquet_path=Path(sample.parquet_path),
                dataset_root_path=Path(sample.dataset_root_path),
                episode_index=int(sample.episode_index),
            )
        visual_items.append((visual, vision_mask, camera_mask))

    camera_visuals = [
        visual
        for visual, _, _ in visual_items
        if visual is not None
        and visual.ndim == 4
        and visual.shape[-1] == visual_dim
    ]
    if camera_visuals:
        target_cameras = max(int(visual.shape[0]) for visual in camera_visuals)
        target_steps = max(int(visual.shape[1]) for visual in camera_visuals)
        target_tokens = max(int(visual.shape[2]) for visual in camera_visuals)
        arrays: list[np.ndarray] = []
        vision_masks: list[np.ndarray] = []
        camera_masks: list[np.ndarray] = []
        for sample, (visual, sample_vision_mask, sample_camera_mask) in zip(samples, visual_items):
            out = np.zeros((target_cameras, target_steps, target_tokens, visual_dim), dtype=np.float32)
            vision_mask = np.zeros((target_steps,), dtype=bool)
            camera_mask = np.zeros((target_cameras,), dtype=bool)
            if visual is not None and visual.shape[-1] == visual_dim:
                if visual.ndim == 3:
                    visual = visual[None]
                elif visual.ndim > 4:
                    visual = visual.reshape(visual.shape[0], visual.shape[1], -1, visual.shape[-1])
                if visual.ndim == 4:
                    v = min(target_cameras, visual.shape[0])
                    t = min(target_steps, visual.shape[1])
                    p = min(target_tokens, visual.shape[2])
                    out[:v, :t, :p] = visual[:v, :t, :p].astype(np.float32, copy=False)
                    if sample_vision_mask is not None:
                        mask = np.asarray(sample_vision_mask, dtype=bool).reshape(-1)
                        vision_mask[: min(target_steps, mask.size)] = mask[:target_steps]
                    else:
                        vision_mask[:t] = True
                    if sample_camera_mask is not None:
                        mask = np.asarray(sample_camera_mask, dtype=bool).reshape(-1)
                        camera_mask[: min(target_cameras, mask.size)] = mask[:target_cameras]
                    else:
                        camera_mask[:v] = True
            arrays.append(out)
            vision_masks.append(vision_mask)
            camera_masks.append(camera_mask)
        return (
            torch.from_numpy(np.stack(arrays, axis=0)).to(device=device, dtype=torch.float32),
            torch.from_numpy(np.stack(vision_masks, axis=0)).to(device=device, dtype=torch.bool),
            torch.from_numpy(np.stack(camera_masks, axis=0)).to(device=device, dtype=torch.bool),
        )

    arrays: list[np.ndarray] = []
    for visual, _, _ in visual_items:
        if visual is None or visual.ndim < 2 or visual.shape[-1] != visual_dim:
            arrays.append(np.zeros((visual_steps, visual_tokens, visual_dim), dtype=np.float32))
            continue
        if visual.ndim == 2:
            visual = visual[:, None, :]
        elif visual.ndim == 3:
            pass
        else:
            visual = visual.reshape(visual.shape[0], -1, visual.shape[-1])

        if visual.shape[0] != visual_steps:
            flat = visual.reshape(visual.shape[0], -1)
            flat = _resize_sequence_np(flat, visual_steps)
            visual = flat.reshape(visual_steps, -1, visual_dim)
        if visual.shape[1] < visual_tokens:
            pad = np.zeros((visual.shape[0], visual_tokens - visual.shape[1], visual_dim), dtype=np.float32)
            visual = np.concatenate([visual, pad], axis=1)
        visual = visual[:, :visual_tokens, :]
        arrays.append(visual.astype(np.float32, copy=False))
    return torch.from_numpy(np.stack(arrays, axis=0)).to(device=device, dtype=torch.float32), None, None


def _load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | None,
    device: torch.device,
    *,
    allow_random_init_fallback: bool,
) -> str:
    if not checkpoint_path:
        print("[warn] no checkpoint supplied; encoder weights are randomly initialized.")
        return "random_init"
    path = _resolve_path(checkpoint_path)
    if not path.exists():
        message = f"Checkpoint not found: {path}"
        if allow_random_init_fallback:
            print(f"[warn] {message}; using randomly initialized encoder.")
            return "random_init"
        raise FileNotFoundError(message)
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt
    for key in ["model_state_dict", "ema_model_state_dict", "state_dict", "ema_state_dict", "model"]:
        if isinstance(ckpt, dict) and key in ckpt and isinstance(ckpt[key], dict):
            state = ckpt[key]
            break
    if not isinstance(state, dict):
        message = f"Checkpoint does not contain a state dict: {path}"
        if allow_random_init_fallback:
            print(f"[warn] {message}; using randomly initialized encoder.")
            return "random_init"
        raise ValueError(message)

    model_state = model.state_dict()
    cleaned = {}
    skipped_shape = 0
    skipped_non_tensor = 0
    for key, value in state.items():
        if not torch.is_tensor(value):
            skipped_non_tensor += 1
            continue
        new_key = key
        for prefix in ["module.", "model.", "runner."]:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        if new_key in model_state and tuple(value.shape) == tuple(model_state[new_key].shape):
            cleaned[new_key] = value
        elif new_key in model_state:
            skipped_shape += 1

    if not cleaned:
        message = (
            f"No compatible tensor keys found in checkpoint: {path}. "
            "This file is likely a stats file or a checkpoint for another model."
        )
        if allow_random_init_fallback:
            print(f"[warn] {message}; using randomly initialized encoder.")
            return "random_init"
        raise ValueError(message)

    loaded_count = len(cleaned)
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    del ckpt, state, cleaned
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[info] loaded checkpoint: {path}")
    print(f"[info] compatible tensors loaded: {loaded_count}")
    print(f"[info] missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    if skipped_shape:
        print(f"[warn] skipped tensors with mismatched shape: {skipped_shape}")
    if skipped_non_tensor:
        print(f"[warn] skipped non-tensor checkpoint entries: {skipped_non_tensor}")
    if len(missing) > 20 or len(unexpected) > 20:
        print("[warn] many missing/unexpected keys; verify this checkpoint matches the v2 config.")
    return str(path)


@torch.no_grad()
def encode_samples(
    model: torch.nn.Module,
    samples: list[Sample],
    *,
    batch_size: int,
    device: torch.device,
    cache_context: dict[str, Any] | None,
    feature: str,
    pool: str,
    visual_steps: int,
    visual_tokens: int,
    visual_dim: int,
) -> np.ndarray:
    model.eval()
    is_v3 = hasattr(model, "encode_action") and hasattr(model, "encoder")
    vectors: list[np.ndarray] = []
    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        action = torch.from_numpy(np.stack([s.action for s in chunk], axis=0)).to(device=device, dtype=torch.float32)
        valid_mask = torch.from_numpy(np.stack([s.valid_mask for s in chunk], axis=0)).to(device=device, dtype=torch.float32)
        visual = vision_attention_mask = camera_valid_mask = None
        if feature in {"action_tokens", "action_global"}:
            if is_v3:
                encoded = (
                    model.encode_action_global(action, valid_mask=valid_mask)
                    if feature == "action_global"
                    else model.encode_action(action, valid_mask=valid_mask)
                )
            elif feature == "action_global":
                raise ValueError("feature='action_global' is only supported by the V3 encoder")
            else:
                encoded = model.action_to_model(model.action_encoder(action, valid_mask=valid_mask))
            enc = None
        else:
            if is_v3:
                raise ValueError(
                    f"V3 alignment visualization supports action_tokens/action_global, got {feature!r}"
                )
            visual, vision_attention_mask, camera_valid_mask = _collate_visual_features(
                chunk,
                cache_context=cache_context,
                visual_steps=visual_steps,
                visual_tokens=visual_tokens,
                visual_dim=visual_dim,
                device=device,
            )
            enc = model.encode_visual_action(
                visual,
                action,
                valid_mask=valid_mask,
                vision_attention_mask=vision_attention_mask,
                camera_valid_mask=camera_valid_mask,
                apply_visual_mask=False,
            )
            encoded = enc[feature]

        if pool == "mean":
            if encoded.ndim > 2:
                encoded = encoded.mean(dim=1)
        elif pool == "max":
            if encoded.ndim > 2:
                encoded = encoded.max(dim=1).values
        elif pool == "flatten":
            encoded = encoded.flatten(start_dim=1)
        else:
            raise ValueError(f"Unsupported pool mode: {pool}")
        vectors.append(encoded.detach().cpu().float().numpy())
        del action, valid_mask, encoded
        if visual is not None:
            del visual
        if enc is not None:
            del enc
        if vision_attention_mask is not None:
            del vision_attention_mask
        if camera_valid_mask is not None:
            del camera_valid_mask
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return np.concatenate(vectors, axis=0)


def raw_action_vectors(samples: list[Sample], *, pool: str) -> np.ndarray:
    actions = np.stack([sample.action for sample in samples], axis=0).astype(np.float32)
    masks = np.stack([sample.valid_mask for sample in samples], axis=0).astype(np.float32)
    masked = actions * masks
    if pool == "mean_std":
        denom = masks.sum(axis=1).clip(min=1.0)
        mean = masked.sum(axis=1) / denom
        var = (((actions - mean[:, None, :]) * masks) ** 2).sum(axis=1) / denom
        return np.concatenate([mean, np.sqrt(var.clip(min=0.0))], axis=1)
    if pool == "flatten":
        return masked.reshape(masked.shape[0], -1)
    raise ValueError(f"Unsupported raw pool mode: {pool}")


def _standardize_and_pca(x: np.ndarray, *, max_dim: int, seed: int) -> np.ndarray:
    try:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "当前环境缺少 scikit-learn，无法运行 t-SNE。请先执行："
            "conda run -n dex_env python -m pip install scikit-learn"
        ) from exc

    x = np.nan_to_num(x.astype(np.float32), copy=False)
    x = StandardScaler().fit_transform(x)
    if x.shape[1] <= max_dim or x.shape[0] <= 3:
        return x
    n_components = min(max_dim, x.shape[0] - 1, x.shape[1])
    return PCA(n_components=n_components, random_state=seed).fit_transform(x)


def run_tsne(x: np.ndarray, *, seed: int, perplexity: float, pca_dim: int) -> np.ndarray:
    try:
        from sklearn.manifold import TSNE
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "当前环境缺少 scikit-learn，无法运行 t-SNE。请先执行："
            "conda run -n dex_env python -m pip install scikit-learn"
        ) from exc

    x_prepared = _standardize_and_pca(x, max_dim=pca_dim, seed=seed)
    n = x_prepared.shape[0]
    effective_perplexity = min(float(perplexity), max(2.0, math.floor((n - 1) / 3)))
    return TSNE(
        n_components=2,
        perplexity=effective_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
        metric="euclidean",
    ).fit_transform(x_prepared)


def mixing_metrics(coords: np.ndarray, labels: np.ndarray, *, k: int = 10) -> dict[str, float]:
    try:
        from sklearn.metrics import silhouette_score
        from sklearn.neighbors import NearestNeighbors
    except ModuleNotFoundError:
        return {"knn_opposite_fraction": float("nan"), "domain_silhouette": float("nan")}

    if len(np.unique(labels)) < 2 or len(labels) <= k + 1:
        return {"knn_opposite_fraction": float("nan"), "domain_silhouette": float("nan")}
    n_neighbors = min(k + 1, len(labels))
    nn = NearestNeighbors(n_neighbors=n_neighbors).fit(coords)
    indices = nn.kneighbors(coords, return_distance=False)[:, 1:]
    opposite = labels[indices] != labels[:, None]
    metrics = {"knn_opposite_fraction": float(opposite.mean())}
    try:
        metrics["domain_silhouette"] = float(silhouette_score(coords, labels))
    except Exception:
        metrics["domain_silhouette"] = float("nan")
    return metrics


def _style_axis(ax: Any, title: str) -> None:
    ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
    ax.grid(False)
    ax.tick_params(colors="#9a9a9a", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#d0d0d0")
        spine.set_linewidth(1.0)


def plot_alignment(
    raw_xy: np.ndarray,
    enc_xy: np.ndarray,
    labels: np.ndarray,
    *,
    output_dir: Path,
    human_label: str,
    robot_label: str,
    encoded_title: str,
    figure_title: str,
    subtitle: str,
    raw_title: str,
    colors: dict[str, str],
    point_size: float,
    alpha: float,
    dpi: int,
) -> None:
    import matplotlib.pyplot as plt

    palette = {
        human_label: "#F8D96B",
        robot_label: "#6B9FD4",
        **colors,
    }

    def scatter_panel(ax: Any, xy: np.ndarray, title: str) -> None:
        for label in [robot_label, human_label]:
            mask = labels == label
            if mask.any():
                ax.scatter(
                    xy[mask, 0],
                    xy[mask, 1],
                    s=point_size,
                    c=palette.get(label, "#7A7A7A"),
                    alpha=alpha,
                    edgecolors="none",
                    label=label,
                )
        _style_axis(ax, title)

    fig = plt.figure(figsize=(18, 10), dpi=dpi)
    fig.patch.set_facecolor("white")
    fig.text(0.04, 0.95, figure_title, fontsize=22, fontweight="bold", color="#111111")
    if subtitle:
        fig.text(0.04, 0.905, subtitle, fontsize=13, color="#555555")
    gs = fig.add_gridspec(1, 2, left=0.05, right=0.97, top=0.84, bottom=0.08, wspace=0.12)
    ax_raw = fig.add_subplot(gs[0, 0])
    ax_enc = fig.add_subplot(gs[0, 1])
    scatter_panel(ax_raw, raw_xy, raw_title)
    scatter_panel(ax_enc, enc_xy, encoded_title)
    handles, legend_labels = ax_enc.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper right", bbox_to_anchor=(0.965, 0.86), frameon=False, fontsize=12)
    fig.savefig(output_dir / "alignment_tsne.png", bbox_inches="tight")

    for xy, title, filename in [
        (raw_xy, raw_title, "raw_action_tsne.png"),
        (enc_xy, encoded_title, "encoded_tokens_tsne.png"),
    ]:
        single = plt.figure(figsize=(12, 9), dpi=dpi)
        ax = single.add_subplot(111)
        scatter_panel(ax, xy, title)
        ax.legend(loc="upper right", frameon=False, fontsize=12)
        single.savefig(output_dir / filename, bbox_inches="tight")
        plt.close(single)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize raw action vs encoder-token t-SNE alignment.")
    parser.add_argument("--vis_config", default=None, help="t-SNE visualization YAML config")
    parser.add_argument("--config", default=None, help="v2 model YAML config")
    parser.add_argument("--checkpoint", default=None, help="pretrained v2 checkpoint")
    parser.add_argument("--human_dataset_paths", nargs="*", default=None, help="LeRobot processed roots for human data")
    parser.add_argument("--robot_dataset_paths", nargs="*", default=None, help="LeRobot processed roots for dexterous-hand data")
    parser.add_argument("--human_npz", default=None, help="NPZ/PT/PTH array file for human samples")
    parser.add_argument("--robot_npz", default=None, help="NPZ/PT/PTH array file for dexterous-hand samples")
    parser.add_argument("--human_label", default=None)
    parser.add_argument("--robot_label", default=None)
    parser.add_argument("--max_samples_per_domain", type=int, default=None)
    parser.add_argument("--max_tasks_per_domain", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--preprocess_stats", default=None)
    parser.add_argument("--human_preprocess_stats", default=None)
    parser.add_argument("--robot_preprocess_stats", default=None)
    parser.add_argument("--obs_steps", type=int, default=None, help="action sequence length fed to encoder")
    parser.add_argument("--visual_steps", type=int, default=None)
    parser.add_argument("--visual_tokens", type=int, default=None)
    parser.add_argument("--visual_dim", type=int, default=None)
    parser.add_argument(
        "--feature",
        choices=sorted(SUPPORTED_FEATURES),
        default=None,
        help="encoder output used for the encoded t-SNE panel",
    )
    parser.add_argument("--encoded_pool", choices=["mean", "max", "flatten"], default=None)
    parser.add_argument("--raw_pool", choices=["mean_std", "flatten"], default=None)
    parser.add_argument("--perplexity", type=float, default=None)
    parser.add_argument("--pca_dim", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--point_size", type=float, default=None)
    parser.add_argument("--dpi", type=int, default=None)
    parser.add_argument("--allow_random_init_fallback", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--allow_missing_visual_weights", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    vis_cfg = _load_optional_config(args.vis_config)

    seed = int(_arg_or_config(args.seed, vis_cfg, ("tsne", "seed"), 42))
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_config_path = str(_arg_or_config(args.config, vis_cfg, ("model", "config"), "configs/train/v2_stage1_pretrain.yaml"))
    checkpoint_path = _arg_or_config(args.checkpoint, vis_cfg, ("model", "checkpoint"), None)
    allow_random_init_fallback = _coerce_bool(
        _arg_or_config(args.allow_random_init_fallback, vis_cfg, ("model", "allow_random_init_fallback"), True),
        name="model.allow_random_init_fallback",
    )
    allow_missing_visual_weights = _coerce_bool(
        _arg_or_config(args.allow_missing_visual_weights, vis_cfg, ("model", "allow_missing_visual_weights"), True),
        name="model.allow_missing_visual_weights",
    )

    cfg = load_config(_resolve_path(model_config_path))
    cfg = _prepare_model_config(cfg, allow_missing_visual_weights=allow_missing_visual_weights)
    validate_experiment_config(cfg)
    common_cfg = dict(cfg.get("common", {}))
    model_cfg = dict(cfg.get("model", {}))
    data_cfg = dict(cfg.get("data", {}))
    is_v3 = str(dict(cfg.get("experiment", {})).get("method", "")) == "v3_action_representation"
    if is_v3:
        visual_cfg = dict(dict(model_cfg.get("v3_encoder", {})).get("visual", {}))
    else:
        visual_cfg = dict(dict(model_cfg.get("intent_encoder", {})).get("visual_encoder", {}))
    synthetic_cfg = dict(data_cfg.get("synthetic", {}))

    action_dim = int(common_cfg.get("action_dim", 324))
    default_obs_steps = common_cfg.get("pred_horizon", 30) if is_v3 else data_cfg.get("n_obs_steps", synthetic_cfg.get("action_steps", 64))
    obs_steps = int(_arg_or_config(args.obs_steps, vis_cfg, ("data", "obs_steps"), default_obs_steps))
    visual_steps = int(_arg_or_config(args.visual_steps, vis_cfg, ("visual", "steps"), synthetic_cfg.get("visual_steps", 4)))
    visual_tokens = int(_arg_or_config(args.visual_tokens, vis_cfg, ("visual", "tokens"), synthetic_cfg.get("num_patches", 8)))
    visual_dim = int(_arg_or_config(args.visual_dim, vis_cfg, ("visual", "dim"), visual_cfg.get("output_dim", model_cfg.get("vision_dim", 768))))
    visual_pool_cfg = dict(visual_cfg.get("visual_token_pooling", {}) or {})
    if bool(visual_pool_cfg.get("enabled", False)):
        grid_in = int(visual_tokens**0.5)
        if grid_in * grid_in != visual_tokens:
            fallback_tokens = int(visual_pool_cfg.get("spatial_grid", 12)) ** 2
            print(
                "[warn] visual_token_pooling requires square visual.tokens; "
                f"got {visual_tokens}, using {fallback_tokens}."
            )
            visual_tokens = fallback_tokens
    preprocess_stats = _arg_or_config(
        args.preprocess_stats,
        vis_cfg,
        ("data", "preprocess_stats"),
        data_cfg.get("statistics_path", "dataset/preprocess_stats_stage1.json"),
    )
    human_preprocess_stats = _arg_or_config(
        args.human_preprocess_stats,
        vis_cfg,
        ("data", "human_preprocess_stats"),
        preprocess_stats,
    )
    robot_preprocess_stats = _arg_or_config(
        args.robot_preprocess_stats,
        vis_cfg,
        ("data", "robot_preprocess_stats"),
        preprocess_stats,
    )
    human_stats = _load_preprocess_stats(human_preprocess_stats, action_dim)
    robot_stats = _load_preprocess_stats(robot_preprocess_stats, action_dim)

    visual_cache_cfg_raw = dict(data_cfg.get("visual_feature_cache", {}) or {})
    visual_cache_override = _get_nested(vis_cfg, ("data", "visual_feature_cache"), None)
    if isinstance(visual_cache_override, dict):
        visual_cache_cfg_raw.update(visual_cache_override)
    cache_context = _make_visual_cache_context(
        cache_cfg_raw=visual_cache_cfg_raw,
        common_cfg=common_cfg,
        data_cfg=data_cfg,
        visual_cfg=visual_cfg,
    )

    human_label = str(_arg_or_config(args.human_label, vis_cfg, ("data", "human_label"), "Human"))
    robot_label = str(_arg_or_config(args.robot_label, vis_cfg, ("data", "robot_label"), "Dexterous hand"))
    max_samples_per_domain = int(_arg_or_config(args.max_samples_per_domain, vis_cfg, ("data", "max_samples_per_domain"), 400))
    max_tasks_per_domain = int(_arg_or_config(args.max_tasks_per_domain, vis_cfg, ("data", "max_tasks_per_domain"), 20))
    batch_size = int(_arg_or_config(args.batch_size, vis_cfg, ("runtime", "batch_size"), 64))
    if batch_size <= 0:
        raise ValueError(f"runtime.batch_size 必须为正整数，当前为 {batch_size}")
    lazy_visual_cache = _coerce_bool(
        _get_nested(vis_cfg, ("runtime", "lazy_visual_cache"), True),
        name="runtime.lazy_visual_cache",
    )
    output_dir = _resolve_path(_arg_or_config(args.output_dir, vis_cfg, ("output", "dir"), "outputs/tsne_alignment"))
    feature = _normalize_feature_name(str(_arg_or_config(args.feature, vis_cfg, ("encoding", "feature"), "fused_tokens")))
    if is_v3 and feature not in {"action_tokens", "action_global"}:
        raise ValueError("V3 models require encoding.feature=action_tokens or action_global")
    if feature in {"action_tokens", "action_global"}:
        cache_context = None
    encoded_pool = str(_arg_or_config(args.encoded_pool, vis_cfg, ("encoding", "encoded_pool"), "mean"))
    raw_pool = str(_arg_or_config(args.raw_pool, vis_cfg, ("encoding", "raw_pool"), "flatten"))
    perplexity = float(_arg_or_config(args.perplexity, vis_cfg, ("tsne", "perplexity"), 35.0))
    pca_dim = int(_arg_or_config(args.pca_dim, vis_cfg, ("tsne", "pca_dim"), 50))
    point_size = float(_arg_or_config(args.point_size, vis_cfg, ("plot", "point_size"), 55.0))
    alpha = float(_get_nested(vis_cfg, ("plot", "alpha"), 0.72))
    dpi = int(_arg_or_config(args.dpi, vis_cfg, ("plot", "dpi"), 180))

    human_paths = _as_path_list(args.human_dataset_paths)
    if human_paths is None:
        human_paths = _as_path_list(_get_nested(vis_cfg, ("data", "human_dataset_paths"), None))
    if human_paths is None:
        human_paths = list(data_cfg.get("dataset_paths", []))
    robot_paths = _as_path_list(args.robot_dataset_paths)
    if robot_paths is None:
        robot_paths = _as_path_list(_get_nested(vis_cfg, ("data", "robot_dataset_paths"), None))

    human_npz = _arg_or_config(args.human_npz, vis_cfg, ("data", "human_npz"), None)
    robot_npz = _arg_or_config(args.robot_npz, vis_cfg, ("data", "robot_npz"), None)

    samples: list[Sample] = []
    if human_npz:
        samples.extend(
            collect_array_samples(
                str(human_npz),
                domain=human_label,
                max_samples=max_samples_per_domain,
                action_dim=action_dim,
                obs_steps=obs_steps,
                stats=human_stats,
                rng=rng,
            )
        )
    elif human_paths:
        samples.extend(
            collect_lerobot_samples(
                human_paths,
                domain=human_label,
                max_samples=max_samples_per_domain,
                max_tasks=max_tasks_per_domain,
                action_dim=action_dim,
                obs_steps=obs_steps,
                stats=human_stats,
                cache_context=cache_context,
                lazy_visual_cache=lazy_visual_cache,
                rng=rng,
            )
        )

    if robot_npz:
        samples.extend(
            collect_array_samples(
                str(robot_npz),
                domain=robot_label,
                max_samples=max_samples_per_domain,
                action_dim=action_dim,
                obs_steps=obs_steps,
                stats=robot_stats,
                rng=rng,
            )
        )
    elif robot_paths:
        samples.extend(
            collect_lerobot_samples(
                robot_paths,
                domain=robot_label,
                max_samples=max_samples_per_domain,
                max_tasks=max_tasks_per_domain,
                action_dim=action_dim,
                obs_steps=obs_steps,
                stats=robot_stats,
                cache_context=cache_context,
                lazy_visual_cache=lazy_visual_cache,
                rng=rng,
            )
        )

    domain_counts = {label: sum(s.domain == label for s in samples) for label in sorted({s.domain for s in samples})}
    domain_task_counts = {
        label: len({s.task_id for s in samples if s.domain == label})
        for label in sorted({s.domain for s in samples})
    }
    print(f"[info] collected samples: {domain_counts}")
    print(f"[info] collected tasks: {domain_task_counts}")
    if len(domain_counts) < 2:
        raise RuntimeError(
            "Need two domains for alignment visualization. Provide --robot_dataset_paths or --robot_npz "
            "in addition to human data."
        )
    if len(samples) < 8:
        raise RuntimeError("Need at least 8 samples for t-SNE.")

    requested_device = str(_arg_or_config(args.device, vis_cfg, ("runtime", "device"), "cuda" if torch.cuda.is_available() else "cpu"))
    device = torch.device(requested_device if requested_device != "cuda" or torch.cuda.is_available() else "cpu")
    print(
        f"[info] runtime: device={device}, batch_size={batch_size}, "
        f"lazy_visual_cache={lazy_visual_cache}, max_samples_per_domain={max_samples_per_domain}"
    )
    model = build_model_from_config(cfg).to(device)
    loaded_checkpoint = _load_checkpoint(
        model,
        None if checkpoint_path is None else str(checkpoint_path),
        device,
        allow_random_init_fallback=allow_random_init_fallback,
    )

    raw_vec = raw_action_vectors(samples, pool=raw_pool)
    enc_vec = encode_samples(
        model,
        samples,
        batch_size=batch_size,
        device=device,
        cache_context=cache_context,
        feature=feature,
        pool=encoded_pool,
        visual_steps=visual_steps,
        visual_tokens=visual_tokens,
        visual_dim=visual_dim,
    )
    raw_xy = run_tsne(raw_vec, seed=seed, perplexity=perplexity, pca_dim=pca_dim)
    enc_xy = run_tsne(enc_vec, seed=seed, perplexity=perplexity, pca_dim=pca_dim)

    labels = np.asarray([sample.domain for sample in samples])
    output_dir.mkdir(parents=True, exist_ok=True)
    default_encoded_titles = {
        "fused_tokens": "UniT Fused Tokens",
        "visual_tokens": "Projected Visual Tokens",
        "action_tokens": "Encoded Action Tokens",
        "action_global": "SigLIP Global Action Projection",
    }
    encoded_titles = _get_nested(vis_cfg, ("plot", "encoded_titles"), {})
    encoded_title = str(encoded_titles.get(feature, default_encoded_titles[feature]))
    figure_title = str(_get_nested(vis_cfg, ("plot", "figure_title"), "Representation Alignment"))
    subtitle = str(
        _get_nested(
            vis_cfg,
            ("plot", "subtitle"),
            "Raw actions reveal embodiment distribution gaps; encoded tokens should move samples toward a shared manifold.",
        )
    )
    raw_title = str(_get_nested(vis_cfg, ("plot", "raw_title"), "Raw Action Space"))
    colors = dict(_get_nested(vis_cfg, ("plot", "colors"), {}) or {})
    plot_alignment(
        raw_xy,
        enc_xy,
        labels,
        output_dir=output_dir,
        human_label=human_label,
        robot_label=robot_label,
        encoded_title=encoded_title,
        figure_title=figure_title,
        subtitle=subtitle,
        raw_title=raw_title,
        colors=colors,
        point_size=point_size,
        alpha=alpha,
        dpi=dpi,
    )

    metrics = {
        "raw": mixing_metrics(raw_xy, labels),
        "encoded": mixing_metrics(enc_xy, labels),
        "domain_counts": domain_counts,
        "domain_task_counts": domain_task_counts,
        "visual_cache_enabled": cache_context is not None,
        "visual_features_available": sum(
            sample.visual_features is not None or sample.visual_cache_path is not None
            for sample in samples
        ),
        "lazy_visual_cache": lazy_visual_cache,
        "action_stats": {
            "human": None if human_stats is None else {"kind": human_stats.get("kind"), "path": human_stats.get("path")},
            "robot": None if robot_stats is None else {"kind": robot_stats.get("kind"), "path": robot_stats.get("path")},
        },
        "feature": feature,
        "encoded_pool": encoded_pool,
        "raw_pool": raw_pool,
        "obs_steps": obs_steps,
        "visual_shape": [visual_steps, visual_tokens, visual_dim],
        "model_config": str(_resolve_path(model_config_path)),
        "checkpoint": loaded_checkpoint,
        "note": _get_nested(vis_cfg, ("note",), ""),
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2, ensure_ascii=False)

    rows = []
    for idx, sample in enumerate(samples):
        rows.append(
            {
                "idx": idx,
                "domain": sample.domain,
                "task_id": sample.task_id,
                "source": sample.source,
                "visual_cache_path": sample.visual_cache_path,
                "raw_x": raw_xy[idx, 0],
                "raw_y": raw_xy[idx, 1],
                "encoded_x": enc_xy[idx, 0],
                "encoded_y": enc_xy[idx, 1],
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "embeddings.csv", index=False)

    print(f"[done] wrote: {output_dir / 'alignment_tsne.png'}")
    print(f"[done] wrote: {output_dir / 'raw_action_tsne.png'}")
    print(f"[done] wrote: {output_dir / 'encoded_tokens_tsne.png'}")
    print(f"[done] wrote: {output_dir / 'metrics.json'}")
    print(f"[metric] raw knn opposite fraction: {metrics['raw']['knn_opposite_fraction']:.4f}")
    print(f"[metric] encoded knn opposite fraction: {metrics['encoded']['knn_opposite_fraction']:.4f}")


if __name__ == "__main__":
    main()
