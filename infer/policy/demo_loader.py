"""Demo loading for intent encoding.

The production path is LeRobot processed data through Stage2CrossCombinationDataset.
NPZ support is kept as a tiny smoke-test format for offline inference validation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


@dataclass(frozen=True)
class LoadedDemo:
    intent_vision_features: torch.Tensor
    intent_action: torch.Tensor
    intent_valid_mask: Optional[torch.Tensor]
    metadata: Dict[str, Any]
    intent_vision_attention_mask: Optional[torch.Tensor] = None
    intent_camera_valid_mask: Optional[torch.Tensor] = None
    intent_fused_tokens: Optional[torch.Tensor] = None
    intent_fused_token_validity: Optional[torch.Tensor] = None


def load_demo(
    demo_path: str,
    *,
    default_config: Optional[Dict[str, Any]] = None,
    task_id: Optional[str] = None,
) -> LoadedDemo:
    path = Path(demo_path)
    if not path.exists():
        raise FileNotFoundError(f"demo_path does not exist: {path}")
    requested_task_id = _normalize_task_id(task_id)
    if path.suffix == ".npz":
        return _load_npz_demo(path)
    if path.suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            spec = json.load(f)
        _apply_requested_task_filter(spec, requested_task_id)
        return _load_lerobot_spec(spec, default_config=default_config, requested_task_id=requested_task_id)
    if path.is_dir():
        spec = _directory_demo_spec(path, requested_task_id)
        return _load_lerobot_spec(spec, default_config=default_config, requested_task_id=requested_task_id)
    raise ValueError(
        "Unsupported demo_path. Expected a processed_data directory, a JSON dataset spec, or an NPZ smoke file."
    )


def _load_npz_demo(path: Path) -> LoadedDemo:
    data = np.load(path)
    required = ["intent_vision_features", "intent_action"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"NPZ demo is missing required arrays: {missing}")
    valid_mask = data["intent_valid_mask"] if "intent_valid_mask" in data else None
    return LoadedDemo(
        intent_vision_features=torch.as_tensor(data["intent_vision_features"]),
        intent_action=torch.as_tensor(data["intent_action"], dtype=torch.float32),
        intent_valid_mask=None if valid_mask is None else torch.as_tensor(valid_mask, dtype=torch.float32),
        metadata={"source": "npz", "path": str(path)},
        intent_vision_attention_mask=(
            torch.as_tensor(data["intent_vision_attention_mask"], dtype=torch.bool)
            if "intent_vision_attention_mask" in data
            else None
        ),
        intent_camera_valid_mask=(
            torch.as_tensor(data["intent_camera_valid_mask"], dtype=torch.bool)
            if "intent_camera_valid_mask" in data
            else None
        ),
        intent_fused_tokens=(
            torch.as_tensor(data["intent_fused_tokens"], dtype=torch.float32)
            if "intent_fused_tokens" in data
            else None
        ),
        intent_fused_token_validity=(
            torch.as_tensor(data["intent_fused_token_validity"], dtype=torch.bool)
            if "intent_fused_token_validity" in data
            else None
        ),
    )


def _load_lerobot_spec(
    spec: Dict[str, Any],
    *,
    default_config: Optional[Dict[str, Any]],
    requested_task_id: Optional[str],
) -> LoadedDemo:
    from dataset.action_preprocessing import resolve_action_normalizer_representation
    from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset

    cfg = dict(default_config or {})
    data_cfg = dict(cfg.get("data") or cfg.get("dataset", {}))
    common_cfg = dict(cfg.get("common", {}))
    action_normalizer_cfg = dict(data_cfg.get("action_normalizer", {}))
    action_normalizer_cfg.update(dict(spec.get("action_normalizer", {})))
    action_normalizer_representation = resolve_action_normalizer_representation(
        spec.get(
            "action_normalizer_representation",
            action_normalizer_cfg.get(
                "representation",
                data_cfg.get("action_normalizer_representation", "absolute_d324"),
            ),
        )
    )
    spec_dataset_paths = spec.get("dataset_paths")
    dataset_paths = spec_dataset_paths or data_cfg.get("dataset_paths") or []
    if isinstance(dataset_paths, (str, Path)):
        dataset_paths = [str(dataset_paths)]
    else:
        dataset_paths = [str(path) for path in dataset_paths]
    dataset_sources = spec.get("dataset_sources")
    if dataset_sources is None:
        configured_sources = _configured_dataset_sources(data_cfg)
        if configured_sources:
            dataset_sources = (
                _with_demo_dataset_paths(configured_sources, dataset_paths)
                if spec_dataset_paths
                else configured_sources
            )
    if not dataset_paths and not dataset_sources:
        raise ValueError("LeRobot demo spec requires dataset_paths")
    task_filter = _normalize_task_filter(spec.get("task_filter"))
    if task_filter and dataset_sources:
        # A runtime demo request is narrower than the training dataset-group
        # whitelist. Apply it to each source as well; otherwise source-level
        # filters win inside Stage2CrossCombinationDataset and sample_idx=0 can
        # silently come from a different task.
        dataset_sources = _with_requested_task_filter(dataset_sources, task_filter)
    mixing_cfg = dict(data_cfg.get("mixing", {}))
    pair_mode = _resolve_demo_pair_mode(spec, data_cfg)
    split = spec.get("split")
    if split is None:
        split = "train" if pair_mode.strip().lower() == "actor_window_fixed_intent" else "val"

    dataset = Stage2CrossCombinationDataset(
        dataset_paths=list(dataset_paths),
        dataset_sources=dataset_sources,
        n_obs_steps=int(spec.get("n_obs_steps", data_cfg.get("n_obs_steps", 64))),
        min_episode_frames=spec.get("min_episode_frames", data_cfg.get("min_episode_frames")),
        pred_horizon=int(spec.get("pred_horizon", common_cfg.get("pred_horizon", 50))),
        sparse_sample_rate=int(spec.get("sparse_sample_rate", data_cfg.get("sparse_sample_rate", 8))),
        image_size=int(spec.get("image_size", common_cfg.get("image_size", 224))),
        split=str(split),
        task_filter=task_filter,
        preload_to_memory=False,
        augment=False,
        use_full_episode=bool(spec.get("use_full_episode", data_cfg.get("use_full_episode", True))),
        task_split_file=spec.get("task_split_file", data_cfg.get("task_split_file")),
        statistics_path=spec.get("statistics_path", data_cfg.get("statistics_path")),
        state_statistics_path=spec.get(
            "state_statistics_path",
            data_cfg.get("state_statistics_path"),
        ),
        intent_action_statistics_path=spec.get(
            "intent_action_statistics_path",
            data_cfg.get("intent_action_statistics_path"),
        ),
        shuffle_combinations=False,
        actor_stride=int(spec.get("actor_stride", data_cfg.get("actor_stride", 0))),
        allow_self_combination=bool(spec.get("allow_self_combination", data_cfg.get("allow_self_combination", True))),
        future_wrist_target_mode=str(
            spec.get("future_wrist_target_mode", data_cfg.get("future_wrist_target_mode", "absolute"))
        ),
        action_normalizer_representation=action_normalizer_representation,
        normalizer_max_samples=int(spec.get("normalizer_max_samples", data_cfg.get("normalizer_max_samples", 200_000))),
        stage2_sampling_ratio=dict(
            spec.get(
                "stage2_sampling_ratio",
                mixing_cfg.get("stage2_sampling_ratio", data_cfg.get("stage2_sampling_ratio", {})),
            )
            or {}
        ),
        pair_mode=pair_mode,
        actor_history_frames=int(spec.get("actor_history_frames", data_cfg.get("actor_history_frames", 2))),
        actor_visual_precompute=str(
            spec.get("actor_visual_precompute", data_cfg.get("actor_visual_precompute", "cached_vjepa"))
        ),
        target_visual_frames=int(spec.get("target_visual_frames", data_cfg.get("target_visual_frames", 4))),
        target_visual_selection=str(
            spec.get("target_visual_selection", data_cfg.get("target_visual_selection", "action_frame_linspace"))
        ),
        task_match_key=str(spec.get("task_match_key", data_cfg.get("task_match_key", "raw_task_id"))),
        temporal_sampling=dict(spec.get("temporal_sampling", data_cfg.get("temporal_sampling", {}))),
        role_temporal_sampling=dict(
            spec.get("role_temporal_sampling", data_cfg.get("role_temporal_sampling", {}))
        ),
        camera_names=list(spec.get("camera_names", data_cfg.get("camera_names", ["first_person"]))),
        visual_feature_cache=dict(spec.get("visual_feature_cache", data_cfg.get("visual_feature_cache", {}))),
        role_visual_feature_cache=dict(
            spec.get("role_visual_feature_cache", data_cfg.get("role_visual_feature_cache", {}))
        ),
        task_normalizer=dict(
            spec.get("task_normalizer", data_cfg.get("task_normalizer", {}))
        ),
        stage1_latent_cache=dict(spec.get("stage1_latent_cache", data_cfg.get("stage1_latent_cache", {}))),
        compact_combinations=bool(spec.get("compact_combinations", data_cfg.get("compact_combinations", False))),
        video_cache_size=int(spec.get("video_cache_size", data_cfg.get("video_cache_size", 512))),
        parquet_cache_size=int(spec.get("parquet_cache_size", data_cfg.get("parquet_cache_size", 20))),
        episode_cache_size=int(spec.get("episode_cache_size", data_cfg.get("episode_cache_size", 500))),
        video_decode_threads=int(spec.get("video_decode_threads", data_cfg.get("video_decode_threads", 1))),
        required_data_schema=spec.get(
            "required_data_schema", data_cfg.get("required_data_schema")
        ),
    )
    if len(dataset) == 0:
        task_msg = f" for task_id={requested_task_id!r}" if requested_task_id else ""
        raise ValueError(f"LeRobot demo dataset produced no samples{task_msg}")
    sample_idx = int(spec.get("sample_idx", 0))
    sample = dataset.load_intent_sample(sample_idx % len(dataset))
    _validate_lerobot_sample(sample, requested_task_id=requested_task_id)
    return LoadedDemo(
        intent_vision_features=sample.get("intent_vision_features", torch.empty(0)),
        intent_action=sample.get("intent_action", torch.empty(0, 324)).float(),
        intent_valid_mask=sample.get("intent_valid_mask"),
        metadata={
            "source": "lerobot",
            "sample_idx": sample_idx,
            "num_samples": len(dataset),
            "task_id": sample.get("task_id"),
            "raw_task_id": sample.get("raw_task_id"),
            "pair_type": sample.get("pair_type"),
            "pair_mode": getattr(dataset, "pair_mode", None),
            "split": getattr(dataset, "split", None),
            "intent_ep_idx": sample.get("intent_ep_idx"),
            "intent_episode_index": sample.get("intent_episode_index"),
            "intent_episode_id": sample.get("intent_episode_id"),
            "actor_ep_idx": sample.get("actor_ep_idx"),
            "actor_start_idx": sample.get("actor_start_idx"),
            "robot_id": sample.get("robot_id"),
            "dataset_paths": list(dataset_paths),
            "task_filter": task_filter,
        },
        intent_vision_attention_mask=sample.get("intent_vision_attention_mask"),
        intent_camera_valid_mask=sample.get("intent_camera_valid_mask"),
        intent_fused_tokens=sample.get("intent_fused_tokens"),
        intent_fused_token_validity=sample.get("intent_fused_token_validity"),
    )


def _canonical_pair_mode(pair_mode: Any) -> str:
    mode = str(pair_mode or "source_ratio").strip().lower()
    aliases = {
        "actor_window": "actor_window_random_intent",
        "random_intent": "actor_window_random_intent",
        "random_same_task_intent": "actor_window_random_intent",
        "fixed_intent": "actor_window_fixed_intent",
        "fixed_same_task_intent": "actor_window_fixed_intent",
    }
    return aliases.get(mode, mode)


def _resolve_demo_pair_mode(spec: Dict[str, Any], data_cfg: Dict[str, Any]) -> str:
    """Resolve demo pairing without allowing fixed-intent inference to drift."""
    mixing_cfg = dict(data_cfg.get("mixing", {}))
    configured = _canonical_pair_mode(mixing_cfg.get("pair_mode", data_cfg.get("pair_mode", "source_ratio")))
    requested_value = spec.get("pair_mode")
    requested = configured if requested_value is None else _canonical_pair_mode(requested_value)
    if configured == "actor_window_fixed_intent" and requested != configured:
        raise ValueError(
            "The model config requires actor_window_fixed_intent, but the demo spec "
            f"requested pair_mode={requested_value!r}. Fixed-intent inference cannot "
            "override the intent episode per sample."
        )
    return requested


def _configured_dataset_sources(data_cfg: Dict[str, Any]) -> list[dict[str, Any]]:
    return _dataset_groups_to_sources(data_cfg.get("dataset_groups")) or _dataset_sources_to_sources(
        data_cfg.get("dataset_sources")
    )


def _dataset_groups_to_sources(dataset_groups: Any) -> list[dict[str, Any]]:
    if not dataset_groups:
        return []
    sources: list[dict[str, Any]] = []
    for index, group in enumerate(dataset_groups):
        if isinstance(group, (str, Path)):
            path = str(group)
            sources.append({"name": Path(path).name, "dataset_paths": [path]})
            continue
        cfg = dict(group or {})
        name = str(cfg.get("name", f"dataset_group_{index}"))
        robot_id = str(cfg.get("robot_id", cfg.get("robot", name)))
        source_type = str(cfg.get("source_type", cfg.get("type", "dataset")))
        paths = [str(path) for path in cfg.get("dataset_paths", cfg.get("paths", []))]
        if not paths:
            continue
        source = dict(cfg)
        source["name"] = name
        source["source_type"] = source_type
        source["robot_id"] = robot_id
        source["dataset_paths"] = paths
        source.pop("paths", None)
        sources.append(source)
    return sources


def _dataset_sources_to_sources(dataset_sources: Any) -> list[dict[str, Any]]:
    if not dataset_sources:
        return []
    if isinstance(dataset_sources, (list, tuple)):
        return [_normalize_dataset_source_entry(item, index=index) for index, item in enumerate(dataset_sources)]

    sources: list[dict[str, Any]] = []
    for source_type, source_cfg in dict(dataset_sources).items():
        if isinstance(source_cfg, (list, tuple)):
            cfg: dict[str, Any] = {"dataset_paths": [str(path) for path in source_cfg]}
        else:
            cfg = dict(source_cfg or {})
        cfg.setdefault("name", str(source_type))
        cfg.setdefault("source_type", str(source_type))
        if "robot_id" not in cfg and "robot" not in cfg:
            cfg["robot_id"] = "human" if str(source_type) == "human" else str(source_type)
        sources.append(_normalize_dataset_source_entry(cfg, index=len(sources)))
    return sources


def _normalize_dataset_source_entry(source: Any, *, index: int) -> dict[str, Any]:
    if isinstance(source, (str, Path)):
        path = str(source)
        return {"name": Path(path).name, "dataset_paths": [path]}

    cfg = dict(source or {})
    paths = cfg.get("dataset_paths", cfg.get("paths", cfg.get("path", [])))
    if isinstance(paths, (str, Path)):
        paths = [str(paths)]
    else:
        paths = [str(path) for path in paths]
    cfg["dataset_paths"] = paths
    cfg.pop("paths", None)
    cfg.pop("path", None)
    cfg.setdefault("name", cfg.get("dataset_group", f"dataset_group_{index}"))
    cfg.setdefault("source_type", cfg.get("type", "dataset"))
    cfg.setdefault("robot_id", cfg.get("robot", cfg["name"]))
    return cfg


def _with_demo_dataset_paths(dataset_sources: list[dict[str, Any]], dataset_paths: list[str]) -> list[dict[str, Any]]:
    paths = [str(path) for path in dataset_paths if str(path)]
    if not dataset_sources or not paths:
        return dataset_sources

    if len(dataset_sources) == 1:
        source = dict(dataset_sources[0])
        source["dataset_paths"] = paths
        source.pop("paths", None)
        source.pop("path", None)
        return [source]

    if len(paths) == len(dataset_sources):
        patched: list[dict[str, Any]] = []
        for source, path in zip(dataset_sources, paths):
            item = dict(source)
            item["dataset_paths"] = [path]
            item.pop("paths", None)
            item.pop("path", None)
            patched.append(item)
        return patched

    source = dict(dataset_sources[0])
    source["dataset_paths"] = paths
    source.pop("paths", None)
    source.pop("path", None)
    return [source]


def _with_requested_task_filter(dataset_sources: Any, task_filter: list[str]) -> list[dict[str, Any]]:
    if isinstance(dataset_sources, (list, tuple)):
        sources = [
            _normalize_dataset_source_entry(source, index=index)
            if isinstance(source, (str, Path))
            else dict(source or {})
            for index, source in enumerate(dataset_sources)
        ]
    else:
        sources = _dataset_sources_to_sources(dataset_sources)
    requested = list(task_filter)
    patched: list[dict[str, Any]] = []
    for source in sources:
        item = dict(source)
        item["task_filter"] = requested
        paths = []
        for path_entry in item.get("dataset_paths", []):
            if isinstance(path_entry, dict):
                path_item = dict(path_entry)
                path_item["task_filter"] = requested
                paths.append(path_item)
            else:
                paths.append(path_entry)
        item["dataset_paths"] = paths
        patched.append(item)
    return patched


def _normalize_task_id(task_id: Optional[str]) -> Optional[str]:
    if task_id is None:
        return None
    task = str(task_id).strip().replace("\\", "/")
    return task or None


def _task_id_leaf(task_id: str) -> str:
    task = str(task_id).strip().replace("\\", "/")
    if ":" in task:
        task = task.split(":", 1)[1]
    return task.rsplit("/", 1)[-1]


def _is_qualified_task_id(task_id: str) -> bool:
    task = str(task_id).strip().replace("\\", "/")
    return "/" in task or ":" in task


def _task_id_matches(sample_task_id: Any, requested_task_id: Optional[str]) -> bool:
    if requested_task_id is None:
        return True
    sample = _normalize_task_id(str(sample_task_id)) if sample_task_id is not None else None
    requested = _normalize_task_id(requested_task_id)
    if sample is None or requested is None:
        return False
    if sample == requested:
        return True
    if not _is_qualified_task_id(requested):
        return _task_id_leaf(sample) == requested
    return False


def _normalize_task_filter(value: Any) -> Optional[list[str]]:
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        items = [str(value)]
    else:
        items = [str(item) for item in value]
    return [item for item in (item.strip() for item in items) if item]


def _apply_requested_task_filter(spec: Dict[str, Any], requested_task_id: Optional[str]) -> None:
    if requested_task_id is None or spec.get("task_filter") is not None:
        return
    spec["task_filter"] = [requested_task_id]


def _directory_demo_spec(path: Path, requested_task_id: Optional[str]) -> Dict[str, Any]:
    if _is_lerobot_task_dir(path):
        task_id = requested_task_id or path.name
        if requested_task_id is not None and path.name != requested_task_id:
            raise ValueError(
                f"demo_path points to task directory {path.name!r}, "
                f"but current eval task_id is {requested_task_id!r}"
            )
        return {"dataset_paths": [str(path.parent)], "sample_idx": 0, "task_filter": [task_id]}

    spec: Dict[str, Any] = {"dataset_paths": [str(path)], "sample_idx": 0}
    if requested_task_id is not None:
        task_path = path / requested_task_id
        if not _is_lerobot_task_dir(task_path):
            raise FileNotFoundError(
                f"demo_path root {path} does not contain a valid LeRobot task directory "
                f"for task_id={requested_task_id!r}: expected {task_path}"
            )
        spec["task_filter"] = [requested_task_id]
    return spec


def _is_lerobot_task_dir(path: Path) -> bool:
    return (path / "meta" / "info.json").is_file() and (path / "data").is_dir()


def _validate_lerobot_sample(sample: Dict[str, Any], *, requested_task_id: Optional[str]) -> None:
    raw_task_id = sample.get("raw_task_id")
    if not _task_id_matches(raw_task_id, requested_task_id):
        raise ValueError(
            f"Loaded demo sample task mismatch: expected raw_task_id={requested_task_id!r}, "
            f"got {raw_task_id!r}"
        )

    intent_action = torch.as_tensor(sample.get("intent_action", torch.empty(0, 324)), dtype=torch.float32)
    if intent_action.numel() == 0 or intent_action.ndim != 2 or intent_action.shape[-1] != 324:
        raise ValueError(f"Loaded demo has invalid intent_action shape: {tuple(intent_action.shape)}")
    if not torch.isfinite(intent_action).all():
        raise ValueError("Loaded demo intent_action contains NaN or Inf")
    if float(intent_action.abs().max().item()) == 0.0:
        raise ValueError("Loaded demo intent_action is all-zero")

    valid_mask = sample.get("intent_valid_mask")
    if valid_mask is not None:
        valid_tensor = torch.as_tensor(valid_mask)
        if valid_tensor.numel() == 0 or float(valid_tensor.float().sum().item()) <= 0.0:
            raise ValueError(
                "Loaded demo intent_valid_mask is empty/all-zero. "
                "This usually means the dataset sample failed and returned a zero fallback."
            )

    fused = sample.get("intent_fused_tokens")
    if fused is not None:
        fused_tensor = torch.as_tensor(fused, dtype=torch.float32)
        if fused_tensor.numel() == 0:
            raise ValueError("Loaded demo intent_fused_tokens is empty")
        if float(fused_tensor.abs().max().item()) == 0.0:
            raise ValueError(
                "Loaded demo intent_fused_tokens is all-zero. "
                "Refusing to use a placeholder intent for full evaluation."
            )
        return

    vision = torch.as_tensor(sample.get("intent_vision_features", torch.empty(0)))
    if vision.numel() == 0:
        raise ValueError("Loaded demo has neither intent_fused_tokens nor intent_vision_features")
    vision_float = vision.float()
    if not torch.isfinite(vision_float).all():
        raise ValueError("Loaded demo intent_vision_features contains NaN or Inf")
    if float(vision_float.abs().max().item()) == 0.0:
        raise ValueError("Loaded demo intent_vision_features is all-zero")
    vision_mask = sample.get("intent_vision_attention_mask")
    if vision_mask is not None:
        mask_tensor = torch.as_tensor(vision_mask, dtype=torch.bool)
        if mask_tensor.numel() == 0 or int(mask_tensor.sum().item()) <= 0:
            raise ValueError("Loaded demo intent_vision_attention_mask is empty/all-false")
