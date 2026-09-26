"""V-JEPA 离线特征缓存的路径、metadata 与校验工具。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping


SUPPORTED_VJEPA_FEATURE_FORMATS = {"pooled", "unpooled", "dense"}
SUPPORTED_VJEPA_CACHE_LAYOUTS = {"global", "source_dataset", "dataset_root"}
SUPPORTED_VJEPA_IDENTITY_POLICIES = {"full", "visual_only"}
SUPPORTED_VJEPA_CACHE_GRANULARITIES = {"episode", "window"}
CACHE_NAMESPACE_DIR = "by_encoder"
VISUAL_TEMPORAL_SAMPLING_KEYS = (
    "video_fps",
    "max_video_frames",
    "source_fps_fallback",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def stable_json_dumps(value: Any) -> str:
    """生成稳定 JSON 字符串，用于 hash 和 metadata 对比。"""
    return json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_json_hash(value: Any, *, length: int = 16) -> str:
    digest = hashlib.sha1(stable_json_dumps(value).encode("utf-8")).hexdigest()
    return digest[: int(length)]


def checkpoint_file_identity(
    path_like: str | Path,
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Return a cheap filesystem identity for a potentially large checkpoint."""
    path = Path(path_like).expanduser()
    if not path.is_absolute():
        root = (
            Path(project_root)
            if project_root is not None
            else Path(__file__).resolve().parents[1]
        )
        path = root / path
    path = path.resolve()
    identity: dict[str, Any] = {
        "resolved_path": str(path),
        "exists": path.is_file(),
    }
    try:
        stat = path.stat()
    except OSError:
        return identity
    identity.update(
        {
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "ctime_ns": int(stat.st_ctime_ns),
            "device": int(stat.st_dev),
            "inode": int(stat.st_ino),
        }
    )
    return identity


def visual_encoder_metadata(
    visual_cfg: Mapping[str, Any],
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Return the visual-encoder identity stored in feature-cache metadata.

    The configured path alone is insufficient: replacing a checkpoint in place
    would otherwise make old features appear current.  File size, nanosecond
    timestamps and inode identity detect checkpoint replacement without hashing
    a multi-gigabyte checkpoint on every launcher/preflight process.
    """
    keys = (
        "type",
        "feature_source",
        "weights_path",
        "checkpoint_key",
        "image_size",
        "patch_size",
        "tubelet_size",
        "max_frames_per_forward",
        "frames_per_forward_stride",
        "layer_aggregation",
        "camera_names",
        "num_cameras",
        # Multi-camera caches may either retain configured semantic slots or
        # trim invalid trailing views. This changes tensor shape semantics and
        # therefore must participate in cache identity/namespace selection.
        "camera_slot_policy",
        # Optional V3-only fingerprint. V2 configs omit it, so their namespaces
        # and metadata hashes remain byte-for-byte compatible.
        "v3_cache_identity",
    )
    metadata = {key: visual_cfg.get(key) for key in keys if key in visual_cfg}
    if (
        metadata.get("type") == "vjepa2_1"
        and metadata.get("feature_source") in {"precomputed", "dense_cache"}
    ):
        metadata["feature_source"] = "raw_video"

    weights_value = visual_cfg.get("weights_path")
    if weights_value is not None:
        metadata["weights_file_identity"] = checkpoint_file_identity(
            str(weights_value),
            project_root=project_root,
        )
    return _jsonable(metadata)


def build_vjepa_feature_cache_identity(
    *,
    dataset_path: str | Path,
    episode_index: int,
    camera_names: list[str],
    temporal_sampling: Mapping[str, Any],
    image_size: int,
    sparse_sample_rate: int | None = None,
    max_episode_frames: int | None = None,
    feature_format: str,
    visual_encoder: Mapping[str, Any] | None = None,
    visual_token_pooling: Mapping[str, Any] | None = None,
) -> str:
    """Build the lightweight identity used by resume/existence checks."""
    metadata = build_vjepa_feature_metadata(
        dataset_path=dataset_path,
        episode_index=episode_index,
        camera_names=camera_names,
        temporal_sampling=temporal_sampling,
        image_size=image_size,
        sparse_sample_rate=sparse_sample_rate,
        max_episode_frames=max_episode_frames,
        feature_format=feature_format,
        visual_encoder=visual_encoder,
        visual_token_pooling=visual_token_pooling,
    )
    return str(metadata["metadata_hash"])


def vjepa_cache_namespace(
    visual_encoder: Mapping[str, Any] | None,
    *,
    visual_token_pooling: Mapping[str, Any] | None = None,
) -> str:
    """Return a stable directory namespace for one visual encoder variant."""
    return "vjepa_" + stable_json_hash(
        {
            "visual_encoder": dict(visual_encoder or {}),
            "visual_token_pooling": dict(visual_token_pooling or {}),
        }
    )


def namespaced_cache_dir(
    cache_dir: str | Path,
    cache_namespace: str | None,
) -> Path:
    path = Path(cache_dir).expanduser()
    namespace = str(cache_namespace or "").strip()
    if not namespace:
        return path
    suffix = (CACHE_NAMESPACE_DIR, namespace)
    if len(path.parts) >= 2 and path.parts[-2:] == suffix:
        return path
    return path / CACHE_NAMESPACE_DIR / namespace


def with_visual_feature_cache_namespace(
    cache_config: Mapping[str, Any] | None,
    visual_cfg: Mapping[str, Any],
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Attach shared metadata and directory namespace to a cache config."""
    cfg = dict(cache_config or {})
    encoder = visual_encoder_metadata(visual_cfg, project_root=project_root)
    pooling = dict(visual_cfg.get("visual_token_pooling", {}) or {})
    cfg["visual_encoder"] = encoder
    cfg["cache_namespace"] = vjepa_cache_namespace(
        encoder,
        visual_token_pooling=pooling,
    )
    if str(cfg.get("format", "pooled")).lower() == "pooled":
        cfg["visual_token_pooling"] = pooling
    else:
        cfg.pop("visual_token_pooling", None)
    return cfg


def visual_temporal_sampling_metadata(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """只保留会改变视频取帧结果的时间采样字段。

    ``action_fps`` 只控制训练时的动作重采样；当前各 mode 的视频索引算法一致，
    因此二者都不应使已经生成的 V-JEPA 视觉特征失效。
    """
    cfg = dict(config or {})
    enabled = bool(cfg.get("enabled", False))
    metadata: dict[str, Any] = {"enabled": enabled}
    if enabled:
        for key in VISUAL_TEMPORAL_SAMPLING_KEYS:
            if key in cfg:
                metadata[key] = _jsonable(cfg[key])
    return metadata


def _slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    slug = slug.strip("._")
    return slug or "dataset"


def resolve_cache_dir(path_like: str | Path, *, project_root: str | Path | None = None) -> Path:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path.resolve()
    if project_root is None:
        project_root = Path(__file__).resolve().parents[1]
    return (Path(project_root).expanduser().resolve() / path).resolve()


def normalize_vjepa_cache_layout(value: Any | None) -> str:
    """归一化 V-JEPA 缓存目录布局。"""
    layout = str(value or "global").lower()
    if layout not in SUPPORTED_VJEPA_CACHE_LAYOUTS:
        raise ValueError(
            "V-JEPA cache_layout must be one of "
            f"{sorted(SUPPORTED_VJEPA_CACHE_LAYOUTS)}, got {layout!r}"
        )
    return layout


def resolve_vjepa_cache_base(
    cache_dir: str | Path,
    *,
    dataset_path: str | Path,
    cache_layout: str = "global",
    dataset_root_path: str | Path | None = None,
) -> Path:
    """解析某个源数据集对应的 V-JEPA 缓存根目录。"""
    layout = normalize_vjepa_cache_layout(cache_layout)
    path = Path(cache_dir).expanduser()
    if layout == "global":
        return path.resolve()
    if path.is_absolute():
        return path.resolve()
    if layout == "dataset_root":
        if dataset_root_path is None:
            dataset_root = Path(dataset_path).expanduser().resolve().parent
        else:
            dataset_root = Path(dataset_root_path).expanduser().resolve()
        return dataset_root / path
    return Path(dataset_path).expanduser().resolve() / path


def normalize_visual_feature_cache_config(
    config: Mapping[str, Any] | None,
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """归一化训练数据加载器使用的 V-JEPA cache 配置。"""
    cfg = dict(config or {})
    enabled = bool(cfg.get("enabled", False))
    feature_format = str(cfg.get("format", "pooled")).lower()
    if feature_format not in SUPPORTED_VJEPA_FEATURE_FORMATS:
        raise ValueError(
            "data.visual_feature_cache.format must be one of "
            f"{sorted(SUPPORTED_VJEPA_FEATURE_FORMATS)}, got {feature_format!r}"
        )
    missing_policy = str(cfg.get("missing_policy", "error")).lower()
    if missing_policy not in {"error"}:
        raise ValueError("data.visual_feature_cache.missing_policy currently only supports 'error'")
    cache_layout = normalize_vjepa_cache_layout(cfg.get("cache_layout", cfg.get("layout", "global")))
    identity_policy = str(cfg.get("identity_policy", "full")).strip().lower()
    if identity_policy not in SUPPORTED_VJEPA_IDENTITY_POLICIES:
        raise ValueError(
            "data.visual_feature_cache.identity_policy must be one of "
            f"{sorted(SUPPORTED_VJEPA_IDENTITY_POLICIES)}, got {identity_policy!r}"
        )
    if "cache_dir" in cfg:
        cache_dir = cfg["cache_dir"]
    elif cache_layout in {"source_dataset", "dataset_root"}:
        cache_dir = "vjepa_feature_cache"
    else:
        cache_dir = "outputs/vjepa_feature_cache"
    cache_namespace = str(cfg.get("cache_namespace", "")).strip()
    if not cache_namespace and "visual_encoder" in cfg:
        cache_namespace = vjepa_cache_namespace(
            cfg.get("visual_encoder"),
            visual_token_pooling=cfg.get("visual_token_pooling"),
        )
    cache_dir = namespaced_cache_dir(cache_dir, cache_namespace)
    granularity = str(cfg.get("granularity", "episode")).strip().lower()
    if granularity not in SUPPORTED_VJEPA_CACHE_GRANULARITIES:
        raise ValueError(
            "V-JEPA cache granularity must be one of "
            f"{sorted(SUPPORTED_VJEPA_CACHE_GRANULARITIES)}, got {granularity!r}"
        )
    normalized = {
        "enabled": enabled,
        "cache_dir": (
            Path(cache_dir).expanduser()
            if cache_layout in {"source_dataset", "dataset_root"}
            else resolve_cache_dir(cache_dir, project_root=project_root)
        ),
        "cache_layout": cache_layout,
        "format": feature_format,
        "missing_policy": missing_policy,
        "strict_metadata": bool(cfg.get("strict_metadata", True)),
        "identity_policy": identity_policy,
        "cache_namespace": cache_namespace,
        "granularity": granularity,
    }
    for key in ("visual_encoder", "visual_token_pooling", "action_normalizer"):
        if key in cfg:
            normalized[key] = _jsonable(cfg[key])
    return normalized


def source_dataset_slug(dataset_path: str | Path) -> str:
    path = Path(dataset_path).expanduser().resolve()
    parent = _slugify(path.parent.name)
    name = _slugify(path.name)
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:10]
    return f"{parent}__{name}__{digest}"


def vjepa_feature_cache_path(
    cache_dir: str | Path,
    *,
    dataset_path: str | Path,
    episode_index: int,
    feature_format: str,
    cache_layout: str = "global",
    dataset_root_path: str | Path | None = None,
    window_start: int | None = None,
) -> Path:
    feature_format = str(feature_format).lower()
    if feature_format not in SUPPORTED_VJEPA_FEATURE_FORMATS:
        raise ValueError(f"Unsupported V-JEPA feature format: {feature_format!r}")
    cache_base = resolve_vjepa_cache_base(
        cache_dir,
        dataset_path=dataset_path,
        cache_layout=cache_layout,
        dataset_root_path=dataset_root_path,
    )
    layout = normalize_vjepa_cache_layout(cache_layout)
    filename = f"episode_{int(episode_index):06d}.pt"
    if window_start is not None:
        filename = (
            f"episode_{int(episode_index):06d}_start_{int(window_start):06d}.pt"
        )
    if layout == "source_dataset":
        return cache_base / feature_format / filename
    return (
        cache_base
        / feature_format
        / source_dataset_slug(dataset_path)
        / filename
    )


def build_vjepa_feature_metadata(
    *,
    dataset_path: str | Path,
    episode_index: int,
    camera_names: list[str],
    temporal_sampling: Mapping[str, Any],
    image_size: int,
    sparse_sample_rate: int | None = None,
    max_episode_frames: int | None = None,
    feature_format: str,
    visual_encoder: Mapping[str, Any] | None = None,
    visual_token_pooling: Mapping[str, Any] | None = None,
    feature_shape: list[int] | None = None,
    feature_dtype: str | None = None,
    data_schema: str | None = None,
    action_representation: str | None = None,
    action_normalizer: Mapping[str, Any] | None = None,
    window_start: int | None = None,
    window_end: int | None = None,
    sampled_frame_indices: list[int] | None = None,
) -> dict[str, Any]:
    """构造单条缓存样本的 metadata。"""
    temporal_sampling_meta = _jsonable(dict(temporal_sampling))
    uses_temporal_sampling = bool(
        isinstance(temporal_sampling_meta, Mapping)
        and temporal_sampling_meta.get("enabled", False)
    )
    metadata: dict[str, Any] = {
        "cache_version": 2 if window_start is not None else 1,
        "source_dataset_path": str(Path(dataset_path).expanduser().resolve()),
        "source_dataset_slug": source_dataset_slug(dataset_path),
        "episode_index": int(episode_index),
        "camera_names": [str(name) for name in camera_names],
        # 保留完整配置用于追踪，但 cache 兼容性只由下面的视觉子集决定。
        "temporal_sampling": temporal_sampling_meta,
        "visual_temporal_sampling": visual_temporal_sampling_metadata(temporal_sampling_meta),
        "image_size": int(image_size),
        "feature_format": str(feature_format).lower(),
    }
    if window_start is not None:
        if window_end is None or int(window_end) <= int(window_start):
            raise ValueError(
                f"window cache requires window_end > window_start, got "
                f"{window_start}/{window_end}"
            )
        metadata.update(
            {
                "cache_granularity": "window",
                "context_scope": "window_local",
                "window_start": int(window_start),
                "window_end": int(window_end),
            }
        )
        if sampled_frame_indices is not None:
            metadata["sampled_frame_indices"] = [
                int(index) for index in sampled_frame_indices
            ]
    else:
        metadata["cache_granularity"] = "episode"
    if not uses_temporal_sampling:
        if sparse_sample_rate is not None:
            metadata["sparse_sample_rate"] = int(sparse_sample_rate)
        if max_episode_frames is not None:
            metadata["max_episode_frames"] = int(max_episode_frames)
    if visual_encoder is not None:
        metadata["visual_encoder"] = _jsonable(dict(visual_encoder))
    if visual_token_pooling is not None:
        metadata["visual_token_pooling"] = _jsonable(dict(visual_token_pooling))
    if feature_shape is not None:
        metadata["feature_shape"] = [int(dim) for dim in feature_shape]
    if feature_dtype is not None:
        metadata["feature_dtype"] = str(feature_dtype)
    if data_schema is not None:
        metadata["data_schema"] = str(data_schema)
    if action_representation is not None:
        metadata["action_representation"] = str(action_representation)
    if action_normalizer is not None:
        metadata["action_normalizer"] = _jsonable(dict(action_normalizer))
    metadata["metadata_hash"] = stable_json_hash(
        {key: value for key, value in metadata.items() if key != "metadata_hash"}
    )
    return metadata


def validate_vjepa_feature_metadata(
    cached: Mapping[str, Any] | None,
    expected: Mapping[str, Any],
    *,
    strict: bool = True,
    identity_policy: str = "full",
) -> None:
    """校验缓存 metadata，避免把不同采样/相机配置的特征静默混用。"""
    if cached is None:
        raise ValueError("V-JEPA feature cache is missing metadata")
    expected_temporal = visual_temporal_sampling_metadata(
        expected.get("visual_temporal_sampling", expected.get("temporal_sampling"))
    )
    uses_temporal_sampling = bool(
        isinstance(expected_temporal, Mapping)
        and expected_temporal.get("enabled", False)
    )
    required_keys = [
        "source_dataset_path",
        "episode_index",
        "camera_names",
        "image_size",
        "feature_format",
    ]
    if expected.get("cache_granularity") == "window":
        required_keys.extend(
            [
                "cache_granularity",
                "context_scope",
                "window_start",
                "window_end",
                "sampled_frame_indices",
            ]
        )
    if not uses_temporal_sampling:
        required_keys.extend(["sparse_sample_rate", "max_episode_frames"])
    identity_policy = str(identity_policy).strip().lower()
    if identity_policy not in SUPPORTED_VJEPA_IDENTITY_POLICIES:
        raise ValueError(
            "V-JEPA identity_policy must be one of "
            f"{sorted(SUPPORTED_VJEPA_IDENTITY_POLICIES)}, got {identity_policy!r}"
        )
    if identity_policy == "full":
        for optional_identity_key in ("data_schema", "action_representation"):
            if optional_identity_key in expected:
                required_keys.append(optional_identity_key)
        if "action_normalizer" in expected:
            required_keys.append("action_normalizer")
    if not strict:
        required_keys = ["episode_index", "feature_format"]
    mismatches: list[str] = []
    for key in required_keys:
        cached_value = _jsonable(cached.get(key))
        expected_value = _jsonable(expected.get(key))
        if stable_json_dumps(cached_value) != stable_json_dumps(expected_value):
            mismatches.append(f"{key}: cached={cached_value!r}, expected={expected_value!r}")
    if strict:
        cached_temporal = visual_temporal_sampling_metadata(
            cached.get("visual_temporal_sampling", cached.get("temporal_sampling"))
        )
        if stable_json_dumps(cached_temporal) != stable_json_dumps(expected_temporal):
            mismatches.append(
                "visual_temporal_sampling: "
                f"cached={cached_temporal!r}, expected={expected_temporal!r}"
            )
        for key in ("visual_encoder", "visual_token_pooling"):
            if key not in expected:
                continue
            cached_value = _jsonable(cached.get(key))
            expected_value = _jsonable(expected.get(key))
            if (
                key == "visual_encoder"
                and isinstance(cached_value, Mapping)
                and isinstance(expected_value, Mapping)
                and "weights_file_identity" not in cached_value
            ):
                # Legacy caches predate filesystem checkpoint fingerprints.
                # Their remaining encoder fields still have to match exactly;
                # namespace adoption adds a sidecar tied to the current file.
                expected_value = {
                    name: value
                    for name, value in expected_value.items()
                    if name != "weights_file_identity"
                }
            if stable_json_dumps(cached_value) != stable_json_dumps(expected_value):
                mismatches.append(f"{key}: cached={cached_value!r}, expected={expected_value!r}")
    if mismatches:
        joined = "; ".join(mismatches)
        raise ValueError(f"V-JEPA feature cache metadata mismatch: {joined}")
