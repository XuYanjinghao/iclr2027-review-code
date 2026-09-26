#!/usr/bin/env python
"""离线生成 V-JEPA 特征缓存。

示例：
    conda run -n dex_env \
      python scripts/precompute_vjepa_features.py --config configs/vjepa_extraction/vjepa_precompute.yaml
"""

from __future__ import annotations

import argparse
import bisect
import itertools
import json
import os
import random
import sys
import threading
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from collections.abc import Sequence as SequenceABC
from typing import Any, Callable, Iterable, Mapping, MutableMapping, Sequence

import torch
import torch.nn.functional as F
import yaml
import numpy as np
from decord import VideoReader, cpu
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.task_lerobot_dataset import MultiTaskLeRobotDataset
from dataset.global_episode_index import load_or_build_global_episode_index
from dataset.lerobot_dataset import resolve_episode_video_source
from dataset.action_preprocessing import (
    action_normalizer_metadata,
    resolve_action_normalizer_representation,
)
from dataset.temporal_sampling import (
    build_causal_visual_context_indices,
    build_temporal_sampling_plan,
    normalize_temporal_sampling_config,
)
from dataset.vjepa_feature_cache import (
    SUPPORTED_VJEPA_FEATURE_FORMATS,
    build_vjepa_feature_cache_identity,
    build_vjepa_feature_metadata,
    normalize_vjepa_cache_layout,
    namespaced_cache_dir,
    resolve_vjepa_cache_base,
    stable_json_hash,
    validate_vjepa_feature_metadata,
    visual_encoder_metadata,
    vjepa_cache_namespace,
    vjepa_feature_cache_path,
)
from models.v2.visual import VisualTokenPooler
from train.common.config import load_config


def _resolve_project_path(path_like: str | Path) -> Path:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def normalize_feature_formats(value: Any) -> list[str]:
    """解析 pooled/unpooled/dense/both 配置。"""
    if value is None:
        raw_values: Iterable[Any] = ["pooled"]
    elif isinstance(value, str):
        raw_values = [value]
    else:
        raw_values = list(value)
    formats: list[str] = []
    for item in raw_values:
        name = str(item).lower()
        if name == "both":
            candidates = ["pooled", "unpooled"]
        else:
            candidates = [name]
        for candidate in candidates:
            if candidate not in SUPPORTED_VJEPA_FEATURE_FORMATS:
                raise ValueError(
                    f"feature_formats 仅支持 {sorted(SUPPORTED_VJEPA_FEATURE_FORMATS)} 或 both，"
                    f"got {candidate!r}"
                )
            if candidate not in formats:
                formats.append(candidate)
    return formats


def normalize_batch_size(value: Any) -> int:
    """解析离线预计算 batch size。"""
    batch_size = int(value if value is not None else 1)
    if batch_size <= 0:
        raise ValueError(f"batch_size 必须为正整数，got {batch_size}")
    return batch_size


def _dtype_from_config(name: str) -> torch.dtype:
    normalized = str(name).lower()
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported feature dtype: {name!r}")


def _metadata_visual_encoder_cfg(visual_cfg: Mapping[str, Any]) -> dict[str, Any]:
    return visual_encoder_metadata(visual_cfg, project_root=PROJECT_ROOT)


def _resolve_visual_encoder_cfg(train_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the frozen V-JEPA branch for V2/V3 Stage-1 and V3 Stage-2."""
    model_cfg = dict(train_cfg.get("model", {}))
    if "v3_encoder" in model_cfg:
        return dict(dict(model_cfg.get("v3_encoder", {})).get("visual", {}))
    if "actor_visual" in model_cfg:
        return dict(model_cfg.get("actor_visual", {}))
    intent_cfg = dict(model_cfg.get("intent_encoder", {}))
    return dict(intent_cfg.get("visual_encoder", {}))


def build_manifest_record(
    *,
    split: str,
    cache_path: str | Path,
    metadata: Mapping[str, Any],
    feature_format: str,
) -> dict[str, Any]:
    """构造 manifest.jsonl 的单行记录。"""
    record = {
        "split": str(split),
        "cache_path": str(Path(cache_path)),
        "feature_format": str(feature_format),
        "source_dataset_path": metadata.get("source_dataset_path"),
        "source_dataset_slug": metadata.get("source_dataset_slug"),
        "episode_index": int(metadata.get("episode_index", -1)),
        "feature_shape": metadata.get("feature_shape"),
        "feature_dtype": metadata.get("feature_dtype"),
        "metadata_hash": metadata.get("metadata_hash", stable_json_hash(metadata)),
    }
    for key in ("cache_granularity", "context_scope", "window_start", "window_end"):
        if key in metadata:
            record[key] = metadata[key]
    return record


def _load_precompute_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Precompute config must be a YAML mapping: {path}")
    return cfg


def _apply_precompute_overrides(
    train_cfg: MutableMapping[str, Any],
    precompute_cfg: Mapping[str, Any],
) -> None:
    """应用仅用于离线预计算的取帧与视觉池化配置。"""
    temporal_override = precompute_cfg.get("temporal_sampling")
    if temporal_override is not None:
        if not isinstance(temporal_override, Mapping):
            raise ValueError("temporal_sampling override must be a YAML mapping")
        data_cfg = train_cfg.setdefault("data", {})
        current = dict(data_cfg.get("temporal_sampling", {}))
        data_cfg["temporal_sampling"] = {**current, **dict(temporal_override)}

    pooling_override = precompute_cfg.get("visual_token_pooling")
    if pooling_override is not None:
        if not isinstance(pooling_override, Mapping):
            raise ValueError("visual_token_pooling override must be a YAML mapping")
        model_cfg = train_cfg.setdefault("model", {})
        if "v3_encoder" in model_cfg:
            visual_cfg = model_cfg.setdefault("v3_encoder", {}).setdefault("visual", {})
        else:
            intent_cfg = model_cfg.setdefault("intent_encoder", {})
            visual_cfg = intent_cfg.setdefault("visual_encoder", {})
        current = dict(visual_cfg.get("visual_token_pooling", {}))
        visual_cfg["visual_token_pooling"] = {**current, **dict(pooling_override)}


class _PrecomputeDatasetCollection(Dataset):
    """Index-compatible view over datasets with different per-root task filters."""

    def __init__(self, parts: Sequence[MultiTaskLeRobotDataset]) -> None:
        self.parts = list(parts)
        self.cumulative_sizes: list[int] = []
        total = 0
        for part in self.parts:
            total += len(part)
            self.cumulative_sizes.append(total)

    def __len__(self) -> int:
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def __getitem__(self, index: int):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        part_index = next(
            idx for idx, cumulative in enumerate(self.cumulative_sizes) if index < cumulative
        )
        previous = 0 if part_index == 0 else self.cumulative_sizes[part_index - 1]
        return self.parts[part_index][index - previous]


class _IndexedPrecomputeDataset(Dataset):
    """Return source indices so prefetched samples retain record identity."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        return int(index), self.dataset[index]


class _DirectVideoPrecomputeDataset(Dataset):
    """Decode only the video frames required by V-JEPA cache generation.

    The training dataset path also loads parquet actions, performs
    normalization, and assembles every training field. None of that is used by
    visual precomputation. This dataset consumes the already validated record
    index directly and groups adjacent windows from one MP4 into a single
    VideoReader call through ``__getitems__``.
    """

    def __init__(
        self,
        records: Sequence,
        *,
        image_size: int,
        video_decode_threads: int,
    ) -> None:
        self.records = records
        self.image_size = int(image_size)
        self.video_decode_threads = max(1, int(video_decode_threads))

    def __len__(self) -> int:
        return len(self.records)

    def _resize(self, decoded: np.ndarray) -> np.ndarray:
        if tuple(decoded.shape[1:3]) == (self.image_size, self.image_size):
            return decoded
        tensor = torch.from_numpy(decoded).permute(0, 3, 1, 2).float()
        height, width = tensor.shape[-2:]
        scale = self.image_size / min(height, width)
        resized_height = max(self.image_size, int(round(height * scale)))
        resized_width = max(self.image_size, int(round(width * scale)))
        tensor = F.interpolate(
            tensor,
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
        )
        top = (resized_height - self.image_size) // 2
        left = (resized_width - self.image_size) // 2
        tensor = tensor[
            :,
            :,
            top : top + self.image_size,
            left : left + self.image_size,
        ]
        return tensor.round().clamp_(0, 255).byte().permute(0, 2, 3, 1).numpy()

    def __getitem__(self, index: int):
        return self.__getitems__([int(index)])[0]

    def __getitems__(self, indices: Sequence[int]):
        indexed_records = [(int(index), self.records[int(index)]) for index in indices]
        grouped: dict[
            tuple[str, int, tuple[str, ...], str | None, int, int | None],
            list[tuple[int, Mapping[str, Any]]],
        ] = defaultdict(list)
        for index, record in indexed_records:
            sampled = record.get("sampled_frame_indices")
            if sampled is None or not sampled:
                raise ValueError(
                    "direct video precompute requires explicit sampled_frame_indices "
                    f"for source index {index}"
                )
            key = (
                str(record["source_dataset_path"]),
                int(record["episode_index"]),
                tuple(str(name) for name in record["camera_names"]),
                str(record["video_file"]) if record.get("video_file") else None,
                int(record.get("video_start_frame", 0) or 0),
                (
                    int(record["video_end_frame"])
                    if record.get("video_end_frame") is not None
                    else None
                ),
            )
            grouped[key].append((index, record))

        outputs: dict[int, tuple[int, dict[str, Any]]] = {}
        for (
            dataset_path,
            episode_index,
            camera_names,
            video_file,
            video_start_frame,
            video_end_frame,
        ), group in grouped.items():
            requested_union = sorted(
                {
                    int(frame_index)
                    for _, record in group
                    for frame_index in record["sampled_frame_indices"]
                }
            )
            decoded_by_camera: list[dict[int, np.ndarray]] = []
            camera_validity: list[bool] = []
            resolved_video_paths: list[Path] = []
            for camera_name in camera_names:
                video_path, camera_start_frame, camera_end_frame = resolve_episode_video_source(
                    dataset_path,
                    {
                        "episode_index": episode_index,
                        "video_file": video_file,
                        "video_start_frame": video_start_frame,
                        "video_end_frame": video_end_frame,
                    },
                    camera_name,
                )
                resolved_video_paths.append(video_path)
                if not video_path.is_file():
                    # Multi-camera DexJoCo tasks can legitimately omit one
                    # configured view for an episode. Preserve the configured
                    # camera slot with zero pixels and carry its invalidity to
                    # the frozen encoder/cache instead of shifting view order.
                    zero_frame = np.zeros(
                        (self.image_size, self.image_size, 3), dtype=np.uint8
                    )
                    decoded_by_camera.append(
                        {frame_index: zero_frame for frame_index in requested_union}
                    )
                    camera_validity.append(False)
                    continue
                try:
                    reader = VideoReader(
                        str(video_path),
                        ctx=cpu(0),
                        num_threads=self.video_decode_threads,
                    )
                    physical_indices = [
                        camera_start_frame + frame_index
                        for frame_index in requested_union
                    ]
                    if not physical_indices:
                        raise IndexError("direct video precompute received no frame indices")
                    if (
                        camera_end_frame is not None
                        and physical_indices[-1] >= camera_end_frame
                    ):
                        raise IndexError(
                            f"requested virtual frame {requested_union[-1]} outside "
                            f"[{camera_start_frame}, {camera_end_frame})"
                        )
                    if physical_indices[-1] >= len(reader):
                        raise IndexError(
                            f"requested frame {physical_indices[-1]} but video has {len(reader)} frames"
                        )
                    decoded = reader.get_batch(physical_indices).asnumpy()
                except Exception as exc:
                    raise RuntimeError(
                        f"failed to decode required V3 video frames from {video_path}: {exc}"
                    ) from exc
                decoded = self._resize(decoded)
                decoded_by_camera.append(
                    {
                        frame_index: decoded[position]
                        for position, frame_index in enumerate(requested_union)
                    }
                )
                camera_validity.append(True)

            if not any(camera_validity):
                missing = "\n  - ".join(str(path) for path in resolved_video_paths)
                raise FileNotFoundError(
                    "all configured camera videos are missing for "
                    f"episode={episode_index}:\n  - {missing}"
                )

            for index, record in group:
                requested = [int(value) for value in record["sampled_frame_indices"]]
                frames_by_camera = [
                    np.stack([camera_frames[value] for value in requested], axis=0)
                    for camera_frames in decoded_by_camera
                ]
                video_np = np.stack(frames_by_camera, axis=1)
                video = torch.from_numpy(video_np).permute(0, 1, 4, 2, 3).contiguous()
                outputs[index] = (
                    index,
                    {
                        "demo_vision_features": video,
                        "camera_valid_mask": torch.as_tensor(
                            camera_validity, dtype=torch.bool
                        ),
                        "sampled_video_indices": requested,
                    },
                )
        return [outputs[int(index)] for index in indices]


def _collate_precompute_batch(indexed_samples):
    indices, samples = zip(*indexed_samples)
    raw_video, frame_validity, camera_validity, frame_counts = _collate_raw_video_batch(samples)
    sampled_video_indices = [
        [int(index) for index in torch.as_tensor(sample["sampled_video_indices"]).tolist()]
        for sample in samples
    ]
    return (
        list(indices),
        raw_video,
        frame_validity,
        camera_validity,
        frame_counts,
        sampled_video_indices,
    )


def _configure_precompute_worker(
    _: int,
    *,
    worker_threads: int,
    video_cache_size: int,
    parquet_cache_size: int,
    episode_cache_size: int,
) -> None:
    torch.set_num_threads(max(1, int(worker_threads)))
    # Offline precomputation is a one-pass scan over millions of windows. The
    # training-time episode/video LRUs have virtually no reuse here, but each
    # DataLoader process owns a private copy and can otherwise grow by many
    # GiB. Configure the process-local globals explicitly because spawn workers
    # import the module afresh instead of inheriting values set by the parent.
    from dataset.lerobot_dataset import (
        set_episode_cache_size,
        set_parquet_cache_size,
        set_video_cache_size,
    )

    set_video_cache_size(max(0, int(video_cache_size)))
    set_parquet_cache_size(max(0, int(parquet_cache_size)))
    set_episode_cache_size(max(0, int(episode_cache_size)))


class _SequenceView(SequenceABC):
    def __init__(self, source: Sequence, start: int = 0, stop: int | None = None) -> None:
        self.source = source
        self.start = max(0, int(start))
        source_stop = len(source) if stop is None else min(len(source), int(stop))
        self.stop = max(self.start, source_stop)

    def __len__(self) -> int:
        return self.stop - self.start

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step != 1:
                return [self[position] for position in range(start, stop, step)]
            return _SequenceView(self.source, self.start + start, self.start + stop)
        position = int(index)
        if position < 0:
            position += len(self)
        if position < 0 or position >= len(self):
            raise IndexError(position)
        return self.source[self.start + position]


class _PrecomputeRecordIndex(SequenceABC):
    """Lazy metadata view aligned one-to-one with source dataset indices."""

    def __init__(self, dataset: Dataset) -> None:
        self.spans: list[dict[str, Any]] = []
        self.cumulative_sizes: list[int] = []
        self._task_paths: dict[int, str] = {}
        self._relative_video_indices: dict[tuple[int, int, float | None], list[int]] = {}
        total = 0
        for part in getattr(dataset, "parts", [dataset]):
            source_entry = dict(getattr(part, "_precompute_source_entry", {}) or {})
            cameras = tuple(
                source_entry.get("camera_names", part.camera_names or ["first_person"])
            )
            required_schema = source_entry.get(
                "required_data_schema", part.required_data_schema
            )
            cache_cfg = dict(source_entry.get("visual_feature_cache", {}) or {})
            for task_group in part.datasets:
                total += len(task_group)
                self.spans.append(
                    {
                        "part": part,
                        "task_group": task_group,
                        "dataset_root_path": str(task_group.dataset_path.resolve()),
                        "camera_names": cameras,
                        "required_data_schema": required_schema,
                        "visual_feature_cache": cache_cfg,
                    }
                )
                self.cumulative_sizes.append(total)

    def __len__(self) -> int:
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step != 1:
                return [self[position] for position in range(start, stop, step)]
            return _SequenceView(self, start, stop)
        global_index = int(index)
        if global_index < 0:
            global_index += len(self)
        if global_index < 0 or global_index >= len(self):
            raise IndexError(global_index)
        span_index = bisect.bisect_right(self.cumulative_sizes, global_index)
        previous = 0 if span_index == 0 else self.cumulative_sizes[span_index - 1]
        span = self.spans[span_index]
        ep_info = span["task_group"].episodes[global_index - previous]
        task_dataset = ep_info["task_dataset"]
        episode_data = ep_info["episode_data"]
        task_key = id(task_dataset)
        source_dataset_path = self._task_paths.get(task_key)
        if source_dataset_path is None:
            source_dataset_path = str(task_dataset.dataset_path.resolve())
            self._task_paths[task_key] = source_dataset_path

        window_start = episode_data.get("window_start")
        window_end = episode_data.get("window_end")
        sampled_frame_indices = None
        if window_start is not None:
            window_frames = int(window_end) - int(window_start)
            metadata_fps = task_dataset.meta_info.get("fps")
            temporal_cfg = span["part"].temporal_sampling
            if bool(temporal_cfg.get("causal_visual_context", False)):
                sampled_frame_indices = build_causal_visual_context_indices(
                    current_index=int(window_start),
                    num_frames=int(episode_data["num_frames"]),
                    video_fps=float(temporal_cfg["video_fps"]),
                    metadata_fps=metadata_fps,
                    fallback_fps=float(temporal_cfg["source_fps_fallback"]),
                ).astype(int).tolist()
            else:
                plan_key = (
                    span_index,
                    window_frames,
                    None if metadata_fps is None else float(metadata_fps),
                )
                relative_indices = self._relative_video_indices.get(plan_key)
                if relative_indices is None:
                    plan = build_temporal_sampling_plan(
                        num_frames=window_frames,
                        config=temporal_cfg,
                        metadata_fps=metadata_fps,
                    )
                    relative_indices = plan.video_indices.astype(int).tolist()
                    self._relative_video_indices[plan_key] = relative_indices
                sampled_frame_indices = [
                    int(window_start) + offset for offset in relative_indices
                ]

        return {
            "index": global_index,
            "dataset_root_path": span["dataset_root_path"],
            "source_dataset_path": source_dataset_path,
            "episode_index": int(episode_data["episode_index"]),
            "video_file": episode_data.get("video_file"),
            "video_start_frame": int(
                episode_data.get("video_start_frame", 0) or 0
            ),
            "video_end_frame": (
                int(episode_data["video_end_frame"])
                if episode_data.get("video_end_frame") is not None
                else None
            ),
            "window_start": int(window_start) if window_start is not None else None,
            "window_end": int(window_end) if window_end is not None else None,
            "sampled_frame_indices": sampled_frame_indices,
            "task_id": ep_info.get("task_id"),
            "camera_names": span["camera_names"],
            "required_data_schema": span["required_data_schema"],
            "visual_feature_cache": span["visual_feature_cache"],
        }


class _RangeBatchSampler:
    def __init__(self, start: int, stop: int, batch_size: int) -> None:
        self.start = int(start)
        self.stop = max(self.start, int(stop))
        self.batch_size = normalize_batch_size(batch_size)

    def __len__(self) -> int:
        return _ceil_div(self.stop - self.start, self.batch_size)

    def __iter__(self):
        for start in range(self.start, self.stop, self.batch_size):
            yield list(range(start, min(start + self.batch_size, self.stop)))


def _merge_precompute_chunks(chunks, target_batch_size: int):
    """Merge small independently decoded loader chunks into GPU batches.

    A PyTorch DataLoader assigns one complete sampler batch to one worker.  If
    that sampler batch is also the (large) V-JEPA inference batch, extra
    workers cannot cooperate on preparing it and the GPU receives data in
    coarse bursts.  This merger keeps worker jobs small while preserving the
    large inference batch used by the frozen backbone.
    """
    target_batch_size = normalize_batch_size(target_batch_size)
    buffered = []
    buffered_rows = 0

    def cat_rows(items, position: int) -> torch.Tensor:
        tensors = [item[position] for item in items]
        if len(tensors) == 1:
            return tensors[0]
        if tensors[0].is_pinned():
            output = torch.empty(
                (sum(tensor.shape[0] for tensor in tensors), *tensors[0].shape[1:]),
                dtype=tensors[0].dtype,
                device=tensors[0].device,
                pin_memory=True,
            )
            return torch.cat(tensors, dim=0, out=output)
        return torch.cat(tensors, dim=0)

    def merge(items):
        try:
            return (
                [index for item in items for index in item[0]],
                cat_rows(items, 1),
                cat_rows(items, 2),
                cat_rows(items, 3),
                [count for item in items for count in item[4]],
                [indices for item in items for indices in item[5]],
            )
        except RuntimeError as exc:
            raise RuntimeError(
                "Cannot merge decoded chunks with different padded video geometry; "
                "set --decode-batch-size equal to --batch-size for this dataset."
            ) from exc

    for chunk in chunks:
        chunk_rows = len(chunk[0])
        if chunk_rows <= 0:
            continue
        buffered.append(chunk)
        buffered_rows += chunk_rows
        if buffered_rows == target_batch_size:
            yield merge(buffered)
            buffered = []
            buffered_rows = 0
        elif buffered_rows > target_batch_size:
            raise RuntimeError(
                "Decoded chunk crossed the inference batch boundary; require "
                "batch_size % decode_batch_size == 0."
            )
    if buffered:
        yield merge(buffered)


def _dataset_specs(train_cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Resolve sources without dropping per-dataset schema/camera/cache settings."""
    data_cfg = dict(train_cfg.get("data", {}))
    global_filter = data_cfg.get("task_filter")
    specs: list[dict[str, Any]] = []

    def add_paths(paths: Sequence[Any], inherited_filter: Any = None) -> None:
        for entry in paths:
            if isinstance(entry, Mapping):
                normalized = dict(entry)
                if not bool(normalized.get("enabled", True)):
                    continue
                path = entry.get("path", entry.get("dataset_path", entry.get("root")))
                task_filter = entry.get("task_filter", inherited_filter)
            else:
                normalized = {}
                path = entry
                task_filter = inherited_filter
            if path in (None, ""):
                continue
            normalized["path"] = str(_resolve_project_path(path))
            normalized["task_filter"] = (
                None if task_filter is None else [str(item) for item in task_filter]
            )
            if normalized not in specs:
                specs.append(normalized)

    add_paths(list(data_cfg.get("dataset_paths", [])), global_filter)
    for group in list(data_cfg.get("dataset_groups", []) or []):
        if isinstance(group, (str, Path)):
            add_paths([group], global_filter)
            continue
        group_cfg = dict(group or {})
        add_paths(
            list(group_cfg.get("dataset_paths", group_cfg.get("paths", [])) or []),
            group_cfg.get("task_filter", global_filter),
        )
    for source_cfg in dict(data_cfg.get("dataset_sources", {}) or {}).values():
        source = dict(source_cfg or {})
        add_paths(
            list(source.get("dataset_paths", source.get("paths", [])) or []),
            source.get("task_filter", global_filter),
        )
    return specs


def _build_dataset(
    train_cfg: Mapping[str, Any],
    *,
    split: str,
    index_build_workers_override: int | None = None,
    lazy_precompute_index: bool = False,
) -> Dataset:
    common_cfg = dict(train_cfg.get("common", {}))
    data_cfg = dict(train_cfg.get("data", {}))
    specs = _dataset_specs(train_cfg)
    if not specs:
        raise ValueError(
            "训练配置中没有可用的 data.dataset_paths、data.dataset_groups 或 data.dataset_sources"
        )
    temporal_sampling_cfg = normalize_temporal_sampling_config(data_cfg.get("temporal_sampling"))
    dataset_variant = str(data_cfg.get("dataset_variant", ""))
    native_observation_latent = dataset_variant == "dexjoco_native_observation_latent_target"
    native_action_blocks = dataset_variant in {
        "dexjoco_native44_action_blocks",
        "universal_raw52_action_blocks",
    }
    source_statistics_path = (
        data_cfg.get("source_d324_action_statistics_path")
        if native_observation_latent or native_action_blocks
        else data_cfg.get("statistics_path")
    )
    source_action_representation = (
        "absolute_d324"
        if native_observation_latent or native_action_blocks
        else resolve_action_normalizer_representation(data_cfg)
    )
    parts: list[MultiTaskLeRobotDataset] = []
    for source_entry in specs:
        path = str(source_entry["path"])
        task_filter = source_entry.get("task_filter")
        if not Path(path).is_dir():
            raise FileNotFoundError(f"配置中的数据集路径不存在: {path}")
        part = MultiTaskLeRobotDataset(
            dataset_paths=[source_entry],
            task_filter=task_filter,
            n_obs_steps=int(data_cfg.get("n_obs_steps", 64)),
            sparse_sample_rate=int(data_cfg.get("sparse_sample_rate", 8)),
            image_size=int(common_cfg.get("image_size", 224)),
            split=split,
            val_ratio=float(data_cfg.get("val_ratio", 0.1)),
            stage="stage1",
            augment=False,
            split_by_task=bool(data_cfg.get("split_by_task", False)),
            task_split_file=data_cfg.get("task_split_file"),
            video_cache_size=int(data_cfg.get("video_cache_size", 32)),
            parquet_cache_size=int(data_cfg.get("parquet_cache_size", 8)),
            episode_cache_size=0,
            video_decode_threads=int(data_cfg.get("video_decode_threads", 1)),
            max_episode_frames=int(data_cfg.get("max_episode_frames", 0)),
            max_episode_duration_seconds=float(source_entry.get(
                "max_episode_duration_seconds",
                data_cfg.get("max_episode_duration_seconds", 0.0),
            )),
            include_max_episode_duration=bool(
                source_entry.get(
                    "include_max_episode_duration",
                    data_cfg.get("include_max_episode_duration", True),
                )
            ),
            random_crop_long_episodes=False,
            temporal_sampling=temporal_sampling_cfg,
            camera_names=list(source_entry.get(
                "camera_names", data_cfg.get("camera_names", ["first_person"])
            )),
            statistics_path=source_entry.get("statistics_path", source_statistics_path),
            action_normalizer_representation=source_action_representation,
            auto_fit_normalizer=False,
            required_data_schema=source_entry.get(
                "required_data_schema", data_cfg.get("required_data_schema")
            ),
            index_build_workers=(
                int(index_build_workers_override)
                if index_build_workers_override is not None
                else int(data_cfg.get("index_build_workers", 0))
            ),
            compact_spawn_state=True,
            worker_task_cache_size=max(
                1,
                int(data_cfg.get("precompute_worker_task_cache_size", 2)),
            ),
            lazy_episode_index=lazy_precompute_index,
            lazy_temporal_windows=lazy_precompute_index,
        )
        if len(part) == 0:
            raise RuntimeError(
                f"{split} split 没有可预计算的 episode: path={path}, task_filter={task_filter}"
            )
        source_entry = dict(source_entry)
        if native_action_blocks:
            from dataset.v2.native_action_block_dataset import (
                DexJoCoNativeActionBlockDataset,
            )

            native_path = source_entry.get("native_action_statistics_path")
            if not native_path:
                raise ValueError(
                    "native44 cache precompute requires each source to define "
                    "native_action_statistics_path"
                )
            native_wrapper = DexJoCoNativeActionBlockDataset(
                part,
                statistics_path=_resolve_project_path(native_path),
                split=split,
                auto_fit=bool(data_cfg.get("auto_fit_native_normalizer", split == "train")),
                max_samples=int(data_cfg.get("normalizer_max_samples", 200_000)),
                samples_per_episode=int(data_cfg.get("normalizer_samples_per_episode", 8)),
            )
            cache_cfg = dict(source_entry.get("visual_feature_cache", {}) or {})
            cache_cfg["action_normalizer"] = action_normalizer_metadata(
                native_wrapper.preprocess_stats
            )
            source_entry["visual_feature_cache"] = cache_cfg
        parts.append(part)
        part._precompute_source_entry = source_entry
    if len(parts) == 1:
        return parts[0]
    return _PrecomputeDatasetCollection(parts)


def _iter_index_records(dataset: Dataset):
    yield from _PrecomputeRecordIndex(dataset)


def _can_use_fast_verify_index(
    train_cfg: Mapping[str, Any], splits: Sequence[str]
) -> bool:
    """Fast verification covers the complete train+val union without sampling caps."""
    data_cfg = dict(train_cfg.get("data", {}))
    temporal_cfg = normalize_temporal_sampling_config(data_cfg.get("temporal_sampling"))
    if temporal_cfg.get("enumerate_windows", False):
        return False
    if str(dict(data_cfg.get("visual_feature_cache", {})).get(
        "granularity", "episode"
    )).lower() == "window":
        return False
    if set(splits) != {"train", "val"}:
        return False
    if data_cfg.get("split_by_task") or data_cfg.get("task_split_file"):
        return False
    capped_keys = {
        "max_episodes_per_task",
        "max_train_episodes_per_task",
        "max_val_episodes_per_task",
    }
    if any(int(data_cfg.get(key, 0) or 0) > 0 for key in capped_keys):
        return False
    return not any(
        int(spec.get(key, 0) or 0) > 0
        for spec in _dataset_specs(train_cfg)
        for key in capped_keys
    )


def _iter_fast_verify_records(train_cfg: Mapping[str, Any]):
    """Read compact episode indexes directly instead of constructing datasets twice."""
    data_cfg = dict(train_cfg.get("data", {}))
    global_duration_limit = float(
        data_cfg.get("max_episode_duration_seconds", 0.0) or 0.0
    )
    global_include_limit = bool(data_cfg.get("include_max_episode_duration", True))
    global_schema = data_cfg.get("required_data_schema")
    global_index = 0
    for source_entry in _dataset_specs(train_cfg):
        dataset_root = Path(source_entry["path"]).expanduser().resolve()
        task_filter = source_entry.get("task_filter")
        allowed_tasks = None if task_filter is None else set(task_filter)
        duration_limit = float(
            source_entry.get(
                "max_episode_duration_seconds", global_duration_limit
            )
            or 0.0
        )
        include_limit = bool(
            source_entry.get("include_max_episode_duration", global_include_limit)
        )
        required_schema = source_entry.get("required_data_schema", global_schema)
        if (dataset_root / "data").is_dir() and (dataset_root / "meta").is_dir():
            task_dirs = [dataset_root]
            cache_dataset_root = dataset_root.parent
        else:
            task_dirs = sorted(
                path
                for path in dataset_root.iterdir()
                if path.is_dir()
                and (path / "data").is_dir()
                and (path / "meta").is_dir()
                and (allowed_tasks is None or path.name in allowed_tasks)
            )
            cache_dataset_root = dataset_root
        for task_dir in task_dirs:
            info_path = task_dir / "meta" / "info.json"
            index_path = task_dir / "episode_index_cache.json"
            if not info_path.is_file() or not index_path.is_file():
                raise FileNotFoundError(
                    f"快速缓存校验需要已预热的 info/index: {task_dir}"
                )
            info = json.loads(info_path.read_text(encoding="utf-8"))
            if required_schema and info.get("data_schema") != required_schema:
                raise ValueError(
                    f"数据 schema 不兼容: {task_dir} 声明 {info.get('data_schema')!r}，"
                    f"当前配置要求 {required_schema!r}"
                )
            fps = float(info.get("fps") or 0.0)
            if duration_limit > 0 and fps <= 0:
                raise ValueError(f"{task_dir} 缺少有效 fps，无法应用 episode 时长过滤")
            cache_payload = json.loads(index_path.read_text(encoding="utf-8"))
            episodes = list(cache_payload.get("episodes", []))
            expected_count = info.get("num_episodes")
            if expected_count is not None and len(episodes) != int(expected_count):
                raise ValueError(
                    f"episode index 已过期: {task_dir}, "
                    f"cached={len(episodes)}, expected={expected_count}"
                )
            for episode in episodes:
                if duration_limit > 0:
                    duration = float(episode.get("num_frames", 0) or 0) / fps
                    if duration > duration_limit or (
                        duration == duration_limit and not include_limit
                    ):
                        continue
                yield {
                    "index": global_index,
                    "dataset_root_path": str(cache_dataset_root),
                    "source_dataset_path": str(task_dir),
                    "episode_index": int(episode["episode_index"]),
                    "task_id": task_dir.name,
                    "camera_names": list(
                        source_entry.get(
                            "camera_names", data_cfg.get("camera_names", ["first_person"])
                        )
                    ),
                    "required_data_schema": required_schema,
                    "visual_feature_cache": dict(
                        source_entry.get("visual_feature_cache", {}) or {}
                    ),
                }
                global_index += 1


def _iter_sampled_verify_records(
    train_cfg: Mapping[str, Any],
    *,
    samples_per_task: int,
    seed: int,
):
    """Sample a few deterministic window records from every task/cache directory."""
    data_cfg = dict(train_cfg.get("data", {}))
    temporal_cfg = normalize_temporal_sampling_config(data_cfg.get("temporal_sampling"))
    windowed = bool(temporal_cfg.get("enumerate_windows", False))
    window_frames = int(temporal_cfg.get("window_action_frames", 1))
    stride = int(temporal_cfg.get("window_stride", 1))
    global_schema = data_cfg.get("required_data_schema")
    plan_cache: dict[tuple[int, float | None], list[int]] = {}
    global_index = 0
    for source_entry in _dataset_specs(train_cfg):
        dataset_root = Path(source_entry["path"]).expanduser().resolve()
        task_filter = source_entry.get("task_filter")
        allowed_tasks = None if task_filter is None else set(task_filter)
        required_schema = source_entry.get("required_data_schema", global_schema)
        if (dataset_root / "data").is_dir() and (dataset_root / "meta").is_dir():
            task_dirs = [dataset_root]
            cache_dataset_root = dataset_root.parent
        else:
            task_dirs = sorted(
                path
                for path in dataset_root.iterdir()
                if path.is_dir()
                and (path / "data").is_dir()
                and (path / "meta" / "info.json").is_file()
                and (allowed_tasks is None or path.name in allowed_tasks)
            )
            cache_dataset_root = dataset_root
        task_ids = [path.name for path in task_dirs]
        owner = load_or_build_global_episode_index(
            cache_dataset_root,
            task_ids,
            cache_dir=source_entry.get(
                "global_episode_index_cache_dir",
                data_cfg.get("global_episode_index_cache_dir"),
            ),
        )
        cameras = list(
            source_entry.get(
                "camera_names", data_cfg.get("camera_names", ["first_person"])
            )
        )
        source_cache = dict(source_entry.get("visual_feature_cache", {}) or {})
        for task_dir in task_dirs:
            info = json.loads(
                (task_dir / "meta" / "info.json").read_text(encoding="utf-8")
            )
            if required_schema and info.get("data_schema") != required_schema:
                raise ValueError(
                    f"数据 schema 不兼容: {task_dir} 声明 {info.get('data_schema')!r}，"
                    f"当前配置要求 {required_schema!r}"
                )
            episodes = owner.task(task_dir.name)
            frame_counts = episodes.num_frames_array
            if windowed:
                eligible = np.flatnonzero(frame_counts >= window_frames)
                counts = 1 + (frame_counts[eligible] - window_frames) // stride
            else:
                eligible = np.arange(len(episodes), dtype=np.int64)
                counts = np.ones(len(eligible), dtype=np.int64)
            if not len(eligible):
                continue
            cumulative = np.cumsum(counts, dtype=np.int64)
            total = int(cumulative[-1])
            sample_count = min(max(1, int(samples_per_task)), total)
            rng = random.Random(f"{int(seed)}:{task_dir.resolve()}")
            sampled_offsets = sorted(rng.sample(range(total), sample_count))
            metadata_fps = info.get("fps")
            plan_key = (
                window_frames,
                None if metadata_fps is None else float(metadata_fps),
            )
            relative_indices = plan_cache.get(plan_key)
            if windowed and relative_indices is None:
                plan = build_temporal_sampling_plan(
                    num_frames=window_frames,
                    config=temporal_cfg,
                    metadata_fps=metadata_fps,
                )
                relative_indices = plan.video_indices.astype(int).tolist()
                plan_cache[plan_key] = relative_indices
            for offset in sampled_offsets:
                eligible_position = int(np.searchsorted(cumulative, offset, side="right"))
                previous = 0 if eligible_position == 0 else int(cumulative[eligible_position - 1])
                episode = episodes[int(eligible[eligible_position])]
                window_start = (
                    int(offset - previous) * stride if windowed else None
                )
                yield {
                    "index": global_index,
                    "dataset_root_path": str(cache_dataset_root),
                    "source_dataset_path": str(task_dir),
                    "episode_index": int(episode["episode_index"]),
                    "window_start": window_start,
                    "window_end": (
                        window_start + window_frames if window_start is not None else None
                    ),
                    "sampled_frame_indices": (
                        [window_start + value for value in relative_indices]
                        if window_start is not None and relative_indices is not None
                        else None
                    ),
                    "task_id": task_dir.name,
                    "camera_names": cameras,
                    "required_data_schema": required_schema,
                    "visual_feature_cache": source_cache,
                }
                global_index += 1


def _iter_batches(records: Sequence[dict[str, Any]], batch_size: int):
    for start in range(0, len(records), batch_size):
        yield records[start : start + batch_size]


def _cache_identity_path(path: str | Path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".identity.json")


def _cache_file_has_content(
    path: str | Path,
    *,
    expected_identity: str | None = None,
) -> bool:
    """判断缓存文件是否存在，并在给出 identity 时拒绝陈旧缓存。"""
    path = Path(path)
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        if expected_identity is None:
            return True
        identity_payload = json.loads(
            _cache_identity_path(path).read_text(encoding="utf-8")
        )
        if not isinstance(identity_payload, Mapping):
            return False
        return str(identity_payload.get("cache_identity", "")) == str(expected_identity)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _write_cache_identity(path: str | Path, cache_identity: str) -> None:
    identity_path = _cache_identity_path(path)
    temporary_path = identity_path.with_name(identity_path.name + f".tmp.{os.getpid()}")
    temporary_path.write_text(
        json.dumps(
            {"version": 1, "cache_identity": str(cache_identity)},
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, identity_path)


class _AsyncCacheWriter:
    """Bounded writer pool that overlaps cache serialization with GPU inference."""

    def __init__(self, *, workers: int, max_pending: int):
        self.workers = max(1, int(workers))
        self.max_pending = max(self.workers, int(max_pending))
        self.executor = ThreadPoolExecutor(
            max_workers=self.workers,
            thread_name_prefix="vjepa-cache-writer",
        )
        self.pending: list[Future] = []
        self.manifest_lock = threading.Lock()

    def _write(
        self,
        *,
        payload: Mapping[str, Any],
        path: Path,
        cache_identity: str,
        manifest_path: Path,
        manifest_record: Mapping[str, Any],
    ) -> None:
        # Compact row views inside writer threads, not on the GPU producer
        # thread. A row view still references the batched CPU storage, so it
        # must be cloned before torch.save (otherwise PyTorch may serialize the
        # full backing storage). Moving that copy here overlaps ~GiB-scale D2H
        # batch postprocessing with the next V-JEPA forward.
        compact_payload = dict(payload)
        for key in ("features", "vision_attention_mask", "camera_valid_mask"):
            value = compact_payload.get(key)
            if isinstance(value, torch.Tensor):
                compact_payload[key] = _compact_cpu_tensor(value)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(compact_payload, path)
        _write_cache_identity(path, cache_identity)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(dict(manifest_record), ensure_ascii=False, sort_keys=True) + "\n"
        with self.manifest_lock:
            with manifest_path.open("a", encoding="utf-8") as stream:
                stream.write(line)

    def submit(self, **kwargs: Any) -> None:
        self.pending.append(self.executor.submit(self._write, **kwargs))
        if len(self.pending) >= self.max_pending:
            self.pending.pop(0).result()

    def close(self) -> None:
        try:
            for future in self.pending:
                future.result()
        finally:
            self.pending.clear()
            self.executor.shutdown(wait=True, cancel_futures=False)


def _resolve_cache_targets(
    record: Mapping[str, Any],
    *,
    cache_dir: str | Path,
    feature_formats: Sequence[str],
    cache_layout: str,
    manifest_name: str,
    cache_namespace: str | None = None,
) -> tuple[dict[str, Path], Path]:
    record_cache_cfg = dict(record.get("visual_feature_cache", {}) or {})
    record_cache_dir = record_cache_cfg.get("cache_dir", cache_dir)
    record_cache_namespace = record_cache_cfg.get(
        "cache_namespace", cache_namespace
    )
    record_cache_dir = namespaced_cache_dir(
        record_cache_dir,
        record_cache_namespace,
    )
    record_cache_layout = normalize_vjepa_cache_layout(
        record_cache_cfg.get("cache_layout", cache_layout)
    )
    paths = {
        fmt: vjepa_feature_cache_path(
            record_cache_dir,
            dataset_path=record["source_dataset_path"],
            episode_index=int(record["episode_index"]),
            feature_format=fmt,
            cache_layout=record_cache_layout,
            dataset_root_path=record["dataset_root_path"],
            window_start=(
                int(record["window_start"])
                if record.get("window_start") is not None
                else None
            ),
        )
        for fmt in feature_formats
    }
    manifest_path = (
        resolve_vjepa_cache_base(
            record_cache_dir,
            dataset_path=record["source_dataset_path"],
            cache_layout=record_cache_layout,
            dataset_root_path=record["dataset_root_path"],
        )
        / manifest_name
    )
    return paths, manifest_path


def _all_cache_targets_ready(
    paths: Mapping[str, Path],
    identities: Mapping[str, str] | None = None,
) -> bool:
    return all(
        _cache_file_has_content(
            path,
            expected_identity=None if identities is None else identities.get(feature_format),
        )
        for feature_format, path in paths.items()
    )


def _cache_targets_ready_with_policy(
    record: Mapping[str, Any],
    paths: Mapping[str, Path],
    identities: Mapping[str, str] | None,
    *,
    expected_metadata_for_record: Callable[[Mapping[str, Any], str], Mapping[str, Any]],
    default_cache_cfg: Mapping[str, Any] | None = None,
    compatibility_cache: MutableMapping[tuple[Path, str], bool] | None = None,
) -> bool:
    """Check cache readiness while honoring visual-only metadata migrations."""
    record_cache_cfg = dict(record.get("visual_feature_cache", {}) or {})
    default_cache_cfg = dict(default_cache_cfg or {})
    identity_policy = str(
        record_cache_cfg.get(
            "identity_policy", default_cache_cfg.get("identity_policy", "full")
        )
    ).strip().lower()
    if identity_policy != "visual_only":
        return _all_cache_targets_ready(paths, identities)

    strict = bool(
        record_cache_cfg.get(
            "strict_metadata", default_cache_cfg.get("strict_metadata", True)
        )
    )
    compatibility_cache = (
        compatibility_cache if compatibility_cache is not None else {}
    )
    for fmt, path in paths.items():
        expected_identity = None if identities is None else identities.get(fmt)
        if _cache_file_has_content(path, expected_identity=expected_identity):
            continue
        if not _cache_file_has_content(path):
            return False

        # Window caches in one task directory share the same visual setup.
        # Validate one representative payload, then use cheap existence checks
        # for the remaining windows in that directory.
        compatibility_key = (path.parent, str(fmt))
        compatible = compatibility_cache.get(compatibility_key)
        if compatible is None:
            try:
                try:
                    payload = torch.load(
                        path,
                        map_location="cpu",
                        mmap=True,
                        weights_only=True,
                    )
                except (TypeError, RuntimeError):
                    payload = torch.load(
                        path,
                        map_location="cpu",
                        weights_only=True,
                    )
                if not isinstance(payload, Mapping) or "features" not in payload:
                    raise ValueError("payload missing features")
                validate_vjepa_feature_metadata(
                    payload.get("metadata"),
                    expected_metadata_for_record(record, fmt),
                    strict=strict,
                    identity_policy="visual_only",
                )
            except Exception as exc:
                compatible = False
                print(
                    f"[vjepa-cache] visual_only 缓存不兼容，将重新提取 {path}: {exc}",
                    file=sys.stderr,
                )
            else:
                compatible = True
                print(
                    f"[vjepa-cache] visual_only 复用旧 action identity: {path.parent}"
                )
            compatibility_cache[compatibility_key] = compatible
        if not compatible:
            return False
    return True


def _filter_records_for_resume(
    records: Sequence[dict[str, Any]],
    *,
    cache_dir: str | Path,
    feature_formats: Sequence[str],
    cache_layout: str,
    manifest_name: str,
    cache_namespace: str | None = None,
    identity_for_record: Callable[[Mapping[str, Any]], Mapping[str, str]] | None = None,
    adopt_record: Callable[[Mapping[str, Any]], None] | None = None,
    ready_for_record: Callable[
        [Mapping[str, Any], Mapping[str, Path], Mapping[str, str] | None], bool
    ] | None = None,
    binary_search: bool = False,
) -> tuple[Sequence[dict[str, Any]], int, set[Path]]:
    """丢弃首个缺失缓存条目前已经完整预计算的记录。"""
    manifest_paths: set[Path] = set()
    def record_ready(record: Mapping[str, Any]) -> bool:
        if adopt_record is not None:
            adopt_record(record)
        paths, manifest_path = _resolve_cache_targets(
            record,
            cache_dir=cache_dir,
            feature_formats=feature_formats,
            cache_layout=cache_layout,
            manifest_name=manifest_name,
            cache_namespace=cache_namespace,
        )
        manifest_paths.add(manifest_path)
        identities = None if identity_for_record is None else identity_for_record(record)
        if ready_for_record is not None:
            return ready_for_record(record, paths, identities)
        return _all_cache_targets_ready(paths, identities)

    if binary_search and len(records) > 0:
        low, high = 0, len(records)
        while low < high:
            middle = (low + high) // 2
            if record_ready(records[middle]):
                low = middle + 1
            else:
                high = middle
        return records[low:], low, manifest_paths

    for start, record in enumerate(records):
        if not record_ready(record):
            return records[start:], start, manifest_paths
    return records[len(records):], len(records), manifest_paths


def _ensure_video_5d(video: torch.Tensor) -> torch.Tensor:
    """把单/多相机视频统一成 [T,V,C,H,W]。"""
    if video.dim() == 4:
        return video[:, None]
    if video.dim() == 5:
        return video
    raise ValueError(f"demo_vision_features 必须为 [T,C,H,W] 或 [T,V,C,H,W]，got {tuple(video.shape)}")


def _collate_raw_video_batch(samples: Sequence[Mapping[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """把原始视频样本 padding 成 V-JEPA 可用的 batch。"""
    videos = [_ensure_video_5d(torch.as_tensor(sample["demo_vision_features"])) for sample in samples]
    if not videos:
        raise ValueError("空 batch 无法进行 V-JEPA 预计算")

    channels, height, width = videos[0].shape[-3:]
    max_time = max(int(video.shape[0]) for video in videos)
    max_cameras = max(int(video.shape[1]) for video in videos)
    for video in videos:
        if tuple(video.shape[-3:]) != (channels, height, width):
            raise ValueError(
                "同一个预计算 batch 内的视频尺寸必须一致，"
                f"expected C/H/W={(channels, height, width)}, got {tuple(video.shape[-3:])}"
            )

    batch_video = videos[0].new_zeros((len(videos), max_time, max_cameras, channels, height, width))
    frame_validity = torch.zeros((len(videos), max_time), dtype=torch.bool)
    camera_validity = torch.zeros((len(videos), max_cameras), dtype=torch.bool)
    frame_counts: list[int] = []
    for row, (sample, video) in enumerate(zip(samples, videos)):
        time_steps = int(video.shape[0])
        camera_count = int(video.shape[1])
        batch_video[row, :time_steps, :camera_count] = video
        frame_validity[row, :time_steps] = True
        frame_counts.append(time_steps)

        camera_mask = sample.get("camera_valid_mask")
        if camera_mask is None:
            camera_validity[row, :camera_count] = True
        else:
            camera_mask = torch.as_tensor(camera_mask, dtype=torch.bool).reshape(-1)
            valid_count = min(camera_count, int(camera_mask.numel()))
            camera_validity[row, :valid_count] = camera_mask[:valid_count]

    return batch_video, frame_validity, camera_validity, frame_counts


def _ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


def _pad_temporal_tokens(
    features: torch.Tensor,
    *,
    target_tokens: int,
    frame_counts: Sequence[int] | None = None,
    tubelet_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    token_dim = 2 if features.dim() == 5 else 1
    token_count = int(features.shape[token_dim])
    output_tokens = max(token_count, int(target_tokens or 0))
    if output_tokens > token_count:
        features = F.pad(features, (0, 0, 0, 0, 0, output_tokens - token_count))

    if frame_counts is None:
        mask_shape = (features.shape[0], output_tokens) if features.dim() >= 4 else (output_tokens,)
        return features, torch.ones(mask_shape, dtype=torch.bool, device=features.device)

    token_lengths = torch.tensor(
        [max(1, _ceil_div(count, tubelet_size)) for count in frame_counts],
        dtype=torch.long,
        device=features.device,
    ).clamp_max(output_tokens)
    positions = torch.arange(output_tokens, device=features.device).unsqueeze(0)
    mask = positions < token_lengths.unsqueeze(1)
    return features, mask


def _trim_invalid_camera_tail(
    features: torch.Tensor,
    camera_validity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """裁掉末尾连续无效相机槽位，同时保留中间槽位的相机索引语义。"""
    if features.dim() < 1:
        raise ValueError(f"features must have a camera dimension, got {tuple(features.shape)}")
    camera_count = int(features.shape[0])
    camera_validity = camera_validity.to(device=features.device, dtype=torch.bool).reshape(-1)
    if int(camera_validity.numel()) != camera_count:
        raise ValueError(
            "camera_validity length must match features camera dimension, "
            f"got {camera_validity.numel()} vs {camera_count}"
        )

    valid_indices = torch.nonzero(camera_validity, as_tuple=False).flatten()
    if int(valid_indices.numel()) == 0:
        keep_count = 1
    else:
        keep_count = int(valid_indices[-1].item()) + 1
    trimmed_count = camera_count - keep_count
    return features[:keep_count], camera_validity[:keep_count], trimmed_count


def _compact_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """返回只含当前 view 数据的 CPU tensor，避免 torch.save 写入更大的底层 storage。"""
    return tensor.detach().cpu().clone().contiguous()


def _build_encoder(visual_cfg: Mapping[str, Any], device: torch.device):
    from models.v2.vjepa2 import FrozenVJEPA2VideoEncoder

    return FrozenVJEPA2VideoEncoder(
        repo_path=_resolve_project_path(visual_cfg["repo_path"]),
        weights_path=_resolve_project_path(visual_cfg["weights_path"]),
        checkpoint_key=str(visual_cfg.get("checkpoint_key", "ema_encoder")),
        image_size=int(visual_cfg.get("image_size", 384)),
        patch_size=int(visual_cfg.get("patch_size", 16)),
        tubelet_size=int(visual_cfg.get("tubelet_size", 2)),
        max_frames_per_forward=visual_cfg.get("max_frames_per_forward", 64),
        frames_per_forward_stride=visual_cfg.get("frames_per_forward_stride"),
        freeze_backbone=True,
        strict_load=bool(visual_cfg.get("strict_load", True)),
        layer_aggregation=dict(visual_cfg.get("layer_aggregation", {})),
    ).to(device).eval()


def run_precompute(
    config_path: Path,
    *,
    dry_run: bool = False,
    max_samples: int | None = None,
    batch_size_override: int | None = None,
    decode_batch_size_override: int | None = None,
    num_workers_override: int | None = None,
    prefetch_factor_override: int | None = None,
    worker_start_method_override: str | None = None,
    writer_workers_override: int | None = None,
    max_pending_writes_override: int | None = None,
    resume_from_missing_override: bool | None = None,
    source_config_override: str | Path | None = None,
    use_source_settings: bool = False,
    verify_only: bool = False,
    verify_identities: bool = False,
    verify_workers_override: int | None = None,
    verify_samples_per_task: int = 0,
    verify_sample_seed: int = 42,
    splits_override: Sequence[str] | None = None,
    role_override: str | None = None,
) -> None:
    precompute_cfg = _load_precompute_config(config_path)
    source_config = _resolve_project_path(
        source_config_override
        or precompute_cfg.get("source_config", "configs/train/v2_stage1_action_query.yaml")
    )
    train_cfg = load_config(source_config)
    if not use_source_settings:
        _apply_precompute_overrides(train_cfg, precompute_cfg)
    data_cfg = dict(train_cfg.get("data", {}))
    if role_override is not None:
        role = str(role_override).lower()
        role_sampling = dict(data_cfg.get("role_temporal_sampling", {})).get(role)
        if role_sampling is None:
            raise ValueError(f"data.role_temporal_sampling does not define role={role!r}")
        data_cfg["temporal_sampling"] = dict(role_sampling)
        role_cache = dict(data_cfg.get("role_visual_feature_cache", {})).get(role, {})
        data_cfg["visual_feature_cache"] = {
            **dict(data_cfg.get("visual_feature_cache", {})),
            **dict(role_cache),
        }
    visual_cfg = _resolve_visual_encoder_cfg(train_cfg)
    pooling_cfg = dict(visual_cfg.get("visual_token_pooling", {}))
    temporal_sampling_cfg = normalize_temporal_sampling_config(data_cfg.get("temporal_sampling"))

    source_cache_cfg = dict(data_cfg.get("visual_feature_cache", {}))
    if use_source_settings and not bool(source_cache_cfg.get("enabled", False)):
        print(
            f"[vjepa-cache] {source_config} 未启用 data.visual_feature_cache，跳过离线预计算。"
        )
        return
    cache_settings = source_cache_cfg if use_source_settings else precompute_cfg
    cache_layout = normalize_vjepa_cache_layout(
        cache_settings.get("cache_layout", cache_settings.get("layout", "global"))
    )
    cache_dir_value = cache_settings.get("cache_dir", cache_settings.get("output_dir"))
    if cache_dir_value is None:
        cache_dir_value = (
            "vjepa_feature_cache"
            if cache_layout in {"source_dataset", "dataset_root"}
            else "outputs/vjepa_feature_cache"
        )
    cache_dir = (
        Path(cache_dir_value).expanduser()
        if cache_layout in {"source_dataset", "dataset_root"}
        else _resolve_project_path(cache_dir_value)
    )
    feature_formats_value = (
        [source_cache_cfg.get("format", "pooled")]
        if use_source_settings
        else precompute_cfg.get("feature_formats", ["pooled"])
    )
    feature_formats = normalize_feature_formats(feature_formats_value)
    feature_dtype = _dtype_from_config(str(precompute_cfg.get("dtype", "float16")))
    overwrite = bool(precompute_cfg.get("overwrite", False))
    resume_from_missing = bool(
        precompute_cfg.get("resume_from_missing", False)
        if resume_from_missing_override is None
        else resume_from_missing_override
    )
    pad_to_max_tokens = bool(precompute_cfg.get("pad_to_max_tokens", True))
    trim_invalid_camera_tail = bool(precompute_cfg.get("trim_invalid_camera_tail", True))
    if str(visual_cfg.get("camera_slot_policy", "")).lower() == "fixed_config_slots":
        trim_invalid_camera_tail = False
    batch_size = normalize_batch_size(
        batch_size_override if batch_size_override is not None else precompute_cfg.get("batch_size", 1)
    )
    decode_batch_size = normalize_batch_size(
        decode_batch_size_override
        if decode_batch_size_override is not None
        else precompute_cfg.get("decode_batch_size", batch_size)
    )
    if decode_batch_size > batch_size or batch_size % decode_batch_size != 0:
        raise ValueError(
            "decode_batch_size must be <= batch_size and divide batch_size exactly; "
            f"got decode_batch_size={decode_batch_size}, batch_size={batch_size}"
        )
    num_workers = max(
        0,
        int(
            num_workers_override
            if num_workers_override is not None
            else data_cfg.get("num_workers", 0)
        ),
    )
    prefetch_factor = max(
        1,
        int(
            prefetch_factor_override
            if prefetch_factor_override is not None
            else data_cfg.get("precompute_prefetch_factor", 1)
        ),
    )
    writer_workers = max(
        1,
        int(
            writer_workers_override
            if writer_workers_override is not None
            else precompute_cfg.get("writer_workers", 1)
        ),
    )
    max_pending_writes = max(
        writer_workers,
        int(
            max_pending_writes_override
            if max_pending_writes_override is not None
            else precompute_cfg.get("max_pending_writes", writer_workers * 4)
        ),
    )
    worker_threads = max(1, int(data_cfg.get("worker_intraop_threads", 1)))
    worker_start_method = str(
        worker_start_method_override
        if worker_start_method_override is not None
        else precompute_cfg.get("worker_start_method", "spawn")
    ).strip().lower()
    if worker_start_method not in {"spawn", "fork", "forkserver"}:
        raise ValueError(
            "worker_start_method must be spawn, fork, or forkserver; "
            f"got {worker_start_method!r}"
        )
    worker_video_cache_size = max(
        0, int(precompute_cfg.get("worker_video_cache_size", 0))
    )
    worker_parquet_cache_size = max(
        0, int(precompute_cfg.get("worker_parquet_cache_size", 0))
    )
    worker_episode_cache_size = max(
        0, int(precompute_cfg.get("worker_episode_cache_size", 0))
    )
    direct_video_decode = bool(
        precompute_cfg.get(
            "direct_video_decode",
            temporal_sampling_cfg.get("enumerate_windows", False),
        )
    )
    if direct_video_decode and not bool(
        temporal_sampling_cfg.get("enumerate_windows", False)
    ):
        raise ValueError(
            "direct_video_decode requires temporal_sampling.enumerate_windows=true "
            "so every cache record has explicit source frame indices"
        )
    verify_workers = max(
        1,
        int(
            verify_workers_override
            if verify_workers_override is not None
            else data_cfg.get("cache_verify_workers", min(64, os.cpu_count() or 1))
        ),
    )
    verify_mode = str(data_cfg.get("cache_verify_mode", "stat")).strip().lower()
    if verify_mode not in {"stat", "directory"}:
        raise ValueError("data.cache_verify_mode must be 'stat' or 'directory'")
    splits = [
        str(split)
        for split in (
            splits_override
            if splits_override is not None
            else precompute_cfg.get("splits", ["train", "val"])
        )
    ]
    device_name = str(precompute_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    device = torch.device(device_name)
    tubelet_size = int(visual_cfg.get("tubelet_size", 2))
    image_size = int(dict(train_cfg.get("common", {})).get("image_size", 224))
    visual_encoder_meta = _metadata_visual_encoder_cfg(visual_cfg)
    cache_namespace = vjepa_cache_namespace(
        visual_encoder_meta,
        visual_token_pooling=pooling_cfg,
    )

    def expected_metadata_for_record(
        record: Mapping[str, Any],
        fmt: str,
    ) -> dict[str, Any]:
        return build_vjepa_feature_metadata(
            dataset_path=record["source_dataset_path"],
            episode_index=int(record["episode_index"]),
            camera_names=list(record["camera_names"]),
            temporal_sampling=temporal_sampling_cfg,
            image_size=image_size,
            sparse_sample_rate=int(data_cfg.get("sparse_sample_rate", 8)),
            max_episode_frames=int(data_cfg.get("max_episode_frames", 0)),
            feature_format=fmt,
            visual_encoder=visual_encoder_meta,
            visual_token_pooling=pooling_cfg if fmt == "pooled" else None,
            action_normalizer=dict(record.get("visual_feature_cache", {})).get(
                "action_normalizer"
            ),
            window_start=record.get("window_start"),
            window_end=record.get("window_end"),
            sampled_frame_indices=record.get("sampled_frame_indices"),
        )

    def cache_identities_for_record(record: Mapping[str, Any]) -> dict[str, str]:
        return {
            fmt: str(expected_metadata_for_record(record, fmt)["metadata_hash"])
            for fmt in feature_formats
        }

    visual_only_compatibility: dict[tuple[Path, str], bool] = {}

    def cache_targets_ready_for_record(
        record: Mapping[str, Any],
        paths: Mapping[str, Path],
        identities: Mapping[str, str] | None,
    ) -> bool:
        return _cache_targets_ready_with_policy(
            record,
            paths,
            identities,
            expected_metadata_for_record=expected_metadata_for_record,
            default_cache_cfg=source_cache_cfg,
            compatibility_cache=visual_only_compatibility,
        )

    legacy_compatibility: dict[Path, bool] = {}
    adopted_legacy = 0

    def adopt_legacy_record(record: Mapping[str, Any]) -> None:
        """Hard-link compatible pre-namespace caches into the active namespace."""
        nonlocal adopted_legacy
        if dry_run or verify_only:
            return
        if record.get("window_start") is not None:
            return
        target_paths, _ = _resolve_cache_targets(
            record,
            cache_dir=cache_dir,
            feature_formats=feature_formats,
            cache_layout=cache_layout,
            manifest_name=manifest_name,
            cache_namespace=cache_namespace,
        )
        legacy_paths, _ = _resolve_cache_targets(
            record,
            cache_dir=cache_dir,
            feature_formats=feature_formats,
            cache_layout=cache_layout,
            manifest_name=manifest_name,
            cache_namespace=None,
        )
        identities = cache_identities_for_record(record)
        for fmt, target_path in target_paths.items():
            if _cache_file_has_content(
                target_path,
                expected_identity=identities[fmt],
            ):
                continue
            legacy_path = legacy_paths[fmt]
            if not _cache_file_has_content(legacy_path):
                continue
            compatibility_key = legacy_path.parent
            compatible = legacy_compatibility.get(compatibility_key)
            if compatible is None:
                try:
                    try:
                        payload = torch.load(
                            legacy_path,
                            map_location="cpu",
                            mmap=True,
                            weights_only=True,
                        )
                    except (TypeError, RuntimeError):
                        payload = torch.load(
                            legacy_path,
                            map_location="cpu",
                            weights_only=True,
                        )
                    if not isinstance(payload, Mapping) or "features" not in payload:
                        raise ValueError("payload missing features")
                    validate_vjepa_feature_metadata(
                        payload.get("metadata"),
                        expected_metadata_for_record(record, fmt),
                        strict=True,
                        identity_policy=str(
                            source_cache_cfg.get("identity_policy", "full")
                        ),
                    )
                except Exception as exc:
                    compatible = False
                    print(
                        f"[vjepa-cache] 旧缓存不兼容，不复用 {legacy_path}: {exc}",
                        file=sys.stderr,
                    )
                else:
                    compatible = True
                legacy_compatibility[compatibility_key] = compatible
            if not compatible:
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_target = target_path.with_name(
                target_path.name + f".adopt.{os.getpid()}"
            )
            try:
                temporary_target.unlink(missing_ok=True)
                os.link(legacy_path, temporary_target)
                os.replace(temporary_target, target_path)
            except OSError as exc:
                temporary_target.unlink(missing_ok=True)
                print(
                    f"[vjepa-cache] 旧缓存硬链接失败，将重新提取 {legacy_path}: {exc}",
                    file=sys.stderr,
                )
                continue
            _write_cache_identity(target_path, identities[fmt])
            adopted_legacy += 1

    target_tokens = 0
    if pad_to_max_tokens:
        target_tokens = _ceil_div(int(temporal_sampling_cfg["max_video_frames"]), tubelet_size)

    manifest_name = str(precompute_cfg.get("manifest_name", "manifest.jsonl"))
    if dry_run or verify_only:
        print(f"[dry-run] source_config={source_config}, use_source_settings={use_source_settings}")
        print(
            f"[dry-run] cache_layout={cache_layout}, cache_dir={cache_dir}, "
            f"batch_size={batch_size}, num_workers={num_workers}, "
            f"prefetch_factor={prefetch_factor}, writer_workers={writer_workers}, "
            f"max_pending_writes={max_pending_writes}"
        )
        print(f"[dry-run] feature_formats={feature_formats}, target_tokens={target_tokens or 'dynamic'}")
        print(
            f"[dry-run] video_fps={temporal_sampling_cfg['video_fps']}, "
            f"action_fps={temporal_sampling_cfg.get('action_fps', 'native')}, "
            f"pooling_grid={pooling_cfg.get('spatial_grid')}x{pooling_cfg.get('spatial_grid')}"
        )
        print(f"[dry-run] trim_invalid_camera_tail={trim_invalid_camera_tail}")
        print(f"[dry-run] overwrite={overwrite}, resume_from_missing={resume_from_missing}")

    encoder = None
    pooler = None

    processed = 0
    skipped_existing = 0
    skipped_before_resume = 0
    manifest_paths: set[Path] = set()
    missing_targets: list[Path] = []
    checked_targets = 0

    def verify_records(records: Iterable[Mapping[str, Any]]) -> None:
        nonlocal checked_targets
        verify_chunk_size = max(verify_workers * 32, 4096)
        record_iterator = iter(records)
        with ThreadPoolExecutor(
            max_workers=verify_workers,
            thread_name_prefix="vjepa-cache-stat",
        ) as executor:
            while True:
                record_chunk = list(
                    itertools.islice(record_iterator, verify_chunk_size)
                )
                if not record_chunk:
                    break
                chunk_targets: list[tuple[Path, str | None]] = []
                for record in record_chunk:
                    paths, manifest_path = _resolve_cache_targets(
                        record,
                        cache_dir=cache_dir,
                        feature_formats=feature_formats,
                        cache_layout=cache_layout,
                        manifest_name=manifest_name,
                        cache_namespace=cache_namespace,
                    )
                    manifest_paths.add(manifest_path)
                    identities = cache_identities_for_record(record) if verify_identities else {}
                    chunk_targets.extend(
                        (path, identities.get(feature_format))
                        for feature_format, path in paths.items()
                    )

                def target_ready(target: tuple[Path, str | None]) -> bool:
                    path, identity = target
                    return _cache_file_has_content(path, expected_identity=identity)

                readiness = executor.map(target_ready, chunk_targets)
                for (path, _), ready in zip(chunk_targets, readiness):
                    checked_targets += 1
                    if not ready and len(missing_targets) < 20:
                        missing_targets.append(path)

    def verify_records_by_directory(records: Iterable[Mapping[str, Any]]) -> None:
        """Verify expected filenames with one scandir call per task/format directory."""
        nonlocal checked_targets
        expected_by_directory: dict[Path, set[str]] = defaultdict(set)
        target_parents_by_task: dict[str, tuple[dict[str, Path], Path]] = {}
        for record in records:
            task_key = str(record["source_dataset_path"])
            cached_targets = target_parents_by_task.get(task_key)
            if cached_targets is None:
                paths, manifest_path = _resolve_cache_targets(
                    record,
                    cache_dir=cache_dir,
                    feature_formats=feature_formats,
                    cache_layout=cache_layout,
                    manifest_name=manifest_name,
                    cache_namespace=cache_namespace,
                )
                target_parents = {
                    feature_format: path.parent
                    for feature_format, path in paths.items()
                }
                cached_targets = (target_parents, manifest_path)
                target_parents_by_task[task_key] = cached_targets
            target_parents, manifest_path = cached_targets
            manifest_paths.add(manifest_path)
            episode_filename = f"episode_{int(record['episode_index']):06d}.pt"
            for directory in target_parents.values():
                expected_by_directory[directory].add(episode_filename)
                checked_targets += 1

        def missing_in_directory(item: tuple[Path, set[str]]) -> list[Path]:
            directory, expected_names = item
            try:
                with os.scandir(directory) as entries:
                    actual_names = {
                        entry.name for entry in entries if entry.is_file()
                    }
            except OSError:
                actual_names = set()
            return [directory / name for name in expected_names - actual_names]

        with ThreadPoolExecutor(
            max_workers=min(verify_workers, max(1, len(expected_by_directory))),
            thread_name_prefix="vjepa-cache-scandir",
        ) as executor:
            for missing_paths in executor.map(
                missing_in_directory, expected_by_directory.items()
            ):
                if len(missing_targets) < 20:
                    missing_targets.extend(
                        missing_paths[: 20 - len(missing_targets)]
                    )

    if verify_only and verify_samples_per_task > 0:
        print(
            "[verify] 按任务/缓存目录确定性随机抽样: "
            f"samples_per_task={verify_samples_per_task}, seed={verify_sample_seed}"
        )
        verify_records(
            _iter_sampled_verify_records(
                train_cfg,
                samples_per_task=verify_samples_per_task,
                seed=verify_sample_seed,
            )
        )
        if missing_targets:
            details = "\n  - ".join(str(path) for path in missing_targets)
            raise FileNotFoundError(
                f"V-JEPA cache 抽样校验失败；已检查 {checked_targets} 个目标，"
                f"至少缺少或不兼容 {len(missing_targets)} 个（最多展示 20 个）:\n  - {details}"
            )
        print(
            "V-JEPA cache 抽样 identity 校验通过: "
            f"checked_targets={checked_targets}"
        )
        return

    if verify_only and _can_use_fast_verify_index(train_cfg, splits):
        print("[verify] 使用紧凑 episode index，一次校验 train+val 并集")
        fast_records = _iter_fast_verify_records(train_cfg)
        if verify_mode == "directory" and not verify_identities:
            print("[verify] 按任务目录批量校验缓存文件名")
            verify_records_by_directory(fast_records)
        else:
            if verify_identities:
                print("[verify] 校验缓存文件及 config-derived identity")
            verify_records(fast_records)
        if missing_targets:
            details = "\n  - ".join(str(path) for path in missing_targets)
            raise FileNotFoundError(
                f"V-JEPA cache 完整性校验失败；已检查 {checked_targets} 个目标，"
                f"至少缺少 {len(missing_targets)} 个（最多展示 20 个）:\n  - {details}"
            )
        print(f"V-JEPA cache 完整性校验通过: checked_targets={checked_targets}")
        return

    cache_writer = None if dry_run or verify_only else _AsyncCacheWriter(
        workers=writer_workers,
        max_pending=max_pending_writes,
    )
    for split in splits:
        dataset = _build_dataset(
            train_cfg,
            split=split,
            index_build_workers_override=(
                max(1, min(num_workers, 8)) if direct_video_decode else None
            ),
            lazy_precompute_index=direct_video_decode,
        )
        record_catalog = _PrecomputeRecordIndex(dataset)
        records: Sequence[dict[str, Any]] = record_catalog
        print(f"[vjepa-cache] split={split} lazy_records={len(records)}")
        if verify_only:
            verify_records(records)
            continue
        if resume_from_missing and not overwrite and not verify_only:
            records, skipped, scanned_manifest_paths = _filter_records_for_resume(
                records,
                cache_dir=cache_dir,
                feature_formats=feature_formats,
                cache_layout=cache_layout,
                manifest_name=manifest_name,
                cache_namespace=cache_namespace,
                identity_for_record=cache_identities_for_record,
                adopt_record=adopt_legacy_record,
                ready_for_record=cache_targets_ready_for_record,
                binary_search=bool(
                    temporal_sampling_cfg.get("enumerate_windows", False)
                    and str(source_cache_cfg.get("granularity", "episode")).lower()
                    == "window"
                ),
            )
            skipped_existing += skipped
            skipped_before_resume += skipped
            manifest_paths.update(scanned_manifest_paths)
            if dry_run:
                print(f"[dry-run] split={split} resume 跳过已完成条目: {skipped}")
        if max_samples is not None and max_samples > 0:
            records = records[:max_samples]
        if dry_run:
            for record in records:
                adopt_legacy_record(record)
                paths, manifest_path = _resolve_cache_targets(
                    record,
                    cache_dir=cache_dir,
                    feature_formats=feature_formats,
                    cache_layout=cache_layout,
                    manifest_name=manifest_name,
                    cache_namespace=cache_namespace,
                )
                manifest_paths.add(manifest_path)
                print(
                    f"[dry-run] split={split} index={record['index']} "
                    f"episode={record['episode_index']} "
                    f"window_start={record.get('window_start')} paths="
                    + ", ".join(f"{fmt}:{path}" for fmt, path in paths.items())
                )
                processed += 1
            continue

        if records:
            first_index = int(records[0]["index"])
            stop_index = first_index + len(records)
        else:
            first_index = 0
            stop_index = 0
        # Workers decode small chunks independently. The main process merges
        # them into the larger V-JEPA inference batch below, so increasing
        # worker count actually improves readiness instead of multiplying
        # full-batch memory pressure.
        batch_sampler = _RangeBatchSampler(
            first_index,
            stop_index,
            decode_batch_size,
        )
        loader_dataset: Dataset
        effective_start_method = worker_start_method
        if direct_video_decode:
            loader_dataset = _DirectVideoPrecomputeDataset(
                record_catalog,
                image_size=image_size,
                video_decode_threads=int(data_cfg.get("video_decode_threads", 1)),
            )
            # The direct dataset intentionally shares the parent's read-only,
            # already-built record index. Unlike the full training Dataset it
            # performs no cache writes or parquet/action processing, so fork
            # avoids both spawn reconstruction and COW growth.
            effective_start_method = "fork"
        else:
            loader_dataset = _IndexedPrecomputeDataset(dataset)
        loader_kwargs: dict[str, Any] = {
            "dataset": loader_dataset,
            "batch_sampler": batch_sampler,
            "num_workers": num_workers,
            "collate_fn": _collate_precompute_batch,
            "pin_memory": device.type == "cuda",
        }
        if num_workers > 0:
            loader_kwargs.update(
                persistent_workers=True,
                prefetch_factor=prefetch_factor,
                multiprocessing_context=effective_start_method,
                worker_init_fn=partial(
                    _configure_precompute_worker,
                    worker_threads=worker_threads,
                    video_cache_size=worker_video_cache_size,
                    parquet_cache_size=worker_parquet_cache_size,
                    episode_cache_size=worker_episode_cache_size,
                ),
            )
        data_loader = DataLoader(**loader_kwargs)
        num_batches = _ceil_div(stop_index - first_index, batch_size)
        merged_loader = _merge_precompute_chunks(data_loader, batch_size)
        print(
            "[vjepa-cache] pipeline "
            f"inference_batch={batch_size} decode_chunk={decode_batch_size} "
            f"workers={num_workers} prefetch={prefetch_factor} "
            f"start_method={effective_start_method} direct_video={direct_video_decode} "
            "worker_lru="
            f"video:{worker_video_cache_size}/parquet:{worker_parquet_cache_size}/"
            f"episode:{worker_episode_cache_size}"
        )
        iterator = tqdm(
            merged_loader,
            desc=f"precompute:{split}",
            total=num_batches,
            disable=dry_run,
        )
        for (
            batch_indices,
            raw_video,
            frame_validity,
            camera_validity,
            frame_counts,
            sampled_video_indices,
        ) in iterator:
            batch_items = []
            for row, (source_index, actual_indices) in enumerate(
                zip(batch_indices, sampled_video_indices)
            ):
                record = record_catalog[int(source_index)]
                if record.get("window_start") is not None:
                    record["sampled_frame_indices"] = actual_indices
                paths, manifest_path = _resolve_cache_targets(
                    record,
                    cache_dir=cache_dir,
                    feature_formats=feature_formats,
                    cache_layout=cache_layout,
                    manifest_name=manifest_name,
                    cache_namespace=cache_namespace,
                )
                manifest_paths.add(manifest_path)
                cache_identities = cache_identities_for_record(record)
                pending_paths = {}
                for fmt, path in paths.items():
                    ready = cache_targets_ready_for_record(
                        record,
                        {fmt: path},
                        {fmt: cache_identities[fmt]},
                    )
                    if overwrite or not ready:
                        pending_paths[fmt] = path
                if not pending_paths:
                    skipped_existing += 1
                    continue
                batch_items.append(
                    (row, record, pending_paths, manifest_path, cache_identities)
                )
            if not batch_items:
                continue

            if encoder is None:
                encoder = _build_encoder(visual_cfg, device)
                pooler = VisualTokenPooler(pooling_cfg).to(device).eval()

            camera_validity_cpu_batch = camera_validity
            raw_video = raw_video.to(device, non_blocking=True)
            frame_validity = frame_validity.to(device, non_blocking=True)
            camera_validity = camera_validity.to(device, non_blocking=True)

            autocast_context = (
                torch.autocast(device_type="cuda", dtype=feature_dtype)
                if device.type == "cuda"
                and feature_dtype in {torch.float16, torch.bfloat16}
                else nullcontext()
            )
            with torch.inference_mode(), autocast_context:
                assert encoder is not None
                encoded = encoder(
                    raw_video,
                    frame_validity=frame_validity,
                    camera_validity=camera_validity,
                )
                encoded, vision_token_mask = _pad_temporal_tokens(
                    encoded,
                    target_tokens=target_tokens,
                    frame_counts=frame_counts,
                    tubelet_size=tubelet_size,
                )
                encoded = encoded.to(dtype=feature_dtype)
                features_by_format = {"unpooled": encoded, "dense": encoded}
                if "pooled" in feature_formats:
                    assert pooler is not None
                    features_by_format["pooled"] = pooler(encoded).to(dtype=feature_dtype)

            # One batched D2H transfer avoids a synchronization point for every
            # sample. Individual compact clones below detach views from the
            # batch storage before they enter the bounded writer queue.
            features_by_format_cpu = {
                fmt: tensor.detach().cpu()
                for fmt, tensor in features_by_format.items()
            }
            vision_token_mask_cpu_batch = vision_token_mask.detach().cpu()

            for row, record, paths, manifest_path, cache_identities in batch_items:
                for fmt, path in paths.items():
                    cache_identity = cache_identities[fmt]
                    feature_row = features_by_format_cpu[fmt][row]
                    camera_valid_row = camera_validity_cpu_batch[row]
                    trimmed_camera_slots = 0
                    if trim_invalid_camera_tail:
                        feature_row, camera_valid_row, trimmed_camera_slots = _trim_invalid_camera_tail(
                            feature_row,
                            camera_valid_row,
                        )
                    # Keep cheap row views here. The bounded writer pool owns
                    # compact cloning so CPU postprocessing overlaps the next
                    # GPU inference batch.
                    features = feature_row
                    camera_valid_cpu = camera_valid_row
                    metadata = build_vjepa_feature_metadata(
                        dataset_path=record["source_dataset_path"],
                        episode_index=record["episode_index"],
                        camera_names=list(record["camera_names"]),
                        temporal_sampling=temporal_sampling_cfg,
                        image_size=image_size,
                        sparse_sample_rate=int(data_cfg.get("sparse_sample_rate", 8)),
                        max_episode_frames=int(data_cfg.get("max_episode_frames", 0)),
                        feature_format=fmt,
                        visual_encoder=visual_encoder_meta,
                        visual_token_pooling=pooling_cfg if fmt == "pooled" else None,
                        feature_shape=list(features.shape),
                        feature_dtype=str(features.dtype).replace("torch.", ""),
                        data_schema=(
                            record.get("required_data_schema")
                            if record.get("required_data_schema")
                            in {
                                "d324_state_action_camera_v3",
                                "d324_state_action_camera_v4",
                            }
                            else None
                        ),
                        action_representation=(
                            (
                                "absolute_d324"
                                if str(data_cfg.get("dataset_variant", ""))
                                in {
                                    "dexjoco_native44_action_blocks",
                                    "universal_raw52_action_blocks",
                                }
                                else resolve_action_normalizer_representation(data_cfg)
                            )
                            if record.get("required_data_schema")
                            in {
                                "d324_state_action_camera_v3",
                                "d324_state_action_camera_v4",
                            }
                            else None
                        ),
                        action_normalizer=dict(
                            record.get("visual_feature_cache", {})
                        ).get("action_normalizer"),
                        window_start=record.get("window_start"),
                        window_end=record.get("window_end"),
                        sampled_frame_indices=record.get("sampled_frame_indices"),
                    )
                    metadata["camera_storage"] = {
                        "mode": "right_trim_invalid_tail" if trim_invalid_camera_tail else "fixed_config_slots",
                        "configured_camera_count": int(camera_validity.shape[1]),
                        "stored_camera_count": int(features.shape[0]),
                        "trimmed_trailing_slots": int(trimmed_camera_slots),
                    }
                    metadata["cache_identity"] = cache_identity
                    metadata["metadata_hash"] = stable_json_hash(
                        {key: value for key, value in metadata.items() if key != "metadata_hash"}
                    )
                    payload = {
                        "features": features,
                        "vision_attention_mask": vision_token_mask_cpu_batch[row],
                        "camera_valid_mask": camera_valid_cpu,
                        "metadata": metadata,
                    }
                    if record.get("sampled_frame_indices") is not None:
                        payload["sampled_frame_indices"] = list(
                            record["sampled_frame_indices"]
                        )
                    assert cache_writer is not None
                    cache_writer.submit(
                        payload=payload,
                        path=path,
                        cache_identity=cache_identity,
                        manifest_path=manifest_path,
                        manifest_record=build_manifest_record(
                            split=split,
                            cache_path=path,
                            metadata=metadata,
                            feature_format=fmt,
                        ),
                    )
                processed += 1

    if cache_writer is not None:
        cache_writer.close()

    if verify_only:
        if missing_targets:
            details = "\n  - ".join(str(path) for path in missing_targets)
            raise FileNotFoundError(
                f"V-JEPA cache 完整性校验失败；已检查 {checked_targets} 个目标，"
                f"至少缺少 {len(missing_targets)} 个（最多展示 20 个）:\n  - {details}"
            )
        print(f"V-JEPA cache 完整性校验通过: checked_targets={checked_targets}")
        return
    if len(manifest_paths) == 1:
        manifest_summary = str(next(iter(manifest_paths)))
    else:
        manifest_summary = f"{len(manifest_paths)} 个 manifest.jsonl"
    print(
        "V-JEPA 预计算完成: "
        f"processed={processed}, skipped_existing={skipped_existing}, "
        f"skipped_before_resume={skipped_before_resume}, adopted_legacy={adopted_legacy}, "
        f"dry_run={dry_run}, manifest={manifest_summary}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="离线生成 V-JEPA feature cache")
    parser.add_argument("--config", default="configs/vjepa_extraction/vjepa_precompute.yaml", help="预计算配置 YAML")
    parser.add_argument("--dry-run", action="store_true", help="只检查配置和缓存路径，不加载 V-JEPA、不写文件")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="扫描所有目标缓存文件并要求其存在且非空；不加载 V-JEPA、不写文件",
    )
    parser.add_argument(
        "--verify-identities",
        action="store_true",
        help="与 --verify-only 配合，要求每个缓存的 identity 与当前训练配置完全匹配",
    )
    parser.add_argument(
        "--verify-samples-per-task",
        type=int,
        default=0,
        help="--verify-only 时每个任务/缓存目录抽样多少条；0 保持全量校验",
    )
    parser.add_argument(
        "--verify-sample-seed",
        type=int,
        default=42,
        help="目录级缓存抽样的确定性随机种子",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="限制每个 split 处理的样本数，便于调试")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖配置中的 batch_size")
    parser.add_argument(
        "--decode-batch-size",
        type=int,
        default=None,
        help=(
            "每个 DataLoader worker 单次解码的小批量；主进程会将其拼成 --batch-size。"
            "必须整除 batch-size，V3 建议 8。"
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="覆盖预计算 DataLoader worker 数；默认读取 source config 的 data.num_workers",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=None,
        help="覆盖每个 worker 预取 batch 数；大 batch 建议保持 1",
    )
    parser.add_argument(
        "--worker-start-method",
        choices=("spawn", "fork", "forkserver"),
        default=None,
        help="DataLoader 进程启动方式；大型多任务数据集建议 spawn，避免 fork COW 内存膨胀",
    )
    parser.add_argument(
        "--writer-workers",
        type=int,
        default=None,
        help="异步 torch.save 写盘线程数；dense V3 cache 建议 8-32",
    )
    parser.add_argument(
        "--max-pending-writes",
        type=int,
        default=None,
        help="写盘队列上限；达到上限后对生产端施加背压",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val"),
        default=None,
        help="覆盖配置中的数据 split；Stage-2 无验证集时使用 --splits train",
    )
    parser.add_argument(
        "--verify-workers",
        type=int,
        default=None,
        help="--verify-only 并行文件检查线程数；默认读取 data.cache_verify_workers",
    )
    parser.add_argument(
        "--source-config",
        default=None,
        help="覆盖预计算 YAML 中的 source_config，确保缓存与本次训练配置使用同一批数据",
    )
    parser.add_argument(
        "--use-source-settings",
        action="store_true",
        help="从 source config 读取 temporal/pooling/cache 设置；一键训练流水线建议启用",
    )
    parser.add_argument(
        "--role",
        choices=("intent", "actor", "target"),
        default=None,
        help="使用 source config 中指定支路的 temporal/cache 配置。",
    )
    parser.add_argument(
        "--resume-from-missing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="从首个未检测到完整缓存内容的条目继续；可用 --no-resume-from-missing 覆盖配置",
    )
    args = parser.parse_args()
    run_precompute(
        _resolve_project_path(args.config),
        dry_run=bool(args.dry_run),
        max_samples=args.max_samples,
        batch_size_override=args.batch_size,
        decode_batch_size_override=args.decode_batch_size,
        num_workers_override=args.num_workers,
        prefetch_factor_override=args.prefetch_factor,
        worker_start_method_override=args.worker_start_method,
        writer_workers_override=args.writer_workers,
        max_pending_writes_override=args.max_pending_writes,
        resume_from_missing_override=args.resume_from_missing,
        source_config_override=args.source_config,
        use_source_settings=bool(args.use_source_settings),
        verify_only=bool(args.verify_only),
        verify_identities=bool(args.verify_identities),
        verify_workers_override=args.verify_workers,
        verify_samples_per_task=max(0, int(args.verify_samples_per_task)),
        verify_sample_seed=int(args.verify_sample_seed),
        splits_override=args.splits,
        role_override=args.role,
    )


if __name__ == "__main__":
    main()
