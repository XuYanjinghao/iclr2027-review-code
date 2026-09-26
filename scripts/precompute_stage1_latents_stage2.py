#!/usr/bin/env python
"""为 v2 Stage-2 离线预计算冻结 Stage-1 fused latent。

这个脚本只缓存 Stage-1 共享编码器/融合模块的输出，也就是
`DexV2Runner.encode_visual_action(... )["fused_tokens"]`。它刻意不缓存
intent_qformer / actor_qformer 的输出，因为这些模块在 Stage-2 中仍会训练。

默认输出目录结构（cache_layout=dataset_root）：
    <dataset_root>/<output_dir>/<split>/intent/<source_dataset_slug>/episode_00000000.pt
    <dataset_root>/<output_dir>/<split>/windows/<source_dataset_slug>/episode_00000000_start_000000.pt
    <dataset_root>/<output_dir>/<split>/manifest.jsonl

--trust_legacy_stage1_checkpoint_normalizer

示例：
python scripts/precompute_stage1_latents_stage2.py \
  --config configs/train/v2_stage2_latent_policy.yaml \
  --splits train val \
  --cache_layout dataset_root \
  --output_dir stage1_latent_cache/v2_stage2 \
  --batch_size 512 \
  --encode_batch_size 512 \
  --loader_workers 32 \
  --prefetch_batches 4 \
  --writer_workers 4 \
  --trust_legacy_stage1_checkpoint_normalizer \
  --empty_cache_every 0 \
  --profile_every 256
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

import torch
from torch.amp import autocast
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset
from dataset.action_preprocessing import (
    action_normalizer_metadata,
    load_action_normalizer_stats,
    require_action_normalizer_stats,
    resolve_action_normalizer_representation,
)
from dataset.stage1_latent_cache import (
    DEFAULT_STAGE1_LATENT_CACHE_DIR,
    SUPPORTED_STAGE1_LATENT_CACHE_LAYOUTS,
    normalize_stage1_latent_cache_config,
    stage1_latent_cache_path,
    stage1_latent_manifest_path,
    with_stage1_latent_cache_namespace,
)
from dataset.temporal_sampling import normalize_temporal_sampling_config
from dataset.vjepa_feature_cache import checkpoint_file_identity, stable_json_hash
from models.v2.visual import VisualTokenPooler
from models.v2.vjepa2 import FrozenVJEPA2VideoEncoder
from train.common.config import build_model_from_config, load_config, validate_experiment_config
from train.train import (
    _load_v2_stage1_checkpoint,
    _resolve_dataset_groups,
    _resolve_dataset_sources,
    _resolve_paths,
    _v2_visual_feature_cache_cfg,
)


def _resolve_project_path(path_like: str | Path) -> Path:
    path = Path(path_like).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _build_online_actor_visual_encoder(
    cfg: Mapping[str, Any],
    device: torch.device,
) -> tuple[FrozenVJEPA2VideoEncoder, VisualTokenPooler, str]:
    visual_cfg = dict(dict(dict(cfg.get("model", {})).get("intent_encoder", {})).get("visual_encoder", {}))
    if str(visual_cfg.get("type", "")) != "vjepa2_1":
        raise ValueError("online_vjepa_two_frames requires visual_encoder.type=vjepa2_1")
    encoder = FrozenVJEPA2VideoEncoder(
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
    if encoder.tubelet_size != 2:
        raise ValueError(
            "online_vjepa_two_frames currently requires visual_encoder.tubelet_size=2, "
            f"got {encoder.tubelet_size}"
        )
    pooler = VisualTokenPooler(dict(visual_cfg.get("visual_token_pooling", {}))).to(device).eval()
    weights_path = _resolve_project_path(visual_cfg["weights_path"])
    weights_stat = weights_path.stat()
    fingerprint_payload = {
        "type": "vjepa2_1",
        "repo_path": str(_resolve_project_path(visual_cfg["repo_path"])),
        "weights_path": str(weights_path),
        "weights_size": int(weights_stat.st_size),
        "weights_mtime_ns": int(weights_stat.st_mtime_ns),
        "checkpoint_key": str(visual_cfg.get("checkpoint_key", "ema_encoder")),
        "image_size": int(visual_cfg.get("image_size", 384)),
        "patch_size": int(visual_cfg.get("patch_size", 16)),
        "tubelet_size": int(visual_cfg.get("tubelet_size", 2)),
        "layer_aggregation": dict(visual_cfg.get("layer_aggregation", {})),
        "visual_token_pooling": dict(visual_cfg.get("visual_token_pooling", {})),
    }
    return encoder, pooler, stable_json_hash(fingerprint_payload)


class _RuntimeProfiler:
    def __init__(
        self,
        *,
        every: int,
        device: torch.device,
        cuda_sync: bool = False,
    ) -> None:
        self.every = max(0, int(every))
        self.device = device
        self.cuda_sync = bool(cuda_sync) and device.type == "cuda"
        self.enabled = self.every > 0
        self.times: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.total_items = 0
        self._last_report_items = 0
        self._last_report_time = time.perf_counter()
        self._start_time = self._last_report_time

    def add(self, name: str, seconds: float, *, count: int = 1) -> None:
        if not self.enabled:
            return
        self.times[name] = self.times.get(name, 0.0) + max(0.0, float(seconds))
        self.counts[name] = self.counts.get(name, 0) + int(count)

    @contextmanager
    def measure(self, name: str, *, count: int = 1) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        if self.cuda_sync:
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.cuda_sync:
                torch.cuda.synchronize(self.device)
            self.add(name, time.perf_counter() - start, count=count)

    def step(self, count: int, *, split: str, role: str, pending_writes: int = 0) -> None:
        if not self.enabled:
            return
        self.total_items += int(count)
        if self.total_items - self._last_report_items < self.every:
            return
        self.report(split=split, role=role, pending_writes=pending_writes)

    def report(self, *, split: str, role: str, pending_writes: int = 0, force: bool = False) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        delta_items = self.total_items - self._last_report_items
        if delta_items <= 0 and not force:
            return
        elapsed = max(1e-9, now - self._last_report_time)
        total_elapsed = max(1e-9, now - self._start_time)
        recent_rate = delta_items / elapsed if delta_items > 0 else 0.0
        total_rate = self.total_items / total_elapsed if self.total_items > 0 else 0.0
        timed_total = sum(self.times.values())
        parts = []
        for name, seconds in sorted(self.times.items(), key=lambda item: item[1], reverse=True):
            percent = 100.0 * seconds / timed_total if timed_total > 0 else 0.0
            avg_ms = 1000.0 * seconds / max(1, self.counts.get(name, 1))
            parts.append(f"{name}={seconds:.2f}s/{percent:.0f}%/{avg_ms:.1f}ms")
        print(
            f"[stage1-latent-cache:profile] split={split} role={role} "
            f"items={self.total_items} recent={recent_rate:.2f}/s total={total_rate:.2f}/s "
            f"pending_writes={pending_writes} {self._system_snapshot()} "
            f"timers: {', '.join(parts) if parts else 'none'}"
        )
        self._last_report_items = self.total_items
        self._last_report_time = now

    def _system_snapshot(self) -> str:
        fields = _process_status_fields(("State", "Threads", "VmRSS", "VmHWM"))
        proc = ", ".join(f"{key}={value}" for key, value in fields.items())
        if self.device.type == "cuda" and torch.cuda.is_available():
            allocated = _format_bytes(torch.cuda.memory_allocated(self.device))
            reserved = _format_bytes(torch.cuda.memory_reserved(self.device))
            peak = _format_bytes(torch.cuda.max_memory_allocated(self.device))
            cuda = f"cuda_alloc={allocated}, cuda_reserved={reserved}, cuda_peak={peak}"
        else:
            cuda = "cuda=unavailable"
        return f"proc[{proc}] {cuda}"


def _process_status_fields(names: tuple[str, ...]) -> dict[str, str]:
    wanted = set(names)
    fields: dict[str, str] = {}
    try:
        with Path("/proc/self/status").open("r", encoding="utf-8") as handle:
            for line in handle:
                key, _, value = line.partition(":")
                if key in wanted:
                    fields[key] = value.strip()
    except OSError:
        pass
    return {name: fields.get(name, "unknown") for name in names}


@contextmanager
def _profile_measure(
    profiler: _RuntimeProfiler | None,
    name: str,
    *,
    count: int = 1,
) -> Iterator[None]:
    if profiler is None:
        yield
        return
    with profiler.measure(name, count=count):
        yield


def _device_from_arg(name: str) -> torch.device:
    raw = str(name).lower()
    if raw == "auto":
        raw = "cuda" if torch.cuda.is_available() else "cpu"
    if raw == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定 device=cuda，但当前 PyTorch 不可用 CUDA。")
    return torch.device(raw)


def _dtype_from_arg(name: str) -> torch.dtype:
    raw = str(name).lower()
    if raw in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if raw in {"fp16", "float16", "half"}:
        return torch.float16
    if raw in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"不支持的 dtype: {name!r}")


def _stage1_checkpoint_from_config(cfg: Mapping[str, Any], override: str | None) -> str:
    if override:
        return override
    training_cfg = dict(cfg.get("training", {}))
    stage2_cfg = dict(training_cfg.get("stage2", {}))
    path = stage2_cfg.get("stage1_checkpoint") or training_cfg.get("stage1_checkpoint")
    if not path:
        raise ValueError("未找到 Stage-1 checkpoint，请传 --stage1_checkpoint 或配置 training.stage2.stage1_checkpoint。")
    return str(path)


def _build_stage2_dataset(
    cfg: Mapping[str, Any],
    *,
    split: str,
    shuffle: bool = False,
    video_decode_threads: int | None = None,
) -> Stage2CrossCombinationDataset:
    common_cfg = dict(cfg.get("common", {}))
    data_cfg = dict(cfg.get("data", {}))
    model_cfg = dict(cfg.get("model", {}))
    visual_cfg = dict(
        dict(model_cfg.get("intent_encoder", {})).get("visual_encoder", {})
    )
    mixing_cfg = dict(data_cfg.get("mixing", {}))
    temporal_sampling = normalize_temporal_sampling_config(data_cfg.get("temporal_sampling"))
    dataset_sources = _resolve_dataset_groups(data_cfg) or _resolve_dataset_sources(data_cfg)
    legacy_paths = _resolve_paths(list(data_cfg.get("dataset_paths", [])))
    dataset_variant = str(data_cfg.get("dataset_variant", "stage2_cross"))
    native_observation_latent = dataset_variant == "dexjoco_native_observation_latent_target"
    dataset_cls = Stage2CrossCombinationDataset
    if native_observation_latent:
        from dataset.dexjoco_native_dp_dataset import DexJoCoNativeObservationLatentTargetDataset

        dataset_cls = DexJoCoNativeObservationLatentTargetDataset
    dataset = dataset_cls(
        dataset_paths=legacy_paths,
        dataset_sources=dataset_sources,
        min_episode_frames=2,
        pred_horizon=int(common_cfg.get("pred_horizon", 50)),
        context_frames=int(data_cfg.get("context_frames", 30)),
        sparse_sample_rate=int(data_cfg.get("sparse_sample_rate", 1)),
        image_size=int(common_cfg.get("image_size", 224)),
        split=split,
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        task_filter=data_cfg.get("task_filter"),
        preload_to_memory=False,
        augment=False,
        augmentation_config=dict(data_cfg.get("augmentation", {})),
        split_by_task=bool(data_cfg.get("split_by_task", False)),
        task_split_file=data_cfg.get("task_split_file"),
        statistics_path=(
            data_cfg.get("source_d324_action_statistics_path")
            if native_observation_latent
            else data_cfg.get("statistics_path")
        ),
        preprocess_stats=None,
        state_statistics_path=data_cfg.get("state_statistics_path"),
        state_preprocess_stats=None,
        intent_action_statistics_path=data_cfg.get("intent_action_statistics_path"),
        shuffle_combinations=shuffle,
        actor_stride=int(data_cfg.get("actor_stride", 0)),
        allow_self_combination=bool(data_cfg.get("allow_self_combination", False)),
        future_wrist_target_mode=str(data_cfg.get("future_wrist_target_mode", "absolute")),
        action_normalizer_representation=(
            "absolute_d324"
            if native_observation_latent
            else resolve_action_normalizer_representation(data_cfg)
        ),
        normalizer_max_samples=int(data_cfg.get("normalizer_max_samples", 200_000)),
        stage2_sampling_ratio=dict(mixing_cfg.get("stage2_sampling_ratio", {})),
        pair_mode=str(mixing_cfg.get("pair_mode", data_cfg.get("pair_mode", "source_ratio"))),
        actor_history_frames=int(data_cfg.get("actor_history_frames", 2)),
        actor_visual_precompute=str(data_cfg.get("actor_visual_precompute", "cached_vjepa")),
        target_visual_frames=int(data_cfg.get("target_visual_frames", 4)),
        target_visual_selection=str(data_cfg.get("target_visual_selection", "action_frame_linspace")),
        task_match_key=str(data_cfg.get("task_match_key", "raw_task_id")),
        temporal_sampling=temporal_sampling,
        role_temporal_sampling=dict(data_cfg.get("role_temporal_sampling", {})),
        camera_names=list(data_cfg.get("camera_names", ["first_person"])),
        visual_feature_cache=_v2_visual_feature_cache_cfg(data_cfg, visual_cfg),
        role_visual_feature_cache=dict(data_cfg.get("role_visual_feature_cache", {})),
        task_normalizer=dict(data_cfg.get("task_normalizer", {})),
        required_data_schema=data_cfg.get("required_data_schema"),
        stage1_latent_cache={"enabled": False},
        video_cache_size=int(data_cfg.get("video_cache_size", 0)),
        parquet_cache_size=int(data_cfg.get("parquet_cache_size", 8)),
        episode_cache_size=int(data_cfg.get("episode_cache_size", 4)),
        video_decode_threads=int(
            video_decode_threads
            if video_decode_threads is not None
            else data_cfg.get("video_decode_threads", 1)
        ),
    )
    if native_observation_latent:
        dataset.prepare_native_action_targets(
            action_statistics_path=data_cfg["statistics_path"],
            allegro_model_path=data_cfg.get("allegro_model_path"),
            native_cache_dir=data_cfg.get("native_observation_state_cache_dir"),
            replay_cache_dir=data_cfg.get("native_observation_replay_cache_dir"),
        )
    # This precompute path is a single process with a thread pool.  Reusing the
    # small number of task-level parquet shards avoids re-scanning the same
    # in-memory shard once per episode.  Regular multi-process training keeps
    # the memory-saving filtered read path.
    seen_role_datasets: set[int] = set()
    for episode in dataset.episodes:
        for role in ("intent", "actor", "target"):
            role_dataset = episode.get(f"{role}_lerobot_ds", episode["lerobot_ds"])
            marker = id(role_dataset)
            if marker in seen_role_datasets:
                continue
            seen_role_datasets.add(marker)
            setattr(role_dataset, "_cache_full_parquet_shards", True)
    return dataset


def _to_device_batch(value: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    if value is None:
        return None
    return value.to(device=device, non_blocking=False)


def _to_store_tensor(value: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    if value is None:
        return None
    out = value.detach().cpu()
    if out.is_floating_point():
        out = out.to(dtype=dtype)
    out = out.contiguous()
    # torch.save serializes the whole underlying storage. A contiguous view into a
    # larger tensor can still retain that larger storage, so compact slices before
    # writing per-window files.
    storage_nbytes = out.untyped_storage().nbytes()
    logical_nbytes = out.numel() * out.element_size()
    if storage_nbytes > logical_nbytes:
        out = out.clone(memory_format=torch.contiguous_format)
    return out


def _batch_size_from_args(value: int, *, name: str) -> int:
    size = int(value)
    if size <= 0:
        raise ValueError(f"{name} 必须为正整数，当前为 {value!r}。")
    return size


def _vision_time_dim(vision: torch.Tensor) -> int:
    if vision.dim() == 5:
        return 0
    if vision.dim() == 4:
        # raw image/video: [T,3,H,W]；cached V-JEPA: [V,T,P,D]
        if vision.shape[1] == 3 and vision.shape[2] == vision.shape[3]:
            return 0
        return 1
    if vision.dim() == 3:
        return 0
    raise ValueError(f"Unsupported vision tensor shape: {tuple(vision.shape)}")


def _is_cached_vjepa_vision(vision: torch.Tensor) -> bool:
    return vision.dim() == 4 and not (vision.shape[1] == 3 and vision.shape[2] == vision.shape[3])


def _pad_time_tensors(
    tensors: list[torch.Tensor],
    *,
    name: str,
    pad_value: float | int | bool = 0,
    padding_side: str = "right",
) -> tuple[torch.Tensor, torch.Tensor]:
    if not tensors:
        raise ValueError(f"{name} batch 不能为空。")
    if padding_side not in {"left", "right"}:
        raise ValueError(f"padding_side 只支持 left/right，当前为 {padding_side!r}。")
    trailing_shape = tuple(tensors[0].shape[1:])
    max_len = max(int(tensor.shape[0]) for tensor in tensors)
    padded_items = []
    masks = []
    for tensor in tensors:
        if tuple(tensor.shape[1:]) != trailing_shape:
            raise ValueError(f"同一 batch 内 {name} 除时间维外形状必须一致。")
        length = int(tensor.shape[0])
        shape = (max_len, *trailing_shape)
        padded = torch.full(shape, pad_value, dtype=tensor.dtype, device=tensor.device)
        start = max_len - length if padding_side == "left" else 0
        padded[start : start + length] = tensor
        mask = torch.zeros(max_len, dtype=torch.bool, device=tensor.device)
        mask[start : start + length] = True
        padded_items.append(padded)
        masks.append(mask)
    return torch.stack(padded_items), torch.stack(masks)


def _pad_vision_tensors(
    tensors: list[torch.Tensor],
    *,
    explicit_masks: list[torch.Tensor | None],
    name: str,
    padding_side: str = "right",
) -> tuple[torch.Tensor, torch.Tensor]:
    if not tensors:
        raise ValueError(f"{name} batch 不能为空。")
    if padding_side not in {"left", "right"}:
        raise ValueError(f"padding_side 只支持 left/right，当前为 {padding_side!r}。")

    first = tensors[0]
    cached_vjepa = _is_cached_vjepa_vision(first)
    raw_multicamera = (not cached_vjepa) and first.dim() in {4, 5}
    if cached_vjepa:
        _, _, patch_tokens, feature_dim = first.shape
        max_camera_count = max(int(tensor.shape[0]) for tensor in tensors)
        max_len = max(int(tensor.shape[1]) for tensor in tensors)
        padded = torch.zeros(
            len(tensors),
            max_camera_count,
            max_len,
            patch_tokens,
            feature_dim,
            dtype=first.dtype,
            device=first.device,
        )
    elif raw_multicamera:
        if first.dim() == 4:
            _, channels, height, width = first.shape
        else:
            _, _, channels, height, width = first.shape
        max_camera_count = max(int(tensor.shape[1]) if tensor.dim() == 5 else 1 for tensor in tensors)
        max_len = max(int(tensor.shape[0]) for tensor in tensors)
        padded = torch.zeros(
            len(tensors),
            max_len,
            max_camera_count,
            channels,
            height,
            width,
            dtype=first.dtype,
            device=first.device,
        )
    else:
        time_dim = _vision_time_dim(first)
        if time_dim != 0:
            raise ValueError(f"{name} 暂不支持形状 {tuple(first.shape)} 的视觉 batch padding。")
        trailing_shape = tuple(first.shape[1:])
        max_len = max(int(tensor.shape[0]) for tensor in tensors)
        padded = torch.zeros(
            len(tensors),
            max_len,
            *trailing_shape,
            dtype=first.dtype,
            device=first.device,
        )
        max_camera_count = 0

    attention_mask = torch.zeros(len(tensors), max_len, dtype=torch.bool, device=first.device)
    for index, tensor in enumerate(tensors):
        if _is_cached_vjepa_vision(tensor) != cached_vjepa:
            raise ValueError(f"同一 batch 内不能混用 cached V-JEPA 和 raw video: {name}")
        if cached_vjepa:
            if tensor.dim() != 4 or tuple(tensor.shape[2:]) != tuple(first.shape[2:]):
                raise ValueError(f"同一 batch 内 {name} 的 V-JEPA patch/feature 维度必须一致。")
            camera_count = int(tensor.shape[0])
            length = int(tensor.shape[1])
            start = max_len - length if padding_side == "left" else 0
            padded[index, :camera_count, start : start + length] = tensor
        elif raw_multicamera:
            if tensor.dim() == 4:
                tensor = tensor.unsqueeze(1)
            if tensor.dim() != 5 or tuple(tensor.shape[2:]) != (channels, height, width):
                raise ValueError(f"同一 batch 内 {name} 的 raw video 形状必须一致。")
            length = int(tensor.shape[0])
            camera_count = int(tensor.shape[1])
            start = max_len - length if padding_side == "left" else 0
            padded[index, start : start + length, :camera_count] = tensor
        else:
            if tuple(tensor.shape[1:]) != trailing_shape:
                raise ValueError(f"同一 batch 内 {name} 除时间维外形状必须一致。")
            length = int(tensor.shape[0])
            start = max_len - length if padding_side == "left" else 0
            padded[index, start : start + length] = tensor

        mask = explicit_masks[index]
        if mask is None:
            attention_mask[index, start : start + length] = True
        else:
            mask = torch.as_tensor(mask, dtype=torch.bool, device=first.device).reshape(-1)
            if mask.numel() != length:
                raise ValueError(
                    f"{name} 的 vision_attention_mask 长度 {mask.numel()} 与视觉长度 {length} 不一致。"
                )
            attention_mask[index, start : start + length] = mask

    return padded, attention_mask


def _stack_optional_tensors(values: list[torch.Tensor | None], *, name: str) -> torch.Tensor | None:
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError(f"同一 batch 内不能混合有/无 {name}。")
    tensors = [value for value in values if value is not None]
    shape = tuple(tensors[0].shape)
    for tensor in tensors:
        if tuple(tensor.shape) != shape:
            raise ValueError(f"同一 batch 内 {name} 形状必须一致。")
    return torch.stack(tensors)


def _slice_optional_batch(value: torch.Tensor | None, start: int, end: int) -> torch.Tensor | None:
    if value is None:
        return None
    return value[start:end]


def _cat_optional_batch(values: list[torch.Tensor | None]) -> torch.Tensor | None:
    if all(value is None for value in values):
        return None
    tensors = [value for value in values if value is not None]
    return torch.cat(tensors, dim=0)


def _encode_visual_action_batch(
    model: torch.nn.Module,
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    visual_features: torch.Tensor,
    action: torch.Tensor,
    valid_mask: torch.Tensor,
    vision_attention_mask: torch.Tensor | None,
    camera_valid_mask: torch.Tensor | None,
    store_dtype: torch.dtype,
    encode_batch_size: int = 0,
    target_encoder: bool = False,
) -> dict[str, torch.Tensor | None]:
    batch_size = int(visual_features.shape[0])
    encode_batch_size = int(encode_batch_size or 0)
    if encode_batch_size > 0 and batch_size > encode_batch_size:
        chunks: list[dict[str, torch.Tensor | None]] = []
        for start in range(0, batch_size, encode_batch_size):
            end = min(start + encode_batch_size, batch_size)
            chunks.append(
                _encode_visual_action_batch(
                    model,
                    device=device,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                    visual_features=visual_features[start:end],
                    action=action[start:end],
                    valid_mask=valid_mask[start:end],
                    vision_attention_mask=_slice_optional_batch(vision_attention_mask, start, end),
                    camera_valid_mask=_slice_optional_batch(camera_valid_mask, start, end),
                    store_dtype=store_dtype,
                    encode_batch_size=0,
                    target_encoder=target_encoder,
                )
            )
        return {
            "fused_tokens": _cat_optional_batch([chunk["fused_tokens"] for chunk in chunks]),
            "fused_token_validity": _cat_optional_batch(
                [chunk.get("fused_token_validity") for chunk in chunks]
            ),
        }

    model_dtype = next(
        (parameter.dtype for parameter in model.parameters() if parameter.is_floating_point()),
        torch.float32,
    )

    def model_input(value: torch.Tensor | None) -> torch.Tensor | None:
        moved = _to_device_batch(value, device)
        if moved is not None and moved.is_floating_point() and not use_amp:
            moved = moved.to(dtype=model_dtype)
        return moved

    with torch.no_grad(), autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        encode_fn = getattr(model, "encode_target_visual_action", None) if target_encoder else None
        if encode_fn is None:
            encode_fn = model.encode_visual_action
        encoded = encode_fn(
            model_input(visual_features),
            model_input(action),
            valid_mask=model_input(valid_mask),
            vision_attention_mask=_to_device_batch(vision_attention_mask, device),
            camera_valid_mask=_to_device_batch(camera_valid_mask, device),
            apply_visual_mask=False,
            apply_action_mask=False,
        )
    return {
        "fused_tokens": _to_store_tensor(encoded["fused_tokens"], store_dtype),
        "fused_token_validity": _to_store_tensor(encoded.get("fused_token_validity"), store_dtype),
    }


def _trim_valid_token_tail(
    tokens: torch.Tensor,
    validity: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    def compact(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().clone(memory_format=torch.contiguous_format)

    if validity is None:
        return compact(tokens), None
    valid = validity.bool()
    if valid.numel() == 0 or bool(valid.all().item()):
        return compact(tokens), compact(valid)
    true_indices = torch.nonzero(valid, as_tuple=False).reshape(-1)
    if true_indices.numel() == 0:
        return compact(tokens[:0]), compact(valid[:0])
    end = int(true_indices[-1].item()) + 1
    return compact(tokens[:end]), compact(valid[:end])


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def _normalizer_metadata(data: Mapping[str, Any]) -> dict[str, Any]:
    raw_stats = dict(data.get("normalizer_stats") or {})
    stats = action_normalizer_metadata(raw_stats) if raw_stats else {}
    raw_state_stats = dict(data.get("state_normalizer_stats") or {})
    state_stats = action_normalizer_metadata(raw_state_stats) if raw_state_stats else {}
    metadata = {
        "data_schema": data.get("data_schema", "d324_state_action_v2"),
        "action_statistics_version": stats.get("statistics_version"),
        "action_representation": stats.get("representation"),
        "action_normalization": stats.get("normalization"),
        "action_statistics_path": stats.get("statistics_path"),
        "action_statistics_sha256": stats.get("statistics_sha256"),
        "action_semantic_field": stats.get("semantic_field"),
        "action_reference_frame": stats.get("reference_frame"),
        "action_source_fps": stats.get("source_fps"),
        "action_fps": stats.get("action_fps"),
        "action_video_fps": stats.get("video_fps"),
        "action_max_video_frames": stats.get("max_video_frames"),
        "action_actor_stride": stats.get("actor_stride"),
        "action_prediction_horizon": stats.get("prediction_horizon"),
        "action_dataset_split": stats.get("dataset_split"),
    }
    if state_stats:
        metadata.update(
            {
                "state_statistics_version": state_stats.get("statistics_version"),
                "state_representation": state_stats.get("representation"),
                "state_normalization": state_stats.get("normalization"),
                "state_statistics_path": state_stats.get("statistics_path"),
                "state_statistics_sha256": state_stats.get("statistics_sha256"),
                "state_semantic_field": state_stats.get("semantic_field"),
                "state_data_schema": state_stats.get("data_schema"),
                "state_source_fps": state_stats.get("source_fps"),
                "state_action_fps": state_stats.get("action_fps"),
                "state_dataset_split": state_stats.get("dataset_split"),
            }
        )
    return metadata


def _episode_meta(dataset: Stage2CrossCombinationDataset, ep_idx: int) -> dict[str, Any]:
    ep = dataset.episodes[int(ep_idx)]
    local_ep_idx = int(ep["local_ep_idx"])
    source_episode = ep["lerobot_ds"].episodes[local_ep_idx]
    visual_encoder = dict(
        getattr(dataset, "visual_feature_cache", {}).get("visual_encoder", {}) or {}
    )
    return {
        "global_ep_idx": int(ep_idx),
        "local_ep_idx": local_ep_idx,
        "source_episode_index": int(source_episode.get("episode_index", -1)),
        "num_frames": int(ep.get("num_frames", source_episode.get("num_frames", -1))),
        "task_id": str(ep.get("task_id", "")),
        "raw_task_id": str(ep.get("raw_task_id", "")),
        "match_task_id": str(ep.get("match_task_id", "")),
        "dataset_name": str(ep.get("dataset_name", "")),
        "dataset_group": str(ep.get("dataset_group", "")),
        "source_type": str(ep.get("source_type", "")),
        "robot_id": str(ep.get("robot_id", "")),
        "dataset_path": str(ep["lerobot_ds"].dataset_path),
        "visual_encoder_fingerprint": stable_json_hash(visual_encoder),
    }


@lru_cache(maxsize=8)
def _stage1_checkpoint_fingerprint(checkpoint_path: str | Path) -> str:
    return stable_json_hash(
        checkpoint_file_identity(checkpoint_path, project_root=PROJECT_ROOT)
    )


def _cache_path(
    cache_dir: Path,
    *,
    cache_layout: str,
    split: str,
    role: str,
    ep_idx: int,
    meta: Mapping[str, Any],
    start_idx: int | None = None,
) -> Path:
    return stage1_latent_cache_path(
        cache_dir,
        split=split,
        role=role,
        cache_layout=cache_layout,
        global_ep_idx=int(ep_idx),
        source_dataset_path=str(meta["dataset_path"]),
        source_episode_index=int(meta["source_episode_index"]),
        start_idx=start_idx,
    )


def _format_bytes(num_bytes: int) -> str:
    value = float(max(0, int(num_bytes)))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
        if value < 1024.0 or unit == "PiB":
            return f"{value:.1f}{unit}"
        value /= 1024.0
    return f"{value:.1f}PiB"


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(dict(payload), tmp_path)
        tmp_path.replace(path)
    except Exception as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            usage = shutil.disk_usage(path.parent)
            free_text = _format_bytes(usage.free)
        except OSError:
            free_text = "unknown"
        raise RuntimeError(
            f"保存 Stage-1 latent cache 失败: path={path}, tmp_path={tmp_path}, "
            f"free_space={free_text}. 如果看到 No space left on device，请清理目标磁盘或改用更大的 --output_dir。"
        ) from exc


def _save_payload_record(payload: Mapping[str, Any], path: Path, record: Mapping[str, Any]) -> dict[str, Any]:
    _atomic_torch_save(payload, path)
    return dict(record)


def _queue_or_save_payload(
    payload: Mapping[str, Any],
    path: Path,
    record: Mapping[str, Any],
    *,
    write_executor: ThreadPoolExecutor | None,
) -> dict[str, Any] | Future:
    if write_executor is None:
        return _save_payload_record(payload, path, record)
    return write_executor.submit(_save_payload_record, payload, path, record)


def _drain_write_futures(
    pending: list[Future],
    write_record: Callable[[Mapping[str, Any]], None],
    *,
    block: bool = False,
    first_completed: bool = False,
) -> int:
    if not pending:
        return 0
    if block:
        return_when = FIRST_COMPLETED if first_completed else ALL_COMPLETED
        done, not_done = wait(pending, return_when=return_when)
    else:
        done = {future for future in pending if future.done()}
        not_done = set(pending) - done
    if not done:
        return 0
    pending[:] = list(not_done)
    for future in done:
        write_record(future.result())
    return len(done)


def _throttle_write_futures(
    pending: list[Future],
    write_record: Callable[[Mapping[str, Any]], None],
    *,
    max_pending: int,
) -> None:
    if max_pending <= 0:
        return
    while len(pending) >= max_pending:
        _drain_write_futures(pending, write_record, block=True, first_completed=True)


def _iter_prefetched_items(
    specs: Iterable[Mapping[str, Any]],
    load_item: Callable[[Mapping[str, Any]], dict[str, Any]],
    *,
    max_workers: int,
    max_prefetch_items: int,
) -> Iterable[dict[str, Any]]:
    if max_workers <= 0:
        for spec in specs:
            yield load_item(spec)
        return

    max_prefetch_items = max(1, int(max_prefetch_items))
    spec_iter = iter(specs)
    pending: deque[Future] = deque()

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="stage1-latent-load") as executor:
        exhausted = False

        def fill_pending() -> None:
            nonlocal exhausted
            while not exhausted and len(pending) < max_prefetch_items:
                try:
                    spec = next(spec_iter)
                except StopIteration:
                    exhausted = True
                    return
                pending.append(executor.submit(load_item, spec))

        fill_pending()
        while pending:
            future = pending.popleft()
            yield future.result()
            fill_pending()


def _iter_profiled_items(
    items: Iterable[dict[str, Any]],
    profiler: _RuntimeProfiler | None,
    name: str,
) -> Iterable[dict[str, Any]]:
    iterator = iter(items)
    while True:
        start = time.perf_counter()
        try:
            item = next(iterator)
        except StopIteration:
            return
        if profiler is not None:
            profiler.add(name, time.perf_counter() - start)
        yield item


def _encode_visual_action(
    model: torch.nn.Module,
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    visual_features: torch.Tensor,
    action: torch.Tensor,
    valid_mask: torch.Tensor,
    vision_attention_mask: torch.Tensor | None,
    camera_valid_mask: torch.Tensor | None,
    store_dtype: torch.dtype,
    encode_batch_size: int = 0,
    target_encoder: bool = False,
) -> dict[str, torch.Tensor | None]:
    encoded = _encode_visual_action_batch(
        model,
        device=device,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
        visual_features=visual_features.unsqueeze(0),
        action=action.unsqueeze(0),
        valid_mask=valid_mask.unsqueeze(0),
        vision_attention_mask=vision_attention_mask.unsqueeze(0) if vision_attention_mask is not None else None,
        camera_valid_mask=camera_valid_mask.unsqueeze(0) if camera_valid_mask is not None else None,
        store_dtype=store_dtype,
        encode_batch_size=encode_batch_size,
        target_encoder=target_encoder,
    )
    fused_tokens, fused_validity = _trim_valid_token_tail(
        encoded["fused_tokens"][0],
        encoded["fused_token_validity"][0] if encoded.get("fused_token_validity") is not None else None,
    )
    return {
        "fused_tokens": fused_tokens,
        "fused_token_validity": fused_validity,
    }


def _collate_visual_action_batch(
    items: list[Mapping[str, Any]],
    *,
    visual_key: str,
    action_key: str,
    valid_mask_key: str,
    vision_attention_mask_key: str,
    camera_valid_mask_key: str,
) -> dict[str, torch.Tensor | None]:
    visual_features, vision_attention_mask = _pad_vision_tensors(
        [item["data"][visual_key] for item in items],
        explicit_masks=[item["data"].get(vision_attention_mask_key) for item in items],
        name=visual_key,
        padding_side="right",
    )
    action, action_time_mask = _pad_time_tensors(
        [item["data"][action_key] for item in items],
        name=action_key,
        pad_value=0,
        padding_side="right",
    )
    valid_mask, valid_time_mask = _pad_time_tensors(
        [item["data"][valid_mask_key] for item in items],
        name=valid_mask_key,
        pad_value=0,
        padding_side="right",
    )
    if not torch.equal(action_time_mask, valid_time_mask):
        raise ValueError(f"{action_key} 与 {valid_mask_key} 的时间长度不一致。")
    return {
        "visual_features": visual_features,
        "action": action,
        "valid_mask": valid_mask,
        "vision_attention_mask": vision_attention_mask,
        "camera_valid_mask": _stack_optional_tensors(
            [item["data"].get(camera_valid_mask_key) for item in items],
            name=camera_valid_mask_key,
        ),
    }


def _encode_online_actor_visual_batch(
    raw_batch: Mapping[str, torch.Tensor | None],
    *,
    encoder: FrozenVJEPA2VideoEncoder,
    pooler: VisualTokenPooler,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    raw_video = raw_batch["visual_features"]
    if raw_video is None or raw_video.dim() != 6 or int(raw_video.shape[1]) != 2:
        shape = None if raw_video is None else tuple(raw_video.shape)
        raise ValueError(
            "online_vjepa_two_frames requires raw actor video [B,2,V,C,H,W], "
            f"got {shape}"
        )
    frame_validity = raw_batch["vision_attention_mask"]
    camera_validity = raw_batch["camera_valid_mask"]
    with torch.inference_mode(), autocast(
        device_type=device.type,
        dtype=amp_dtype,
        enabled=use_amp,
    ):
        encoded = encoder(
            raw_video.to(device, non_blocking=True),
            frame_validity=(
                frame_validity.to(device, non_blocking=True)
                if frame_validity is not None
                else None
            ),
            camera_validity=(
                camera_validity.to(device, non_blocking=True)
                if camera_validity is not None
                else None
            ),
        )
        encoded = pooler(encoded)
    token_count = int(encoded.shape[2])
    token_mask = torch.ones(
        encoded.shape[0],
        token_count,
        dtype=torch.bool,
        device=encoded.device,
    )
    return encoded, token_mask, (
        camera_validity.to(device, non_blocking=True)
        if camera_validity is not None
        else None
    )


def _window_cache_is_current(path: Path, *, cache_version: int, semantics_signature: str) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        try:
            payload = torch.load(
                path,
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
        except (TypeError, RuntimeError):
            payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return False
    if int(payload.get("cache_version", -1)) != int(cache_version):
        return False
    metadata = dict(payload.get("metadata", {}))
    return str(metadata.get("window_semantics_signature", "")) == str(semantics_signature)


def _intent_cache_target(
    *,
    dataset: Stage2CrossCombinationDataset,
    ep_idx: int,
    split: str,
    output_dir: Path,
    cache_layout: str,
) -> tuple[Path, dict[str, Any]]:
    meta = _episode_meta(dataset, ep_idx)
    path = _cache_path(
        output_dir,
        cache_layout=cache_layout,
        split=split,
        role="intent",
        ep_idx=ep_idx,
        meta=meta,
    )
    return path, meta


def _save_intent_cache(
    *,
    model: torch.nn.Module,
    dataset: Stage2CrossCombinationDataset,
    ep_idx: int,
    split: str,
    output_dir: Path,
    cache_layout: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    store_dtype: torch.dtype,
    checkpoint_path: str,
    overwrite: bool,
    encode_batch_size: int = 0,
) -> dict[str, Any]:
    path, meta = _intent_cache_target(
        dataset=dataset,
        ep_idx=ep_idx,
        split=split,
        output_dir=output_dir,
        cache_layout=cache_layout,
    )
    if path.exists() and not overwrite:
        return {"role": "intent", "cache_path": str(path), "skipped": True, **meta}

    data = dataset._load_intent_episode(ep_idx)
    encoded = _encode_visual_action(
        model,
        device=device,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
        visual_features=data["vision"],
        action=data["action"],
        valid_mask=data["valid_mask"],
        vision_attention_mask=data.get("vision_attention_mask"),
        camera_valid_mask=data.get("camera_valid_mask"),
        store_dtype=store_dtype,
        encode_batch_size=encode_batch_size,
    )
    payload = {
        "cache_format": "dex_v2_stage1_latent",
        "cache_version": 2,
        "role": "intent_pre_qformer",
        "split": split,
        "stage1_checkpoint": checkpoint_path,
        "storage_dtype": str(store_dtype).replace("torch.", ""),
        "metadata": {
            **meta,
            **_normalizer_metadata(data),
            "stage1_checkpoint_fingerprint": _stage1_checkpoint_fingerprint(
                checkpoint_path
            ),
        },
        **encoded,
    }
    _atomic_torch_save(payload, path)
    return {"role": "intent", "cache_path": str(path), "skipped": False, **meta}


def _save_intent_cache_batch(
    items: list[Mapping[str, Any]],
    *,
    model: torch.nn.Module,
    split: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    store_dtype: torch.dtype,
    checkpoint_path: str,
    encode_batch_size: int = 0,
    write_executor: ThreadPoolExecutor | None = None,
    profiler: _RuntimeProfiler | None = None,
) -> list[dict[str, Any] | Future]:
    if not items:
        return []
    with _profile_measure(profiler, "intent_collate", count=len(items)):
        batch = _collate_visual_action_batch(
            items,
            visual_key="vision",
            action_key="action",
            valid_mask_key="valid_mask",
            vision_attention_mask_key="vision_attention_mask",
            camera_valid_mask_key="camera_valid_mask",
        )
    with _profile_measure(profiler, "intent_encode", count=len(items)):
        encoded = _encode_visual_action_batch(
            model,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            visual_features=batch["visual_features"],
            action=batch["action"],
            valid_mask=batch["valid_mask"],
            vision_attention_mask=batch["vision_attention_mask"],
            camera_valid_mask=batch["camera_valid_mask"],
            store_dtype=store_dtype,
            encode_batch_size=encode_batch_size,
        )
    records: list[dict[str, Any] | Future] = []
    fused_validity = encoded.get("fused_token_validity")
    with _profile_measure(profiler, "intent_package_queue", count=len(items)):
        for index, item in enumerate(items):
            meta = dict(item["meta"])
            path = Path(item["path"])
            fused_tokens, item_validity = _trim_valid_token_tail(
                encoded["fused_tokens"][index],
                fused_validity[index] if fused_validity is not None else None,
            )
            payload = {
                "cache_format": "dex_v2_stage1_latent",
                "cache_version": 2,
                "role": "intent_pre_qformer",
                "split": split,
                "stage1_checkpoint": checkpoint_path,
                "storage_dtype": str(store_dtype).replace("torch.", ""),
                "metadata": {
                    **meta,
                    **_normalizer_metadata(item["data"]),
                    "stage1_checkpoint_fingerprint": _stage1_checkpoint_fingerprint(
                        checkpoint_path
                    ),
                },
                "fused_tokens": fused_tokens,
                "fused_token_validity": item_validity,
            }
            record = {"role": "intent", "cache_path": str(path), "skipped": False, **meta}
            records.append(
                _queue_or_save_payload(
                    payload,
                    path,
                    record,
                    write_executor=write_executor,
                )
            )
    return records


def _window_starts(dataset: Stage2CrossCombinationDataset, ep_idx: int, stride: int) -> list[int]:
    num_frames = int(dataset.episodes[int(ep_idx)]["num_frames"])
    # Keep both boundaries identical to the training dataset. In multirate
    # mode the lower boundary reserves enough 30 Hz target steps to provide a
    # complete 10 Hz Actor history; starting at zero and letting the loader
    # clamp would write a cache under the wrong filename/key.
    max_start = num_frames - int(dataset.pred_horizon)
    if max_start < 0:
        return [0]
    minimum_start_fn = getattr(dataset, "_minimum_actor_target_start", None)
    min_start = min(int(minimum_start_fn()) if callable(minimum_start_fn) else 0, max_start)
    stride = max(1, int(stride))
    return list(range(min_start, max_start + 1, stride))


def _window_cache_target(
    *,
    dataset: Stage2CrossCombinationDataset,
    ep_idx: int,
    start_idx: int,
    split: str,
    output_dir: Path,
    cache_layout: str,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    meta = _episode_meta(dataset, ep_idx)
    path = _cache_path(
        output_dir,
        cache_layout=cache_layout,
        split=split,
        role="window",
        ep_idx=ep_idx,
        meta=meta,
        start_idx=start_idx,
    )
    record = {"role": "window", "cache_path": str(path), "actor_start_idx": int(start_idx), **meta}
    return path, meta, record


def _save_window_cache(
    *,
    model: torch.nn.Module,
    dataset: Stage2CrossCombinationDataset,
    ep_idx: int,
    start_idx: int,
    split: str,
    output_dir: Path,
    cache_layout: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    store_dtype: torch.dtype,
    checkpoint_path: str,
    overwrite: bool,
    encode_batch_size: int = 0,
) -> dict[str, Any]:
    path, meta, record = _window_cache_target(
        dataset=dataset,
        ep_idx=ep_idx,
        start_idx=start_idx,
        split=split,
        output_dir=output_dir,
        cache_layout=cache_layout,
    )
    if path.exists() and not overwrite:
        return {"skipped": True, **record}

    data = dataset._load_actor_episode(ep_idx, start_idx=start_idx)
    actor_encoded = _encode_visual_action(
        model,
        device=device,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
        visual_features=data["vision"],
        action=data["proprio"],
        valid_mask=data["proprio_valid_mask"],
        vision_attention_mask=data.get("vision_attention_mask"),
        camera_valid_mask=data.get("camera_valid_mask"),
        store_dtype=store_dtype,
        encode_batch_size=encode_batch_size,
    )
    target_encoded = _encode_visual_action(
        model,
        device=device,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
        visual_features=data["target_vision"],
        action=data["action_gt"],
        valid_mask=data["action_gt_valid_mask"],
        vision_attention_mask=data.get("target_vision_attention_mask"),
        camera_valid_mask=data.get("camera_valid_mask"),
        store_dtype=store_dtype,
        encode_batch_size=encode_batch_size,
        target_encoder=True,
    )
    payload = {
        "cache_format": "dex_v2_stage1_latent",
        "cache_version": 2,
        "role": "actor_target_window_pre_qformer",
        "split": split,
        "stage1_checkpoint": checkpoint_path,
        "storage_dtype": str(store_dtype).replace("torch.", ""),
        "metadata": {
            **meta,
            **_normalizer_metadata(data),
            "stage1_checkpoint_fingerprint": _stage1_checkpoint_fingerprint(
                checkpoint_path
            ),
            "actor_start_idx": int(start_idx),
            "current_t": int(data.get("current_t", start_idx)),
            "proprio_t": int(data.get("proprio_t", data.get("current_t", start_idx))),
            "visual_start_t": int(data.get("visual_start_t", start_idx)),
            "visual_frame_t": int(data.get("visual_frame_t", start_idx)),
            "action_start_t": int(data.get("action_start_t", start_idx)),
            "action_end_t": int(data.get("action_end_t", start_idx + dataset.pred_horizon - 1)),
            "target_visual_start_t": int(data.get("target_visual_start_t", start_idx)),
            "target_visual_end_t": int(data.get("target_visual_end_t", start_idx)),
        },
        "actor_fused_tokens": actor_encoded["fused_tokens"],
        "actor_fused_token_validity": actor_encoded["fused_token_validity"],
        "target_fused_tokens": target_encoded["fused_tokens"],
        "target_fused_token_validity": target_encoded["fused_token_validity"],
        "current_proprio": _to_store_tensor(data["proprio"][-1:], store_dtype),
        "actor_proprio": _to_store_tensor(data["proprio"], store_dtype),
        "actor_valid_mask": _to_store_tensor(data["proprio_valid_mask"], store_dtype),
        "action_gt": _to_store_tensor(data["action_gt"], store_dtype),
        "action_gt_valid_mask": _to_store_tensor(data["action_gt_valid_mask"], store_dtype),
    }
    _atomic_torch_save(payload, path)
    return {"skipped": False, **record}


def _save_window_cache_batch(
    items: list[Mapping[str, Any]],
    *,
    model: torch.nn.Module,
    dataset: Stage2CrossCombinationDataset,
    split: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    store_dtype: torch.dtype,
    checkpoint_path: str,
    encode_batch_size: int = 0,
    write_executor: ThreadPoolExecutor | None = None,
    profiler: _RuntimeProfiler | None = None,
    online_actor_encoder: FrozenVJEPA2VideoEncoder | None = None,
    online_actor_pooler: VisualTokenPooler | None = None,
    actor_encoder_fingerprint: str = "",
    window_cache_version: int = 2,
    window_semantics_signature: str = "",
) -> list[dict[str, Any] | Future]:
    if not items:
        return []
    cache_actor_fused = bool(getattr(dataset, "cache_actor_fused_tokens", True))
    online_actor = cache_actor_fused and online_actor_encoder is not None
    actor_batch = None
    if cache_actor_fused:
        with _profile_measure(profiler, "window_actor_collate", count=len(items)):
            actor_batch = _collate_visual_action_batch(
                items,
                visual_key="actor_raw_vision" if online_actor else "vision",
                action_key="proprio",
                valid_mask_key="proprio_valid_mask",
                vision_attention_mask_key=(
                    "actor_raw_vision_attention_mask" if online_actor else "vision_attention_mask"
                ),
                camera_valid_mask_key=(
                    "actor_raw_camera_valid_mask" if online_actor else "camera_valid_mask"
                ),
            )
    with _profile_measure(profiler, "window_target_collate", count=len(items)):
        target_batch = _collate_visual_action_batch(
            items,
            visual_key="target_vision",
            action_key="action_gt",
            valid_mask_key="action_gt_valid_mask",
            vision_attention_mask_key="target_vision_attention_mask",
            camera_valid_mask_key="camera_valid_mask",
        )
    actor_encoded = None
    if cache_actor_fused:
        assert actor_batch is not None
        with _profile_measure(profiler, "window_actor_encode", count=len(items)):
            if online_actor:
                if online_actor_pooler is None:
                    raise RuntimeError("online actor encoder requires a VisualTokenPooler")
                actor_visual, actor_visual_mask, actor_camera_mask = _encode_online_actor_visual_batch(
                    actor_batch,
                    encoder=online_actor_encoder,
                    pooler=online_actor_pooler,
                    device=device,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                )
            else:
                actor_visual = actor_batch["visual_features"]
                actor_visual_mask = actor_batch["vision_attention_mask"]
                actor_camera_mask = actor_batch["camera_valid_mask"]
            actor_encoded = _encode_visual_action_batch(
                model,
                device=device,
                amp_dtype=amp_dtype,
                use_amp=use_amp,
                visual_features=actor_visual,
                action=actor_batch["action"],
                valid_mask=actor_batch["valid_mask"],
                vision_attention_mask=actor_visual_mask,
                camera_valid_mask=actor_camera_mask,
                store_dtype=store_dtype,
                encode_batch_size=encode_batch_size,
            )
    with _profile_measure(profiler, "window_target_encode", count=len(items)):
        target_encoded = _encode_visual_action_batch(
            model,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            visual_features=target_batch["visual_features"],
            action=target_batch["action"],
            valid_mask=target_batch["valid_mask"],
            vision_attention_mask=target_batch["vision_attention_mask"],
            camera_valid_mask=target_batch["camera_valid_mask"],
            store_dtype=store_dtype,
            encode_batch_size=encode_batch_size,
            target_encoder=True,
        )

    actor_validity = actor_encoded.get("fused_token_validity") if actor_encoded is not None else None
    target_validity = target_encoded.get("fused_token_validity")
    records: list[dict[str, Any] | Future] = []
    with _profile_measure(profiler, "window_package_queue", count=len(items)):
        for index, item in enumerate(items):
            data = item["data"]
            meta = dict(item["meta"])
            start_idx = int(item["start_idx"])
            path = Path(item["path"])
            if actor_encoded is None:
                actor_tokens = torch.empty(0, 0, dtype=store_dtype)
                actor_item_validity = torch.empty(0, dtype=torch.bool)
            else:
                actor_tokens, actor_item_validity = _trim_valid_token_tail(
                    actor_encoded["fused_tokens"][index],
                    actor_validity[index] if actor_validity is not None else None,
                )
            target_tokens, target_item_validity = _trim_valid_token_tail(
                target_encoded["fused_tokens"][index],
                target_validity[index] if target_validity is not None else None,
            )
            payload = {
                "cache_format": "dex_v2_stage1_latent",
                "cache_version": int(window_cache_version),
                "role": "actor_target_window_pre_qformer",
                "split": split,
                "stage1_checkpoint": checkpoint_path,
                "storage_dtype": str(store_dtype).replace("torch.", ""),
                "metadata": {
                    **meta,
                    **_normalizer_metadata(data),
                    "stage1_checkpoint_fingerprint": _stage1_checkpoint_fingerprint(
                        checkpoint_path
                    ),
                    "actor_start_idx": start_idx,
                    "current_t": int(data.get("current_t", start_idx)),
                    "proprio_t": int(data.get("proprio_t", data.get("current_t", start_idx))),
                    "visual_start_t": int(data.get("visual_start_t", start_idx)),
                    "visual_frame_t": int(data.get("visual_frame_t", start_idx)),
                    "action_start_t": int(data.get("action_start_t", start_idx)),
                    "action_end_t": int(data.get("action_end_t", start_idx + dataset.pred_horizon - 1)),
                    "target_visual_start_t": int(data.get("target_visual_start_t", start_idx)),
                    "target_visual_end_t": int(data.get("target_visual_end_t", start_idx)),
                    "window_semantics_signature": str(window_semantics_signature),
                    "actor_visual_source": (
                        "native_dp_observation"
                        if not cache_actor_fused
                        else ("online_vjepa_two_frames" if online_actor else "cached_vjepa")
                    ),
                    "actor_visual_no_future": bool(online_actor or not cache_actor_fused),
                    "actor_raw_source_frame_indices": [
                        int(value) for value in data.get("actor_raw_source_frame_indices", [])
                    ],
                    "actor_visual_encoder_fingerprint": str(actor_encoder_fingerprint),
                    "target_visual_selection": str(
                        getattr(dataset, "target_visual_selection", "action_frame_linspace")
                    ),
                    "target_visual_token_indices": [
                        int(value) for value in data.get("target_visual_token_indices", [])
                    ],
                    "target_visual_token_validity": [
                        bool(value) for value in data.get("target_visual_token_validity", [])
                    ],
                },
                "actor_fused_tokens": actor_tokens,
                "actor_fused_token_validity": actor_item_validity,
                "target_fused_tokens": target_tokens,
                "target_fused_token_validity": target_item_validity,
                "current_proprio": _to_store_tensor(data["proprio"][-1:], store_dtype),
                "actor_proprio": _to_store_tensor(data["proprio"], store_dtype),
                "actor_valid_mask": _to_store_tensor(data["proprio_valid_mask"], store_dtype),
                "action_gt": _to_store_tensor(data["action_gt"], store_dtype),
                "action_gt_valid_mask": _to_store_tensor(data["action_gt_valid_mask"], store_dtype),
            }
            record = {"skipped": False, **item["record"]}
            records.append(
                _queue_or_save_payload(
                    payload,
                    path,
                    record,
                    write_executor=write_executor,
                )
            )
    return records


def _write_manifest_record(handle, record: Mapping[str, Any]) -> None:
    handle.write(json.dumps(_jsonable(record), ensure_ascii=False, sort_keys=True) + "\n")


def _manifest_path_for_record(
    cache_dir: Path,
    *,
    cache_layout: str,
    split: str,
    record: Mapping[str, Any],
) -> Path:
    return stage1_latent_manifest_path(
        cache_dir,
        split=split,
        cache_layout=cache_layout,
        source_dataset_path=str(record["dataset_path"]),
    )


def _new_summary(split: str) -> dict[str, Any]:
    return {
        "split": split,
        "episodes": 0,
        "intent_saved": 0,
        "intent_skipped": 0,
        "windows_saved": 0,
        "windows_skipped": 0,
        "_episode_ids": set(),
    }


def _update_summary(summary: dict[str, Any], record: Mapping[str, Any]) -> None:
    summary["_episode_ids"].add(int(record["global_ep_idx"]))
    role = str(record.get("role", ""))
    if role == "intent":
        key = "intent_skipped" if record.get("skipped") else "intent_saved"
    elif role == "window":
        key = "windows_skipped" if record.get("skipped") else "windows_saved"
    else:
        return
    summary[key] += 1
    summary["episodes"] = len(summary["_episode_ids"])


def _summary_for_json(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in summary.items() if key != "_episode_ids"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="预计算 v2 Stage-2 使用的冻结 Stage-1 fused latent cache")
    parser.add_argument("--config", default="configs/train/v2_stage2_latent_policy.yaml", help="Stage-2 配置文件")
    parser.add_argument(
        "--output_dir",
        default=None,
        help=(
            "输出 cache 目录；默认读取 data.stage1_latent_cache.cache_dir，"
            "配置缺省时使用 stage1_latent_cache/v2_stage2"
        ),
    )
    parser.add_argument(
        "--cache_layout",
        default=None,
        choices=sorted(SUPPORTED_STAGE1_LATENT_CACHE_LAYOUTS),
        help=(
            "cache 布局：global=项目/绝对路径集中保存，dataset_root=每个数据集根目录保存，"
            "source_dataset=每个任务目录保存；默认读取 data.stage1_latent_cache.cache_layout"
        ),
    )
    parser.add_argument("--stage1_checkpoint", default=None, help="覆盖配置中的 Stage-1 checkpoint")
    parser.add_argument(
        "--trust_legacy_stage1_checkpoint_normalizer",
        action="store_true",
        help=(
            "允许加载缺少 action_normalizer metadata 的旧 Stage-1 checkpoint。"
            "仅在确认该 checkpoint 与当前 data.statistics_path 使用同一套 action normalizer 时使用"
        ),
    )
    parser.add_argument("--splits", nargs="+", default=["train"], choices=["train", "val"], help="要预计算的数据划分")
    parser.add_argument("--device", default="auto", help="auto/cuda/cpu")
    parser.add_argument("--store_dtype", default="bfloat16", help="保存 fused latent 的 dtype: bfloat16/float16/float32")
    parser.add_argument("--amp_dtype", default="bfloat16", help="预计算前向使用的 AMP dtype")
    parser.add_argument("--no_amp", action="store_true", help="关闭 AMP 前向")
    parser.add_argument("--batch_size", type=int, default=4, help="预计算前向 batch size，设为 1 可回退到逐条处理")
    parser.add_argument(
        "--encode_batch_size",
        type=int,
        default=8,
        help="真正送入模型的 microbatch size；0 表示不切分。raw video + 大 batch 时建议 4-16",
    )
    parser.add_argument("--intent_batch_size", type=int, default=0, help="intent 分支 batch size；0 表示使用 --batch_size")
    parser.add_argument("--window_batch_size", type=int, default=0, help="window 分支 batch size；0 表示使用 --batch_size")
    parser.add_argument("--no_sort_by_length", action="store_true", help="关闭 intent episode 按长度排序组 batch")
    parser.add_argument(
        "--roles",
        nargs="+",
        default=None,
        choices=["intent", "windows"],
        help="要生成的 Stage-1 latent role；默认读取 data.stage1_latent_cache.use_intent/use_windows",
    )
    parser.add_argument(
        "--window_stride",
        type=int,
        default=None,
        help="actor/target window 起点步长；默认使用 data.actor_stride，若为 0 则使用 pred_horizon",
    )
    parser.add_argument("--max_episodes", type=int, default=0, help="调试用：每个 split 最多处理多少 episode，0 表示不限制")
    parser.add_argument("--max_windows", type=int, default=0, help="调试用：每个 split 最多处理多少 window，0 表示不限制")
    parser.add_argument("--max_windows_per_episode", type=int, default=0, help="每个 episode 最多处理多少 window，0 表示不限制")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在 cache；默认跳过")
    parser.add_argument("--empty_cache_every", type=int, default=100, help="CUDA empty_cache 间隔，0 表示不调用")
    parser.add_argument("--loader_workers", type=int, default=1, help="后台加载/解码线程数；0 表示回退到同步加载")
    parser.add_argument(
        "--video_decode_threads",
        type=int,
        default=0,
        help="每个 VideoReader 的 CPU 解码线程数；0 表示读取 data.video_decode_threads",
    )
    parser.add_argument("--prefetch_batches", type=int, default=2, help="后台最多预取多少个 batch 的样本，越大越占主机内存")
    parser.add_argument("--writer_workers", type=int, default=2, help="异步 torch.save 写盘线程数；0 表示同步写盘")
    parser.add_argument("--max_pending_writes", type=int, default=0, help="最多排队多少个异步写盘任务；0 表示按 writer_workers 和 batch size 自动设置")
    parser.add_argument(
        "--profile_every",
        type=int,
        default=0,
        help="每处理多少条 intent/window 打印一次流水线耗时、吞吐、进程内存和 CUDA memory；0 表示关闭",
    )
    parser.add_argument(
        "--profile_cuda_sync",
        action="store_true",
        help="profile 时在每个计时段前后同步 CUDA，使 encode 计时更准确；会降低实际吞吐",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    validate_experiment_config(cfg)
    if cfg.get("experiment", {}).get("stage") != "stage2_latent_policy":
        raise ValueError("本脚本需要 v2 stage2_latent_policy 配置。")

    configured_stage1_cache = with_stage1_latent_cache_namespace(
        dict(dict(cfg.get("data", {})).get("stage1_latent_cache", {})),
        cfg,
        project_root=PROJECT_ROOT,
    )
    cache_cfg = normalize_stage1_latent_cache_config(
        {
            **configured_stage1_cache,
            **({"cache_dir": args.output_dir} if args.output_dir is not None else {}),
            **({"cache_layout": args.cache_layout} if args.cache_layout is not None else {}),
        },
        project_root=PROJECT_ROOT,
    )
    output_dir = cache_cfg["cache_dir"]
    cache_layout = str(cache_cfg["cache_layout"])
    checkpoint_path = _stage1_checkpoint_from_config(cfg, args.stage1_checkpoint)
    device = _device_from_arg(args.device)
    store_dtype = _dtype_from_arg(args.store_dtype)
    amp_dtype = _dtype_from_arg(args.amp_dtype)
    use_amp = (not args.no_amp) and device.type == "cuda"
    base_batch_size = _batch_size_from_args(args.batch_size, name="--batch_size")
    encode_batch_size = max(0, int(args.encode_batch_size))
    intent_batch_size = _batch_size_from_args(
        args.intent_batch_size or base_batch_size,
        name="--intent_batch_size",
    )
    window_batch_size = _batch_size_from_args(
        args.window_batch_size or base_batch_size,
        name="--window_batch_size",
    )
    loader_workers = max(0, int(args.loader_workers))
    video_decode_threads = (
        max(1, int(args.video_decode_threads))
        if int(args.video_decode_threads) > 0
        else None
    )
    prefetch_batches = max(1, int(args.prefetch_batches))
    writer_workers = max(0, int(args.writer_workers))
    max_pending_writes = int(args.max_pending_writes)
    if max_pending_writes <= 0:
        max_pending_writes = max(1, writer_workers) * max(intent_batch_size, window_batch_size) * 4

    data_cfg = dict(cfg.get("data", {}))
    if args.roles is None:
        stage1_cache_cfg = dict(data_cfg.get("stage1_latent_cache", {}))
        roles = []
        if bool(stage1_cache_cfg.get("use_intent", True)):
            roles.append("intent")
        if bool(stage1_cache_cfg.get("use_windows", True)):
            roles.append("windows")
        args.roles = roles or ["intent"]
    statistics_path = data_cfg.get("statistics_path")
    if not statistics_path:
        raise ValueError(
            "v2 Stage-2 latent 预计算必须显式设置 data.statistics_path，"
            "否则无法校验 Stage-1 checkpoint 与当前 action normalizer 是否一致。"
        )
    configured_action_normalizer_stats = load_action_normalizer_stats(statistics_path)
    require_action_normalizer_stats(
        configured_action_normalizer_stats,
        representation=resolve_action_normalizer_representation(data_cfg),
        stats_path=statistics_path,
    )
    required_schema = data_cfg.get("required_data_schema")

    model = build_model_from_config(cfg).to(device)
    _load_v2_stage1_checkpoint(
        checkpoint_path,
        model=model,
        device=device,
        action_normalizer_stats=configured_action_normalizer_stats,
        allow_missing_action_normalizer_metadata=args.trust_legacy_stage1_checkpoint_normalizer,
        required_data_schema=required_schema,
    )
    target_stage1_checkpoint = dict(dict(cfg.get("training", {})).get("stage2", {})).get(
        "target_stage1_checkpoint"
    )
    if target_stage1_checkpoint:
        _load_v2_stage1_checkpoint(
            target_stage1_checkpoint,
            model=model,
            device=device,
            action_normalizer_stats=configured_action_normalizer_stats,
            allow_missing_action_normalizer_metadata=args.trust_legacy_stage1_checkpoint_normalizer,
            required_data_schema=required_schema,
            target_only=True,
        )
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    actor_visual_precompute = str(data_cfg.get("actor_visual_precompute", "cached_vjepa")).lower()
    cache_actor_fused = (
        str(dict(cfg.get("experiment", {})).get("policy_variant", "latent_dit"))
        != "native_observation_latent_dit"
    )
    online_actor_encoder = None
    online_actor_pooler = None
    actor_encoder_fingerprint = ""
    if (
        cache_actor_fused
        and actor_visual_precompute == "online_vjepa_two_frames"
        and "windows" in args.roles
    ):
        online_actor_encoder, online_actor_pooler, actor_encoder_fingerprint = (
            _build_online_actor_visual_encoder(cfg, device)
        )
        print(
            "[stage1-latent-cache] Actor visual=online_vjepa_two_frames, "
            f"encoder_fingerprint={actor_encoder_fingerprint}"
        )

    window_cache_version = int(cache_cfg.get("required_window_cache_version", 2))
    window_semantics_signature = str(cache_cfg.get("window_semantics_signature", ""))
    if window_cache_version > 2 and not window_semantics_signature:
        raise ValueError(
            "Stage-1 window cache version > 2 requires "
            "data.stage1_latent_cache.window_semantics_signature"
        )

    common_cfg = dict(cfg.get("common", {}))
    configured_actor_stride = int(data_cfg.get("actor_stride", 0))
    default_window_stride = configured_actor_stride or int(common_cfg.get("pred_horizon", 50))
    window_stride = int(args.window_stride or default_window_stride)
    if configured_actor_stride <= 0 and "windows" in args.roles:
        print(
            "⚠️ 当前配置 data.actor_stride=0，在线 Stage-2 会随机采样 actor_start_idx；"
            f"本脚本将按 window_stride={window_stride} 生成确定性窗口。"
            "后续训练若要直接使用 cache，需要让训练采样策略与这些窗口对齐。"
        )

    print(f"[stage1-latent-cache] cache_layout={cache_layout}, output_dir={output_dir}")
    print(f"[stage1-latent-cache] device={device}, store_dtype={store_dtype}, amp={use_amp}({amp_dtype})")
    print(
        f"[stage1-latent-cache] roles={args.roles}, splits={args.splits}, "
        f"window_stride={window_stride}, intent_batch_size={intent_batch_size}, "
        f"window_batch_size={window_batch_size}, encode_batch_size={encode_batch_size}"
    )
    print(
        f"[stage1-latent-cache] pipeline loader_workers={loader_workers}, "
        f"video_decode_threads={video_decode_threads or data_cfg.get('video_decode_threads', 1)}, "
        f"prefetch_batches={prefetch_batches}, writer_workers={writer_workers}, "
        f"max_pending_writes={max_pending_writes}"
    )
    if args.profile_every > 0:
        print(
            f"[stage1-latent-cache] profile_every={args.profile_every}, "
            f"profile_cuda_sync={bool(args.profile_cuda_sync)}"
        )

    for split in args.splits:
        dataset = _build_stage2_dataset(
            cfg,
            split=split,
            shuffle=False,
            video_decode_threads=video_decode_threads,
        )
        episode_indices = list(range(len(dataset.episodes)))
        if args.max_episodes and args.max_episodes > 0:
            episode_indices = episode_indices[: args.max_episodes]

        total_summary = _new_summary(split)
        summaries: dict[Path, dict[str, Any]] = {}
        with ExitStack() as stack:
            manifest_handles: dict[Path, Any] = {}
            write_executor = (
                stack.enter_context(
                    ThreadPoolExecutor(
                        max_workers=writer_workers,
                        thread_name_prefix="stage1-latent-save",
                    )
                )
                if writer_workers > 0
                else None
            )
            pending_write_futures: list[Future] = []

            def write_record(record: Mapping[str, Any]) -> None:
                manifest_path = _manifest_path_for_record(
                    output_dir,
                    cache_layout=cache_layout,
                    split=split,
                    record=record,
                )
                if manifest_path not in manifest_handles:
                    manifest_path.parent.mkdir(parents=True, exist_ok=True)
                    manifest_handles[manifest_path] = stack.enter_context(
                        manifest_path.open("w", encoding="utf-8")
                    )
                    summaries[manifest_path] = _new_summary(split)
                _write_manifest_record(manifest_handles[manifest_path], record)
                _update_summary(summaries[manifest_path], record)
                _update_summary(total_summary, record)

            def queue_write_result(
                result: dict[str, Any] | Future,
                profiler: _RuntimeProfiler | None = None,
            ) -> None:
                if isinstance(result, Future):
                    with _profile_measure(profiler, "write_throttle"):
                        pending_write_futures.append(result)
                        _throttle_write_futures(
                            pending_write_futures,
                            write_record,
                            max_pending=max_pending_writes,
                        )
                else:
                    with _profile_measure(profiler, "write_sync"):
                        write_record(result)

            def drain_completed_writes(profiler: _RuntimeProfiler | None = None) -> None:
                with _profile_measure(profiler, "write_drain"):
                    _drain_write_futures(pending_write_futures, write_record, block=False)

            def finish_all_writes(profiler: _RuntimeProfiler | None = None) -> None:
                with _profile_measure(profiler, "write_finish"):
                    _drain_write_futures(pending_write_futures, write_record, block=True)

            if "intent" in args.roles:
                intent_profiler = _RuntimeProfiler(
                    every=args.profile_every,
                    device=device,
                    cuda_sync=args.profile_cuda_sync,
                )
                intent_indices = list(episode_indices)
                if not args.no_sort_by_length:
                    intent_indices.sort(key=lambda idx: int(dataset.episodes[int(idx)].get("num_frames", 0)))
                pending_intent: list[dict[str, Any]] = []
                seen_intent = 0
                intent_pbar = tqdm(total=len(intent_indices), desc=f"{split}: intent")
                try:
                    def iter_intent_specs() -> Iterable[dict[str, Any]]:
                        nonlocal seen_intent
                        for ep_idx in intent_indices:
                            path, meta = _intent_cache_target(
                                dataset=dataset,
                                ep_idx=ep_idx,
                                split=split,
                                output_dir=output_dir,
                                cache_layout=cache_layout,
                            )
                            if path.exists() and not args.overwrite:
                                write_record({"role": "intent", "cache_path": str(path), "skipped": True, **meta})
                                seen_intent += 1
                                intent_pbar.update(1)
                                if (
                                    args.empty_cache_every > 0
                                    and device.type == "cuda"
                                    and seen_intent % args.empty_cache_every == 0
                                ):
                                    torch.cuda.empty_cache()
                                continue
                            yield {
                                "ep_idx": int(ep_idx),
                                "path": path,
                                "meta": meta,
                            }

                    def load_intent_item(spec: Mapping[str, Any]) -> dict[str, Any]:
                        return {
                            **dict(spec),
                            "data": dataset._load_intent_episode(int(spec["ep_idx"])),
                        }

                    for item in _iter_profiled_items(
                        _iter_prefetched_items(
                            iter_intent_specs(),
                            load_intent_item,
                            max_workers=loader_workers,
                            max_prefetch_items=intent_batch_size * prefetch_batches,
                        ),
                        intent_profiler,
                        "intent_load_wait",
                    ):
                        pending_intent.append(item)
                        if len(pending_intent) < intent_batch_size:
                            continue
                        records = _save_intent_cache_batch(
                            pending_intent,
                            model=model,
                            split=split,
                            device=device,
                            amp_dtype=amp_dtype,
                            use_amp=use_amp,
                            store_dtype=store_dtype,
                            checkpoint_path=checkpoint_path,
                            encode_batch_size=encode_batch_size,
                            write_executor=write_executor,
                            profiler=intent_profiler,
                        )
                        pending_intent.clear()
                        for record in records:
                            queue_write_result(record, intent_profiler)
                            seen_intent += 1
                            intent_pbar.update(1)
                            if (
                                args.empty_cache_every > 0
                                and device.type == "cuda"
                                and seen_intent % args.empty_cache_every == 0
                            ):
                                torch.cuda.empty_cache()
                        intent_profiler.step(
                            len(records),
                            split=split,
                            role="intent",
                            pending_writes=len(pending_write_futures),
                        )
                        drain_completed_writes(intent_profiler)

                    if pending_intent:
                        records = _save_intent_cache_batch(
                            pending_intent,
                            model=model,
                            split=split,
                            device=device,
                            amp_dtype=amp_dtype,
                            use_amp=use_amp,
                            store_dtype=store_dtype,
                            checkpoint_path=checkpoint_path,
                            encode_batch_size=encode_batch_size,
                            write_executor=write_executor,
                            profiler=intent_profiler,
                        )
                        pending_intent.clear()
                        for record in records:
                            queue_write_result(record, intent_profiler)
                            seen_intent += 1
                            intent_pbar.update(1)
                            if (
                                args.empty_cache_every > 0
                                and device.type == "cuda"
                                and seen_intent % args.empty_cache_every == 0
                            ):
                                torch.cuda.empty_cache()
                        intent_profiler.step(
                            len(records),
                            split=split,
                            role="intent",
                            pending_writes=len(pending_write_futures),
                        )
                        drain_completed_writes(intent_profiler)
                    intent_profiler.report(
                        split=split,
                        role="intent",
                        pending_writes=len(pending_write_futures),
                        force=True,
                    )
                finally:
                    intent_pbar.close()

            if "windows" in args.roles:
                window_profiler = _RuntimeProfiler(
                    every=args.profile_every,
                    device=device,
                    cuda_sync=args.profile_cuda_sync,
                )
                total_windows = sum(
                    len(_window_starts(dataset, ep_idx, window_stride)[: args.max_windows_per_episode or None])
                    for ep_idx in episode_indices
                )
                if args.max_windows and args.max_windows > 0:
                    total_windows = min(total_windows, args.max_windows)
                processed_windows = 0
                pbar = tqdm(total=total_windows if total_windows > 0 else None, desc=f"{split}: windows")
                pending_windows: list[dict[str, Any]] = []
                try:
                    def iter_window_specs() -> Iterable[dict[str, Any]]:
                        nonlocal processed_windows
                        planned_windows = 0
                        for ep_idx in episode_indices:
                            starts = _window_starts(dataset, ep_idx, window_stride)
                            if args.max_windows_per_episode and args.max_windows_per_episode > 0:
                                starts = starts[: args.max_windows_per_episode]
                            for start_idx in starts:
                                if args.max_windows and args.max_windows > 0 and planned_windows >= args.max_windows:
                                    return
                                path, meta, record = _window_cache_target(
                                    dataset=dataset,
                                    ep_idx=ep_idx,
                                    start_idx=start_idx,
                                    split=split,
                                    output_dir=output_dir,
                                    cache_layout=cache_layout,
                                )
                                planned_windows += 1
                                if (
                                    not args.overwrite
                                    and _window_cache_is_current(
                                        path,
                                        cache_version=window_cache_version,
                                        semantics_signature=window_semantics_signature,
                                    )
                                ):
                                    write_record({"skipped": True, **record})
                                    processed_windows += 1
                                    pbar.update(1)
                                    if (
                                        args.empty_cache_every > 0
                                        and device.type == "cuda"
                                        and processed_windows % args.empty_cache_every == 0
                                    ):
                                        torch.cuda.empty_cache()
                                    continue
                                yield {
                                    "ep_idx": int(ep_idx),
                                    "start_idx": int(start_idx),
                                    "path": path,
                                    "meta": meta,
                                    "record": record,
                                }

                    def load_window_item(spec: Mapping[str, Any]) -> dict[str, Any]:
                        ep_idx = int(spec["ep_idx"])
                        start_idx = int(spec["start_idx"])
                        return {
                            **dict(spec),
                            "data": dataset._load_actor_episode(ep_idx, start_idx=start_idx),
                        }

                    for item in _iter_profiled_items(
                        _iter_prefetched_items(
                            iter_window_specs(),
                            load_window_item,
                            max_workers=loader_workers,
                            max_prefetch_items=window_batch_size * prefetch_batches,
                        ),
                        window_profiler,
                        "window_load_wait",
                    ):
                        pending_windows.append(item)
                        if len(pending_windows) < window_batch_size:
                            continue
                        records = _save_window_cache_batch(
                            pending_windows,
                            model=model,
                            dataset=dataset,
                            split=split,
                            device=device,
                            amp_dtype=amp_dtype,
                            use_amp=use_amp,
                            store_dtype=store_dtype,
                            checkpoint_path=checkpoint_path,
                            encode_batch_size=encode_batch_size,
                            write_executor=write_executor,
                            profiler=window_profiler,
                            online_actor_encoder=online_actor_encoder,
                            online_actor_pooler=online_actor_pooler,
                            actor_encoder_fingerprint=actor_encoder_fingerprint,
                            window_cache_version=window_cache_version,
                            window_semantics_signature=window_semantics_signature,
                        )
                        pending_windows.clear()
                        for saved_record in records:
                            queue_write_result(saved_record, window_profiler)
                            processed_windows += 1
                            pbar.update(1)
                            if (
                                args.empty_cache_every > 0
                                and device.type == "cuda"
                                and processed_windows % args.empty_cache_every == 0
                            ):
                                torch.cuda.empty_cache()
                        window_profiler.step(
                            len(records),
                            split=split,
                            role="windows",
                            pending_writes=len(pending_write_futures),
                        )
                        drain_completed_writes(window_profiler)
                    if pending_windows:
                        records = _save_window_cache_batch(
                            pending_windows,
                            model=model,
                            dataset=dataset,
                            split=split,
                            device=device,
                            amp_dtype=amp_dtype,
                            use_amp=use_amp,
                            store_dtype=store_dtype,
                            checkpoint_path=checkpoint_path,
                            encode_batch_size=encode_batch_size,
                            write_executor=write_executor,
                            profiler=window_profiler,
                            online_actor_encoder=online_actor_encoder,
                            online_actor_pooler=online_actor_pooler,
                            actor_encoder_fingerprint=actor_encoder_fingerprint,
                            window_cache_version=window_cache_version,
                            window_semantics_signature=window_semantics_signature,
                        )
                        pending_windows.clear()
                        for saved_record in records:
                            queue_write_result(saved_record, window_profiler)
                            processed_windows += 1
                            pbar.update(1)
                            if (
                                args.empty_cache_every > 0
                                and device.type == "cuda"
                                and processed_windows % args.empty_cache_every == 0
                            ):
                                torch.cuda.empty_cache()
                        window_profiler.step(
                            len(records),
                            split=split,
                            role="windows",
                            pending_writes=len(pending_write_futures),
                        )
                        drain_completed_writes(window_profiler)
                    window_profiler.report(
                        split=split,
                        role="windows",
                        pending_writes=len(pending_write_futures),
                        force=True,
                    )
                finally:
                    pbar.close()

            finish_all_writes()
            for manifest_path, summary in summaries.items():
                summary_path = manifest_path.parent / "summary.json"
                summary_path.write_text(
                    json.dumps(_jsonable(_summary_for_json(summary)), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )

        print(f"[stage1-latent-cache] {split} 完成: {_summary_for_json(total_summary)}")
        for manifest_path in sorted(summaries):
            print(f"[stage1-latent-cache] manifest={manifest_path}")
        if not summaries:
            print(f"[stage1-latent-cache] {split} 没有写入任何 manifest。")


if __name__ == "__main__":
    main()
