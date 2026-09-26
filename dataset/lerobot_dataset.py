"""
LeRobot格式数据集加载器

支持加载LeRobot格式的人手演示数据，用于Stage-1 MAE训练
数据格式：parquet文件 + 视频文件
"""

import os
import random
import threading
import bisect
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
import json
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import pandas as pd
import cv2
from decord import VideoReader, cpu

# 导入数据增强模块
from dataset.converter.augmentation import DataAugmentation
from dataset.action_preprocessing import (
    fit_absolute_quantile_action_normalizer,
    load_action_normalizer_stats,
    make_processed_action_sample,
    require_action_normalizer_stats,
    resolve_action_normalizer_representation,
    validate_action_normalizer_stats,
)
from dataset.temporal_sampling import (
    build_causal_visual_context_indices,
    build_temporal_sampling_plan,
    estimate_temporal_sample_lengths,
    normalize_temporal_sampling_config,
    resolve_source_fps,
)
from dataset.vjepa_feature_cache import (
    build_vjepa_feature_metadata,
    normalize_visual_feature_cache_config,
    validate_vjepa_feature_metadata,
    vjepa_feature_cache_path,
)
from dataset.global_episode_index import MMapEpisodeSequence

# ─────────────────────────────────────────────────────────────────────────────
# 进程本地 parquet 文件缓存
# ─────────────────────────────────────────────────────────────────────────────
# 问题根源：LeRobotDataset.__getitem__ 每次调用都执行 pd.read_parquet()，
# 即使多个 episode 共享同一个 parquet 文件，也会重复从磁盘读取整个文件。
#
# 解决方案：进程本地字典缓存，同一进程内对同一文件只读一次。
# 与 DataLoader 多进程（fork）兼容：每个 worker 进程持有独立的缓存实例，
# 互不干扰，也不会引发多进程共享写竞争。
#
# 重要：已添加大小限制 _PARQUET_CACHE_MAX_SIZE，防止无限增长导致 OOM。
# ─────────────────────────────────────────────────────────────────────────────
_PROCESS_PARQUET_CACHE: "OrderedDict[str, pd.DataFrame]" = OrderedDict()
_PARQUET_CACHE_MAX_SIZE: int = 20  # 每进程最多缓存 20 个 parquet 文件（约 800MB-1.6GB/worker）
_PARQUET_CACHE_LOCK = threading.Lock()
_PARQUET_LOAD_LOCKS: Dict[str, threading.Lock] = {}
_PARQUET_EPISODE_RANGES: Dict[str, Dict[int, tuple[int, int]]] = {}


# ─────────────────────────────────────────────────────────────────────────────
# 进程本地视频帧缓存
# ─────────────────────────────────────────────────────────────────────────────
# 问题根源：LeRobotDataset.__getitem__ 每次调用都用 decord.VideoReader 打开视频
# 文件并逐帧解码，即使同一 episode 被反复访问（Stage-2 交叉组合），也会重复磁盘 IO。
#
# 解决方案：进程本地字典缓存已解码+resize 后的稀疏帧（uint8 numpy 数组）。
# key: str(video_file)  → 每个 episode 对应唯一的视频文件路径
# value: np.ndarray [T_sparse, H, W, 3] uint8（resize 到 image_size 之后）
#
# 特性：
# - 与 DataLoader 多进程兼容：每个 worker 进程持有独立缓存，互不干扰
# - Stage-2 同一 episode 反复作为 intent/actor 访问时命中率极高
# - 支持通过 _VIDEO_CACHE_MAX_SIZE 控制每进程最大缓存条目数，防止 OOM
# - 数据增强（augment=True）时跳过缓存，保证随机性
# ─────────────────────────────────────────────────────────────────────────────
_PROCESS_VIDEO_FRAME_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_VIDEO_CACHE_MAX_SIZE: int = 200  # 每进程最多缓存200个episode的视频帧（约300MB/worker）


class _LazyTemporalWindowIndex(Sequence):
    """Index fixed-stride windows without materializing one dict per window."""

    def __init__(self, episodes: Sequence[Mapping[str, Any]], *, window_frames: int, stride: int) -> None:
        self.episodes: Sequence[Mapping[str, Any]]
        self.episode_positions: np.ndarray
        self.window_frames = int(window_frames)
        self.stride = int(stride)
        if hasattr(episodes, "num_frames_array"):
            frame_counts = np.asarray(episodes.num_frames_array, dtype=np.int64)
        else:
            frame_counts = np.fromiter(
                (int(episode.get("num_frames", 0)) for episode in episodes),
                dtype=np.int64,
                count=len(episodes),
            )
        self.episode_positions = np.flatnonzero(frame_counts >= self.window_frames)
        self.episodes = episodes
        counts = 1 + (
            frame_counts[self.episode_positions] - self.window_frames
        ) // self.stride
        self.cumulative_sizes = np.cumsum(counts, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.cumulative_sizes[-1]) if self.cumulative_sizes.size else 0

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        position = int(index)
        if position < 0:
            position += len(self)
        if position < 0 or position >= len(self):
            raise IndexError(position)
        episode_position = int(np.searchsorted(self.cumulative_sizes, position, side="right"))
        previous = 0 if episode_position == 0 else self.cumulative_sizes[episode_position - 1]
        window_start = (position - previous) * self.stride
        sample = dict(self.episodes[int(self.episode_positions[episode_position])])
        sample["window_start"] = int(window_start)
        sample["window_end"] = int(window_start + self.window_frames)
        return sample


class _ApprovedTemporalWindowIndex(Sequence):
    """Index fixed-stride windows inside explicitly approved frame intervals."""

    def __init__(
        self,
        episodes: Sequence[Mapping[str, Any]],
        runs: Sequence[tuple[int, int, int]],
        *,
        window_frames: int,
        stride: int,
    ) -> None:
        self.episodes = episodes
        self.runs = np.asarray(runs, dtype=np.int64).reshape(-1, 3)
        self.window_frames = int(window_frames)
        self.stride = int(stride)
        if self.runs.size:
            counts = 1 + (
                self.runs[:, 2] - self.runs[:, 1] - self.window_frames
            ) // self.stride
            if np.any(counts <= 0):
                raise ValueError("approved temporal run is shorter than one window")
            self.cumulative_sizes = np.cumsum(counts, dtype=np.int64)
        else:
            self.cumulative_sizes = np.empty(0, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.cumulative_sizes[-1]) if self.cumulative_sizes.size else 0

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        position = int(index)
        if position < 0:
            position += len(self)
        if position < 0 or position >= len(self):
            raise IndexError(position)
        run_position = int(np.searchsorted(self.cumulative_sizes, position, side="right"))
        previous = 0 if run_position == 0 else self.cumulative_sizes[run_position - 1]
        episode_position, run_start, _ = self.runs[run_position]
        window_start = int(run_start + (position - previous) * self.stride)
        sample = dict(self.episodes[int(episode_position)])
        sample["window_start"] = window_start
        sample["window_end"] = window_start + self.window_frames
        return sample

# Decord's FFmpeg-backed VideoReader is not safe to construct/use concurrently
# from several Python threads in one process.  Stage-1 latent precomputation
# deliberately uses a ThreadPoolExecutor and often requests many overlapping
# windows from the same MP4.  Without serialization, libavcodec can abort the
# whole process (rather than raise a catchable Python exception) in
# libavcodec/bitstream.c.  Keep the critical section around the complete reader
# lifetime: opening alone is insufficient because get_batch performs decoding.
_DECORD_DECODE_LOCK = threading.Lock()


def resolve_episode_video_source(
    dataset_path: str | Path,
    episode: Mapping[str, Any],
    camera_name: str,
) -> tuple[Path, int, int | None]:
    """Resolve a logical episode to its physical MP4 frame interval."""
    dataset_path = Path(dataset_path)
    camera_name = str(camera_name)
    explicit_video = episode.get("video_file") if camera_name == "first_person" else None
    explicit_path = Path(str(explicit_video)).expanduser() if explicit_video else None
    has_virtual_interval = (
        int(episode.get("video_start_frame", 0) or 0) != 0
        or episode.get("video_end_frame") is not None
    )
    if explicit_path is not None and (explicit_path.is_absolute() or has_virtual_interval):
        video_path = explicit_path
        if not video_path.is_absolute():
            video_path = dataset_path / video_path
        start_frame = int(episode.get("video_start_frame", 0) or 0)
        end_value = episode.get("video_end_frame")
        end_frame = int(end_value) if end_value is not None else None
        if start_frame < 0 or (end_frame is not None and end_frame < start_frame):
            raise ValueError(
                f"invalid virtual video interval [{start_frame}, {end_frame}) "
                f"for episode {episode.get('episode_index')}"
            )
        return video_path, start_frame, end_frame

    return (
        dataset_path
        / "videos"
        / "chunk-000"
        / f"observation.images.{camera_name}"
        / f"file-{int(episode['episode_index']):06d}.mp4",
        0,
        None,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Episode 级完整数据缓存（Stage-2 优化）
# ─────────────────────────────────────────────────────────────────────────────
# 问题根源：LeRobotDataset.__getitem__ 每次调用都重复执行以下操作：
#   1. DataFrame 过滤（即使 parquet 文件已缓存，过滤仍需扫描整个文件）
#   2. 视频解码（即使视频帧已缓存，仍需从缓存取+转换）
#   3. Z-score 归一化（每次重新计算）
#   4. numpy → tensor 转换（每次重新执行）
#
# Stage-2 交叉组合中，同一 episode 会被反复访问（作为 intent 和 actor），
# 上述重复操作是 GPU 利用率抖动的主要瓶颈。
#
# 解决方案：缓存 __getitem__ 的完整返回结果（torch tensor），
# 后续访问直接返回缓存，跳过所有 CPU 处理步骤。
#
# 优势：
#   - 完全消除重复的 parquet 过滤、视频解码、归一化开销
#   - 缓存的是最终 tensor，零额外处理
#   - 与 DataLoader 多进程兼容：每个 worker 独立缓存
#
# 注意：
#   - 数据增强（augment=True）时跳过缓存，保证随机性
#   - Stage-2 中 LeRobotDataset 以 augment=False 创建，
#     增强由 Stage2CrossCombinationDataset 单独处理，因此缓存始终生效
# ─────────────────────────────────────────────────────────────────────────────
_PROCESS_EPISODE_CACHE: "OrderedDict[str, Dict]" = OrderedDict()
_EPISODE_CACHE_MAX_SIZE: int = 500  # 每进程最多缓存500个episode的完整数据


def set_episode_cache_size(size: int):
    """设置 episode 级缓存大小上限。

    Args:
        size: 每进程最大缓存的 episode 数量
    """
    global _EPISODE_CACHE_MAX_SIZE
    _EPISODE_CACHE_MAX_SIZE = size


def set_video_cache_size(size: int):
    """设置视频帧缓存大小上限。

    Args:
        size: 每进程最大缓存的视频 episode 数量
    """
    global _VIDEO_CACHE_MAX_SIZE
    _VIDEO_CACHE_MAX_SIZE = int(size)


def _get_lru(cache: OrderedDict, key: str):
    if key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]


def _put_lru(cache: OrderedDict, key: str, value, max_size: int) -> None:
    if max_size <= 0:
        return
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)


def _read_parquet_cached(path: str) -> "pd.DataFrame":
    """读取 parquet 文件，优先从进程本地缓存返回（同进程内不重复读磁盘）。

    使用 LRU 淘汰策略；Stage-2 随机交叉组合会持续访问新 episode，
    如果“缓存满后不再写入”，命中率会很快跌到接近 0。
    """
    if _PARQUET_CACHE_MAX_SIZE <= 0:
        return pd.read_parquet(path)
    cache_key = str(path)
    with _PARQUET_CACHE_LOCK:
        if cache_key in _PROCESS_PARQUET_CACHE:
            _PROCESS_PARQUET_CACHE.move_to_end(cache_key)
            return _PROCESS_PARQUET_CACHE[cache_key]
        load_lock = _PARQUET_LOAD_LOCKS.setdefault(cache_key, threading.Lock())

    # Only the first thread reads a shard. Peers wait and then reuse it.
    with load_lock:
        with _PARQUET_CACHE_LOCK:
            if cache_key in _PROCESS_PARQUET_CACHE:
                _PROCESS_PARQUET_CACHE.move_to_end(cache_key)
                return _PROCESS_PARQUET_CACHE[cache_key]
        df = pd.read_parquet(path)
        with _PARQUET_CACHE_LOCK:
            _PROCESS_PARQUET_CACHE[cache_key] = df
            _PROCESS_PARQUET_CACHE.move_to_end(cache_key)
            while len(_PROCESS_PARQUET_CACHE) > _PARQUET_CACHE_MAX_SIZE:
                _PROCESS_PARQUET_CACHE.popitem(last=False)
        return df


def _read_parquet_episode(path: str, episode_index: int) -> "pd.DataFrame":
    """Read only one episode from a LeRobot parquet shard.

    Converted datasets store one episode per parquet row group and write
    ``episode_index`` min/max statistics.  Passing a predicate therefore lets
    PyArrow skip every unrelated row group instead of materialising a
    100--500 MiB shard in each DataLoader worker.  Keep this separate from the
    whole-file LRU: the completed sample is already covered by the episode
    result cache, so retaining another DataFrame copy only increases RSS.
    """
    return pd.read_parquet(
        path,
        filters=[("episode_index", "==", int(episode_index))],
    )


def _build_parquet_episode_ranges(path: str, df: "pd.DataFrame") -> Dict[int, tuple[int, int]]:
    """Build O(1) contiguous row slices for a full cached LeRobot shard."""
    cache_key = str(path)
    cached = _PARQUET_EPISODE_RANGES.get(cache_key)
    if cached is not None:
        return cached
    episode_ids = df["episode_index"].to_numpy(dtype=np.int64, copy=False)
    if episode_ids.size == 0:
        ranges: Dict[int, tuple[int, int]] = {}
    else:
        boundaries = np.flatnonzero(episode_ids[1:] != episode_ids[:-1]) + 1
        starts = np.concatenate((np.asarray([0]), boundaries))
        ends = np.concatenate((boundaries, np.asarray([episode_ids.size])))
        ranges = {
            int(episode_ids[start]): (int(start), int(end))
            for start, end in zip(starts, ends)
        }
    _PARQUET_EPISODE_RANGES[cache_key] = ranges
    return ranges


def _read_cached_parquet_episode(path: str, episode_index: int) -> "pd.DataFrame":
    """Slice one episode from an inherited full-shard cache without scanning."""
    df = _read_parquet_cached(path)
    ranges = _build_parquet_episode_ranges(path, df)
    row_range = ranges.get(int(episode_index))
    if row_range is None:
        return df.iloc[0:0]
    start, end = row_range
    return df.iloc[start:end]


def preload_parquet_shards(paths: List[str]) -> tuple[int, int]:
    """Load shards once in the parent so fork workers share them by COW."""
    unique_paths = sorted({str(Path(path).resolve()) for path in paths})
    global _PARQUET_CACHE_MAX_SIZE
    _PARQUET_CACHE_MAX_SIZE = max(_PARQUET_CACHE_MAX_SIZE, len(unique_paths))
    total_rows = 0
    for path in unique_paths:
        df = _read_parquet_cached(path)
        _build_parquet_episode_ranges(path, df)
        total_rows += len(df)
    return len(unique_paths), total_rows


def set_parquet_cache_size(size: int):
    """设置 parquet 缓存大小上限。
    
    Args:
        size: 每进程最大缓存的 parquet 文件数量
    """
    global _PARQUET_CACHE_MAX_SIZE
    _PARQUET_CACHE_MAX_SIZE = size


def _infer_bimanual_valid_mask(
    action_data: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """根据动作张量恢复/修正双手逐 DoF valid_mask。

    兼容旧版 processed_data：
    - 某些转换器没有写 valid_mask，BaseConverter 会退化成全 1
    - 但无效手通常整块 162 维全为 0，可据此恢复缺失手掩码
    """
    action_data = np.asarray(action_data, dtype=np.float32)
    if action_data.ndim != 2:
        raise ValueError(f"Expected action_data shape [T, D], got {action_data.shape}")

    if action_data.shape[1] == 162:
        action_data = np.concatenate([action_data, np.zeros_like(action_data)], axis=-1)
    elif action_data.shape[1] != 324:
        raise ValueError(f"Expected action_data last dim 162/324, got {action_data.shape}")

    left_active = np.any(np.abs(action_data[:, :162]) > eps, axis=1, keepdims=True)
    right_active = np.any(np.abs(action_data[:, 162:]) > eps, axis=1, keepdims=True)
    inferred = np.concatenate([
        np.repeat(left_active.astype(np.float32), 162, axis=1),
        np.repeat(right_active.astype(np.float32), 162, axis=1),
    ], axis=1)

    if valid_mask is None:
        return inferred

    valid_mask = np.asarray(valid_mask, dtype=np.float32)
    if valid_mask.shape == (action_data.shape[0], 162):
        valid_mask = np.concatenate([valid_mask, np.zeros_like(valid_mask)], axis=-1)
    if valid_mask.shape != inferred.shape:
        return inferred

    corrected = valid_mask.copy()
    left_all_one = np.all(valid_mask[:, :162] > 0.5)
    right_all_one = np.all(valid_mask[:, 162:] > 0.5)

    if left_all_one:
        corrected[:, :162] = inferred[:, :162]
    else:
        corrected[:, :162] *= inferred[:, :162]

    if right_all_one:
        corrected[:, 162:] = inferred[:, 162:]
    else:
        corrected[:, 162:] *= inferred[:, 162:]

    return corrected.astype(np.float32)


def get_dinov3_transform(image_size=224):
    """获取DINOv3标准图像变换（仅几何变换，不转换类型）
    
    处理流程：
    1. 最短边等比缩放到 image_size (默认224)
    2. 中心裁剪到 image_size x image_size
    
    注意：不再进行 ToTensor 和 Normalize，保持 uint8 格式以节省内存。
    归一化延迟到 GPU 侧完成。
    """
    return transforms.Compose([
        transforms.Resize(image_size),  # 最短边缩放到 image_size，保持长宽比
        transforms.CenterCrop(image_size),  # 中心裁剪到 image_size x image_size
    ])


def resize_images_batch_vectorized(images_np: List[np.ndarray], target_size: int) -> np.ndarray:
    """向量化批量图像缩放与中心裁剪（使用 PyTorch interpolate 替代 PIL 循环）
    
    Args:
        images_np: 图像列表，每个形状为 [H, W, 3] uint8
        target_size: 目标尺寸
    
    Returns:
        [T, H, W, 3] uint8 numpy array
    """
    import torch.nn.functional as F
    
    if len(images_np) == 0:
        return np.zeros((0, target_size, target_size, 3), dtype=np.uint8)
    
    # Stack 成 [T, H, W, 3] 然后转置为 [T, 3, H, W]
    stacked = np.stack(images_np, axis=0)  # [T, H, W, 3]
    tensor = torch.from_numpy(stacked).permute(0, 3, 1, 2).float()  # [T, 3, H, W]
    
    _, _, h, w = tensor.shape
    
    # 保持长宽比缩放（短边到 target_size）
    if h < w:
        new_h = target_size
        new_w = int(w * target_size / h)
    else:
        new_w = target_size
        new_h = int(h * target_size / w)
    
    # 向量化 resize
    resized = F.interpolate(tensor, size=(new_h, new_w), mode='bilinear', align_corners=False)
    
    # Center crop
    top = (new_h - target_size) // 2
    left = (new_w - target_size) // 2
    cropped = resized[:, :, top:top + target_size, left:left + target_size]
    
    # 转回 [T, H, W, 3] uint8 格式
    result = cropped.permute(0, 2, 3, 1).byte().numpy()
    return result


class LeRobotDataset(Dataset):
    """LeRobot格式数据集
    
    数据格式：
    - parquet文件: 包含observation.state (MANO-D162或324), action, valid_mask等
    - 视频文件: 第一人称视角图像
    
    默认一个 episode 为一个样本；temporal_sampling.enumerate_windows=true
    时，一个样本对应一个显式的固定长度滑窗。
    
    Args:
        dataset_path: 数据集根目录路径
        n_obs_steps: 旧版观测窗口长度（仅用于未显式设置 min_episode_frames 的 Stage-2/3）
        sparse_sample_rate: 视觉稀疏采样率；0 或 1 表示不稀疏采样，逐帧输入
        image_size: 图像尺寸
        split: 'train' 或 'val'
        val_ratio: 验证集比例
        augment: 是否数据增强
        stage: 训练阶段 ('stage1', 'stage2', 'stage3')
        video_decode_threads: decord 每个 VideoReader 使用的 CPU 解码线程数
    """
    
    def __init__(
        self,
        dataset_path: str,
        n_obs_steps: int = 64,
        min_episode_frames: Optional[int] = None,
        sparse_sample_rate: int = 30,
        image_size: int = 224,
        split: str = 'train',
        val_ratio: float = 0.1,
        augment: bool = False,
        augmentation_config: Optional[Dict] = None,  # 新增：数据增强配置
        stage: str = 'stage1',  # 新增参数
        verbose: bool = True,  # 控制日志输出
        require_preprocess_stats: bool = True,  # 是否自动准备 action normalizer
        preprocess_stats: Optional[Dict[str, np.ndarray]] = None,  # 外部传入的统计量（Stage-2使用）
        statistics_path: Optional[str] = None,  # 显式 action normalizer JSON 路径
        state_preprocess_stats: Optional[Dict[str, np.ndarray]] = None,
        state_statistics_path: Optional[str] = None,
        action_normalizer_representation: str = "absolute_d324",
        auto_fit_normalizer: bool = True,  # 未提供统计文件时是否从当前 split 自动拟合
        normalizer_max_samples: int = 200_000,
        disable_episode_split: bool = False,  # 是否禁用当前任务目录内部的 train/val episode 划分
        video_decode_threads: int = 1,
        max_episode_frames: int = 0,
        max_episode_duration_seconds: float = 0.0,
        include_max_episode_duration: bool = True,
        random_crop_long_episodes: bool = False,
        temporal_sampling: Optional[Dict] = None,
        camera_names: Optional[List[str]] = None,
        visual_feature_cache: Optional[Dict] = None,
        required_data_schema: Optional[str] = None,
        max_episodes: int = 0,
        episode_limit_mode: str = "first",
        episode_limit_seed: int = 42,
        source_kind_filter: Optional[List[str]] = None,
        require_explicit_action: bool = False,
        load_visual: bool = True,
        lazy_temporal_windows: bool = False,
        episode_index: Optional[Sequence[Mapping[str, Any]]] = None,
    ):
        super().__init__()
        self.dataset_path = Path(dataset_path)
        self.n_obs_steps = n_obs_steps
        self.min_episode_frames = (
            max(1, int(min_episode_frames))
            if min_episode_frames is not None
            else max(1, int(n_obs_steps))
        )
        self.sparse_sample_rate = int(sparse_sample_rate)
        if self.sparse_sample_rate < 0:
            raise ValueError("sparse_sample_rate must be >= 0; use 0 to disable sparse sampling")
        self._sample_step = max(self.sparse_sample_rate, 1)
        self.image_size = image_size
        self.split = split
        self.val_ratio = val_ratio
        self.augment = augment
        self.augmentation_config = augmentation_config or {}
        self.stage = stage
        self.verbose = verbose
        self.require_preprocess_stats = require_preprocess_stats
        self.statistics_path = statistics_path
        self.state_statistics_path = state_statistics_path
        self.action_normalizer_representation = resolve_action_normalizer_representation(
            action_normalizer_representation
        )
        self.auto_fit_normalizer = auto_fit_normalizer
        self.normalizer_max_samples = int(normalizer_max_samples)
        self.disable_episode_split = disable_episode_split
        self.video_decode_threads = max(1, int(video_decode_threads))
        self.max_episode_frames = max(0, int(max_episode_frames or 0))
        self.max_episode_duration_seconds = max(
            0.0, float(max_episode_duration_seconds or 0.0)
        )
        self.include_max_episode_duration = bool(include_max_episode_duration)
        self.random_crop_long_episodes = bool(random_crop_long_episodes)
        self.temporal_sampling = normalize_temporal_sampling_config(temporal_sampling)
        self._requested_camera_names = list(camera_names) if camera_names is not None else None
        self.visual_feature_cache = normalize_visual_feature_cache_config(visual_feature_cache)
        self.required_data_schema = str(required_data_schema) if required_data_schema else None
        self.max_episodes = max(0, int(max_episodes or 0))
        self.episode_limit_mode = str(episode_limit_mode).strip().lower()
        self.episode_limit_seed = int(episode_limit_seed)
        self.source_kind_filter = self._normalize_source_kind_filter(source_kind_filter)
        self.require_explicit_action = bool(require_explicit_action)
        self.load_visual = bool(load_visual)
        self.lazy_temporal_windows = bool(lazy_temporal_windows)
        self._provided_episode_index = episode_index
        if self.episode_limit_mode not in {"first", "shortest", "random"}:
            raise ValueError(
                "episode_limit_mode must be one of ['first', 'random', 'shortest'], "
                f"got {episode_limit_mode!r}"
            )
        if self.visual_feature_cache["enabled"] and self.augment:
            raise ValueError("启用 data.visual_feature_cache 时不能同时启用图像增强 augment")
        
        # 初始化数据增强器
        self.augmentor = DataAugmentation() if augment else None
        
        # 图像变换
        self.transform = get_dinov3_transform(image_size)
        
        # 加载元数据
        self.meta_info = self._load_meta_info()
        if self.required_data_schema:
            actual_schema = self.meta_info.get("data_schema")
            if actual_schema != self.required_data_schema:
                raise ValueError(
                    f"数据 schema 不兼容: {self.dataset_path} 声明 {actual_schema!r}，"
                    f"当前配置要求 {self.required_data_schema!r}。请转换到新目录并重建缓存。"
                )
        if self.meta_info.get("data_schema") == "d324_state_action_camera_v4":
            actual_representation = self.meta_info.get("representation")
            if actual_representation != "canonical_hand_d324_v1":
                raise ValueError(
                    f"camera-v4 数据必须声明 representation='canonical_hand_d324_v1'，"
                    f"{self.dataset_path} 实际为 {actual_representation!r}。"
                )
        self.camera_names = self._resolve_camera_names(self._requested_camera_names)
        
        # 加载所有parquet文件并构建episode索引
        self.episodes = self._build_episode_index()
        self.episodes = self._filter_episodes_by_source_kind(self.episodes)
        
        # 划分训练/验证集。
        # 对于 Stage-2 的任务级划分（task_split_file / split_by_task），
        # TaskLeRobotDataset 已经先选好了 train/val 任务集合；
        # 这里必须保留该任务下的全部 episodes，不能再在任务目录内部做第二次 episode 划分。
        if self.disable_episode_split:
            if self.verbose:
                print(f"跳过任务目录内部 episode 划分，保留全部 {len(self.episodes)} 个 episodes")
        else:
            self.episodes = self._split_episodes()
        self.episodes = self._filter_episodes_by_duration(self.episodes)
        self.episodes = self._limit_episodes(self.episodes)
        # 保留物理 episode 索引供 normalizer 拟合使用。窗口展开只改变训练样本
        # 索引，不能让同一 episode 在统计量中被重复计算数百次。
        self.source_episodes = (
            self.episodes if isinstance(self.episodes, MMapEpisodeSequence) else list(self.episodes)
        )
        self.episodes = self._expand_temporal_windows(self.episodes)
        
        self._normalizer_cache_tag = "none"
        self._state_normalizer_cache_tag = "none"

        # Action normalizer：优先使用外部传入或显式路径；否则可从当前 split 自动拟合。
        if preprocess_stats is not None:
            self.set_action_normalizer_stats(preprocess_stats, source="provided")
            if self.verbose:
                print(f"  使用传入的 action normalizer")
        elif statistics_path:
            stats_path = self._resolve_project_path(statistics_path)
            self.set_action_normalizer_stats(load_action_normalizer_stats(stats_path), source=str(stats_path))
            if self.verbose:
                print(f"✅ 加载 action normalizer: {stats_path}")
        elif self.require_preprocess_stats and self.auto_fit_normalizer:
            self.set_action_normalizer_stats(self._fit_action_normalizer_stats(), source="auto_fit")
            if self.verbose:
                print("✅ 已从当前数据 split 自动拟合 action normalizer")
        else:
            self.preprocess_stats = None

        if state_preprocess_stats is not None:
            self.set_state_normalizer_stats(state_preprocess_stats, source="provided")
        elif state_statistics_path:
            state_stats_path = self._resolve_project_path(state_statistics_path)
            self.set_state_normalizer_stats(
                load_action_normalizer_stats(state_stats_path),
                source=str(state_stats_path),
            )
        elif self.require_preprocess_stats and self.auto_fit_normalizer:
            fitted_state_stats = fit_absolute_quantile_action_normalizer(
                    self.iter_raw_state_blocks(),
                    max_samples=self.normalizer_max_samples,
                    source=f"{self.dataset_path.name}:{self.split}:state",
            )
            fitted_state_stats["semantic_field"] = "state"
            fitted_state_stats["data_schema"] = self.meta_info.get("data_schema")
            fitted_state_stats["source_representation"] = self.meta_info.get(
                "representation"
            )
            self.set_state_normalizer_stats(fitted_state_stats, source="auto_fit_state")
        else:
            self.state_preprocess_stats = self.preprocess_stats

        if self.required_data_schema:
            self._require_normalizer_semantics()
        
        if self.verbose:
            print(
                f"LeRobotDataset ({self.dataset_path.name}, {split}, {stage}): "
                f"{len(self.episodes)} episodes, cameras={self.camera_names}"
            )

    def _expand_temporal_windows(self, episodes: List[Dict]) -> Sequence:
        """Expose every valid fixed-size temporal window as one sample."""
        cfg = self.temporal_sampling
        if not (cfg["enabled"] and cfg.get("enumerate_windows", False)):
            return episodes
        window_frames = int(cfg["window_action_frames"])
        stride = int(cfg.get("window_stride", 1))
        if float(cfg.get("window_duration_seconds", 0.0)) > 0.0:
            source_fps = resolve_source_fps(
                num_frames=max(2, int(self.meta_info.get("fps", 30))),
                metadata_fps=self.meta_info.get("fps"),
                fallback_fps=cfg["source_fps_fallback"],
            )
            window_frames = max(1, int(round(
                source_fps * float(cfg["window_duration_seconds"])
            )))
            target_action_fps = float(cfg.get("action_fps", source_fps))
            stride = max(1, int(round(
                float(cfg.get("window_stride", 1)) / target_action_fps * source_fps
            )))
        allowlist_value = self.meta_info.get("temporal_window_allowlist")
        # The explicit Stage-2 approved-window mode expands contiguous approved
        # runs at the configured stride. The metadata allowlist is the legacy
        # non-overlapping index and must not override that requested mode.
        if allowlist_value and not cfg.get("approved_window_allowlist", False):
            allowlist_path = self.dataset_path / str(allowlist_value)
            if not allowlist_path.is_file():
                raise FileNotFoundError(f"temporal window allowlist not found: {allowlist_path}")
            episodes_by_index = {
                int(episode["episode_index"]): episode for episode in episodes
            }
            windows: List[Dict] = []
            with open(allowlist_path, "r", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    episode_index = int(record["episode_index"])
                    episode = episodes_by_index.get(episode_index)
                    if episode is None:
                        continue
                    start = int(record["action_start_frame"])
                    end = int(record["action_end_frame_inclusive"]) + 1
                    if end - start != window_frames:
                        raise ValueError(
                            f"{allowlist_path}:{line_no} window [{start}, {end}) has "
                            f"length {end-start}, expected {window_frames}"
                        )
                    if not (0 <= start < end <= int(episode["num_frames"])):
                        raise ValueError(
                            f"{allowlist_path}:{line_no} window [{start}, {end}) is outside "
                            f"episode {episode_index} length {episode['num_frames']}"
                        )
                    sample = dict(episode)
                    sample["window_start"] = start
                    sample["window_end"] = end
                    sample["continuity_id"] = record.get("continuity_id")
                    windows.append(sample)
            if self.verbose:
                print(
                    f"temporal window allowlist: {len(episodes)} source episodes -> "
                    f"{len(windows)} approved samples (length={window_frames})"
                )
            return windows
        if cfg.get("approved_window_allowlist", False):
            windows_path = self.dataset_path / "meta" / "training_windows.jsonl"
            if not windows_path.is_file():
                raise FileNotFoundError(
                    "temporal_sampling.approved_window_allowlist requires "
                    f"{windows_path}"
                )
            episode_positions = {
                int(episode["episode_index"]): position
                for position, episode in enumerate(episodes)
            }
            approved: list[dict[str, int]] = []
            seen: set[tuple[int, int]] = set()
            for line in windows_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                episode_index = int(row["episode_index"])
                if episode_index not in episode_positions:
                    continue
                start = int(row["action_start_frame"])
                end = int(row["action_end_frame_inclusive"]) + 1
                key = (episode_index, start)
                if key in seen:
                    raise ValueError(f"duplicate approved temporal window: {key}")
                seen.add(key)
                if end - start != window_frames:
                    raise ValueError(
                        f"approved window {key} has length {end - start}, "
                        f"expected {window_frames}"
                    )
                episode = episodes[episode_positions[episode_index]]
                if not (0 <= start < end <= int(episode["num_frames"])):
                    raise ValueError(f"approved window {key} is outside its episode")
                approved.append({
                    "episode_index": episode_index,
                    "continuity_id": int(row["continuity_id"]),
                    "start": start,
                    "end": end,
                })
            runs: list[tuple[int, int, int]] = []
            current: list[dict[str, int]] = []
            for row in approved:
                if current:
                    previous = current[-1]
                    contiguous = (
                        row["episode_index"] == previous["episode_index"]
                        and row["continuity_id"] == previous["continuity_id"]
                        and row["start"] == previous["end"]
                    )
                    if not contiguous:
                        runs.append((
                            episode_positions[current[0]["episode_index"]],
                            current[0]["start"],
                            current[-1]["end"],
                        ))
                        current = []
                current.append(row)
            if current:
                runs.append((
                    episode_positions[current[0]["episode_index"]],
                    current[0]["start"],
                    current[-1]["end"],
                ))
            result = _ApprovedTemporalWindowIndex(
                episodes,
                runs,
                window_frames=window_frames,
                stride=stride,
            )
            if self.verbose:
                print(
                    f"approved temporal windows: {len(runs)} runs -> {len(result)} "
                    f"samples (length={window_frames}, stride={stride})"
                )
            return result
        if getattr(self, "lazy_temporal_windows", False):
            return _LazyTemporalWindowIndex(
                episodes,
                window_frames=window_frames,
                stride=stride,
            )
        windows: List[Dict] = []
        skipped_short = 0
        for episode in episodes:
            num_frames = int(episode.get("num_frames", 0))
            if num_frames < window_frames:
                skipped_short += 1
                continue
            for window_start in range(0, num_frames - window_frames + 1, stride):
                sample = dict(episode)
                sample["window_start"] = int(window_start)
                sample["window_end"] = int(window_start + window_frames)
                windows.append(sample)
        if self.verbose:
            print(
                f"temporal windows: {len(episodes)} source episodes -> "
                f"{len(windows)} samples (length={window_frames}, stride={stride}, "
                f"short episodes skipped={skipped_short})"
            )
        return windows

    @staticmethod
    def _normalize_source_kind_filter(value: Optional[List[str]]) -> Optional[set[str]]:
        if value is None:
            return None
        if isinstance(value, (str, Path)):
            values = [str(value)]
        else:
            values = [str(item) for item in value]
        aliases = {
            "randobj": "standard",
            "rand_obj": "standard",
            "standard": "standard",
            "randfull": "rand_full",
            "rand_full": "rand_full",
        }
        normalized: set[str] = set()
        for raw in values:
            key = raw.strip().lower()
            if key not in aliases:
                raise ValueError(
                    "source_kind_filter only supports randobj/standard or "
                    f"randfull/rand_full, got {raw!r}"
                )
            normalized.add(aliases[key])
        return normalized or None

    def _filter_episodes_by_source_kind(self, episodes: List[Dict]) -> List[Dict]:
        """Filter converted DexJoCo visual domains before train/val splitting."""
        if not self.source_kind_filter:
            return episodes

        metadata = self._load_episode_metadata()
        available: set[str] = set()
        selected_indices: set[int] = set()
        for episode_index, record in metadata.items():
            episode_meta = record.get("episode_metadata") or {}
            source_kind = str(
                episode_meta.get("source_kind", record.get("source_kind", ""))
            ).strip().lower()
            if not source_kind:
                continue
            available.add(source_kind)
            if source_kind in self.source_kind_filter:
                selected_indices.add(int(episode_index))

        if not available:
            raise ValueError(
                f"{self.dataset_path} requested source_kind_filter="
                f"{sorted(self.source_kind_filter)}, but meta/episodes.jsonl has no source_kind"
            )
        filtered = [
            episode
            for episode in episodes
            if int(episode["episode_index"]) in selected_indices
        ]
        if not filtered:
            raise ValueError(
                f"{self.dataset_path} has source kinds {sorted(available)}, but none match "
                f"source_kind_filter={sorted(self.source_kind_filter)}"
            )
        if self.verbose:
            print(
                f"source_kind_filter={sorted(self.source_kind_filter)}: "
                f"{len(filtered)}/{len(episodes)} episodes"
            )
        return filtered

    def _load_cached_vjepa_features(
        self,
        *,
        episode_index: int,
        window_start: int | None = None,
        window_end: int | None = None,
        sampled_frame_indices: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """Load the cache entry matching the current episode or temporal window."""
        cache_cfg = self.visual_feature_cache
        feature_format = str(cache_cfg["format"])
        granularity = str(cache_cfg.get("granularity", "episode"))
        cache_window_start = None
        if granularity == "window":
            if window_start is None or window_end is None or sampled_frame_indices is None:
                raise ValueError(
                    "window-level V-JEPA cache requires window boundaries and sampled indices"
                )
            cache_window_start = int(window_start)
        cache_path = vjepa_feature_cache_path(
            cache_cfg["cache_dir"],
            dataset_path=self.dataset_path,
            episode_index=episode_index,
            feature_format=feature_format,
            cache_layout=cache_cfg["cache_layout"],
            window_start=cache_window_start,
        )
        if not cache_path.exists():
            raise FileNotFoundError(
                "缺少离线 V-JEPA 特征缓存: "
                f"{cache_path}. 请先运行 scripts/precompute_vjepa_features.py"
            )
        payload = torch.load(cache_path, map_location="cpu")
        if not isinstance(payload, dict) or "features" not in payload:
            raise ValueError(f"V-JEPA feature cache payload invalid: {cache_path}")

        expected_metadata = build_vjepa_feature_metadata(
            dataset_path=self.dataset_path,
            episode_index=episode_index,
            camera_names=self.camera_names,
            temporal_sampling=self.temporal_sampling,
            image_size=self.image_size,
            sparse_sample_rate=self.sparse_sample_rate,
            max_episode_frames=self.max_episode_frames,
            feature_format=feature_format,
            visual_encoder=cache_cfg.get("visual_encoder"),
            visual_token_pooling=cache_cfg.get("visual_token_pooling"),
            data_schema=(
                self.meta_info.get("data_schema")
                if self.meta_info.get("data_schema")
                in {"d324_state_action_camera_v3", "d324_state_action_camera_v4"}
                else None
            ),
            action_representation=(
                self.action_normalizer_representation
                if self.meta_info.get("data_schema")
                in {"d324_state_action_camera_v3", "d324_state_action_camera_v4"}
                else None
            ),
            action_normalizer=cache_cfg.get("action_normalizer"),
            window_start=cache_window_start,
            window_end=int(window_end) if cache_window_start is not None else None,
            sampled_frame_indices=(
                [int(index) for index in sampled_frame_indices]
                if cache_window_start is not None
                else None
            ),
        )
        validate_vjepa_feature_metadata(
            payload.get("metadata"),
            expected_metadata,
            strict=bool(cache_cfg["strict_metadata"]),
            identity_policy=str(cache_cfg.get("identity_policy", "full")),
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
        if granularity == "window" and feature_format == "pooled":
            encoder_cfg = dict(cache_cfg.get("visual_encoder", {}) or {})
            pooling_cfg = dict(cache_cfg.get("visual_token_pooling", {}) or {})
            tubelet_size = max(1, int(encoder_cfg.get("tubelet_size", 2)))
            expected_temporal = (
                len(sampled_frame_indices) + tubelet_size - 1
            ) // tubelet_size
            spatial_grid = int(pooling_cfg.get("spatial_grid", 0) or 0)
            expected_patches = spatial_grid * spatial_grid if spatial_grid > 0 else None
            expected_dim = int(encoder_cfg.get("output_dim", 0) or 0)
            shape_mismatches = []
            if int(features.shape[1]) != expected_temporal:
                shape_mismatches.append(
                    f"temporal={features.shape[1]} expected={expected_temporal}"
                )
            if expected_patches is not None and int(features.shape[2]) != expected_patches:
                shape_mismatches.append(
                    f"patches={features.shape[2]} expected={expected_patches}"
                )
            if expected_dim > 0 and int(features.shape[3]) != expected_dim:
                shape_mismatches.append(
                    f"dim={features.shape[3]} expected={expected_dim}"
                )
            if shape_mismatches:
                raise ValueError(
                    "window-level pooled V-JEPA feature shape mismatch: "
                    + ", ".join(shape_mismatches)
                    + f" ({cache_path})"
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

        return features.contiguous(), vision_mask.contiguous(), camera_valid.contiguous(), dict(payload.get("metadata", {}))
    
    def _load_meta_info(self) -> Dict:
        """加载元数据信息"""
        info_path = self.dataset_path / "meta" / "info.json"
        if info_path.exists():
            with open(info_path, 'r') as f:
                return json.load(f)
        return {}

    @staticmethod
    def _normalize_camera_name(camera_name: str) -> str:
        name = str(camera_name).strip()
        if name.startswith("observation.images."):
            name = name.split("observation.images.", 1)[1]
        return name.replace("/", "_").replace(".", "_")

    def _available_camera_names(self) -> List[str]:
        features = dict(self.meta_info.get("features", {}))
        cameras = [
            key.split("observation.images.", 1)[1]
            for key in features
            if key.startswith("observation.images.")
        ]
        if self.meta_info.get("camera_names"):
            cameras.extend(str(name) for name in self.meta_info["camera_names"])
        seen = set()
        out = []
        for name in cameras:
            normalized = self._normalize_camera_name(name)
            if normalized and normalized not in seen:
                seen.add(normalized)
                out.append(normalized)
        return out

    def _resolve_camera_names(self, requested: Optional[List[str]]) -> List[str]:
        source = requested if requested is not None else self._available_camera_names()
        if not source:
            source = ["first_person"]
        seen = set()
        cameras = []
        for name in source:
            normalized = self._normalize_camera_name(name)
            if normalized and normalized not in seen:
                seen.add(normalized)
                cameras.append(normalized)
        return cameras or ["first_person"]

    def _load_episode_metadata(self) -> Dict[int, Dict]:
        """加载 episodes.jsonl，供 episode 索引补充额外 metadata。"""
        episodes_meta_path = self.dataset_path / "meta" / "episodes.jsonl"
        if not episodes_meta_path.exists():
            return {}

        metadata_by_index: Dict[int, Dict] = {}
        with open(episodes_meta_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as e:
                    if self.verbose:
                        print(f"警告: 解析 {episodes_meta_path}:{line_no} 失败: {e}")
                    continue

                episode_index = record.get("episode_index")
                if episode_index is None:
                    continue
                metadata_by_index[int(episode_index)] = record

        return metadata_by_index
    
    def _build_episode_index(self) -> List[Dict]:
        """构建episode索引（不在内存中加载所有数据）
        
        重要：每个episode作为一个独立样本，不进行滑窗切分
        
        优化：使用缓存文件加速索引构建
        """
        if self._provided_episode_index is not None:
            return self._provided_episode_index
        cache_version = '1.6-virtual-video'
        # 检查是否存在缓存文件
        cache_file = self.dataset_path / 'episode_index_cache.json'
        
        if cache_file.exists():
            try:
                with open(cache_file, 'r') as f:
                    cache_data = json.load(f)
                
                # 验证缓存版本
                cached_episodes = cache_data.get('episodes', [])
                cached_version = cache_data.get('version')
                if cached_version in {cache_version, '1.5-compact', '1.4'} and self._episode_index_cache_is_current(cached_episodes):
                    if cached_version != cache_version:
                        episode_metadata = self._load_episode_metadata()
                        cached_episodes = [
                            self._compact_episode_index_entry(
                                {
                                    **episode,
                                    **episode_metadata.get(
                                        int(episode["episode_index"]), {}
                                    ),
                                }
                            )
                            for episode in cached_episodes
                        ]
                        self._save_episode_index_cache(
                            cache_file,
                            version=cache_version,
                            episodes=cached_episodes,
                        )
                    if self.verbose:
                        print(f"✅ 使用缓存的 episode 索引: {cache_file}")
                    return cached_episodes
            except Exception as e:
                if self.verbose:
                    print(f"警告: 无法读取缓存文件 {cache_file}: {e}")
                    print("将重新构建 episode 索引...")
        
        # 如果没有缓存，则重新构建索引
        if self.verbose:
            print(f"构建 episode 索引（首次运行可能较慢）...")
        episodes = []
        episode_metadata = self._load_episode_metadata()
        
        # 遍历所有chunk目录
        data_dir = self.dataset_path / "data"
        if not data_dir.exists():
            print(f"警告: 数据目录不存在 {data_dir}")
            return episodes
        
        # 收集所有parquet文件
        parquet_files = sorted(data_dir.rglob("*.parquet"))
        
        # 只读取 episode_index 并用 NumPy 计数，避免 pandas groupby 和无用的
        # frame_index 解码。大规模索引首次生成时这条路径明显更快。
        for pf in parquet_files:
            try:
                import pyarrow.parquet as pq

                episode_indices = np.asarray(
                    pq.read_table(pf, columns=['episode_index'])['episode_index']
                ).astype(np.int64, copy=False)
                unique_indices, frame_counts = np.unique(
                    episode_indices,
                    return_counts=True,
                )

                for ep_idx, num_frames in zip(unique_indices, frame_counts):
                    num_frames = int(num_frames)
                    
                    # Stage-1 不限制最小帧数；Stage-2/3 使用显式最短帧数过滤。
                    if self.stage == 'stage1':
                        min_frames = 1  # 接受任何长度的episode
                    else:
                        min_frames = self.min_episode_frames
                    
                    if num_frames < min_frames:
                        continue
                    
                    episode_entry = {
                        'episode_index': int(ep_idx),
                        'num_frames': num_frames,
                        'parquet_file': str(pf),  # 保存文件路径而不是数据
                    }
                    extra_meta = episode_metadata.get(int(ep_idx))
                    if extra_meta:
                        for key, value in extra_meta.items():
                            if key == 'episode_index':
                                continue
                            episode_entry[key] = value
                    episodes.append(self._compact_episode_index_entry(episode_entry))
            except Exception as e:
                print(f"警告: 无法读取 {pf}: {e}")
        
        if not episodes:
            print(f"警告: 未找到有效的episode")
            return episodes
        
        # 保存缓存
        try:
            self._save_episode_index_cache(
                cache_file,
                version=cache_version,
                episodes=episodes,
            )
            print(f"✅ Episode 索引已缓存到: {cache_file}")
        except Exception as e:
            print(f"警告: 无法保存缓存文件: {e}")
        
        return episodes

    @staticmethod
    def _compact_episode_index_entry(episode: Dict) -> Dict:
        """Keep only fields consumed by runtime sampling and alignment."""
        compact = {
            'episode_index': int(episode['episode_index']),
            'num_frames': int(episode['num_frames']),
            'parquet_file': str(episode['parquet_file']),
        }
        for key in (
            'episode_id',
            'source_id',
            'task_id',
            'video_file',
            'video_start_frame',
            'video_end_frame',
            'parquet_shard',
            'action_semantics',
            'equivalence_id',
            'equivalence_group_id',
        ):
            if episode.get(key) is not None:
                compact[key] = episode[key]
        split = str((episode.get('episode_metadata') or {}).get('split', '')).lower()
        if split in {'train', 'val'}:
            compact['episode_metadata'] = {'split': split}
        return compact

    @staticmethod
    def _save_episode_index_cache(
        cache_file: Path,
        *,
        version: str,
        episodes: List[Dict],
    ) -> None:
        cache_data = {
            'version': version,
            'episodes': episodes,
            'num_episodes': len(episodes),
        }
        temporary = cache_file.with_name(f".{cache_file.name}.tmp-{os.getpid()}")
        try:
            with open(temporary, 'w', encoding='utf-8') as handle:
                json.dump(cache_data, handle, ensure_ascii=False, separators=(',', ':'))
            os.replace(temporary, cache_file)
        finally:
            temporary.unlink(missing_ok=True)

    def _episode_index_cache_is_current(self, episodes: List[Dict]) -> bool:
        if not episodes:
            return False
        expected_episodes = self.meta_info.get("num_episodes")
        if expected_episodes is not None and len(episodes) != int(expected_episodes):
            return False
        cached_parquet_files = {
            str(Path(parquet_file).resolve())
            for parquet_file in (episode.get('parquet_file') for episode in episodes)
            if parquet_file
        }
        if not cached_parquet_files:
            return False
        # 旧实现按 episode 重复 stat 路径；EgoDex 数十万 episodes 实际只对应
        # 数百个 parquet。比较唯一文件集合还能同时发现新增或删除的 shard。
        actual_parquet_files = {
            str(path.resolve())
            for path in (self.dataset_path / "data").rglob("*.parquet")
        }
        return cached_parquet_files == actual_parquet_files
    
    def _split_episodes(self) -> List[Dict]:
        """划分训练/验证集
        
        优先使用train_val_split.json文件，如果不存在则使用随机划分
        """
        # EgoDex v3 在转换时按 session 做稳定哈希划分。优先使用 episode
        # metadata 中的 split，避免同一采集 session 泄漏到 train/val 两侧。
        if isinstance(self.episodes, MMapEpisodeSequence):
            selected = self.episodes.select_split(self.split)
            if selected is not None:
                return selected
        declared = [
            str((ep.get("episode_metadata") or {}).get("split", "")).lower()
            for ep in self.episodes
        ]
        if any(value in {"train", "val"} for value in declared):
            requested = "val" if self.split == "val" else "train"
            filtered = [
                ep
                for ep, value in zip(self.episodes, declared)
                if value == requested
            ]
            if self.verbose:
                print(f"使用 episode metadata 的 session 级 {requested} 划分: {len(filtered)} episodes")
            return filtered

        # 检查是否存在划分索引文件
        split_file = self.dataset_path / 'train_val_split.json'
        
        if split_file.exists():
            # 使用预定义的划分索引
            with open(split_file, 'r') as f:
                split_info = json.load(f)
            
            if self.split == 'train':
                target_indices = set(split_info['train_indices'])
            else:
                target_indices = set(split_info['val_indices'])
            
            # 过滤出对应的episodes
            if isinstance(self.episodes, MMapEpisodeSequence):
                mask = np.isin(
                    self.episodes.episode_index_array,
                    np.fromiter(target_indices, dtype=np.int64),
                )
                filtered_episodes = self.episodes.select_positions(np.flatnonzero(mask))
            else:
                filtered_episodes = [
                    ep for ep in self.episodes
                    if ep['episode_index'] in target_indices
                ]
            
            if self.verbose:
                print(f"使用预定义划分文件: {split_file}")
                print(f"  {self.split}集: {len(filtered_episodes)} episodes")
            
            return filtered_episodes
        else:
            # 使用随机划分（向后兼容）
            if self.verbose:
                print(f"未找到划分文件 {split_file}，使用随机划分")
            if isinstance(self.episodes, MMapEpisodeSequence):
                # Preserve the historical Python RNG split exactly. NumPy's RNG
                # produces a different train/val assignment for the same seed.
                order = list(range(len(self.episodes)))
                random.Random(42).shuffle(order)
                episodes = self.episodes.select_positions(
                    np.asarray(order, dtype=np.int64)
                )
            else:
                episodes = self.episodes.copy()
                random.Random(42).shuffle(episodes)

            # val_ratio=0 显式表示不创建验证集，并把全部 episode 留给训练集。
            if self.val_ratio <= 0 or len(episodes) <= 1:
                val_size = 0
            else:
                # 小任务若直接 floor，验证集很容易变成 0，导致 best checkpoint
                # 几乎只由大数据集决定。这里至少保留 1 个验证 episode。
                val_size = max(1, int(len(episodes) * self.val_ratio))
                val_size = min(val_size, len(episodes) - 1)
            
            if self.split == 'val':
                return episodes[:val_size]
            else:
                return episodes[val_size:]

    def _filter_episodes_by_duration(self, episodes: List[Dict]) -> List[Dict]:
        """Temporarily exclude episodes beyond a configured source duration."""
        limit = self.max_episode_duration_seconds
        if limit <= 0:
            return episodes
        fps = float(self.meta_info.get("fps") or 0.0)
        if fps <= 0:
            raise ValueError(
                f"{self.dataset_path} 缺少有效 fps，无法应用 episode 时长过滤"
            )
        if isinstance(episodes, MMapEpisodeSequence):
            durations = episodes.num_frames_array.astype(np.float64) / fps
            mask = durations <= limit if self.include_max_episode_duration else durations < limit
            selected = episodes.select_positions(np.flatnonzero(mask))
            comparator = "<=" if self.include_max_episode_duration else "<"
        elif self.include_max_episode_duration:
            selected = [
                episode
                for episode in episodes
                if float(episode.get("num_frames", 0) or 0) / fps <= limit
            ]
            comparator = "<="
        else:
            selected = [
                episode
                for episode in episodes
                if float(episode.get("num_frames", 0) or 0) / fps < limit
            ]
            comparator = "<"
        if self.verbose:
            print(
                f"episode duration filter: duration {comparator} {limit:g}s, "
                f"保留 {len(selected)}/{len(episodes)} episodes"
            )
        return selected

    def _limit_episodes(self, episodes: List[Dict]) -> List[Dict]:
        """Deterministically cap a task split for smoke/debug runs.

        The limit is applied after the train/val split so each split can be
        bounded independently without changing the split assignment.
        """
        if self.max_episodes <= 0 or len(episodes) <= self.max_episodes:
            return episodes
        if self.episode_limit_mode == "first":
            selected = episodes[: self.max_episodes]
        elif self.episode_limit_mode == "shortest":
            selected = sorted(
                episodes,
                key=lambda ep: (
                    int(ep.get("num_frames", 0) or 0),
                    int(ep.get("episode_index", 0) or 0),
                ),
            )[: self.max_episodes]
        else:
            rng = random.Random(self.episode_limit_seed)
            indices = sorted(rng.sample(range(len(episodes)), self.max_episodes))
            selected = [episodes[index] for index in indices]
        if self.verbose:
            print(
                f"episode limit: mode={self.episode_limit_mode}, "
                f"{len(selected)}/{len(episodes)} episodes"
            )
        return selected

    def _resolve_project_path(self, path_like: str | Path) -> Path:
        path = Path(path_like).expanduser()
        if path.is_absolute():
            return path.resolve()
        project_root = Path(__file__).resolve().parent.parent
        return (project_root / path).resolve()

    def set_action_normalizer_stats(self, stats: Dict[str, np.ndarray], *, source: str = "provided") -> None:
        self.preprocess_stats = validate_action_normalizer_stats(stats)
        require_action_normalizer_stats(
            self.preprocess_stats,
            representation=self.action_normalizer_representation,
            stats_path=source,
        )
        self._normalizer_cache_tag = str(source)

    def iter_raw_action_blocks(self):
        for episode in getattr(self, "source_episodes", self.episodes):
            yield self._load_action_and_valid_mask(episode)

    def load_raw_action_episode(
        self, episode: Mapping[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read one physical episode without populating the whole-shard LRU."""
        ep_df = _read_parquet_episode(
            str(episode["parquet_file"]), int(episode["episode_index"])
        )
        ep_df = ep_df.sort_values("frame_index").reset_index(drop=True)
        _, _, action, valid_mask = self._extract_state_action_and_valid_masks(
            ep_df,
            context=f"Episode {int(episode['episode_index'])}",
        )
        return action, valid_mask

    def iter_raw_state_blocks(self):
        for episode in getattr(self, "source_episodes", self.episodes):
            state, state_mask, _, _ = self._load_state_action_and_valid_masks(episode)
            yield state, state_mask

    def set_state_normalizer_stats(self, stats: Dict[str, np.ndarray], *, source: str = "provided") -> None:
        self.state_preprocess_stats = validate_action_normalizer_stats(stats)
        require_action_normalizer_stats(
            self.state_preprocess_stats,
            representation="absolute_d324",
            stats_path=source,
        )
        self._state_normalizer_cache_tag = str(source)

    def _process_episode_action(
        self,
        action_data: np.ndarray,
        valid_mask: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Preserve v3 absolute packets; Stage-2 derives camera delta per window.

        A whole intent episode has no single actor-current camera anchor.  For
        camera-delta configurations the generic loader therefore exposes the
        absolute packet as ``demo_action`` and leaves target derivation to
        ``Stage2CrossCombinationDataset``.
        """
        if self.action_normalizer_representation == "camera_delta_d324_v1":
            processed = make_processed_action_sample(
                action_data,
                valid_mask,
                None,
            )
            processed["action_norm"] = processed["raw_action_abs"].copy()
            return processed
        return make_processed_action_sample(
            action_data,
            valid_mask,
            self.preprocess_stats,
        )

    def _fit_action_normalizer_stats(self) -> Dict[str, np.ndarray]:
        stats = fit_absolute_quantile_action_normalizer(
            self.iter_raw_action_blocks(),
            max_samples=self.normalizer_max_samples,
            source=f"{self.dataset_path.name}:{self.split}",
        )
        stats["semantic_field"] = "action"
        stats["data_schema"] = self.meta_info.get("data_schema")
        stats["source_representation"] = self.meta_info.get("representation")
        return stats

    def _require_normalizer_semantics(self) -> None:
        expected = [("action", self.preprocess_stats)]
        if self.stage == "stage2":
            expected.append(("state", self.state_preprocess_stats))
        for semantic_field, stats in expected:
            if stats is None and self.stage != "stage2":
                continue
            actual = None if stats is None else stats.get("semantic_field")
            if actual != semantic_field:
                raise ValueError(
                    f"{self.dataset_path} 的 {semantic_field} normalizer 缺少正确语义元数据: "
                    f"semantic_field={actual!r}，期望 {semantic_field!r}。请重新计算两套统计文件。"
                )
            if self.required_data_schema:
                stats_schema = None if stats is None else stats.get("data_schema")
                mixed_schemas = {
                    str(value)
                    for value in (
                        [] if stats is None else stats.get("source_data_schemas", [])
                    )
                }
                uses_declared_mixture = (
                    stats_schema == "mixed"
                    and self.required_data_schema in mixed_schemas
                )
                if stats_schema != self.required_data_schema and not uses_declared_mixture:
                    raise ValueError(
                        f"{self.dataset_path} 的 {semantic_field} normalizer "
                        f"data_schema={stats_schema!r}，期望 {self.required_data_schema!r}；"
                        f"source_data_schemas={sorted(mixed_schemas)}。"
                    )
                if self.required_data_schema == "d324_state_action_camera_v4":
                    source_representation = (
                        None if stats is None else stats.get("source_representation")
                    )
                    mixed_representations = {
                        str(value)
                        for value in (
                            [] if stats is None else stats.get(
                                "source_representations", []
                            )
                        )
                    }
                    has_canonical_source = (
                        source_representation == "canonical_hand_d324_v1"
                        or (
                            uses_declared_mixture
                            and "canonical_hand_d324_v1" in mixed_representations
                        )
                    )
                    if not has_canonical_source:
                        raise ValueError(
                            f"{self.dataset_path} 的 {semantic_field} normalizer "
                            f"source_representation={source_representation!r}，"
                            "期望 'canonical_hand_d324_v1'；"
                            f"source_representations={sorted(mixed_representations)}。"
                        )

    def _load_action_and_valid_mask(self, episode: Dict) -> Tuple[np.ndarray, np.ndarray]:
        _, _, action_data, action_valid_mask = self._load_state_action_and_valid_masks(episode)
        return action_data, action_valid_mask

    @staticmethod
    def _expanded_d324_column(ep_df, column_name: str) -> Optional[np.ndarray]:
        if column_name in ep_df.columns:
            values = np.stack(ep_df[column_name].values).astype(np.float32)
            if values.shape[1] == 162:
                values = np.concatenate([values, np.zeros_like(values)], axis=-1)
            if values.shape[1] != 324:
                raise ValueError(f"{column_name} must have 162/324 dims, got {values.shape}")
            return values
        cols_324 = [f'{column_name}.{i}' for i in range(324)]
        if all(col in ep_df.columns for col in cols_324):
            return ep_df[cols_324].values.astype(np.float32)
        cols_162 = [f'{column_name}.{i}' for i in range(162)]
        if all(col in ep_df.columns for col in cols_162):
            left = ep_df[cols_162].values.astype(np.float32)
            return np.concatenate([left, np.zeros_like(left)], axis=-1)
        return None

    def _load_state_action_and_valid_masks(
        self,
        episode: Dict,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        parquet_file = episode['parquet_file']
        ep_idx = episode['episode_index']
        df = _read_parquet_cached(parquet_file)
        ep_df = df[df['episode_index'] == ep_idx].sort_values('frame_index').reset_index(drop=True)
        if len(ep_df) == 0:
            raise ValueError(f"Episode {ep_idx} in {parquet_file} has no frames.")

        return self._extract_state_action_and_valid_masks(
            ep_df,
            context=f"Episode {ep_idx}",
        )

    def _extract_state_action_and_valid_masks(
        self,
        ep_df,
        *,
        context: str = "Episode",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Decode D324 arrays from an already selected episode frame."""

        state_data = self._expanded_d324_column(ep_df, 'observation.state')
        if state_data is None:
            raise ValueError(f"{context} 缺少 observation.state D324")
        action_data = self._expanded_d324_column(ep_df, 'action')
        if action_data is None:
            if self.require_explicit_action:
                raise ValueError(f"{context} 缺少显式 action D324；V3 禁止使用 state-shift fallback")
            # 仅兼容尚未重转的人体轨迹；DexJoCo 新 schema 会由 metadata/preflight 拒绝。
            action_data = np.concatenate([state_data[1:], state_data[-1:]], axis=0)

        state_valid_mask = self._expanded_d324_column(ep_df, 'observation.state_valid_mask')
        if state_valid_mask is None:
            state_valid_mask = self._expanded_d324_column(ep_df, 'valid_mask')
        action_valid_mask = self._expanded_d324_column(ep_df, 'action_valid_mask')
        state_valid_mask = _infer_bimanual_valid_mask(state_data, state_valid_mask)
        action_valid_mask = _infer_bimanual_valid_mask(
            action_data,
            state_valid_mask if action_valid_mask is None else action_valid_mask,
        )
        return (
            state_data.astype(np.float32),
            state_valid_mask.astype(np.float32),
            action_data.astype(np.float32),
            action_valid_mask.astype(np.float32),
        )

    @staticmethod
    def _load_camera_geometry_columns(ep_df: "pd.DataFrame") -> Optional[Dict[str, np.ndarray]]:
        """Load optional camera-v3 columns without affecting v2 datasets."""
        camera_key = "observation.camera_pose_world"
        if camera_key not in ep_df.columns:
            return None
        camera = np.asarray(ep_df[camera_key].tolist(), dtype=np.float32).reshape(-1, 4, 4)
        target_indices = (
            ep_df["action_target_frame_index"].to_numpy(dtype=np.int64)
            if "action_target_frame_index" in ep_df.columns
            else np.minimum(np.arange(len(ep_df), dtype=np.int64) + 1, len(ep_df) - 1)
        )
        target_indices = np.clip(target_indices, 0, max(len(camera) - 1, 0))
        target_timestamps = (
            ep_df["action_target_timestamp"].to_numpy(dtype=np.float32)
            if "action_target_timestamp" in ep_df.columns
            else ep_df["timestamp"].to_numpy(dtype=np.float32)[target_indices]
        )
        rotation = camera[:, :3, :3]
        rigid_error = np.max(
            np.abs(np.einsum("nji,njk->nik", rotation, rotation) - np.eye(3)),
            axis=(1, 2),
        )
        camera_valid = (
            np.all(np.isfinite(camera.reshape(len(camera), -1)), axis=1)
            & (rigid_error <= 1e-3)
        )
        result: Dict[str, np.ndarray] = {
            "camera_pose_world": camera,
            "target_camera_pose_world": camera[target_indices],
            "camera_pose_valid_mask": camera_valid,
            "target_camera_pose_valid_mask": camera_valid[target_indices],
            "action_target_frame_index": target_indices,
            "action_target_timestamp": target_timestamps,
        }
        if "observation.mano_fit_rmse" in ep_df.columns:
            result["mano_fit_rmse"] = np.asarray(
                ep_df["observation.mano_fit_rmse"].tolist(), dtype=np.float32
            )
        if "observation.canonical_fk_rmse" in ep_df.columns:
            result["canonical_fk_rmse"] = np.asarray(
                ep_df["observation.canonical_fk_rmse"].tolist(), dtype=np.float32
            )
        if "quality.flags" in ep_df.columns:
            result["quality_flags"] = ep_df["quality.flags"].to_numpy(dtype=np.int32)
        return result

    def _apply_episode_augmentation_with_images(
        self, 
        images_np: List[np.ndarray],
        action_data: np.ndarray, 
        valid_mask: np.ndarray,
        sparse_indices: List[int]
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
        """应用 episode 级别数据增强（同时处理图像和 MANO 数据）。

        根据 DexterousMapping 数据处理重构规范实现：
        1. 镜像增强 (Mirroring): 图像翻转 + 3D 坐标翻转 + 左右手交换
        2. 深度缩放 (Depth Scaling): Being-H0 策略
        3. 平面内旋转 (In-Plane Rotation): 围绕 Z 轴旋转
        """
        aug_images = [img.copy() for img in images_np]
        aug_action = action_data.copy()
        aug_mask = valid_mask.copy()

        # 从配置中读取增强参数
        mirror_config = self.augmentation_config.get('mirror', {})
        depth_config = self.augmentation_config.get('depth_scale', {})
        rotation_config = self.augmentation_config.get('inplane_rotation', {})
        
        # 随机选择增强类型（可以叠加）
        apply_mirror = (np.random.random() < mirror_config.get('prob', 0.5)) if mirror_config.get('enabled', True) else False
        apply_depth_scale = (np.random.random() < depth_config.get('prob', 0.3)) if depth_config.get('enabled', True) else False
        apply_inplane_rot = (np.random.random() < rotation_config.get('prob', 0.3)) if rotation_config.get('enabled', True) else False

        # 1. 镜像增强
        if apply_mirror:
            # 对所有图像应用水平翻转
            aug_images = [cv2.flip(img, 1) for img in aug_images]

            # 对所有帧的 MANO 数据应用镜像变换
            for t in range(len(aug_action)):
                _, aug_action[t] = self.augmentor.mirror_augment(
                    np.zeros((1, 1, 3), dtype=np.uint8),  # 虚拟图像，因为图像已单独处理
                    aug_action[t],
                    bimanual=True,
                )

            # 交换 valid_mask 的左右手
            left_mask = aug_mask[:, :162].copy()
            right_mask = aug_mask[:, 162:].copy()
            aug_mask = np.concatenate([right_mask, left_mask], axis=-1)

        # 2. 深度缩放 (Being-H0 策略)
        if apply_depth_scale:
            lambda_range = depth_config.get('lambda_range', [0.8, 1.2])
            lambda_scale = np.random.uniform(lambda_range[0], lambda_range[1])
            s_img = 1.0 / lambda_scale  # 图像缩放因子

            aug_images_scaled = []
            for img in aug_images:
                H, W = img.shape[:2]
                new_h = int(H * s_img)
                new_w = int(W * s_img)

                scaled_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

                result_img = np.zeros_like(img)
                y_offset = (H - new_h) // 2
                x_offset = (W - new_w) // 2

                if s_img < 1.0:
                    # 图像变小，需要 pad
                    result_img[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = scaled_img
                else:
                    # 图像变大，需要 crop
                    crop_y = -y_offset
                    crop_x = -x_offset
                    result_img = scaled_img[crop_y:crop_y+H, crop_x:crop_x+W]

                aug_images_scaled.append(result_img)

            aug_images = aug_images_scaled

            # 缩放 3D 数据的 z 坐标
            for t in range(len(aug_action)):
                for hand_idx in range(2):
                    offset = hand_idx * 162
                    # τ_z (平移 z)
                    aug_action[t, offset + 98] *= lambda_scale
                    # j_z (关节 z 坐标)
                    for i in range(21):
                        joint_z_idx = offset + 99 + i * 3 + 2
                        aug_action[t, joint_z_idx] *= lambda_scale

        # 3. 平面内旋转 (围绕 Z 轴)
        if apply_inplane_rot:
            angle_range = rotation_config.get('angle_range', [-30, 30])
            angle_deg = np.random.uniform(angle_range[0], angle_range[1])
            angle_rad = np.deg2rad(angle_deg)

            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            R_z = np.array([
                [cos_a, -sin_a, 0],
                [sin_a, cos_a, 0],
                [0, 0, 1],
            ], dtype=np.float32)

            # 对所有图像应用旋转
            aug_images_rotated = []
            for img in aug_images:
                H, W = img.shape[:2]
                center = (W // 2, H // 2)
                M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
                rotated_img = cv2.warpAffine(
                    img,
                    M,
                    (W, H),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                aug_images_rotated.append(rotated_img)

            aug_images = aug_images_rotated

            # 旋转 3D 数据
            for t in range(len(aug_action)):
                for hand_idx in range(2):
                    offset = hand_idx * 162

                    # 旋转平移向量 τ
                    tau = aug_action[t, offset + 96:offset + 99]
                    aug_action[t, offset + 96:offset + 99] = R_z @ tau

                    # 旋转关节位置 j
                    for i in range(21):
                        joint_idx = offset + 99 + i * 3
                        joint = aug_action[t, joint_idx:joint_idx + 3]
                        aug_action[t, joint_idx:joint_idx + 3] = R_z @ joint

                    # 旋转全局旋转 r_rot (6D)
                    # 注意：手指关节θ (索引0-89) 不旋转，因为它们是局部旋转，
                    # 在平面内旋转中手部内部姿态保持不变
                    rot_6d_wrist = aug_action[t, offset + 90:offset + 96]
                    rot_mat_wrist = self.augmentor._rotation_6d_to_matrix(rot_6d_wrist)
                    rot_mat_wrist_rotated = R_z @ rot_mat_wrist
                    aug_action[t, offset + 90:offset + 96] = self.augmentor._rotation_matrix_to_6d(
                        rot_mat_wrist_rotated
                    )

        return aug_images, aug_action, aug_mask
    
    def __len__(self):
        # 返回episodes数量，不是滑窗数量
        # 一个episode为一个样本
        return len(self.episodes)

    def estimate_sample_lengths(self, episode: Dict) -> Dict[str, float | int | bool]:
        """Estimate post-sampling lengths without decoding parquet/video data."""
        num_frames = int(episode["num_frames"])
        if self.temporal_sampling["enabled"]:
            return estimate_temporal_sample_lengths(
                num_frames=num_frames,
                config=self.temporal_sampling,
                metadata_fps=self.meta_info.get("fps"),
            )
        cropped_frames = (
            min(num_frames, self.max_episode_frames)
            if self.max_episode_frames > 0
            else num_frames
        )
        return {
            "video_frames": (cropped_frames + self._sample_step - 1) // self._sample_step,
            "action_frames": cropped_frames,
            "source_fps": float(
                self.meta_info.get(
                    "fps",
                    self.temporal_sampling["source_fps_fallback"],
                )
            ),
            "is_long": self.max_episode_frames > 0 and num_frames > self.max_episode_frames,
        }

    def load_raw_video_frames(
        self,
        episode_list_index: int,
        source_frame_indices: List[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode only the requested source frames for every configured camera.

        This intentionally bypasses ``visual_feature_cache`` so Stage-1 window
        precomputation can run the frozen visual backbone on a causal two-frame
        clip instead of slicing features encoded from the full episode.

        Returns:
            video: uint8 ``[T, V, C, H, W]``
            camera_validity: bool ``[V]``
        """
        episode = self.episodes[int(episode_list_index)]
        episode_index = int(episode["episode_index"])
        requested = [int(index) for index in source_frame_indices]
        frames_by_camera: List[np.ndarray] = []
        camera_validity: List[bool] = []
        for camera_name in self.camera_names:
            video_file, video_start_frame, video_end_frame = resolve_episode_video_source(
                self.dataset_path,
                episode,
                camera_name,
            )
            decoded = None
            if video_file.exists() and requested:
                try:
                    with _DECORD_DECODE_LOCK:
                        reader = VideoReader(
                            str(video_file),
                            ctx=cpu(0),
                            num_threads=self.video_decode_threads,
                        )
                        if len(reader) > 0:
                            physical_indices = [
                                video_start_frame + index for index in requested
                            ]
                            if (
                                video_end_frame is not None
                                and physical_indices[-1] >= video_end_frame
                            ):
                                raise IndexError(
                                    f"requested virtual frame {requested[-1]} outside "
                                    f"[{video_start_frame}, {video_end_frame})"
                                )
                            clamped = [
                                min(max(index, 0), len(reader) - 1)
                                for index in physical_indices
                            ]
                            decoded = reader.get_batch(clamped).asnumpy()
                except Exception as exc:
                    print(f"警告: 按索引解码视频失败 {video_file}: {exc}")
            valid_camera = decoded is not None and int(decoded.shape[0]) == len(requested)
            if not valid_camera:
                decoded = np.zeros(
                    (len(requested), self.image_size, self.image_size, 3),
                    dtype=np.uint8,
                )
            elif decoded.shape[1:3] != (self.image_size, self.image_size):
                decoded = resize_images_batch_vectorized(list(decoded), self.image_size)
            frames_by_camera.append(decoded)
            camera_validity.append(bool(valid_camera))

        if frames_by_camera:
            video_np = np.stack(frames_by_camera, axis=1)  # [T,V,H,W,C]
        else:
            video_np = np.zeros(
                (len(requested), 0, self.image_size, self.image_size, 3),
                dtype=np.uint8,
            )
        video = torch.from_numpy(video_np).permute(0, 1, 4, 2, 3).contiguous()
        return video, torch.as_tensor(camera_validity, dtype=torch.bool)
    
    def __getitem__(self, idx):
        # 尝试加载，若 episode 为空则跳过并尝试下一个索引
        for attempt in range(len(self.episodes)):
            current_idx = (idx + attempt) % len(self.episodes)
            episode = self.episodes[current_idx]
            parquet_file = episode['parquet_file']
            ep_idx = episode['episode_index']

            # ====== Episode 级缓存查询 ======
            # 数据增强时跳过缓存（保证随机性），但 Stage-2 中 LeRobotDataset
            # 以 augment=False 创建，增强由外层 Stage2CrossCombinationDataset 处理
            cache_key = (
                f"{parquet_file}::{ep_idx}::sample_step={self._sample_step}"
                f"::image_size={self.image_size}::max_episode_frames={self.max_episode_frames}"
                f"::random_crop={self.random_crop_long_episodes and self.split == 'train'}"
                f"::temporal_sampling={self.temporal_sampling}"
                f"::window_start={episode.get('window_start', 'dynamic')}"
                f"::normalizer={self._normalizer_cache_tag}"
                f"::state_normalizer={self._state_normalizer_cache_tag}"
                f"::cameras={','.join(self.camera_names)}"
                f"::vjepa_cache={self.visual_feature_cache}"
            )
            # 随机裁窗时每次样本都可能不同，跳过完整 episode 缓存避免返回旧裁窗。
            use_episode_cache = not (
                (self.augment and self.augmentor is not None)
                or (
                    not self.temporal_sampling["enabled"]
                    and self.max_episode_frames > 0
                    and self.random_crop_long_episodes
                    and self.split == 'train'
                )
                or (
                    self.temporal_sampling["enabled"]
                    and int(self.temporal_sampling.get("window_action_frames", 0)) > 0
                    and bool(self.temporal_sampling.get("random_window", False))
                    and self.split == 'train'
                )
            )
            if use_episode_cache:
                cached_episode = _get_lru(_PROCESS_EPISODE_CACHE, cache_key)
                if cached_episode is not None:
                    return cached_episode

            if getattr(self, "_cache_full_parquet_shards", False):
                ep_df = _read_cached_parquet_episode(parquet_file, ep_idx)
            elif (
                self.visual_feature_cache["enabled"]
            ):
                # Offline visual features do not need video decoding.  Read
                # only the target episode row group; whole-shard caching here
                # causes multi-GB RSS per worker and long GPU starvation.
                ep_df = _read_parquet_episode(parquet_file, ep_idx)
            else:
                df = _read_parquet_cached(parquet_file)
                ep_df = df[df['episode_index'] == ep_idx]
            # Converted shards are normally already frame-sorted. Sorting and
            # resetting a 2k+ frame DataFrame for every enumerated 30-frame
            # window dominated action-only decoder input time.
            frame_indices = ep_df['frame_index'].to_numpy(dtype=np.int64, copy=False)
            if frame_indices.size > 1 and np.any(frame_indices[1:] < frame_indices[:-1]):
                ep_df = ep_df.sort_values('frame_index').reset_index(drop=True)
            num_frames = len(ep_df)
            if num_frames == 0:
                continue
            break
        else:
            raise ValueError("所有 episode 均为空，无法加载")
        
        original_num_frames = num_frames
        explicit_window_bounds = None
        if self.temporal_sampling["enabled"] and "window_start" in episode:
            explicit_start = int(episode["window_start"])
            explicit_end = int(episode["window_end"])
            if not (0 <= explicit_start < explicit_end <= original_num_frames):
                raise ValueError(
                    f"invalid enumerated window [{explicit_start}, {explicit_end}) "
                    f"for episode {ep_idx} with {original_num_frames} frames"
                )
            explicit_window_bounds = (explicit_start, explicit_end)

        # Action-only explicit-window training needs only this small slice.
        # Slice before converting Arrow/Pandas list columns to dense NumPy;
        # otherwise every 30-frame sample repeatedly materializes its complete
        # (often ~2k-frame) source episode.
        extraction_df = ep_df
        extraction_is_explicit_window = bool(
            explicit_window_bounds is not None and not self.load_visual
        )
        if extraction_is_explicit_window:
            explicit_start, explicit_end = explicit_window_bounds
            extraction_df = ep_df.iloc[explicit_start:explicit_end]
        # Reuse the already selected rows.  The old path filtered the same
        # whole-shard DataFrame a second time through
        # _load_state_action_and_valid_masks().
        state_data, state_valid_mask, action_data, valid_mask = (
            self._extract_state_action_and_valid_masks(
                extraction_df,
                context=f"Episode {ep_idx}",
            )
        )
        geometry_full = self._load_camera_geometry_columns(extraction_df)
        sampling_plan = None
        if self.temporal_sampling["enabled"]:
            window_frames = int(self.temporal_sampling.get("window_action_frames", 0))
            window_duration = float(self.temporal_sampling.get("window_duration_seconds", 0.0))
            window_start = 0
            window_end = original_num_frames
            if explicit_window_bounds is not None:
                window_start, window_end = explicit_window_bounds
                # Explicit windows are the cache identity and use half-open
                # frame bounds [start, end).  They were already resolved from
                # duration/FPS while the temporal-window index was built.
                # Recomputing ``window_end`` from parquet float timestamps here
                # can shift it by one frame and make training disagree with the
                # offline precompute record for the exact same cache path.
            elif window_duration > 0.0:
                full_timestamps = ep_df["timestamp"].to_numpy() if "timestamp" in ep_df.columns else None
                source_fps = resolve_source_fps(
                    num_frames=original_num_frames,
                    timestamps=full_timestamps,
                    metadata_fps=self.meta_info.get("fps"),
                    fallback_fps=self.temporal_sampling["source_fps_fallback"],
                )
                if full_timestamps is not None and len(full_timestamps) > 1:
                    timestamp_values = np.asarray(full_timestamps, dtype=np.float64)
                    median_delta = float(np.median(np.diff(timestamp_values)))
                    last_exclusive = float(timestamp_values[-1] + median_delta)
                    candidates = np.nonzero(timestamp_values + window_duration <= last_exclusive + 1e-9)[0]
                    if candidates.size == 0:
                        raise ValueError(
                            f"Episode {ep_idx} is shorter than the required {window_duration:.3f}s window"
                        )
                    if bool(self.temporal_sampling.get("random_window", False)) and self.split == 'train':
                        window_start = int(candidates[random.randrange(candidates.size)])
                    else:
                        window_start = int(candidates[candidates.size // 2])
                    window_end = int(
                        np.searchsorted(
                            timestamp_values,
                            timestamp_values[window_start] + window_duration,
                            side="left",
                        )
                    )
                else:
                    required_source_frames = max(1, int(round(source_fps * window_duration)))
                    if original_num_frames < required_source_frames:
                        raise ValueError(
                            f"Episode {ep_idx} has {original_num_frames} frames, fewer than "
                            f"the {required_source_frames} required for {window_duration:.3f}s"
                        )
                    max_start = original_num_frames - required_source_frames
                    window_start = (
                        random.randint(0, max_start)
                        if bool(self.temporal_sampling.get("random_window", False)) and self.split == 'train'
                        else max_start // 2
                    )
                    window_end = window_start + required_source_frames
            elif window_frames > 0 and original_num_frames > window_frames:
                max_start = original_num_frames - window_frames
                if bool(self.temporal_sampling.get("random_window", False)) and self.split == 'train':
                    window_start = random.randint(0, max_start)
                else:
                    window_start = max_start // 2
                window_end = window_start + window_frames
            window_num_frames = window_end - window_start
            timestamps = (
                ep_df["timestamp"].to_numpy()[window_start:window_end]
                if "timestamp" in ep_df.columns
                else None
            )
            sampling_plan = build_temporal_sampling_plan(
                num_frames=window_num_frames,
                config=self.temporal_sampling,
                timestamps=timestamps,
                metadata_fps=self.meta_info.get("fps"),
            )
            local_action_indices = sampling_plan.action_indices
            if bool(self.temporal_sampling.get("causal_visual_context", False)):
                # Enumerated offline-cache windows use the compact episode
                # index and metadata FPS without opening parquet. Use the same
                # deterministic source here so cache generation and training
                # cannot disagree due to timestamp float rounding.
                full_timestamps = None
                sparse_indices = build_causal_visual_context_indices(
                    current_index=window_start,
                    num_frames=original_num_frames,
                    video_fps=float(self.temporal_sampling["video_fps"]),
                    timestamps=full_timestamps,
                    metadata_fps=self.meta_info.get("fps"),
                    fallback_fps=self.temporal_sampling["source_fps_fallback"],
                ).tolist()
            else:
                sparse_indices = (sampling_plan.video_indices + window_start).tolist()
            action_indices = local_action_indices + window_start
            if extraction_is_explicit_window:
                action_data = action_data[local_action_indices]
                valid_mask = valid_mask[local_action_indices]
                state_data = state_data[local_action_indices]
                state_valid_mask = state_valid_mask[local_action_indices]
            else:
                action_data = action_data[window_start:window_end][local_action_indices]
                valid_mask = valid_mask[window_start:window_end][local_action_indices]
                state_data = state_data[window_start:window_end][local_action_indices]
                state_valid_mask = state_valid_mask[window_start:window_end][local_action_indices]
            crop_start = window_start
            crop_end = window_end
            num_frames = int(local_action_indices.size)
        else:
            crop_start = 0
            crop_end = num_frames
            if self.max_episode_frames > 0 and num_frames > self.max_episode_frames:
                max_start = num_frames - self.max_episode_frames
                if self.random_crop_long_episodes and self.split == 'train':
                    crop_start = random.randint(0, max_start)
                else:
                    crop_start = max_start // 2
                crop_end = crop_start + self.max_episode_frames
                num_frames = crop_end - crop_start
            action_data = action_data[crop_start:crop_end]
            valid_mask = valid_mask[crop_start:crop_end]
            state_data = state_data[crop_start:crop_end]
            state_valid_mask = state_valid_mask[crop_start:crop_end]
            action_indices = np.arange(crop_start, crop_end, dtype=np.int64)
            # Legacy visual sampling: sparse_sample_rate <= 1 means every frame.
            sparse_indices = list(range(crop_start, crop_end, self._sample_step))

        geometry_tensors: Dict[str, torch.Tensor] = {}
        if geometry_full is not None:
            geometry_indices = (
                local_action_indices
                if extraction_is_explicit_window
                else action_indices
            )
            geometry_tensors = {
                key: torch.from_numpy(np.asarray(value)[geometry_indices].copy())
                for key, value in geometry_full.items()
            }

        if not self.load_visual:
            processed_action = self._process_episode_action(action_data, valid_mask)
            result = {
                'demo_action': torch.from_numpy(processed_action['action_norm'].copy()),
                'raw_action_abs': torch.from_numpy(processed_action['raw_action_abs'].copy()),
                'valid_mask': torch.from_numpy(processed_action['valid_mask'].copy()),
                'episode_length': int(action_data.shape[0]),
                'sampled_action_length': int(action_data.shape[0]),
                'sampled_action_indices': torch.as_tensor(action_indices, dtype=torch.long),
                'action_source': 'action',
                'data_schema': self.meta_info.get('data_schema'),
                'source_dataset_path': str(self.dataset_path.resolve()),
                'episode_index': int(episode['episode_index']),
                **geometry_tensors,
            }
            if self.stage == 'stage2':
                processed_state = make_processed_action_sample(
                    state_data,
                    state_valid_mask,
                    self.state_preprocess_stats,
                )
                result.update({
                    'demo_state': torch.from_numpy(processed_state['action_norm'].copy()),
                    'raw_state_abs': torch.from_numpy(processed_state['raw_action_abs'].copy()),
                    'state_valid_mask': torch.from_numpy(processed_state['valid_mask'].copy()),
                    'state_normalizer_stats': self.state_preprocess_stats,
                })
            if self.temporal_sampling["enabled"]:
                result.update({
                    'window_start': int(window_start),
                    'window_end': int(window_end),
                })
            equivalence_id = episode.get('equivalence_id', episode.get('equivalence_group_id'))
            if equivalence_id not in (None, ''):
                result['equivalence_id'] = f"{self.dataset_path.resolve()}::{equivalence_id}"
            return result

        if self.visual_feature_cache["enabled"]:
            features, vision_token_mask, camera_valid_tensor, cache_metadata = self._load_cached_vjepa_features(
                episode_index=episode["episode_index"],
                window_start=window_start if self.temporal_sampling["enabled"] else None,
                window_end=window_end if self.temporal_sampling["enabled"] else None,
                sampled_frame_indices=sparse_indices,
            )
            processed_action = self._process_episode_action(action_data, valid_mask)
            processed_state = make_processed_action_sample(
                state_data,
                state_valid_mask,
                self.state_preprocess_stats,
            )
            result = {
                'demo_vision_features': features,  # [V, T_token, P, D] 离线 V-JEPA 特征
                'visual_feature_kind': 'vjepa_precomputed',
                'vision_attention_mask': vision_token_mask,  # [T_token]
                'camera_valid_mask': camera_valid_tensor,  # [V]
                'camera_names': list(self.camera_names),
                'demo_action': torch.from_numpy(processed_action['action_norm'].copy()),  # [T, 324]
                'raw_action_abs': torch.from_numpy(processed_action['raw_action_abs'].copy()),
                'anchor_state': torch.from_numpy(processed_action['anchor_state'].copy()),
                'action_rel': torch.from_numpy(processed_action['action_rel'].copy()),
                'action_norm': torch.from_numpy(processed_action['action_norm'].copy()),
                'valid_mask': torch.from_numpy(processed_action['valid_mask'].copy()),  # [T, 324]
                'demo_state': torch.from_numpy(processed_state['action_norm'].copy()),
                'raw_state_abs': torch.from_numpy(processed_state['raw_action_abs'].copy()),
                'state_valid_mask': torch.from_numpy(processed_state['valid_mask'].copy()),
                'normalizer_stats': self.preprocess_stats,
                'state_normalizer_stats': self.state_preprocess_stats,
                'episode_length': num_frames,
                'original_episode_length': original_num_frames,
                'sampled_video_length': int(len(sparse_indices)),
                'sampled_video_indices': torch.as_tensor(sparse_indices, dtype=torch.long),
                'sampled_action_indices': torch.as_tensor(action_indices, dtype=torch.long),
                'sampled_visual_token_length': int(vision_token_mask.sum().item()),
                'sampled_action_length': int(action_data.shape[0]),
                'source_fps': float(
                    sampling_plan.source_fps
                    if sampling_plan is not None
                    else self.meta_info.get(
                        "fps",
                        self.temporal_sampling["source_fps_fallback"],
                    )
                ),
                'action_fps': float(
                    sampling_plan.action_fps
                    if sampling_plan is not None
                    else self.meta_info.get(
                        "fps",
                        self.temporal_sampling["source_fps_fallback"],
                    )
                ),
                'is_long_sample': bool(sampling_plan.is_long) if sampling_plan is not None else (
                    self.max_episode_frames > 0 and original_num_frames > self.max_episode_frames
                ),
                'source_dataset_path': str(self.dataset_path.resolve()),
                'episode_index': int(episode['episode_index']),
                'window_start': int(window_start),
                'window_end': int(window_end),
                'vjepa_cache_metadata': cache_metadata,
                'data_schema': self.meta_info.get('data_schema'),
                'action_source': 'action',
                **geometry_tensors,
            }
            equivalence_id = episode.get('equivalence_id', episode.get('equivalence_group_id'))
            if equivalence_id not in (None, ''):
                result['equivalence_id'] = f"{self.dataset_path.resolve()}::{equivalence_id}"

            if use_episode_cache:
                _put_lru(_PROCESS_EPISODE_CACHE, cache_key, result, _EPISODE_CACHE_MAX_SIZE)
            return result
                
        # 读取所有稀疏采样的多相机图像（保持 numpy 格式以便应用数据增强）
        ep_idx = episode['episode_index']
        use_video_cache = use_episode_cache
        images_by_camera: Dict[str, List[np.ndarray]] = {}
        camera_valid = []

        for camera_name in self.camera_names:
            images_np: List[np.ndarray] = []
            video_file, video_start_frame, video_end_frame = resolve_episode_video_source(
                self.dataset_path,
                episode,
                camera_name,
            )
            video_cache_key = (
                f"{video_file}::camera={camera_name}::sample_step={self._sample_step}"
                f"::video_interval={video_start_frame}:{video_end_frame}"
                f"::image_size={self.image_size}::crop={crop_start}:{crop_end}"
                f"::temporal_sampling={self.temporal_sampling}"
            )

            decoded_valid_camera = False
            cached_frames = _get_lru(_PROCESS_VIDEO_FRAME_CACHE, video_cache_key) if use_video_cache else None
            if cached_frames is not None:
                images_np = list(cached_frames)
                decoded_valid_camera = video_file.exists()
            else:
                vr = None
                if video_file.exists():
                    try:
                        # Keep reader construction and all decoding in one
                        # critical section; Decord/FFmpeg may otherwise abort
                        # the process when callers are ThreadPool workers.
                        _DECORD_DECODE_LOCK.acquire()
                        vr = VideoReader(str(video_file), ctx=cpu(0), num_threads=self.video_decode_threads)
                    except Exception as e:
                        if _DECORD_DECODE_LOCK.locked():
                            _DECORD_DECODE_LOCK.release()
                        print(f"警告: 无法打开视频文件 {video_file}: {e}")

                try:
                    if vr is not None and len(sparse_indices) > 0:
                        try:
                            physical_indices = [
                                video_start_frame + idx for idx in sparse_indices
                            ]
                            if (
                                video_end_frame is not None
                                and physical_indices[-1] >= video_end_frame
                            ):
                                raise IndexError(
                                    f"requested virtual frame {sparse_indices[-1]} outside "
                                    f"[{video_start_frame}, {video_end_frame})"
                                )
                            real_indices = [
                                min(idx, len(vr) - 1) for idx in physical_indices
                            ]
                            frames_batch = vr.get_batch(real_indices).asnumpy()  # [N, H, W, C]
                            images_np = [frames_batch[i] for i in range(len(real_indices))]
                            decoded_valid_camera = len(images_np) > 0
                        except Exception as e:
                            print(f"警告: 批量解码失败 {video_file}: {e}，回退到逐帧解码")
                            for frame_idx in sparse_indices:
                                try:
                                    real_idx = min(
                                        video_start_frame + frame_idx,
                                        len(vr) - 1,
                                    )
                                    frame_np = vr[real_idx].asnumpy()
                                    images_np.append(frame_np)
                                except Exception:
                                    images_np.append(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))
                            decoded_valid_camera = any(np.any(img) for img in images_np)
                    else:
                        for _ in sparse_indices:
                            images_np.append(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))
                finally:
                    if vr is not None:
                        _DECORD_DECODE_LOCK.release()

                if use_video_cache:
                    if len(images_np) == 0:
                        cached_np = np.zeros((0, self.image_size, self.image_size, 3), dtype=np.uint8)
                    elif all(img.shape[:2] == (self.image_size, self.image_size) for img in images_np):
                        cached_np = np.stack(images_np, axis=0)
                    else:
                        cached_np = resize_images_batch_vectorized(images_np, self.image_size)
                    _put_lru(_PROCESS_VIDEO_FRAME_CACHE, video_cache_key, cached_np.copy(), _VIDEO_CACHE_MAX_SIZE)
                    images_np = list(cached_np)

            images_by_camera[camera_name] = images_np
            camera_valid.append(bool(decoded_valid_camera))

        # ====== Episode级别数据增强（同时应用到所有相机图像和MANO数据） ======
        if self.augment and self.augmentor is not None:
            flattened_images = [
                img
                for camera_name in self.camera_names
                for img in images_by_camera[camera_name]
            ]
            flattened_images, action_data, valid_mask = self._apply_episode_augmentation_with_images(
                flattened_images, action_data, valid_mask, sparse_indices
            )
            offset = 0
            for camera_name in self.camera_names:
                count = len(images_by_camera[camera_name])
                images_by_camera[camera_name] = flattened_images[offset: offset + count]
                offset += count

        processed_action = self._process_episode_action(action_data, valid_mask)
        processed_state = make_processed_action_sample(
            state_data,
            state_valid_mask,
            self.state_preprocess_stats,
        )
        
        # ====== 图像尺寸统一（保持 uint8 以节省内存） ======
        # 旧数据可能是 224，DexJoCo/V-JEPA 路线可能是 384；同一个 batch
        # 必须在 collate 前统一到当前配置的 image_size。
        vision_by_camera = []
        for camera_name in self.camera_names:
            images_np = images_by_camera[camera_name]
            if len(images_np) == 0:
                vision_np = np.zeros((0, self.image_size, self.image_size, 3), dtype=np.uint8)
            elif all(img.shape[:2] == (self.image_size, self.image_size) for img in images_np):
                vision_np = np.stack(images_np, axis=0)
            else:
                vision_np = resize_images_batch_vectorized(images_np, self.image_size)
            vision_by_camera.append(vision_np)

        if vision_by_camera:
            vision_features_np = np.stack(vision_by_camera, axis=1)  # [T_sparse, V, H, W, 3]
        else:
            vision_features_np = np.zeros((0, 0, self.image_size, self.image_size, 3), dtype=np.uint8)
        
        # 转为 tensor 但保持 uint8，归一化延迟到 GPU 侧
        vision_features = torch.from_numpy(vision_features_np).permute(0, 1, 4, 2, 3)  # [T_sparse, V, 3, H, W] uint8
        camera_valid_tensor = torch.as_tensor(camera_valid, dtype=torch.bool)
        
        result = {
            'demo_vision_features': vision_features,  # [T_sparse, V, 3, H, W] uint8 tensor
            'camera_valid_mask': camera_valid_tensor,  # [V]
            'camera_names': list(self.camera_names),
            'demo_action': torch.from_numpy(processed_action['action_norm'].copy()),  # [T, 324]
            'raw_action_abs': torch.from_numpy(processed_action['raw_action_abs'].copy()),
            'anchor_state': torch.from_numpy(processed_action['anchor_state'].copy()),
            'action_rel': torch.from_numpy(processed_action['action_rel'].copy()),
            'action_norm': torch.from_numpy(processed_action['action_norm'].copy()),
            'valid_mask': torch.from_numpy(processed_action['valid_mask'].copy()),  # [T, 324]
            'demo_state': torch.from_numpy(processed_state['action_norm'].copy()),
            'raw_state_abs': torch.from_numpy(processed_state['raw_action_abs'].copy()),
            'state_valid_mask': torch.from_numpy(processed_state['valid_mask'].copy()),
            'normalizer_stats': self.preprocess_stats,
            'state_normalizer_stats': self.state_preprocess_stats,
            'episode_length': num_frames,  # 裁窗后的 episode 长度
            'original_episode_length': original_num_frames,
            'sampled_video_length': int(len(sparse_indices)),
            'sampled_video_indices': torch.as_tensor(sparse_indices, dtype=torch.long),
            'sampled_action_indices': torch.as_tensor(action_indices, dtype=torch.long),
            'sampled_action_length': int(action_data.shape[0]),
            'source_fps': float(
                sampling_plan.source_fps
                if sampling_plan is not None
                else self.meta_info.get(
                    "fps",
                    self.temporal_sampling["source_fps_fallback"],
                )
            ),
            'action_fps': float(
                sampling_plan.action_fps
                if sampling_plan is not None
                else self.meta_info.get(
                    "fps",
                    self.temporal_sampling["source_fps_fallback"],
                )
            ),
            'is_long_sample': bool(sampling_plan.is_long) if sampling_plan is not None else (
                self.max_episode_frames > 0 and original_num_frames > self.max_episode_frames
            ),
            'source_dataset_path': str(self.dataset_path.resolve()),
            'episode_index': int(episode['episode_index']),
            'data_schema': self.meta_info.get('data_schema'),
            'action_source': 'action',
            **geometry_tensors,
        }
        equivalence_id = episode.get('equivalence_id', episode.get('equivalence_group_id'))
        if equivalence_id not in (None, ''):
            result['equivalence_id'] = f"{self.dataset_path.resolve()}::{equivalence_id}"

        # ====== Episode 级缓存写入 ======
        # 缓存完整返回结果，后续访问直接返回，跳过所有 CPU 处理步骤
        if use_episode_cache:
            _put_lru(_PROCESS_EPISODE_CACHE, cache_key, result, _EPISODE_CACHE_MAX_SIZE)

        return result


class MultiLeRobotDataset(Dataset):
    """多数据集合并加载器
    
    重要：一个episode为一个样本
    """
    
    def __init__(
        self,
        dataset_paths: List[str],
        n_obs_steps: int = 64,
        sparse_sample_rate: int = 30,
        image_size: int = 224,
        split: str = 'train',
        val_ratio: float = 0.1,
        augment: bool = False,
        stage: str = 'stage1',  # 新增参数
        video_decode_threads: int = 1,
        max_episode_frames: int = 0,
        random_crop_long_episodes: bool = False,
        temporal_sampling: Optional[Dict] = None,
        camera_names: Optional[List[str]] = None,
        visual_feature_cache: Optional[Dict] = None,
    ):
        super().__init__()
        
        self.datasets = []
        total_episodes = 0
        for path in dataset_paths:
            if os.path.exists(path):
                ds = LeRobotDataset(
                    dataset_path=path,
                    n_obs_steps=n_obs_steps,
                    sparse_sample_rate=sparse_sample_rate,
                    image_size=image_size,
                    split=split,
                    val_ratio=val_ratio,
                    augment=augment,
                    stage=stage,
                    video_decode_threads=video_decode_threads,
                    max_episode_frames=max_episode_frames,
                    random_crop_long_episodes=random_crop_long_episodes,
                    temporal_sampling=temporal_sampling,
                    camera_names=camera_names,
                    visual_feature_cache=visual_feature_cache,
                )
                self.datasets.append(ds)
                num_episodes = len(ds)
                total_episodes += num_episodes
                print(f"加载数据集: {path}, {num_episodes} episodes")
        
        # 计算累积长度
        self.cumulative_sizes = [0]
        for ds in self.datasets:
            self.cumulative_sizes.append(self.cumulative_sizes[-1] + len(ds))
        
        print(f"MultiLeRobotDataset ({split}, {stage}): 总共 {total_episodes} episodes")
    
    def __len__(self):
        return self.cumulative_sizes[-1]
    
    def __getitem__(self, idx):
        # 找到对应的数据集
        for i, (start, end) in enumerate(zip(self.cumulative_sizes[:-1], self.cumulative_sizes[1:])):
            if start <= idx < end:
                return self.datasets[i][idx - start]
        
        # 如果超出范围，返回最后一个样本
        return self.datasets[-1][-1]


class DataCollatorForHumanDemo:
    """Stage-1数据整理器（动态 padding，样本间保持独立）
    
    将不同长度的episode padding到batch中的最大长度，支持batch_size > 1
    
    Args:
        pad_value: padding值（默认0.0）
    """
    
    def __init__(self, pad_value: float = 0.0, padding_side: str = "left"):
        self.pad_value = pad_value
        if padding_side not in {"left", "right"}:
            raise ValueError("padding_side must be 'left' or 'right'")
        self.padding_side = padding_side
    
    def __call__(self, instances):
        """
        对batch中的样本进行动态padding
        
        输入：
        - instances: List[Dict]，每个元素包含：
            - demo_vision_features: [T_sparse, 3, H, W] 或 [T_sparse, V, 3, H, W]
              raw video；若 visual_feature_kind=vjepa_precomputed，则为 [V, T_token, P, D]
            - demo_action: [T, 324]
            - valid_mask: [T, 324]
            - episode_length: int
        
        输出：
        - batch: Dict，包含：
            - demo_vision_features: [B, T_sparse_max, V_max, 3, H, W]
              或预计算 V-JEPA 特征 [B, V_max, T_token_max, P, D]
            - demo_action: [B, T_max, 324]
            - valid_mask: [B, T_max, 324]
            - episode_length: [B]
            - attention_mask: [B, T_max]  # 标记哪些位置是真实数据
            - vision_attention_mask: [B, T_sparse_max]  # 标记哪些视觉帧是真实数据
            - camera_valid_mask: [B, V_max]  # 标记哪些相机真实存在
        """
        batch_size = len(instances)
        
        precomputed_vision = [
            str(inst.get('visual_feature_kind', 'raw_video')) == 'vjepa_precomputed'
            for inst in instances
        ]
        if any(precomputed_vision) and not all(precomputed_vision):
            raise ValueError("不能在同一个 batch 中混用 raw_video 和 vjepa_precomputed 视觉输入")
        is_precomputed_vision = all(precomputed_vision)

        # 找到batch中的最大长度
        max_action_length = max(inst['demo_action'].shape[0] for inst in instances)
        first_vision = instances[0]['demo_vision_features']

        if is_precomputed_vision:
            if first_vision.dim() != 4:
                raise ValueError(
                    "vjepa_precomputed demo_vision_features must be [V,T_token,P,D], "
                    f"got {tuple(first_vision.shape)}"
                )
            max_vision_length = max(inst['demo_vision_features'].shape[1] for inst in instances)
            max_camera_count = max(inst['demo_vision_features'].shape[0] for inst in instances)
            _, _, patch_tokens, feature_dim = first_vision.shape
            padded_vision = torch.full(
                (batch_size, max_camera_count, max_vision_length, patch_tokens, feature_dim),
                self.pad_value,
                dtype=first_vision.dtype,
            )
        else:
            max_vision_length = max(inst['demo_vision_features'].shape[0] for inst in instances)
            max_camera_count = max(
                inst['demo_vision_features'].shape[1]
                if inst['demo_vision_features'].dim() == 5
                else 1
                for inst in instances
            )
            if first_vision.dim() == 5:
                _, _, C, H, W = first_vision.shape
            else:
                _, C, H, W = first_vision.shape
            padded_vision = torch.full(
                (batch_size, max_vision_length, max_camera_count, C, H, W),
                self.pad_value,
                dtype=first_vision.dtype,
            )
        action_dim = instances[0]['demo_action'].shape[1]
        
        # 初始化padded tensors
        padded_action = torch.full(
            (batch_size, max_action_length, action_dim),
            self.pad_value,
            dtype=instances[0]['demo_action'].dtype
        )
        padded_valid_mask = torch.zeros(
            (batch_size, max_action_length, action_dim),
            dtype=instances[0]['valid_mask'].dtype
        )
        sequence_debug_keys = [
            key for key in ('raw_action_abs', 'action_rel', 'action_norm')
            if key in instances[0]
        ]
        padded_debug_sequences = {
            key: torch.full(
                (batch_size, max_action_length, action_dim),
                self.pad_value,
                dtype=instances[0][key].dtype,
            )
            for key in sequence_debug_keys
        }
        attention_mask = torch.zeros(
            (batch_size, max_action_length),
            dtype=torch.bool
        )
        vision_attention_mask = torch.zeros(
            (batch_size, max_vision_length),
            dtype=torch.bool
        )
        camera_valid_mask = torch.zeros(
            (batch_size, max_camera_count),
            dtype=torch.bool
        )
        episode_lengths = torch.zeros(batch_size, dtype=torch.long)
        
        # 填充数据
        for i, instance in enumerate(instances):
            vision = instance['demo_vision_features']
            if is_precomputed_vision:
                if vision.dim() != 4:
                    raise ValueError(
                        "vjepa_precomputed demo_vision_features must be [V,T_token,P,D], "
                        f"got {tuple(vision.shape)}"
                    )
                camera_count = vision.shape[0]
                vision_len = vision.shape[1]
                if tuple(vision.shape[2:]) != tuple(first_vision.shape[2:]):
                    raise ValueError(
                        "同一 batch 内 V-JEPA patch/token 维度必须一致，"
                        f"got {tuple(vision.shape[2:])} vs {tuple(first_vision.shape[2:])}"
                    )
            else:
                if vision.dim() == 4:
                    vision = vision.unsqueeze(1)
                elif vision.dim() != 5:
                    raise ValueError(f"demo_vision_features must be [T,C,H,W] or [T,V,C,H,W], got {tuple(vision.shape)}")
                vision_len = vision.shape[0]
                camera_count = vision.shape[1]
            action_len = instance['demo_action'].shape[0]
            
            vision_slice = slice(0, vision_len) if self.padding_side == "right" else slice(-vision_len, None)
            action_slice = slice(0, action_len) if self.padding_side == "right" else slice(-action_len, None)
            if is_precomputed_vision:
                padded_vision[i, :camera_count, vision_slice] = vision
            else:
                padded_vision[i, vision_slice, :camera_count] = vision
            instance_vision_mask = instance.get('vision_attention_mask')
            if instance_vision_mask is None:
                vision_attention_mask[i, vision_slice] = True
            else:
                mask = torch.as_tensor(instance_vision_mask, dtype=torch.bool).reshape(-1)
                if mask.numel() != vision_len:
                    raise ValueError(
                        f"vision_attention_mask length {mask.numel()} does not match vision length {vision_len}"
                    )
                vision_attention_mask[i, vision_slice] = mask
            if 'camera_valid_mask' in instance:
                camera_valid = instance['camera_valid_mask'].to(dtype=torch.bool)
                camera_valid_mask[i, : min(camera_count, camera_valid.numel())] = camera_valid[:camera_count]
            else:
                camera_valid_mask[i, 0] = True

            # 每个样本仍占据独立 batch 行，绝不把两个 episode 拼成同一
            # 注意力序列；packing 仅决定一个微批包含哪些独立样本。
            padded_action[i, action_slice] = instance['demo_action']
            padded_valid_mask[i, action_slice] = instance['valid_mask']
            for key, padded_tensor in padded_debug_sequences.items():
                padded_tensor[i, action_slice] = instance[key]
            
            # 设置attention mask（标记真实数据位置）
            attention_mask[i, action_slice] = True
            
            # 记录原始长度
            episode_lengths[i] = instance['episode_length']
        
        batch = {
            'demo_vision_features': padded_vision,
            'demo_action': padded_action,               # [B, T_max, 324]
            'valid_mask': padded_valid_mask,            # [B, T_max, 324]
            'attention_mask': attention_mask,           # [B, T_max]
            'vision_attention_mask': vision_attention_mask,  # [B, T_sparse_max]
            'camera_valid_mask': camera_valid_mask,     # [B, V_max]
            'episode_length': episode_lengths,          # [B]
            'sample_count': torch.tensor(batch_size, dtype=torch.long),
            'vision_frame_utilization': vision_attention_mask.float().mean(),
            'camera_utilization': camera_valid_mask.float().mean(),
            'action_frame_utilization': attention_mask.float().mean(),
            'batch_max_video_frames': torch.tensor(max_vision_length, dtype=torch.long),
            'batch_max_action_frames': torch.tensor(max_action_length, dtype=torch.long),
            'batch_padded_video_frames': torch.tensor(batch_size * max_vision_length, dtype=torch.long),
            'batch_padded_action_frames': torch.tensor(batch_size * max_action_length, dtype=torch.long),
            'equivalence_ids': [instance.get('equivalence_id') for instance in instances],
            'task_ids': [instance.get('task_id') for instance in instances],
            'dataset_names': [instance.get('dataset_name') for instance in instances],
        }
        if is_precomputed_vision:
            batch['visual_feature_kind'] = 'vjepa_precomputed'
        if batch_size > 0:
            video_lengths = torch.as_tensor(
                [
                    inst['demo_vision_features'].shape[1]
                    if is_precomputed_vision
                    else inst['demo_vision_features'].shape[0]
                    for inst in instances
                ],
                dtype=torch.float32,
            )
            action_lengths = torch.as_tensor(
                [inst['demo_action'].shape[0] for inst in instances],
                dtype=torch.float32,
            )
            batch['batch_video_length_ratio'] = video_lengths.max() / video_lengths.min().clamp_min(1.0)
            batch['batch_action_length_ratio'] = action_lengths.max() / action_lengths.min().clamp_min(1.0)
        for key, dtype in (
            ('original_episode_length', torch.long),
            ('sampled_video_length', torch.long),
            ('sampled_visual_token_length', torch.long),
            ('sampled_action_length', torch.long),
            ('source_fps', torch.float32),
            ('action_fps', torch.float32),
            ('is_long_sample', torch.bool),
            ('episode_index', torch.long),
            ('window_start', torch.long),
            ('window_end', torch.long),
            ('source_index', torch.long),
            ('sample_id', torch.long),
        ):
            if key in instances[0]:
                batch[key] = torch.as_tensor([inst[key] for inst in instances], dtype=dtype)
        batch.update(padded_debug_sequences)
        if 'action_norm' not in batch:
            batch['action_norm'] = padded_action
        if 'anchor_state' in instances[0]:
            batch['anchor_state'] = torch.stack([inst['anchor_state'] for inst in instances])
        if 'normalizer_stats' in instances[0]:
            batch['normalizer_stats'] = instances[0]['normalizer_stats']
        return batch
