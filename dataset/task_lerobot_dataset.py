"""
任务级LeRobot数据集加载器

支持按任务组织的数据集加载，用于Stage-1和Stage-2训练
"""

import os
import json
import random
import re
import bisect
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional
from collections import OrderedDict, defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset.action_preprocessing import (
    fit_absolute_quantile_action_normalizer,
    load_action_normalizer_stats,
    require_action_normalizer_stats,
    resolve_action_normalizer_representation,
    validate_action_normalizer_stats,
)
from .lerobot_dataset import LeRobotDataset
from .global_episode_index import GlobalEpisodeIndex, load_or_build_global_episode_index


class _LazyTaskEpisodeIndex(Sequence):
    """Route a global sample index to a task without copying sample metadata."""

    def __init__(self, task_datasets: Dict[str, LeRobotDataset]) -> None:
        self.task_ids: List[str] = []
        self.task_datasets: List[LeRobotDataset] = []
        self.cumulative_sizes: List[int] = []
        total = 0
        for task_id, task_dataset in task_datasets.items():
            if len(task_dataset) == 0:
                continue
            self.task_ids.append(str(task_id))
            self.task_datasets.append(task_dataset)
            total += len(task_dataset)
            self.cumulative_sizes.append(total)

    def __len__(self) -> int:
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        position = int(index)
        if position < 0:
            position += len(self)
        if position < 0 or position >= len(self):
            raise IndexError(position)
        task_position = bisect.bisect_right(self.cumulative_sizes, position)
        previous = 0 if task_position == 0 else self.cumulative_sizes[task_position - 1]
        local_index = position - previous
        task_dataset = self.task_datasets[task_position]
        return {
            "task_id": self.task_ids[task_position],
            "task_dataset": task_dataset,
            "local_ep_idx": local_index,
            "global_ep_idx": position,
            "episode_data": task_dataset.episodes[local_index],
        }


class _CompactTaskRouteIndex(Sequence):
    """Spawn-safe task routing without one Python tuple per sample."""

    def __init__(self, task_ids: Sequence[str], cumulative_sizes: Sequence[int]) -> None:
        self.task_ids = tuple(str(value) for value in task_ids)
        self.cumulative_sizes = tuple(int(value) for value in cumulative_sizes)

    def __len__(self) -> int:
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def __getitem__(self, index):
        position = int(index)
        if position < 0:
            position += len(self)
        if position < 0 or position >= len(self):
            raise IndexError(position)
        task_position = bisect.bisect_right(self.cumulative_sizes, position)
        previous = 0 if task_position == 0 else self.cumulative_sizes[task_position - 1]
        return self.task_ids[task_position], position - previous


def _task_id_sort_key(task_id: str):
    """任务ID排序键：支持 HOI4D 的 task_C{c}_T{t} 和 task_C{c}_T{t}_N{n}。"""
    m = re.match(r"task_C(\d+)_T(\d+)(?:_N(\d+))?$", task_id)
    if m:
        n = int(m.group(3)) if m.group(3) is not None else -1
        return (int(m.group(1)), int(m.group(2)), n)
    return (0, task_id)  # 非 HOI4D 格式回退到字符串


def _filter_stale_coarse_hoi4d_tasks(task_list: List[str]) -> List[str]:
    """当同一 (C, T) 同时存在旧版粗粒度任务和新版带 N 的任务时，丢弃旧任务。

    背景：
    - 旧版 HOI4D 使用 `task_Cx_Ty`
    - 新版 HOI4D 使用 `task_Cx_Ty_Nz`
    若重转换时没有先清空输出目录，两套目录会并存，自动扫描会把旧目录也加载进来。
    """
    fine_prefixes = set()
    for task_id in task_list:
        match = re.match(r"task_C(\d+)_T(\d+)_N(\d+)$", task_id)
        if match:
            fine_prefixes.add(f"task_C{match.group(1)}_T{match.group(2)}")

    if not fine_prefixes:
        return task_list

    filtered = []
    dropped = []
    for task_id in task_list:
        if task_id in fine_prefixes:
            dropped.append(task_id)
            continue
        filtered.append(task_id)

    if dropped:
        print(
            "⚠️  检测到 HOI4D 旧版粗粒度任务目录与新版目录并存，"
            f"已自动忽略旧任务: {', '.join(sorted(dropped)[:8])}"
            + (" ..." if len(dropped) > 8 else "")
        )
    return filtered


def _looks_like_lerobot_task_dir(path: Path) -> bool:
    return (path / "meta" / "info.json").is_file() and (path / "data").is_dir()


class TaskLeRobotDataset(Dataset):
    """支持任务级组织的LeRobot数据集加载器
    
    新增功能:
    - 自动扫描所有任务子目录
    - 支持按任务过滤episode
    - 支持同任务episode采样(Stage-2交叉组合)
    
    数据组织结构:
    dataset_path/
    ├── task_grasp_cube/
    │   ├── meta/info.json
    │   ├── data/
    │   └── videos/
    ├── task_pour_water/
    │   └── ...
    └── dataset_meta.json
    
    Args:
        dataset_path: 数据集根目录路径
        task_filter: 仅加载指定任务（可选）
        n_obs_steps: 旧版观测窗口长度
        sparse_sample_rate: 视觉稀疏采样率；0 或 1 表示不稀疏采样，逐帧输入
        image_size: 图像尺寸
        split: 'train' 或 'val'
        val_ratio: 验证集比例
        stage: 训练阶段 ('stage1', 'stage2', 'stage3')
        video_cache_size: 视频帧缓存大小（默认512）
        parquet_cache_size: parquet文件缓存大小（默认20）
    """
    
    def __init__(
        self,
        dataset_path: str,
        task_filter: Optional[List[str]] = None,
        n_obs_steps: int = 64,
        min_episode_frames: Optional[int] = None,
        sparse_sample_rate: int = 30,
        image_size: int = 224,
        split: str = 'train',
        val_ratio: float = 0.1,
        stage: str = 'stage1',
        augment: bool = False,  # 数据增强参数
        augmentation_config: Optional[Dict] = None,  # 数据增强配置
        split_by_task: bool = False,  # 新增：是否按任务级别划分（而非episode级别）
        task_split_file: Optional[str] = None,  # 新增：任务划分文件路径
        video_cache_size: int = 512,  # 视频帧缓存大小
        parquet_cache_size: int = 20,  # parquet文件缓存大小
        episode_cache_size: int = 500,  # episode完整返回值缓存大小
        video_decode_threads: int = 1,  # decord 每个 VideoReader 的 CPU 解码线程数
        max_episode_frames: int = 0,  # Stage-1 长 episode 裁窗上限；0 表示不裁
        max_episode_duration_seconds: float = 0.0,  # 0 表示不过滤源 episode 时长
        include_max_episode_duration: bool = True,
        random_crop_long_episodes: bool = False,  # 训练集长 episode 是否随机裁窗
        temporal_sampling: Optional[Dict] = None,  # v2 Stage-1 动态 FPS 采样
        camera_names: Optional[List[str]] = None,  # 多相机标准槽位
        visual_feature_cache: Optional[Dict] = None,  # 离线 V-JEPA 特征缓存
        preprocess_stats: Optional[Dict[str, np.ndarray]] = None,  # 全局统计量（Stage-2使用）
        statistics_path: Optional[str] = None,  # 显式 action normalizer JSON 路径
        state_preprocess_stats: Optional[Dict[str, np.ndarray]] = None,
        state_statistics_path: Optional[str] = None,
        action_normalizer_representation: str = "absolute_d324",
        auto_fit_normalizer: bool = True,  # 未提供统计文件时是否从当前 split 自动拟合
        normalizer_max_samples: int = 200_000,
        required_data_schema: Optional[str] = None,
        max_episodes_per_task: int = 0,
        episode_limit_mode: str = "first",
        episode_limit_seed: int = 42,
        index_build_workers: int = 0,
        compact_spawn_state: bool = True,
        worker_task_cache_size: int = 0,
        source_kind_filter: Optional[List[str]] = None,
        task_normalizer: Optional[Dict[str, Any]] = None,
        require_explicit_action: bool = False,
        load_visual: bool = True,
        lazy_episode_index: bool = False,
        lazy_temporal_windows: bool = False,
        global_episode_index: Optional[bool] = None,
        global_episode_index_cache_dir: Optional[str] = None,
    ):
        super().__init__()
        self.dataset_path = Path(dataset_path)
        self.task_filter = task_filter
        self.n_obs_steps = n_obs_steps
        self.min_episode_frames = min_episode_frames
        self.sparse_sample_rate = sparse_sample_rate
        self.image_size = image_size
        self.split = split
        self.val_ratio = val_ratio
        self.stage = stage
        self.augment = augment
        self.augmentation_config = augmentation_config or {}
        self.split_by_task = split_by_task  # 任务级别划分标志
        self.task_split_file = task_split_file  # 任务划分文件路径
        self.video_cache_size = video_cache_size
        self.parquet_cache_size = parquet_cache_size
        self.episode_cache_size = int(episode_cache_size)
        self.video_decode_threads = max(1, int(video_decode_threads))
        self.max_episode_frames = max(0, int(max_episode_frames or 0))
        self.max_episode_duration_seconds = max(
            0.0, float(max_episode_duration_seconds or 0.0)
        )
        self.include_max_episode_duration = bool(include_max_episode_duration)
        self.random_crop_long_episodes = bool(random_crop_long_episodes)
        self.temporal_sampling = dict(temporal_sampling or {})
        self.camera_names = list(camera_names) if camera_names is not None else None
        self.visual_feature_cache = dict(visual_feature_cache or {})
        self.statistics_path = statistics_path
        self.state_statistics_path = state_statistics_path
        self.action_normalizer_representation = resolve_action_normalizer_representation(
            action_normalizer_representation
        )
        self.auto_fit_normalizer = auto_fit_normalizer
        self.normalizer_max_samples = int(normalizer_max_samples)
        self.required_data_schema = str(required_data_schema) if required_data_schema else None
        self.max_episodes_per_task = max(0, int(max_episodes_per_task or 0))
        self.episode_limit_mode = str(episode_limit_mode).strip().lower()
        self.episode_limit_seed = int(episode_limit_seed)
        self.index_build_workers = max(0, int(index_build_workers or 0))
        self.compact_spawn_state = bool(compact_spawn_state)
        self.worker_task_cache_size = max(0, int(worker_task_cache_size or 0))
        self.source_kind_filter = source_kind_filter
        self.require_explicit_action = bool(require_explicit_action)
        self.load_visual = bool(load_visual)
        self.lazy_episode_index = bool(lazy_episode_index)
        self.lazy_temporal_windows = bool(lazy_temporal_windows)
        self.global_episode_index_enabled = (
            self.lazy_episode_index
            if global_episode_index is None
            else bool(global_episode_index)
        )
        self.global_episode_index_cache_dir = global_episode_index_cache_dir
        self._global_episode_index: GlobalEpisodeIndex | None = None
        self.task_normalizer = dict(task_normalizer or {})
        self.task_normalizer_enabled = bool(self.task_normalizer.get("enabled", False))
        self.task_action_normalizer_filename = str(
            self.task_normalizer.get(
                "action_filename", "action_normalizer_absolute_d324_v1.json"
            )
        )
        self.task_state_normalizer_filename = str(
            self.task_normalizer.get(
                "state_filename", "state_normalizer_absolute_d324_v1.json"
            )
        )
        self._compact_worker_state = False
        self._compact_episode_routes: Sequence | None = None
        self._worker_task_datasets: OrderedDict[str, LeRobotDataset] = OrderedDict()
        if preprocess_stats is not None:
            self.preprocess_stats = validate_action_normalizer_stats(preprocess_stats)
        elif statistics_path:
            self.preprocess_stats = load_action_normalizer_stats(
                self._resolve_project_path(statistics_path)
            )
        else:
            self.preprocess_stats = None
        if state_preprocess_stats is not None:
            self.state_preprocess_stats = validate_action_normalizer_stats(state_preprocess_stats)
        elif state_statistics_path:
            self.state_preprocess_stats = load_action_normalizer_stats(
                self._resolve_project_path(state_statistics_path)
            )
        else:
            self.state_preprocess_stats = None
        
        # 设置每个 DataLoader worker 进程内的缓存上限。
        from dataset.lerobot_dataset import set_episode_cache_size, set_parquet_cache_size, set_video_cache_size

        set_video_cache_size(video_cache_size)
        set_episode_cache_size(self.episode_cache_size)
        set_parquet_cache_size(parquet_cache_size)
        
        # 加载数据集级元数据
        self.dataset_meta = self._load_dataset_meta()
        
        # 扫描所有任务目录
        self.task_datasets = self._load_task_datasets()

        if self.task_normalizer_enabled:
            self.preprocess_stats_by_task = {
                task_id: task_ds.preprocess_stats
                for task_id, task_ds in self.task_datasets.items()
            }
            self.state_preprocess_stats_by_task = {
                task_id: task_ds.state_preprocess_stats
                for task_id, task_ds in self.task_datasets.items()
            }
        elif self.preprocess_stats is None and self.auto_fit_normalizer and self.task_datasets:
            fitted_action_stats = fit_absolute_quantile_action_normalizer(
                    self.iter_raw_action_blocks(),
                    max_samples=self.normalizer_max_samples,
                    source=f"{self.dataset_path.name}:{self.split}",
            )
            fitted_action_stats["semantic_field"] = "action"
            self.set_action_normalizer_stats(fitted_action_stats, source="task_auto_fit")
        elif self.preprocess_stats is not None:
            self.set_action_normalizer_stats(self.preprocess_stats, source="task_shared")
        if self.state_preprocess_stats is None and self.auto_fit_normalizer and self.task_datasets:
            fitted_state_stats = fit_absolute_quantile_action_normalizer(
                    self.iter_raw_state_blocks(),
                    max_samples=self.normalizer_max_samples,
                    source=f"{self.dataset_path.name}:{self.split}:state",
            )
            fitted_state_stats["semantic_field"] = "state"
            self.set_state_normalizer_stats(fitted_state_stats, source="task_auto_fit_state")
        elif self.state_preprocess_stats is not None:
            self.set_state_normalizer_stats(self.state_preprocess_stats, source="task_shared_state")
        if self.required_data_schema and not self.task_normalizer_enabled:
            expected = [("action", self.preprocess_stats)]
            if self.stage == "stage2":
                expected.append(("state", self.state_preprocess_stats))
            for semantic_field, stats in expected:
                if stats is None and self.stage != "stage2":
                    continue
                actual = None if stats is None else stats.get("semantic_field")
                if actual != semantic_field:
                    raise ValueError(
                        f"{self.dataset_path} 的 {semantic_field} normalizer semantic_field="
                        f"{actual!r}，期望 {semantic_field!r}。请重新计算统计文件。"
                    )
        
        # 构建episode索引(支持任务级查询)
        self.episodes, self.task_to_episodes = self._build_episode_index()
        
        print(f"TaskLeRobotDataset ({self.dataset_path.name}, {split}, {stage}):")
        if task_split_file:
            print(f"  划分方式: 从文件加载 ({task_split_file})")
        else:
            print(f"  划分方式: {'任务级别' if split_by_task else 'Episode级别'}")
        print(f"  总任务数: {len(self.task_datasets)}")
        print(f"  总Episodes数: {len(self.episodes)}")

    def _resolve_project_path(self, path_like: str | Path) -> Path:
        path = Path(path_like).expanduser()
        if path.is_absolute():
            return path.resolve()
        project_root = Path(__file__).resolve().parent.parent
        return (project_root / path).resolve()

    def iter_raw_action_blocks(self):
        for task_ds in self.task_datasets.values():
            yield from task_ds.iter_raw_action_blocks()

    def iter_raw_state_blocks(self):
        for task_ds in self.task_datasets.values():
            yield from task_ds.iter_raw_state_blocks()

    def set_action_normalizer_stats(self, stats: Dict[str, np.ndarray], *, source: str = "provided") -> None:
        self.preprocess_stats = validate_action_normalizer_stats(stats)
        require_action_normalizer_stats(
            self.preprocess_stats,
            representation=self.action_normalizer_representation,
            stats_path=source,
        )
        for task_ds in self.task_datasets.values():
            task_ds.set_action_normalizer_stats(self.preprocess_stats, source=source)

    def set_state_normalizer_stats(self, stats: Dict[str, np.ndarray], *, source: str = "provided") -> None:
        self.state_preprocess_stats = validate_action_normalizer_stats(stats)
        require_action_normalizer_stats(
            self.state_preprocess_stats,
            representation="absolute_d324",
            stats_path=source,
        )
        for task_ds in self.task_datasets.values():
            task_ds.set_state_normalizer_stats(self.state_preprocess_stats, source=source)
    
    def _load_dataset_meta(self) -> Dict:
        """加载数据集级元数据"""
        meta_path = self.dataset_path / "dataset_meta.json"
        if meta_path.exists():
            try:
                with open(meta_path, 'r') as f:
                    return json.load(f)
            except json.JSONDecodeError as e:
                print(f"警告: 无法解析 {meta_path}: {e}; 将自动扫描任务目录")
                return {"task_list": []}
        else:
            print(f"警告: 未找到dataset_meta.json，将自动扫描任务目录")
            return {"task_list": []}
    
    def _load_task_datasets(self) -> Dict[str, LeRobotDataset]:
        """加载所有任务子目录
        
        支持三种划分模式：
        1. 从划分文件加载（优先）：从预生成的task_split_file加载train/val任务
        2. Episode级别划分（默认）：每个任务内部划分train/val episodes
        3. 任务级别划分（split_by_task=True）：随机选择10%的完整任务作为验证集
        """
        task_datasets = {}
        
        # 优先从划分文件加载（如果指定）
        if self.task_split_file:
            task_list = self._load_task_list_from_split_file()
        else:
            # 从元数据获取任务列表
            if self.dataset_meta.get('task_list'):
                task_list = [t['task_id'] for t in self.dataset_meta['task_list']]
            else:
                # 自动扫描（按自然序排序：task_C1_T1 在 task_C12_T1 前）
                raw = [
                    d.name for d in self.dataset_path.iterdir()
                    if d.is_dir() and (d.name.startswith('task_') or _looks_like_lerobot_task_dir(d))
                ]
                task_list = sorted(raw, key=_task_id_sort_key)

            task_list = _filter_stale_coarse_hoi4d_tasks(task_list)
            
            # 应用任务级别划分（如果启用）
            if self.split_by_task and len(task_list) > 0:
                task_list = self._apply_task_level_split(task_list)
        
        print(f"加载 {len(task_list)} 个任务...")
        
        # 加载每个任务
        total_episodes = 0
        failed_tasks = []
        missing_task_dirs = []
        
        selected_task_ids = [
            task_id
            for task_id in task_list
            if not self.task_filter or task_id in self.task_filter
        ]

        if self.global_episode_index_enabled and selected_task_ids:
            try:
                self._global_episode_index = load_or_build_global_episode_index(
                    self.dataset_path,
                    selected_task_ids,
                    cache_dir=self.global_episode_index_cache_dir,
                )
                print(
                    "  全局 mmap episode 索引: "
                    f"{self._global_episode_index.index_dir}"
                )
            except Exception as exc:
                self._global_episode_index = None
                print(f"⚠️  全局 mmap episode 索引不可用，回退每任务 JSON: {exc}")

        def load_task(task_id: str):
            task_path = self.dataset_path / task_id
            if not task_path.exists():
                return task_id, None, None, task_id

            try:
                task_ds = self._create_task_dataset(task_id)
                return task_id, task_ds, None, None
            except Exception as e:
                return task_id, None, f"{task_id}: {e}", None

        if self.index_build_workers > 1 and len(selected_task_ids) > 1:
            worker_count = min(self.index_build_workers, len(selected_task_ids))
            print(f"  Episode 索引并行加载: workers={worker_count}")
            with ThreadPoolExecutor(
                max_workers=worker_count,
                thread_name_prefix="episode-index",
            ) as executor:
                results = executor.map(load_task, selected_task_ids)
                for task_id, task_ds, failure, missing in results:
                    if task_ds is not None:
                        task_datasets[task_id] = task_ds
                        total_episodes += len(task_ds)
                    elif failure is not None:
                        failed_tasks.append(failure)
                    elif missing is not None:
                        missing_task_dirs.append(missing)
        else:
            for task_id in selected_task_ids:
                _, task_ds, failure, missing = load_task(task_id)
                if task_ds is not None:
                    task_datasets[task_id] = task_ds
                    total_episodes += len(task_ds)
                elif failure is not None:
                    failed_tasks.append(failure)
                elif missing is not None:
                    missing_task_dirs.append(missing)
        
        # 汇总输出
        print(f"✅ 成功加载 {len(task_datasets)} 个任务, 共 {total_episodes} episodes")
        if failed_tasks:
            print(f"⚠️  {len(failed_tasks)} 个任务加载失败")
            for failure in failed_tasks[:5]:  # 只显示前5个失败
                print(f"   - {failure}")
            if len(failed_tasks) > 5:
                print(f"   ... 以及其他 {len(failed_tasks)-5} 个任务")
        if missing_task_dirs:
            print(
                f"⚠️  {len(missing_task_dirs)} 个任务在 {self.dataset_path.name} 中不存在，"
                "已被跳过。当前 split 文件与 processed_data 目录可能不匹配。"
            )
            print(f"   例如: {missing_task_dirs[:5]}")
        
        return task_datasets

    def _create_task_dataset(self, task_id: str) -> LeRobotDataset:
        """Build one task dataset; workers call this lazily after spawn."""
        task_path = self.dataset_path / task_id
        load_full_task_episodes = bool(self.task_split_file) or self.split_by_task
        task_split = "train" if load_full_task_episodes else self.split
        task_val_ratio = 0.0 if load_full_task_episodes else self.val_ratio
        task_action_stats_path = None
        task_state_stats_path = None
        task_preprocess_stats = self.preprocess_stats
        task_state_preprocess_stats = self.state_preprocess_stats
        if self.task_normalizer_enabled:
            task_action_stats_path = task_path / "meta" / self.task_action_normalizer_filename
            task_state_stats_path = task_path / "meta" / self.task_state_normalizer_filename
            task_preprocess_stats = None
            task_state_preprocess_stats = None
        provided_episode_index = (
            self._global_episode_index.task(task_id)
            if self._global_episode_index is not None
            else None
        )
        return LeRobotDataset(
            dataset_path=str(task_path),
            n_obs_steps=self.n_obs_steps,
            min_episode_frames=self.min_episode_frames,
            sparse_sample_rate=self.sparse_sample_rate,
            image_size=self.image_size,
            split=task_split,
            val_ratio=task_val_ratio,
            stage=self.stage,
            augment=self.augment,
            augmentation_config=self.augmentation_config,
            verbose=False,
            preprocess_stats=task_preprocess_stats,
            statistics_path=task_action_stats_path,
            state_preprocess_stats=task_state_preprocess_stats,
            state_statistics_path=task_state_stats_path,
            action_normalizer_representation=self.action_normalizer_representation,
            auto_fit_normalizer=False,
            normalizer_max_samples=self.normalizer_max_samples,
            disable_episode_split=load_full_task_episodes,
            video_decode_threads=self.video_decode_threads,
            max_episode_frames=self.max_episode_frames,
            max_episode_duration_seconds=self.max_episode_duration_seconds,
            include_max_episode_duration=self.include_max_episode_duration,
            random_crop_long_episodes=self.random_crop_long_episodes,
            temporal_sampling=self.temporal_sampling,
            camera_names=self.camera_names,
            visual_feature_cache=self.visual_feature_cache,
            required_data_schema=self.required_data_schema,
            max_episodes=self.max_episodes_per_task,
            episode_limit_mode=self.episode_limit_mode,
            episode_limit_seed=self.episode_limit_seed,
            source_kind_filter=self.source_kind_filter,
            require_explicit_action=self.require_explicit_action,
            load_visual=self.load_visual,
            lazy_temporal_windows=self.lazy_temporal_windows,
            episode_index=provided_episode_index,
        )
    
    def _apply_task_level_split(self, task_list: List[str]) -> List[str]:
        """应用任务级别划分
        
        随机选择val_ratio比例的任务作为验证集/训练集
        
        Args:
            task_list: 所有任务ID列表
            
        Returns:
            划分后的任务ID列表（根据self.split返回train或val任务）
        """
        import random
        random.seed(42)  # 固定随机种子保证可复现
        
        # 打乱任务顺序
        shuffled_tasks = task_list.copy()
        random.shuffle(shuffled_tasks)
        
        # 计算验证集任务数（向上取整）
        import math
        val_size = math.ceil(len(shuffled_tasks) * self.val_ratio)
        val_size = max(1, min(val_size, len(shuffled_tasks) - 1))  # 至少1个，但不能全部
        
        val_tasks = shuffled_tasks[:val_size]
        train_tasks = shuffled_tasks[val_size:]
        
        print(f"任务级别划分: 总任务={len(task_list)}, 训练任务={len(train_tasks)}, 验证任务={len(val_tasks)}")
        
        if self.split == 'train':
            return train_tasks
        else:
            return val_tasks
    
    def _load_task_list_from_split_file(self) -> List[str]:
        """从划分文件加载任务列表
        
        Returns:
            当前split（train/val）对应的任务ID列表
        """
        import json
        
        split_file = Path(self.task_split_file)
        
        # 如果指定的是目录，尝试查找对应数据集的划分文件
        if split_file.is_dir():
            dataset_name = self.dataset_path.name
            split_file = split_file / f"{dataset_name}_task_split.json"
        
        if not split_file.exists():
            raise FileNotFoundError(f"任务划分文件不存在: {split_file}")
        
        with open(split_file, 'r', encoding='utf-8') as f:
            split_data = json.load(f)
        
        # 根据当前split返回对应的任务列表
        if self.split == 'train':
            task_list = split_data.get('train_tasks', [])
        else:
            task_list = split_data.get('val_tasks', [])
        
        print(f"从划分文件加载: {split_file}")
        print(f"  {self.split}集任务数: {len(task_list)}")
        
        return task_list
    
    def _build_episode_index(self) -> tuple:
        """构建episode索引(支持任务级查询)
        
        Returns:
            episodes: List[Dict] 所有episode信息
            task_to_episodes: Dict[task_id, List[ep_idx]] 任务到episode索引的映射
        """
        if self.lazy_episode_index:
            episodes = _LazyTaskEpisodeIndex(self.task_datasets)
            task_to_episodes = {}
            previous = 0
            for task_id, task_dataset in self.task_datasets.items():
                stop = previous + len(task_dataset)
                task_to_episodes[task_id] = range(previous, stop)
                previous = stop
            return episodes, task_to_episodes

        episodes = []
        task_to_episodes = defaultdict(list)
        
        for task_id, task_ds in self.task_datasets.items():
            task_start_idx = len(episodes)
            
            for ep_idx, ep in enumerate(task_ds.episodes):
                global_ep_idx = len(episodes)
                episode_info = {
                    'task_id': task_id,
                    'task_dataset': task_ds,
                    'local_ep_idx': ep_idx,  # 在任务内的索引
                    'global_ep_idx': global_ep_idx,  # 全局索引
                    'episode_data': ep,
                }
                episodes.append(episode_info)
                task_to_episodes[task_id].append(global_ep_idx)
        
        return episodes, dict(task_to_episodes)
    
    def __len__(self):
        return len(self.episodes)

    def __getstate__(self):
        """Send a compact routing table to spawn workers instead of all task objects."""
        state = self.__dict__.copy()
        if not self.compact_spawn_state:
            return state
        routes = self._compact_episode_routes
        if routes is None:
            if isinstance(self.episodes, _LazyTaskEpisodeIndex):
                routes = _CompactTaskRouteIndex(
                    self.episodes.task_ids,
                    self.episodes.cumulative_sizes,
                )
            else:
                routes = tuple(
                    (str(ep_info["task_id"]), int(ep_info["local_ep_idx"]))
                    for ep_info in self.episodes
                )
            # DataLoader serializes the dataset once per spawn worker. Cache the
            # immutable routes so the main process does not rebuild them 16 times.
            self._compact_episode_routes = routes
        state["task_datasets"] = {}
        state["episodes"] = routes
        state["_compact_episode_routes"] = routes
        state["_compact_worker_state"] = True
        state["_worker_task_datasets"] = OrderedDict()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if not hasattr(self, "_worker_task_datasets"):
            self._worker_task_datasets = OrderedDict()

    def _get_worker_task_dataset(self, task_id: str) -> LeRobotDataset:
        task_dataset = self._worker_task_datasets.get(task_id)
        if task_dataset is not None:
            self._worker_task_datasets.move_to_end(task_id)
            return task_dataset
        task_dataset = self._create_task_dataset(task_id)
        self._worker_task_datasets[task_id] = task_dataset
        self._worker_task_datasets.move_to_end(task_id)
        if self.worker_task_cache_size > 0:
            while len(self._worker_task_datasets) > self.worker_task_cache_size:
                self._worker_task_datasets.popitem(last=False)
        return task_dataset
    
    def __getitem__(self, idx):
        """获取episode数据"""
        ep_info = self.episodes[idx]
        if self._compact_worker_state:
            task_id, local_idx = ep_info
            task_ds = self._get_worker_task_dataset(task_id)
        else:
            task_id = ep_info['task_id']
            task_ds = ep_info['task_dataset']
            local_idx = ep_info['local_ep_idx']
        
        # 从对应的任务数据集获取数据
        data = task_ds[local_idx]
        
        # 添加任务信息
        data['task_id'] = task_id
        
        return data
    
    def get_same_task_episodes(self, episode_idx: int) -> List[int]:
        """获取同一任务的所有episode索引(用于Stage-2交叉组合)
        
        Args:
            episode_idx: episode全局索引
        
        Returns:
            same_task_indices: 同任务的所有episode索引列表
        """
        ep_info = self.episodes[episode_idx]
        task_id = ep_info[0] if self._compact_worker_state else ep_info['task_id']
        return self.task_to_episodes[task_id]
    
    def get_task_list(self) -> List[str]:
        """获取所有任务ID列表"""
        return list(self.task_datasets.keys())
    
    def get_task_info(self, task_id: str) -> Dict:
        """获取任务信息"""
        if task_id not in self.task_datasets:
            return None
        
        task_ds = self.task_datasets[task_id]
        return {
            'task_id': task_id,
            'num_episodes': len(task_ds),
            'episodes_indices': self.task_to_episodes[task_id]
        }

    def get_sample_length_records(self) -> List[Dict[str, float | int | bool | str]]:
        """按全局 episode 顺序返回采样后长度和任务来源信息。"""
        records: List[Dict[str, float | int | bool | str]] = []
        for ep_info in self.episodes:
            task_dataset = ep_info["task_dataset"]
            record = dict(task_dataset.estimate_sample_lengths(ep_info["episode_data"]))
            task_id = str(ep_info["task_id"])
            record["task_id"] = task_id
            record["source_key"] = task_id
            record["episode_index"] = int(ep_info["episode_data"].get("episode_index", -1))
            records.append(record)
        return records


class MultiTaskLeRobotDataset(Dataset):
    """多数据集任务级合并加载器
    
    支持同时加载多个数据集，每个数据集可能包含多个任务
    """
    
    def __init__(
        self,
        dataset_paths: List[str | Dict[str, Any]],
        task_filter: Optional[List[str]] = None,
        n_obs_steps: int = 64,
        sparse_sample_rate: int = 30,
        image_size: int = 224,
        split: str = 'train',
        val_ratio: float = 0.1,
        stage: str = 'stage1',
        augment: bool = False,  # 数据增强参数
        augmentation_config: Optional[Dict] = None,  # 数据增强配置
        split_by_task: bool = False,  # 新增：是否按任务级别划分
        task_split_file: Optional[str] = None,  # 新增：任务划分文件路径
        video_cache_size: int = 512,  # 视频帧缓存大小
        parquet_cache_size: int = 20,  # parquet文件缓存大小
        episode_cache_size: int = 500,  # episode完整返回值缓存大小
        video_decode_threads: int = 1,  # decord 每个 VideoReader 的 CPU 解码线程数
        max_episode_frames: int = 0,  # Stage-1 长 episode 裁窗上限；0 表示不裁
        max_episode_duration_seconds: float = 0.0,
        include_max_episode_duration: bool = True,
        random_crop_long_episodes: bool = False,  # 训练集长 episode 是否随机裁窗
        temporal_sampling: Optional[Dict] = None,  # v2 Stage-1 动态 FPS 采样
        camera_names: Optional[List[str]] = None,  # 多相机标准槽位
        visual_feature_cache: Optional[Dict] = None,  # 离线 V-JEPA 特征缓存
        preprocess_stats: Optional[Dict[str, np.ndarray]] = None,  # 全局统计量
        statistics_path: Optional[str] = None,  # 显式 action normalizer JSON 路径
        state_preprocess_stats: Optional[Dict[str, np.ndarray]] = None,
        state_statistics_path: Optional[str] = None,
        action_normalizer_representation: str = "absolute_d324",
        auto_fit_normalizer: bool = True,  # 未提供统计文件时是否从当前 split 自动拟合
        normalizer_max_samples: int = 200_000,
        required_data_schema: Optional[str] = None,
        index_build_workers: int = 0,
        compact_spawn_state: bool = True,
        worker_task_cache_size: int = 0,
        source_kind_filter: Optional[List[str]] = None,
        require_explicit_action: bool = False,
        load_visual: bool = True,
        lazy_episode_index: bool = False,
        lazy_temporal_windows: bool = False,
        global_episode_index: Optional[bool] = None,
        global_episode_index_cache_dir: Optional[str] = None,
    ):
        super().__init__()
        
        self.datasets = []
        self.dataset_names = []
        self.split = split
        self.statistics_path = statistics_path
        self.state_statistics_path = state_statistics_path
        self.action_normalizer_representation = resolve_action_normalizer_representation(
            action_normalizer_representation
        )
        self.auto_fit_normalizer = auto_fit_normalizer
        self.normalizer_max_samples = int(normalizer_max_samples)
        self.required_data_schema = str(required_data_schema) if required_data_schema else None
        self.episode_cache_size = int(episode_cache_size)
        self.max_episode_frames = max(0, int(max_episode_frames or 0))
        self.max_episode_duration_seconds = max(
            0.0, float(max_episode_duration_seconds or 0.0)
        )
        self.include_max_episode_duration = bool(include_max_episode_duration)
        self.temporal_sampling = dict(temporal_sampling or {})
        self.camera_names = list(camera_names) if camera_names is not None else None
        self.visual_feature_cache = dict(visual_feature_cache or {})
        self.require_explicit_action = bool(require_explicit_action)
        self.load_visual = bool(load_visual)
        self.preprocess_stats_by_dataset: Dict[str, Dict[str, np.ndarray]] = {}
        self.state_preprocess_stats_by_dataset: Dict[str, Dict[str, np.ndarray]] = {}
        if preprocess_stats is not None:
            self.preprocess_stats = validate_action_normalizer_stats(preprocess_stats)
        elif statistics_path:
            self.preprocess_stats = load_action_normalizer_stats(
                self._resolve_project_path(statistics_path)
            )
        else:
            self.preprocess_stats = None
        if state_preprocess_stats is not None:
            self.state_preprocess_stats = validate_action_normalizer_stats(state_preprocess_stats)
        elif state_statistics_path:
            self.state_preprocess_stats = load_action_normalizer_stats(
                self._resolve_project_path(state_statistics_path)
            )
        else:
            self.state_preprocess_stats = None
        total_episodes = 0
        total_tasks = 0
        source_data_schemas: set[str] = set()
        source_representations: set[str] = set()
        
        for raw_entry in dataset_paths:
            entry = dict(raw_entry) if isinstance(raw_entry, dict) else {"path": raw_entry}
            if not bool(entry.get("enabled", True)):
                continue
            path = entry.get("path", entry.get("dataset_path", entry.get("root")))
            if path in (None, ""):
                raise ValueError(f"dataset_paths 字典缺少 path/dataset_path/root: {entry}")
            path = str(path)
            if not os.path.exists(path):
                print(f"警告: 数据集路径不存在: {path}")
                continue

            source_task_filter = entry.get("task_filter", task_filter)
            source_name = str(entry.get("name", Path(path).name))
            if source_name in self.dataset_names:
                raise ValueError(f"dataset_paths 中的数据集 name 必须唯一，重复值: {source_name!r}")
            source_required_schema = entry.get("required_data_schema", self.required_data_schema)
            if source_required_schema:
                source_data_schemas.add(str(source_required_schema))
            split_limit_key = f"max_{split}_episodes_per_task"
            source_episode_limit = int(
                entry.get(
                    split_limit_key,
                    entry.get("max_episodes_per_task", 0),
                )
                or 0
            )
            source_limit_mode = str(
                entry.get("episode_limit_mode", "first")
            ).strip().lower()
            source_limit_seed = int(entry.get("episode_limit_seed", 42))
            source_camera_names = entry.get("camera_names", self.camera_names)
            source_max_episode_duration_seconds = float(
                entry.get(
                    "max_episode_duration_seconds",
                    self.max_episode_duration_seconds,
                )
                or 0.0
            )
            source_include_max_episode_duration = bool(
                entry.get(
                    "include_max_episode_duration",
                    self.include_max_episode_duration,
                )
            )
            source_cache_cfg = dict(self.visual_feature_cache)
            source_cache_cfg.update(dict(entry.get("visual_feature_cache", {}) or {}))
            source_statistics_path = entry.get("statistics_path")
            if source_statistics_path:
                source_preprocess_stats = load_action_normalizer_stats(
                    self._resolve_project_path(source_statistics_path)
                )
            else:
                source_preprocess_stats = self.preprocess_stats
            source_state_statistics_path = entry.get("state_statistics_path")
            if source_state_statistics_path:
                source_state_preprocess_stats = load_action_normalizer_stats(
                    self._resolve_project_path(source_state_statistics_path)
                )
            else:
                source_state_preprocess_stats = self.state_preprocess_stats
            
            ds = TaskLeRobotDataset(
                dataset_path=path,
                task_filter=source_task_filter,
                n_obs_steps=n_obs_steps,
                sparse_sample_rate=sparse_sample_rate,
                image_size=image_size,
                split=split,
                val_ratio=val_ratio,
                stage=stage,
                augment=augment,  # 传递数据增强参数
                augmentation_config=augmentation_config,  # 传递增强配置
                split_by_task=split_by_task,  # 传递任务级别划分参数
                task_split_file=task_split_file,  # 传递任务划分文件路径
                video_cache_size=video_cache_size,  # 传递视频缓存大小
                parquet_cache_size=parquet_cache_size,  # 传递parquet缓存大小
                episode_cache_size=episode_cache_size,
                video_decode_threads=video_decode_threads,
                max_episode_frames=max_episode_frames,
                max_episode_duration_seconds=source_max_episode_duration_seconds,
                include_max_episode_duration=source_include_max_episode_duration,
                random_crop_long_episodes=random_crop_long_episodes,
                temporal_sampling=self.temporal_sampling,
                camera_names=(
                    list(source_camera_names) if source_camera_names is not None else None
                ),
                visual_feature_cache=source_cache_cfg,
                preprocess_stats=source_preprocess_stats,
                statistics_path=None,
                state_preprocess_stats=source_state_preprocess_stats,
                state_statistics_path=None,
                action_normalizer_representation=self.action_normalizer_representation,
                auto_fit_normalizer=False,
                normalizer_max_samples=self.normalizer_max_samples,
                required_data_schema=source_required_schema,
                max_episodes_per_task=source_episode_limit,
                episode_limit_mode=source_limit_mode,
                episode_limit_seed=source_limit_seed,
                index_build_workers=int(
                    entry.get("index_build_workers", index_build_workers) or 0
                ),
                compact_spawn_state=bool(
                    entry.get("compact_spawn_state", compact_spawn_state)
                ),
                worker_task_cache_size=int(
                    entry.get("worker_task_cache_size", worker_task_cache_size) or 0
                ),
                source_kind_filter=entry.get("source_kind_filter", source_kind_filter),
                require_explicit_action=bool(
                    entry.get("require_explicit_action", self.require_explicit_action)
                ),
                load_visual=bool(entry.get("load_visual", self.load_visual)),
                lazy_episode_index=lazy_episode_index,
                lazy_temporal_windows=lazy_temporal_windows,
                global_episode_index=entry.get(
                    "global_episode_index", global_episode_index
                ),
                global_episode_index_cache_dir=entry.get(
                    "global_episode_index_cache_dir", global_episode_index_cache_dir
                ),
            )
            
            self.datasets.append(ds)
            self.dataset_names.append(source_name)
            if ds.preprocess_stats is not None:
                self.preprocess_stats_by_dataset[source_name] = ds.preprocess_stats
            if getattr(ds, "state_preprocess_stats", None) is not None:
                self.state_preprocess_stats_by_dataset[source_name] = ds.state_preprocess_stats
            for task_dataset in ds.task_datasets.values():
                task_schema = task_dataset.meta_info.get("data_schema")
                if task_schema:
                    source_data_schemas.add(str(task_schema))
                source_representations.add(
                    str(task_dataset.meta_info.get("representation") or "unspecified")
                )
            total_episodes += len(ds)
            total_tasks += len(ds.task_datasets)
        
        # 计算累积长度
        self.cumulative_sizes = [0]
        for ds in self.datasets:
            self.cumulative_sizes.append(self.cumulative_sizes[-1] + len(ds))

        if (
            self.preprocess_stats is None
            and not self.preprocess_stats_by_dataset
            and self.auto_fit_normalizer
            and self.datasets
        ):
            print(
                "⏳ 未配置 action normalizer，正在从当前 "
                f"{self.split} 数据自动拟合 absolute quantile stats "
                f"(max_samples={self.normalizer_max_samples})..."
            )
            fitted_action_stats = fit_absolute_quantile_action_normalizer(
                    self.iter_raw_action_blocks(),
                    max_samples=self.normalizer_max_samples,
                    source=f"multitask:{self.split}",
            )
            fitted_action_stats["semantic_field"] = "action"
            schemas = sorted(source_data_schemas)
            representations = sorted(source_representations)
            fitted_action_stats["data_schema"] = (
                schemas[0] if len(schemas) == 1 else "mixed"
            )
            fitted_action_stats["source_representation"] = (
                representations[0] if len(representations) == 1 else "mixed"
            )
            fitted_action_stats["source_data_schemas"] = schemas
            fitted_action_stats["source_representations"] = representations
            self.set_action_normalizer_stats(fitted_action_stats, source="multitask_auto_fit")
            print("✅ action normalizer 自动拟合完成")
        elif self.preprocess_stats is not None:
            self.set_action_normalizer_stats(self.preprocess_stats, source="multitask_shared")
        if self.datasets:
            missing_stats = [
                name for name in self.dataset_names
                if name not in self.preprocess_stats_by_dataset
            ]
            if missing_stats:
                raise ValueError(
                    "Stage-1 每个数据集都必须有 action normalizer，缺少: "
                    + ", ".join(missing_stats)
                )
            for source_name, stats in self.preprocess_stats_by_dataset.items():
                if stats.get("semantic_field") != "action":
                    raise ValueError(
                        f"{source_name} action normalizer semantic_field="
                        f"{stats.get('semantic_field')!r}，期望 'action'。"
                    )
            if stage == "stage2":
                missing_state_stats = [
                    name for name in self.dataset_names
                    if name not in self.state_preprocess_stats_by_dataset
                ]
                if missing_state_stats:
                    raise ValueError(
                        "Stage-2 每个数据集都必须有 state normalizer，缺少: "
                        + ", ".join(missing_state_stats)
                    )
                for source_name, stats in self.state_preprocess_stats_by_dataset.items():
                    if stats.get("semantic_field") != "state":
                        raise ValueError(
                            f"{source_name} state normalizer semantic_field="
                            f"{stats.get('semantic_field')!r}，期望 'state'。"
                        )
        
        print(f"\nMultiTaskLeRobotDataset ({split}, {stage}):")
        print(f"  数据集数: {len(self.datasets)}")
        print(f"  总任务数: {total_tasks}")
        print(f"  总Episodes数: {total_episodes}")

    def _resolve_project_path(self, path_like: str | Path) -> Path:
        path = Path(path_like).expanduser()
        if path.is_absolute():
            return path.resolve()
        project_root = Path(__file__).resolve().parent.parent
        return (project_root / path).resolve()

    def iter_raw_action_blocks(self):
        for ds in self.datasets:
            yield from ds.iter_raw_action_blocks()

    def set_action_normalizer_stats(self, stats: Dict[str, np.ndarray], *, source: str = "provided") -> None:
        self.preprocess_stats = validate_action_normalizer_stats(stats)
        require_action_normalizer_stats(
            self.preprocess_stats,
            representation=self.action_normalizer_representation,
            stats_path=source,
        )
        for ds in self.datasets:
            ds.set_action_normalizer_stats(self.preprocess_stats, source=source)
        self.preprocess_stats_by_dataset = {
            name: self.preprocess_stats for name in self.dataset_names
        }
    
    def __len__(self):
        return self.cumulative_sizes[-1]
    
    def __getitem__(self, idx):
        # 找到对应的数据集
        for i, (start, end) in enumerate(zip(self.cumulative_sizes[:-1], self.cumulative_sizes[1:])):
            if start <= idx < end:
                local_idx = idx - start
                data = self.datasets[i][local_idx]
                # 添加数据集信息
                data['dataset_name'] = self.dataset_names[i]
                return data
        
        # 如果超出范围，返回最后一个
        return self.datasets[-1][-1]

    def get_episode_lengths(self) -> List[int]:
        """返回全局索引顺序下的 episode 帧数列表。"""
        episode_lengths: List[int] = []
        for ds in self.datasets:
            episode_lengths.extend(
                min(int(ep_info['episode_data']['num_frames']), self.max_episode_frames)
                if self.max_episode_frames > 0
                else int(ep_info['episode_data']['num_frames'])
                for ep_info in ds.episodes
            )
        return episode_lengths

    def get_sample_length_records(self) -> List[Dict[str, float | int | bool | str]]:
        """Return post-sampling video/action lengths in global index order."""
        records: List[Dict[str, float | int | bool | str]] = []
        for dataset_name, ds in zip(self.dataset_names, self.datasets):
            for ep_info in ds.episodes:
                task_dataset = ep_info["task_dataset"]
                record = dict(task_dataset.estimate_sample_lengths(ep_info["episode_data"]))
                task_id = str(ep_info["task_id"])
                record["dataset_name"] = str(dataset_name)
                record["task_id"] = task_id
                record["source_key"] = f"{dataset_name}:{task_id}"
                record["episode_index"] = int(ep_info["episode_data"].get("episode_index", -1))
                records.append(record)
        return records
