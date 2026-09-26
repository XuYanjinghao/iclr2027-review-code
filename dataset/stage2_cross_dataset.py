"""
Stage-2交叉组合数据集加载器（基于processed_data LeRobot格式）

支持从任务级组织的数据集中进行意图×执行的交叉组合采样

数据流程:
1. 意图分支: 稀疏视觉序列（已归一化）+ 完整动作序列 -> 意图特征
2. 执行分支: 当前视觉帧 + 本体状态 + 意图特征 -> 未来动作GT

数据增强策略（根据数据处理规范）:
- 语义级增强（镜像）: 配对同步，确保意图和执行演示使用相同的镜像参数
- 空间视角级增强（深度缩放、平面旋转）: 独立采样，每条演示独立应用
"""

import json
import math
import random
import threading
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Dict, List, Optional
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torchvision.transforms.v2.functional as TF
from torch.utils.data import Dataset
from tqdm import tqdm

from dataset.action_preprocessing import (
    fit_absolute_quantile_action_normalizer,
    fit_quantile_action_normalizer,
    expected_action_normalizer_identity,
    load_action_normalizer_stats,
    make_processed_action_sample,
    normalize_action_values,
    require_action_normalizer_stats,
    resolve_action_normalizer_representation,
    validate_action_normalizer_stats,
)
from dataset.camera_delta import make_camera_delta_action_sample
from .task_lerobot_dataset import TaskLeRobotDataset
from dataset.converter.augmentation import DataAugmentation
from .stage1_latent_cache import (
    normalize_stage1_latent_cache_config,
    stage1_latent_cache_path,
    stage1_latent_cache_role_dir,
)
from .stage2_target_representation import resolve_future_wrist_target_mode
from .temporal_sampling import normalize_temporal_sampling_config


class SameDatasetTaskCombinationIndex(Sequence):
    """Lazy same-task intent x actor-window combination index.

    The full Stage-2 Cartesian product can contain millions of entries. Keeping
    only per-task offsets avoids building and passing a giant list of Python
    dicts during DataLoader initialization.
    """

    def __init__(self, blocks: List[Dict[str, Any]], *, compact: bool):
        self.blocks = blocks
        self.compact = bool(compact)
        self._offsets = [0]
        for block in blocks:
            self._offsets.append(self._offsets[-1] + int(block["count"]))

    def __len__(self) -> int:
        return self._offsets[-1]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = int(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        block_idx = bisect_right(self._offsets, index) - 1
        block = self.blocks[block_idx]
        local_idx = index - self._offsets[block_idx]
        intent_offsets = block["intent_offsets"]
        intent_pos = bisect_right(intent_offsets, local_idx) - 1
        intent_idx = block["ep_indices"][intent_pos]

        actor_slot_idx = local_idx - intent_offsets[intent_pos]
        if not block["allow_self_combination"]:
            skip_start, skip_end = block["actor_slot_ranges"][intent_idx]
            if actor_slot_idx >= skip_start:
                actor_slot_idx += skip_end - skip_start
        actor_idx, actor_start_idx = block["actor_slots"][actor_slot_idx]
        task_id = block["task_id"]
        pair_type = "same_dataset_task"
        if self.compact:
            return (
                int(intent_idx),
                int(actor_idx),
                None if actor_start_idx is None else int(actor_start_idx),
                str(task_id),
                pair_type,
            )
        return {
            "intent_ep_idx": int(intent_idx),
            "actor_ep_idx": int(actor_idx),
            "actor_start_idx": None if actor_start_idx is None else int(actor_start_idx),
            "task_id": str(task_id),
            "pair_type": pair_type,
        }


class ActorWindowIntentIndex(Sequence):
    """Lazy actor-window index for random or task-fixed intent sampling."""

    def __init__(
        self,
        blocks: List[Dict[str, Any]],
        *,
        compact: bool,
        random_intent: bool,
        pair_type: str = "actor_window_random_intent",
    ):
        self.blocks = blocks
        self.compact = bool(compact)
        self.random_intent = bool(random_intent)
        self.pair_type = str(pair_type)
        self.pair_type = str(pair_type)
        self._offsets = [0]
        for block in blocks:
            self._offsets.append(self._offsets[-1] + int(block["count"]))

    def __len__(self) -> int:
        return self._offsets[-1]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = int(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        block_idx = bisect_right(self._offsets, index) - 1
        block = self.blocks[block_idx]
        local_idx = index - self._offsets[block_idx]
        actor_idx, actor_start_idx = block["actor_slots"][local_idx]
        intent_pool = block["intent_pools"][int(actor_idx)]
        if self.random_intent:
            intent_idx = random.choice(intent_pool)
        elif "fixed_intent_idx" in block:
            intent_idx = block["fixed_intent_idx"]
        else:
            intent_idx = intent_pool[local_idx % len(intent_pool)]
        task_id = block["task_id"]
        pair_type = self.pair_type
        if self.compact:
            return (
                int(intent_idx),
                int(actor_idx),
                None if actor_start_idx is None else int(actor_start_idx),
                str(task_id),
                self.pair_type,
            )
        return {
            "intent_ep_idx": int(intent_idx),
            "actor_ep_idx": int(actor_idx),
            "actor_start_idx": None if actor_start_idx is None else int(actor_start_idx),
            "task_id": str(task_id),
            "pair_type": self.pair_type,
        }


class Stage2CrossCombinationDataset(Dataset):
    """Stage-2意图×执行交叉组合数据集

    特性:
    - 从任务级数据集中采样意图和执行episode对
    - 支持X*(X-1)组合（同任务内不同episode交叉组合）
    - 支持多数据集联合训练
    - 数据已通过LeRobotDataset完成预处理（分位数归一化 + DINOv3图像变换）
    - 支持 stride 滑窗采样：每条执行 episode 按 actor_stride 步长展开为多个动作块样本

    输出格式:
    - intent_vision_features: [T_sparse, 3, H, W]  意图稀疏视觉（已归一化）
    - intent_action:          [T, 324]              意图动作序列（已归一化，完整episode）
    - intent_valid_mask:      [T, 324]              有效性掩码
    - actor_vision_features:  [1, 3, H, W]               执行主体当前帧（已归一化）
    - actor_proprio:          [1, 324]                    执行主体当前状态（已归一化）
    - action_gt:              [pred_horizon, 324]         目标动作序列（已归一化）

    Args:
        dataset_paths: processed_data 下各数据集路径列表
        n_obs_steps:   旧版兼容参数；未显式设置 min_episode_frames 时仅用于最短帧数过滤
        min_episode_frames: episode 最短帧数过滤；不控制 intent 截窗
        pred_horizon:  预测未来动作步数
        context_frames: 执行主体起始帧前需要的最小历史帧数
        sparse_sample_rate: 视觉稀疏采样率（每N帧采1帧）
        image_size:    图像尺寸
        split:         'train' 或 'val'
        task_filter:   仅加载指定任务（可选）
        preload_to_memory: 是否预加载到内存（大数据集建议关闭以节省内存）
        augment:       是否启用数据增强（仅训练集）
        augmentation_config: 数据增强配置字典
        use_full_episode: 旧版兼容参数；当前 intent 始终使用完整 episode
        split_by_task: 是否按任务级别划分（而非episode级别）
        task_split_file: 任务划分文件路径或目录
        actor_stride:  执行主体滑窗步长（>0 时启用 stride 采样，每隔 actor_stride 帧取一个
                       动作块，即 start_idx = 0, stride, 2*stride, ...；
                       =0 时退化为原始随机采样行为）
    """

    def __init__(
        self,
        dataset_paths: List[str],
        n_obs_steps: int = 64,
        min_episode_frames: Optional[int] = None,
        pred_horizon: int = 50,
        context_frames: int = 30,
        sparse_sample_rate: int = 30,
        image_size: int = 224,
        split: str = 'train',
        val_ratio: float = 0.1,
        task_filter: Optional[List[str]] = None,
        preload_to_memory: bool = False,  # 是否预加载到内存（大数据集建议关闭以节省内存）
        augment: bool = False,  # 是否启用数据增强
        augmentation_config: Optional[Dict] = None,  # 数据增强配置
        use_full_episode: bool = True,  # 兼容旧调用方；当前 intent 始终使用完整 episode
        split_by_task: bool = False,  # 是否按任务级别划分
        task_split_file: Optional[str] = None,  # 任务划分文件路径
        statistics_path: Optional[str] = None,  # 全局统计文件路径（Stage-2训练使用）
        preprocess_stats: Optional[Dict[str, np.ndarray]] = None,  # 外部共享 action normalizer
        state_statistics_path: Optional[str] = None,
        state_preprocess_stats: Optional[Dict[str, np.ndarray]] = None,
        intent_action_statistics_path: Optional[str] = None,
        intent_action_preprocess_stats: Optional[Dict[str, np.ndarray]] = None,
        shuffle_combinations: bool = True,  # 是否打乱交叉组合顺序
        actor_stride: int = 0,  # 执行主体滑窗步长（0=随机采样，>0=stride滑窗展开）
        allow_self_combination: bool = False,  # 是否允许意图和执行使用同一 episode（自监督）
        future_wrist_target_mode: str = "absolute",
        action_normalizer_representation: str = "absolute_d324",
        normalizer_max_samples: int = 200_000,
        dataset_sources: Optional[Any] = None,
        stage2_sampling_ratio: Optional[Dict[str, float]] = None,
        pair_mode: str = "source_ratio",
        actor_history_frames: int = 2,
        actor_visual_precompute: str = "cached_vjepa",
        target_visual_frames: int = 4,
        target_visual_selection: str = "action_frame_linspace",
        load_target_visual: bool = True,
        task_match_key: str = "raw_task_id",
        temporal_sampling: Optional[Dict[str, Any]] = None,
        role_temporal_sampling: Optional[Dict[str, Dict[str, Any]]] = None,
        camera_names: Optional[List[str]] = None,
        visual_feature_cache: Optional[Dict[str, Any]] = None,
        role_visual_feature_cache: Optional[Dict[str, Dict[str, Any]]] = None,
        task_normalizer: Optional[Dict[str, Any]] = None,
        stage1_latent_cache: Optional[Dict[str, Any]] = None,
        compact_combinations: bool = False,
        video_cache_size: int = 512,
        parquet_cache_size: int = 20,
        episode_cache_size: int = 500,
        video_decode_threads: int = 1,
        required_data_schema: Optional[str] = None,
        summary_mode: str = "stage2",
    ):
        super().__init__()
        if not bool(use_full_episode):
            raise ValueError("Stage-2 intent 分支现在固定使用完整 episode，请移除 use_full_episode=false。")
        self.min_episode_frames = (
            max(1, int(min_episode_frames))
            if min_episode_frames is not None
            else max(1, int(n_obs_steps))
        )
        self.fallback_intent_steps = self.min_episode_frames
        self.pred_horizon = pred_horizon
        self.context_frames = context_frames
        self.sparse_sample_rate = max(1, int(sparse_sample_rate))
        self.image_size = image_size
        self.split = split
        self.summary_mode = str(summary_mode)
        self.task_filter = self._normalize_task_filter(task_filter)

        # 数据增强相关
        self.augment = augment and (split == 'train')  # 只在训练集启用增强
        self.augmentation_config = augmentation_config or {}
        self.augmentor = DataAugmentation() if self.augment else None
        # stride 滑窗采样步长（0 = 退化为原始随机采样）
        self.actor_stride = max(0, int(actor_stride))
        # 是否允许 intent_ep == actor_ep（同 episode 自监督）
        self.allow_self_combination = allow_self_combination
        self.normalizer_max_samples = int(normalizer_max_samples)
        self.action_normalizer_representation = resolve_action_normalizer_representation(
            action_normalizer_representation
        )
        self.future_wrist_target_mode = resolve_future_wrist_target_mode(
            future_wrist_target_mode
        )
        self._validate_future_wrist_target_mode()
        if self.action_normalizer_representation == "camera_delta_d324_v1" and self.augment:
            raise ValueError(
                "camera_delta_d324_v1 暂不支持 Stage-2 几何增强；"
                "请关闭 data.augmentation，避免图像/动作与相机位姿失配。"
            )
        self.stage2_sampling_ratio = {
            "H_H": 1.0,
            "H_R": 0.0,
            "R_R": 0.0,
            **dict(stage2_sampling_ratio or {}),
        }
        self.pair_mode = self._normalize_pair_mode(pair_mode)
        self.actor_history_frames = max(0, int(actor_history_frames))
        self.actor_history_length = self.actor_history_frames + 1
        self.actor_visual_precompute = str(actor_visual_precompute).lower()
        if self.actor_visual_precompute not in {"cached_vjepa", "online_vjepa_two_frames"}:
            raise ValueError(
                "actor_visual_precompute must be 'cached_vjepa' or "
                f"'online_vjepa_two_frames', got {self.actor_visual_precompute!r}"
            )
        self.target_visual_frames = max(1, int(target_visual_frames))
        self.target_visual_selection = str(target_visual_selection).lower()
        if self.target_visual_selection not in {
            "action_frame_linspace",
            "adjacent_vjepa_tokens",
            "adjacent_vjepa_raw_frames",
        }:
            raise ValueError(
                "target_visual_selection must be 'action_frame_linspace', "
                "'adjacent_vjepa_tokens', or 'adjacent_vjepa_raw_frames', "
                f"got {self.target_visual_selection!r}"
            )
        if self.target_visual_selection == "adjacent_vjepa_tokens" and self.target_visual_frames != 2:
            raise ValueError(
                "adjacent_vjepa_tokens requires target_visual_frames=2, got "
                f"{self.target_visual_frames}"
            )
        self.load_target_visual = bool(load_target_visual)
        self.task_match_key = str(task_match_key)
        self.temporal_sampling = normalize_temporal_sampling_config(temporal_sampling)
        configured_role_sampling = dict(role_temporal_sampling or {})
        self.role_temporal_sampling = {
            role: normalize_temporal_sampling_config(
                configured_role_sampling.get(role, self.temporal_sampling)
            )
            for role in ("intent", "actor", "target")
        }
        self.multirate_sampling_enabled = any(
            self.role_temporal_sampling[role] != self.role_temporal_sampling["target"]
            for role in ("intent", "actor")
        )
        self.camera_names = list(camera_names) if camera_names is not None else None
        self.visual_feature_cache = dict(visual_feature_cache or {})
        configured_role_caches = dict(role_visual_feature_cache or {})
        self.role_visual_feature_cache = {
            role: {**self.visual_feature_cache, **dict(configured_role_caches.get(role, {}))}
            for role in ("intent", "actor", "target")
        }
        self.task_normalizer = dict(task_normalizer or {})
        self.task_normalizer_enabled = bool(self.task_normalizer.get("enabled", False))
        self.stage1_latent_cache = normalize_stage1_latent_cache_config(
            stage1_latent_cache,
            project_root=Path(__file__).resolve().parent.parent,
        )
        self.stage1_latent_cache_enabled = bool(self.stage1_latent_cache.get("enabled", False))
        self.stage1_latent_cache_use_intent = bool(self.stage1_latent_cache.get("use_intent", True))
        self.stage1_latent_cache_use_windows = bool(self.stage1_latent_cache.get("use_windows", True))
        self.stage1_latent_cache_layout = str(self.stage1_latent_cache.get("cache_layout", "global"))
        self.stage1_latent_cache_missing_policy = str(
            self.stage1_latent_cache.get("missing_policy", "error")
        ).lower()
        self.stage1_window_cache_version = int(
            self.stage1_latent_cache.get("required_window_cache_version", 0)
        )
        self.stage1_window_semantics_signature = str(
            self.stage1_latent_cache.get("window_semantics_signature", "")
        )
        if self.stage1_latent_cache_missing_policy not in {"error", "fallback"}:
            raise ValueError("data.stage1_latent_cache.missing_policy 只支持 error 或 fallback。")
        self.stage1_latent_cache_dir = self.stage1_latent_cache.get("cache_dir")
        self._stage1_window_cache_index: Dict[int, List[Path]] = {}
        self.compact_combinations = bool(compact_combinations)
        self.video_cache_size = int(video_cache_size)
        self.parquet_cache_size = int(parquet_cache_size)
        self.episode_cache_size = int(episode_cache_size)
        self.video_decode_threads = max(1, int(video_decode_threads))
        self.required_data_schema = str(required_data_schema) if required_data_schema else None
        if self.stage1_latent_cache_enabled:
            if self.stage1_latent_cache_dir is None:
                raise ValueError("启用 data.stage1_latent_cache 时必须设置 cache_dir。")
            if self.augment:
                raise ValueError("离线 Stage-1 latent cache 与 Stage-2 几何增强不兼容，请关闭 data.augmentation.enabled。")

        # 加载全局统计量（如果指定）
        if preprocess_stats is not None:
            self.preprocess_stats = validate_action_normalizer_stats(preprocess_stats)
        else:
            self.preprocess_stats = self._load_global_statistics(statistics_path)
        if self.preprocess_stats is not None:
            stats_source = statistics_path if statistics_path else "external/shared stats"
            require_action_normalizer_stats(
                self.preprocess_stats,
                representation=self.action_normalizer_representation,
                stats_path=stats_source,
            )
            print(f"  使用全局 action normalizer: {stats_source}")
        if state_preprocess_stats is not None:
            self.state_preprocess_stats = validate_action_normalizer_stats(state_preprocess_stats)
        else:
            self.state_preprocess_stats = self._load_global_statistics(state_statistics_path)
        if self.state_preprocess_stats is not None:
            state_stats_source = state_statistics_path if state_statistics_path else "external/shared state stats"
            require_action_normalizer_stats(
                self.state_preprocess_stats,
                representation="absolute_d324",
                stats_path=state_stats_source,
            )
            print(f"  使用全局 state normalizer: {state_stats_source}")
        if intent_action_preprocess_stats is not None:
            self.intent_action_preprocess_stats = validate_action_normalizer_stats(
                intent_action_preprocess_stats
            )
        else:
            self.intent_action_preprocess_stats = self._load_global_statistics(
                intent_action_statistics_path
            )
        if self.intent_action_preprocess_stats is not None:
            intent_stats_source = (
                intent_action_statistics_path
                if intent_action_statistics_path
                else "external/shared intent action stats"
            )
            require_action_normalizer_stats(
                self.intent_action_preprocess_stats,
                representation="absolute_d324",
                stats_path=intent_stats_source,
            )
            print(f"  使用全局 intent action normalizer: {intent_stats_source}")
        if self.required_data_schema:
            normalizer_specs = [
                ("action", self.preprocess_stats),
                ("state", self.state_preprocess_stats),
            ]
            if self.action_normalizer_representation == "camera_delta_d324_v1":
                normalizer_specs.append(
                    ("action", self.intent_action_preprocess_stats)
                )
            for semantic_field, stats in normalizer_specs:
                actual = None if stats is None else stats.get("semantic_field")
                if actual != semantic_field:
                    raise ValueError(
                        f"Stage-2 {semantic_field} normalizer semantic_field={actual!r}，"
                        f"期望 {semantic_field!r}。请重新计算并分别配置两套统计文件。"
                    )
                stats_schema = None if stats is None else stats.get("data_schema")
                if stats_schema != self.required_data_schema:
                    raise ValueError(
                        f"Stage-2 {semantic_field} normalizer data_schema={stats_schema!r}，"
                        f"期望 {self.required_data_schema!r}。请勿跨 schema 复用统计文件。"
                    )
                if self.required_data_schema == "d324_state_action_camera_v4":
                    source_representation = (
                        None if stats is None else stats.get("source_representation")
                    )
                    if source_representation != "canonical_hand_d324_v1":
                        raise ValueError(
                            "Stage-2 normalizer source_representation="
                            f"{source_representation!r}，期望 "
                            "'canonical_hand_d324_v1'。"
                        )

        # 构建全局episode索引
        print(f"\n加载Stage-2交叉组合数据集 ({split})...")
        self.episodes: List[Dict] = []        # 全局episode列表
        self.task_to_episodes: Dict[str, List[int]] = defaultdict(list)

        source_entries = self._normalize_dataset_sources(dataset_paths, dataset_sources)
        for source in source_entries:
            path = source["path"]
            source_type = source["source_type"]
            robot_id = source["robot_id"]
            dataset_group = source["dataset_group"]
            source_task_filter = source.get("task_filter")
            source_kind_filter = source.get("source_kind_filter")
            if source_task_filter is None:
                source_task_filter = self.task_filter
            if not Path(path).exists():
                print(f"⚠️  数据集路径不存在: {path}")
                continue
            if source_task_filter:
                preview = ", ".join(source_task_filter[:5])
                suffix = " ..." if len(source_task_filter) > 5 else ""
                print(
                    f"  任务过滤: {dataset_group}/{Path(path).name} "
                    f"仅加载 {len(source_task_filter)} 个任务 [{preview}{suffix}]"
                )

            role_datasets: Dict[str, TaskLeRobotDataset] = {}
            shared_role_datasets: Dict[str, TaskLeRobotDataset] = {}
            for role in ("intent", "actor", "target"):
                sampling_cfg = self.role_temporal_sampling[role]
                cache_cfg = self.role_visual_feature_cache[role]
                dataset_signature = json.dumps(
                    {"temporal_sampling": sampling_cfg, "visual_feature_cache": cache_cfg},
                    sort_keys=True,
                    default=str,
                )
                task_ds = shared_role_datasets.get(dataset_signature)
                if task_ds is None:
                    task_ds = TaskLeRobotDataset(
                        dataset_path=str(path),
                        task_filter=source_task_filter,
                        n_obs_steps=n_obs_steps,
                        min_episode_frames=self.min_episode_frames,
                        sparse_sample_rate=sparse_sample_rate,
                        image_size=image_size,
                        split=split,
                        val_ratio=val_ratio,
                        stage='stage2',
                        split_by_task=split_by_task,
                        task_split_file=task_split_file,
                        preprocess_stats=self.preprocess_stats,
                        statistics_path=None,
                        state_preprocess_stats=self.state_preprocess_stats,
                        state_statistics_path=None,
                        auto_fit_normalizer=False,
                        normalizer_max_samples=self.normalizer_max_samples,
                        temporal_sampling=sampling_cfg,
                        camera_names=self.camera_names,
                        visual_feature_cache=cache_cfg,
                        video_cache_size=self.video_cache_size,
                        parquet_cache_size=self.parquet_cache_size,
                        episode_cache_size=self.episode_cache_size,
                        video_decode_threads=self.video_decode_threads,
                        required_data_schema=self.required_data_schema,
                        action_normalizer_representation=self.action_normalizer_representation,
                        source_kind_filter=source_kind_filter,
                        task_normalizer=self.task_normalizer,
                    )
                    shared_role_datasets[dataset_signature] = task_ds
                role_datasets[role] = task_ds

            task_ds = role_datasets["target"]
            role_episode_routes: Dict[str, Dict[tuple[str, int], Dict[str, Any]]] = {}
            for role, role_ds in role_datasets.items():
                role_episode_routes[role] = {
                    (
                        str(item["task_id"]),
                        int(item["episode_data"]["episode_index"]),
                    ): item
                    for item in role_ds.episodes
                }

            ds_name = Path(path).name
            for ep_info in task_ds.episodes:
                episode_key = (
                    str(ep_info["task_id"]),
                    int(ep_info["episode_data"]["episode_index"]),
                )
                role_routes = {
                    role: role_episode_routes[role].get(episode_key)
                    for role in ("intent", "actor", "target")
                }
                if any(route is None for route in role_routes.values()):
                    missing = [role for role, route in role_routes.items() if route is None]
                    raise ValueError(
                        f"Stage-2 role sampling episode mismatch for {episode_key}: {missing}"
                    )
                global_idx = len(self.episodes)
                raw_task_id = str(ep_info["task_id"])
                match_task_id = self._make_match_task_id(
                    raw_task_id=raw_task_id,
                    dataset_name=ds_name,
                    source_type=source_type,
                )
                task_id = f"{source_type}:{ds_name}/{raw_task_id}"
                self.episodes.append({
                    'task_id': task_id,
                    'raw_task_id': raw_task_id,
                    'match_task_id': match_task_id,
                    'source_type': source_type,
                    'robot_id': robot_id,
                    'dataset_name': ds_name,
                    'dataset_group': dataset_group,
                    'lerobot_ds': ep_info['task_dataset'],  # LeRobotDataset 实例
                    'local_ep_idx': ep_info['local_ep_idx'],
                    **{
                        f'{role}_lerobot_ds': role_routes[role]['task_dataset']
                        for role in ("intent", "actor", "target")
                    },
                    **{
                        f'{role}_local_ep_idx': role_routes[role]['local_ep_idx']
                        for role in ("intent", "actor", "target")
                    },
                    'num_frames': ep_info['episode_data']['num_frames'],
                })
                self.task_to_episodes[match_task_id].append(global_idx)

        if self.preprocess_stats is None and self.episodes and not self.task_normalizer_enabled:
            if self.action_normalizer_representation == "absolute_d324":
                self.preprocess_stats = fit_absolute_quantile_action_normalizer(
                    self._iter_unique_raw_action_blocks(),
                    max_samples=self.normalizer_max_samples,
                    source=f"stage2_absolute:{self.split}",
                )
                print("✅ Stage-2 已从当前训练数据自动拟合 absolute D324 action normalizer")
            elif self.action_normalizer_representation == "relative_to_anchor":
                self.preprocess_stats = fit_quantile_action_normalizer(
                    self._iter_stage2_actor_relative_fit_blocks(),
                    max_samples=self.normalizer_max_samples,
                    source=f"stage2_relative:{self.split}",
                )
                print("✅ Stage-2 已从当前训练数据自动拟合 relative-to-anchor action normalizer")
            else:
                raise ValueError(
                    "camera_delta_d324_v1 必须使用单独预计算的 statistics_path；"
                    "自动拟合需要 actor window 和相机位姿，不能回退到旧 relative stats。"
                )

        if self.preprocess_stats is not None:
            self.preprocess_stats = validate_action_normalizer_stats(self.preprocess_stats)
            require_action_normalizer_stats(
                self.preprocess_stats,
                representation=self.action_normalizer_representation,
            )
            if not self.task_normalizer_enabled:
                for lerobot_ds in self._unique_lerobot_datasets():
                    lerobot_ds.set_action_normalizer_stats(self.preprocess_stats, source="stage2_shared")

        if self.state_preprocess_stats is None and self.episodes and not self.task_normalizer_enabled:
            self.state_preprocess_stats = fit_absolute_quantile_action_normalizer(
                self._iter_unique_raw_state_blocks(),
                max_samples=self.normalizer_max_samples,
                source=f"stage2_state_absolute:{self.split}",
            )
            print("✅ Stage-2 已从当前训练数据自动拟合 absolute D324 state normalizer")
        if self.state_preprocess_stats is not None:
            self.state_preprocess_stats = validate_action_normalizer_stats(self.state_preprocess_stats)
            require_action_normalizer_stats(
                self.state_preprocess_stats,
                representation="absolute_d324",
            )
            if not self.task_normalizer_enabled:
                for lerobot_ds in self._unique_lerobot_datasets():
                    lerobot_ds.set_state_normalizer_stats(
                        self.state_preprocess_stats,
                        source="stage2_shared_state",
                    )
        if (
            self.intent_action_preprocess_stats is None
            and self.action_normalizer_representation == "camera_delta_d324_v1"
        ):
            if self.state_preprocess_stats is None:
                raise ValueError(
                    "camera_delta_d324_v1 requires intent_action_statistics_path "
                    "or an absolute state normalizer fallback."
                )
            self.intent_action_preprocess_stats = validate_action_normalizer_stats(
                {
                    **self.state_preprocess_stats,
                    "semantic_field": "action",
                }
            )
            print("⚠️ 未配置 intent action normalizer，临时复用 absolute state quantiles。")

        # 生成交叉组合
        self.combinations = self._generate_cross_combinations(shuffle=shuffle_combinations)

        if self.summary_mode == "actor_only_dp":
            print(f"\nDexJoCo actor-only DP 数据集 ({split}):")
        else:
            print(f"\nStage-2交叉组合数据集 ({split}):")
        print(f"  数据源数: {len(source_entries)}")
        print(f"  总任务数: {len(self.task_to_episodes)}")
        print(f"  总Episodes数: {len(self.episodes)}")
        if self.summary_mode == "actor_only_dp":
            print("  条件模式: actor-only RGB/proprio（intent 不进入模型）")
        else:
            print(f"  Pair模式: {self.pair_mode}")
        if self.pair_mode == "source_ratio":
            print(f"  Pair比例: {self.stage2_sampling_ratio}")
        print(f"  Actor历史帧: 当前+前{self.actor_history_frames}帧")
        print(f"  Target视觉帧数: {self.target_visual_frames}")
        if self.summary_mode != "actor_only_dp":
            print(f"  候选Pair数: {getattr(self, 'pair_type_counts', {})}")
        if self.actor_stride > 0:
            print(f"  Actor stride采样: stride={self.actor_stride}（每条执行episode按步长展开为多个动作块）")
        else:
            print(f"  Actor采样: 随机（每条执行episode随机取一个起始帧）")
        if self.summary_mode != "actor_only_dp":
            print(f"  同episode自监督: {'启用' if self.allow_self_combination else '禁用'}")
        print(f"  Action normalizer representation: {self.action_normalizer_representation}")
        print(f"  Future wrist target: {self.future_wrist_target_mode}")
        print(f"  {'动作窗口数' if self.summary_mode == 'actor_only_dp' else '交叉组合数'}: {len(self.combinations)}")
        combo_storage = "lazy" if isinstance(self.combinations, SameDatasetTaskCombinationIndex) else "materialized"
        combo_format = "compact_tuple" if self.compact_combinations else "dict"
        print(
            f"  {'索引存储' if self.summary_mode == 'actor_only_dp' else '组合存储'}: "
            f"{combo_storage}/{combo_format}"
        )

        # ─────────────────────────────────────────────────────────────────────
        # Episode 内存缓存
        # key: (role, 全局 ep_idx), value: 预加载的数据字典
        #
        # 设计意图：
        #   训练时每个 __getitem__ 会调用 _load_intent_episode + _load_actor_episode，
        #   两者各需完整读取一个 episode（parquet + 视频解码）。
        #   preload_to_memory=True 时在初始化阶段一次性完成所有磁盘 IO，
        #   训练循环中只做内存切片，完全消除运行时 IO 瓶颈。
        # ─────────────────────────────────────────────────────────────────────
        self._episode_cache: Dict[tuple[str, int], Optional[Dict]] = {}
        # Stage-1 cache generation requests many windows from the same episode
        # concurrently.  Serialize only the first base-episode load so those
        # threads do not all repeat parquet filtering and normalization.
        self._runtime_episode_cache: "OrderedDict[tuple[str, int], Dict]" = OrderedDict()
        self._runtime_episode_cache_lock = threading.Lock()
        self._episode_load_locks: Dict[tuple[str, int], threading.Lock] = {}
        if preload_to_memory:
            self._preload_episodes_to_memory()

    def _normalize_dataset_sources(
        self,
        dataset_paths: List[str],
        dataset_sources: Optional[Any],
    ) -> List[Dict[str, Any]]:
        """把 dataset_groups、human/robot 数据源和旧 dataset_paths 统一成列表。"""
        entries: List[Dict[str, Any]] = []
        if dataset_sources:
            if isinstance(dataset_sources, (list, tuple)):
                for index, source_cfg in enumerate(dataset_sources):
                    if isinstance(source_cfg, (str, Path)):
                        path_entries = [{"path": str(source_cfg), "task_filter": None}]
                        group_name = Path(str(source_cfg)).name
                        source_type = "dataset"
                        robot_id = group_name
                    else:
                        cfg = dict(source_cfg or {})
                        path_entries = self._normalize_dataset_path_entries(
                            list(cfg.get("dataset_paths", cfg.get("paths", [])))
                        )
                        group_name = str(cfg.get("name", cfg.get("group_name", f"dataset_group_{index}")))
                        source_type = str(cfg.get("source_type", cfg.get("type", "dataset")))
                        robot_id = str(cfg.get("robot_id", cfg.get("robot", group_name)))
                        group_task_filter = self._extract_task_filter_from_mapping(cfg)
                        group_source_kind_filter = self._extract_source_kind_filter_from_mapping(cfg)
                    if isinstance(source_cfg, (str, Path)):
                        group_task_filter = None
                        group_source_kind_filter = None
                    for path_entry in path_entries:
                        path_task_filter = path_entry.get("task_filter")
                        path_source_kind_filter = path_entry.get("source_kind_filter")
                        entries.append(
                            {
                                "path": str(path_entry["path"]),
                                "source_type": source_type,
                                "robot_id": robot_id,
                                "dataset_group": group_name,
                                "task_filter": path_task_filter if path_task_filter is not None else group_task_filter,
                                "source_kind_filter": path_source_kind_filter if path_source_kind_filter is not None else group_source_kind_filter,
                            }
                        )
            else:
                for source_type, source_cfg in dict(dataset_sources).items():
                    cfg = source_cfg or {}
                    if isinstance(cfg, (list, tuple)):
                        path_entries = self._normalize_dataset_path_entries(list(cfg))
                        robot_id = "human" if source_type == "human" else str(source_type)
                        group_name = str(source_type)
                        group_task_filter = None
                        group_source_kind_filter = None
                    else:
                        path_entries = self._normalize_dataset_path_entries(
                            list(cfg.get("dataset_paths", cfg.get("paths", [])))
                        )
                        robot_id = str(cfg.get("robot_id", "human" if source_type == "human" else source_type))
                        group_name = str(cfg.get("name", source_type))
                        group_task_filter = self._extract_task_filter_from_mapping(cfg)
                        group_source_kind_filter = self._extract_source_kind_filter_from_mapping(cfg)
                    for path_entry in path_entries:
                        path_task_filter = path_entry.get("task_filter")
                        path_source_kind_filter = path_entry.get("source_kind_filter")
                        entries.append(
                            {
                                "path": str(path_entry["path"]),
                                "source_type": str(source_type),
                                "robot_id": robot_id,
                                "dataset_group": group_name,
                                "task_filter": path_task_filter if path_task_filter is not None else group_task_filter,
                                "source_kind_filter": path_source_kind_filter if path_source_kind_filter is not None else group_source_kind_filter,
                            }
                        )

        if not entries:
            for path_entry in self._normalize_dataset_path_entries(dataset_paths):
                entries.append(
                    {
                        "path": str(path_entry["path"]),
                        "source_type": "human",
                        "robot_id": "human",
                        "dataset_group": Path(str(path_entry["path"])).name,
                        "task_filter": path_entry.get("task_filter"),
                        "source_kind_filter": path_entry.get("source_kind_filter"),
                    }
                )
        return entries

    @classmethod
    def _normalize_task_filter(cls, value: Any) -> Optional[List[str]]:
        """归一化任务白名单；None 表示不筛选任务。"""
        if value is None:
            return None
        if isinstance(value, (str, Path)):
            task_id = str(value).strip()
            return [task_id] if task_id else None
        if isinstance(value, Sequence):
            task_ids = [str(item).strip() for item in value if str(item).strip()]
            return task_ids or None
        raise TypeError(f"task_filter 必须是字符串或字符串列表，当前为: {type(value).__name__}")

    @classmethod
    def _extract_task_filter_from_mapping(cls, cfg: Mapping[str, Any]) -> Optional[List[str]]:
        """读取兼容别名，方便在 dataset group 或单个 path 上指定任务。"""
        for key in ("task_filter", "tasks", "task_ids", "include_tasks"):
            if key in cfg:
                return cls._normalize_task_filter(cfg.get(key))
        return None

    @classmethod
    def _extract_source_kind_filter_from_mapping(cls, cfg: Mapping[str, Any]) -> Optional[List[str]]:
        for key in ("source_kind_filter", "source_kinds", "visual_domains"):
            if key not in cfg:
                continue
            value = cfg.get(key)
            if value is None:
                return None
            if isinstance(value, (str, Path)):
                return [str(value)]
            if isinstance(value, Sequence):
                values = [str(item) for item in value if str(item).strip()]
                return values or None
            raise TypeError(
                f"source_kind_filter must be a string or list, got {type(value).__name__}"
            )
        return None

    @classmethod
    def _normalize_dataset_path_entries(cls, paths: Sequence[Any]) -> List[Dict[str, Any]]:
        """支持 dataset_paths 里既写字符串，也写带 task_filter 的字典。"""
        entries: List[Dict[str, Any]] = []
        for item in paths:
            if isinstance(item, (str, Path)):
                entries.append({"path": str(item), "task_filter": None})
                continue
            if not isinstance(item, Mapping):
                raise TypeError(
                    "dataset_paths 里的元素必须是路径字符串或包含 path/task_filter 的字典，"
                    f"当前为: {type(item).__name__}"
                )
            cfg = dict(item)
            path_like = cfg.get("path", cfg.get("dataset_path", cfg.get("root")))
            if path_like in (None, ""):
                raise ValueError(f"dataset_paths 字典缺少 path/dataset_path/root: {cfg}")
            entries.append(
                {
                    "path": str(path_like),
                    "task_filter": cls._extract_task_filter_from_mapping(cfg),
                    "source_kind_filter": cls._extract_source_kind_filter_from_mapping(cfg),
                }
            )
        return entries

    def _normalize_pair_mode(self, pair_mode: str) -> str:
        mode = str(pair_mode or "source_ratio").strip().lower()
        aliases = {
            "source_ratio": "source_ratio",
            "ratio": "source_ratio",
            "domain_ratio": "source_ratio",
            "same_dataset_task": "same_dataset_task",
            "dataset_task": "same_dataset_task",
            "dataset_local": "same_dataset_task",
            "same_task": "same_dataset_task",
            "actor_window_random_intent": "actor_window_random_intent",
            "actor_window": "actor_window_random_intent",
            "random_intent": "actor_window_random_intent",
            "random_same_task_intent": "actor_window_random_intent",
            "actor_window_fixed_intent": "actor_window_fixed_intent",
            "fixed_intent": "actor_window_fixed_intent",
        }
        if mode not in aliases:
            raise ValueError(
                "pair_mode must be source_ratio, same_dataset_task, "
                "actor_window_random_intent, or actor_window_fixed_intent, "
                "pair_mode must be source_ratio, same_dataset_task, "
                "actor_window_random_intent, or actor_window_fixed_intent, "
                f"got {pair_mode!r}"
            )
        return aliases[mode]

    def _validate_future_wrist_target_mode(self) -> None:
        expected = expected_action_normalizer_identity(self.action_normalizer_representation)
        expected_mode = expected["future_wrist_target_mode"]
        if self.future_wrist_target_mode == expected_mode:
            return
        raise ValueError(
            "Stage2CrossCombinationDataset action target 与 normalizer 表示不一致。"
            f"data.action_normalizer.representation={self.action_normalizer_representation!r} "
            f"要求 data.future_wrist_target_mode={expected_mode!r}，"
            f"但当前为 {self.future_wrist_target_mode!r}。"
        )

    @staticmethod
    def _compact_combo_index(key: str) -> int:
        indices = {
            "intent_ep_idx": 0,
            "actor_ep_idx": 1,
            "actor_start_idx": 2,
            "task_id": 3,
            "pair_type": 4,
        }
        return indices[key]

    def _make_combination(
        self,
        *,
        intent_ep_idx: int,
        actor_ep_idx: int,
        actor_start_idx: Optional[int],
        task_id: str,
        pair_type: str,
    ):
        if getattr(self, "compact_combinations", False):
            return (
                int(intent_ep_idx),
                int(actor_ep_idx),
                None if actor_start_idx is None else int(actor_start_idx),
                str(task_id),
                str(pair_type),
            )
        return {
            'intent_ep_idx': intent_ep_idx,
            'actor_ep_idx': actor_ep_idx,
            'actor_start_idx': actor_start_idx,
            'task_id': task_id,
            'pair_type': pair_type,
        }

    @classmethod
    def _combo_get(cls, combo, key: str, default=None):
        if isinstance(combo, dict):
            return combo.get(key, default)
        try:
            return combo[cls._compact_combo_index(key)]
        except (IndexError, KeyError, TypeError):
            return default

    def _make_match_task_id(self, *, raw_task_id: str, dataset_name: str, source_type: str) -> str:
        if self.task_match_key == "raw_task_id":
            return raw_task_id
        if self.task_match_key == "dataset_task_id":
            return f"{dataset_name}/{raw_task_id}"
        if self.task_match_key == "source_dataset_task_id":
            return f"{source_type}:{dataset_name}/{raw_task_id}"
        raise ValueError(
            "task_match_key must be raw_task_id, dataset_task_id, or source_dataset_task_id, "
            f"got {self.task_match_key!r}"
        )

    def _load_global_statistics(self, statistics_path: Optional[str]) -> Optional[Dict[str, np.ndarray]]:
        """加载共享 action normalizer。"""
        if statistics_path is None:
            return None
        
        stats_file = self._resolve_project_path(statistics_path)
        stats = load_action_normalizer_stats(stats_file)
        print(
            "✅ 加载全局 action normalizer: "
            f"{stats_file} representation={stats.get('representation')}"
        )
        return stats

    def _resolve_project_path(self, path_like: str | Path) -> Path:
        path = Path(path_like).expanduser()
        if path.is_absolute():
            return path.resolve()
        project_root = Path(__file__).resolve().parent.parent
        return (project_root / path).resolve()

    def _stage1_latent_source_info(self, ep_idx: int) -> Dict[str, Any]:
        """返回用于定位离线 Stage-1 latent cache 的源 episode 信息。"""
        ep = self.episodes[int(ep_idx)]
        local_ep_idx = int(ep["local_ep_idx"])
        lerobot_ds = ep["lerobot_ds"]
        source_episode = lerobot_ds.episodes[local_ep_idx]
        return {
            "source_dataset_path": str(Path(lerobot_ds.dataset_path).expanduser().resolve()),
            "source_episode_index": int(source_episode.get("episode_index", local_ep_idx)),
        }

    def _stage1_latent_cache_path(
        self,
        *,
        role: str,
        ep_idx: int,
        start_idx: Optional[int] = None,
    ) -> Path:
        if self.stage1_latent_cache_dir is None:
            raise ValueError("stage1_latent_cache_dir 尚未配置。")
        source_info = self._stage1_latent_source_info(ep_idx)
        return stage1_latent_cache_path(
            self.stage1_latent_cache_dir,
            split=self.split,
            role=role,
            cache_layout=self.stage1_latent_cache_layout,
            global_ep_idx=int(ep_idx),
            source_dataset_path=source_info["source_dataset_path"],
            source_episode_index=source_info["source_episode_index"],
            start_idx=start_idx,
        )

    @staticmethod
    def _parse_stage1_window_start(path: Path) -> int:
        marker = "_start_"
        stem = path.stem
        if marker not in stem:
            raise ValueError(f"无法从 window cache 文件名解析 start_idx: {path}")
        return int(stem.split(marker)[-1])

    def _stage1_window_cache_candidates(self, ep_idx: int) -> List[Path]:
        ep_idx = int(ep_idx)
        if ep_idx not in self._stage1_window_cache_index:
            if self.stage1_latent_cache_dir is None:
                candidates: List[Path] = []
            else:
                source_info = self._stage1_latent_source_info(ep_idx)
                episode_file_idx = (
                    ep_idx
                    if self.stage1_latent_cache_layout == "global"
                    else int(source_info["source_episode_index"])
                )
                pattern = f"episode_{episode_file_idx:08d}_start_*.pt"
                cache_dir = stage1_latent_cache_role_dir(
                    self.stage1_latent_cache_dir,
                    split=self.split,
                    role="window",
                    cache_layout=self.stage1_latent_cache_layout,
                    source_dataset_path=source_info["source_dataset_path"],
                )
                candidates = sorted(cache_dir.glob(pattern))
            self._stage1_window_cache_index[ep_idx] = candidates
        return self._stage1_window_cache_index[ep_idx]

    def _handle_missing_stage1_latent_cache(self, path: Path, *, role: str) -> None:
        if self.stage1_latent_cache_missing_policy == "fallback":
            return
        raise FileNotFoundError(
            f"缺少 Stage-1 latent {role} cache: {path}。"
            "请先运行 scripts/precompute_stage1_latents_stage2.py，"
            "或设置 data.stage1_latent_cache.enabled=false 回退在线编码。"
        )

    def _load_stage1_latent_payload(
        self,
        path: Path,
        *,
        role: str,
        action_stats: Optional[Dict[str, Any]] = None,
        state_stats: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not path.exists():
            self._handle_missing_stage1_latent_cache(path, role=role)
            return None
        payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict):
            raise ValueError(f"Stage-1 latent cache 内容必须是 dict: {path}")
        if payload.get("cache_format") != "dex_v2_stage1_latent":
            raise ValueError(f"Stage-1 latent cache 格式不匹配: {path}")
        if role == "window" and self.stage1_window_cache_version > 0:
            actual_version = int(payload.get("cache_version", -1))
            if actual_version != self.stage1_window_cache_version:
                raise ValueError(
                    "Stage-1 window cache version mismatch: "
                    f"expected={self.stage1_window_cache_version}, actual={actual_version}, path={path}"
                )
            actual_signature = str(
                dict(payload.get("metadata", {})).get("window_semantics_signature", "")
            )
            if actual_signature != self.stage1_window_semantics_signature:
                raise ValueError(
                    "Stage-1 window cache semantics mismatch: "
                    f"expected={self.stage1_window_semantics_signature!r}, "
                    f"actual={actual_signature!r}, path={path}"
                )
        self._validate_stage1_cache_normalizer(
            payload,
            path=path,
            role=role,
            action_stats=action_stats,
            state_stats=state_stats,
        )
        return payload

    @staticmethod
    def _fit_time_tensor(
        tensor: torch.Tensor,
        expected_len: int,
        *,
        pad_side: str,
        pad_value: float | bool = 0.0,
    ) -> torch.Tensor:
        """Pad or trim a [T, ...] tensor to the configured Stage-2 window length."""
        if tensor.dim() < 1:
            raise ValueError(f"Stage-2 cache tensor must have a time dimension, got shape={tuple(tensor.shape)}")
        expected_len = int(expected_len)
        current_len = int(tensor.shape[0])
        if current_len == expected_len:
            return tensor
        if current_len > expected_len:
            if pad_side == "left":
                return tensor[-expected_len:]
            if pad_side == "right":
                return tensor[:expected_len]
            raise ValueError(f"Unsupported pad_side={pad_side!r}")

        pad_len = expected_len - current_len
        pad_shape = (pad_len, *tensor.shape[1:])
        pad = torch.full(
            pad_shape,
            pad_value,
            dtype=tensor.dtype,
            device=tensor.device,
        )
        if pad_side == "left":
            return torch.cat([pad, tensor], dim=0)
        if pad_side == "right":
            return torch.cat([tensor, pad], dim=0)
        raise ValueError(f"Unsupported pad_side={pad_side!r}")

    def _normalize_window_stage1_latent_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Make legacy window cache tensors obey the current Stage-2 shape contract."""
        normalized = dict(payload)
        if "actor_proprio" in normalized:
            normalized["actor_proprio"] = self._fit_time_tensor(
                normalized["actor_proprio"],
                self.actor_history_length,
                pad_side="left",
                pad_value=0.0,
            )
        if "actor_valid_mask" in normalized:
            normalized["actor_valid_mask"] = self._fit_time_tensor(
                normalized["actor_valid_mask"],
                self.actor_history_length,
                pad_side="left",
                pad_value=False,
            )
        if "action_gt" in normalized:
            normalized["action_gt"] = self._fit_time_tensor(
                normalized["action_gt"],
                self.pred_horizon,
                pad_side="right",
                pad_value=0.0,
            )
        if "action_gt_valid_mask" in normalized:
            normalized["action_gt_valid_mask"] = self._fit_time_tensor(
                normalized["action_gt_valid_mask"],
                self.pred_horizon,
                pad_side="right",
                pad_value=False,
            )
        return normalized

    def _validate_stage1_cache_normalizer(
        self,
        payload: Dict[str, Any],
        *,
        path: Path,
        role: str,
        action_stats: Optional[Dict[str, Any]] = None,
        state_stats: Optional[Dict[str, Any]] = None,
    ) -> None:
        metadata = dict(payload.get("metadata") or {})
        required_data_schema = getattr(self, "required_data_schema", None)
        if required_data_schema:
            if metadata.get("data_schema") != required_data_schema:
                raise ValueError(
                    f"Stage-1 latent {role} cache 缺少新 schema metadata: {path}. "
                    "请删除旧 cache 并重新生成。"
                )
            if metadata.get("action_semantic_field") != "action":
                raise ValueError(
                    f"Stage-1 latent {role} cache 的 action_semantic_field 不正确: {path}"
                )
            if role == "window":
                current_state_sha = ""
                current_state_stats = state_stats or getattr(
                    self, "state_preprocess_stats", None
                )
                if current_state_stats is not None:
                    current_state_sha = str(
                        current_state_stats.get("statistics_sha256", "")
                    )
                if metadata.get("state_semantic_field") != "state":
                    raise ValueError(
                        f"Stage-1 latent window cache 缺少 state_semantic_field='state': {path}"
                    )
                if current_state_sha and str(metadata.get("state_statistics_sha256", "")) != current_state_sha:
                    raise ValueError(
                        f"Stage-1 latent window cache 的 state normalizer sha256 不匹配: {path}. "
                        "请使用当前 state normalizer 重新生成 window cache。"
                    )
        version = str(metadata.get("action_statistics_version", ""))
        representation = str(metadata.get("action_representation", ""))
        cache_sha = str(metadata.get("action_statistics_sha256", ""))
        cache_representation = self.action_normalizer_representation
        current_stats = action_stats or getattr(self, "preprocess_stats", None)
        if (
            role == "intent"
            and self.action_normalizer_representation == "camera_delta_d324_v1"
        ):
            cache_representation = "absolute_d324"
            current_stats = getattr(self, "intent_action_preprocess_stats", None)
        expected = expected_action_normalizer_identity(cache_representation)
        current_sha = ""
        if current_stats is not None:
            current_sha = str(current_stats.get("statistics_sha256", ""))
        if version == expected["statistics_version"] and representation == expected["representation"]:
            if current_sha and cache_sha == current_sha:
                return
            if current_sha and not cache_sha:
                raise ValueError(
                    f"Stage-1 latent {role} cache 缺少 action normalizer sha256: {path}. "
                    "这是旧 cache，无法证明它和当前 stats 文件内容一致；"
                    "请重新运行 scripts/precompute_stage1_latents_stage2.py --overwrite，"
                    "或关闭 data.stage1_latent_cache.enabled 回退在线编码。"
                )
            if current_sha and cache_sha != current_sha:
                raise ValueError(
                    f"Stage-1 latent {role} cache 的 action normalizer sha256 不匹配: {path}. "
                    f"当前 stats sha256={current_sha}, cache sha256={cache_sha}. "
                    "请用当前 stats 重新生成 Stage-1 latent cache。"
                )
            return
        raise ValueError(
            f"Stage-1 latent {role} cache 的 action normalizer 表示不匹配: {path}. "
            "当前 Stage-2 配置要求 "
            f"{expected['statistics_version']} / {expected['representation']}；"
            f"cache 中为 statistics_version={version!r}, representation={representation!r}. "
            "请用当前 action_normalizer 配置重新运行 scripts/precompute_stage1_latents_stage2.py，"
            "或关闭 data.stage1_latent_cache.enabled 回退在线编码。"
        )

    def _load_intent_stage1_latent(self, ep_idx: int) -> Optional[Dict[str, torch.Tensor]]:
        if not (self.stage1_latent_cache_enabled and self.stage1_latent_cache_use_intent):
            return None
        path = self._stage1_latent_cache_path(role="intent", ep_idx=ep_idx)
        episode = self.episodes[ep_idx]
        intent_ds = episode.get("intent_lerobot_ds", episode["lerobot_ds"])
        payload = self._load_stage1_latent_payload(
            path,
            role="intent",
            action_stats=intent_ds.preprocess_stats,
        )
        if payload is None:
            return None
        return {
            "intent_fused_tokens": payload["fused_tokens"].float(),
            "intent_fused_token_validity": (
                payload["fused_token_validity"].bool()
                if payload.get("fused_token_validity") is not None
                else None
            ),
        }

    def _load_window_stage1_latent(
        self,
        ep_idx: int,
        start_idx: Optional[int],
    ) -> Optional[Dict[str, Any]]:
        if not (self.stage1_latent_cache_enabled and self.stage1_latent_cache_use_windows):
            return None
        if start_idx is None:
            candidates = self._stage1_window_cache_candidates(ep_idx)
            if not candidates:
                missing = self._stage1_latent_cache_path(role="window", ep_idx=ep_idx, start_idx=0)
                self._handle_missing_stage1_latent_cache(missing, role="window")
                return None
            path = random.choice(candidates)
            resolved_start_idx = self._parse_stage1_window_start(path)
        else:
            resolved_start_idx = int(start_idx)
            path = self._stage1_latent_cache_path(
                role="window",
                ep_idx=ep_idx,
                start_idx=resolved_start_idx,
            )
        episode = self.episodes[ep_idx]
        target_ds = episode.get("target_lerobot_ds", episode["lerobot_ds"])
        actor_ds = episode.get("actor_lerobot_ds", episode["lerobot_ds"])
        cache_action_stats = getattr(self, "stage1_cache_action_stats", target_ds.preprocess_stats)
        payload = self._load_stage1_latent_payload(
            path,
            role="window",
            action_stats=cache_action_stats,
            state_stats=actor_ds.state_preprocess_stats,
        )
        if payload is None:
            return None
        payload = self._normalize_window_stage1_latent_payload(payload)
        metadata = dict(payload.get("metadata", {}))
        # 文件名中的 start_idx 是训练采样和 cache 命中的主键；旧 cache 的 metadata
        # 可能缺字段或写入过不合法时间戳，这里用文件名/主键兜住时间一致性检查。
        actor_start_idx = int(resolved_start_idx)
        actor_current_t = int(metadata.get("current_t", actor_start_idx))
        actor_visual_end_t = min(
            int(metadata.get("visual_frame_t", actor_current_t)), actor_current_t
        )
        actor_visual_start_t = min(int(metadata.get("visual_start_t", actor_visual_end_t)), actor_visual_end_t)
        target_action_start_t = int(metadata.get("action_start_t", actor_current_t))
        if target_action_start_t < actor_current_t:
            target_action_start_t = actor_current_t
        target_action_end_t = int(metadata.get("action_end_t", target_action_start_t))
        target_action_end_t = max(target_action_end_t, target_action_start_t)
        target_visual_start_t = int(metadata.get("target_visual_start_t", target_action_start_t))
        target_visual_end_t = int(metadata.get("target_visual_end_t", target_visual_start_t))
        target_visual_end_t = max(target_visual_end_t, target_visual_start_t)
        return {
            "actor_fused_tokens": payload["actor_fused_tokens"].float(),
            "actor_fused_token_validity": (
                payload["actor_fused_token_validity"].bool()
                if payload.get("actor_fused_token_validity") is not None
                else None
            ),
            "target_fused_tokens": payload["target_fused_tokens"].float(),
            "target_fused_token_validity": (
                payload["target_fused_token_validity"].bool()
                if payload.get("target_fused_token_validity") is not None
                else None
            ),
            "actor_proprio": payload["actor_proprio"].float(),
            "actor_valid_mask": payload["actor_valid_mask"].float(),
            "action_gt": payload["action_gt"].float(),
            "action_gt_valid_mask": payload["action_gt_valid_mask"].float(),
            "actor_start_idx": actor_start_idx,
            "actor_current_t": actor_current_t,
            "actor_visual_start_t": actor_visual_start_t,
            "actor_visual_end_t": actor_visual_end_t,
            "actor_proprio_t": int(metadata.get("proprio_t", actor_current_t)),
            "target_action_start_t": target_action_start_t,
            "target_action_end_t": target_action_end_t,
            "target_visual_start_t": target_visual_start_t,
            "target_visual_end_t": target_visual_end_t,
        }

    def _unique_lerobot_datasets(self) -> List:
        seen = set()
        unique = []
        for ep in self.episodes:
            for role in ("intent", "actor", "target"):
                ds = ep.get(f"{role}_lerobot_ds", ep["lerobot_ds"])
                marker = id(ds)
                if marker in seen:
                    continue
                seen.add(marker)
                unique.append(ds)
        return unique

    def _iter_unique_raw_action_blocks(self):
        for ds in self._unique_lerobot_datasets():
            yield from ds.iter_raw_action_blocks()

    def _iter_unique_raw_state_blocks(self):
        for ds in self._unique_lerobot_datasets():
            yield from ds.iter_raw_state_blocks()

    def _iter_stage2_actor_relative_fit_blocks(self):
        """Yield future chunks with actor-current-frame anchors for Stage-2 auto-fit."""
        yielded = 0
        fit_stride = max(1, self.actor_stride if self.actor_stride > 0 else self.pred_horizon)
        for ep in self.episodes:
            ds = ep["lerobot_ds"]
            local_idx = ep["local_ep_idx"]
            raw_state, _, raw_action, valid_mask = ds._load_state_action_and_valid_masks(ds.episodes[local_idx])
            T = raw_action.shape[0]
            if T <= 1:
                continue
            max_start = max(0, T - self.pred_horizon)
            for start_idx in range(0, max_start + 1, fit_stride):
                action_start = start_idx
                action_end = min(T, action_start + self.pred_horizon)
                if action_start >= action_end:
                    continue
                yielded += 1
                yield (
                    raw_action[action_start:action_end],
                    valid_mask[action_start:action_end],
                    raw_state[start_idx],
                )

        if yielded == 0:
            yield from self._iter_unique_raw_action_blocks()

    def _actor_start_indices(self, actor_idx: int) -> List[Optional[int]]:
        if self.actor_stride <= 0:
            return [None]
        num_frames = self.episodes[actor_idx]['num_frames']
        max_start = num_frames - self.pred_horizon
        if max_start < 0:
            return [0]
        min_start = min(self._minimum_actor_target_start(), max_start)
        return list(range(min_start, max_start + 1, self.actor_stride))

    def _minimum_actor_target_start(self) -> int:
        """Target steps required to provide a complete Actor history window."""
        if not getattr(self, "multirate_sampling_enabled", False):
            return 0
        actor_cfg = self.role_temporal_sampling["actor"]
        target_cfg = self.role_temporal_sampling["target"]
        actor_fps = float(actor_cfg.get("action_fps") or 0.0)
        target_fps = float(target_cfg.get("action_fps") or 0.0)
        if actor_fps <= 0.0 or target_fps <= 0.0:
            return 0
        return int(math.ceil(self.actor_history_frames * target_fps / actor_fps))

    def _append_pair_candidates(
        self,
        candidates: Dict[str, List],
        *,
        pair_type: str,
        intent_indices: List[int],
        actor_indices: List[int],
        task_id: str,
    ) -> None:
        for intent_idx in intent_indices:
            for actor_idx in actor_indices:
                if not self.allow_self_combination and intent_idx == actor_idx:
                    continue
                for start_idx in self._actor_start_indices(actor_idx):
                    candidates[pair_type].append(
                        self._make_combination(
                            intent_ep_idx=intent_idx,
                            actor_ep_idx=actor_idx,
                            actor_start_idx=start_idx,
                            task_id=task_id,
                            pair_type=pair_type,
                        )
                    )

    def _materialize_pair_ratios(
        self,
        candidates: Dict[str, List],
        *,
        shuffle: bool,
    ) -> List:
        positive = {
            key: float(value)
            for key, value in self.stage2_sampling_ratio.items()
            if float(value) > 0 and candidates.get(key)
        }
        if not positive:
            return []

        total_available = sum(len(candidates[key]) for key in positive)
        weight_sum = sum(positive.values())
        combinations: List = []
        for pair_type, weight in positive.items():
            pool = list(candidates[pair_type])
            if shuffle:
                random.shuffle(pool)
            target_count = max(1, int(round(total_available * weight / weight_sum)))
            if len(pool) >= target_count:
                combinations.extend(pool[:target_count])
                continue
            repeats = math.ceil(target_count / max(len(pool), 1))
            expanded = (pool * repeats)[:target_count]
            combinations.extend(expanded)
        if shuffle:
            random.shuffle(combinations)
        return combinations

    def _generate_cross_combinations(self, shuffle: bool = True) -> List[Dict]:
        """生成 Stage-2 意图×执行组合。"""
        if self.pair_mode in {"actor_window_random_intent", "actor_window_fixed_intent"}:
            return self._generate_actor_window_random_intent_combinations(shuffle=shuffle)
        if self.pair_mode == "same_dataset_task":
            return self._generate_same_dataset_task_combinations(shuffle=shuffle)

        candidates: Dict[str, List] = {"H_H": [], "H_R": [], "R_R": []}
        for task_id, ep_indices in self.task_to_episodes.items():
            human_indices = [idx for idx in ep_indices if self.episodes[idx]["source_type"] == "human"]
            robot_indices = [idx for idx in ep_indices if self.episodes[idx]["source_type"] == "robot"]
            if len(human_indices) >= (1 if self.allow_self_combination else 2):
                self._append_pair_candidates(
                    candidates,
                    pair_type="H_H",
                    intent_indices=human_indices,
                    actor_indices=human_indices,
                    task_id=task_id,
                )
            if human_indices and robot_indices:
                self._append_pair_candidates(
                    candidates,
                    pair_type="H_R",
                    intent_indices=human_indices,
                    actor_indices=robot_indices,
                    task_id=task_id,
                )
            if len(robot_indices) >= (1 if self.allow_self_combination else 2):
                self._append_pair_candidates(
                    candidates,
                    pair_type="R_R",
                    intent_indices=robot_indices,
                    actor_indices=robot_indices,
                    task_id=task_id,
                )

        self.pair_type_counts = {key: len(value) for key, value in candidates.items()}
        return self._materialize_pair_ratios(candidates, shuffle=shuffle)

    def _generate_actor_window_random_intent_combinations(self, shuffle: bool = True) -> Sequence:
        """Pair actor windows with online-random or task-first fixed intent."""
        pair_type = self.pair_mode
        fixed_intent_mode = pair_type == "actor_window_fixed_intent"
        blocks: List[Dict[str, Any]] = []
        min_episode_count = 1 if self.allow_self_combination else 2
        total = 0
        for task_id, ep_indices in self.task_to_episodes.items():
            if len(ep_indices) < min_episode_count:
                continue

            all_intents = [int(idx) for idx in ep_indices]
            fixed_intent_idx = all_intents[0] if fixed_intent_mode else None
            actor_slots: List[tuple[int, Optional[int]]] = []
            for actor_idx in ep_indices:
                # A task-fixed intent cannot remain fixed while also avoiding a
                # self-pair, so keep the inherited no-self contract by reserving
                # that episode exclusively for the intent branch.
                if fixed_intent_idx == int(actor_idx) and not self.allow_self_combination:
                    continue
                for start_idx in self._actor_start_indices(actor_idx):
                    actor_slots.append((int(actor_idx), start_idx))
            if not actor_slots:
                continue
            if shuffle:
                random.shuffle(actor_slots)

            all_intents = [int(idx) for idx in ep_indices]
            fixed_intent_idx = all_intents[0] if fixed_intent_mode else None
            intent_pools: Dict[int, List[int]] = {}
            for actor_idx in ep_indices:
                actor_idx = int(actor_idx)
                if fixed_intent_mode:
                    pool = (
                        [int(fixed_intent_idx)]
                        if self.allow_self_combination or actor_idx != fixed_intent_idx
                        else []
                    )
                elif self.allow_self_combination:
                    pool = list(all_intents)
                else:
                    pool = [int(idx) for idx in all_intents if int(idx) != actor_idx]
                if not pool:
                    continue
                intent_pools[actor_idx] = pool

            actor_slots = [slot for slot in actor_slots if int(slot[0]) in intent_pools]
            if not actor_slots:
                continue
            block = {
                "task_id": task_id,
                "actor_slots": actor_slots,
                "intent_pools": intent_pools,
                "count": len(actor_slots),
            }
            if fixed_intent_idx is not None:
                block["fixed_intent_idx"] = fixed_intent_idx
            blocks.append(block)
            total += int(block["count"])

        self.pair_type_counts = {pair_type: total}
        return ActorWindowIntentIndex(
            blocks,
            compact=self.compact_combinations,
            random_intent=(
                self.pair_mode == "actor_window_random_intent" and self.split == "train"
            ),
            pair_type=pair_type,
        )

    def _generate_same_dataset_task_combinations(self, shuffle: bool = True) -> List:
        """在每个 dataset root 的同一任务内部生成 intent×actor 组合。"""
        pair_type = "same_dataset_task"
        if not shuffle:
            blocks: List[Dict[str, Any]] = []
            min_episode_count = 1 if self.allow_self_combination else 2
            total = 0
            for task_id, ep_indices in self.task_to_episodes.items():
                if len(ep_indices) < min_episode_count:
                    continue

                actor_slots: List[tuple[int, Optional[int]]] = []
                actor_slot_ranges: Dict[int, tuple[int, int]] = {}
                for actor_idx in ep_indices:
                    start = len(actor_slots)
                    for start_idx in self._actor_start_indices(actor_idx):
                        actor_slots.append((int(actor_idx), start_idx))
                    actor_slot_ranges[int(actor_idx)] = (start, len(actor_slots))
                if not actor_slots:
                    continue

                total_actor_slots = len(actor_slots)
                intent_offsets = [0]
                for intent_idx in ep_indices:
                    self_start, self_end = actor_slot_ranges[int(intent_idx)]
                    self_slots = self_end - self_start
                    count = total_actor_slots if self.allow_self_combination else total_actor_slots - self_slots
                    if count <= 0:
                        continue
                    intent_offsets.append(intent_offsets[-1] + count)
                if intent_offsets[-1] <= 0:
                    continue

                block = {
                    "task_id": task_id,
                    "ep_indices": [int(idx) for idx in ep_indices],
                    "actor_slots": actor_slots,
                    "actor_slot_ranges": actor_slot_ranges,
                    "intent_offsets": intent_offsets,
                    "allow_self_combination": self.allow_self_combination,
                    "count": intent_offsets[-1],
                }
                blocks.append(block)
                total += int(block["count"])

            self.pair_type_counts = {pair_type: total}
            return SameDatasetTaskCombinationIndex(
                blocks,
                compact=getattr(self, "compact_combinations", False),
            )

        candidates: Dict[str, List] = {pair_type: []}
        min_episode_count = 1 if self.allow_self_combination else 2
        for task_id, ep_indices in self.task_to_episodes.items():
            if len(ep_indices) < min_episode_count:
                continue
            self._append_pair_candidates(
                candidates,
                pair_type=pair_type,
                intent_indices=list(ep_indices),
                actor_indices=list(ep_indices),
                task_id=task_id,
            )

        combinations = list(candidates[pair_type])
        if shuffle:
            random.shuffle(combinations)
        self.pair_type_counts = {pair_type: len(combinations)}
        return combinations

    def _preload_episodes_to_memory(self):
        """将所有 episode 数据预加载到内存，消除训练循环的磁盘 IO 开销。

        执行时机：dataset 初始化阶段（一次性，之后不再磁盘读取）

        性能说明：
          - 依赖 LeRobotDataset.__getitem__ 中的进程本地 parquet 缓存
            (_read_parquet_cached)，同一 parquet 文件只读一次磁盘，
            大幅缩短预加载耗时（如 50 个 episode 共享一个 parquet 文件时
            仅读磁盘 1 次而非 50 次）
          - 视频逐 episode 解码（VideoReader），无法合并，但只做一次
          - 预加载完成后训练循环中 __getitem__ 仅做张量切片，CPU 占用极低
        """
        print(f"\n[Stage2] 预加载 {len(self.episodes)} 个 episodes 到内存 "
              f"(split={self.split})...")
        success = 0
        for i, ep in enumerate(tqdm(self.episodes, desc="  预加载 episodes", ncols=80)):
            for role in ("intent", "actor", "target"):
                try:
                    ds = ep.get(f'{role}_lerobot_ds', ep['lerobot_ds'])
                    local_ep_idx = ep.get(f'{role}_local_ep_idx', ep['local_ep_idx'])
                    data = ds[local_ep_idx]
                    # 只保留训练所需张量，丢弃 episode_length 等附加字段。
                    self._episode_cache[(role, i)] = {
                        'demo_vision_features': data['demo_vision_features'],
                        'visual_feature_kind': data.get('visual_feature_kind'),
                        'vision_attention_mask': data.get('vision_attention_mask'),
                        'camera_valid_mask': data.get('camera_valid_mask'),
                        'sampled_video_indices': data.get('sampled_video_indices'),
                        'sampled_action_indices': data.get('sampled_action_indices'),
                        'vjepa_cache_metadata': data.get('vjepa_cache_metadata'),
                        'demo_action': data['demo_action'],
                        'raw_action_abs': data['raw_action_abs'],
                        'action_rel': data['action_rel'],
                        'action_norm': data['action_norm'],
                        'anchor_state': data['anchor_state'],
                        'valid_mask': data['valid_mask'],
                        'demo_state': data['demo_state'],
                        'raw_state_abs': data['raw_state_abs'],
                        'state_valid_mask': data['state_valid_mask'],
                        'normalizer_stats': data.get('normalizer_stats'),
                        'state_normalizer_stats': data.get('state_normalizer_stats'),
                    }
                    success += 1
                except Exception as e:
                    print(f"\n  ⚠️  预加载 episode {i}/{role} 失败 "
                          f"(task={ep.get('task_id', '?')}): {e}")
                    self._episode_cache[(role, i)] = None

        # 估算内存占用（以成功加载的第一个 episode 为样本）
        if success > 0:
            sample_val = next(v for v in self._episode_cache.values() if v is not None)
            bytes_per_ep = sum(t.nbytes for t in sample_val.values() if isinstance(t, torch.Tensor))
            total_mb = success * bytes_per_ep / 1024 / 1024
            print(f"[Stage2] ✅ 预加载完成: {success}/{3 * len(self.episodes)} role-episodes, "
                  f"约 {total_mb:.1f} MB")
        else:
            print("[Stage2] ⚠️  预加载失败，将回退到训练时磁盘读取")

    def __len__(self) -> int:
        return len(self.combinations)

    def _episode_sample_length_record(self, ep_idx: int) -> Dict[str, float | int | bool | str]:
        """返回单个 episode 在当前采样配置下的长度估计，不触发真实视频/动作读取。"""
        ep = self.episodes[int(ep_idx)]
        lerobot_ds = ep.get("intent_lerobot_ds", ep["lerobot_ds"])
        local_ep_idx = int(ep.get("intent_local_ep_idx", ep["local_ep_idx"]))
        episode = lerobot_ds.episodes[local_ep_idx]
        record = dict(lerobot_ds.estimate_sample_lengths(episode))
        record["dataset_name"] = str(ep.get("dataset_name", ""))
        record["dataset_group"] = str(ep.get("dataset_group", ""))
        record["source_type"] = str(ep.get("source_type", ""))
        record["robot_id"] = str(ep.get("robot_id", ""))
        record["task_id"] = str(ep.get("raw_task_id", ep.get("task_id", "")))
        record["match_task_id"] = str(ep.get("match_task_id", ""))
        record["episode_index"] = int(episode.get("episode_index", -1))
        return record

    def get_sample_length_records(self) -> List[Dict[str, float | int | bool | str | List[str]]]:
        """按 Stage-2 combination 顺序返回长度记录，供 padding-budget sampler 使用。

        Stage-2 的可变长度主要来自 intent 完整 episode；actor history、target
        visual window 和 future action chunk 在当前配置下长度固定。因此这里用
        intent episode 的采样后 video/action 长度估计 padding 成本，同时把 actor
        来源也写入记录，方便梯度累积窗口做 dataset/task 打散。
        """
        episode_records: Dict[int, Dict[str, float | int | bool | str]] = {}

        def _record_for(ep_idx: int) -> Dict[str, float | int | bool | str]:
            ep_idx = int(ep_idx)
            if ep_idx not in episode_records:
                episode_records[ep_idx] = self._episode_sample_length_record(ep_idx)
            return episode_records[ep_idx]

        records: List[Dict[str, float | int | bool | str | List[str]]] = []
        for combo in self.combinations:
            intent_idx = int(self._combo_get(combo, "intent_ep_idx"))
            actor_idx = int(self._combo_get(combo, "actor_ep_idx"))
            intent_record = dict(_record_for(intent_idx))
            actor_record = _record_for(actor_idx)
            task_id = str(self._combo_get(combo, "task_id", intent_record.get("match_task_id", "")))

            intent_dataset = str(intent_record.get("dataset_name", ""))
            actor_dataset = str(actor_record.get("dataset_name", ""))
            intent_group = str(intent_record.get("dataset_group", ""))
            actor_group = str(actor_record.get("dataset_group", ""))
            intent_raw_task = str(intent_record.get("task_id", ""))
            actor_raw_task = str(actor_record.get("task_id", ""))

            intent_record.update(
                {
                    "task_id": task_id,
                    "raw_task_id": actor_raw_task,
                    "pair_type": str(self._combo_get(combo, "pair_type", "")),
                    "robot_id": str(actor_record.get("robot_id", "")),
                    "dataset_name": [intent_dataset, actor_dataset],
                    "dataset_group": [intent_group, actor_group],
                    "source_type": [
                        str(intent_record.get("source_type", "")),
                        str(actor_record.get("source_type", "")),
                    ],
                    "intent_dataset_name": intent_dataset,
                    "actor_dataset_name": actor_dataset,
                    "intent_task_id": intent_raw_task,
                    "actor_task_id": actor_raw_task,
                    "source_key": f"{intent_dataset}:{intent_raw_task}->{actor_dataset}:{actor_raw_task}",
                }
            )
            records.append(intent_record)
        return records

    @staticmethod
    def _vision_time_dim(vision: torch.Tensor) -> int:
        if vision.dim() == 5:
            return 0
        if vision.dim() == 4:
            # raw image: [T,3,H,W]；cached V-JEPA: [V,T,P,D]
            if vision.shape[1] == 3 and vision.shape[2] == vision.shape[3]:
                return 0
            return 1
        if vision.dim() == 3:
            return 0
        raise ValueError(f"Unsupported vision tensor shape: {tuple(vision.shape)}")

    def _vision_time_len(self, vision: torch.Tensor) -> int:
        return int(vision.shape[self._vision_time_dim(vision)])

    def _take_vision_indices(self, vision: torch.Tensor, indices: List[int]) -> torch.Tensor:
        time_dim = self._vision_time_dim(vision)
        max_t = max(self._vision_time_len(vision) - 1, 0)
        idx = torch.as_tensor(
            [min(max(int(i), 0), max_t) for i in indices],
            dtype=torch.long,
            device=vision.device,
        )
        return torch.index_select(vision, dim=time_dim, index=idx)

    def _zero_vision_like(self, vision: torch.Tensor, length: int) -> torch.Tensor:
        time_dim = self._vision_time_dim(vision)
        shape = list(vision.shape)
        shape[time_dim] = int(length)
        return torch.zeros(*shape, dtype=vision.dtype, device=vision.device)

    @staticmethod
    def _to_index_list(value) -> List[int]:
        if value is None:
            return []
        if isinstance(value, torch.Tensor):
            return [int(v) for v in value.detach().cpu().reshape(-1).tolist()]
        if isinstance(value, np.ndarray):
            return [int(v) for v in value.reshape(-1).tolist()]
        return [int(v) for v in list(value)]

    @staticmethod
    def _nearest_position(sorted_values: List[int], target: int) -> int:
        if not sorted_values:
            return 0
        lo, hi = 0, len(sorted_values)
        while lo < hi:
            mid = (lo + hi) // 2
            if sorted_values[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        if lo <= 0:
            return 0
        if lo >= len(sorted_values):
            return len(sorted_values) - 1
        left = lo - 1
        right = lo
        if abs(sorted_values[left] - target) <= abs(sorted_values[right] - target):
            return left
        return right

    @staticmethod
    def _causal_position(sorted_values: List[int], target: int) -> int:
        """Return the last position whose timestamp/index is not after target."""
        if not sorted_values:
            return 0
        lo, hi = 0, len(sorted_values)
        while lo < hi:
            mid = (lo + hi) // 2
            if sorted_values[mid] <= target:
                lo = mid + 1
            else:
                hi = mid
        return max(0, lo - 1)

    def _cached_tubelet_size(self, data: Optional[Dict]) -> int:
        if not data or str(data.get("visual_feature_kind", "")) != "vjepa_precomputed":
            return 1
        metadata = data.get("vjepa_cache_metadata") or {}
        visual_encoder = metadata.get("visual_encoder") or {}
        return max(1, int(visual_encoder.get("tubelet_size", 2)))

    def _visual_token_indices_for_action_frames(
        self,
        *,
        data: Optional[Dict],
        frame_indices: List[int],
    ) -> List[int]:
        if not data:
            return [int(idx) // max(int(self.sparse_sample_rate), 1) for idx in frame_indices]

        action_indices = self._to_index_list(data.get("sampled_action_indices"))
        video_indices = self._to_index_list(data.get("sampled_video_indices"))
        tubelet_size = self._cached_tubelet_size(data)
        visual_indices: List[int] = []
        for frame_idx in frame_indices:
            action_pos = max(0, min(int(frame_idx), len(action_indices) - 1)) if action_indices else int(frame_idx)
            source_frame_idx = action_indices[action_pos] if action_indices else action_pos
            if video_indices:
                video_pos = self._nearest_position(video_indices, source_frame_idx)
            else:
                video_pos = source_frame_idx // max(int(self.sparse_sample_rate), 1)
            visual_indices.append(int(video_pos) // tubelet_size)
        return visual_indices

    def _select_vision_window(
        self,
        vision: torch.Tensor,
        frame_indices: List[int],
        frame_validity: List[bool],
        *,
        data: Optional[Dict] = None,
        vision_attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        visual_indices = self._visual_token_indices_for_action_frames(
            data=data,
            frame_indices=frame_indices,
        )
        return self._select_vision_token_window(
            vision,
            visual_indices,
            frame_validity,
            vision_attention_mask=vision_attention_mask,
        )

    def _select_vision_token_window(
        self,
        vision: torch.Tensor,
        visual_indices: List[int],
        token_validity: List[bool],
        *,
        vision_attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select already-resolved visual token indices without time remapping."""
        if len(visual_indices) != len(token_validity):
            raise ValueError(
                "visual_indices and token_validity must have the same length, "
                f"got {len(visual_indices)} and {len(token_validity)}"
            )
        selected = self._take_vision_indices(vision, visual_indices)
        valid = torch.as_tensor(token_validity, dtype=torch.bool, device=vision.device)
        if vision_attention_mask is not None:
            mask = torch.as_tensor(vision_attention_mask, dtype=torch.bool, device=vision.device).reshape(-1)
            if mask.numel() > 0:
                clamped = [
                    min(max(int(idx), 0), int(mask.numel()) - 1)
                    for idx in visual_indices
                ]
                token_valid = mask[
                    torch.as_tensor(clamped, dtype=torch.long, device=vision.device)
                ]
                valid = valid & token_valid
        if not valid.all():
            zero = self._zero_vision_like(vision, len(visual_indices))
            time_dim = self._vision_time_dim(selected)
            view_shape = [1] * selected.dim()
            view_shape[time_dim] = valid.numel()
            selected = torch.where(valid.view(*view_shape), selected, zero)
        return selected, valid

    def _select_cached_actor_visual_window(
        self,
        vision: torch.Tensor,
        *,
        current_action_frame: int,
        data: Dict,
        vision_attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, List[int]]:
        """Select the actor image window directly from adjacent V-JEPA tokens.

        Only the current actor time is aligned once to the cache. Earlier image
        inputs are the immediately preceding cache entries, rather than action
        frames spaced at the action rate and subsequently mapped to the cache.
        This prevents a low-rate V-JEPA cache from yielding duplicated image
        tokens for e.g. ``start_idx - 1`` and ``start_idx``.
        """
        if str(data.get("visual_feature_kind", "")) != "vjepa_precomputed":
            raise ValueError("cached actor visual selection requires vjepa_precomputed features")

        current_visual_idx = self._visual_token_indices_for_action_frames(
            data=data,
            frame_indices=[int(current_action_frame)],
        )[0]
        visual_len = self._vision_time_len(vision)
        if visual_len <= 0:
            raise ValueError("V-JEPA cache contains no temporal tokens")
        first_visual_idx = current_visual_idx - self.actor_history_frames
        visual_indices: List[int] = []
        visual_validity: List[bool] = []
        for visual_idx in range(first_visual_idx, current_visual_idx + 1):
            is_valid = 0 <= visual_idx < visual_len
            visual_indices.append(min(max(visual_idx, 0), max(visual_len - 1, 0)))
            visual_validity.append(is_valid)

        selected, valid = self._select_vision_token_window(
            vision,
            visual_indices,
            visual_validity,
            vision_attention_mask=vision_attention_mask,
        )
        return selected, valid, visual_indices

    def _select_adjacent_target_visual_tokens(
        self,
        vision: torch.Tensor,
        *,
        action_start: int,
        data: Dict,
        vision_attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, List[int]]:
        """Select adjacent V-JEPA tokens without action-frame remapping.

        ``k`` is anchored causally from ``action_start``.  The second token is
        zeroed and marked invalid when ``k + 1`` is outside the cached token
        axis; it is never replaced by a duplicate of token ``k``.
        """
        if str(data.get("visual_feature_kind", "")) != "vjepa_precomputed":
            raise ValueError("adjacent V-JEPA selection requires vjepa_precomputed features")
        action_indices = self._to_index_list(data.get("sampled_action_indices"))
        video_indices = self._to_index_list(data.get("sampled_video_indices"))
        action_pos = (
            max(0, min(int(action_start), len(action_indices) - 1))
            if action_indices
            else int(action_start)
        )
        source_frame_idx = action_indices[action_pos] if action_indices else action_pos
        if video_indices and self.target_visual_selection == "adjacent_vjepa_raw_frames":
            # Start at the first target-rate visual frame on/after the action
            # block boundary. This yields exactly the eight future raw frames
            # represented by four tubelet=2 cache tokens.
            video_pos = min(bisect_left(video_indices, source_frame_idx), len(video_indices) - 1)
        else:
            video_pos = (
                self._causal_position(video_indices, source_frame_idx)
                if video_indices
                else source_frame_idx // max(int(self.sparse_sample_rate), 1)
            )
        tubelet_size = self._cached_tubelet_size(data)
        if self.target_visual_selection == "adjacent_vjepa_raw_frames":
            token_idx = math.ceil(int(video_pos) / tubelet_size)
        else:
            token_idx = int(video_pos) // tubelet_size
        visual_len = self._vision_time_len(vision)
        if visual_len <= 0:
            raise ValueError("V-JEPA cache contains no temporal tokens")
        if self.target_visual_selection == "adjacent_vjepa_raw_frames":
            token_count = math.ceil(
                self.target_visual_frames / tubelet_size
            )
        else:
            token_count = 2
        token_indices = list(range(token_idx, token_idx + token_count))
        token_validity = [0 <= idx < visual_len for idx in token_indices]
        selected, valid = self._select_vision_token_window(
            vision,
            token_indices,
            token_validity,
            vision_attention_mask=vision_attention_mask,
        )
        return selected, valid, token_indices

    def _history_frame_indices(self, start_idx: int) -> tuple[List[int], List[bool]]:
        indices = []
        validity = []
        for offset in range(self.actor_history_frames, -1, -1):
            frame_idx = int(start_idx) - offset
            if frame_idx < 0:
                indices.append(0)
                validity.append(False)
            else:
                indices.append(frame_idx)
                validity.append(True)
        return indices, validity

    def _causal_actor_raw_frame_indices(self, data: Dict, start_idx: int) -> List[int]:
        """Resolve previous/current raw video frames without looking into the future."""
        action_indices = self._to_index_list(data.get("sampled_action_indices"))
        video_indices = self._to_index_list(data.get("sampled_video_indices"))
        action_pos = (
            max(0, min(int(start_idx), len(action_indices) - 1))
            if action_indices
            else int(start_idx)
        )
        current_source_frame = action_indices[action_pos] if action_indices else action_pos
        if video_indices:
            if video_indices[0] > current_source_frame:
                # Defensive fallback for sampling plans that do not start at
                # source frame zero: decode the current raw frame twice rather
                # than taking a future sampled-video entry.
                return [current_source_frame, current_source_frame]
            current_video_pos = self._causal_position(video_indices, current_source_frame)
            previous_video_pos = max(current_video_pos - 1, 0)
            resolved = [video_indices[previous_video_pos], video_indices[current_video_pos]]
            if any(index > current_source_frame for index in resolved):
                raise RuntimeError("causal actor frame selection produced a future frame")
            return resolved
        step = max(int(self.sparse_sample_rate), 1)
        current_video_frame = max(0, (current_source_frame // step) * step)
        return [max(0, current_video_frame - step), current_video_frame]

    def _process_action_tensors(
        self,
        raw_action_abs: torch.Tensor,
        valid_mask: torch.Tensor,
        stats: Optional[Dict[str, np.ndarray]],
        *,
        anchor_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Convert raw D324 tensors to relative and normalized tensors."""
        raw_np = raw_action_abs.detach().cpu().numpy().astype(np.float32)
        mask_np = valid_mask.detach().cpu().numpy().astype(np.float32)
        anchor_np = None
        if anchor_state is not None:
            anchor_np = anchor_state.detach().cpu().numpy().astype(np.float32)

        processed = make_processed_action_sample(
            raw_np,
            mask_np,
            stats,
            anchor_state=anchor_np,
        )
        device = raw_action_abs.device
        dtype = raw_action_abs.dtype
        return {
            'raw_action_abs': torch.from_numpy(processed['raw_action_abs']).to(device=device, dtype=dtype),
            'anchor_state': torch.from_numpy(processed['anchor_state']).to(device=device, dtype=dtype),
            'action_rel': torch.from_numpy(processed['action_rel']).to(device=device, dtype=dtype),
            'action_norm': torch.from_numpy(processed['action_norm']).to(device=device, dtype=dtype),
            'valid_mask': torch.from_numpy(processed['valid_mask']).to(device=device, dtype=dtype),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        combination = self.combinations[idx]
        intent_ep_idx = int(self._combo_get(combination, "intent_ep_idx"))
        actor_ep_idx = int(self._combo_get(combination, "actor_ep_idx"))
        actor_start_idx = self._combo_get(combination, "actor_start_idx", None)  # None = 随机采样
        task_id = str(self._combo_get(combination, "task_id"))
        pair_type = str(self._combo_get(combination, "pair_type", "H_H"))
        intent_latent = None
        window_latent = None

        try:
            if self.stage1_latent_cache_enabled:
                intent_latent = self._load_intent_stage1_latent(intent_ep_idx)
                window_latent = self._load_window_stage1_latent(actor_ep_idx, actor_start_idx)
                if (
                    self.stage1_latent_cache_missing_policy == "error"
                    and intent_latent is not None
                    and window_latent is not None
                ):
                    return {
                        **intent_latent,
                        **window_latent,
                        'normalizer_stats': self.preprocess_stats,
                        'task_id': task_id,
                        'raw_task_id': self.episodes[actor_ep_idx].get('raw_task_id', task_id),
                        'pair_type': pair_type,
                        'intent_source_type': self.episodes[intent_ep_idx].get('source_type', 'human'),
                        'actor_source_type': self.episodes[actor_ep_idx].get('source_type', 'human'),
                        'robot_id': self.episodes[actor_ep_idx].get('robot_id', 'human'),
                        'actor_ep_idx': actor_ep_idx,
                    }

            intent_data = None if intent_latent is not None else self._load_intent_episode(intent_ep_idx)
            actor_data = None if window_latent is not None else self._load_actor_episode(actor_ep_idx, start_idx=actor_start_idx)
            
            # 应用数据增强（仅在训练集且启用增强时）
            if self.augment and self.augmentor is not None:
                if intent_data is None or actor_data is None:
                    raise RuntimeError("离线 Stage-1 latent cache 与 Stage-2 数据增强不兼容，请关闭 cache 或增强。")
                intent_data, actor_data = self._apply_augmentation(intent_data, actor_data)

            sample = {
                'task_id': task_id,
                'raw_task_id': self.episodes[actor_ep_idx].get('raw_task_id', task_id),
                'pair_type': pair_type,
                'intent_source_type': self.episodes[intent_ep_idx].get('source_type', 'human'),
                'actor_source_type': self.episodes[actor_ep_idx].get('source_type', 'human'),
                'robot_id': self.episodes[actor_ep_idx].get('robot_id', 'human'),
                'actor_ep_idx': actor_ep_idx,            # int - 全局 episode 索引（视频加载用）
            }

            if intent_latent is not None:
                sample.update(intent_latent)
            elif intent_data is not None:
                sample.update(
                    {
                        'intent_vision_features': intent_data['vision'],   # [T_intent, ...]
                        'intent_vision_attention_mask': intent_data['vision_attention_mask'],
                        'intent_camera_valid_mask': intent_data.get('camera_valid_mask'),
                        'intent_action': intent_data['action'],            # [T_intent, 324]
                        'intent_raw_action_abs': intent_data['raw_action_abs'],
                        'intent_action_rel': intent_data['action_rel'],
                        'intent_anchor_state': intent_data['anchor_state'],
                        'intent_valid_mask': intent_data['valid_mask'],    # [T_intent, 324]
                    }
                )

            if window_latent is not None:
                sample.update(window_latent)
                sample['normalizer_stats'] = self.preprocess_stats
            elif actor_data is not None:
                sample.update(
                    {
                        'actor_vision_features': actor_data['vision'],
                        'actor_vision_attention_mask': actor_data['vision_attention_mask'],
                        'actor_camera_valid_mask': actor_data.get('camera_valid_mask'),
                        'actor_proprio': actor_data['proprio'],
                        'actor_valid_mask': actor_data['proprio_valid_mask'],
                        'actor_proprio_raw_abs': actor_data['proprio_raw_abs'],
                        'actor_proprio_rel': actor_data['proprio_rel'],
                        'actor_anchor_state': actor_data['anchor_state'],
                        'action_gt': actor_data['action_gt'],              # [pred_horizon, 324]
                        'action_gt_raw_abs': actor_data['action_gt_raw_abs'],
                        'action_gt_rel': actor_data['action_gt_rel'],
                        'action_gt_camera_delta': actor_data['action_gt_camera_delta'],
                        'action_gt_valid_mask': actor_data.get(
                            'action_gt_valid_mask',
                            torch.ones(self.pred_horizon, dtype=torch.bool),
                        ),
                        'target_vision_features': actor_data['target_vision'],
                        'target_vision_attention_mask': actor_data['target_vision_attention_mask'],
                        'target_camera_valid_mask': (
                            actor_data.get('camera_valid_mask')
                            if self.load_target_visual
                            else None
                        ),
                        'normalizer_stats': actor_data.get('normalizer_stats', self.preprocess_stats),
                        'state_normalizer_stats': actor_data.get(
                            'state_normalizer_stats',
                            self.state_preprocess_stats,
                        ),
                        'actor_start_idx': actor_data.get('start_idx', 0),  # int - episode 内帧偏移
                        'actor_current_t': actor_data.get(
                            'current_t', actor_data.get('start_idx', 0)
                        ),
                        'actor_visual_start_t': actor_data.get(
                            'visual_start_t',
                            actor_data.get('visual_frame_t', actor_data.get('start_idx', 0)),
                        ),
                        'actor_visual_end_t': actor_data.get('visual_frame_t', actor_data.get('start_idx', 0)),
                        'actor_proprio_t': actor_data.get(
                            'proprio_t', actor_data.get('start_idx', 0)
                        ),
                        'target_action_start_t': actor_data.get('action_start_t', actor_data.get('start_idx', 0)),
                        'target_action_end_t': actor_data.get(
                            'action_end_t',
                            actor_data.get('start_idx', 0) + self.pred_horizon - 1,
                        ),
                        'target_visual_start_t': actor_data.get(
                            'target_visual_start_t',
                            actor_data.get('action_start_t', 1),
                        ),
                        'target_visual_end_t': actor_data.get(
                            'target_visual_end_t',
                            actor_data.get('action_start_t', 1),
                        ),
                    }
                )
            return sample
        except Exception as e:
            print(f"警告: 加载样本失败 (idx={idx}, task={task_id}): {e}")
            if bool(self.visual_feature_cache.get("enabled", False)):
                raise RuntimeError(
                    "Stage-2 已启用 V-JEPA feature cache，样本加载失败时不能回退到 "
                    "raw-image 零张量；请先修正缓存 metadata/路径/采样配置。"
                ) from e
            return {
                'intent_vision_features': torch.zeros(
                    1, 3, self.image_size, self.image_size),
                'intent_vision_attention_mask': torch.zeros(1, dtype=torch.bool),
                'intent_camera_valid_mask': torch.ones(1, dtype=torch.bool),
                'intent_action': torch.zeros(self.fallback_intent_steps, 324),
                'intent_raw_action_abs': torch.zeros(self.fallback_intent_steps, 324),
                'intent_action_rel': torch.zeros(self.fallback_intent_steps, 324),
                'intent_anchor_state': torch.zeros(324),
                'intent_valid_mask': torch.zeros(self.fallback_intent_steps, 324),
                'actor_vision_features': torch.zeros(self.actor_history_length, 3, self.image_size, self.image_size),
                'actor_vision_attention_mask': torch.zeros(self.actor_history_length, dtype=torch.bool),
                'actor_camera_valid_mask': torch.ones(1, dtype=torch.bool),
                'actor_proprio': torch.zeros(self.actor_history_length, 324),
                'actor_valid_mask': torch.zeros(self.actor_history_length, 324),
                'actor_proprio_raw_abs': torch.zeros(self.actor_history_length, 324),
                'actor_proprio_rel': torch.zeros(self.actor_history_length, 324),
                'actor_anchor_state': torch.zeros(324),
                'action_gt': torch.zeros(self.pred_horizon, 324),
                'action_gt_raw_abs': torch.zeros(self.pred_horizon, 324),
                'action_gt_rel': torch.zeros(self.pred_horizon, 324),
                'action_gt_camera_delta': torch.zeros(self.pred_horizon, 324),
                'action_gt_valid_mask': torch.zeros(self.pred_horizon, 324, dtype=torch.bool),
                'target_vision_features': torch.zeros(self.target_visual_frames, 3, self.image_size, self.image_size),
                'target_vision_attention_mask': torch.zeros(self.target_visual_frames, dtype=torch.bool),
                'target_camera_valid_mask': torch.ones(1, dtype=torch.bool),
                'normalizer_stats': self.preprocess_stats,
                'task_id': task_id,
                'raw_task_id': task_id,
                'pair_type': pair_type,
                'intent_source_type': 'human',
                'actor_source_type': 'human',
                'robot_id': 'human',
                'actor_ep_idx': actor_ep_idx,
                'actor_start_idx': 0,
                'actor_current_t': 0,
                'actor_visual_start_t': 0,
                'actor_visual_end_t': 0,
                'actor_proprio_t': 0,
                'target_action_start_t': 0,
                'target_action_end_t': self.pred_horizon - 1,
                'target_visual_start_t': 0,
                'target_visual_end_t': max(0, self.target_visual_frames - 1),
            }

    def load_intent_sample(self, idx: int) -> Dict[str, Any]:
        """Load only the intent episode for runtime demo encoding.

        ``__getitem__`` constructs a complete Stage-2 training pair, including
        actor and target windows. Runtime ``/encode_demo`` only consumes the
        intent branch, so loading the actor branch is both unnecessary and can
        incorrectly impose training-only cache requirements on raw-video demos.

        Unlike ``__getitem__``, this method deliberately lets loading errors
        propagate instead of returning an all-zero training fallback.
        """
        combination = self.combinations[idx]
        intent_ep_idx = int(self._combo_get(combination, "intent_ep_idx"))
        actor_ep_idx = int(self._combo_get(combination, "actor_ep_idx"))
        actor_start_idx = self._combo_get(combination, "actor_start_idx", None)
        task_id = str(self._combo_get(combination, "task_id"))
        pair_type = str(self._combo_get(combination, "pair_type", "H_H"))

        intent_data = self._load_intent_episode(intent_ep_idx)
        intent_episode = self.episodes[intent_ep_idx]
        intent_source_episode: Dict[str, Any] = {}
        intent_dataset = intent_episode.get(
            "intent_lerobot_ds", intent_episode.get("lerobot_ds")
        )
        intent_local_idx = intent_episode.get(
            "intent_local_ep_idx", intent_episode.get("local_ep_idx")
        )
        if intent_dataset is not None and intent_local_idx is not None:
            intent_source_episode = intent_dataset.episodes[int(intent_local_idx)]
        actor_episode = self.episodes[actor_ep_idx]
        return {
            "intent_vision_features": intent_data["vision"],
            "intent_vision_attention_mask": intent_data["vision_attention_mask"],
            "intent_camera_valid_mask": intent_data.get("camera_valid_mask"),
            "intent_action": intent_data["action"],
            "intent_raw_action_abs": intent_data["raw_action_abs"],
            "intent_action_rel": intent_data["action_rel"],
            "intent_anchor_state": intent_data["anchor_state"],
            "intent_valid_mask": intent_data["valid_mask"],
            "task_id": task_id,
            "raw_task_id": actor_episode.get("raw_task_id", task_id),
            "pair_type": pair_type,
            "robot_id": actor_episode.get("robot_id", "human"),
            "intent_ep_idx": intent_ep_idx,
            "intent_episode_index": intent_source_episode.get("episode_index"),
            "intent_episode_id": intent_source_episode.get("episode_id"),
            "actor_ep_idx": actor_ep_idx,
            "actor_start_idx": actor_start_idx,
        }

    def _load_base_episode(self, ep_idx: int, role: str = "target") -> Dict:
        """Load one episode once when callers share a thread pool."""
        role = str(role)
        cache_key = (role, int(ep_idx))
        cached = self._episode_cache.get(cache_key)
        # Backward compatibility for focused tests and old preloaded objects.
        if cached is None and role == "target":
            cached = self._episode_cache.get(ep_idx)
        if cached is not None:
            return cached

        # Focused tests sometimes construct this class via object.__new__.
        if not hasattr(self, "_runtime_episode_cache_lock"):
            self._runtime_episode_cache = OrderedDict()
            self._runtime_episode_cache_lock = threading.Lock()
            self._episode_load_locks = {}

        with self._runtime_episode_cache_lock:
            cached = self._runtime_episode_cache.get(cache_key)
            if cached is not None:
                self._runtime_episode_cache.move_to_end(cache_key)
                return cached
            load_lock = self._episode_load_locks.setdefault(cache_key, threading.Lock())

        with load_lock:
            # Another caller may have completed the load while this one waited.
            with self._runtime_episode_cache_lock:
                cached = self._runtime_episode_cache.get(cache_key)
                if cached is not None:
                    self._runtime_episode_cache.move_to_end(cache_key)
                    return cached

            ep = self.episodes[ep_idx]
            ds = ep.get(f'{role}_lerobot_ds', ep['lerobot_ds'])
            local_ep_idx = ep.get(f'{role}_local_ep_idx', ep['local_ep_idx'])
            data = ds[local_ep_idx]
            cache_size = max(0, int(getattr(self, "episode_cache_size", 0)))
            if cache_size > 0:
                with self._runtime_episode_cache_lock:
                    self._runtime_episode_cache[cache_key] = data
                    self._runtime_episode_cache.move_to_end(cache_key)
                    while len(self._runtime_episode_cache) > cache_size:
                        self._runtime_episode_cache.popitem(last=False)
            return data

    def _load_intent_episode(self, ep_idx: int) -> Dict:
        """加载意图演示：稀疏视觉序列 + 动作序列 + 有效性掩码

        优先从内存缓存获取（若已预加载），否则回退到磁盘读取。
        intent 分支固定返回完整 episode。
        """
        ep = self.episodes[ep_idx]
        data = self._load_base_episode(ep_idx, role="intent")

        action_stats = ep.get('intent_lerobot_ds', ep['lerobot_ds']).preprocess_stats
        raw_action_abs = data['raw_action_abs']
        action_rel = data['action_rel']
        anchor_state = data['anchor_state']
        valid_mask = data['valid_mask']   # [T, 324]
        if getattr(self, "action_normalizer_representation", "absolute_d324") == "camera_delta_d324_v1":
            # Intent has no actor-current camera anchor. Keep its absolute D324
            # sequence and normalize with the absolute state statistics.
            action_seq = torch.from_numpy(
                normalize_action_values(
                    raw_action_abs.detach().cpu().numpy(),
                    self.intent_action_preprocess_stats,
                    valid_mask.detach().cpu().numpy(),
                )
            ).to(device=raw_action_abs.device, dtype=raw_action_abs.dtype)
        else:
            action_seq = data['demo_action']  # [T, 324]
        vision_seq = data['demo_vision_features']
        vision_len = self._vision_time_len(vision_seq)
        vision_attention_mask = data.get(
            'vision_attention_mask',
            torch.ones(vision_len, dtype=torch.bool, device=vision_seq.device),
        )
        vision_attention_mask = vision_attention_mask[:vision_len].to(dtype=torch.bool)

        return {
            'vision': vision_seq,
            'vision_attention_mask': vision_attention_mask,
            'camera_valid_mask': data.get('camera_valid_mask'),
            'action': action_seq,
            'raw_action_abs': raw_action_abs,
            'action_rel': action_rel,
            'anchor_state': anchor_state,
            'valid_mask': valid_mask,
            'preprocess_stats': (
                self.intent_action_preprocess_stats
                if getattr(self, "action_normalizer_representation", "absolute_d324")
                == "camera_delta_d324_v1"
                else action_stats
            ),
            'normalizer_stats': (
                self.intent_action_preprocess_stats
                if getattr(self, "action_normalizer_representation", "absolute_d324")
                == "camera_delta_d324_v1"
                else action_stats
            ),
            'data_schema': data.get('data_schema'),
        }

    def _load_actor_episode(self, ep_idx: int, start_idx: Optional[int] = None) -> Dict:
        """加载执行演示：当前帧视觉 + 本体状态 + 未来动作GT

        优先从内存缓存获取（若已预加载），否则回退到磁盘读取。

        Args:
            ep_idx:    全局 episode 索引
            start_idx: 起始帧索引。
                       - 当 actor_stride > 0 时由 _generate_cross_combinations 预先指定；
                       - 为 None 时退化为原始随机采样行为。
        """
        ep = self.episodes[ep_idx]
        target_data = self._load_base_episode(ep_idx, role="target")
        target_T = target_data['demo_action'].shape[0]
        action_stats = ep.get('target_lerobot_ds', ep['lerobot_ds']).preprocess_stats
        state_stats = ep.get('actor_lerobot_ds', ep['lerobot_ds']).state_preprocess_stats

        # start_idx belongs to the target/noise timeline. Resolve the matching
        # Actor position through the original source-frame indices so the two
        # branches may use different sampling rates without changing causality.
        max_start = max(0, target_T - self.pred_horizon)
        min_start = min(self._minimum_actor_target_start(), max_start)
        if start_idx is None:
            # 随机采样（原始行为，actor_stride == 0 时走此分支）
            start_idx = random.randint(min_start, max_start) if max_start > min_start else min_start
        else:
            # stride 模式：使用预先指定的 start_idx，clamp 到合法范围
            start_idx = min(max(int(start_idx), min_start), max_start)

        target_action_indices = self._to_index_list(target_data.get('sampled_action_indices'))
        target_action_pos = min(max(int(start_idx), 0), max(target_T - 1, 0))
        current_source_frame = (
            target_action_indices[target_action_pos]
            if target_action_indices
            else target_action_pos
        )
        actor_data = self._load_base_episode(ep_idx, role="actor")
        actor_action_indices = self._to_index_list(actor_data.get('sampled_action_indices'))
        actor_current_idx = (
            self._causal_position(actor_action_indices, current_source_frame)
            if actor_action_indices
            else min(target_action_pos, max(actor_data['demo_action'].shape[0] - 1, 0))
        )
        data = actor_data
        T = data['demo_action'].shape[0]
        history_indices, history_validity = self._history_frame_indices(actor_current_idx)
        online_actor_visual = (
            getattr(self, "actor_visual_precompute", "cached_vjepa")
            == "online_vjepa_two_frames"
        )
        if online_actor_visual:
            # Deliberately do not slice the full-episode V-JEPA tensor for the
            # Actor branch.  The precompute pipeline must consume actor_raw_vision.
            vision = None
            vision_attention_mask = None
        elif str(data.get('visual_feature_kind', '')) == 'vjepa_precomputed':
            # The Stage-2 image pair follows the cache's own temporal axis.
            # Proprioception and action targets remain on the action timeline.
            vision, vision_attention_mask, _ = self._select_cached_actor_visual_window(
                data['demo_vision_features'],
                current_action_frame=actor_current_idx,
                data=data,
                vision_attention_mask=data.get('vision_attention_mask'),
            )
        else:
            vision, vision_attention_mask = self._select_vision_window(
                data['demo_vision_features'],
                history_indices,
                history_validity,
                data=data,
                vision_attention_mask=data.get('vision_attention_mask'),
            )
        valid_history_indices = [idx for idx, ok in zip(history_indices, history_validity) if ok]
        visual_frame_idx = valid_history_indices[-1] if valid_history_indices else 0
        visual_start_idx = valid_history_indices[0] if valid_history_indices else visual_frame_idx
        visual_frame_t = (
            actor_action_indices[visual_frame_idx]
            if actor_action_indices
            else visual_frame_idx
        )
        visual_start_t = (
            actor_action_indices[visual_start_idx]
            if actor_action_indices
            else visual_start_idx
        )

        actor_raw_vision = None
        actor_raw_camera_valid_mask = None
        actor_raw_source_frame_indices: List[int] = []
        if online_actor_visual:
            if str(data.get("visual_feature_kind", "")) != "vjepa_precomputed":
                raise ValueError(
                    "online_vjepa_two_frames expects the episode metadata supplied by "
                    "the V-JEPA precomputed dataset path"
                )
            actor_raw_source_frame_indices = self._causal_actor_raw_frame_indices(
                data, actor_current_idx
            )
            episode = self.episodes[ep_idx]
            actor_ds = episode.get("actor_lerobot_ds", episode["lerobot_ds"])
            actor_local_ep_idx = episode.get(
                "actor_local_ep_idx", episode["local_ep_idx"]
            )
            actor_raw_vision, actor_raw_camera_valid_mask = actor_ds.load_raw_video_frames(
                int(actor_local_ep_idx),
                actor_raw_source_frame_indices,
            )

        hist_raw = []
        hist_mask = []
        for frame_idx, is_valid in zip(history_indices, history_validity):
            clamped = min(max(frame_idx, 0), max(T - 1, 0))
            raw = data['raw_state_abs'][clamped:clamped + 1]
            mask = data['state_valid_mask'][clamped:clamped + 1]
            if not is_valid:
                raw = torch.zeros_like(raw)
                mask = torch.zeros_like(mask)
            hist_raw.append(raw)
            hist_mask.append(mask)
        proprio_raw_abs = torch.cat(hist_raw, dim=0)
        proprio_valid_mask = torch.cat(hist_mask, dim=0)
        current_idx = min(max(actor_current_idx, 0), max(T - 1, 0))
        actor_anchor_state = data['raw_state_abs'][current_idx]
        actor_anchor_valid_mask = data['state_valid_mask'][current_idx]
        actor_camera_pose_world = (
            data.get('camera_pose_world')[current_idx]
            if data.get('camera_pose_world') is not None
            else None
        )
        proprio_processed = self._process_action_tensors(
            proprio_raw_abs,
            proprio_valid_mask,
            state_stats,
            anchor_state=actor_anchor_state,
        )
        proprio = proprio_processed['action_norm']

        # 未来动作GT和噪声块视觉都从 target 时间轴取值。
        data = target_data
        T = target_T
        action_start = start_idx
        action_end = action_start + self.pred_horizon

        if action_end <= T:
            action_gt_raw_abs = data['raw_action_abs'][action_start:action_end]
            action_gt_valid_mask = data['valid_mask'][action_start:action_end]
            target_camera_poses = (
                data.get('target_camera_pose_world')[action_start:action_end]
                if data.get('target_camera_pose_world') is not None
                else None
            )
            target_camera_valid = (
                data.get('target_camera_pose_valid_mask')[action_start:action_end]
                if data.get('target_camera_pose_valid_mask') is not None
                else None
            )
        else:
            available = data['raw_action_abs'][action_start:]
            available_mask = data['valid_mask'][action_start:]
            actual_len = available.shape[0]
            pad_len = self.pred_horizon - actual_len
            if actual_len == 0:
                action_gt_raw_abs = data['raw_action_abs'][-1:].expand(self.pred_horizon, -1).clone()
                action_gt_valid_mask = torch.zeros(
                    self.pred_horizon,
                    data['valid_mask'].shape[-1],
                    dtype=data['valid_mask'].dtype,
                    device=data['valid_mask'].device,
                )
                target_camera_poses = None
                target_camera_valid = None
            elif pad_len > 0:
                # 用最后一帧重复填充，避免零值误导训练
                last_frame = available[-1:].expand(pad_len, -1)
                action_gt_raw_abs = torch.cat([available, last_frame], dim=0)
                pad_mask = torch.zeros(
                    pad_len,
                    available_mask.shape[-1],
                    dtype=available_mask.dtype,
                    device=available_mask.device,
                )
                action_gt_valid_mask = torch.cat([available_mask, pad_mask], dim=0)
                if data.get('target_camera_pose_world') is not None:
                    available_camera = data['target_camera_pose_world'][action_start:]
                    camera_pad = available_camera[-1:].expand(pad_len, -1, -1)
                    target_camera_poses = torch.cat([available_camera, camera_pad], dim=0)
                    available_camera_valid = data['target_camera_pose_valid_mask'][action_start:]
                    target_camera_valid = torch.cat(
                        [
                            available_camera_valid,
                            torch.zeros(
                                pad_len,
                                dtype=torch.bool,
                                device=available_camera_valid.device,
                            ),
                        ],
                        dim=0,
                    )
                else:
                    target_camera_poses = None
                    target_camera_valid = None
            else:
                action_gt_raw_abs = available[:self.pred_horizon]
                action_gt_valid_mask = available_mask[:self.pred_horizon]
                target_camera_poses = (
                    data.get('target_camera_pose_world')[action_start:][:self.pred_horizon]
                    if data.get('target_camera_pose_world') is not None
                    else None
                )
                target_camera_valid = (
                    data.get('target_camera_pose_valid_mask')[action_start:][:self.pred_horizon]
                    if data.get('target_camera_pose_valid_mask') is not None
                    else None
                )

        if getattr(self, "action_normalizer_representation", "absolute_d324") == "camera_delta_d324_v1":
            if actor_camera_pose_world is None or target_camera_poses is None:
                raise ValueError(
                    "camera_delta_d324_v1 requires camera-v3 or camera-v4 "
                    "camera pose columns."
                )
            legacy_processed = self._process_action_tensors(
                action_gt_raw_abs,
                action_gt_valid_mask,
                None,
                anchor_state=actor_anchor_state,
            )
            camera_processed_np = make_camera_delta_action_sample(
                action_gt_raw_abs.detach().cpu().numpy(),
                actor_anchor_state.detach().cpu().numpy(),
                actor_camera_pose_world.detach().cpu().numpy(),
                target_camera_poses.detach().cpu().numpy(),
                action_gt_valid_mask.detach().cpu().numpy(),
                action_stats,
                anchor_valid_mask=actor_anchor_valid_mask.detach().cpu().numpy(),
                target_camera_valid_mask=(
                    target_camera_valid.detach().cpu().numpy()
                    if target_camera_valid is not None
                    else None
                ),
            )
            device, dtype = action_gt_raw_abs.device, action_gt_raw_abs.dtype
            action_gt_camera_delta = torch.from_numpy(
                camera_processed_np['action_camera_delta']
            ).to(device=device, dtype=dtype)
            target_processed = {
                'raw_action_abs': action_gt_raw_abs,
                'anchor_state': actor_anchor_state,
                'action_rel': legacy_processed['action_rel'],
                'action_norm': torch.from_numpy(camera_processed_np['action_norm']).to(
                    device=device, dtype=dtype
                ),
                'valid_mask': torch.from_numpy(camera_processed_np['valid_mask']).to(
                    device=device, dtype=dtype
                ),
            }
            action_gt_valid_mask = target_processed['valid_mask']
        else:
            target_processed = self._process_action_tensors(
                action_gt_raw_abs,
                action_gt_valid_mask,
                action_stats,
                anchor_state=actor_anchor_state,
            )
            action_gt_camera_delta = torch.zeros_like(action_gt_raw_abs)
        action_gt = target_processed['action_norm']
        # The action-space Stage-2 path intentionally skips future visual
        # loading. Keep an empty index list so the metadata below can fall
        # back to action_start without referencing an uninitialized local.
        target_frame_indices = []
        target_visual_token_indices: List[int] = []
        target_visual_token_validity: List[bool] = []
        if self.load_target_visual:
            if getattr(self, "target_visual_selection", "action_frame_linspace") in {
                "adjacent_vjepa_tokens",
                "adjacent_vjepa_raw_frames",
            }:
                target_vision, target_vision_attention_mask, target_visual_token_indices = (
                    self._select_adjacent_target_visual_tokens(
                        data["demo_vision_features"],
                        action_start=action_start,
                        data=data,
                        vision_attention_mask=data.get("vision_attention_mask"),
                    )
                )
                target_visual_token_validity = [
                    bool(value)
                    for value in target_vision_attention_mask.detach().cpu().reshape(-1).tolist()
                ]
            else:
                if action_start < T:
                    if self.target_visual_frames == 1:
                        target_frame_indices = [action_start]
                    else:
                        end_for_visual = min(max(action_end - 1, action_start), T - 1)
                        target_frame_indices = [
                            int(round(x))
                            for x in np.linspace(action_start, end_for_visual, self.target_visual_frames)
                        ]
                    target_frame_validity = [idx < T for idx in target_frame_indices]
                else:
                    target_frame_indices = [max(T - 1, 0)] * self.target_visual_frames
                    target_frame_validity = [False] * self.target_visual_frames
                target_vision, target_vision_attention_mask = self._select_vision_window(
                    data['demo_vision_features'],
                    target_frame_indices,
                    target_frame_validity,
                    data=data,
                    vision_attention_mask=data.get('vision_attention_mask'),
                )
        else:
            target_vision = None
            target_vision_attention_mask = None

        target_action_start_t = (
            target_action_indices[action_start]
            if target_action_indices and action_start < len(target_action_indices)
            else action_start
        )
        target_action_end_idx = min(max(action_end - 1, 0), max(T - 1, 0))
        target_action_end_t = (
            target_action_indices[target_action_end_idx]
            if target_action_indices
            else target_action_end_idx
        )
        return {
            'vision': vision,
            'vision_attention_mask': vision_attention_mask,
            'actor_raw_vision': actor_raw_vision,
            'actor_raw_camera_valid_mask': actor_raw_camera_valid_mask,
            'actor_raw_source_frame_indices': actor_raw_source_frame_indices,
            'proprio': proprio,
            'proprio_raw_abs': proprio_raw_abs,
            'proprio_rel': proprio_processed['action_rel'],
            'proprio_valid_mask': proprio_valid_mask,
            'action_gt': action_gt,
            'action_gt_raw_abs': action_gt_raw_abs,
            'action_gt_rel': target_processed['action_rel'],
            'action_gt_camera_delta': action_gt_camera_delta,
            'action_gt_valid_mask': action_gt_valid_mask,
            'target_vision': target_vision,
            'target_vision_attention_mask': target_vision_attention_mask,
            'camera_valid_mask': data.get('camera_valid_mask'),
            'anchor_state': actor_anchor_state,
            'start_idx': start_idx,
            'current_t': current_source_frame,
            'proprio_t': current_source_frame,
            'visual_frame_t': visual_frame_t,
            'visual_start_t': visual_start_t,
            'action_start_t': target_action_start_t,
            'action_end_t': target_action_end_t,
            'target_visual_start_t': target_action_start_t,
            'target_visual_end_t': target_action_end_t,
            'target_visual_token_indices': target_visual_token_indices,
            'target_visual_token_validity': target_visual_token_validity,
            'preprocess_stats': action_stats,
            'normalizer_stats': action_stats,
            'state_preprocess_stats': state_stats,
            'state_normalizer_stats': state_stats,
            'data_schema': data.get('data_schema'),
        }

    def _apply_augmentation(self, intent_data: Dict, actor_data: Dict) -> tuple:
        """在 raw absolute D324 空间做几何增强，然后重新 relative + normalize。"""
        # 从配置中读取增强参数
        mirror_config = self.augmentation_config.get('mirror', {})
        depth_config = self.augmentation_config.get('depth_scale', {})
        rotation_config = self.augmentation_config.get('inplane_rotation', {})
        
        # 检查是否启用各类增强
        mirror_enabled = mirror_config.get('enabled', True)
        depth_enabled = depth_config.get('enabled', True)
        rotation_enabled = rotation_config.get('enabled', True)
        
        # ========== 1. 语义级增强：镜像（配对同步）==========
        apply_mirror = mirror_enabled and (random.random() < mirror_config.get('prob', 0.5))
        
        # ========== 2. 空间视角级增强：深度缩放和平面旋转（独立采样）==========
        apply_depth_intent = depth_enabled and (random.random() < depth_config.get('prob', 0.3))
        apply_rotation_intent = rotation_enabled and (random.random() < rotation_config.get('prob', 0.3))
        apply_depth_actor = depth_enabled and (random.random() < depth_config.get('prob', 0.3))
        apply_rotation_actor = rotation_enabled and (random.random() < rotation_config.get('prob', 0.3))
        
        # 采样具体的变换参数
        lambda_range = depth_config.get('lambda_range', [0.8, 1.2])
        lambda_intent = random.uniform(lambda_range[0], lambda_range[1]) if apply_depth_intent else 1.0
        lambda_actor = random.uniform(lambda_range[0], lambda_range[1]) if apply_depth_actor else 1.0
        
        angle_range = rotation_config.get('angle_range', [-30, 30])
        angle_intent = random.uniform(angle_range[0], angle_range[1]) if apply_rotation_intent else 0.0
        angle_actor = random.uniform(angle_range[0], angle_range[1]) if apply_rotation_actor else 0.0
        
        intent_vision = intent_data['vision'].clone()  # [T, 3, H, W]
        intent_raw_action = intent_data['raw_action_abs'].clone()  # [T, 324]
        intent_valid_mask = intent_data['valid_mask'].clone()  # [T, 324]
        intent_stats = intent_data.get('preprocess_stats')
        
        actor_vision = actor_data['vision'].clone()  # [1, 3, H, W]
        target_vision = actor_data['target_vision'].clone()
        actor_proprio_raw = actor_data['proprio_raw_abs'].clone()  # [1, 324]
        actor_action_gt_raw = actor_data['action_gt_raw_abs'].clone()  # [T, 324]
        actor_stats = actor_data.get('preprocess_stats')
        actor_state_stats = actor_data.get('state_preprocess_stats', actor_stats)
        actor_proprio_valid_mask = actor_data.get('proprio_valid_mask')
        actor_action_gt_valid_mask = actor_data.get('action_gt_valid_mask')
        
        # ========== 应用镜像增强（配对同步）==========
        if apply_mirror:
            # 视觉：使用 torchvision 向量化水平翻转
            intent_vision = TF.hflip(intent_vision)  # [T, 3, H, W]
            actor_vision = TF.hflip(actor_vision)    # [1, 3, H, W]
            target_vision = TF.hflip(target_vision)
            
            # 动作：交换左右手 + 翻转 x 坐标
            intent_raw_action = self._mirror_action_tensor(intent_raw_action)
            actor_proprio_raw = self._mirror_action_tensor(actor_proprio_raw)
            actor_action_gt_raw = self._mirror_action_tensor(actor_action_gt_raw)

            if actor_proprio_valid_mask is not None:
                left_mask = actor_proprio_valid_mask[:, :162].clone()
                right_mask = actor_proprio_valid_mask[:, 162:].clone()
                actor_proprio_valid_mask = torch.cat([right_mask, left_mask], dim=-1)
            if actor_action_gt_valid_mask is not None:
                left_mask = actor_action_gt_valid_mask[:, :162].clone()
                right_mask = actor_action_gt_valid_mask[:, 162:].clone()
                actor_action_gt_valid_mask = torch.cat([right_mask, left_mask], dim=-1)
            
            # valid_mask：交换左右手
            left_mask = intent_valid_mask[:, :162].clone()
            right_mask = intent_valid_mask[:, 162:].clone()
            intent_valid_mask = torch.cat([right_mask, left_mask], dim=-1)
        
        # ========== 应用深度缩放（独立采样）==========
        if apply_depth_intent and lambda_intent != 1.0:
            intent_vision = self._apply_depth_scale_to_images(intent_vision, lambda_intent)
            intent_raw_action = self._apply_depth_scale_to_action_tensor(intent_raw_action, lambda_intent)
        
        if apply_depth_actor and lambda_actor != 1.0:
            actor_vision = self._apply_depth_scale_to_images(actor_vision, lambda_actor)
            target_vision = self._apply_depth_scale_to_images(target_vision, lambda_actor)
            actor_proprio_raw = self._apply_depth_scale_to_action_tensor(actor_proprio_raw, lambda_actor)
            actor_action_gt_raw = self._apply_depth_scale_to_action_tensor(actor_action_gt_raw, lambda_actor)
        
        # ========== 应用平面旋转（独立采样）==========
        if apply_rotation_intent and angle_intent != 0.0:
            intent_vision = self._apply_rotation_to_images(intent_vision, angle_intent)
            intent_raw_action = self._apply_rotation_to_action_tensor(intent_raw_action, angle_intent)
        
        if apply_rotation_actor and angle_actor != 0.0:
            actor_vision = self._apply_rotation_to_images(actor_vision, angle_actor)
            target_vision = self._apply_rotation_to_images(target_vision, angle_actor)
            actor_proprio_raw = self._apply_rotation_to_action_tensor(actor_proprio_raw, angle_actor)
            actor_action_gt_raw = self._apply_rotation_to_action_tensor(actor_action_gt_raw, angle_actor)

        intent_processed = self._process_action_tensors(
            intent_raw_action,
            intent_valid_mask,
            intent_stats,
        )
        actor_anchor_state = actor_proprio_raw[-1]
        proprio_processed = self._process_action_tensors(
            actor_proprio_raw,
            actor_proprio_valid_mask,
            actor_state_stats,
            anchor_state=actor_anchor_state,
        )
        target_processed = self._process_action_tensors(
            actor_action_gt_raw,
            actor_action_gt_valid_mask,
            actor_stats,
            anchor_state=actor_anchor_state,
        )
        
        aug_intent_data = {
            'vision': intent_vision,
            'vision_attention_mask': intent_data.get('vision_attention_mask'),
            'camera_valid_mask': intent_data.get('camera_valid_mask'),
            'action': intent_processed['action_norm'],
            'raw_action_abs': intent_processed['raw_action_abs'],
            'action_rel': intent_processed['action_rel'],
            'anchor_state': intent_processed['anchor_state'],
            'valid_mask': intent_processed['valid_mask'],
            'preprocess_stats': intent_stats,
            'normalizer_stats': intent_stats,
        }
        
        aug_actor_data = {
            'vision': actor_vision,
            'vision_attention_mask': actor_data.get('vision_attention_mask'),
            'camera_valid_mask': actor_data.get('camera_valid_mask'),
            'proprio': proprio_processed['action_norm'],
            'proprio_raw_abs': proprio_processed['raw_action_abs'],
            'proprio_rel': proprio_processed['action_rel'],
            'proprio_valid_mask': proprio_processed['valid_mask'],
            'action_gt': target_processed['action_norm'],
            'action_gt_raw_abs': target_processed['raw_action_abs'],
            'action_gt_rel': target_processed['action_rel'],
            'action_gt_valid_mask': target_processed['valid_mask'],
            'target_vision': target_vision,
            'target_vision_attention_mask': actor_data.get('target_vision_attention_mask'),
            'anchor_state': actor_anchor_state,
            'start_idx': actor_data.get('start_idx', 0),
            'visual_frame_t': actor_data.get('visual_frame_t', actor_data.get('start_idx', 0)),
            'visual_start_t': actor_data.get('visual_start_t', actor_data.get('visual_frame_t', actor_data.get('start_idx', 0))),
            'action_start_t': actor_data.get('action_start_t', actor_data.get('start_idx', 0)),
            'action_end_t': actor_data.get(
                'action_end_t', actor_data.get('start_idx', 0) + self.pred_horizon - 1
            ),
            'target_visual_start_t': actor_data.get(
                'target_visual_start_t', actor_data.get('action_start_t', actor_data.get('start_idx', 0))
            ),
            'target_visual_end_t': actor_data.get(
                'target_visual_end_t', actor_data.get('action_start_t', actor_data.get('start_idx', 0))
            ),
            'preprocess_stats': actor_stats,
            'normalizer_stats': actor_stats,
            'state_preprocess_stats': actor_state_stats,
            'state_normalizer_stats': actor_state_stats,
        }
        
        return aug_intent_data, aug_actor_data

    def _mirror_action_tensor(self, action: torch.Tensor) -> torch.Tensor:
        """对动作张量应用镜像变换（向量化实现）
        
        镜像变换包括：
        1. 交换左右手数据（前162维 ↔ 后162维）
        2. 翻转 x 坐标（平移、关节位置）
        3. 翻转手腕旋转的 y/z 分量
        
        Args:
            action: [T, 324] 或 [1, 324] 动作张量
        Returns:
            mirrored: 镜像后的动作张量
        """
        T = action.shape[0]
        mirrored = action.clone()
        
        # 1. 交换左右手
        left = mirrored[:, :162].clone()
        right = mirrored[:, 162:].clone()
        mirrored = torch.cat([right, left], dim=-1)
        
        # 2. 对每只手翻转 x 坐标
        for hand_idx in range(2):
            offset = hand_idx * 162
            
            # θ (MANO 参数): 索引 0-47，手腕旋转在 0-5 (6D表示)
            # 翻转 6D rotation 的 y, z 分量 (索引 1,2,4,5)
            mirrored[:, offset + 1] *= -1  # y1
            mirrored[:, offset + 2] *= -1  # z1
            mirrored[:, offset + 4] *= -1  # y2
            mirrored[:, offset + 5] *= -1  # z2

            # D324 wrist/global rotation lives at 90:96.
            mirrored[:, offset + 91] *= -1
            mirrored[:, offset + 92] *= -1
            mirrored[:, offset + 94] *= -1
            mirrored[:, offset + 95] *= -1
            
            # τ_x (平移 x): 索引 96
            mirrored[:, offset + 96] *= -1
            
            # j_x (关节 x 坐标): 每3个一组，取第1个
            for i in range(21):
                joint_x_idx = offset + 99 + i * 3
                mirrored[:, joint_x_idx] *= -1
        
        return mirrored
    
    def _apply_depth_scale_to_images(self, images: torch.Tensor, lambda_scale: float) -> torch.Tensor:
        """对视觉序列应用深度缩放（向量化 PyTorch 实现）
        
        Args:
            images: [T, C, H, W] uint8 tensor
            lambda_scale: 深度缩放因子 (图像缩放 = 1/lambda)
        Returns:
            scaled_images: [T, C, H, W] uint8 tensor
        """
        T, C, H, W = images.shape
        s_img = 1.0 / lambda_scale
        new_h, new_w = int(H * s_img), int(W * s_img)
        
        if new_h == H and new_w == W:
            return images
        
        # 向量化 resize
        scaled = TF.resize(images, [new_h, new_w], antialias=True)
        
        if s_img < 1.0:  # 缩小后居中填充
            pad_h = (H - new_h) // 2
            pad_w = (W - new_w) // 2
            pad_h2 = H - new_h - pad_h
            pad_w2 = W - new_w - pad_w
            result = TF.pad(scaled, [pad_w, pad_h, pad_w2, pad_h2], fill=0)
        else:  # 放大后居中裁剪
            result = TF.center_crop(scaled, [H, W])
        
        return result
    
    def _apply_depth_scale_to_action_tensor(self, action: torch.Tensor, lambda_scale: float) -> torch.Tensor:
        """对动作张量应用深度缩放（向量化实现）
        
        深度缩放只影响 z 坐标：
        - τ_z (平移 z): 索引 98
        - j_z (关节 z 坐标): 每个关节的第3个分量
        
        Args:
            action: [T, 324] 动作张量
            lambda_scale: 深度缩放因子
        Returns:
            scaled_action: 缩放后的动作张量
        """
        scaled = action.clone()
        
        for hand_idx in range(2):
            offset = hand_idx * 162
            # τ_z (平移 z): 索引 98
            scaled[:, offset + 98] *= lambda_scale
            # j_z (关节 z 坐标): 索引 99+i*3+2 for i in 0..20
            for i in range(21):
                joint_z_idx = offset + 99 + i * 3 + 2
                scaled[:, joint_z_idx] *= lambda_scale
        
        return scaled
    
    def _apply_rotation_to_images(self, images: torch.Tensor, angle_deg: float) -> torch.Tensor:
        """对视觉序列应用平面旋转（向量化 PyTorch 实现）
        
        Args:
            images: [T, C, H, W] uint8 tensor
            angle_deg: 旋转角度（度）
        Returns:
            rotated_images: [T, C, H, W] uint8 tensor
        """
        return TF.rotate(images, angle_deg, fill=0)
    
    def _apply_rotation_to_action_tensor(self, action: torch.Tensor, angle_deg: float) -> torch.Tensor:
        """对动作张量应用平面旋转（向量化实现）
        
        平面旋转（绕Z轴）影响：
        - τ (平移向量): 索引 96-98
        - j (关节位置): 索引 99-161 (每3个一组)
        - r_rot (手腕旋转 6D): 索引 90-95
        
        Args:
            action: [T, 324] 动作张量
            angle_deg: 旋转角度（度）
        Returns:
            rotated_action: 旋转后的动作张量
        """
        angle_rad = math.radians(angle_deg)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
            
        # 构造绕Z轴旋转矩阵 [3, 3]
        R_z = torch.tensor([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1],
        ], dtype=action.dtype, device=action.device)
            
        rotated = action.clone()
        T = action.shape[0]
            
        for hand_idx in range(2):
            offset = hand_idx * 162
                
            # 旋转平移向量 τ [T, 3]
            tau = rotated[:, offset + 96:offset + 99]  # [T, 3]
            rotated[:, offset + 96:offset + 99] = tau @ R_z.T
                
            # 旋转关节位置 j [T, 21, 3]
            joints = rotated[:, offset + 99:offset + 162].reshape(T, 21, 3)
            joints_rotated = joints @ R_z.T  # [T, 21, 3]
            rotated[:, offset + 99:offset + 162] = joints_rotated.reshape(T, 63)
                
            # 旋转手腕旋转 r_rot (6D 表示)
            # 6D rotation: [r1_x, r1_y, r1_z, r2_x, r2_y, r2_z] → 两个列向量
            rot_6d = rotated[:, offset + 90:offset + 96]  # [T, 6]
            r1 = rot_6d[:, :3]  # [T, 3]
            r2 = rot_6d[:, 3:]  # [T, 3]
            r1_rotated = r1 @ R_z.T
            r2_rotated = r2 @ R_z.T
            rotated[:, offset + 90:offset + 96] = torch.cat([r1_rotated, r2_rotated], dim=-1)
            
        return rotated


class DataCollatorForStage2:
    """Stage-2数据整理器

    区分处理意图支路和执行端：
    - 意图支路（intent）：左侧padding，真实数据靠右（严格匹配Stage-1规范）
    - 执行端（actor/DiT）：左侧padding
    """

    def __init__(self, pad_value: float = 0.0):
        self.pad_value = pad_value

    def __call__(self, instances: List[Dict]) -> Dict[str, torch.Tensor]:
        batch = {
            'intent_vision_features': [],
            'intent_vision_attention_mask': [],
            'intent_camera_valid_mask': [],
            'intent_fused_tokens': [],
            'intent_fused_token_validity': [],
            'intent_action': [],
            'intent_raw_action_abs': [],
            'intent_action_rel': [],
            'intent_anchor_state': [],
            'intent_valid_mask': [],
            'actor_vision_features': [],
            'actor_vision_attention_mask': [],
            'actor_camera_valid_mask': [],
            'actor_fused_tokens': [],
            'actor_fused_token_validity': [],
            'actor_proprio': [],
            'actor_valid_mask': [],
            'actor_proprio_raw_abs': [],
            'actor_proprio_rel': [],
            'actor_anchor_state': [],
            'action_gt': [],
            'action_gt_raw_abs': [],
            'action_gt_rel': [],
            'action_gt_valid_mask': [],
            'target_vision_features': [],
            'target_vision_attention_mask': [],
            'target_camera_valid_mask': [],
            'target_fused_tokens': [],
            'target_fused_token_validity': [],
            'actor_current_t': [],
            'actor_visual_start_t': [],
            'actor_visual_end_t': [],
            'actor_proprio_t': [],
            'target_action_start_t': [],
            'target_action_end_t': [],
            'target_visual_start_t': [],
            'target_visual_end_t': [],
        }
        optional_batch_keys = {
            'intent_camera_valid_mask',
            'intent_fused_tokens',
            'intent_fused_token_validity',
            'actor_camera_valid_mask',
            'actor_fused_tokens',
            'actor_fused_token_validity',
            'target_camera_valid_mask',
            'target_fused_tokens',
            'target_fused_token_validity',
        }
        meta_batch = {
            'task_id': [],
            'raw_task_id': [],
            'pair_type': [],
            'intent_source_type': [],
            'actor_source_type': [],
            'robot_id': [],
        }

        for instance in instances:
            for key in batch.keys():
                if key in optional_batch_keys or key not in instance:
                    batch[key].append(instance.get(key))
                else:
                    batch[key].append(instance[key])
            for key in meta_batch.keys():
                meta_batch[key].append(instance.get(key))

        # 意图支路：左侧padding，真实数据靠右（匹配 Stage-1）
        if self._all_present(batch['intent_vision_features']):
            batch['intent_vision_features'], intent_vision_attention_mask = self._pad_vision_list(
                batch['intent_vision_features'],
                padding_side="left",
            )
            explicit_mask = self._merge_time_masks_left(batch['intent_vision_attention_mask'], intent_vision_attention_mask)
            batch['intent_vision_attention_mask'] = explicit_mask
        
        if self._all_present(batch['intent_action']):
            batch['intent_action'], intent_action_attention_mask = self._pad_and_stack_left(
                batch['intent_action'], pad_dim=0
            )
            batch['intent_action_attention_mask'] = intent_action_attention_mask
            # 兼容旧调用方：默认的 intent_attention_mask 现在明确表示动作时间轴 mask。
            batch['intent_attention_mask'] = intent_action_attention_mask
        
        if self._all_present(batch['intent_valid_mask']):
            batch['intent_valid_mask'], _ = self._pad_and_stack_left(
                batch['intent_valid_mask'], pad_dim=0
            )

        for key in ['intent_raw_action_abs', 'intent_action_rel']:
            if self._all_present(batch[key]):
                batch[key], _ = self._pad_and_stack_left(batch[key], pad_dim=0)
        
        # 执行端：直接stack（尺寸已固定）
        for key in [
            'actor_proprio',
            'actor_valid_mask',
            'actor_proprio_raw_abs',
            'actor_proprio_rel',
            'actor_anchor_state',
            'action_gt',
            'action_gt_raw_abs',
            'action_gt_rel',
            'action_gt_valid_mask',
            'intent_anchor_state',
        ]:
            if self._all_present(batch[key]):
                try:
                    batch[key] = torch.stack(batch[key])
                except RuntimeError as exc:
                    shapes = [
                        tuple(value.shape) if isinstance(value, torch.Tensor) else type(value).__name__
                        for value in batch[key]
                    ]
                    raise RuntimeError(
                        f"Stage-2 collate failed while stacking {key}: shapes={shapes}"
                    ) from exc

        if self._all_present(batch['actor_vision_features']):
            batch['actor_vision_features'], default_actor_mask = self._pad_vision_list(
                batch['actor_vision_features'],
                padding_side="right",
            )
            batch['actor_vision_attention_mask'] = self._merge_time_masks_right(
                batch['actor_vision_attention_mask'],
                default_actor_mask,
            )

        if self._all_present(batch['target_vision_features']):
            batch['target_vision_features'], default_target_mask = self._pad_vision_list(
                batch['target_vision_features'],
                padding_side="right",
            )
            batch['target_vision_attention_mask'] = self._merge_time_masks_right(
                batch['target_vision_attention_mask'],
                default_target_mask,
            )

        for token_key, validity_key in [
            ('intent_fused_tokens', 'intent_fused_token_validity'),
            ('actor_fused_tokens', 'actor_fused_token_validity'),
            ('target_fused_tokens', 'target_fused_token_validity'),
        ]:
            if self._any_present(batch[token_key]):
                if not self._all_present(batch[token_key]):
                    raw_fallback_keys = {
                        'intent_fused_tokens': ('intent_vision_features', 'intent_action'),
                        'actor_fused_tokens': ('actor_vision_features',),
                        'target_fused_tokens': ('target_vision_features',),
                    }[token_key]
                    if all(self._all_present(batch[key]) for key in raw_fallback_keys):
                        batch[token_key] = None
                        batch[validity_key] = None
                        continue
                    raise ValueError(f"同一个 Stage-2 batch 中不能混合有/无 {token_key} 的样本。")
                batch[token_key], default_token_mask = self._pad_token_list_right(batch[token_key])
                if self._any_present(batch[validity_key]):
                    if not self._all_present(batch[validity_key]):
                        raise ValueError(f"同一个 Stage-2 batch 中不能混合有/无 {validity_key} 的样本。")
                    batch[validity_key] = self._merge_time_masks_right(
                        batch[validity_key],
                        default_token_mask,
                    )
                else:
                    batch[validity_key] = default_token_mask

        for key in [
            'intent_camera_valid_mask',
            'actor_camera_valid_mask',
            'target_camera_valid_mask',
        ]:
            if any(mask is not None for mask in batch[key]):
                batch[key] = self._pad_camera_masks(batch[key])
            else:
                batch[key] = None

        for key in [
            'actor_current_t',
            'actor_visual_start_t',
            'actor_visual_end_t',
            'actor_proprio_t',
            'target_action_start_t',
            'target_action_end_t',
            'target_visual_start_t',
            'target_visual_end_t',
        ]:
            if self._all_present(batch[key]):
                batch[key] = torch.as_tensor(batch[key], dtype=torch.long)

        for key, value in list(batch.items()):
            if isinstance(value, list) and not self._any_present(value):
                batch[key] = None

        if instances and 'normalizer_stats' in instances[0]:
            batch['normalizer_stats'] = instances[0]['normalizer_stats']
        batch.update(self._runtime_metrics(instances, batch))
        batch.update(meta_batch)

        return batch

    @staticmethod
    def _any_present(values: List[Any]) -> bool:
        return any(value is not None for value in values)

    @staticmethod
    def _all_present(values: List[Any]) -> bool:
        return bool(values) and all(value is not None for value in values)

    def _runtime_metrics(self, instances: List[Dict], batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        batch_size = len(instances)
        vision_masks = [
            mask
            for mask in (
                batch.get('intent_vision_attention_mask'),
                batch.get('actor_vision_attention_mask'),
                batch.get('target_vision_attention_mask'),
            )
            if isinstance(mask, torch.Tensor)
        ]
        action_masks = []
        intent_action_mask = batch.get('intent_action_attention_mask')
        if isinstance(intent_action_mask, torch.Tensor):
            action_masks.append(intent_action_mask.bool())
        for key in ('actor_valid_mask', 'action_gt_valid_mask'):
            mask = batch.get(key)
            if isinstance(mask, torch.Tensor):
                action_masks.append(mask.bool().any(dim=-1) if mask.dim() >= 3 else mask.bool())

        intent_video_lengths = [
            self._vision_length(instance['intent_vision_features'])
            for instance in instances
            if isinstance(instance.get('intent_vision_features'), torch.Tensor)
        ]
        intent_action_lengths = [
            int(instance['intent_action'].shape[0])
            for instance in instances
            if isinstance(instance.get('intent_action'), torch.Tensor)
        ]

        return {
            'sample_count': torch.tensor(batch_size, dtype=torch.long),
            'host_batch_mb': torch.tensor(self._tensor_bytes(batch) / (1024 ** 2), dtype=torch.float32),
            'vision_frame_utilization': self._mask_utilization(vision_masks),
            'action_frame_utilization': self._mask_utilization(action_masks),
            'batch_max_video_frames': self._max_time_length(vision_masks),
            'batch_max_action_frames': self._max_time_length(action_masks),
            'batch_padded_video_frames': self._padded_time_count(vision_masks),
            'batch_padded_action_frames': self._padded_time_count(action_masks),
            'batch_video_length_ratio': self._length_ratio(intent_video_lengths),
            'batch_action_length_ratio': self._length_ratio(intent_action_lengths),
        }

    @staticmethod
    def _tensor_bytes(value: Any) -> int:
        if isinstance(value, torch.Tensor):
            return int(value.numel() * value.element_size())
        if isinstance(value, dict):
            return sum(DataCollatorForStage2._tensor_bytes(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return sum(DataCollatorForStage2._tensor_bytes(item) for item in value)
        return 0

    @staticmethod
    def _mask_utilization(masks: List[torch.Tensor]) -> torch.Tensor:
        valid = [mask.bool() for mask in masks if mask.numel() > 0]
        if not valid:
            return torch.tensor(1.0, dtype=torch.float32)
        true_count = sum(mask.float().sum() for mask in valid)
        total_count = sum(mask.numel() for mask in valid)
        return true_count / max(total_count, 1)

    @staticmethod
    def _max_time_length(masks: List[torch.Tensor]) -> torch.Tensor:
        lengths = [int(mask.shape[1]) if mask.dim() >= 2 else int(mask.numel()) for mask in masks]
        return torch.tensor(max(lengths, default=0), dtype=torch.long)

    @staticmethod
    def _padded_time_count(masks: List[torch.Tensor]) -> torch.Tensor:
        return torch.tensor(sum(int(mask.numel()) for mask in masks), dtype=torch.long)

    @staticmethod
    def _length_ratio(lengths: List[int]) -> torch.Tensor:
        valid = [max(1, int(length)) for length in lengths]
        if not valid:
            return torch.tensor(1.0, dtype=torch.float32)
        return torch.tensor(max(valid) / max(min(valid), 1), dtype=torch.float32)

    def _vision_length(self, vision: torch.Tensor) -> int:
        return int(vision.shape[self._vision_time_dim(vision)])

    @staticmethod
    def _pad_camera_masks(masks: List[Optional[torch.Tensor]]) -> torch.Tensor:
        present = [
            torch.as_tensor(mask, dtype=torch.bool).reshape(-1)
            for mask in masks
            if mask is not None
        ]
        max_len = max((int(mask.numel()) for mask in present), default=1)
        device = present[0].device if present else torch.device("cpu")
        padded = torch.ones(len(masks), max_len, dtype=torch.bool, device=device)
        for idx, mask in enumerate(masks):
            if mask is None:
                continue
            mask = torch.as_tensor(mask, dtype=torch.bool, device=device).reshape(-1)
            length = min(int(mask.numel()), max_len)
            padded[idx, :] = False
            padded[idx, :length] = mask[:length]
        return padded

    @staticmethod
    def _vision_time_dim(vision: torch.Tensor) -> int:
        if vision.dim() == 5:
            return 0
        if vision.dim() == 4:
            if vision.shape[1] == 3 and vision.shape[2] == vision.shape[3]:
                return 0
            return 1
        if vision.dim() == 3:
            return 0
        raise ValueError(f"Unsupported vision tensor shape: {tuple(vision.shape)}")

    def _pad_vision_list(
        self,
        tensors: List[torch.Tensor],
        *,
        padding_side: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        time_dim = self._vision_time_dim(tensors[0])
        lengths = [int(t.shape[time_dim]) for t in tensors]
        max_len = max(lengths)
        padded_items = []
        masks = []
        for tensor, length in zip(tensors, lengths):
            shape = list(tensor.shape)
            shape[time_dim] = max_len
            padded = torch.full(shape, self.pad_value, dtype=tensor.dtype, device=tensor.device)
            if padding_side == "left":
                start = max_len - length
            else:
                start = 0
            dst = [slice(None)] * tensor.dim()
            dst[time_dim] = slice(start, start + length)
            padded[tuple(dst)] = tensor
            mask = torch.zeros(max_len, dtype=torch.bool, device=tensor.device)
            mask[start:start + length] = True
            padded_items.append(padded)
            masks.append(mask)
        return torch.stack(padded_items), torch.stack(masks)

    def _pad_token_list_right(self, tensors: List[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = [int(tensor.shape[0]) for tensor in tensors]
        max_len = max(lengths)
        token_dim = int(tensors[0].shape[-1])
        padded = torch.full(
            (len(tensors), max_len, token_dim),
            self.pad_value,
            dtype=tensors[0].dtype,
            device=tensors[0].device,
        )
        mask = torch.zeros(len(tensors), max_len, dtype=torch.bool, device=tensors[0].device)
        for idx, (tensor, length) in enumerate(zip(tensors, lengths)):
            padded[idx, :length] = tensor
            mask[idx, :length] = True
        return padded, mask

    @staticmethod
    def _merge_time_masks_left(explicit_masks: List[torch.Tensor], default_mask: torch.Tensor) -> torch.Tensor:
        if not explicit_masks:
            return default_mask
        max_len = default_mask.shape[1]
        merged = torch.zeros_like(default_mask)
        for idx, mask in enumerate(explicit_masks):
            mask = mask.to(dtype=torch.bool, device=default_mask.device)
            length = min(mask.numel(), max_len)
            merged[idx, -length:] = mask[-length:]
        return merged & default_mask

    @staticmethod
    def _merge_time_masks_right(explicit_masks: List[torch.Tensor], default_mask: torch.Tensor) -> torch.Tensor:
        if not explicit_masks:
            return default_mask
        max_len = default_mask.shape[1]
        merged = torch.zeros_like(default_mask)
        for idx, mask in enumerate(explicit_masks):
            mask = mask.to(dtype=torch.bool, device=default_mask.device)
            length = min(mask.numel(), max_len)
            merged[idx, :length] = mask[:length]
        return merged & default_mask
    
    def _pad_and_stack_left(self, tensors: List[torch.Tensor], pad_dim: int = 0) -> tuple:
        """左侧padding并生成attention_mask（真实数据靠右，匹配Stage-1规范）
        
        Args:
            tensors: 张量列表
            pad_dim: 需要padding的维度
            
        Returns:
            stacked_tensor: [B, max_T, ...]
            attention_mask: [B, max_T]，True表示真实数据
        """
        batch_size = len(tensors)
        max_len = max(t.shape[pad_dim] for t in tensors)
        
        # 获取维度信息
        sample_shape = list(tensors[0].shape)
        sample_shape[pad_dim] = max_len
        padded_shape = [batch_size] + sample_shape
        
        # 初始化padded tensor（零值填充）
        padded = torch.full(
            padded_shape, 
            self.pad_value, 
            dtype=tensors[0].dtype,
            device=tensors[0].device
        )
        
        # 初始化attention mask
        attention_mask = torch.zeros(
            (batch_size, max_len),
            dtype=torch.bool,
            device=tensors[0].device
        )
        
        # 左侧padding：数据放在末尾，padding 补在前面
        for i, t in enumerate(tensors):
            t_len = t.shape[pad_dim]
            if pad_dim == 0:
                padded[i, -t_len:] = t
                attention_mask[i, -t_len:] = True
            else:
                # 其他维度（通用实现）
                slices = [slice(None)] * len(padded.shape)
                slices[0] = i
                slices[pad_dim + 1] = slice(max_len - t_len, max_len)
                padded[tuple(slices)] = t

        return padded, attention_mask
