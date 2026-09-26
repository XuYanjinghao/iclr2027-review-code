#!/usr/bin/env python
"""Unified training entrypoint for baseline and v2 experiments.

Usage:
    python train/train.py --config configs/train/v2_stage1_pretrain.yaml
    python train/train.py --config configs/train/stage2_vitra_config.yaml --method baseline_direct_action --stage legacy_stage2
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import BatchSampler, DataLoader
from tqdm import tqdm

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.common.config import build_model_from_config, load_config, validate_experiment_config
from train.common.runtime_cleanup import (
    cap_num_workers,
    install_termination_signal_handlers,
    register_dataloader,
    register_wandb_run,
)
from train.common.terminal_logging import tee_terminal_to_log
from dataset.action_preprocessing import (
    ACTION_DIM,
    HAND_DIM,
    action_norm_to_absolute,
    action_normalizer_metadata,
    expected_action_normalizer_identity,
    load_action_normalizer_stats,
    require_action_normalizer_stats,
    require_matching_action_normalizer_metadata,
    resolve_action_normalizer_representation,
)
from dataset.vjepa_feature_cache import (
    with_visual_feature_cache_namespace,
)
from dataset.stage1_latent_cache import with_stage1_latent_cache_namespace
from models.v2.losses import expand_valid_mask, masked_mse
from models.v2.types import ActorContextBatch, IntentDemoBatch, TargetFutureBatch


def _resolve_dataset_cache_limit(worker_dataset: object, attr_name: str) -> int | None:
    if hasattr(worker_dataset, attr_name):
        return int(getattr(worker_dataset, attr_name))
    for child_attr in ("datasets", "task_datasets"):
        children = getattr(worker_dataset, child_attr, None)
        if not children:
            continue
        for child in children:
            if hasattr(child, attr_name):
                return int(getattr(child, attr_name))
    return None


def _worker_init_fn(_worker_id: int) -> None:
    worker_threads = max(
        1, int(os.environ.get("DEX_WORKER_INTRAOP_THREADS", "1"))
    )
    torch.set_num_threads(worker_threads)
    try:
        import pyarrow

        pyarrow.set_cpu_count(worker_threads)
        pyarrow.set_io_thread_count(worker_threads)
    except ImportError:
        pass
    try:
        import cv2

        cv2.setNumThreads(0)
    except ImportError:
        pass
    try:
        from torch.utils.data import get_worker_info
        from dataset.lerobot_dataset import (
            set_episode_cache_size,
            set_parquet_cache_size,
            set_video_cache_size,
        )

        worker_info = get_worker_info()
        worker_dataset = worker_info.dataset if worker_info is not None else None
        if worker_dataset is None:
            return
        video_cache_size = _resolve_dataset_cache_limit(worker_dataset, "video_cache_size")
        episode_cache_size = _resolve_dataset_cache_limit(worker_dataset, "episode_cache_size")
        parquet_cache_size = _resolve_dataset_cache_limit(worker_dataset, "parquet_cache_size")
        if video_cache_size is not None:
            set_video_cache_size(max(0, video_cache_size))
        if episode_cache_size is not None:
            set_episode_cache_size(max(0, episode_cache_size))
        if parquet_cache_size is not None:
            set_parquet_cache_size(max(0, parquet_cache_size))
    except Exception as exc:
        raise RuntimeError(f"DataLoader worker 初始化缓存上限失败: {exc}") from exc


def _resolve_dataloader_multiprocessing_context(
    data_cfg: dict[str, Any],
    num_workers: int,
    *,
    split: str | None = None,
) -> str | None:
    """解析 DataLoader worker 启动方式；spawn/forkserver 可避免 CUDA 初始化后 fork。"""
    if int(num_workers) <= 0:
        return None
    split_key = f"{split}_multiprocessing_context" if split else None
    split_alias = f"{split}_mp_context" if split else None
    raw_value = data_cfg.get(split_key) if split_key else None
    if raw_value in (None, "", "default") and split_alias:
        raw_value = data_cfg.get(split_alias)
    if raw_value in (None, "", "default"):
        raw_value = data_cfg.get("multiprocessing_context", data_cfg.get("mp_context"))
    if raw_value in (None, "", "default"):
        return None
    context = str(raw_value).strip().lower()
    if context not in {"fork", "spawn", "forkserver"}:
        raise ValueError(
            "data.multiprocessing_context 只支持 fork/spawn/forkserver/default，"
            f"当前值: {raw_value!r}"
        )
    return context


def _resolve_dataloader_delivery_controls(
    data_cfg: dict[str, Any],
    num_workers: int,
    *,
    split: str,
) -> tuple[bool, float]:
    """Resolve ordered delivery and a finite worker timeout for one split."""
    default_in_order = bool(data_cfg.get("in_order", True))
    in_order = bool(data_cfg.get(f"{split}_in_order", default_in_order))
    default_timeout = float(data_cfg.get("dataloader_timeout_seconds", 0.0))
    timeout_seconds = float(
        data_cfg.get(f"{split}_dataloader_timeout_seconds", default_timeout)
    )
    if timeout_seconds < 0:
        raise ValueError("data.*_dataloader_timeout_seconds 必须 >= 0")
    if int(num_workers) <= 0:
        return True, 0.0
    return in_order, timeout_seconds


def _configure_spawn_worker_thread_environment(data_cfg: dict[str, Any]) -> None:
    """Prevent each spawn worker from creating a full-machine native thread pool."""
    thread_count = max(1, int(data_cfg.get("worker_intraop_threads", 1)))
    value = str(thread_count)
    os.environ["DEX_WORKER_INTRAOP_THREADS"] = value
    for name in (
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "ARROW_NUM_THREADS",
    ):
        os.environ[name] = value


class EpisodeLengthBucketBatchSampler(BatchSampler):
    """Group similarly long episodes to reduce dynamic padding waste."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        drop_last: bool,
        *,
        shuffle: bool = True,
        bucket_size_multiplier: int = 50,
        seed: int = 42,
    ):
        self.lengths = [int(length) for length in lengths]
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        self.bucket_size_multiplier = max(1, int(bucket_size_multiplier))
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        indices = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(indices)

        bucket_size = max(1, self.batch_size * self.bucket_size_multiplier)
        batches: list[list[int]] = []
        for bucket_start in range(0, len(indices), bucket_size):
            bucket = indices[bucket_start : bucket_start + bucket_size]
            bucket.sort(key=lambda idx: self.lengths[idx], reverse=True)
            for batch_start in range(0, len(bucket), self.batch_size):
                batch = bucket[batch_start : batch_start + self.batch_size]
                if len(batch) == self.batch_size or (not self.drop_last and batch):
                    batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def _merge_cli_experiment_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    if args.method is None and args.stage is None:
        return cfg
    cfg = dict(cfg)
    experiment = dict(cfg.get("experiment", {}))
    if args.method is not None:
        experiment["method"] = args.method
    if args.stage is not None:
        experiment["stage"] = args.stage
    cfg["experiment"] = experiment
    return cfg


def _apply_runtime_defaults(cfg: dict, args: argparse.Namespace) -> None:
    runtime_cfg = dict(cfg.get("runtime", {}))
    wandb_cfg = dict(cfg.get("wandb", {}))
    data_cfg = dict(cfg.get("data", {}))
    args._output_dir_from_runtime = args.output_dir is None
    args._checkpoint_dir_from_runtime = args.checkpoint_dir is None
    if args.output_dir is None:
        args.output_dir = runtime_cfg.get("output_dir")
    if args.checkpoint_dir is None:
        args.checkpoint_dir = runtime_cfg.get("checkpoint_dir")
    if args.log_dir is None:
        args.log_dir = runtime_cfg.get("log_dir", "logs")
    if args.dataloader_num_workers is None:
        args.dataloader_num_workers = int(data_cfg.get("num_workers", runtime_cfg.get("dataloader_num_workers", 4)))
    if bool(getattr(args, "no_wandb", False)):
        args.use_wandb = False
    elif not args.use_wandb:
        args.use_wandb = bool(runtime_cfg.get("use_wandb", wandb_cfg.get("enabled", False)))
    if args.wandb_project is None:
        args.wandb_project = runtime_cfg.get("wandb_project", wandb_cfg.get("project"))
    if args.wandb_run_name is None:
        args.wandb_run_name = runtime_cfg.get("wandb_run_name", wandb_cfg.get("run_name"))
    if args.wandb_init_timeout is None:
        args.wandb_init_timeout = int(runtime_cfg.get("wandb_init_timeout", wandb_cfg.get("init_timeout", 30)))


def _default_run_name_prefix(stage: str) -> str:
    if stage == "v3_decoder_train":
        return "v3_action_decoder"
    if stage == "v3_stage1_pretrain":
        return "v3_stage1_action_representation"
    if stage == "v3_stage2_latent_flow":
        return "v3_stage2_latent_flow"
    if stage == "stage2_latent_policy":
        return "v2_stage2_latent"
    if stage == "stage1_pretrain":
        return "v2_stage1"
    return f"v2_{stage}"


def _resolve_run_tag(cfg: dict, args: argparse.Namespace, *, stage: str) -> str:
    runtime_cfg = dict(cfg.get("runtime", {}))
    run_tag = runtime_cfg.get("run_tag")
    if run_tag not in (None, ""):
        return str(run_tag)
    if args.wandb_run_name not in (None, ""):
        return str(args.wandb_run_name)
    prefix = str(runtime_cfg.get("run_name_prefix") or _default_run_name_prefix(stage))
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _apply_run_subdir(
    cfg: dict,
    args: argparse.Namespace,
    *,
    stage: str,
    output_dir: Path,
    checkpoint_dir: Path,
) -> tuple[Path, Path]:
    runtime_cfg = dict(cfg.get("runtime", {}))
    if not bool(runtime_cfg.get("create_run_subdir", False)):
        return output_dir, checkpoint_dir

    run_tag = _resolve_run_tag(cfg, args, stage=stage)
    if getattr(args, "_output_dir_from_runtime", False) and output_dir.name != run_tag:
        output_dir = output_dir / run_tag
    if getattr(args, "_checkpoint_dir_from_runtime", False) and checkpoint_dir.name != run_tag:
        checkpoint_dir = checkpoint_dir / run_tag
    if args.wandb_run_name in (None, ""):
        args.wandb_run_name = run_tag
    return output_dir, checkpoint_dir


def _dispatch_legacy(cfg: dict, args: argparse.Namespace) -> None:
    stage = cfg["experiment"]["stage"]
    if stage == "legacy_stage1":
        from train.train_stage1_lerobot import train_stage1

        train_stage1(
            SimpleNamespace(
                config_path=args.config,
                output_dir=args.output_dir or "outputs/stage1_lerobot",
                dataloader_num_workers=args.dataloader_num_workers,
                resume=args.resume,
                use_wandb=args.use_wandb,
                wandb_project=args.wandb_project or "dexterous-mae-stage1",
                wandb_run_name=args.wandb_run_name,
            )
        )
        return

    if stage == "legacy_stage2":
        from train.train_stage2_vitra import train_stage2

        train_stage2(
            SimpleNamespace(
                config_path=args.config,
                output_dir=args.output_dir or "outputs/stage2_vitra",
                stage1_checkpoint=args.stage1_checkpoint,
                resume=args.resume,
                dataloader_num_workers=args.dataloader_num_workers,
                use_wandb=args.use_wandb,
                wandb_project=args.wandb_project or "dexterous-stage2",
                wandb_run_name=args.wandb_run_name,
            )
        )
        return

    if stage == "legacy_stage3":
        raise NotImplementedError("legacy_stage3 has config support but no standalone trainer in this repo yet.")

    raise ValueError(f"Baseline method must use a legacy stage, got {stage!r}")


def _synthetic_v2_batch(cfg: dict, *, stage: str, device: torch.device) -> dict[str, torch.Tensor | list[str]]:
    common = dict(cfg.get("common", {}))
    model_cfg = dict(cfg.get("model", {}))
    data_cfg = dict(cfg.get("data", {}))
    synthetic = dict(data_cfg.get("synthetic", {}))
    intent_encoder = dict(model_cfg.get("intent_encoder", {}))
    visual_cfg = dict(intent_encoder.get("visual_encoder", {}))
    action_cfg = dict(intent_encoder.get("action_encoder", {}))
    actor_cfg = dict(model_cfg.get("actor_condition_encoder", {}))
    task_condition_cfg = dict(model_cfg.get("task_id_conditioning", {}))

    bsz = int(synthetic.get("batch_size", 2))
    t_action = int(synthetic.get("action_steps", data_cfg.get("n_obs_steps", 32)))
    horizon = int(common.get("pred_horizon", 16))
    action_dim = int(common.get("action_dim", action_cfg.get("action_dim", 324)))
    visual_dim = int(visual_cfg.get("output_dim", model_cfg.get("vision_dim", 768)))
    t_visual = int(synthetic.get("visual_steps", 4))
    n_patch = int(synthetic.get("num_patches", 8))
    proprio_dim = int(actor_cfg.get("proprio_dim", action_dim))

    action = torch.randn(bsz, t_action, action_dim, device=device)
    valid_mask = torch.ones(bsz, t_action, action_dim, device=device)
    visual = torch.randn(bsz, t_visual, n_patch, visual_dim, device=device)
    robot_id = ["human"] * bsz
    if stage == "stage1_pretrain":
        return {
            "visual_features": visual,
            "action": action,
            "valid_mask": valid_mask,
            "current_proprio": action[:, -1:],
            "robot_id": robot_id,
        }

    target_action = torch.randn(bsz, horizon, action_dim, device=device)
    target_valid_mask = torch.ones(bsz, horizon, action_dim, device=device)
    actor_visual = torch.randn(bsz, 1, n_patch, visual_dim, device=device)
    actor_proprio = torch.randn(bsz, 1, proprio_dim, device=device)
    batch = {
        "intent": IntentDemoBatch(
            visual_features=visual,
            action=action,
            valid_mask=valid_mask,
        ),
        "actor": ActorContextBatch(
            visual_features=actor_visual,
            proprio=actor_proprio,
            current_t=torch.zeros(bsz, dtype=torch.long, device=device),
            visual_start_t=torch.zeros(bsz, dtype=torch.long, device=device),
            visual_end_t=torch.zeros(bsz, dtype=torch.long, device=device),
            proprio_t=torch.zeros(bsz, dtype=torch.long, device=device),
            robot_id=robot_id,
        ),
        "target": TargetFutureBatch(
            visual_features=torch.randn(bsz, 1, n_patch, visual_dim, device=device),
            action=target_action,
            valid_mask=target_valid_mask,
            action_start_t=torch.ones(bsz, dtype=torch.long, device=device),
            action_end_t=torch.full((bsz,), horizon, dtype=torch.long, device=device),
            visual_start_t=torch.ones(bsz, dtype=torch.long, device=device),
            visual_end_t=torch.full((bsz,), horizon, dtype=torch.long, device=device),
        ),
    }
    if str(dict(cfg.get("experiment", {})).get("intent_conditioning_mode", "demo")).lower() in {
        "task_id",
        "task-id",
    }:
        configured_task_ids = list(task_condition_cfg.get("task_ids", []))
        if not configured_task_ids:
            raise ValueError("Synthetic task-ID Stage-2 batch requires model.task_id_conditioning.task_ids")
        batch["task_ids"] = [str(configured_task_ids[0])] * bsz
    return batch


def _v2_visual_feature_cache_cfg(data_cfg: dict, visual_cfg: dict) -> dict:
    cache_cfg = dict(data_cfg.get("visual_feature_cache", {}))
    if not bool(cache_cfg.get("enabled", False)):
        return cache_cfg
    return with_visual_feature_cache_namespace(
        cache_cfg,
        visual_cfg,
        project_root=PROJECT_ROOT,
    )


def _v3_siglip_temporal_diversity(data_cfg: Mapping[str, Any]) -> tuple[bool, int]:
    config = dict(data_cfg.get("siglip_temporal_diversity", {}))
    enabled = bool(config.get("enabled", False))
    if not enabled:
        return False, 0
    seconds = float(config.get("exclusion_seconds", 0.0))
    temporal = dict(data_cfg.get("temporal_sampling", {}))
    timebase_fps = float(config.get("timebase_fps", temporal.get("action_fps", 0.0)))
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError("siglip_temporal_diversity.exclusion_seconds must be > 0")
    if not math.isfinite(timebase_fps) or timebase_fps <= 0.0:
        raise ValueError(
            "siglip_temporal_diversity.timebase_fps or temporal_sampling.action_fps must be > 0"
        )
    return True, int(math.ceil(seconds * timebase_fps))


def _v3_stage1_siglip_enabled(cfg: Mapping[str, Any]) -> bool:
    loss_weights = dict(dict(cfg.get("training", {})).get("loss_weights", {}))
    return float(loss_weights.get("siglip", 1.0)) > 0.0


def _validate_v3_optimizer_temporal_diversity(
    item: Mapping[str, Any],
    *,
    expected_batch_size: int,
    exclusion_frames: int,
) -> None:
    """Fail closed on duplicate or temporally adjacent Stage-1 negatives."""
    dataset_names = list(item.get("dataset_names", []))
    task_ids = list(item.get("task_ids", []))
    episode_indices = item.get("episode_index")
    window_starts = item.get("window_start")
    sample_ids = item.get("sample_id")
    tensors = (episode_indices, window_starts, sample_ids)
    if (
        len(dataset_names) != expected_batch_size
        or len(task_ids) != expected_batch_size
        or any(not isinstance(value, torch.Tensor) or value.numel() != expected_batch_size for value in tensors)
    ):
        raise RuntimeError(
            "V3 SigLIP temporal-diversity metadata contract is incomplete: "
            f"datasets={len(dataset_names)} tasks={len(task_ids)} "
            f"episodes={getattr(episode_indices, 'numel', lambda: -1)()} "
            f"starts={getattr(window_starts, 'numel', lambda: -1)()} "
            f"sample_ids={getattr(sample_ids, 'numel', lambda: -1)()} "
            f"expected={expected_batch_size}"
        )
    episodes = episode_indices.detach().cpu().reshape(-1).tolist()
    starts = window_starts.detach().cpu().reshape(-1).tolist()
    samples = sample_ids.detach().cpu().reshape(-1).tolist()
    # sample_id is source-local; dataset_name disambiguates the three training
    # corpora. Do not include mutable metadata such as timestamps here because
    # that could hide an accidentally duplicated sample id.
    identities = {
        (str(dataset), int(sample))
        for dataset, sample in zip(dataset_names, samples)
    }
    if len(identities) != expected_batch_size:
        raise RuntimeError(
            "V3 SigLIP temporal-diversity contract violated: "
            f"unique_samples={len(identities)} required={expected_batch_size}"
        )
    starts_by_trajectory: dict[tuple[str, str, int], list[int]] = {}
    for dataset, task, episode, start in zip(dataset_names, task_ids, episodes, starts):
        starts_by_trajectory.setdefault(
            (str(dataset), str(task), int(episode)), []
        ).append(int(start))
    for trajectory, trajectory_starts in starts_by_trajectory.items():
        trajectory_starts.sort()
        for left, right in zip(trajectory_starts, trajectory_starts[1:]):
            if right - left <= exclusion_frames:
                raise RuntimeError(
                    "V3 SigLIP temporal-diversity contract violated: "
                    f"trajectory={trajectory!r} starts=({left},{right}) "
                    f"required_delta_frames>{exclusion_frames}"
                )


def _build_v3_sharded_loader(
    cfg: dict,
    args: argparse.Namespace,
    *,
    split: str,
    shuffle: bool,
) -> DataLoader:
    from dataset.v3 import V3ActionOnlyCollator, V3RepresentationCollator
    from dataset.v3.sharded_records import (
        TaskDiverseShardBatchSampler,
        V3ConcatenatedShardedRecordDataset,
        V3ShardedRecordDataset,
    )

    data_cfg = dict(cfg.get("data", {}))
    shard_cfg = dict(data_cfg.get("sharded_records", {}))
    siglip_enabled = _v3_stage1_siglip_enabled(cfg)
    staging_value = os.environ.get("V3_SHARD_STAGING_DIR") or shard_cfg.get("staging_dir")
    staging_copy_value = os.environ.get("V3_SHARD_AIO_COPY") or shard_cfg.get("staging_copy_command")
    staging_dir = None
    if staging_value:
        staging_dir = Path(_resolve_path_string(str(staging_value))) / split
    staging_copy_command = (
        _resolve_path_string(str(staging_copy_value)) if staging_copy_value else None
    )
    def build_source(source_cfg: dict) -> V3ShardedRecordDataset:
        root = _resolve_path_string(source_cfg["root"])
        split_root = Path(root) / split
        if (split_root / "manifest.json").is_file():
            root = str(split_root)
        elif (Path(root) / "manifest.json").is_file():
            direct_split = source_cfg.get("split")
            if direct_split and str(direct_split) != str(split):
                raise ValueError(
                    f"V3 direct shard root is configured for split={direct_split!r}, "
                    f"not requested split={split!r}"
                )
        index_value = source_cfg.get("index_path")
        index_path = None
        if index_value:
            rendered = str(index_value).format(split=split)
            candidate = Path(_resolve_path_string(rendered))
            if candidate.is_dir():
                candidate = candidate / split / "index.parquet"
            index_path = str(candidate)
        return V3ShardedRecordDataset(
            root,
            index_path=index_path,
            allow_index_subset=bool(source_cfg.get("allow_index_subset", False)),
            expected_cache_identity=source_cfg.get("expected_cache_identity"),
            expected_dataset_names=source_cfg.get("expected_dataset_names"),
            max_open_shards=int(source_cfg.get("max_open_shards", shard_cfg.get("max_open_shards", 4))),
            staging_dir=staging_dir,
            include_visual=siglip_enabled,
        )

    source_cfgs = [dict(value) for value in shard_cfg.get("sources", [])]
    if source_cfgs:
        dataset = V3ConcatenatedShardedRecordDataset(
            [build_source(source_cfg) for source_cfg in source_cfgs],
            expected_dataset_names=shard_cfg.get("expected_dataset_names"),
        )
    else:
        dataset = build_source(shard_cfg)
    training_cfg = dict(cfg.get("training", {}))
    optimizer_batch_size = int(training_cfg.get("batch_size", 1))
    batch_size = (
        int(data_cfg.get("train_loader_batch_size", optimizer_batch_size))
        if split == "train"
        else optimizer_batch_size
    )
    diversity_cfg = (
        dict(data_cfg.get("siglip_task_diversity", {})) if siglip_enabled else {}
    )
    temporal_diversity_enabled, temporal_exclusion_frames = (
        _v3_siglip_temporal_diversity(data_cfg) if siglip_enabled else (False, 0)
    )
    sampler = TaskDiverseShardBatchSampler(
        dataset,
        batch_size=batch_size,
        drop_last=bool(data_cfg.get("drop_last", True)) if split == "train" else False,
        shuffle=bool(shuffle),
        seed=int(shard_cfg.get("seed", cfg.get("seed", 42))),
        macroblock_shards=shard_cfg.get("macroblock_shards"),
        shuffle_buffer_samples=shard_cfg.get("shuffle_buffer_samples"),
        read_ahead=bool(shard_cfg.get("read_ahead", split == "train")),
        read_ahead_chunk_mib=int(shard_cfg.get("read_ahead_chunk_mib", 32)),
        drop_consumed_cache=bool(shard_cfg.get("drop_consumed_cache", False)),
        cache_release_lag_groups=int(shard_cfg.get("cache_release_lag_groups", 2)),
        staging_capacity_gib=int(
            os.environ.get("V3_SHARD_STAGING_CAPACITY_GIB", shard_cfg.get("staging_capacity_gib", 384))
        ),
        staging_copy_command=staging_copy_command,
        staging_io_depth=int(shard_cfg.get("staging_io_depth", 32)),
        min_unique_tasks_per_batch=int(shard_cfg.get("min_unique_tasks_per_batch", 0)),
        min_unique_task_fraction=float(shard_cfg.get("min_unique_task_fraction", 0.0)),
        strict_task_diversity=bool(shard_cfg.get("strict_task_diversity", False)),
        shard_selection_candidates=int(shard_cfg.get("shard_selection_candidates", 256)),
        optimizer_batch_size=optimizer_batch_size if split == "train" else batch_size,
        min_unique_tasks_per_optimizer_batch=(
            int(diversity_cfg.get("min_unique_tasks_per_optimizer_batch", 0))
            if split == "train" else 0
        ),
        temporal_exclusion_frames=(
            temporal_exclusion_frames if split == "train" else 0
        ),
        strict_temporal_diversity=(
            temporal_diversity_enabled if split == "train" else False
        ),
    )
    num_workers = cap_num_workers(
        int(args.dataloader_num_workers),
        data_cfg.get("max_num_workers"),
        label=f"[v3:sharded:{split}]",
    )
    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_sampler": sampler,
        "num_workers": num_workers,
        "collate_fn": (
            V3RepresentationCollator() if siglip_enabled else V3ActionOnlyCollator()
        ),
        "pin_memory": bool(data_cfg.get("pin_memory", True)),
        "worker_init_fn": _worker_init_fn,
    }
    if num_workers > 0:
        loader_kwargs.update({
            "persistent_workers": bool(data_cfg.get("persistent_workers", True)),
            "prefetch_factor": int(data_cfg.get("prefetch_factor", 2)),
        })
    source_roots = (
        [str(source.root) for source in dataset.datasets]
        if isinstance(dataset, V3ConcatenatedShardedRecordDataset)
        else [str(dataset.root)]
    )
    print(
        f"[v3:sharded:{split}] samples={len(dataset)} batch_size={batch_size} "
        f"workers={num_workers} macroblock_shards={sampler.macroblock_shards} "
        f"pin_memory={loader_kwargs['pin_memory']} roots={source_roots} "
        f"staging={staging_dir or 'page-cache'}"
    )
    return register_dataloader(DataLoader(**loader_kwargs))


def _build_v2_stage1_real_loader(
    cfg: dict,
    args: argparse.Namespace,
    *,
    split: str = "train",
    shuffle: bool = True,
    preprocess_stats: dict | None = None,
) -> DataLoader:
    from dataset.lerobot_dataset import DataCollatorForHumanDemo
    from dataset.packing import (
        AccumulationBalancedBatchSampler,
        FixedSizeBatchSampler,
        PaddedBudgetPackBatchSampler,
    )
    from dataset.task_lerobot_dataset import MultiTaskLeRobotDataset
    from dataset.temporal_sampling import normalize_temporal_sampling_config

    common_cfg = dict(cfg.get("common", {}))
    model_cfg = dict(cfg.get("model", {}))
    method = str(dict(cfg.get("experiment", {})).get("method", "v2_latent_action"))
    is_v3 = method == "v3_action_representation"
    if is_v3:
        if str(dict(cfg.get("experiment", {})).get("stage")) == "v3_stage2_latent_flow":
            visual_cfg = dict(model_cfg.get("actor_visual", {}))
        else:
            visual_cfg = dict(dict(model_cfg.get("v3_encoder", {})).get("visual", {}))
    else:
        intent_cfg = dict(model_cfg.get("intent_encoder", {}))
        visual_cfg = dict(intent_cfg.get("visual_encoder", {}))
    data_cfg = dict(cfg.get("data", {}))
    if is_v3 and bool(dict(data_cfg.get("sharded_records", {})).get("enabled", False)):
        return _build_v3_sharded_loader(cfg, args, split=split, shuffle=shuffle)
    paths = _resolve_dataset_path_entries(list(data_cfg.get("dataset_paths", [])))
    temporal_sampling_cfg = normalize_temporal_sampling_config(
        data_cfg.get("temporal_sampling")
    )
    dataset_variant = str(data_cfg.get("dataset_variant", "human_lerobot"))
    native_action_blocks = dataset_variant in {
        "dexjoco_native44_action_blocks",
        "universal_raw52_action_blocks",
    }
    base_normalizer_representation = (
        "absolute_d324"
        if native_action_blocks
        else resolve_action_normalizer_representation(data_cfg)
    )
    v3_stage = str(dict(cfg.get("experiment", {})).get("stage", ""))
    dataset = MultiTaskLeRobotDataset(
        dataset_paths=paths,
        n_obs_steps=int(data_cfg.get("n_obs_steps", 64)),
        sparse_sample_rate=int(data_cfg.get("sparse_sample_rate", 8)),
        image_size=int(common_cfg.get("image_size", 224)),
        split=split,
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        stage="stage2" if is_v3 and v3_stage == "v3_stage2_latent_flow" else "stage1",
        augment=bool(data_cfg.get("augment", False)) if split == "train" else False,
        augmentation_config=dict(data_cfg.get("augmentation", {})),
        split_by_task=bool(data_cfg.get("split_by_task", False)),
        task_split_file=data_cfg.get("task_split_file"),
        video_cache_size=int(data_cfg.get("video_cache_size", 512)),
        parquet_cache_size=int(data_cfg.get("parquet_cache_size", 20)),
        episode_cache_size=int(data_cfg.get("episode_cache_size", 500)),
        video_decode_threads=int(data_cfg.get("video_decode_threads", 1)),
        max_episode_frames=int(data_cfg.get("max_episode_frames", 0)),
        max_episode_duration_seconds=float(
            data_cfg.get("max_episode_duration_seconds", 0.0)
        ),
        include_max_episode_duration=bool(
            data_cfg.get("include_max_episode_duration", True)
        ),
        random_crop_long_episodes=bool(data_cfg.get("random_crop_long_episodes", split == "train")),
        temporal_sampling=temporal_sampling_cfg,
        camera_names=list(data_cfg.get("camera_names", ["first_person"])),
        visual_feature_cache=_v2_visual_feature_cache_cfg(data_cfg, visual_cfg),
        preprocess_stats=None if native_action_blocks else preprocess_stats,
        statistics_path=(
            data_cfg.get("source_d324_action_statistics_path")
            if native_action_blocks
            else data_cfg.get("statistics_path")
        ),
        state_statistics_path=(
            data_cfg.get("state_statistics_path")
            if is_v3 and v3_stage == "v3_stage2_latent_flow"
            else None
        ),
        action_normalizer_representation=base_normalizer_representation,
        auto_fit_normalizer=bool(data_cfg.get("auto_fit_normalizer", True)),
        normalizer_max_samples=int(data_cfg.get("normalizer_max_samples", 200_000)),
        required_data_schema=data_cfg.get("required_data_schema"),
        index_build_workers=int(data_cfg.get("index_build_workers", 0)),
        compact_spawn_state=bool(data_cfg.get("compact_spawn_state", True)),
        worker_task_cache_size=int(data_cfg.get("worker_task_cache_size", 0)),
        require_explicit_action=bool(data_cfg.get("require_explicit_action", False)),
        load_visual=bool(data_cfg.get("load_visual", True)),
        lazy_episode_index=bool(data_cfg.get("lazy_episode_index", is_v3)),
        lazy_temporal_windows=bool(data_cfg.get("lazy_temporal_windows", is_v3)),
        global_episode_index=data_cfg.get("global_episode_index", is_v3),
        global_episode_index_cache_dir=data_cfg.get("global_episode_index_cache_dir"),
    )
    if is_v3 and bool(data_cfg.get("preload_parquet_before_workers", False)):
        from dataset.lerobot_dataset import preload_parquet_shards

        parquet_paths: list[str] = []
        for source_dataset in dataset.datasets:
            for task_dataset in source_dataset.task_datasets.values():
                task_dataset._cache_full_parquet_shards = True
                parquet_paths.extend(
                    str(path) for path in task_dataset.dataset_path.rglob("*.parquet")
                )
        shard_count, row_count = preload_parquet_shards(parquet_paths)
        print(
            f"[v3:stage1:{split}] 父进程预载 parquet: "
            f"shards={shard_count}, rows={row_count}; fork workers 共享 O(1) episode slices",
            flush=True,
        )
    stage2_visual_shard_cfg = dict(data_cfg.get("stage2_visual_shards", {}))
    if (
        is_v3
        and v3_stage == "v3_stage2_latent_flow"
        and bool(stage2_visual_shard_cfg.get("enabled", False))
    ):
        if bool(data_cfg.get("load_visual", True)):
            raise ValueError("Stage-2 visual shards require data.load_visual=false")
        from dataset.v3.stage2_visual_shards import V3Stage2VisualShardDataset

        shard_task_filter: list[str] | None = []
        for entry in paths:
            if not isinstance(entry, Mapping) or entry.get("task_filter") is None:
                shard_task_filter = None
                break
            shard_task_filter.extend(str(task_id) for task_id in entry["task_filter"])
        if shard_task_filter is not None:
            shard_task_filter = list(dict.fromkeys(shard_task_filter))
        dataset = V3Stage2VisualShardDataset(
            dataset,
            _resolve_path_string(stage2_visual_shard_cfg["root"]),
            expected_cache_identity=stage2_visual_shard_cfg.get("expected_cache_identity"),
            max_open_shards=int(stage2_visual_shard_cfg.get("max_open_shards", 2)),
            verify_sample_identity=bool(
                stage2_visual_shard_cfg.get("verify_sample_identity", True)
            ),
            task_filter=shard_task_filter,
        )
        print(
            f"[v3:stage2:{split}] INT8 visual shards: samples={len(dataset)} "
            f"shards={len(dataset.shard_files)} root={dataset.root}",
            flush=True,
        )
    if native_action_blocks:
        from dataset.v2.native_action_block_dataset import DexJoCoNativeActionBlockDataset

        native_statistics_paths = {
            str(entry.get("name", Path(entry["path"]).name)): _resolve_path_string(
                entry["native_action_statistics_path"]
            )
            for entry in paths
            if isinstance(entry, dict) and entry.get("native_action_statistics_path")
        }
        native_statistics_path = data_cfg.get(
            "native_action_statistics_path", data_cfg.get("statistics_path")
        )
        if not native_statistics_paths and not native_statistics_path:
            raise ValueError(
                f"{dataset_variant} requires per-source "
                "data.dataset_paths[].native_action_statistics_path or "
                "data.native_action_statistics_path"
            )
        dataset = DexJoCoNativeActionBlockDataset(
            dataset,
            statistics_path=(
                _resolve_path_string(native_statistics_path)
                if native_statistics_path
                else None
            ),
            statistics_paths=native_statistics_paths,
            split=split,
            auto_fit=bool(data_cfg.get("auto_fit_native_normalizer", split == "train")),
            max_samples=int(data_cfg.get("normalizer_max_samples", 200_000)),
            samples_per_episode=int(data_cfg.get("normalizer_samples_per_episode", 8)),
            seed=int(cfg.get("seed", 42)),
            allegro_model_path=data_cfg.get("allegro_model_path"),
            native_action_cache_path=(
                _resolve_path_string(data_cfg["native_action_cache_path"])
                if data_cfg.get("native_action_cache_path")
                else None
            ),
            require_native_action_cache=bool(
                data_cfg.get("require_native_action_cache", False)
            ),
        )
        for dataset_name, source_dataset in zip(
            dataset.dataset.dataset_names, dataset.dataset.datasets
        ):
            normalizer_meta = action_normalizer_metadata(
                dataset.preprocess_stats_by_dataset[dataset_name]
            )
            for task_dataset in source_dataset.task_datasets.values():
                task_dataset.visual_feature_cache["action_normalizer"] = normalizer_meta
    if len(dataset) == 0:
        raise RuntimeError(f"No Stage-1 {split} samples found in dataset_paths={paths}")

    training_cfg = dict(cfg.get("training", {}))
    fixed_subset_cfg = dict(data_cfg.get("fixed_subset", {}))
    fixed_subset_splits = {
        str(value) for value in fixed_subset_cfg.get("splits", ["train"])
    }
    if bool(fixed_subset_cfg.get("enabled", False)) and split in fixed_subset_splits:
        from dataset.fixed_subset import load_or_create_fixed_subset

        fixed_sample_count = int(fixed_subset_cfg.get("sample_count", 0))
        if split == "train" and int(training_cfg.get("max_samples", 0) or 0) != fixed_sample_count:
            raise ValueError(
                "training.max_samples must equal data.fixed_subset.sample_count so each "
                "logical epoch consumes the fixed subset exactly once"
            )
        configured_batch_size = int(training_cfg.get("batch_size", 1))
        if split == "train" and fixed_sample_count % configured_batch_size != 0:
            raise ValueError(
                "data.fixed_subset.sample_count must be divisible by training.batch_size "
                "so logical epoch boundaries exactly match fixed-subset passes"
            )
        fixed_index_path = fixed_subset_cfg.get("index_path")
        if not fixed_index_path:
            raise ValueError("data.fixed_subset.index_path is required")
        dataset = load_or_create_fixed_subset(
            dataset,
            sample_count=fixed_sample_count,
            seed=int(fixed_subset_cfg.get("seed", cfg.get("seed", 42))),
            index_path=_resolve_path_string(fixed_index_path),
            source_identity={
                "split": split,
                "dataset_paths": paths,
                "temporal_sampling": temporal_sampling_cfg,
                "visual_feature_cache": _v2_visual_feature_cache_cfg(data_cfg, visual_cfg),
            },
        )
    optimizer_batch_size = int(training_cfg.get("batch_size", 1))
    batch_size = (
        int(data_cfg.get("train_loader_batch_size", optimizer_batch_size))
        if split == "train"
        else optimizer_batch_size
    )
    if batch_size <= 0:
        raise ValueError("data.train_loader_batch_size must be > 0")
    max_num_workers = data_cfg.get("max_num_workers")
    if split == "train":
        num_workers = cap_num_workers(
            int(args.dataloader_num_workers),
            max_num_workers,
            label=f"[v2:stage1:{split}]",
        )
        persistent_workers = bool(data_cfg.get("persistent_workers", True)) if num_workers > 0 else False
        prefetch_factor = int(data_cfg.get("prefetch_factor", 2)) if num_workers > 0 else None
    else:
        num_workers = cap_num_workers(
            int(data_cfg.get("val_num_workers", min(2, int(args.dataloader_num_workers)))),
            data_cfg.get("val_max_num_workers", max_num_workers),
            label=f"[v2:stage1:{split}]",
        )
        persistent_workers = bool(data_cfg.get("val_persistent_workers", False)) if num_workers > 0 else False
        prefetch_factor = int(data_cfg.get("val_prefetch_factor", 2)) if num_workers > 0 else None

    # Do not evaluate torch.cuda.is_available() when pin_memory is explicit.
    # Stage-1 can pre-fork workers before the parent initializes CUDA.
    pin_memory = (
        bool(data_cfg["pin_memory"])
        if "pin_memory" in data_cfg
        else bool(torch.cuda.is_available())
    )
    drop_last = bool(data_cfg.get("drop_last", False)) if split == "train" else False

    batch_sampler = None
    sampler_name = "standard"
    if bool(stage2_visual_shard_cfg.get("enabled", False)):
        from dataset.v3.sharded_records import TaskDiverseShardBatchSampler

        batch_sampler = TaskDiverseShardBatchSampler(
            dataset,
            batch_size=batch_size,
            drop_last=drop_last,
            shuffle=shuffle,
            seed=int(stage2_visual_shard_cfg.get("seed", cfg.get("seed", 42))),
            macroblock_shards=int(stage2_visual_shard_cfg.get("macroblock_shards", 32)),
            shuffle_buffer_samples=stage2_visual_shard_cfg.get("shuffle_buffer_samples"),
            read_ahead=bool(stage2_visual_shard_cfg.get("read_ahead", False)),
            read_ahead_chunk_mib=int(stage2_visual_shard_cfg.get("read_ahead_chunk_mib", 32)),
            drop_consumed_cache=bool(
                stage2_visual_shard_cfg.get("drop_consumed_cache", False)
            ),
            cache_release_lag_groups=int(
                stage2_visual_shard_cfg.get("cache_release_lag_groups", 2)
            ),
        )
        sampler_name = "stage2_int8_visual_shards"
    grad_accum_steps = max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))
    accumulation_mixing_cfg = dict(data_cfg.get("accumulation_mixing", {}))
    accumulation_mixing_enabled = (
        split == "train"
        and shuffle
        and grad_accum_steps > 1
        and bool(accumulation_mixing_cfg.get("enabled", False))
    )
    accumulation_mixing_active = False

    def _wrap_accumulation_mixing(
        base_sampler: BatchSampler,
        length_records: list[dict[str, Any]] | list[int],
        base_name: str,
    ) -> tuple[BatchSampler, str]:
        nonlocal accumulation_mixing_active
        if not accumulation_mixing_enabled:
            return base_sampler, base_name
        if not length_records:
            print(f"⚠️  accumulation_mixing disabled for {split}: no length records")
            return base_sampler, base_name
        wrapped = AccumulationBalancedBatchSampler(
            base_sampler,
            length_records,
            grad_accum_steps=int(accumulation_mixing_cfg.get("group_size", 0) or grad_accum_steps),
            max_video_frames=int(temporal_sampling_cfg["max_video_frames"]) if temporal_sampling_cfg["enabled"] else None,
            target_video_fps=float(temporal_sampling_cfg["video_fps"]) if temporal_sampling_cfg["enabled"] else None,
            shuffle=shuffle,
            length_bins=int(accumulation_mixing_cfg.get("length_bins", 2)),
            balance_keys=list(accumulation_mixing_cfg.get("balance_keys", ["dataset_name", "task_id"])),
            seed=int(cfg.get("seed", 42)),
            candidate_pool=int(accumulation_mixing_cfg.get("candidate_pool", 16)),
        )
        accumulation_mixing_active = True
        return wrapped, f"{base_name}+accum_mix"

    sequence_packing_cfg = dict(data_cfg.get("sequence_packing", {}))
    sequence_packing_enabled = (
        bool(sequence_packing_cfg.get("enabled", False))
        and temporal_sampling_cfg["enabled"]
    )
    if sequence_packing_enabled and hasattr(dataset, "get_sample_length_records"):
        length_records = dataset.get_sample_length_records()
        if len(length_records) != len(dataset):
            raise RuntimeError(
                f"sequence packing got {len(length_records)} lengths for {len(dataset)} samples"
            )
        packing_sampler = str(sequence_packing_cfg.get("sampler", "padded_budget_pack")).lower()
        if packing_sampler in {"padded_budget", "padded_budget_pack", "fixed_frame_budget"}:
            batch_sampler = PaddedBudgetPackBatchSampler(
                length_records,
                target_padded_packs=float(sequence_packing_cfg.get("target_padded_packs", batch_size)),
                max_video_frames=int(temporal_sampling_cfg["max_video_frames"]),
                target_video_fps=float(temporal_sampling_cfg["video_fps"]),
                shuffle=shuffle,
                bucket_size_multiplier=int(sequence_packing_cfg.get("bucket_size_multiplier", 50)),
                max_length_ratio=float(sequence_packing_cfg.get("max_length_ratio", 1.5)),
                max_samples_per_batch=int(
                    sequence_packing_cfg.get(
                        "max_samples_per_batch",
                        max(batch_size, batch_size * 4),
                    )
                ),
                seed=int(cfg.get("seed", 42)),
            )
            sampler_name = "padded_budget_pack"
            batch_sampler, sampler_name = _wrap_accumulation_mixing(
                batch_sampler,
                length_records,
                sampler_name,
            )
        else:
            raise ValueError(
                "data.sequence_packing.sampler must be 'padded_budget_pack', "
                f"got {packing_sampler!r}"
            )
    length_bucket_cfg = dict(data_cfg.get("length_bucket", {}))
    length_bucket_enabled = (
        batch_sampler is None
        and bool(length_bucket_cfg.get("enabled", split == "train" and shuffle and batch_size > 1))
    )
    if length_bucket_enabled and hasattr(dataset, "get_episode_lengths"):
        episode_lengths = dataset.get_episode_lengths()
        if len(episode_lengths) == len(dataset):
            batch_sampler = EpisodeLengthBucketBatchSampler(
                episode_lengths,
                batch_size=batch_size,
                drop_last=drop_last,
                shuffle=shuffle,
                bucket_size_multiplier=int(length_bucket_cfg.get("bucket_size_multiplier", 50)),
                seed=int(cfg.get("seed", 42)),
            )
            sampler_name = "length_bucket"
            mix_records = (
                dataset.get_sample_length_records()
                if hasattr(dataset, "get_sample_length_records")
                else episode_lengths
            )
            batch_sampler, sampler_name = _wrap_accumulation_mixing(
                batch_sampler,
                mix_records,
                sampler_name,
            )
        else:
            print(
                f"⚠️  length_bucket disabled for {split}: "
                f"got {len(episode_lengths)} lengths for {len(dataset)} samples"
            )

    if batch_sampler is None and accumulation_mixing_enabled:
        mix_records: list[dict[str, Any]] | list[int] = []
        if hasattr(dataset, "get_sample_length_records"):
            mix_records = dataset.get_sample_length_records()
        elif hasattr(dataset, "get_episode_lengths"):
            mix_records = dataset.get_episode_lengths()
        if len(mix_records) == len(dataset):
            fixed_sampler = FixedSizeBatchSampler(
                len(dataset),
                batch_size=batch_size,
                drop_last=drop_last,
                shuffle=shuffle,
                seed=int(cfg.get("seed", 42)),
            )
            batch_sampler, sampler_name = _wrap_accumulation_mixing(
                fixed_sampler,
                mix_records,
                "fixed",
            )
        else:
            print(
                f"⚠️  accumulation_mixing disabled for {split}: "
                f"got {len(mix_records)} records for {len(dataset)} samples"
            )

    if is_v3:
        from dataset.v3 import V3ActionOnlyCollator, V3RepresentationCollator, V3Stage2Collator

        v3_stage = str(dict(cfg.get("experiment", {})).get("stage"))
        if v3_stage == "v3_stage2_latent_flow" and not bool(data_cfg.get("stats_action_only", False)):
            task_cfg = dict(dict(cfg.get("model", {})).get("task_id_conditioning", {}))
            collator = V3Stage2Collator(
                camera_names=list(data_cfg.get("camera_names", [])),
                task_ids=(
                    list(task_cfg.get("task_ids", []))
                    if bool(task_cfg.get("enabled", False))
                    else None
                ),
            )
        else:
            collator = (
                V3RepresentationCollator()
                if bool(data_cfg.get("load_visual", True))
                else V3ActionOnlyCollator()
            )
    else:
        collator = DataCollatorForHumanDemo(padding_side="right")
    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "collate_fn": collator,
        "worker_init_fn": _worker_init_fn,
    }
    if num_workers > 0:
        _configure_spawn_worker_thread_environment(data_cfg)
        loader_kwargs["persistent_workers"] = persistent_workers
        loader_kwargs["prefetch_factor"] = prefetch_factor
        multiprocessing_context = _resolve_dataloader_multiprocessing_context(
            data_cfg,
            num_workers,
            split=split,
        )
        in_order, timeout_seconds = _resolve_dataloader_delivery_controls(
            data_cfg,
            num_workers,
            split=split,
        )
        loader_kwargs["in_order"] = in_order
        loader_kwargs["timeout"] = timeout_seconds
        if multiprocessing_context is not None:
            loader_kwargs["multiprocessing_context"] = multiprocessing_context
    else:
        multiprocessing_context = None
        in_order, timeout_seconds = True, 0.0
    if batch_sampler is not None:
        loader_kwargs["batch_sampler"] = batch_sampler
    else:
        loader_kwargs["batch_size"] = batch_size
        loader_kwargs["shuffle"] = shuffle
        loader_kwargs["drop_last"] = drop_last

    print(
        f"[v2:stage1:{split}] DataLoader: loader_batch_size={batch_size}, "
        f"optimizer_batch_size={optimizer_batch_size}, "
        f"num_workers={num_workers}, pin_memory={pin_memory}, "
        f"persistent_workers={persistent_workers}, prefetch_factor={prefetch_factor}, "
        f"mp_context={multiprocessing_context or 'default'}, "
        f"in_order={in_order}, timeout={timeout_seconds:g}s, "
        f"cache(video/episode/parquet)="
        f"{data_cfg.get('video_cache_size')}/{data_cfg.get('episode_cache_size')}/{data_cfg.get('parquet_cache_size')}, "
        f"video_decode_threads={int(data_cfg.get('video_decode_threads', 1))}, "
        f"max_episode_frames={int(data_cfg.get('max_episode_frames', 0))}, "
        f"temporal_sampling={temporal_sampling_cfg['mode'] if temporal_sampling_cfg['enabled'] else 'legacy'}, "
        f"sampler={sampler_name}, "
        f"accumulation_mixing={accumulation_mixing_active}, "
        f"visual_feature_cache={bool(dict(data_cfg.get('visual_feature_cache', {})).get('enabled', False))}"
    )
    return register_dataloader(DataLoader(**loader_kwargs))


def _resolve_path_string(path: str | Path) -> str:
    dataset_path = Path(path).expanduser()
    if not dataset_path.is_absolute():
        dataset_path = (PROJECT_ROOT / dataset_path).resolve()
    return str(dataset_path)


def _resolve_dataset_path_entries(paths: list[Any]) -> list[Any]:
    resolved = []
    for path in paths:
        if isinstance(path, dict):
            cfg = dict(path)
            raw_path = cfg.get("path", cfg.get("dataset_path", cfg.get("root")))
            if raw_path in (None, ""):
                raise ValueError(f"dataset_paths 字典缺少 path/dataset_path/root: {cfg}")
            cfg["path"] = _resolve_path_string(raw_path)
            cfg.pop("dataset_path", None)
            cfg.pop("root", None)
            resolved.append(cfg)
            continue
        dataset_path = Path(path).expanduser()
        if not dataset_path.is_absolute():
            dataset_path = (PROJECT_ROOT / dataset_path).resolve()
        resolved.append(str(dataset_path))
    return resolved


def _resolve_paths(paths: list[Any]) -> list[Any]:
    """兼容旧调用名；字符串返回绝对路径，字典路径会保留 task_filter 等字段。"""
    return _resolve_dataset_path_entries(paths)


def _resolve_dataset_sources(data_cfg: dict) -> dict[str, Any] | None:
    sources = data_cfg.get("dataset_sources")
    if not sources:
        return None
    resolved: dict[str, Any] = {}
    for source_type, source_cfg in dict(sources).items():
        cfg = dict(source_cfg or {})
        cfg["dataset_paths"] = _resolve_dataset_path_entries(
            list(cfg.get("dataset_paths", cfg.get("paths", [])))
        )
        resolved[str(source_type)] = cfg
    return resolved


def _resolve_dataset_groups(data_cfg: dict) -> list[dict[str, Any]] | None:
    groups = data_cfg.get("dataset_groups")
    if not groups:
        return None

    resolved: list[dict[str, Any]] = []
    for index, group_cfg in enumerate(list(groups)):
        if isinstance(group_cfg, (str, Path)):
            path = str(group_cfg)
            resolved.append(
                {
                    "name": Path(path).name,
                    "dataset_paths": _resolve_paths([path]),
                }
            )
            continue

        cfg = dict(group_cfg or {})
        paths = list(cfg.get("dataset_paths", cfg.get("paths", [])))
        if not paths:
            continue
        cfg["dataset_paths"] = _resolve_dataset_path_entries(paths)
        cfg.pop("paths", None)
        cfg.setdefault("name", f"dataset_group_{index}")
        resolved.append(cfg)

    return resolved or None


def _limit_v2_stage2_combinations(dataset, cfg: dict, *, split: str) -> None:
    """按配置截断 Stage-2 组合数，供 tiny train / smoke train 使用。"""
    data_cfg = dict(cfg.get("data", {}))
    subset_cfg = dict(data_cfg.get("tiny_subset", {}))
    split_key = f"max_{split}_combinations"
    raw_limit = subset_cfg.get(
        split_key,
        data_cfg.get(split_key, subset_cfg.get("max_combinations", data_cfg.get("max_combinations"))),
    )
    repeat_key = f"repeat_{split}_combinations"
    raw_repeat = subset_cfg.get(
        repeat_key,
        data_cfg.get(repeat_key, subset_cfg.get("repeat_combinations", data_cfg.get("repeat_combinations", 1))),
    )
    repeat = int(raw_repeat or 1)
    if split != "train":
        repeat = 1

    if raw_limit in (None, "", 0, "0") and repeat <= 1:
        return

    total = len(dataset.combinations)
    if raw_limit not in (None, "", 0, "0"):
        limit = int(raw_limit)
        if limit <= 0:
            return

        if total <= limit:
            print(f"[v2:stage2:{split}] tiny_subset 保留全部组合: {total}/{total}")
        else:
            sample_mode = str(
                subset_cfg.get("sample_mode", data_cfg.get("sample_mode", "first"))
            ).strip().lower()
            if sample_mode not in {"first", "random"}:
                raise ValueError("data.tiny_subset.sample_mode 只支持 first 或 random")

            if sample_mode == "first":
                selected_indices = list(range(limit))
            else:
                seed_offset = 0 if split == "train" else 100_000
                rng = random.Random(int(cfg.get("seed", 42)) + seed_offset)
                selected_indices = sorted(rng.sample(range(total), limit))

            dataset.combinations = [dataset.combinations[idx] for idx in selected_indices]
            print(
                f"[v2:stage2:{split}] tiny_subset: sample_mode={sample_mode}, "
                f"combinations={len(dataset.combinations)}/{total}"
            )

    selected_total = len(dataset.combinations)
    if repeat > 1 and selected_total > 0:
        dataset.combinations = list(dataset.combinations) * repeat
        print(
            f"[v2:stage2:{split}] tiny_subset: repeat_train_combinations={repeat}, "
            f"epoch_combinations={len(dataset.combinations)} ({selected_total} unique slots repeated)"
        )
    combo_get = getattr(dataset, "_combo_get", None)
    dataset.pair_type_counts = dict(
        Counter(
            str(
                combo_get(combo, "pair_type", "unknown")
                if combo_get is not None
                else combo.get("pair_type", "unknown")
            )
            for combo in dataset.combinations
        )
    )


def _build_v2_stage2_real_loader(
    cfg: dict,
    args: argparse.Namespace,
    *,
    split: str = "train",
    shuffle: bool = True,
    preprocess_stats: dict | None = None,
    state_preprocess_stats: dict | None = None,
) -> DataLoader:
    from dataset.packing import (
        AccumulationBalancedBatchSampler,
        FixedSizeBatchSampler,
        PaddedBudgetPackBatchSampler,
    )
    from dataset.stage2_cross_dataset import DataCollatorForStage2, Stage2CrossCombinationDataset
    from dataset.temporal_sampling import normalize_temporal_sampling_config

    common_cfg = dict(cfg.get("common", {}))
    data_cfg = dict(cfg.get("data", {}))
    training_cfg = dict(cfg.get("training", {}))
    model_cfg = dict(cfg.get("model", {}))
    visual_cfg = dict(dict(model_cfg.get("intent_encoder", {})).get("visual_encoder", {}))
    temporal_sampling_cfg = normalize_temporal_sampling_config(data_cfg.get("temporal_sampling"))
    if (
        str(visual_cfg.get("feature_source", "precomputed")) == "precomputed"
        and not bool(dict(data_cfg.get("visual_feature_cache", {})).get("enabled", False))
    ):
        raise ValueError(
            "真实 v2 Stage-2 使用 visual_encoder.feature_source=precomputed 时，"
            "需要设置 data.visual_feature_cache.enabled=true；否则数据集会返回 raw video。"
        )
    dataset_sources = _resolve_dataset_groups(data_cfg) or _resolve_dataset_sources(data_cfg)
    legacy_paths = _resolve_paths(list(data_cfg.get("dataset_paths", [])))
    mixing_cfg = dict(data_cfg.get("mixing", {}))
    stage1_latent_cache_cfg = with_stage1_latent_cache_namespace(
        data_cfg.get("stage1_latent_cache", {}),
        cfg,
        project_root=PROJECT_ROOT,
    )
    dataset_cls = Stage2CrossCombinationDataset
    dataset_variant = str(data_cfg.get("dataset_variant", "stage2_cross"))
    if dataset_variant == "dexjoco_intent_actor_native44":
        from dataset.dexjoco_native_dp_dataset import DexJoCoIntentActorNativeActionDataset

        dataset_cls = DexJoCoIntentActorNativeActionDataset
    elif dataset_variant == "dexjoco_native_observation_latent_target":
        from dataset.dexjoco_native_dp_dataset import DexJoCoNativeObservationLatentTargetDataset

        dataset_cls = DexJoCoNativeObservationLatentTargetDataset
    native_observation_latent = dataset_variant == "dexjoco_native_observation_latent_target"
    dataset_statistics_path = (
        data_cfg.get("source_d324_action_statistics_path")
        if native_observation_latent
        else data_cfg.get("statistics_path")
    )
    dataset_action_normalizer_representation = (
        "absolute_d324"
        if native_observation_latent
        else resolve_action_normalizer_representation(data_cfg)
    )
    dataset = dataset_cls(
        dataset_paths=legacy_paths,
        dataset_sources=dataset_sources,
        # v2 Stage-2 的 intent 分支固定使用完整 episode；这里仅保留最短可训练长度过滤。
        min_episode_frames=2,
        pred_horizon=int(common_cfg.get("pred_horizon", 50)),
        context_frames=int(data_cfg.get("context_frames", 30)),
        sparse_sample_rate=int(data_cfg.get("sparse_sample_rate", 1)),
        image_size=int(common_cfg.get("image_size", 224)),
        split=split,
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        task_filter=data_cfg.get("task_filter"),
        preload_to_memory=bool(data_cfg.get("preload_to_memory", False)),
        augment=bool(dict(data_cfg.get("augmentation", {})).get("enabled", False)) and split == "train",
        augmentation_config=dict(data_cfg.get("augmentation", {})),
        split_by_task=bool(data_cfg.get("split_by_task", False)),
        task_split_file=data_cfg.get("task_split_file"),
        statistics_path=dataset_statistics_path,
        preprocess_stats=preprocess_stats,
        state_statistics_path=data_cfg.get("state_statistics_path"),
        state_preprocess_stats=state_preprocess_stats,
        intent_action_statistics_path=data_cfg.get("intent_action_statistics_path"),
        shuffle_combinations=bool(data_cfg.get("shuffle_combinations", True)) and shuffle,
        actor_stride=int(data_cfg.get("actor_stride", 0)),
        allow_self_combination=bool(data_cfg.get("allow_self_combination", False)),
        future_wrist_target_mode=str(data_cfg.get("future_wrist_target_mode", "absolute")),
        action_normalizer_representation=dataset_action_normalizer_representation,
        normalizer_max_samples=int(data_cfg.get("normalizer_max_samples", 200_000)),
        stage2_sampling_ratio=dict(mixing_cfg.get("stage2_sampling_ratio", {})),
        pair_mode=str(mixing_cfg.get("pair_mode", data_cfg.get("pair_mode", "source_ratio"))),
        actor_history_frames=int(data_cfg.get("actor_history_frames", 2)),
        actor_visual_precompute=str(data_cfg.get("actor_visual_precompute", "cached_vjepa")),
        target_visual_frames=int(data_cfg.get("target_visual_frames", 4)),
        target_visual_selection=str(data_cfg.get("target_visual_selection", "action_frame_linspace")),
        load_target_visual=bool(data_cfg.get("load_target_visual", True)),
        task_match_key=str(data_cfg.get("task_match_key", "raw_task_id")),
        temporal_sampling=temporal_sampling_cfg,
        role_temporal_sampling=dict(data_cfg.get("role_temporal_sampling", {})),
        camera_names=list(data_cfg.get("camera_names", ["first_person"])),
        visual_feature_cache=_v2_visual_feature_cache_cfg(data_cfg, visual_cfg),
        role_visual_feature_cache=dict(data_cfg.get("role_visual_feature_cache", {})),
        task_normalizer=dict(data_cfg.get("task_normalizer", {})),
        stage1_latent_cache=stage1_latent_cache_cfg,
        compact_combinations=bool(data_cfg.get("compact_combinations", False)),
        video_cache_size=int(data_cfg.get("video_cache_size", 512)),
        parquet_cache_size=int(data_cfg.get("parquet_cache_size", 20)),
        episode_cache_size=int(data_cfg.get("episode_cache_size", 500)),
        video_decode_threads=int(data_cfg.get("video_decode_threads", 1)),
        required_data_schema=data_cfg.get("required_data_schema"),
    )
    if isinstance(dataset, Stage2CrossCombinationDataset) and hasattr(
        dataset, "prepare_v2_native_action_cache"
    ):
        native_cfg = dict(model_cfg.get("native_action_diffusion", {}))
        native_cache_dir = data_cfg.get("native_action_cache_dir")
        if not native_cache_dir:
            raise ValueError(
                "dexjoco_intent_actor_native44 requires data.native_action_cache_dir"
            )
        dataset.prepare_v2_native_action_cache(
            _resolve_path_string(native_cache_dir),
            prediction_horizon=int(native_cfg.get("prediction_horizon", 16)),
            rebuild=bool(data_cfg.get("rebuild_native_action_cache", False)),
            allegro_model_path=data_cfg.get("allegro_model_path"),
        )
    if isinstance(dataset, Stage2CrossCombinationDataset) and hasattr(
        dataset, "prepare_native_observation_source"
    ):
        required_paths = {
            "native_observation_replay_cache_dir": data_cfg.get(
                "native_observation_replay_cache_dir"
            ),
            "native_observation_state_cache_dir": data_cfg.get(
                "native_observation_state_cache_dir"
            ),
            "native_observation_mapping_cache_dir": data_cfg.get(
                "native_observation_mapping_cache_dir"
            ),
        }
        missing = [key for key, value in required_paths.items() if not value]
        if missing:
            raise ValueError(
                "dexjoco_native_observation_latent_target missing data paths: "
                + ", ".join(missing)
            )
        dataset.prepare_native_observation_source(
            replay_cache_dir=_resolve_path_string(
                required_paths["native_observation_replay_cache_dir"]
            ),
            native_cache_dir=_resolve_path_string(
                required_paths["native_observation_state_cache_dir"]
            ),
            mapping_cache_dir=_resolve_path_string(
                required_paths["native_observation_mapping_cache_dir"]
            ),
            action_statistics_path=_resolve_path_string(data_cfg["statistics_path"]),
            rebuild_mapping=bool(data_cfg.get("rebuild_native_observation_mapping", False)),
            allegro_model_path=data_cfg.get("allegro_model_path"),
        )
    _limit_v2_stage2_combinations(dataset, cfg, split=split)
    if len(dataset) == 0:
        raise RuntimeError("No Stage-2 real combinations found; check dataset_groups/dataset_sources and task ids")

    if split == "train":
        num_workers = cap_num_workers(
            int(args.dataloader_num_workers),
            data_cfg.get("max_num_workers"),
            label=f"[v2:stage2:{split}]",
        )
        persistent_workers = bool(data_cfg.get("persistent_workers", True)) if num_workers > 0 else False
        prefetch_factor = int(data_cfg.get("prefetch_factor", 2)) if num_workers > 0 else None
    else:
        num_workers = cap_num_workers(
            int(data_cfg.get("val_num_workers", min(2, int(args.dataloader_num_workers)))),
            data_cfg.get("val_max_num_workers", data_cfg.get("max_num_workers")),
            label=f"[v2:stage2:{split}]",
        )
        persistent_workers = bool(data_cfg.get("val_persistent_workers", False)) if num_workers > 0 else False
        prefetch_factor = int(data_cfg.get("val_prefetch_factor", 2)) if num_workers > 0 else None
    batch_size = int(training_cfg.get("batch_size", 1))
    pin_memory = (
        bool(data_cfg["pin_memory"])
        if "pin_memory" in data_cfg
        else bool(torch.cuda.is_available())
    )
    drop_last = bool(data_cfg.get("drop_last", False)) if split == "train" else False

    batch_sampler = None
    sampler_name = "standard"
    grad_accum_steps = max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))
    accumulation_mixing_cfg = dict(data_cfg.get("accumulation_mixing", {}))
    accumulation_mixing_enabled = (
        split == "train"
        and shuffle
        and grad_accum_steps > 1
        and bool(accumulation_mixing_cfg.get("enabled", False))
    )
    accumulation_mixing_active = False

    def _wrap_accumulation_mixing(
        base_sampler: BatchSampler,
        length_records: list[dict[str, Any]] | list[int],
        base_name: str,
    ) -> tuple[BatchSampler, str]:
        nonlocal accumulation_mixing_active
        if not accumulation_mixing_enabled:
            return base_sampler, base_name
        if not length_records:
            print(f"⚠️  Stage-2 accumulation_mixing disabled for {split}: no length records")
            return base_sampler, base_name
        wrapped = AccumulationBalancedBatchSampler(
            base_sampler,
            length_records,
            grad_accum_steps=int(accumulation_mixing_cfg.get("group_size", 0) or grad_accum_steps),
            max_video_frames=int(temporal_sampling_cfg["max_video_frames"]) if temporal_sampling_cfg["enabled"] else None,
            target_video_fps=float(temporal_sampling_cfg["video_fps"]) if temporal_sampling_cfg["enabled"] else None,
            shuffle=shuffle,
            length_bins=int(accumulation_mixing_cfg.get("length_bins", 2)),
            balance_keys=list(accumulation_mixing_cfg.get("balance_keys", ["dataset_name", "task_id"])),
            seed=int(cfg.get("seed", 42)),
            candidate_pool=int(accumulation_mixing_cfg.get("candidate_pool", 16)),
        )
        accumulation_mixing_active = True
        return wrapped, f"{base_name}+accum_mix"

    sequence_packing_cfg = dict(data_cfg.get("sequence_packing", {}))
    sequence_packing_enabled = (
        bool(sequence_packing_cfg.get("enabled", False))
        and temporal_sampling_cfg["enabled"]
    )
    need_length_records = sequence_packing_enabled or accumulation_mixing_enabled
    length_records: list[dict[str, Any]] | list[int] = []
    if need_length_records and hasattr(dataset, "get_sample_length_records"):
        length_records = dataset.get_sample_length_records()
        if len(length_records) != len(dataset):
            raise RuntimeError(
                f"Stage-2 sequence packing got {len(length_records)} lengths for {len(dataset)} samples"
            )
    if sequence_packing_enabled:
        if not length_records:
            print(f"⚠️  Stage-2 sequence packing disabled for {split}: no length records")
        else:
            packing_sampler = str(sequence_packing_cfg.get("sampler", "padded_budget_pack")).lower()
            if packing_sampler in {"padded_budget", "padded_budget_pack", "fixed_frame_budget"}:
                batch_sampler = PaddedBudgetPackBatchSampler(
                    length_records,
                    target_padded_packs=float(sequence_packing_cfg.get("target_padded_packs", batch_size)),
                    max_video_frames=int(temporal_sampling_cfg["max_video_frames"]),
                    target_video_fps=float(temporal_sampling_cfg["video_fps"]),
                    shuffle=shuffle,
                    bucket_size_multiplier=int(sequence_packing_cfg.get("bucket_size_multiplier", 50)),
                    max_length_ratio=float(sequence_packing_cfg.get("max_length_ratio", 1.5)),
                    max_samples_per_batch=int(
                        sequence_packing_cfg.get(
                            "max_samples_per_batch",
                            max(batch_size, batch_size * 4),
                        )
                    ),
                    seed=int(cfg.get("seed", 42)),
                )
                sampler_name = "padded_budget_pack"
                batch_sampler, sampler_name = _wrap_accumulation_mixing(
                    batch_sampler,
                    length_records,
                    sampler_name,
                )
            else:
                raise ValueError(
                    "data.sequence_packing.sampler must be 'padded_budget_pack', "
                    f"got {packing_sampler!r}"
                )

    if batch_sampler is None and accumulation_mixing_enabled:
        if len(length_records) == len(dataset):
            fixed_sampler = FixedSizeBatchSampler(
                len(dataset),
                batch_size=batch_size,
                drop_last=drop_last,
                shuffle=shuffle,
                seed=int(cfg.get("seed", 42)),
            )
            batch_sampler, sampler_name = _wrap_accumulation_mixing(
                fixed_sampler,
                length_records,
                "fixed",
            )
        else:
            print(
                f"⚠️  Stage-2 accumulation_mixing disabled for {split}: "
                f"got {len(length_records)} records for {len(dataset)} samples"
            )

    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "collate_fn": DataCollatorForStage2(pad_value=0.0),
        "worker_init_fn": _worker_init_fn,
    }
    if num_workers > 0:
        _configure_spawn_worker_thread_environment(data_cfg)
        loader_kwargs["persistent_workers"] = persistent_workers
        loader_kwargs["prefetch_factor"] = prefetch_factor
        multiprocessing_context = _resolve_dataloader_multiprocessing_context(
            data_cfg,
            num_workers,
            split=split,
        )
        in_order, timeout_seconds = _resolve_dataloader_delivery_controls(
            data_cfg,
            num_workers,
            split=split,
        )
        loader_kwargs["in_order"] = in_order
        loader_kwargs["timeout"] = timeout_seconds
        if multiprocessing_context is not None:
            loader_kwargs["multiprocessing_context"] = multiprocessing_context
    else:
        multiprocessing_context = None
        in_order, timeout_seconds = True, 0.0
    if batch_sampler is not None:
        loader_kwargs["batch_sampler"] = batch_sampler
    else:
        loader_kwargs["batch_size"] = batch_size
        loader_kwargs["shuffle"] = shuffle
        loader_kwargs["drop_last"] = drop_last
    stage1_cache_cfg = stage1_latent_cache_cfg
    stage1_cache_enabled = bool(stage1_cache_cfg.get("enabled", False))
    stage1_cache_layout = str(stage1_cache_cfg.get("cache_layout", stage1_cache_cfg.get("layout", "global")))
    stage1_cache_dir = stage1_cache_cfg.get("cache_dir", stage1_cache_cfg.get("root", ""))
    print(
        f"[v2:stage2:{split}] DataLoader: batch_size={batch_size}, "
        f"num_workers={num_workers}, pin_memory={pin_memory}, "
        f"persistent_workers={persistent_workers}, prefetch_factor={prefetch_factor}, "
        f"mp_context={multiprocessing_context or 'default'}, "
        f"in_order={in_order}, timeout={timeout_seconds:g}s, "
        f"cache(video/episode/parquet)="
        f"{data_cfg.get('video_cache_size')}/{data_cfg.get('episode_cache_size')}/{data_cfg.get('parquet_cache_size')}, "
        f"temporal_sampling={temporal_sampling_cfg['mode'] if temporal_sampling_cfg['enabled'] else 'legacy'}, "
        f"sampler={sampler_name}, accumulation_mixing={accumulation_mixing_active}, "
        f"visual_feature_cache={bool(dict(data_cfg.get('visual_feature_cache', {})).get('enabled', False))}, "
        f"stage1_latent_cache={stage1_cache_enabled}"
        f"(layout={stage1_cache_layout}, dir={stage1_cache_dir}, "
        f"use_intent={bool(stage1_cache_cfg.get('use_intent', True))}, "
        f"use_windows={bool(stage1_cache_cfg.get('use_windows', True))}), "
        f"combinations={len(dataset)}, "
        f"pair_counts={getattr(dataset, 'pair_type_counts', {})}"
    )
    return register_dataloader(DataLoader(**loader_kwargs))


def _move_stage1_real_batch(batch: dict, device: torch.device) -> dict[str, Any]:
    demo_images = batch["demo_vision_features"].to(device, non_blocking=True)
    demo_action = batch["demo_action"].to(device, non_blocking=True)
    valid_mask = batch["valid_mask"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    vision_attention_mask = batch["vision_attention_mask"].to(device, non_blocking=True)
    camera_valid_mask = batch.get("camera_valid_mask")
    if camera_valid_mask is not None:
        camera_valid_mask = camera_valid_mask.to(device, non_blocking=True)
    combined_mask = valid_mask * attention_mask.unsqueeze(-1).to(valid_mask.dtype)
    moved = {
        "visual_features": demo_images,
        "action": demo_action,
        "valid_mask": combined_mask,
        "action_attention_mask": attention_mask,
        "vision_attention_mask": vision_attention_mask,
        "camera_valid_mask": camera_valid_mask,
        "equivalence_ids": batch.get("equivalence_ids"),
        "task_ids": batch.get("task_ids"),
    }
    for key in (
        "vision_segment_ids",
        "action_segment_ids",
        "vision_local_time_ids",
        "action_local_time_ids",
        "segment_valid_mask",
        "segment_camera_valid_mask",
    ):
        if key in batch:
            moved[key] = batch[key].to(device, non_blocking=True)
    return moved


def _move_optional_tensor(batch: dict, key: str, device: torch.device) -> torch.Tensor | None:
    value = batch.get(key)
    if value is None:
        return None
    return value.to(device, non_blocking=True)


def _move_stage2_real_batch(batch: dict, device: torch.device) -> dict[str, Any]:
    intent = IntentDemoBatch(
        visual_features=_move_optional_tensor(batch, "intent_vision_features", device),
        action=_move_optional_tensor(batch, "intent_action", device),
        valid_mask=_move_optional_tensor(batch, "intent_valid_mask", device),
        vision_attention_mask=_move_optional_tensor(batch, "intent_vision_attention_mask", device),
        camera_valid_mask=_move_optional_tensor(batch, "intent_camera_valid_mask", device),
        fused_tokens=_move_optional_tensor(batch, "intent_fused_tokens", device),
        fused_token_validity=_move_optional_tensor(batch, "intent_fused_token_validity", device),
    )
    actor = ActorContextBatch(
        visual_features=_move_optional_tensor(batch, "actor_vision_features", device),
        proprio=batch["actor_proprio"].to(device, non_blocking=True),
        valid_mask=batch["actor_valid_mask"].to(device, non_blocking=True),
        vision_attention_mask=_move_optional_tensor(batch, "actor_vision_attention_mask", device),
        camera_valid_mask=_move_optional_tensor(batch, "actor_camera_valid_mask", device),
        fused_tokens=_move_optional_tensor(batch, "actor_fused_tokens", device),
        fused_token_validity=_move_optional_tensor(batch, "actor_fused_token_validity", device),
        current_t=batch["actor_current_t"].to(device, non_blocking=True),
        visual_start_t=batch["actor_visual_start_t"].to(device, non_blocking=True),
        visual_end_t=batch["actor_visual_end_t"].to(device, non_blocking=True),
        proprio_t=batch["actor_proprio_t"].to(device, non_blocking=True),
        robot_id=batch.get("robot_id"),
    )
    target = TargetFutureBatch(
        visual_features=_move_optional_tensor(batch, "target_vision_features", device),
        vision_attention_mask=_move_optional_tensor(batch, "target_vision_attention_mask", device),
        camera_valid_mask=_move_optional_tensor(batch, "target_camera_valid_mask", device),
        action=batch["action_gt"].to(device, non_blocking=True),
        valid_mask=batch["action_gt_valid_mask"].to(device, non_blocking=True),
        action_start_t=batch["target_action_start_t"].to(device, non_blocking=True),
        action_end_t=batch["target_action_end_t"].to(device, non_blocking=True),
        visual_start_t=batch.get("target_visual_start_t").to(device, non_blocking=True)
        if batch.get("target_visual_start_t") is not None
        else None,
        visual_end_t=batch.get("target_visual_end_t").to(device, non_blocking=True)
        if batch.get("target_visual_end_t") is not None
        else None,
        fused_tokens=_move_optional_tensor(batch, "target_fused_tokens", device),
        fused_token_validity=_move_optional_tensor(batch, "target_fused_token_validity", device),
    )
    return {
        "intent": intent,
        "actor": actor,
        "target": target,
        # Use the semantic task name rather than dataset-qualified task_id so
        # the conditioning vocabulary does not encode a dataset/domain shortcut.
        "task_ids": batch.get("raw_task_id"),
    }


def _scalar(value: torch.Tensor | float | int) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().cpu().item())
    return float(value)


def _detach_metric(value: torch.Tensor | float | int) -> torch.Tensor | float:
    """延迟把训练指标搬到 CPU，避免每个 microbatch 都触发 CUDA 同步。"""
    if isinstance(value, torch.Tensor):
        metric = value.detach()
        if metric.numel() != 1:
            metric = metric.float().mean()
        else:
            metric = metric.float().reshape(())
        return metric
    return float(value)


def _accumulate_metric(
    sums: dict[str, torch.Tensor | float],
    key: str,
    value: torch.Tensor | float | int,
) -> None:
    metric = _detach_metric(value)
    if key not in sums:
        sums[key] = metric
        return
    sums[key] = sums[key] + metric


def _mean_metric(value: torch.Tensor | float, count: int) -> float:
    mean_value = value / max(count, 1)
    return _scalar(mean_value) if isinstance(mean_value, torch.Tensor) else float(mean_value)


class Stage1ReconstructionMaskScheduler:
    """按固定窗口配额、可恢复地选择 Stage-1 重建 mask 变体。"""

    BRANCHES = ("partial", "clean", "video_only")

    def __init__(self, cfg: dict):
        training_cfg = dict(cfg.get("training", {}))
        schedule_cfg = dict(
            training_cfg.get(
                "stage1_reconstruction_mask_schedule",
                training_cfg.get("stage1_branch_schedule", {}),
            )
        )
        self.window_steps = int(schedule_cfg.get("window_steps", 100))
        self.seed = int(schedule_cfg.get("seed", cfg.get("seed", 42)))
        probabilities = dict(
            schedule_cfg.get(
                "probabilities",
                {"partial": 0.80, "clean": 0.10, "video_only": 0.10},
            )
        )
        raw_counts = [float(probabilities.get(name, 0.0)) * self.window_steps for name in self.BRANCHES]
        counts = [int(math.floor(value)) for value in raw_counts]
        remaining = self.window_steps - sum(counts)
        order = sorted(
            range(len(self.BRANCHES)),
            key=lambda index: raw_counts[index] - counts[index],
            reverse=True,
        )
        for index in order[:remaining]:
            counts[index] += 1
        self.counts = dict(zip(self.BRANCHES, counts))
        self._cache: dict[int, tuple[str, ...]] = {}

    def branch(self, raw_micro_step: int) -> str:
        step = max(0, int(raw_micro_step))
        window_index, offset = divmod(step, self.window_steps)
        if window_index not in self._cache:
            sequence = [name for name in self.BRANCHES for _ in range(self.counts[name])]
            rng = random.Random(self.seed + window_index)
            rng.shuffle(sequence)
            self._cache = {window_index: tuple(sequence)}
        return self._cache[window_index][offset]


# 保留旧导入名，避免外部脚本在配置迁移期间立即失效。
Stage1BranchScheduler = Stage1ReconstructionMaskScheduler


def _progress_write(message: str) -> None:
    tqdm.write(message)


def _warn_stage1_alignment_health(
    train_payload: Mapping[str, float | int],
    cfg: Mapping[str, Any],
    *,
    global_step: int,
) -> None:
    """定期检查动态 microbatch 下 Alignment/VAM 是否真正拿到负样本。"""
    monitor_cfg = dict(dict(cfg.get("training", {})).get("alignment_monitor", {}))
    if not bool(monitor_cfg.get("enabled", True)):
        return
    warn_every = max(1, int(monitor_cfg.get("warn_every_steps", 200)))
    if int(global_step) % warn_every != 0:
        return

    warnings = []
    batch_samples = float(train_payload.get("train/batch_samples", 0.0))
    negatives_per_row = float(train_payload.get("train/global_negative_pairs_per_valid_row", 0.0))
    skipped_fraction = float(train_payload.get("train/vam_skipped_fraction", 0.0))
    equivalence_coverage = float(train_payload.get("train/global_equivalence_id_coverage", 0.0))
    if 0.0 < batch_samples < float(monitor_cfg.get("min_batch_samples", 2)):
        warnings.append(f"batch_samples={batch_samples:.2f}<2")
    min_negatives = float(monitor_cfg.get("min_negative_pairs_per_valid_row", 1.0))
    if negatives_per_row < min_negatives:
        warnings.append(
            f"global_negative_pairs_per_valid_row={negatives_per_row:.2f}<{min_negatives:.2f}"
        )
    max_skipped = float(monitor_cfg.get("max_vam_skipped_fraction", 0.5))
    if skipped_fraction > max_skipped:
        warnings.append(f"vam_skipped_fraction={skipped_fraction:.2f}>{max_skipped:.2f}")
    if bool(monitor_cfg.get("warn_if_no_equivalence_ids", False)) and equivalence_coverage <= 0.0:
        warnings.append("global_equivalence_id_coverage=0")
    if warnings:
        _progress_write(
            f"[v2:stage1][alignment-health][step={global_step}] " + " | ".join(warnings)
        )


def _v2_amp_settings(training_cfg: dict, device: torch.device) -> tuple[bool, torch.dtype, str]:
    use_amp = bool(training_cfg.get("use_amp", True)) and device.type == "cuda"
    amp_dtype_str = str(training_cfg.get("amp_dtype", "bfloat16")).lower()
    if amp_dtype_str in {"bf16", "bfloat16"}:
        amp_dtype = torch.bfloat16
        amp_dtype_str = "bfloat16"
    elif amp_dtype_str in {"fp16", "float16"}:
        amp_dtype = torch.float16
        amp_dtype_str = "float16"
    else:
        amp_dtype = torch.float32
        amp_dtype_str = "float32"
        use_amp = False
    return use_amp, amp_dtype, amp_dtype_str


def _resolve_v2_validation_schedule(training_cfg: dict[str, Any]) -> tuple[int, int, str]:
    unit_aliases = {
        "step": "steps",
        "steps": "steps",
        "epoch": "epochs",
        "epochs": "epochs",
    }
    legacy_val_every_steps = int(training_cfg.get("val_every_steps", 0))
    legacy_val_every_epochs = int(training_cfg.get("val_every_epochs", 0))
    if legacy_val_every_steps < 0:
        raise ValueError("training.val_every_steps 必须 >= 0")
    if legacy_val_every_epochs < 0:
        raise ValueError("training.val_every_epochs 必须 >= 0")

    if "val_every" not in training_cfg and "val_every_unit" not in training_cfg:
        if legacy_val_every_steps > 0:
            return legacy_val_every_steps, 0, "steps"
        if legacy_val_every_epochs > 0:
            return 0, legacy_val_every_epochs, "epochs"
        return 0, 0, "final"

    raw_unit = str(training_cfg.get("val_every_unit", "steps")).strip().lower()
    val_every_unit = unit_aliases.get(raw_unit)
    if val_every_unit is None:
        raise ValueError("training.val_every_unit 必须是 steps、step、epochs 或 epoch")

    legacy_default = legacy_val_every_steps if val_every_unit == "steps" else legacy_val_every_epochs
    val_every = int(training_cfg.get("val_every", legacy_default))
    if val_every < 0:
        raise ValueError("training.val_every 必须 >= 0")
    if val_every == 0:
        return 0, 0, "final"
    if val_every_unit == "steps":
        return val_every, 0, "steps"
    return 0, val_every, "epochs"


def _resolve_v2_checkpoint_schedule(training_cfg: dict[str, Any]) -> tuple[int, int, str]:
    unit_aliases = {
        "step": "steps",
        "steps": "steps",
        "epoch": "epochs",
        "epochs": "epochs",
    }
    legacy_save_freq_steps = int(training_cfg.get("save_freq_steps", 0))
    legacy_save_freq_epochs = int(training_cfg.get("save_freq", training_cfg.get("save_freq_epochs", 0)))
    if legacy_save_freq_steps < 0:
        raise ValueError("training.save_freq_steps 必须 >= 0")
    if legacy_save_freq_epochs < 0:
        raise ValueError("training.save_freq/save_freq_epochs 必须 >= 0")

    if "save_every" not in training_cfg and "save_every_unit" not in training_cfg:
        if legacy_save_freq_steps > 0:
            return legacy_save_freq_steps, 0, "steps"
        if legacy_save_freq_epochs > 0:
            return 0, legacy_save_freq_epochs, "epochs"
        return 0, 0, "final"

    raw_unit = str(training_cfg.get("save_every_unit", "epochs")).strip().lower()
    save_every_unit = unit_aliases.get(raw_unit)
    if save_every_unit is None:
        raise ValueError("training.save_every_unit 必须是 steps、step、epochs 或 epoch")

    legacy_default = legacy_save_freq_steps if save_every_unit == "steps" else legacy_save_freq_epochs
    save_every = int(training_cfg.get("save_every", legacy_default))
    if save_every < 0:
        raise ValueError("training.save_every 必须 >= 0")
    if save_every == 0:
        return 0, 0, "final"
    if save_every_unit == "steps":
        return save_every, 0, "steps"
    return 0, save_every, "epochs"


class V2StepProfiler:
    """Sample step timing to locate DataLoader, H2D, and GPU compute stalls."""

    def __init__(self, cfg: dict, *, wandb_run=None):
        profiler_cfg = dict(dict(cfg.get("training", {})).get("step_profiler", {}))
        self.enabled = bool(profiler_cfg.get("enabled", False))
        self.profile_freq = max(1, int(profiler_cfg.get("profile_freq", 50)))
        self.warmup_steps = max(0, int(profiler_cfg.get("warmup_steps", 5)))
        self.sync_cuda = bool(profiler_cfg.get("sync_cuda", True))
        self.log_to_wandb = bool(profiler_cfg.get("log_to_wandb", True))
        self.log_memory = bool(profiler_cfg.get("log_memory", True))
        self.wandb_run = wandb_run
        self.current: dict[str, float] = {}
        self.running_sums: dict[str, float] = {}
        self.running_count = 0
        self._last_time = 0.0
        self._step_start = 0.0
        self._iter_start = 0.0

    def should_profile(self, raw_step: int) -> bool:
        if not self.enabled or raw_step <= self.warmup_steps:
            return False
        return ((raw_step - self.warmup_steps) % self.profile_freq) == 0

    def _sync(self) -> None:
        if self.sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()

    def start_step(self, *, data_wait_seconds: float, iter_start_time: float) -> None:
        self.current = {"data_wait_ms": float(data_wait_seconds) * 1000.0}
        self._iter_start = float(iter_start_time)
        self._sync()
        if self.log_memory and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        now = time.perf_counter()
        self._step_start = now
        self._last_time = now

    def mark(self, name: str) -> None:
        self._sync()
        now = time.perf_counter()
        self.current[name] = (now - self._last_time) * 1000.0
        self._last_time = now

    def finish(self, *, raw_step: int, optimizer_step: int, epoch: int, pbar) -> None:
        self._sync()
        finish_time = time.perf_counter()
        self.current["total_step_ms"] = (finish_time - self._step_start) * 1000.0
        if self._iter_start > 0:
            self.current["wall_iter_ms"] = (finish_time - self._iter_start) * 1000.0
        if self.log_memory and torch.cuda.is_available():
            self.current["gpu_mem_allocated_mb"] = torch.cuda.memory_allocated() / (1024**2)
            self.current["gpu_mem_reserved_mb"] = torch.cuda.memory_reserved() / (1024**2)
            self.current["gpu_max_allocated_mb"] = torch.cuda.max_memory_allocated() / (1024**2)

        self.running_count += 1
        for name, value in self.current.items():
            self.running_sums[name] = self.running_sums.get(name, 0.0) + float(value)

        order = [
            "data_wait_ms",
            "h2d_ms",
            "forward_ms",
            "backward_ms",
            "optim_ms",
            "callback_ms",
            "total_step_ms",
            "wall_iter_ms",
        ]
        parts = []
        for name in order:
            if name in self.current:
                avg = self.running_sums[name] / max(self.running_count, 1)
                parts.append(f"{name}={self.current[name]:.1f}ms(avg {avg:.1f})")
        if "gpu_mem_allocated_mb" in self.current:
            parts.append(
                "mem_alloc/reserved/peak="
                f"{self.current['gpu_mem_allocated_mb']:.0f}/"
                f"{self.current['gpu_mem_reserved_mb']:.0f}/"
                f"{self.current['gpu_max_allocated_mb']:.0f}MB"
            )

        pbar.write(
            f"[v2-profiler][epoch={epoch + 1} raw_step={raw_step} opt_step={optimizer_step}] "
            + " | ".join(parts)
        )

        if self.wandb_run is not None and wandb is not None and self.log_to_wandb:
            wandb.log(
                {
                    "global_step": int(optimizer_step),
                    "profiler/raw_step": int(raw_step),
                    **{f"profiler/{name}": value for name, value in self.current.items()},
                }
            )


V2_CORE_METRIC_KEYS = (
    "loss",
    "action_rec_loss",
    "clean_action_rec_loss",
    "partial_action_rec_loss",
    "video_only_action_rec_loss",
    "action_velocity_loss",
    "action_mask_fraction",
    "global_alignment_loss",
    "global_positive_pairs",
    "global_negative_pairs",
    "global_valid_rows",
    "global_negative_pairs_per_valid_row",
    "global_sampled_negative_pairs",
    "global_sampled_negative_pairs_per_valid_row",
    "global_effective_negative_pairs_per_valid_row",
    "global_target_negative_pairs_per_row",
    "global_ignored_same_task_pairs",
    "global_equivalent_positive_pairs",
    "global_equivalence_id_coverage",
    "global_logit_scale",
    "global_logit_bias",
    "video_to_action_recall_at_1",
    "video_to_action_recall_at_5",
    "action_to_video_recall_at_1",
    "action_to_video_recall_at_5",
    "vam_loss",
    "vam_accuracy",
    "vam_batch_auc",
    "vam_negative_similarity",
    "vam_video_negative_candidates",
    "vam_action_negative_candidates",
    "vam_skipped_fraction",
    "vam_participating_anchors",
    "branch_clean",
    "branch_partial",
    "branch_video_only",
    "action_masked_rec_loss",
    "visual_pred_loss",
    "visual_masked_loss",
    "visual_visible_near_loss",
    "latent_balance_loss",
    "latent_token_diversity_loss",
    "source_gate_balance_loss",
    "source_gate_visual_mean",
    "source_gate_action_mean",
    "decoder_latent_noise_std",
    "decoder_latent_noise_ratio",
    "flow_loss",
    "repa_loss",
    "flow_target_mse",
    "flow_pred_mse",
    "flow_rel_loss",
    "flow_cosine",
    "z_target_norm",
    "z_target_std",
    "z0_std",
    "rtc_delay_mean",
    "rtc_full_prefix_mean",
    "rtc_prefix_token_fraction",
    "rtc_action_postfix_fraction",
    "decode_loss",
    "sample_decode_loss",
    "smooth_loss",
    "wrist_pos_loss",
    "wrist_z_loss",
    "wrist_rot_loss",
    "wrist_smooth_loss",
    "wrist_pos_weighted_loss",
    "wrist_z_weighted_loss",
    "wrist_rot_weighted_loss",
    "wrist_smooth_weighted_loss",
    "target_abs_roundtrip_mse",
    "target_wrist_pos_abs_roundtrip_mae",
    "target_wrist_z_abs_min",
    "target_wrist_z_abs_max",
    "target_wrist_z_abs_mean",
    "target_wrist_z_abs_frac_095_105",
    "raw_wrist_z_abs_min",
    "raw_wrist_z_abs_max",
    "raw_wrist_z_abs_mean",
    "raw_wrist_z_abs_frac_095_105",
    "sample_abs_mse",
    "sample_wrist_pos_abs_mae",
    "sample_wrist_z_abs_min",
    "sample_wrist_z_abs_max",
    "sample_wrist_z_abs_mean",
    "sample_wrist_z_abs_frac_095_105",
    "fused_token_norm",
)


def _v2_metric_payload(
    out: dict[str, torch.Tensor],
    *,
    prefix: str,
    global_step: int,
    lr: float | None = None,
) -> dict[str, float | int]:
    payload: dict[str, float | int] = {"global_step": int(global_step)}
    for key in V2_CORE_METRIC_KEYS:
        if key in out:
            payload[f"{prefix}/{key}"] = _scalar(out[key])
    if lr is not None:
        payload[f"{prefix}/lr"] = float(lr)
    return payload


_V2_EXTERNAL_CHECKPOINT_PREFIXES = ("vjepa_video_encoder.",)


def _filter_v2_external_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        str(key).removeprefix("module."): value
        for key, value in state_dict.items()
        if isinstance(value, torch.Tensor)
        and not str(key).removeprefix("module.").startswith(_V2_EXTERNAL_CHECKPOINT_PREFIXES)
    }


def _v2_model_checkpoint_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """只保存本项目训练态权重，跳过外部 frozen V-JEPA backbone。"""
    return _filter_v2_external_state_dict(model.state_dict())


def _v2_trainable_ema_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return trainable parameters and persistent buffers owned by their module tree."""
    full_state = _v2_model_checkpoint_state_dict(model)
    trainable_parameter_keys: set[str] = set()
    trainable_module_tree: set[str] = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        normalized_name = str(name).removeprefix("module.")
        trainable_parameter_keys.add(normalized_name)
        module_name = normalized_name.rpartition(".")[0]
        parts = module_name.split(".") if module_name else []
        trainable_module_tree.add("")
        for depth in range(1, len(parts) + 1):
            trainable_module_tree.add(".".join(parts[:depth]))

    trainable_buffer_keys = {
        str(name).removeprefix("module.")
        for name, _ in model.named_buffers()
        if str(name).removeprefix("module.").rpartition(".")[0] in trainable_module_tree
    }
    tracked_keys = trainable_parameter_keys | trainable_buffer_keys
    return {
        key: value
        for key, value in full_state.items()
        if key in tracked_keys
    }


class V2StateDictEMA:
    """State-dict EMA that keeps only trainable state resident by default."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        config: dict[str, Any],
    ):
        self.config = dict(config)
        self.trainable_only = bool(self.config.get("trainable_only", True))
        self.config["trainable_only"] = self.trainable_only
        self.update_after_step = int(self.config.get("update_after_step", 0))
        self.inv_gamma = float(self.config.get("inv_gamma", 1.0))
        self.power = float(self.config.get("power", 0.75))
        self.min_value = float(self.config.get("min_value", 0.0))
        self.max_value = float(self.config.get("max_value", 0.9999))
        self.decay = 0.0
        self.optimization_step = 0
        self.ema_state_dict: dict[str, torch.Tensor] = {}
        self.set_to_model(model)

    def _tracked_model_state(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        if self.trainable_only:
            return _v2_trainable_ema_state_dict(model)
        return _v2_model_checkpoint_state_dict(model)

    def get_decay(self, optimization_step: int) -> float:
        step = max(0, int(optimization_step) - self.update_after_step - 1)
        if step <= 0:
            return 0.0
        value = 1 - (1 + step / self.inv_gamma) ** -self.power
        return max(self.min_value, min(value, self.max_value))

    @torch.no_grad()
    def set_to_model(self, model: torch.nn.Module) -> None:
        self.ema_state_dict = {
            key: value.detach().clone()
            for key, value in self._tracked_model_state(model).items()
        }

    @torch.no_grad()
    def step(self, model: torch.nn.Module) -> None:
        self.decay = self.get_decay(self.optimization_step)
        current_state = self._tracked_model_state(model)
        missing_keys = sorted(set(self.ema_state_dict) - set(current_state))
        unexpected_keys = sorted(set(current_state) - set(self.ema_state_dict))
        if missing_keys or unexpected_keys:
            preview_missing = ", ".join(missing_keys[:5]) or "无"
            preview_unexpected = ", ".join(unexpected_keys[:5]) or "无"
            raise RuntimeError(
                "EMA state_dict 与当前模型参数不一致；"
                f"缺失 key: {preview_missing}; 新增 key: {preview_unexpected}"
            )

        for key, value in current_state.items():
            ema_value = self.ema_state_dict[key]
            value = value.detach()
            if ema_value.device != value.device:
                ema_value = ema_value.to(device=value.device)
                self.ema_state_dict[key] = ema_value
            if ema_value.dtype != value.dtype and torch.is_floating_point(ema_value):
                value = value.to(dtype=ema_value.dtype)
            if torch.is_floating_point(ema_value):
                ema_value.mul_(self.decay)
                ema_value.add_(value, alpha=1.0 - self.decay)
            else:
                ema_value.copy_(value)
        self.optimization_step += 1

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.ema_state_dict

    def materialize_model_state_dict(
        self,
        model: torch.nn.Module,
    ) -> dict[str, torch.Tensor]:
        """Merge tracked EMA values with current untracked state for standalone checkpoints."""
        full_state = _v2_model_checkpoint_state_dict(model)
        missing_keys = sorted(set(self.ema_state_dict) - set(full_state))
        if missing_keys:
            preview = ", ".join(missing_keys[:8])
            raise RuntimeError(f"EMA tracked keys are missing from model state_dict: {preview}")
        return {
            key: self.ema_state_dict.get(key, value)
            for key, value in full_state.items()
        }

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], *, strict: bool = True) -> None:
        clean_state = _filter_v2_external_state_dict(state_dict)
        missing_keys = sorted(set(self.ema_state_dict) - set(clean_state))
        unexpected_keys = sorted(set(clean_state) - set(self.ema_state_dict))
        # A trainable-only EMA can resume old checkpoints whose EMA stored the
        # full model. Extra frozen keys are intentionally ignored.
        disallowed_unexpected = unexpected_keys if not self.trainable_only else []
        if strict and (missing_keys or disallowed_unexpected):
            preview_missing = ", ".join(missing_keys[:8]) or "无"
            preview_unexpected = ", ".join(disallowed_unexpected[:8]) or "无"
            raise RuntimeError(
                "EMA checkpoint 与当前模型结构不匹配；"
                f"缺失 key: {preview_missing}; 多余 key: {preview_unexpected}"
            )
        for key, value in clean_state.items():
            if key in self.ema_state_dict:
                target = self.ema_state_dict[key]
                self.ema_state_dict[key] = value.detach().to(
                    device=target.device,
                    dtype=target.dtype,
                ).clone()


def _resolve_v2_ema_checkpoint_schedule(training_cfg: dict[str, Any]) -> tuple[bool, int, int, str, dict[str, Any]]:
    ema_cfg = dict(training_cfg.get("ema", {}))
    enabled = bool(ema_cfg.get("enabled", False))
    if not enabled:
        return False, 0, 0, "disabled", ema_cfg

    unit_aliases = {
        "step": "steps",
        "steps": "steps",
        "epoch": "epochs",
        "epochs": "epochs",
    }
    raw_unit = str(ema_cfg.get("save_every_unit", "steps")).strip().lower()
    save_every_unit = unit_aliases.get(raw_unit)
    if save_every_unit is None:
        raise ValueError("training.ema.save_every_unit 必须是 steps、step、epochs 或 epoch")

    save_every = int(ema_cfg.get("save_every", 0))
    if save_every < 0:
        raise ValueError("training.ema.save_every 必须 >= 0")
    if save_every == 0:
        return True, 0, 0, "final", ema_cfg
    if save_every_unit == "steps":
        return True, save_every, 0, "steps", ema_cfg
    return True, 0, save_every, "epochs", ema_cfg


def _build_v2_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    training_cfg: dict,
    total_steps: int,
    base_lr: float,
    steps_per_epoch: int | None = None,
) -> LambdaLR | None:
    warmup_steps = _resolve_v2_warmup_steps(
        training_cfg,
        steps_per_epoch=steps_per_epoch,
    )
    schedule = str(training_cfg.get("lr_schedule", "constant")).lower()
    min_lr = float(training_cfg.get("min_lr", 0.0))
    min_lr_ratio = min(max(min_lr / base_lr, 0.0), 1.0) if base_lr > 0 else 0.0
    default_initial_lr = base_lr / warmup_steps if warmup_steps > 0 else 0.0
    initial_lr = float(training_cfg.get("initial_lr", default_initial_lr))
    initial_lr_ratio = min(max(initial_lr / base_lr, 0.0), 1.0) if base_lr > 0 else 0.0

    if warmup_steps <= 0 and schedule in {"constant", "none", "off"}:
        return None

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            progress = float(step) / float(warmup_steps)
            return initial_lr_ratio + (1.0 - initial_lr_ratio) * progress
        if schedule == "cosine":
            decay_steps = max(int(total_steps) - warmup_steps, 1)
            progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
        return 1.0

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _resolve_v2_warmup_steps(training_cfg: dict, *, steps_per_epoch: int | None) -> int:
    if not bool(training_cfg.get("enable_warmup", True)):
        return 0
    unit_aliases = {
        "step": "steps",
        "steps": "steps",
        "epoch": "epochs",
        "epochs": "epochs",
    }
    if "warmup" in training_cfg or "warmup_unit" in training_cfg:
        raw_unit = str(training_cfg.get("warmup_unit", "steps")).strip().lower()
        warmup_unit = unit_aliases.get(raw_unit)
        if warmup_unit is None:
            raise ValueError("training.warmup_unit 必须是 steps、step、epochs 或 epoch")
        warmup_value = float(training_cfg.get("warmup", 0))
        if warmup_value < 0:
            raise ValueError("training.warmup 必须 >= 0")
        if warmup_unit == "steps":
            return max(0, int(warmup_value))
        if warmup_value <= 0 or steps_per_epoch is None:
            return 0
        return max(1, int(math.ceil(warmup_value * max(steps_per_epoch, 1))))

    if "warmup_steps" in training_cfg:
        return max(0, int(training_cfg.get("warmup_steps", 0)))

    warmup_epochs = float(training_cfg.get("warmup_epochs", 0.0))
    if warmup_epochs <= 0:
        return 0
    if steps_per_epoch is None:
        return 0
    return max(1, int(math.ceil(warmup_epochs * max(steps_per_epoch, 1))))


def _v2_checkpoint_data_schemas(cfg: dict) -> list[str]:
    data_cfg = dict(cfg.get("data", {}))
    schemas: set[str] = set()
    if data_cfg.get("required_data_schema"):
        schemas.add(str(data_cfg["required_data_schema"]))

    def add_entries(entries: Any) -> None:
        for entry in list(entries or []):
            if isinstance(entry, Mapping) and entry.get("required_data_schema"):
                schemas.add(str(entry["required_data_schema"]))

    add_entries(data_cfg.get("dataset_paths"))
    for group in list(data_cfg.get("dataset_groups", []) or []):
        if isinstance(group, Mapping):
            if group.get("required_data_schema"):
                schemas.add(str(group["required_data_schema"]))
            add_entries(group.get("dataset_paths", group.get("paths")))
    if not schemas:
        schemas.add("d324_state_action_v2")
    return sorted(schemas)


def _v2_checkpoint_data_schema(cfg: dict) -> str:
    schemas = _v2_checkpoint_data_schemas(cfg)
    return schemas[0] if len(schemas) == 1 else "mixed"


def _require_compatible_checkpoint_schema(
    checkpoint: Mapping[str, Any],
    required_data_schema: str | None,
    *,
    context: str,
) -> None:
    if not required_data_schema:
        return
    checkpoint_schema = checkpoint.get("data_schema")
    checkpoint_schemas = {
        str(value) for value in list(checkpoint.get("data_schemas", []) or [])
    }
    if checkpoint_schema:
        checkpoint_schemas.add(str(checkpoint_schema))
    if required_data_schema not in checkpoint_schemas:
        raise ValueError(
            f"{context} data_schema={checkpoint_schema!r}, "
            f"data_schemas={sorted(checkpoint_schemas)!r}，"
            f"当前配置要求 {required_data_schema!r}。"
        )


def _require_compatible_stage1_action_normalizer(
    checkpoint: Mapping[str, Any],
    action_normalizer_stats: dict[str, Any],
    *,
    context: str,
    allow_missing: bool,
) -> None:
    single = checkpoint.get("action_normalizer")
    if isinstance(single, Mapping):
        require_matching_action_normalizer_metadata(
            action_normalizer_stats, single, context=context
        )
        return

    multiple = checkpoint.get("action_normalizers")
    if isinstance(multiple, Mapping) and multiple:
        matches: list[str] = []
        errors: list[str] = []
        for dataset_name, metadata in multiple.items():
            try:
                require_matching_action_normalizer_metadata(
                    action_normalizer_stats,
                    metadata,
                    context=f"{context} dataset={dataset_name}",
                )
            except ValueError as exc:
                errors.append(str(exc))
            else:
                matches.append(str(dataset_name))
        if matches:
            print(
                f"[v2:stage2_latent_policy] 匹配 Stage-1 逐数据集 action normalizer: "
                f"dataset={','.join(matches)}"
            )
            return
        raise ValueError(
            f"{context} 的逐数据集 action_normalizers 均与当前统计不匹配。"
            + (f" 首个错误: {errors[0]}" if errors else "")
        )

    if allow_missing:
        current_meta = action_normalizer_metadata(action_normalizer_stats)
        print(
            "⚠️ Stage-1 checkpoint 缺少 action normalizer metadata；"
            "已按显式 legacy 开关信任当前 data.statistics_path。"
        )
        print(
            "[v2:stage2_latent_policy] 当前 action normalizer: "
            f"statistics_version={current_meta.get('statistics_version')}, "
            f"representation={current_meta.get('representation')}, "
            f"statistics_sha256={current_meta.get('statistics_sha256')}"
        )
        return
    require_matching_action_normalizer_metadata(
        action_normalizer_stats, None, context=context
    )


def _build_v2_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR | None = None,
    scaler: GradScaler | None = None,
    ema: V2StateDictEMA | None = None,
    cfg: dict,
    stage: str,
    global_step: int,
    epoch: int | None,
    raw_micro_step: int | None = None,
    output_dir: Path,
    checkpoint_dir: Path,
    action_normalizer_stats: dict[str, Any] | None = None,
    action_normalizer_stats_by_dataset: dict[str, dict[str, Any]] | None = None,
    state_normalizer_stats: dict[str, Any] | None = None,
) -> dict:
    checkpoint = {
        "checkpoint_format": "dex_v2_train",
        "checkpoint_version": 3,
        "data_schema": _v2_checkpoint_data_schema(cfg),
        "data_schemas": _v2_checkpoint_data_schemas(cfg),
        "checkpoint_kind": "training",
        "model_state_dict": _v2_model_checkpoint_state_dict(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": cfg,
        "stage": stage,
        "method": cfg["experiment"]["method"],
        "global_step": global_step,
        # 兼容旧 checkpoint 里用 steps 表示 global_step 的字段名。
        "steps": global_step,
        "epoch": epoch,
        "raw_micro_step": raw_micro_step,
        "output_dir": str(output_dir),
        "checkpoint_dir": str(checkpoint_dir),
    }
    data_cfg = dict(cfg.get("data", {}))
    rtc_train_cfg = dict(cfg.get("training", {}).get("rtc", {}))
    rtc_model_cfg = dict(cfg.get("model", {}).get("latent_dit_policy", {}).get("rtc", {}))
    checkpoint["rtc_capability"] = {
        "enabled": bool(rtc_train_cfg.get("enabled", False)),
        "prefix_conditioning": bool(rtc_model_cfg.get("prefix_conditioning", False)),
        "decoder_prefix_overwrite": bool(rtc_model_cfg.get("prefix_conditioning", False)),
        "max_delay_policy_steps": int(rtc_train_cfg.get("delay_distribution", {}).get("max_policy_steps", 0)),
        "loss_scope": str(rtc_train_cfg.get("loss_scope", "none")),
        "token_alignment": str(rtc_train_cfg.get("token_alignment", "full_tpatch_only")),
        "prefix_latent_source": str(rtc_train_cfg.get("prefix_latent_source", "none")),
    }
    checkpoint["rtc_training_config"] = rtc_train_cfg
    action_encoder_cfg = dict(
        cfg.get("model", {}).get("intent_encoder", {}).get("action_encoder", {})
    )
    checkpoint["rtc_token_time_mapping"] = {
        "pred_horizon": int(cfg.get("common", {}).get("pred_horizon", 50)),
        "t_patch": int(action_encoder_cfg.get("t_patch", 1)),
        "policy_tokens": cfg.get("model", {}).get("latent_dit_policy", {}).get("policy_tokens", "auto"),
        "alignment": str(rtc_train_cfg.get("token_alignment", "full_tpatch_only")),
    }
    if action_normalizer_stats:
        checkpoint["action_normalizer"] = action_normalizer_metadata(action_normalizer_stats)
    elif not action_normalizer_stats_by_dataset:
        checkpoint["action_normalizer"] = {
            **expected_action_normalizer_identity(data_cfg),
            "statistics_path": data_cfg.get("statistics_path"),
            "statistics_sha256": None,
        }
    if action_normalizer_stats_by_dataset:
        checkpoint["action_normalizers"] = {
            str(name): action_normalizer_metadata(stats)
            for name, stats in action_normalizer_stats_by_dataset.items()
        }
    if state_normalizer_stats:
        checkpoint["state_normalizer"] = action_normalizer_metadata(state_normalizer_stats)
    elif data_cfg.get("state_statistics_path"):
        checkpoint["state_normalizer"] = {
            **expected_action_normalizer_identity(data_cfg),
            "statistics_path": data_cfg.get("state_statistics_path"),
            "statistics_sha256": None,
        }
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()
    if ema is not None:
        checkpoint["ema_state_dict"] = ema.state_dict()
        checkpoint["ema_state_scope"] = (
            "trainable_only" if ema.trainable_only else "full_model"
        )
        checkpoint["ema_optimization_step"] = int(ema.optimization_step)
        checkpoint["ema_decay"] = float(ema.decay)
        checkpoint["ema_config"] = dict(ema.config)
    return checkpoint


def _save_v2_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR | None = None,
    scaler: GradScaler | None = None,
    ema: V2StateDictEMA | None = None,
    cfg: dict,
    stage: str,
    global_step: int,
    epoch: int | None,
    raw_micro_step: int | None = None,
    output_dir: Path,
    checkpoint_dir: Path,
    action_normalizer_stats: dict[str, Any] | None = None,
    action_normalizer_stats_by_dataset: dict[str, dict[str, Any]] | None = None,
    state_normalizer_stats: dict[str, Any] | None = None,
) -> None:
    torch.save(
        _build_v2_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            ema=ema,
            cfg=cfg,
            stage=stage,
            global_step=global_step,
            epoch=epoch,
            raw_micro_step=raw_micro_step,
            output_dir=output_dir,
            checkpoint_dir=checkpoint_dir,
            action_normalizer_stats=action_normalizer_stats,
            action_normalizer_stats_by_dataset=action_normalizer_stats_by_dataset,
            state_normalizer_stats=state_normalizer_stats,
        ),
        path,
    )
    print(f"✅ v2 checkpoint saved: {path}")


def _build_v2_ema_checkpoint(
    *,
    model: torch.nn.Module,
    ema: V2StateDictEMA,
    cfg: dict,
    stage: str,
    global_step: int,
    epoch: int | None,
    raw_micro_step: int | None = None,
    output_dir: Path,
    checkpoint_dir: Path,
    action_normalizer_stats: dict[str, Any] | None = None,
    action_normalizer_stats_by_dataset: dict[str, dict[str, Any]] | None = None,
    state_normalizer_stats: dict[str, Any] | None = None,
) -> dict:
    checkpoint = {
        "checkpoint_format": "dex_v2_train",
        "checkpoint_version": 3,
        "data_schema": _v2_checkpoint_data_schema(cfg),
        "data_schemas": _v2_checkpoint_data_schemas(cfg),
        "checkpoint_kind": "ema",
        "model_state_dict": ema.materialize_model_state_dict(model),
        "config": cfg,
        "stage": stage,
        "method": cfg["experiment"]["method"],
        "global_step": global_step,
        "steps": global_step,
        "epoch": epoch,
        "raw_micro_step": raw_micro_step,
        "output_dir": str(output_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "ema_optimization_step": int(ema.optimization_step),
        "ema_decay": float(ema.decay),
        "ema_config": dict(ema.config),
        "ema_state_scope": (
            "trainable_only" if ema.trainable_only else "full_model"
        ),
    }
    data_cfg = dict(cfg.get("data", {}))
    rtc_train_cfg = dict(cfg.get("training", {}).get("rtc", {}))
    rtc_model_cfg = dict(cfg.get("model", {}).get("latent_dit_policy", {}).get("rtc", {}))
    checkpoint["rtc_capability"] = {
        "enabled": bool(rtc_train_cfg.get("enabled", False)),
        "prefix_conditioning": bool(rtc_model_cfg.get("prefix_conditioning", False)),
        "decoder_prefix_overwrite": bool(rtc_model_cfg.get("prefix_conditioning", False)),
        "max_delay_policy_steps": int(rtc_train_cfg.get("delay_distribution", {}).get("max_policy_steps", 0)),
        "loss_scope": str(rtc_train_cfg.get("loss_scope", "none")),
        "token_alignment": str(rtc_train_cfg.get("token_alignment", "full_tpatch_only")),
        "prefix_latent_source": str(rtc_train_cfg.get("prefix_latent_source", "none")),
    }
    checkpoint["rtc_training_config"] = rtc_train_cfg
    action_encoder_cfg = dict(
        cfg.get("model", {}).get("intent_encoder", {}).get("action_encoder", {})
    )
    checkpoint["rtc_token_time_mapping"] = {
        "pred_horizon": int(cfg.get("common", {}).get("pred_horizon", 50)),
        "t_patch": int(action_encoder_cfg.get("t_patch", 1)),
        "policy_tokens": cfg.get("model", {}).get("latent_dit_policy", {}).get("policy_tokens", "auto"),
        "alignment": str(rtc_train_cfg.get("token_alignment", "full_tpatch_only")),
    }
    if action_normalizer_stats:
        checkpoint["action_normalizer"] = action_normalizer_metadata(action_normalizer_stats)
    elif not action_normalizer_stats_by_dataset:
        checkpoint["action_normalizer"] = {
            **expected_action_normalizer_identity(data_cfg),
            "statistics_path": data_cfg.get("statistics_path"),
            "statistics_sha256": None,
        }
    if action_normalizer_stats_by_dataset:
        checkpoint["action_normalizers"] = {
            str(name): action_normalizer_metadata(stats)
            for name, stats in action_normalizer_stats_by_dataset.items()
        }
    if state_normalizer_stats:
        checkpoint["state_normalizer"] = action_normalizer_metadata(state_normalizer_stats)
    elif data_cfg.get("state_statistics_path"):
        checkpoint["state_normalizer"] = {
            **expected_action_normalizer_identity(data_cfg),
            "statistics_path": data_cfg.get("state_statistics_path"),
            "statistics_sha256": None,
        }
    return checkpoint


def _save_v2_ema_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    ema: V2StateDictEMA,
    cfg: dict,
    stage: str,
    global_step: int,
    epoch: int | None,
    raw_micro_step: int | None = None,
    output_dir: Path,
    checkpoint_dir: Path,
    action_normalizer_stats: dict[str, Any] | None = None,
    action_normalizer_stats_by_dataset: dict[str, dict[str, Any]] | None = None,
    state_normalizer_stats: dict[str, Any] | None = None,
) -> None:
    torch.save(
        _build_v2_ema_checkpoint(
            model=model,
            ema=ema,
            cfg=cfg,
            stage=stage,
            global_step=global_step,
            epoch=epoch,
            raw_micro_step=raw_micro_step,
            output_dir=output_dir,
            checkpoint_dir=checkpoint_dir,
            action_normalizer_stats=action_normalizer_stats,
            action_normalizer_stats_by_dataset=action_normalizer_stats_by_dataset,
            state_normalizer_stats=state_normalizer_stats,
        ),
        path,
    )
    print(f"✅ v2 EMA checkpoint saved: {path}")


def _resolve_resume_checkpoint_path(path_like: str | Path) -> Path:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def _resolve_v2_resume_checkpoint_setting(cfg: dict, args: argparse.Namespace) -> str | None:
    """解析 v2 训练断点续训路径，命令行优先于配置文件。"""
    training_cfg = dict(cfg.get("training", {}))
    stage2_cfg = dict(training_cfg.get("stage2", {}))
    experiment_cfg = dict(cfg.get("experiment", {}))
    path_like = (
        args.resume
        or training_cfg.get("resume_checkpoint")
        or training_cfg.get("resume")
    )
    if not path_like and experiment_cfg.get("stage") == "stage2_latent_policy":
        path_like = stage2_cfg.get("resume_checkpoint") or stage2_cfg.get("resume")
    if not path_like:
        path_like = cfg.get("resume_checkpoint") or cfg.get("resume")
    if path_like in (None, ""):
        return None
    return str(path_like)


def _resolve_v2_init_checkpoint_setting(cfg: dict) -> str | None:
    """解析只加载模型权重的初始化 checkpoint。"""
    training_cfg = dict(cfg.get("training", {}))
    stage2_cfg = dict(training_cfg.get("stage2", {}))
    experiment_cfg = dict(cfg.get("experiment", {}))
    path_like = training_cfg.get("init_checkpoint") or cfg.get("init_checkpoint")
    if not path_like and experiment_cfg.get("stage") == "stage2_latent_policy":
        path_like = stage2_cfg.get("init_checkpoint")
    if path_like in (None, ""):
        return None
    return str(path_like)


_V2_STAGE1_CHECKPOINT_PREFIXES = (
    "vision_projector.",
    "visual_camera_embed.",
    "action_encoder.",
    "action_to_model.",
    "visual_action_fusion.",
    "latent_projection.",
    "action_decoder.",
    "visual_feature_decoder.",
)


def _is_v2_stage1_checkpoint_key(key: str) -> bool:
    return key.startswith(_V2_STAGE1_CHECKPOINT_PREFIXES)


def _extract_v2_model_state_dict(checkpoint: Any, checkpoint_path: Path) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for state_key in ("model_state_dict", "state_dict"):
            state_dict = checkpoint.get(state_key)
            if isinstance(state_dict, dict):
                return _filter_v2_external_state_dict(state_dict)
        if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            return _filter_v2_external_state_dict(checkpoint)
    raise ValueError(f"checkpoint 格式无效，缺少 model_state_dict: {checkpoint_path}")


def _resolve_v2_stage1_checkpoint_path(cfg: dict, args: argparse.Namespace) -> str | None:
    training_cfg = dict(cfg.get("training", {}))
    stage2_cfg = dict(training_cfg.get("stage2", {}))
    path_like = (
        args.stage1_checkpoint
        or stage2_cfg.get("stage1_checkpoint")
        or training_cfg.get("stage1_checkpoint")
        or cfg.get("stage1_checkpoint")
    )
    if path_like in (None, ""):
        return None
    return str(path_like)


def _load_v2_stage1_checkpoint(
    path_like: str | Path,
    *,
    model: torch.nn.Module,
    device: torch.device,
    action_normalizer_stats: dict[str, Any],
    allow_missing_action_normalizer_metadata: bool = False,
    required_data_schema: str | None = None,
    target_only: bool = False,
) -> dict[str, int | str]:
    checkpoint_path = _resolve_resume_checkpoint_path(path_like)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"v2 Stage-1 checkpoint 不存在: {checkpoint_path}")
    if action_normalizer_stats is None:
        raise ValueError(
            "加载 Stage-1 checkpoint 前必须先加载当前 data.statistics_path，"
            "否则无法校验 action normalizer fingerprint。"
        )

    print(f"[v2:stage2_latent_policy] 从 Stage-1 checkpoint 初始化共享模块: {checkpoint_path}")
    print("[v2:stage2_latent_policy] checkpoint 先加载到 CPU，避免初始化阶段显存峰值过高")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        _require_compatible_checkpoint_schema(
            checkpoint,
            required_data_schema,
            context="Stage-1 checkpoint",
        )
        checkpoint_stage = checkpoint.get("stage")
        if checkpoint_stage is not None and str(checkpoint_stage) != "stage1_pretrain":
            raise ValueError(
                "Stage-2 初始化权重必须来自 v2 Stage-1 checkpoint: "
                f"checkpoint stage={checkpoint_stage!r}, path={checkpoint_path}"
            )
        _require_compatible_stage1_action_normalizer(
            checkpoint,
            action_normalizer_stats,
            context=f"Stage-1 checkpoint {checkpoint_path}",
            allow_missing=allow_missing_action_normalizer_metadata,
        )

    source_state = _extract_v2_model_state_dict(checkpoint, checkpoint_path)
    stage1_state = {
        key: value
        for key, value in source_state.items()
        if _is_v2_stage1_checkpoint_key(key)
    }
    if target_only:
        # Native action-block weights use the same Stage-1 names; remap only
        # the target graph so intent/actor remain initialized by the primary ckpt.
        stage1_state = {
            ("target_" + key if key.startswith(("action_encoder.", "action_to_model.", "visual_action_fusion.", "latent_projection.")) else key): value
            for key, value in stage1_state.items()
            if key.startswith(("action_encoder.", "action_to_model.", "visual_action_fusion.", "latent_projection."))
        }
    if not stage1_state:
        raise ValueError(
            "Stage-1 checkpoint 中没有可加载的 v2 共享模块权重；"
            f"请确认路径指向 v2 stage1_pretrain checkpoint: {checkpoint_path}"
        )

    missing_keys, unexpected_keys = model.load_state_dict(stage1_state, strict=False)
    target_graph_enabled = bool(getattr(model, "target_encoder_enabled", False))
    missing_stage1_keys = [] if target_only else [
        key for key in missing_keys
        if _is_v2_stage1_checkpoint_key(key)
        # target latent dimensionality can change the decoder input projection;
        # that decoder belongs to the target graph and is not required when
        # loading the legacy shared intent/actor Stage-1 checkpoint.
        and not (target_graph_enabled and key.startswith("action_decoder."))
    ]
    if missing_stage1_keys or unexpected_keys:
        preview_missing = ", ".join(missing_stage1_keys[:8]) or "无"
        preview_unexpected = ", ".join(unexpected_keys[:8]) or "无"
        raise RuntimeError(
            "Stage-1 checkpoint 与当前 Stage-2 结构不匹配；"
            f"缺失共享模块 key: {preview_missing}; "
            f"多余 key: {preview_unexpected}"
        )

    loaded_keys = len(stage1_state)
    skipped_keys = len(source_state) - loaded_keys
    del checkpoint, source_state, stage1_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        "[v2:stage2_latent_policy] Stage-1 初始化完成: "
        f"loaded_keys={loaded_keys}, skipped_non_stage1_keys={skipped_keys}"
    )
    return {
        "path": str(checkpoint_path),
        "loaded_keys": loaded_keys,
        "skipped_keys": skipped_keys,
    }


def _load_v2_init_checkpoint(
    path_like: str | Path,
    *,
    model: torch.nn.Module,
    stage: str,
    device: torch.device,
    action_normalizer_stats: dict[str, Any] | None = None,
    required_data_schema: str | None = None,
) -> dict[str, int | str]:
    """只加载模型权重，用于 tiny train / finetune 热启动。"""
    checkpoint_path = _resolve_resume_checkpoint_path(path_like)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"v2 init checkpoint 不存在: {checkpoint_path}")

    print(f"[v2:{stage}] 从 init checkpoint 加载模型权重: {checkpoint_path}")
    print(f"[v2:{stage}] init checkpoint 先加载到 CPU，避免初始化阶段显存峰值过高")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        if required_data_schema and checkpoint.get("data_schema") != required_data_schema:
            raise ValueError(
                f"init checkpoint data_schema={checkpoint.get('data_schema')!r}，"
                f"当前配置要求 {required_data_schema!r}。"
            )
        checkpoint_stage = checkpoint.get("stage")
        if checkpoint_stage is not None and str(checkpoint_stage) != str(stage):
            raise ValueError(
                "v2 init checkpoint stage 不匹配: "
                f"checkpoint={checkpoint_stage!r}, current={stage!r}, path={checkpoint_path}"
            )
        if action_normalizer_stats is not None:
            require_matching_action_normalizer_metadata(
                action_normalizer_stats,
                checkpoint.get("action_normalizer"),
                context=f"init checkpoint {checkpoint_path}",
            )

    source_state = _extract_v2_model_state_dict(checkpoint, checkpoint_path)
    try:
        incompatible = model.load_state_dict(source_state, strict=False)
    except RuntimeError as exc:
        raise RuntimeError(
            "v2 init checkpoint 与当前模型结构不匹配；"
            f"请确认 tiny 配置和 checkpoint 来自同一条 v2 Stage-2 路线: {checkpoint_path}"
        ) from exc

    missing_keys = list(incompatible.missing_keys)
    unexpected_keys = list(incompatible.unexpected_keys)
    allowed_missing = (
        [key for key in missing_keys if key.startswith("latent_dit_policy.repa_head.")]
        if str(stage) == "stage2_latent_policy"
        else []
    )
    disallowed_missing = [key for key in missing_keys if key not in allowed_missing]
    if disallowed_missing or unexpected_keys:
        preview_missing = ", ".join(disallowed_missing[:8]) or "无"
        preview_unexpected = ", ".join(unexpected_keys[:8]) or "无"
        raise RuntimeError(
            "v2 init checkpoint 与当前模型结构不匹配；"
            "仅 Stage-2 热启动允许缺失 latent_dit_policy.repa_head.* 参数。"
            f" 缺失 key: {preview_missing}; 多余 key: {preview_unexpected}; path={checkpoint_path}"
        )

    loaded_keys = len(source_state)
    del checkpoint, source_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"[v2:{stage}] init checkpoint 加载完成: loaded_keys={loaded_keys}, "
        f"missing_repa_keys={len(allowed_missing)}"
    )
    return {
        "path": str(checkpoint_path),
        "loaded_keys": loaded_keys,
        "missing_repa_keys": len(allowed_missing),
    }


def _load_v2_resume_checkpoint(
    path_like: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR | None,
    scaler: GradScaler,
    stage: str,
    device: torch.device,
    ema: V2StateDictEMA | None = None,
    action_normalizer_stats: dict[str, Any] | None = None,
    action_normalizer_stats_by_dataset: dict[str, dict[str, Any]] | None = None,
    reset_global_alignment_logits: bool = False,
    required_data_schema: str | None = None,
) -> dict[str, int]:
    checkpoint_path = _resolve_resume_checkpoint_path(path_like)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"v2 resume checkpoint 不存在: {checkpoint_path}")

    print(f"[v2:{stage}] 从 checkpoint 恢复训练: {checkpoint_path}")
    checkpoint_map_location: torch.device | str = (
        "cpu" if str(stage) == "stage1_pretrain" else device
    )
    if str(stage) == "stage1_pretrain" and device.type == "cuda":
        print(
            "[v2:stage1_pretrain] resume checkpoint 先加载到 CPU，"
            "避免 Stage-2-only 权重产生临时显存峰值"
        )
    checkpoint = torch.load(checkpoint_path, map_location=checkpoint_map_location)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"v2 resume checkpoint 格式无效，缺少 model_state_dict: {checkpoint_path}")
    if required_data_schema and checkpoint.get("data_schema") != required_data_schema:
        raise ValueError(
            f"resume checkpoint data_schema={checkpoint.get('data_schema')!r}，"
            f"当前配置要求 {required_data_schema!r}。"
        )
    if checkpoint.get("checkpoint_kind") == "ema":
        raise ValueError(
            "EMA checkpoint 只包含平滑后的模型权重，不能用于 resume_checkpoint 恢复优化器状态；"
            f"请把它用于 init_checkpoint 或推理加载: {checkpoint_path}"
        )

    checkpoint_stage = checkpoint.get("stage")
    if checkpoint_stage is not None and str(checkpoint_stage) != str(stage):
        raise ValueError(
            "v2 resume checkpoint stage 不匹配: "
            f"checkpoint={checkpoint_stage!r}, current={stage!r}"
        )
    if action_normalizer_stats is not None:
        require_matching_action_normalizer_metadata(
            action_normalizer_stats,
            checkpoint.get("action_normalizer"),
            context=f"resume checkpoint {checkpoint_path}",
        )
    if action_normalizer_stats_by_dataset:
        checkpoint_normalizers = checkpoint.get("action_normalizers")
        if not isinstance(checkpoint_normalizers, dict):
            raise ValueError(
                f"resume checkpoint {checkpoint_path} 缺少逐数据集 action_normalizers metadata。"
            )
        current_names = set(action_normalizer_stats_by_dataset)
        checkpoint_names = set(checkpoint_normalizers)
        if current_names != checkpoint_names:
            raise ValueError(
                "resume checkpoint 的 action normalizer 数据集集合不匹配: "
                f"checkpoint={sorted(checkpoint_names)}, current={sorted(current_names)}"
            )
        for dataset_name, stats in action_normalizer_stats_by_dataset.items():
            require_matching_action_normalizer_metadata(
                stats,
                checkpoint_normalizers[dataset_name],
                context=f"resume checkpoint {checkpoint_path} dataset={dataset_name}",
            )

    model_state = _filter_v2_external_state_dict(checkpoint["model_state_dict"])
    model.load_state_dict(model_state, strict=True)
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    else:
        print("⚠️ checkpoint 中没有 optimizer_state_dict，将只恢复模型权重")

    global_step = int(checkpoint.get("global_step", checkpoint.get("steps", 0)) or 0)
    completed_epochs = int(checkpoint.get("epoch", 0) or 0)
    raw_micro_step = int(checkpoint.get("raw_micro_step", 0) or 0)

    scheduler_state = checkpoint.get("scheduler_state_dict")
    if scheduler is not None:
        if scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
        elif global_step > 0:
            # 旧版 v2 checkpoint 未保存 scheduler 状态；optimizer 中的 lr 会恢复，
            # 这里同步 last_epoch，避免下一次 scheduler.step() 从第 0 步重新调度。
            scheduler.last_epoch = global_step
            if hasattr(scheduler, "_step_count"):
                scheduler._step_count = global_step + 1
            if hasattr(scheduler, "_last_lr"):
                scheduler._last_lr = [float(group["lr"]) for group in optimizer.param_groups]
            print("⚠️ checkpoint 中没有 scheduler_state_dict，已按 global_step 近似恢复调度进度")

    scaler_state = checkpoint.get("scaler_state_dict")
    if scaler.is_enabled() and scaler_state:
        scaler.load_state_dict(scaler_state)

    if ema is not None:
        ema_state = checkpoint.get("ema_state_dict")
        if isinstance(ema_state, dict):
            ema.load_state_dict(ema_state, strict=True)
            ema.optimization_step = int(checkpoint.get("ema_optimization_step", global_step) or 0)
            ema.decay = float(checkpoint.get("ema_decay", ema.get_decay(ema.optimization_step)) or 0.0)
            print(
                f"[v2:{stage}] 已恢复 EMA 状态: "
                f"ema_step={ema.optimization_step}, decay={ema.decay:.6f}"
            )
        else:
            ema.set_to_model(model)
            ema.optimization_step = global_step
            ema.decay = ema.get_decay(ema.optimization_step)
            print(
                "⚠️ resume checkpoint 中没有 ema_state_dict；"
                "已从恢复后的普通模型权重初始化 EMA，并按 global_step 继续 decay 计数。"
            )

    if reset_global_alignment_logits:
        alignment = getattr(model, "global_alignment", None)
        if alignment is None or not hasattr(alignment, "reset_logit_parameters"):
            raise ValueError("已请求重置 Global Alignment logits，但当前模型没有可重置的 alignment head")
        alignment.reset_logit_parameters()
        reset_parameters = [alignment.logit_scale, alignment.logit_bias]
        for parameter in reset_parameters:
            optimizer.state.pop(parameter, None)
        if ema is not None:
            current_state = _v2_model_checkpoint_state_dict(model)
            for key in ("global_alignment.logit_scale", "global_alignment.logit_bias"):
                if key not in current_state or key not in ema.ema_state_dict:
                    raise KeyError(f"重置 Global Alignment EMA 时缺少参数: {key}")
                ema.ema_state_dict[key] = current_state[key].detach().clone()
        print(
            f"[v2:{stage}] 已按当前配置重置 Global Alignment logits: "
            f"scale={float(alignment.logit_scale.detach().exp()):.6f}, "
            f"bias={float(alignment.logit_bias.detach()):.6f}; "
            "对应 AdamW/EMA 状态已同步重置"
        )

    print(
        f"[v2:{stage}] 已恢复: epoch={completed_epochs}, "
        f"global_step={global_step}, raw_micro_step={raw_micro_step or 'unknown'}"
    )
    return {
        "global_step": global_step,
        "completed_epochs": max(0, completed_epochs),
        "raw_micro_step": max(0, raw_micro_step),
    }


def _init_v2_wandb(
    cfg: dict,
    args: argparse.Namespace,
    *,
    output_dir: Path,
    checkpoint_dir: Path,
    stage: str,
):
    if not args.use_wandb:
        return None
    if not WANDB_AVAILABLE or wandb is None:
        raise ImportError("已指定 --use_wandb，但当前环境未安装 wandb。请先安装 wandb 或取消 --use_wandb。")

    project = args.wandb_project or f"dexterous-v2-{stage}"
    run = wandb.init(
        project=project,
        name=args.wandb_run_name,
        config={
            **cfg,
            "output_dir": str(output_dir),
            "checkpoint_dir": str(checkpoint_dir),
            "dataloader_num_workers": args.dataloader_num_workers,
            "wandb_init_timeout": args.wandb_init_timeout,
        },
        dir=str(output_dir),
        settings=wandb.Settings(init_timeout=int(args.wandb_init_timeout)),
    )
    wandb.define_metric("global_step")
    for prefix in ("train", "val"):
        for name in V2_CORE_METRIC_KEYS:
            wandb.define_metric(f"{prefix}/{name}", step_metric="global_step")
    wandb.define_metric("train/lr", step_metric="global_step")
    print(f"✅ WandB已初始化: {project}/{args.wandb_run_name or run.name}")
    register_wandb_run(run, wandb)
    return run


def _numpy_from_tensor(value: torch.Tensor | np.ndarray | None) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _expand_numpy_valid_mask(mask: np.ndarray | None, target_shape: tuple[int, ...]) -> np.ndarray:
    if mask is None:
        return np.ones(target_shape, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    if mask.shape == target_shape:
        return mask
    if mask.ndim == 2 and mask.shape == target_shape[:2]:
        return np.broadcast_to(mask[..., None], target_shape).astype(np.float32)
    if mask.ndim == 3 and mask.shape[:2] == target_shape[:2]:
        if mask.shape[-1] == 1:
            return np.broadcast_to(mask, target_shape).astype(np.float32)
        if mask.shape[-1] == 2 and target_shape[-1] == ACTION_DIM:
            return np.concatenate(
                [
                    np.broadcast_to(mask[..., 0:1], (*target_shape[:2], HAND_DIM)),
                    np.broadcast_to(mask[..., 1:2], (*target_shape[:2], HAND_DIM)),
                ],
                axis=-1,
            ).astype(np.float32)
    raise ValueError(f"Cannot expand valid mask shape {mask.shape} to {target_shape}")


def _invert_stage2_action_norm_batch(
    action_norm: torch.Tensor,
    stats: dict[str, Any],
    anchor_state: torch.Tensor | np.ndarray,
    valid_mask: torch.Tensor | np.ndarray | None,
) -> np.ndarray:
    action_np = _numpy_from_tensor(action_norm)
    anchor_np = _numpy_from_tensor(anchor_state)
    mask_np = _numpy_from_tensor(valid_mask)
    if action_np is None or anchor_np is None:
        raise ValueError("action_norm and anchor_state are required for absolute action diagnostics")
    if action_np.ndim != 3 or action_np.shape[-1] != ACTION_DIM:
        raise ValueError(f"Expected action_norm shape [B,T,{ACTION_DIM}], got {action_np.shape}")
    if anchor_np.ndim == 1:
        anchor_np = np.broadcast_to(anchor_np.reshape(1, -1), (action_np.shape[0], anchor_np.shape[0]))
    if anchor_np.shape != (action_np.shape[0], ACTION_DIM):
        raise ValueError(f"Expected anchor_state shape [B,{ACTION_DIM}], got {anchor_np.shape}")

    restored = []
    for batch_idx in range(action_np.shape[0]):
        mask_i = None if mask_np is None else mask_np[batch_idx]
        restored.append(
            action_norm_to_absolute(
                action_np[batch_idx],
                stats,
                anchor_np[batch_idx],
                mask_i,
            )
        )
    return np.stack(restored, axis=0).astype(np.float32, copy=False)


def _v2_stage2_absolute_rollout_metrics(
    sampled_norm: torch.Tensor,
    target_norm: torch.Tensor,
    raw_batch: dict[str, Any] | None,
) -> dict[str, torch.Tensor]:
    if raw_batch is None:
        return {}
    stats = raw_batch.get("normalizer_stats")
    anchor_state = raw_batch.get("actor_anchor_state")
    raw_abs = raw_batch.get("action_gt_raw_abs")
    valid_mask = raw_batch.get("action_gt_valid_mask")
    if stats is None or anchor_state is None or raw_abs is None:
        return {}

    device = sampled_norm.device
    sampled_abs = _invert_stage2_action_norm_batch(sampled_norm, stats, anchor_state, valid_mask)
    target_abs = _invert_stage2_action_norm_batch(target_norm, stats, anchor_state, valid_mask)
    raw_abs_np = _numpy_from_tensor(raw_abs)
    if raw_abs_np is None:
        return {}

    horizon = min(sampled_abs.shape[1], target_abs.shape[1], raw_abs_np.shape[1])
    sampled_abs = sampled_abs[:, :horizon]
    target_abs = target_abs[:, :horizon]
    raw_abs_np = raw_abs_np[:, :horizon].astype(np.float32, copy=False)
    mask = _expand_numpy_valid_mask(_numpy_from_tensor(valid_mask), raw_abs_np.shape)[:, :horizon]

    denom = float(np.maximum(mask.sum(), 1.0))
    sample_diff = sampled_abs - raw_abs_np
    target_diff = target_abs - raw_abs_np
    wrist_idx = np.r_[96:99, HAND_DIM + 96 : HAND_DIM + 99]
    wrist_z_idx = np.asarray([98, HAND_DIM + 98], dtype=np.int64)
    wrist_mask = mask[..., wrist_idx]
    wrist_z_mask = mask[..., wrist_z_idx] > 0.5
    wrist_denom = float(np.maximum(wrist_mask.sum(), 1.0))

    def _z_stats(prefix: str, values: np.ndarray) -> dict[str, torch.Tensor]:
        z_values = values[..., wrist_z_idx][wrist_z_mask]
        if z_values.size == 0:
            z_values = np.asarray([0.0], dtype=np.float32)
        in_table_band = (z_values >= 0.95) & (z_values <= 1.05)
        return {
            f"{prefix}_wrist_z_abs_min": torch.as_tensor(
                float(z_values.min()),
                dtype=torch.float32,
                device=device,
            ),
            f"{prefix}_wrist_z_abs_max": torch.as_tensor(
                float(z_values.max()),
                dtype=torch.float32,
                device=device,
            ),
            f"{prefix}_wrist_z_abs_mean": torch.as_tensor(
                float(z_values.mean()),
                dtype=torch.float32,
                device=device,
            ),
            f"{prefix}_wrist_z_abs_frac_095_105": torch.as_tensor(
                float(in_table_band.mean()),
                dtype=torch.float32,
                device=device,
            ),
        }

    metrics = {
        "target_abs_roundtrip_mse": torch.as_tensor(
            float(((target_diff * target_diff) * mask).sum() / denom),
            dtype=torch.float32,
            device=device,
        ),
        "target_wrist_pos_abs_roundtrip_mae": torch.as_tensor(
            float((np.abs(target_diff[..., wrist_idx]) * wrist_mask).sum() / wrist_denom),
            dtype=torch.float32,
            device=device,
        ),
        "sample_abs_mse": torch.as_tensor(
            float(((sample_diff * sample_diff) * mask).sum() / denom),
            dtype=torch.float32,
            device=device,
        ),
        "sample_wrist_pos_abs_mae": torch.as_tensor(
            float((np.abs(sample_diff[..., wrist_idx]) * wrist_mask).sum() / wrist_denom),
            dtype=torch.float32,
            device=device,
        ),
    }
    metrics.update(_z_stats("target", target_abs))
    metrics.update(_z_stats("raw", raw_abs_np))
    metrics.update(_z_stats("sample", sampled_abs))
    return metrics


def _v2_stage2_rollout_metrics(
    model: torch.nn.Module,
    batch: dict[str, Any],
    *,
    num_steps: int,
    raw_batch: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    target = batch["target"]
    sampled = model.predict_action(
        batch["intent"],
        batch["actor"],
        task_ids=batch.get("task_ids"),
        num_steps=max(1, int(num_steps)),
    )
    sampled = sampled[..., : target.action.shape[-1]]
    decode_mask = expand_valid_mask(target.valid_mask, target.action.shape[-1])
    metrics = {
        "sample_decode_loss": masked_mse(sampled, target.action, decode_mask).detach(),
    }
    metrics.update(_v2_stage2_absolute_rollout_metrics(sampled, target.action, raw_batch))
    return metrics


@torch.no_grad()
def _validate_v2(
    model: torch.nn.Module,
    cfg: dict,
    *,
    stage: str,
    device: torch.device,
    loss_weights: dict,
    val_loader: DataLoader | None,
    use_synthetic: bool,
    max_batches: int,
) -> dict[str, torch.Tensor]:
    was_training = model.training
    model.eval()
    totals: dict[str, torch.Tensor] = {}
    count = 0
    max_batches = max(1, int(max_batches))
    training_cfg = dict(cfg.get("training", {}))
    use_amp, amp_dtype, _ = _v2_amp_settings(training_cfg, device)
    rollout_eval_steps = int(training_cfg.get("rollout_eval_steps", 0) or 0)

    if use_synthetic:
        iterator = range(max_batches)
        total_batches = max_batches
    else:
        if val_loader is None:
            if was_training:
                model.train()
            return {"loss": torch.zeros((), device=device)}
        iterator = val_loader
        total_batches = min(len(val_loader), max_batches)

    progress = tqdm(iterator, total=total_batches, desc="Validation", leave=True, mininterval=1.0)
    for item in progress:
        if use_synthetic:
            batch = _synthetic_v2_batch(cfg, stage=stage, device=device)
        else:
            batch = (
                _move_stage1_real_batch(item, device)
                if stage == "stage1_pretrain"
                else _move_stage2_real_batch(item, device)
            )

        with autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if stage == "stage1_pretrain":
                if bool(getattr(model, "use_action_query_stage1", False)):
                    fork_devices = [device.index] if device.type == "cuda" and device.index is not None else []
                    with torch.random.fork_rng(devices=fork_devices):
                        torch.manual_seed(int(cfg.get("seed", 42)) + 100_000 + count)
                        branch_outputs = {
                            branch: model.compute_loss_stage1(
                                branch=branch,
                                training_progress=1.0,
                                loss_weights=loss_weights,
                                **batch,
                            )
                            for branch in ("partial", "clean", "video_only")
                        }
                    schedule_cfg = dict(
                        training_cfg.get(
                            "stage1_reconstruction_mask_schedule",
                            training_cfg.get("stage1_branch_schedule", {}),
                        )
                    )
                    configured_probabilities = dict(schedule_cfg.get("probabilities", {}))
                    branch_weights = {
                        "partial": float(configured_probabilities.get("partial", 0.80)),
                        "clean": float(configured_probabilities.get("clean", 0.10)),
                        "video_only": float(configured_probabilities.get("video_only", 0.10)),
                    }
                    out = {}
                    all_keys = set().union(*(branch_out.keys() for branch_out in branch_outputs.values()))
                    clean_only_prefixes = (
                        "global_",
                        "video_to_action_",
                        "action_to_video_",
                        "vam_",
                    )
                    branch_metric_owner = {
                        "clean_action_rec_loss": "clean",
                        "partial_action_rec_loss": "partial",
                        "video_only_action_rec_loss": "video_only",
                    }
                    for key in all_keys:
                        if key in branch_metric_owner:
                            out[key] = branch_outputs[branch_metric_owner[key]][key]
                        elif key.startswith(clean_only_prefixes):
                            out[key] = branch_outputs["clean"][key]
                        elif key == "branch_clean":
                            out[key] = branch_outputs["clean"][key] * 0 + branch_weights["clean"]
                        elif key == "branch_partial":
                            out[key] = branch_outputs["partial"][key] * 0 + branch_weights["partial"]
                        elif key == "branch_video_only":
                            out[key] = branch_outputs["video_only"][key] * 0 + branch_weights["video_only"]
                        else:
                            out[key] = sum(
                                branch_weights[name] * branch_outputs[name][key]
                                for name in branch_weights
                            )
                else:
                    out = model.compute_loss_stage1(loss_weights=loss_weights, **batch)
            else:
                out = model.compute_loss_stage2(
                    loss_weights=loss_weights,
                    t_sampling=str(training_cfg.get("t_sampling", "uniform")),
                    t_logit_mean=float(training_cfg.get("t_logit_mean", 0.0)),
                    t_logit_std=float(training_cfg.get("t_logit_std", 1.0)),
                    **batch,
                )
                if rollout_eval_steps > 0:
                    out = {
                        **out,
                        **_v2_stage2_rollout_metrics(
                            model,
                            batch,
                            num_steps=rollout_eval_steps,
                            raw_batch=None if use_synthetic else item,
                        ),
                    }

        for key, value in out.items():
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                totals[key] = totals.get(key, value.detach().new_zeros(())) + value.detach().float()
        count += 1
        progress.set_postfix({"loss": f"{_scalar(out['loss']):.4f}"})
        del batch, out
        if count >= max_batches:
            break

    if was_training:
        model.train()
    if count == 0:
        return {"loss": torch.zeros((), device=device)}
    return {key: value / count for key, value in totals.items()}


def _run_v2_synthetic_training(cfg: dict, args: argparse.Namespace) -> None:
    validate_experiment_config(cfg)
    stage = cfg["experiment"]["stage"]
    if stage not in {"stage1_pretrain", "stage2_latent_policy"}:
        raise ValueError(f"v2_latent_action does not support stage {stage!r}")

    data_cfg = dict(cfg.get("data", {}))
    training_cfg = dict(cfg.get("training", {}))
    stage2_cfg = dict(training_cfg.get("stage2", {}))
    resume_path = _resolve_v2_resume_checkpoint_setting(cfg, args)
    init_checkpoint_path = (
        _resolve_v2_init_checkpoint_setting(cfg)
        if stage == "stage2_latent_policy"
        else None
    )
    if resume_path and init_checkpoint_path:
        print(
            "⚠️ 同时指定了 resume_checkpoint 和 init_checkpoint；"
            "将优先按 resume_checkpoint 恢复完整训练状态。"
        )
    use_synthetic = bool(dict(data_cfg.get("synthetic", {})).get("enabled", False))
    configured_action_normalizer_stats = None
    statistics_path = data_cfg.get("statistics_path")
    if statistics_path:
        statistics_file = Path(statistics_path).expanduser()
        native_stage1_autofit = (
            stage == "stage1_pretrain"
            and str(data_cfg.get("dataset_variant", "")) in {
                "dexjoco_native44_action_blocks",
                "universal_raw52_action_blocks",
            }
            and bool(data_cfg.get("auto_fit_native_normalizer", True))
            and not statistics_file.exists()
        )
        if not native_stage1_autofit:
            configured_action_normalizer_stats = load_action_normalizer_stats(statistics_path)
            require_action_normalizer_stats(
                configured_action_normalizer_stats,
                representation=resolve_action_normalizer_representation(data_cfg),
                stats_path=statistics_path,
            )
    elif stage == "stage2_latent_policy" and not (args.dry_run or use_synthetic):
        raise ValueError(
            "v2 Stage-2 必须显式设置 data.statistics_path，"
            "否则无法校验 Stage-1 checkpoint / latent cache 与当前 action normalizer 是否一致。"
        )

    real_loader = None
    val_loader = None
    validation_enabled = bool(training_cfg.get("validation_enabled", True)) and float(
        data_cfg.get("val_ratio", 0.1)
    ) > 0.0
    prewarmed_real_iterator = None
    train_normalizer_stats = None
    train_normalizer_stats_by_dataset = None
    train_state_normalizer_stats = None
    if not args.dry_run and not use_synthetic and stage == "stage1_pretrain":
        # Fork workers before CUDA/model/W&B initialization. This preserves the
        # already-built multi-task index through copy-on-write without forking a
        # process that owns CUDA state or background W&B threads.
        real_loader = _build_v2_stage1_real_loader(cfg, args, split="train", shuffle=True)
        train_normalizer_stats = getattr(real_loader.dataset, "preprocess_stats", None)
        train_normalizer_stats_by_dataset = getattr(
            real_loader.dataset, "preprocess_stats_by_dataset", None
        )
        train_context = _resolve_dataloader_multiprocessing_context(
            data_cfg,
            int(real_loader.num_workers),
            split="train",
        )
        prewarm_before_accelerator = bool(
            data_cfg.get("prewarm_workers_before_accelerator", train_context == "fork")
        )
        if train_context == "fork" and prewarm_before_accelerator:
            print(
                "[v2:stage1:train] 在 CUDA/模型/W&B 初始化前启动并预热 fork workers...",
                flush=True,
            )
            prewarmed_real_iterator = iter(real_loader)

        # Build validation metadata while the training workers fill their
        # prefetch queues. Validation itself uses its split-specific context.
        if validation_enabled:
            try:
                val_loader = _build_v2_stage1_real_loader(
                    cfg,
                    args,
                    split="val",
                    shuffle=False,
                )
            except RuntimeError as exc:
                print(f"⚠️ 跳过验证集构建: {exc}")

    device_name = str(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")).lower()
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "配置要求 device: cuda，但当前 PyTorch 无法使用 CUDA。"
            "请先检查服务器 NVIDIA driver / CUDA / PyTorch 版本是否匹配；"
            "如只想 CPU 调试，请在配置中显式设置 device: cpu。"
        )
    device = torch.device(device_name)
    torch.manual_seed(int(cfg.get("seed", 42)))

    model = build_model_from_config(cfg)
    if stage == "stage1_pretrain":
        model.setup_stage1_training()
        stage1_runtime_cfg = dict(training_cfg.get("stage1", {}))
        offload_stage2_modules = bool(
            stage1_runtime_cfg.get("offload_stage2_modules", True)
        )
        if offload_stage2_modules and hasattr(model, "move_stage1_to_device"):
            model.move_stage1_to_device(device, offload_device="cpu")
            offloaded_modules = model._stage1_stage2_only_modules()
            offloaded_params = sum(
                parameter.numel()
                for module in offloaded_modules
                for parameter in module.parameters()
            )
            print(
                "[v2:stage1_pretrain] Stage-2-only modules kept on CPU: "
                f"modules={len(offloaded_modules)}, params={offloaded_params:,} "
                f"({offloaded_params * 4 / 1024**2:.1f} MiB fp32)"
            )
        else:
            model.to(device)
        alignment = getattr(model, "global_alignment", None)
        if alignment is not None:
            print(
                "[v2:stage1_pretrain] Global Alignment: "
                f"num_negatives={alignment.num_negatives or 'all'}, "
                f"logit_scale_init={alignment.logit_scale_init:.6f}, "
                f"logit_bias_init={alignment.logit_bias_init:.6f}, "
                f"ignore_same_task_negatives={alignment.ignore_same_task_negatives}"
            )
    else:
        model.to(device)
        stage1_checkpoint_path = _resolve_v2_stage1_checkpoint_path(cfg, args)
        if resume_path:
            if stage1_checkpoint_path:
                print(
                    "[v2:stage2_latent_policy] 已指定 resume checkpoint，"
                    "跳过 Stage-1 初始化权重加载"
                )
            if init_checkpoint_path:
                print(
                    "[v2:stage2_latent_policy] 已指定 resume checkpoint，"
                    "跳过 init checkpoint 权重加载"
                )
        elif init_checkpoint_path:
            if stage1_checkpoint_path:
                print(
                    "[v2:stage2_latent_policy] 已指定 init checkpoint，"
                    "跳过 Stage-1 初始化权重加载"
                )
            _load_v2_init_checkpoint(
                init_checkpoint_path,
                model=model,
                stage=stage,
                device=device,
                action_normalizer_stats=configured_action_normalizer_stats,
                required_data_schema=dict(cfg.get("data", {})).get("required_data_schema"),
            )
        elif stage1_checkpoint_path:
            resolved_stage1_path = _resolve_resume_checkpoint_path(stage1_checkpoint_path)
            if (args.dry_run or use_synthetic) and not resolved_stage1_path.is_file():
                print(
                    "⚠️ v2 Stage-2 dry-run/synthetic 未找到 Stage-1 checkpoint，"
                    f"已跳过加载: {resolved_stage1_path}"
                )
            else:
                _load_v2_stage1_checkpoint(
                    stage1_checkpoint_path,
                    model=model,
                    device=device,
                    action_normalizer_stats=configured_action_normalizer_stats,
                    allow_missing_action_normalizer_metadata=args.trust_legacy_stage1_checkpoint_normalizer,
                    required_data_schema=dict(cfg.get("data", {})).get("required_data_schema"),
                )
        elif args.dry_run or use_synthetic:
            print(
                "⚠️ v2 Stage-2 未指定 Stage-1 checkpoint；"
                "当前仅进行 dry-run/synthetic smoke，不加载共享模块预训练权重"
            )
        else:
            raise ValueError(
                "v2 Stage-2 需要先从 Stage-1 checkpoint 初始化共享编码器/decoder。"
                "请设置 training.stage2.stage1_checkpoint，或使用 --stage1_checkpoint；"
                "如果是恢复 Stage-2 训练，请设置 training.resume_checkpoint 或 --resume。"
            )
        target_stage1_checkpoint = dict(stage2_cfg).get("target_stage1_checkpoint")
        if target_stage1_checkpoint and not (args.dry_run or use_synthetic):
            _load_v2_stage1_checkpoint(
                target_stage1_checkpoint,
                model=model,
                device=device,
                action_normalizer_stats=configured_action_normalizer_stats,
                allow_missing_action_normalizer_metadata=args.trust_legacy_stage1_checkpoint_normalizer,
                required_data_schema=dict(cfg.get("data", {})).get("required_data_schema"),
                target_only=True,
            )
        model.setup_stage2_training(
            freeze_stage1=bool(stage2_cfg.get("freeze_stage1", True)),
            train_decoder_last_layers=bool(stage2_cfg.get("train_decoder_last_layers", False)),
            decoder_train_last_n_layers=int(stage2_cfg.get("decoder_train_last_n_layers", 1)),
        )

    if args.dry_run:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"✅ dry-run ok: built {model.__class__.__name__} ({trainable:,}/{total:,} trainable params)")
        return

    steps = int(training_cfg.get("max_steps", 5))
    lr = float(training_cfg.get("base_lr", 1e-4))
    weight_decay = float(training_cfg.get("weight_decay", 0.0))
    loss_weights = dict(training_cfg.get("loss_weights", {}))
    output_dir = Path(args.output_dir or Path("outputs") / "v2_latent_action" / stage)
    checkpoint_dir = Path(args.checkpoint_dir or output_dir)
    output_dir, checkpoint_dir = _apply_run_subdir(
        cfg,
        args,
        stage=stage,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"[v2:{stage}] output_dir={output_dir}")
    print(f"[v2:{stage}] checkpoint_dir={checkpoint_dir}")
    wandb_run = _init_v2_wandb(cfg, args, output_dir=output_dir, checkpoint_dir=checkpoint_dir, stage=stage)
    step_profiler = V2StepProfiler(cfg, wandb_run=wandb_run)
    if step_profiler.enabled:
        print(
            f"[v2:{stage}] step_profiler=on "
            f"(freq={step_profiler.profile_freq}, warmup={step_profiler.warmup_steps}, "
            f"sync_cuda={step_profiler.sync_cuda})"
        )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=weight_decay,
    )
    use_amp, amp_dtype, amp_dtype_str = _v2_amp_settings(training_cfg, device)
    scaler_enabled = use_amp and amp_dtype == torch.float16
    scaler = GradScaler("cuda", enabled=scaler_enabled)
    print(
        f"[v2:{stage}] AMP: {'on' if use_amp else 'off'}"
        f"{f' ({amp_dtype_str})' if use_amp else ''}, "
        f"GradScaler: {'on' if scaler_enabled else 'off'}"
    )
    if not use_synthetic:
        if stage == "stage1_pretrain":
            if real_loader is None:
                real_loader = _build_v2_stage1_real_loader(cfg, args, split="train", shuffle=True)
                train_normalizer_stats = getattr(real_loader.dataset, "preprocess_stats", None)
                train_normalizer_stats_by_dataset = getattr(
                    real_loader.dataset, "preprocess_stats_by_dataset", None
                )
                if validation_enabled:
                    try:
                        val_loader = _build_v2_stage1_real_loader(
                            cfg,
                            args,
                            split="val",
                            shuffle=False,
                        )
                    except RuntimeError as exc:
                        print(f"⚠️ 跳过验证集构建: {exc}")
        else:
            real_loader = _build_v2_stage2_real_loader(cfg, args, split="train", shuffle=True)
            train_normalizer_stats = getattr(real_loader.dataset, "preprocess_stats", None)
            train_state_normalizer_stats = getattr(real_loader.dataset, "state_preprocess_stats", None)
            if validation_enabled:
                try:
                    val_loader = _build_v2_stage2_real_loader(
                        cfg,
                        args,
                        split="val",
                        shuffle=False,
                        preprocess_stats=train_normalizer_stats,
                        state_preprocess_stats=train_state_normalizer_stats,
                    )
                except RuntimeError as exc:
                    print(f"⚠️ 跳过 Stage-2 验证集构建: {exc}")

    configured_epochs = training_cfg.get("epochs")
    epochs = int(configured_epochs) if configured_epochs is not None else None
    grad_accum_steps = max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))
    grad_clip = float(training_cfg.get("grad_clip", 0.0))
    if use_synthetic or real_loader is None:
        total_epochs = max(1, epochs or 1)
        optimizer_steps_per_epoch = max(1, math.ceil(steps / total_epochs))
        planned_steps = steps
    else:
        optimizer_steps_per_epoch = max(1, (len(real_loader) + grad_accum_steps - 1) // grad_accum_steps)
        if epochs is None:
            # 未配置 epochs 时，max_steps 是唯一训练终止条件。这里推导出的 epoch
            # 数量仅用于进度显示；scheduler 仍严格覆盖完整的 max_steps。
            total_epochs = max(1, math.ceil(steps / optimizer_steps_per_epoch))
            planned_steps = steps
        else:
            total_epochs = max(1, epochs)
            planned_steps = min(steps, total_epochs * optimizer_steps_per_epoch)
    if grad_accum_steps > 1:
        batch_unit = (
            "padding_budget_units"
            if bool(dict(data_cfg.get("sequence_packing", {})).get("enabled", False))
            else "samples"
        )
        print(
            f"[v2:{stage}] gradient accumulation: {grad_accum_steps} micro-batches/update, "
            f"configured effective {batch_unit}="
            f"{int(training_cfg.get('batch_size', 1)) * grad_accum_steps}"
        )
    if grad_clip > 0:
        print(f"[v2:{stage}] grad_clip={grad_clip}")
    scheduler = _build_v2_lr_scheduler(
        optimizer,
        training_cfg=training_cfg,
        total_steps=planned_steps,
        base_lr=lr,
        steps_per_epoch=optimizer_steps_per_epoch,
    )
    warmup_steps = _resolve_v2_warmup_steps(
        training_cfg,
        steps_per_epoch=optimizer_steps_per_epoch,
    )
    lr_schedule = str(training_cfg.get("lr_schedule", "constant")).lower()
    default_initial_lr = lr / warmup_steps if warmup_steps > 0 else 0.0
    initial_lr = float(training_cfg.get("initial_lr", default_initial_lr))
    if scheduler is None:
        print(f"[v2:{stage}] lr_schedule=constant, base_lr={lr:.2e}")
    elif lr_schedule == "cosine":
        min_lr = float(training_cfg.get("min_lr", 0.0))
        print(
            f"[v2:{stage}] lr_schedule=warmup({warmup_steps} steps) + cosine, "
            f"initial_lr={initial_lr:.2e}, base_lr={lr:.2e}, "
            f"min_lr={min_lr:.2e}, planned_steps={planned_steps}"
        )
    else:
        print(
            f"[v2:{stage}] lr_schedule=warmup({warmup_steps} steps) + constant, "
            f"initial_lr={initial_lr:.2e}, base_lr={lr:.2e}"
        )
    model.train()
    stage1_branch_scheduler = Stage1ReconstructionMaskScheduler(cfg) if stage == "stage1_pretrain" else None
    ema_enabled, ema_every_steps, ema_every_epochs, ema_schedule_unit, ema_cfg = _resolve_v2_ema_checkpoint_schedule(
        training_cfg
    )
    ema = V2StateDictEMA(model, config=ema_cfg) if ema_enabled else None
    if ema is not None:
        ema_elements = sum(value.numel() for value in ema.state_dict().values())
        print(
            f"[v2:{stage}] EMA: on "
            f"(scope={'trainable_only' if ema.trainable_only else 'full_model'}, "
            f"tensors={len(ema.state_dict())}, elements={ema_elements:,}, "
            f"fp32_equivalent={ema_elements * 4 / 1024**2:.1f} MiB, "
            f"power={ema.power}, max_value={ema.max_value}, "
            f"update_after_step={ema.update_after_step})"
        )
    else:
        print(f"[v2:{stage}] EMA: off")
    global_step = 0
    completed_epochs = 0
    raw_micro_step = 0
    if resume_path:
        global_alignment_cfg = dict(dict(cfg.get("model", {})).get("global_alignment", {}))
        resume_state = _load_v2_resume_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            ema=ema,
            stage=stage,
            device=device,
            action_normalizer_stats=configured_action_normalizer_stats,
            action_normalizer_stats_by_dataset=train_normalizer_stats_by_dataset,
            required_data_schema=dict(cfg.get("data", {})).get("required_data_schema"),
            reset_global_alignment_logits=(
                stage == "stage1_pretrain"
                and bool(global_alignment_cfg.get("reset_logit_parameters_on_resume", False))
            ),
        )
        global_step = int(resume_state["global_step"])
        completed_epochs = int(resume_state["completed_epochs"])
        raw_micro_step = int(resume_state["raw_micro_step"] or global_step * grad_accum_steps)
        epochs = max(0, total_epochs - completed_epochs) if configured_epochs is not None else None
        if global_step >= steps:
            print(
                f"⚠️ resume checkpoint 的 global_step={global_step} 已达到 max_steps={steps}，"
                "训练循环将直接进入最终验证/保存。"
            )

    save_every_steps, save_every_epochs, save_schedule_unit = _resolve_v2_checkpoint_schedule(training_cfg)
    if save_every_steps > 0:
        print(f"[v2:{stage}] checkpoint: 每 {save_every_steps} 个 optimizer step 保存一次")
    elif save_every_epochs > 0:
        print(f"[v2:{stage}] checkpoint: 每 {save_every_epochs} 个完整 epoch 保存一次")
    elif save_schedule_unit == "final":
        print(f"[v2:{stage}] checkpoint: 仅保存 final_checkpoint.pth")
    if ema is not None:
        if ema_every_steps > 0:
            print(f"[v2:{stage}] EMA checkpoint: 每 {ema_every_steps} 个 optimizer step 保存一次")
        elif ema_every_epochs > 0:
            print(f"[v2:{stage}] EMA checkpoint: 每 {ema_every_epochs} 个完整 epoch 保存一次")
        elif ema_schedule_unit == "final":
            print(f"[v2:{stage}] EMA checkpoint: 仅保存 ema_final_checkpoint.pth")
    val_every_steps, val_every_epochs, val_schedule_unit = _resolve_v2_validation_schedule(training_cfg)
    if not validation_enabled:
        val_every_steps = 0
        val_every_epochs = 0
        val_schedule_unit = "disabled"
        print(f"[v2:{stage}] validation: disabled")
    elif val_every_steps > 0:
        print(f"[v2:{stage}] validation: 每 {val_every_steps} 个 optimizer step 验证一次")
    elif val_every_epochs > 0:
        print(f"[v2:{stage}] validation: 每 {val_every_epochs} 个完整 epoch 验证一次")
    elif val_schedule_unit == "final":
        print(f"[v2:{stage}] validation: 仅在训练结束时验证")
    val_max_batches = int(training_cfg.get("val_max_batches", 1))
    slow_data_wait_warning_seconds = max(
        0.0,
        float(training_cfg.get("slow_data_wait_warning_seconds", 2.0)),
    )
    cuda_empty_cache_every_raw_steps = max(0, int(training_cfg.get("cuda_empty_cache_every_raw_steps", 0)))
    cuda_empty_cache_reserved_fraction = float(training_cfg.get("cuda_empty_cache_reserved_fraction", 0.0))
    cuda_empty_cache_reserved_fraction = min(max(cuda_empty_cache_reserved_fraction, 0.0), 1.0)
    progress_leave = bool(training_cfg.get("progress_leave", True))
    if device.type == "cuda" and (cuda_empty_cache_every_raw_steps > 0 or cuda_empty_cache_reserved_fraction > 0):
        print(
            f"[v2:{stage}] CUDA cache guard: every_raw_steps={cuda_empty_cache_every_raw_steps}, "
            f"reserved_fraction={cuda_empty_cache_reserved_fraction:.2f}"
        )
    while global_step < steps and (use_synthetic or epochs is None or epochs > 0):
        if use_synthetic:
            batches_this_epoch = (steps - global_step) * grad_accum_steps
            iterator = range(batches_this_epoch)
        else:
            assert real_loader is not None
            batch_sampler = getattr(real_loader, "batch_sampler", None)
            if hasattr(batch_sampler, "set_epoch"):
                batch_sampler.set_epoch(completed_epochs)
            if prewarmed_real_iterator is not None and completed_epochs == 0:
                iterator = prewarmed_real_iterator
                prewarmed_real_iterator = None
            else:
                prewarmed_real_iterator = None
                iterator = real_loader
            batches_this_epoch = len(real_loader)

        epoch_finished = True
        visible_batches = min(batches_this_epoch, (steps - global_step) * grad_accum_steps)
        if use_synthetic:
            desc = f"v2 {stage}"
        else:
            desc = f"Epoch {completed_epochs + 1}/{total_epochs}"
        progress = tqdm(iterator, total=visible_batches, desc=desc, leave=progress_leave, mininterval=1.0)
        optimizer.zero_grad(set_to_none=True)
        acc_count = 0
        acc_metric_sums: dict[str, torch.Tensor | float] = {}
        acc_metric_counts: dict[str, int] = {}
        acc_metric_keys = [
            *V2_CORE_METRIC_KEYS,
            "batch_samples",
            "host_batch_mb",
            "vision_frame_utilization",
            "action_frame_utilization",
            "batch_max_video_frames",
            "batch_max_action_frames",
            "batch_padded_video_frames",
            "batch_padded_action_frames",
            "batch_video_length_ratio",
            "batch_action_length_ratio",
        ]
        data_wait_start = time.perf_counter()
        for batch_idx, item in enumerate(progress, start=1):
            iter_start_time = data_wait_start
            data_wait_seconds = time.perf_counter() - data_wait_start
            if (
                slow_data_wait_warning_seconds > 0
                and data_wait_seconds >= slow_data_wait_warning_seconds
            ):
                slow_sources = sorted(
                    {
                        str(name)
                        for name in item.get("dataset_names", [])
                        if name not in (None, "")
                    }
                )
                slow_tasks = [
                    str(task_id)
                    for task_id in item.get("task_ids", [])
                    if task_id not in (None, "")
                ]
                episode_indices = item.get("episode_index")
                if isinstance(episode_indices, torch.Tensor):
                    slow_episodes = episode_indices.detach().cpu().tolist()
                else:
                    slow_episodes = []
                _progress_write(
                    f"⚠️ [v2:{stage}] slow data wait={data_wait_seconds:.2f}s "
                    f"sources={slow_sources or ['<unknown>']} "
                    f"tasks={slow_tasks[:8]} episodes={slow_episodes[:8]}"
                )
            current_raw_micro_step = raw_micro_step
            raw_micro_step += 1
            profile_this_step = step_profiler.should_profile(raw_micro_step)
            if profile_this_step:
                step_profiler.start_step(
                    data_wait_seconds=data_wait_seconds,
                    iter_start_time=iter_start_time,
                )

            if use_synthetic:
                batch = _synthetic_v2_batch(cfg, stage=stage, device=device)
                batch_runtime_metrics = {}
            else:
                if "sample_count" in item:
                    metric_source_keys = {
                        "batch_samples": "sample_count",
                        "host_batch_mb": "host_batch_mb",
                        "vision_frame_utilization": "vision_frame_utilization",
                        "action_frame_utilization": "action_frame_utilization",
                        "batch_max_video_frames": "batch_max_video_frames",
                        "batch_max_action_frames": "batch_max_action_frames",
                        "batch_padded_video_frames": "batch_padded_video_frames",
                        "batch_padded_action_frames": "batch_padded_action_frames",
                        "batch_video_length_ratio": "batch_video_length_ratio",
                        "batch_action_length_ratio": "batch_action_length_ratio",
                    }
                    batch_runtime_metrics = {
                        metric_key: item[source_key].float()
                        for metric_key, source_key in metric_source_keys.items()
                        if source_key in item
                    }
                else:
                    batch_runtime_metrics = {}
                batch = (
                    _move_stage1_real_batch(item, device)
                    if stage == "stage1_pretrain"
                    else _move_stage2_real_batch(item, device)
                )
            if profile_this_step:
                step_profiler.mark("h2d_ms")

            stage1_branch = None
            with autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if stage == "stage1_pretrain":
                    if bool(getattr(model, "use_action_query_stage1", False)):
                        assert stage1_branch_scheduler is not None
                        stage1_branch = stage1_branch_scheduler.branch(current_raw_micro_step)
                        planned_micro_steps = max(1, int(steps) * grad_accum_steps)
                        out = model.compute_loss_stage1(
                            branch=stage1_branch,
                            training_progress=min(1.0, current_raw_micro_step / planned_micro_steps),
                            loss_weights=loss_weights,
                            **batch,
                        )
                    else:
                        out = model.compute_loss_stage1(loss_weights=loss_weights, **batch)
                else:
                    out = model.compute_loss_stage2(
                        loss_weights=loss_weights,
                        t_sampling=str(training_cfg.get("t_sampling", "uniform")),
                        t_logit_mean=float(training_cfg.get("t_logit_mean", 0.0)),
                        t_logit_std=float(training_cfg.get("t_logit_std", 1.0)),
                        **batch,
                    )
                raw_loss = out["loss"]
                loss = raw_loss / grad_accum_steps
                out.update(batch_runtime_metrics)
            if profile_this_step:
                step_profiler.mark("forward_ms")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if profile_this_step:
                step_profiler.mark("backward_ms")

            acc_count += 1
            conditional_metric_owner = {
                "clean_action_rec_loss": "clean",
                "partial_action_rec_loss": "partial",
                "video_only_action_rec_loss": "video_only",
            }
            for key in acc_metric_keys:
                if key in out:
                    owner = conditional_metric_owner.get(key)
                    if owner is not None and stage1_branch is not None and stage1_branch != owner:
                        continue
                    _accumulate_metric(acc_metric_sums, key, out[key])
                    acc_metric_counts[key] = acc_metric_counts.get(key, 0) + 1

            should_step = acc_count >= grad_accum_steps or batch_idx >= batches_this_epoch
            did_step = False
            if should_step:
                if grad_clip > 0:
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                if ema is not None:
                    ema.step(model)
                global_step += 1
                did_step = True
                current_lr = float(optimizer.param_groups[0]["lr"])
                train_payload: dict[str, float | int] = {"global_step": int(global_step), "train/lr": current_lr}
                if ema is not None:
                    train_payload["train/ema_decay"] = float(ema.decay)
                    train_payload["train/ema_optimization_step"] = int(ema.optimization_step)
                for key, value in acc_metric_sums.items():
                    train_payload[f"train/{key}"] = _mean_metric(
                        value,
                        acc_metric_counts.get(key, acc_count),
                    )
                if stage == "stage1_pretrain" and bool(getattr(model, "use_action_query_stage1", False)):
                    _warn_stage1_alignment_health(
                        train_payload,
                        cfg,
                        global_step=global_step,
                    )
                if wandb_run is not None and wandb is not None:
                    wandb.log(train_payload)
                progress.set_postfix(
                    {
                        "loss": f"{float(train_payload.get('train/loss', 0.0)):.4f}",
                        "lr": f"{current_lr:.2e}",
                        "step": f"{global_step}/{steps}",
                    }
                )
                acc_count = 0
                acc_metric_sums = {}
                acc_metric_counts = {}
            else:
                progress.set_postfix(
                    {
                        "acc": f"{acc_count}/{grad_accum_steps}",
                        "step": f"{global_step}/{steps}",
                    }
                )
            if profile_this_step:
                step_profiler.mark("optim_ms")

            if did_step and val_every_steps > 0 and global_step % val_every_steps == 0:
                val_out = _validate_v2(
                    model,
                    cfg,
                    stage=stage,
                    device=device,
                    loss_weights=loss_weights,
                    val_loader=val_loader,
                    use_synthetic=use_synthetic,
                    max_batches=val_max_batches,
                )
                val_payload = _v2_metric_payload(val_out, prefix="val", global_step=global_step)
                if wandb_run is not None and wandb is not None:
                    wandb.log(val_payload)
                _progress_write(f"[v2:{stage}] val step={global_step} loss={_scalar(val_out['loss']):.6f}")
                model.train()
            if did_step and save_every_steps > 0 and global_step % save_every_steps == 0:
                step_ckpt_path = checkpoint_dir / f"checkpoint_step_{global_step}.pth"
                _save_v2_checkpoint(
                    step_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    cfg=cfg,
                    stage=stage,
                    global_step=global_step,
                    epoch=completed_epochs,
                    raw_micro_step=raw_micro_step,
                    output_dir=output_dir,
                    checkpoint_dir=checkpoint_dir,
                    action_normalizer_stats=train_normalizer_stats,
                    action_normalizer_stats_by_dataset=train_normalizer_stats_by_dataset,
                    state_normalizer_stats=train_state_normalizer_stats,
                    ema=ema,
                )
            if did_step and ema is not None and ema_every_steps > 0 and global_step % ema_every_steps == 0:
                ema_step_ckpt_path = checkpoint_dir / f"ema_checkpoint_step_{global_step}.pth"
                _save_v2_ema_checkpoint(
                    ema_step_ckpt_path,
                    model=model,
                    ema=ema,
                    cfg=cfg,
                    stage=stage,
                    global_step=global_step,
                    epoch=completed_epochs,
                    raw_micro_step=raw_micro_step,
                    output_dir=output_dir,
                    checkpoint_dir=checkpoint_dir,
                    action_normalizer_stats=train_normalizer_stats,
                    action_normalizer_stats_by_dataset=train_normalizer_stats_by_dataset,
                    state_normalizer_stats=train_state_normalizer_stats,
                )
            if profile_this_step:
                step_profiler.mark("callback_ms")
                step_profiler.finish(
                    raw_step=raw_micro_step,
                    optimizer_step=global_step,
                    epoch=completed_epochs,
                    pbar=progress,
                )

            del batch, out, raw_loss, loss
            if device.type == "cuda":
                empty_due_to_steps = (
                    cuda_empty_cache_every_raw_steps > 0
                    and raw_micro_step % cuda_empty_cache_every_raw_steps == 0
                )
                empty_due_to_reserved = False
                if cuda_empty_cache_reserved_fraction > 0:
                    total_mem = torch.cuda.get_device_properties(device).total_memory
                    reserved_fraction = torch.cuda.memory_reserved(device) / max(total_mem, 1)
                    empty_due_to_reserved = reserved_fraction >= cuda_empty_cache_reserved_fraction
                if empty_due_to_steps or empty_due_to_reserved:
                    torch.cuda.empty_cache()
            data_wait_start = time.perf_counter()
            if global_step >= steps:
                epoch_finished = batch_idx >= batches_this_epoch
                break

        if use_synthetic:
            break
        if epoch_finished:
            completed_epochs += 1
            if save_every_epochs > 0 and completed_epochs % save_every_epochs == 0:
                epoch_ckpt_path = checkpoint_dir / f"checkpoint_epoch_{completed_epochs}.pth"
                _save_v2_checkpoint(
                    epoch_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    cfg=cfg,
                    stage=stage,
                    global_step=global_step,
                    epoch=completed_epochs,
                    raw_micro_step=raw_micro_step,
                    output_dir=output_dir,
                    checkpoint_dir=checkpoint_dir,
                    action_normalizer_stats=train_normalizer_stats,
                    action_normalizer_stats_by_dataset=train_normalizer_stats_by_dataset,
                    state_normalizer_stats=train_state_normalizer_stats,
                    ema=ema,
                )
            if ema is not None and ema_every_epochs > 0 and completed_epochs % ema_every_epochs == 0:
                ema_epoch_ckpt_path = checkpoint_dir / f"ema_checkpoint_epoch_{completed_epochs}.pth"
                _save_v2_ema_checkpoint(
                    ema_epoch_ckpt_path,
                    model=model,
                    ema=ema,
                    cfg=cfg,
                    stage=stage,
                    global_step=global_step,
                    epoch=completed_epochs,
                    raw_micro_step=raw_micro_step,
                    output_dir=output_dir,
                    checkpoint_dir=checkpoint_dir,
                    action_normalizer_stats=train_normalizer_stats,
                    action_normalizer_stats_by_dataset=train_normalizer_stats_by_dataset,
                    state_normalizer_stats=train_state_normalizer_stats,
                )
            if val_every_epochs > 0 and completed_epochs % val_every_epochs == 0:
                val_out = _validate_v2(
                    model,
                    cfg,
                    stage=stage,
                    device=device,
                    loss_weights=loss_weights,
                    val_loader=val_loader,
                    use_synthetic=use_synthetic,
                    max_batches=val_max_batches,
                )
                val_payload = _v2_metric_payload(val_out, prefix="val", global_step=global_step)
                val_payload["epoch"] = int(completed_epochs)
                if wandb_run is not None and wandb is not None:
                    wandb.log(val_payload)
                _progress_write(
                    f"[v2:{stage}] val epoch={completed_epochs} step={global_step} "
                    f"loss={_scalar(val_out['loss']):.6f}"
                )
                model.train()
        # `epochs=None` means that max_steps is the sole stopping condition.
        # Only decrement/check an explicitly configured epoch budget.
        if epochs is not None:
            epochs -= 1
            if epochs <= 0:
                break
        if not epoch_finished:
            break

    if validation_enabled:
        val_out = _validate_v2(
            model,
            cfg,
            stage=stage,
            device=device,
            loss_weights=loss_weights,
            val_loader=val_loader,
            use_synthetic=use_synthetic,
            max_batches=val_max_batches,
        )
        val_payload = _v2_metric_payload(val_out, prefix="val", global_step=global_step)
        if wandb_run is not None and wandb is not None:
            wandb.log(val_payload)
        print(f"[v2:{stage}] final val loss={_scalar(val_out['loss']):.6f}")

    ckpt_path = checkpoint_dir / "final_checkpoint.pth"
    _save_v2_checkpoint(
        ckpt_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        cfg=cfg,
        stage=stage,
        global_step=global_step,
        epoch=completed_epochs if not use_synthetic else None,
        raw_micro_step=raw_micro_step,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        action_normalizer_stats=train_normalizer_stats,
        action_normalizer_stats_by_dataset=train_normalizer_stats_by_dataset,
        state_normalizer_stats=train_state_normalizer_stats,
        ema=ema,
    )
    if ema is not None:
        ema_ckpt_path = checkpoint_dir / "ema_final_checkpoint.pth"
        _save_v2_ema_checkpoint(
            ema_ckpt_path,
            model=model,
            ema=ema,
            cfg=cfg,
            stage=stage,
            global_step=global_step,
            epoch=completed_epochs if not use_synthetic else None,
            raw_micro_step=raw_micro_step,
            output_dir=output_dir,
            checkpoint_dir=checkpoint_dir,
            action_normalizer_stats=train_normalizer_stats,
            action_normalizer_stats_by_dataset=train_normalizer_stats_by_dataset,
            state_normalizer_stats=train_state_normalizer_stats,
        )
    if wandb_run is not None and wandb is not None:
        wandb.finish()


_V3_EXTERNAL_CHECKPOINT_PREFIXES = (
    "encoder.visual_encoder.encoder.",
    "visual_encoder.encoder.",
)

_V3_WANDB_METRIC_NAMES = {
    "siglip_loss": "loss/siglip",
    "ibot_loss": "loss/ibot",
    "action_mae_loss": "loss/action_mae",
    "action_mae_reconstruction_loss": "action_mae/reconstruction_loss",
    "action_mae_velocity_loss": "action_mae/velocity_loss",
    "action_mae_masked_dof_ratio": "action_mae/masked_dof_ratio",
    "siglip_positive_similarity": "siglip/positive_similarity",
    "siglip_negative_similarity": "siglip/negative_similarity",
    "siglip_recall_at_1": "siglip/recall_at_1",
    "siglip_recall_at_5": "siglip/recall_at_5",
    "siglip_logit_scale": "siglip/logit_scale",
    "siglip_logit_bias": "siglip/logit_bias",
    "siglip_positive_loss": "siglip/positive_loss",
    "siglip_negative_loss": "siglip/negative_loss",
    "siglip_positive_pairs": "siglip/positive_pairs",
    "siglip_negative_pairs": "siglip/negative_pairs",
    "siglip_ignored_same_task_pairs": "siglip/ignored_same_task_pairs",
    "ibot_masked_timestep_ratio": "ibot/masked_timestep_ratio",
    "ibot_teacher_entropy": "ibot/teacher_entropy",
    "ibot_student_entropy": "ibot/student_entropy",
    "ibot_teacher_student_agreement": "ibot/teacher_student_agreement",
    "decoder_loss": "loss/decoder",
    "decoder_latent_noise_std": "decoder/latent_noise_std",
    "decoder_latent_noise_ratio": "decoder/latent_noise_ratio",
    "decoder_latent_noise_tau": "decoder/latent_noise_tau",
    "decoder_latent_clean_fraction": "decoder/latent_clean_fraction",
    "decoder_latent_feature_std": "decoder/latent_feature_std",
    "action_reconstruction_loss": "loss/action_reconstruction",
    "flow_loss": "loss/flow",
    "repa_loss": "loss/repa",
    "flow_time_mean": "flow/time_mean",
    "clean_latent_std": "latent/clean_std",
}


class _V3TrainingForward(torch.nn.Module):
    """Expose V3 stage-specific steps through forward for DataParallel."""

    def __init__(
        self,
        runner: torch.nn.Module,
        stage: str,
        device_ids: list[int] | tuple[int, ...] = (),
    ):
        super().__init__()
        self.runner = runner
        self.stage = str(stage)
        self.device_ids = tuple(int(value) for value in device_ids)

    def _localize_stage1_metadata(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Slice non-tensor sample IDs to match DataParallel's tensor shard."""
        if self.stage != "v3_stage1_pretrain" or len(self.device_ids) <= 1:
            return batch
        action = batch.get("action")
        if not isinstance(action, torch.Tensor) or action.device.index is None:
            return batch
        try:
            replica_index = self.device_ids.index(int(action.device.index))
        except ValueError:
            return batch
        localized = dict(batch)
        local_batch_size = int(action.shape[0])
        for key in ("equivalence_ids", "task_ids"):
            values = batch.get(key)
            if not isinstance(values, (list, tuple)) or len(values) == local_batch_size:
                continue
            quotient, remainder = divmod(len(values), len(self.device_ids))
            start = replica_index * quotient + min(replica_index, remainder)
            stop = start + quotient + int(replica_index < remainder)
            if stop - start != local_batch_size:
                raise ValueError(
                    f"DataParallel metadata split mismatch for {key}: "
                    f"global={len(values)} local={local_batch_size}"
                )
            localized[key] = values[start:stop]
        return localized

    def forward(
        self,
        batch: dict[str, Any],
        *,
        operation: str = "train",
        optimizer_step: int = 0,
        sample: bool = False,
        seed: int = 1234,
    ) -> dict[str, torch.Tensor]:
        batch = self._localize_stage1_metadata(batch)
        if operation == "validation":
            return self.runner.compute_validation_stage2(
                **batch, sample=sample, seed=seed
            )
        if self.stage == "v3_stage1_pretrain":
            return self.runner.compute_loss_stage1(
                optimizer_step=optimizer_step, **batch
            )
        if self.stage == "v3_decoder_train":
            return self.runner.compute_loss_decoder(
                optimizer_step=optimizer_step, **batch
            )
        # Stage-2 does not consume optimizer_step. Keeping the changing Python
        # integer in the compiled graph creates one specialization per step and
        # eventually trips Dynamo recompile limit, falling back to eager mode.
        return self.runner.compute_loss_stage2(**batch)


def _reduce_v3_parallel_output(
    output: dict[str, torch.Tensor], num_devices: int
) -> dict[str, torch.Tensor]:
    """Average scalar results gathered by DataParallel, preserving batch tensors."""
    if num_devices <= 1:
        return output
    return {
        key: value.mean()
        if isinstance(value, torch.Tensor)
        and value.ndim == 1
        and value.numel() == num_devices
        else value
        for key, value in output.items()
    }


def _v3_wandb_payload(
    metrics: Mapping[str, float], *, global_step: int, learning_rate: float
) -> dict[str, float | int]:
    payload: dict[str, float | int] = {
        "global_step": int(global_step),
        "loss/total": float(metrics.get("loss", 0.0)),
        "train/action_grad_norm": float(metrics.get("action_grad_norm", 0.0)),
        "train/decoder_grad_norm": float(metrics.get("decoder_grad_norm", 0.0)),
        "train/action_mae_decoder_grad_norm": float(
            metrics.get("action_mae_decoder_grad_norm", 0.0)
        ),
        "train/teacher_ema_momentum": float(metrics.get("teacher_ema_momentum", 0.0)),
        "train/lr": float(learning_rate),
        "train/unique_tasks_per_batch": float(metrics.get("unique_tasks_per_batch", 0.0)),
        "siglip/negative_pairs_per_valid_row": float(
            metrics.get("siglip_negative_pairs_per_valid_row", 0.0)
        ),
        "data/task_diversity_degraded_batches": float(
            metrics.get("sampler_task_diversity_degraded_batches", 0.0)
        ),
        "data/prefetch_underruns": float(metrics.get("sampler_prefetch_underruns", 0.0)),
        "data/readahead_gib": float(metrics.get("sampler_readahead_bytes", 0.0)) / (1 << 30),
    }
    payload.update({
        target: float(metrics[source])
        for source, target in _V3_WANDB_METRIC_NAMES.items()
        if source in metrics
    })
    return payload


def _v3_model_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value
        for key, value in model.state_dict().items()
        if not key.startswith(_V3_EXTERNAL_CHECKPOINT_PREFIXES)
    }


def _load_v3_init_checkpoint(
    path_like: str | Path,
    model: torch.nn.Module,
    *,
    stage: str,
    excluded_prefixes: Sequence[str] = ("codec.",),
) -> None:
    """Transfer V3 policy towers without restoring optimizer or external codec state."""
    checkpoint_path = Path(path_like).expanduser()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if checkpoint.get("checkpoint_format") != "dex_v3_train" or checkpoint.get("stage") != stage:
        raise ValueError("V3 init checkpoint format/stage mismatch")
    if checkpoint.get("representation_version") != model.representation_version:
        raise ValueError("V3 init representation version mismatch")
    if checkpoint.get("latent_definition") != model.action_student.latent_definition:
        raise ValueError("V3 init latent definition mismatch")
    excluded_prefixes = tuple(str(value) for value in excluded_prefixes)
    source_state = dict(checkpoint["model_state_dict"])
    transferred_state = {
        key: value
        for key, value in source_state.items()
        if not key.startswith(excluded_prefixes)
    }
    incompatible = model.load_state_dict(transferred_state, strict=False)
    allowed_missing_prefixes = (*_V3_EXTERNAL_CHECKPOINT_PREFIXES, *excluded_prefixes)
    invalid_missing = [
        key for key in incompatible.missing_keys
        if not key.startswith(allowed_missing_prefixes)
    ]
    if invalid_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "V3 init state mismatch: "
            f"missing={invalid_missing}, unexpected={incompatible.unexpected_keys}"
        )
    print(
        f"[v3:train] initialized {len(transferred_state)} tensors from "
        f"{checkpoint_path}; excluded_prefixes={list(excluded_prefixes)}; "
        "optimizer/scheduler/sampler/global_step reset",
        flush=True,
    )


def _v3_checkpoint_payload(
    *, model, optimizer, scheduler, scaler, cfg, stage, global_step, normalizer_metadata,
    sampler_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "checkpoint_format": "dex_v3_train",
        "checkpoint_version": 1,
        "checkpoint_kind": "training",
        "method": "v3_action_representation",
        "stage": stage,
        "representation_version": model.representation_version,
        "latent_definition": model.action_student.latent_definition,
        "pretraining_objectives": dict(
            getattr(model, "encoder_pretraining_objectives", {})
        ),
        "global_step": int(global_step),
        "model_state_dict": _v3_model_state_dict(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "config": cfg,
        "action_normalizer": normalizer_metadata,
        "latent_statistics": getattr(model, "latent_statistics_metadata", None),
        "sampler_state": dict(sampler_state or {}),
    }


def _v3_batch_config_hash(cfg: Mapping[str, Any]) -> str:
    import copy
    import hashlib

    payload = copy.deepcopy(dict(cfg))
    payload.pop("runtime", None)
    training = dict(payload.get("training", {}))
    for key in (
        "batch_size",
        "max_steps",
        "max_samples",
        "epochs",
        "batch_size_calibration",
    ):
        training.pop(key, None)
    payload["training"] = training
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _apply_v3_batch_size_selection(cfg: dict, args: argparse.Namespace) -> None:
    if int(getattr(args, "batch_size_override", 0) or 0) > 0:
        override = int(args.batch_size_override)
        cfg.setdefault("training", {})["batch_size"] = override
        cfg.setdefault("data", {})["train_loader_batch_size"] = override
        return
    if str(dict(cfg.get("experiment", {})).get("method")) != "v3_action_representation":
        return
    if bool(getattr(args, "dry_run", False)):
        return
    selection = dict(dict(cfg.get("training", {})).get("batch_size_calibration", {}))
    path_value = selection.get("path")
    if not path_value:
        if bool(selection.get("required", False)):
            raise ValueError("training.batch_size_calibration.required=true but no path is configured")
        return
    path = Path(_resolve_path_string(path_value))
    if not path.is_file():
        if bool(selection.get("required", False)):
            raise FileNotFoundError(f"Required V3 batch calibration does not exist: {path}")
        return
    calibration = json.loads(path.read_text(encoding="utf-8"))
    expected_hash = _v3_batch_config_hash(cfg)
    if calibration.get("config_hash") != expected_hash:
        raise ValueError(
            f"V3 batch calibration config hash mismatch: {calibration.get('config_hash')} != {expected_hash}"
        )
    if not bool(calibration.get("eligible", False)):
        raise ValueError(f"V3 batch calibration is not eligible: {path}")
    if str(calibration.get("torch_version")) != str(torch.__version__):
        raise ValueError(
            f"V3 batch calibration torch version mismatch: {calibration.get('torch_version')} != {torch.__version__}"
        )
    if torch.cuda.is_available():
        current_gpu = torch.cuda.get_device_name(torch.cuda.current_device())
        if str(calibration.get("gpu_name")) != current_gpu:
            raise ValueError(
                f"V3 batch calibration GPU mismatch: {calibration.get('gpu_name')} != {current_gpu}"
            )
    cfg.setdefault("training", {})["batch_size"] = int(calibration["per_device_batch_size"])
    print(f"[v3] calibrated per-device batch_size={calibration['per_device_batch_size']} from {path}")


def _v3_allows_posthoc_extraction_migration(
    checkpoint: Mapping[str, Any], model
) -> bool:
    """Allow supported post-hoc latent extraction changes without altering encoder weights."""
    source = checkpoint.get("latent_definition")
    target = model.action_student.latent_definition
    if not isinstance(source, Mapping) or not isinstance(target, Mapping):
        return False
    target_indices = target.get("layer_indices")
    if not isinstance(target_indices, list) or not target_indices:
        return False
    source_version = str(checkpoint.get("representation_version", ""))
    target_version = str(model.representation_version)
    expected_target_version = (
        "dexterous_mapping_v3_action_d324_t30_d512_"
        f"last{int(target.get('last_k', 0))}_layer_sum_{target.get('scale')}_v2"
    )
    if (
        target.get("source") != "last_k_layers"
        or target.get("aggregation") != "sum"
        or int(target.get("last_k", 0)) != len(target_indices)
        or target_version != expected_target_version
    ):
        return False
    if source.get("source") == "final_layer":
        return (
            source.get("aggregation") == "none"
            and int(source.get("layer_index", -1)) == int(target_indices[-1])
            and source_version == "dexterous_mapping_v3_action_d324_t30_d512_final_layer_v1"
        )
    if source.get("source") != "last_k_layers":
        return False
    source_indices = source.get("layer_indices")
    expected_source_version = (
        "dexterous_mapping_v3_action_d324_t30_d512_"
        f"last{int(source.get('last_k', 0))}_layer_sum_{source.get('scale')}_v2"
    )
    return (
        isinstance(source_indices, list)
        and bool(source_indices)
        and int(source.get("last_k", 0)) == len(source_indices)
        and int(source_indices[-1]) == int(target_indices[-1])
        and source.get("aggregation") == target.get("aggregation") == "sum"
        and source.get("post_norm") == target.get("post_norm")
        and source.get("scale") == target.get("scale")
        and source_version == expected_source_version
    )


def _validate_v3_action_encoder_metadata(
    checkpoint: Mapping[str, Any], model, *, path: Path
) -> bool:
    """Return whether loading uses a supported post-hoc extraction migration."""
    version_matches = checkpoint.get("representation_version") == model.representation_version
    latent_matches = checkpoint.get("latent_definition") == model.action_student.latent_definition
    if version_matches and latent_matches:
        return False
    if _v3_allows_posthoc_extraction_migration(checkpoint, model):
        return True
    if not version_matches:
        raise ValueError(f"V3 representation version mismatch in {path}")
    raise ValueError(f"V3 latent definition mismatch in {path}")


def _load_v3_action_encoder_checkpoint(path_like: str | Path, model) -> None:
    path = Path(path_like).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"V3 Stage-1 checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Invalid V3 checkpoint: {path}")
    migrated_extraction = False
    if checkpoint.get("checkpoint_format") == "dex_v3_action_encoder":
        migrated_extraction = _validate_v3_action_encoder_metadata(
            checkpoint, model, path=path
        )
        if checkpoint.get("shape_contract") != {"input": [30, 324], "latent": [30, 512]}:
            raise ValueError(f"V3 shape contract mismatch in {path}")
        if not checkpoint.get("d324_schema"):
            raise ValueError(f"V3 checkpoint has no D324 schema: {path}")
        state = checkpoint.get("action_encoder_state_dict")
    else:
        if checkpoint.get("checkpoint_format") != "dex_v3_train" or checkpoint.get("stage") != "v3_stage1_pretrain":
            raise ValueError(f"Decoder initialization requires a V3 Stage-1 checkpoint: {path}")
        migrated_extraction = _validate_v3_action_encoder_metadata(
            checkpoint, model, path=path
        )
        full_state = dict(checkpoint.get("model_state_dict", {}))
        prefix = "encoder.action_student."
        state = {key[len(prefix):]: value for key, value in full_state.items() if key.startswith(prefix)}
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"V3 checkpoint contains no action encoder state: {path}")
    model.action_student.load_state_dict(dict(state), strict=True)
    objectives = checkpoint.get("pretraining_objectives")
    if not isinstance(objectives, Mapping):
        source_config = checkpoint.get("config")
        if isinstance(source_config, Mapping):
            source_weights = dict(dict(source_config.get("training", {})).get("loss_weights", {}))
            objectives = {
                "siglip": float(source_weights.get("siglip", 1.0)) > 0.0,
                "ibot": float(source_weights.get("ibot", 1.0)) > 0.0,
                "action_mae": float(source_weights.get("action_mae", 0.0)) > 0.0,
            }
    if isinstance(objectives, Mapping):
        model.encoder_pretraining_objectives = {
            "siglip": bool(objectives.get("siglip", False)),
            "ibot": bool(objectives.get("ibot", False)),
            "action_mae": bool(objectives.get("action_mae", False)),
        }
    if migrated_extraction:
        print(
            "[v3:decoder] loaded Stage-1 encoder weights with "
            f"post-hoc latent extraction {model.action_student.latent_definition}; "
            "encoder state_dict remained strict=True",
            flush=True,
        )


def _v3_synthetic_batch(cfg: dict, device: torch.device) -> dict[str, Any]:
    batch_size = int(dict(cfg.get("data", {})).get("synthetic", {}).get("batch_size", 2))
    action = torch.randn(batch_size, 30, 324, device=device)
    valid = torch.ones_like(action)
    stage = str(dict(cfg.get("experiment", {})).get("stage"))
    if stage == "v3_decoder_train":
        return {"action": action, "valid_mask": valid}
    if stage == "v3_stage2_latent_flow":
        actor_visual_cfg = dict(dict(cfg.get("model", {})).get("actor_visual", {}))
        visual_source = str(actor_visual_cfg.get("feature_source", "raw_video"))
        num_cameras = int(actor_visual_cfg.get("num_cameras", 3))
        actor_images = (
            torch.randn(batch_size, num_cameras, 576, 1024, device=device)
            if visual_source in {"precomputed", "dense_cache"}
            else torch.randint(
                0, 256, (batch_size, 2, num_cameras, 3, 384, 384),
                device=device, dtype=torch.uint8,
            )
        )
        batch = {
            "actor_images": actor_images,
            "actor_state": torch.randn(batch_size, 324, device=device),
            "actor_state_valid_mask": torch.ones(batch_size, 324, device=device, dtype=torch.bool),
            "future_action": action,
            "future_valid": valid,
            "actor_frame_validity": torch.ones(batch_size, 2, device=device, dtype=torch.bool),
            "actor_camera_valid_mask": torch.ones(
                batch_size, num_cameras, device=device, dtype=torch.bool
            ),
        }
        task_cfg = dict(dict(cfg.get("model", {})).get("task_id_conditioning", {}))
        if bool(task_cfg.get("enabled", False)):
            batch["task_indices"] = torch.zeros(
                batch_size, device=device, dtype=torch.long
            )
        return batch
    batch = {
        "action": action,
        "valid_mask": valid,
    }
    if _v3_stage1_siglip_enabled(cfg):
        batch.update({
            "visual_features": torch.randn(batch_size, 2, 576, 1024, device=device),
            "vision_attention_mask": torch.ones(batch_size, 2, device=device, dtype=torch.bool),
            "equivalence_ids": [None] * batch_size,
            "task_ids": [f"synthetic-{index}" for index in range(batch_size)],
        })
    return batch


def _move_v3_batch(item: dict, device: torch.device, *, stage: str) -> dict[str, Any]:
    if any(source != "action" for source in item.get("action_sources", ["action"])):
        raise ValueError("V3 batch contains a non-action source")
    if stage == "v3_stage2_latent_flow":
        quantized_actor = item.get("actor_images_q")
        if quantized_actor is not None:
            actor_images = quantized_actor.to(device, non_blocking=True).to(torch.float16)
            actor_images.mul_(item["actor_images_scale"].to(device, non_blocking=True))
        else:
            actor_images = item["actor_images"].to(device, non_blocking=True)
        # INT8 shards dequantize to FP16 to minimize GPU bandwidth and memory.
        # CUDA autocast consumes FP16 directly, while CPU Linear requires its
        # input dtype to match the FP32 projection weights.
        if device.type == "cpu" and actor_images.dtype == torch.float16:
            actor_images = actor_images.float()
        moved = {
            "actor_images": actor_images,
            "actor_state": item["actor_state"].to(device, non_blocking=True),
            "actor_state_valid_mask": item["actor_state_valid_mask"].to(device, non_blocking=True),
            "future_action": item["future_action"].to(device, non_blocking=True),
            "future_valid": item["future_valid"].to(device, non_blocking=True),
            "actor_frame_validity": item["actor_frame_validity"].to(device, non_blocking=True),
            "actor_camera_valid_mask": item["actor_camera_valid_mask"].to(device, non_blocking=True),
        }
        if "task_indices" in item:
            moved["task_indices"] = item["task_indices"].to(device, non_blocking=True)
        return moved
    moved: dict[str, Any] = {
        "action": item["demo_action"].to(device, non_blocking=True),
        "valid_mask": item["valid_mask"].to(device, non_blocking=True),
    }
    if stage == "v3_stage1_pretrain" and (
        "demo_vision_features" in item or "demo_vision_features_q" in item
    ):
        quantized_visual = item.get("demo_vision_features_q")
        if quantized_visual is not None:
            visual_scale = item["demo_vision_features_scale"]
            # Keep the compact representation through disk, host memory and
            # PCIe. Dequantize only after both tensors reach the accelerator.
            visual_features = quantized_visual.to(device, non_blocking=True).to(torch.float16)
            visual_features.mul_(visual_scale.to(device, non_blocking=True))
        else:
            visual_features = item["demo_vision_features"]
        # Dense caches are intentionally stored as FP16. CUDA autocast handles
        # them during formal training, whereas CPU MultiheadAttention requires
        # activations and FP32 projection weights to have the same dtype.
        if device.type == "cpu" and visual_features.dtype == torch.float16:
            visual_features = visual_features.float()
        moved.update({
            "visual_features": (
                visual_features if quantized_visual is not None
                else visual_features.to(device, non_blocking=True)
            ),
            "vision_attention_mask": item.get("vision_attention_mask").to(device, non_blocking=True),
            "equivalence_ids": item.get("equivalence_ids"),
            "task_ids": item.get("task_ids"),
        })
    return moved


def _merge_v3_loader_chunks(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge parallel DataLoader chunks into one unchanged V3 model batch."""
    if not chunks:
        raise ValueError("V3 loader returned no chunks")
    if len(chunks) == 1:
        return chunks[0]
    expected_keys = set(chunks[0])
    if any(set(chunk) != expected_keys for chunk in chunks[1:]):
        raise ValueError("V3 loader chunks have inconsistent keys")
    merged: dict[str, Any] = {}
    for key in chunks[0]:
        values = [chunk[key] for chunk in chunks]
        first = values[0]
        if isinstance(first, torch.Tensor):
            if first.ndim > 0:
                merged[key] = torch.cat(values, dim=0)
            elif key in {
                "sample_count",
                "batch_padded_video_frames",
                "batch_padded_action_frames",
            }:
                merged[key] = torch.stack(values).sum()
            elif key in {
                "batch_max_video_frames",
                "batch_max_action_frames",
                "batch_video_length_ratio",
                "batch_action_length_ratio",
            }:
                merged[key] = torch.stack(values).max()
            else:
                merged[key] = torch.stack(values).mean()
        elif isinstance(first, list):
            merged[key] = [item for value in values for item in value]
        elif isinstance(first, tuple):
            merged[key] = tuple(item for value in values for item in value)
        elif isinstance(first, dict):
            # normalizer_stats is immutable run metadata and identical for all
            # chunks; comparing dictionaries containing NumPy arrays is invalid.
            merged[key] = first
        elif isinstance(first, np.ndarray):
            merged[key] = (
                np.concatenate(values, axis=0)
                if first.ndim > 0
                else np.stack(values).mean()
            )
        elif all(value == first for value in values[1:]):
            merged[key] = first
        else:
            raise ValueError(f"Cannot merge V3 loader field {key!r}")
    return merged


def _pin_v3_transfer_fields(item: dict[str, Any]) -> dict[str, Any]:
    """Pin only tensors transferred by V3, not the complete metadata batch."""
    transfer_item = dict(item)
    for key in (
        "demo_action",
        "valid_mask",
        "demo_vision_features",
        "demo_vision_features_q",
        "demo_vision_features_scale",
        "vision_attention_mask",
        "actor_images",
        "actor_images_q",
        "actor_images_scale",
        "actor_state",
        "actor_state_valid_mask",
        "future_action",
        "future_valid",
        "actor_frame_validity",
        "actor_camera_valid_mask",
    ):
        value = transfer_item.get(key)
        if isinstance(value, torch.Tensor) and not value.is_pinned():
            transfer_item[key] = value.pin_memory()
    return transfer_item


def _resolve_v3_training_steps(
    training_cfg: Mapping[str, Any],
    *,
    batch_size: int,
) -> tuple[int, int, int]:
    """Return (steps_per_epoch, total_steps, epochs) for a V3 run."""
    grad_accum = max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))
    max_samples = int(training_cfg.get("max_samples", 0) or 0)
    configured_epochs = training_cfg.get("epochs")
    if max_samples > 0:
        epochs = int(configured_epochs) if configured_epochs is not None else 1
        if epochs <= 0:
            raise ValueError("training.epochs must be > 0")
        steps_per_epoch = math.ceil(max_samples / max(1, batch_size * grad_accum))
        epoch_steps = steps_per_epoch * epochs
        configured_max_steps = training_cfg.get("max_steps")
        if configured_max_steps is not None:
            max_steps = int(configured_max_steps)
            if max_steps <= 0:
                raise ValueError("training.max_steps must be > 0")
            return steps_per_epoch, min(epoch_steps, max_steps), epochs
        return steps_per_epoch, epoch_steps, epochs

    if configured_epochs is not None:
        raise ValueError("training.epochs requires training.max_samples > 0")
    max_steps = int(training_cfg.get("max_steps", 5))
    if max_steps <= 0:
        raise ValueError("training.max_steps must be > 0")
    return max_steps, max_steps, 1


def _run_v3_training(cfg: dict, args: argparse.Namespace) -> None:
    from dataset.action_preprocessing import action_normalizer_metadata

    validate_experiment_config(cfg)
    stage = str(cfg["experiment"]["stage"])
    training_cfg = dict(cfg.get("training", {}))
    data_cfg = dict(cfg.get("data", {}))
    use_synthetic = bool(dict(data_cfg.get("synthetic", {})).get("enabled", False))
    resume_path = args.resume or training_cfg.get("resume_checkpoint")
    optimizer_batch_size = int(training_cfg.get("batch_size", 1))
    loader_batch_size = int(
        data_cfg.get("train_loader_batch_size", optimizer_batch_size)
    )
    if optimizer_batch_size <= 0 or loader_batch_size <= 0:
        raise ValueError("V3 training and loader batch sizes must be > 0")
    if optimizer_batch_size % loader_batch_size != 0:
        raise ValueError(
            "V3 training.batch_size must be divisible by "
            "data.train_loader_batch_size"
        )
    loader_chunks_per_step = optimizer_batch_size // loader_batch_size

    # Match the established v2 Stage-1 lifecycle: construct the dataset and
    # start fork workers before the parent touches CUDA, builds the model, or
    # starts W&B background threads. This also lets workers inherit the
    # already-built read-only episode index via copy-on-write.
    loader = None
    val_loader = None
    prewarmed_real_iterator = None
    prewarmed_val_iterator = None
    normalizer_metadata: dict[str, Any] = {}
    if not args.dry_run and not use_synthetic:
        loader = _build_v2_stage1_real_loader(
            cfg, args, split="train", shuffle=True
        )
        val_every = int(training_cfg.get("val_every_steps", 0))
        if (
            stage == "v3_stage2_latent_flow"
            and val_every > 0
            and float(data_cfg.get("val_ratio", 0.0)) > 0.0
        ):
            val_loader = _build_v2_stage1_real_loader(
                cfg, args, split="val", shuffle=False
            )
        dataset = getattr(loader, "dataset", None)
        if str(training_cfg.get("max_samples", "")).strip().lower() == "dataset":
            training_cfg["max_samples"] = len(dataset)
            cfg.setdefault("training", {})["max_samples"] = len(dataset)
            print(
                f"[v3:train] resolved training.max_samples=dataset -> {len(dataset)}",
                flush=True,
            )
        stats_by_dataset = getattr(dataset, "preprocess_stats_by_dataset", None)
        stats = getattr(dataset, "preprocess_stats", None)
        if stats_by_dataset:
            normalizer_metadata = {
                "per_dataset": {
                    name: action_normalizer_metadata(value)
                    for name, value in stats_by_dataset.items()
                }
            }
        elif stats:
            normalizer_metadata = action_normalizer_metadata(stats)
        else:
            normalizer_metadata = dict(
                getattr(dataset, "action_normalizer_metadata", {}) or {}
            )

        train_context = _resolve_dataloader_multiprocessing_context(
            data_cfg,
            int(loader.num_workers),
            split="train",
        )
        prewarm_before_accelerator = bool(
            data_cfg.get(
                "prewarm_workers_before_accelerator", train_context == "fork"
            )
        )
        if train_context == "fork" and prewarm_before_accelerator:
            # DataLoader starts consuming the batch sampler while its fork
            # workers are being prewarmed. Restore sampler progress first so
            # the iterator can skip consumed metadata without staging those
            # shards. The full checkpoint is loaded again after model setup.
            batch_sampler = getattr(loader, "batch_sampler", None)
            resume_sampler_state = bool(training_cfg.get("resume_sampler_state", True))
            if (
                resume_path
                and resume_sampler_state
                and batch_sampler is not None
                and hasattr(batch_sampler, "load_state_dict")
            ):
                early_checkpoint = torch.load(
                    Path(resume_path).expanduser(), map_location="cpu"
                )
                if (
                    early_checkpoint.get("checkpoint_format") != "dex_v3_train"
                    or early_checkpoint.get("stage") != stage
                ):
                    raise ValueError("V3 resume checkpoint format/stage mismatch")
                early_sampler_state = early_checkpoint.get("sampler_state")
                if early_sampler_state:
                    batch_sampler.load_state_dict(early_sampler_state)
                    print(
                        "[v3:train] restored sampler state before fork-worker "
                        f"prewarm: {early_sampler_state}",
                        flush=True,
                    )
                del early_checkpoint
                gc.collect()
            print(
                "[v3:train] 在 CUDA/模型/W&B 初始化前启动并预热 fork workers...",
                flush=True,
            )
            prewarmed_real_iterator = iter(loader)
            if val_loader is not None:
                prewarmed_val_iterator = iter(val_loader)

        print(
            f"[v3:train] optimizer_batch_size={optimizer_batch_size}, "
            f"loader_chunk_size={loader_batch_size}, "
            f"chunks_per_step={loader_chunks_per_step}",
            flush=True,
        )

    device_name = str(cfg.get("device", "auto")).lower()
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("V3 config requires CUDA, but CUDA is unavailable")
    requested_device_ids = training_cfg.get("device_ids", [])
    if requested_device_ids in (None, "", "auto"):
        requested_device_ids = []
    if not isinstance(requested_device_ids, (list, tuple)):
        raise ValueError("training.device_ids must be a list of CUDA device indices")
    device_ids = [int(value) for value in requested_device_ids]
    if device_name != "cuda" and device_ids:
        raise ValueError("training.device_ids is only valid when V3 trains on CUDA")
    if device_name == "cuda":
        if not device_ids:
            device_ids = [torch.cuda.current_device()]
        if len(set(device_ids)) != len(device_ids):
            raise ValueError("training.device_ids must not contain duplicates")
        visible_devices = torch.cuda.device_count()
        if any(value < 0 or value >= visible_devices for value in device_ids):
            raise ValueError(
                f"training.device_ids={device_ids} exceeds {visible_devices} visible CUDA devices"
            )
        torch.cuda.set_device(device_ids[0])
        device = torch.device("cuda", device_ids[0])
    else:
        device_ids = []
        device = torch.device(device_name)
    torch.manual_seed(int(cfg.get("seed", 42)))
    model = build_model_from_config(cfg)
    if stage == "v3_decoder_train":
        checkpoint_path = (
            args.stage1_checkpoint
            or training_cfg.get("stage1_checkpoint")
            or cfg.get("stage1_checkpoint")
        )
        if checkpoint_path and Path(checkpoint_path).expanduser().is_file():
            _load_v3_action_encoder_checkpoint(checkpoint_path, model)
        elif not (args.dry_run or use_synthetic):
            raise FileNotFoundError(f"v3_decoder_train requires training.stage1_checkpoint: {checkpoint_path!r}")
    model.to(device)
    model.setup_training_stage(stage)
    resume_path = args.resume or training_cfg.get("resume_checkpoint")
    init_path = training_cfg.get("init_checkpoint")
    if resume_path and init_path:
        raise ValueError(
            "V3 training cannot use training.resume_checkpoint and "
            "training.init_checkpoint together"
        )
    if init_path:
        _load_v3_init_checkpoint(
            init_path,
            model,
            stage=stage,
            excluded_prefixes=training_cfg.get(
                "init_exclude_prefixes", ["codec."]
            ),
        )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError(f"V3 {stage} has no trainable parameters")
    if args.dry_run:
        total = sum(parameter.numel() for parameter in model.parameters())
        parallel_note = f", device_ids={device_ids}" if device_ids else ""
        print(f"✅ V3 dry-run ok: {model.__class__.__name__} ({sum(p.numel() for p in trainable):,}/{total:,} trainable{parallel_note})")
        return

    training_forward: torch.nn.Module = _V3TrainingForward(
        model, stage, device_ids=device_ids
    )
    if len(device_ids) > 1:
        training_forward = torch.nn.DataParallel(
            training_forward,
            device_ids=device_ids,
            output_device=device_ids[0],
        )
        print(
            f"[v3:train] multi-GPU DataParallel enabled: device_ids={device_ids}, "
            f"global_batch_size={optimizer_batch_size}",
            flush=True,
        )
    else:
        print(
            f"[v3:train] single-device mode: device={device}",
            flush=True,
        )
    compile_cfg = dict(training_cfg.get("torch_compile", {}))
    if bool(compile_cfg.get("enabled", False)):
        if len(device_ids) > 1:
            raise ValueError("V3 torch_compile currently supports single-device training only")
        eager_visual_rms_norms = 0
        if bool(compile_cfg.get("eager_visual_rms_norm", False)):
            dit = getattr(model, "dit", None)
            for block in getattr(dit, "blocks", ()):
                visual_norm = getattr(block, "visual_norm", None)
                if visual_norm is not None:
                    visual_norm.forward = torch.compiler.disable(visual_norm.forward)
                    eager_visual_rms_norms += 1
            if eager_visual_rms_norms == 0:
                raise ValueError(
                    "training.torch_compile.eager_visual_rms_norm requested, "
                    "but no DiT visual RMSNorm modules were found"
                )
        # Runtime graph breaks fall back to eager execution instead of taking
        # a long-running experiment down after checkpoint restoration.
        torch._dynamo.config.suppress_errors = bool(
            compile_cfg.get("suppress_errors", True)
        )
        if "max_fusion_size" in compile_cfg:
            torch._inductor.config.max_fusion_size = max(
                1, int(compile_cfg["max_fusion_size"])
            )
        if "persistent_reductions" in compile_cfg:
            torch._inductor.config.triton.persistent_reductions = bool(
                compile_cfg["persistent_reductions"]
            )
        compile_mode = str(compile_cfg.get("mode", "reduce-overhead"))
        training_forward = torch.compile(
            training_forward,
            mode=compile_mode,
            fullgraph=bool(compile_cfg.get("fullgraph", False)),
            dynamic=bool(compile_cfg.get("dynamic", False)),
        )
        print(
            f"[v3:train] torch.compile enabled: mode={compile_mode}, "
            f"max_fusion_size={torch._inductor.config.max_fusion_size}, "
            "persistent_reductions="
            f"{torch._inductor.config.triton.persistent_reductions}, "
            f"eager_visual_rms_norms={eager_visual_rms_norms}",
            flush=True,
        )


    grad_accum = max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))
    steps_per_epoch, max_steps, epochs = _resolve_v3_training_steps(
        training_cfg,
        batch_size=optimizer_batch_size,
    )
    calibration_mode = int(getattr(args, "calibration_steps", 0) or 0) > 0
    if calibration_mode:
        max_steps = int(args.calibration_steps)
    elif int(training_cfg.get("max_samples", 0) or 0) > 0:
        print(
            f"[v3:train] schedule: epochs={epochs}, "
            f"steps_per_epoch={steps_per_epoch}, total_steps={max_steps}, "
            f"samples_per_epoch={int(training_cfg['max_samples'])}",
            flush=True,
        )
    optimizer = optim.AdamW(
        trainable,
        lr=float(training_cfg.get("base_lr", 2e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 0.05)),
    )
    scheduler = _build_v2_lr_scheduler(
        optimizer,
        training_cfg=training_cfg,
        total_steps=max_steps,
        base_lr=float(training_cfg.get("base_lr", 2e-4)),
        steps_per_epoch=max(
            1,
            len(loader) // loader_chunks_per_step
            if loader is not None
            else max_steps,
        ),
    )
    use_amp, amp_dtype, _ = _v2_amp_settings(training_cfg, device)
    scaler = GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    output_dir = Path(args.output_dir or "outputs/v3")
    checkpoint_dir = Path(args.checkpoint_dir or output_dir)
    output_dir, checkpoint_dir = _apply_run_subdir(
        cfg,
        args,
        stage=stage,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"[v3:{stage}] output_dir={output_dir}")
    print(f"[v3:{stage}] checkpoint_dir={checkpoint_dir}")
    wandb_run = (
        _init_v2_wandb(cfg, args, output_dir=output_dir, checkpoint_dir=checkpoint_dir, stage=stage)
        if getattr(args, "use_wandb", False)
        else None
    )
    if wandb_run is not None and wandb is not None:
        for metric_name in (
            "loss/total",
            "loss/decoder",
            "loss/flow",
            "loss/repa",
            "train/decoder_grad_norm",
            "decoder/latent_noise_std",
            "decoder/latent_noise_ratio",
            "decoder/latent_noise_tau",
            "decoder/latent_clean_fraction",
            "decoder/latent_feature_std",
        ):
            wandb.define_metric(metric_name, step_metric="global_step")
    step_profiler = V2StepProfiler(cfg, wandb_run=wandb_run)
    global_step = 0
    if resume_path:
        checkpoint = torch.load(Path(resume_path).expanduser(), map_location="cpu")
        if checkpoint.get("checkpoint_format") != "dex_v3_train" or checkpoint.get("stage") != stage:
            raise ValueError("V3 resume checkpoint format/stage mismatch")
        if checkpoint.get("representation_version") != model.representation_version:
            raise ValueError("V3 resume representation version mismatch")
        if checkpoint.get("latent_definition") != model.action_student.latent_definition:
            raise ValueError("V3 resume latent definition mismatch")
        incompatible = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        external_missing = [key for key in incompatible.missing_keys if not key.startswith(_V3_EXTERNAL_CHECKPOINT_PREFIXES)]
        if external_missing or incompatible.unexpected_keys:
            raise RuntimeError(f"V3 resume state mismatch: missing={external_missing}, unexpected={incompatible.unexpected_keys}")
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        global_step = int(checkpoint.get("global_step", 0))
        batch_sampler = getattr(loader, "batch_sampler", None)
        resume_sampler_state = bool(training_cfg.get("resume_sampler_state", True))
        if (
            resume_sampler_state
            and batch_sampler is not None
            and checkpoint.get("sampler_state")
            and hasattr(batch_sampler, "load_state_dict")
        ):
            batch_sampler.load_state_dict(checkpoint["sampler_state"])
        elif checkpoint.get("sampler_state") and not resume_sampler_state:
            print(
                "[v3:train] resume sampler state reset by configuration; "
                "model/optimizer/scheduler state remains restored",
                flush=True,
            )

    grad_clip = float(training_cfg.get("grad_clip", 1.0))
    save_every = int(training_cfg.get("save_every_steps", 0))
    save_at_steps = {
        int(step) for step in training_cfg.get("save_at_steps", [])
    }
    if any(step <= 0 for step in save_at_steps):
        raise ValueError("training.save_at_steps entries must be positive")
    iterator = prewarmed_real_iterator
    val_iterator = prewarmed_val_iterator
    async_batch_prefetch = (
        not use_synthetic
        and bool(data_cfg.get("async_batch_prefetch", False))
    )
    async_batch_pin_memory = (
        async_batch_prefetch
        and device.type == "cuda"
        and bool(data_cfg.get("async_batch_pin_memory", False))
    )
    async_batch_prefetch_depth = max(
        1, int(data_cfg.get("async_batch_prefetch_depth", 1))
    )

    def _fetch_v3_model_batch() -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal iterator
        loader_chunks: list[dict[str, Any]] = []
        for _ in range(loader_chunks_per_step):
            if iterator is None:
                iterator = iter(loader)
            try:
                chunk = next(iterator)
            except StopIteration:
                batch_sampler = getattr(loader, "batch_sampler", None)
                if batch_sampler is not None and hasattr(batch_sampler, "set_epoch"):
                    batch_sampler.set_epoch(
                        int(getattr(batch_sampler, "epoch", 0)) + 1
                    )
                iterator = iter(loader)
                chunk = next(iterator)
            loader_chunks.append(chunk)
            batch_sampler = getattr(loader, "batch_sampler", None)
            if batch_sampler is not None and hasattr(batch_sampler, "mark_consumed"):
                batch_sampler.mark_consumed()
        item = _merge_v3_loader_chunks(loader_chunks)
        transfer_item = _pin_v3_transfer_fields(item) if async_batch_pin_memory else item
        return item, transfer_item

    batch_executor: ThreadPoolExecutor | None = None
    next_batch_futures: list[Future] = []
    if async_batch_prefetch:
        batch_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="v3_batch_prefetch",
        )
        next_batch_futures = [
            batch_executor.submit(_fetch_v3_model_batch)
            for _ in range(async_batch_prefetch_depth)
        ]
        print(
            "[v3:train] async batch prefetch enabled: CPU load/merge"
            f"{'/pin' if async_batch_pin_memory else ''} overlaps GPU compute, "
            f"ready_queue_depth={async_batch_prefetch_depth}",
            flush=True,
        )
    micro_step = 0
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        calibration_start_reserved = torch.cuda.memory_reserved(device)
    else:
        calibration_start_reserved = 0
    progress = tqdm(total=max_steps, initial=global_step, desc=f"v3:{stage}")
    calibration_start_time = time.perf_counter()
    calibration_reserved_history: list[int] = []
    skip_nonfinite_updates = bool(training_cfg.get("skip_nonfinite_updates", False))
    max_consecutive_nonfinite_updates = max(
        1, int(training_cfg.get("max_consecutive_nonfinite_updates", 1))
    )
    consecutive_nonfinite_updates = 0
    total_nonfinite_updates = 0

    @torch.no_grad()
    def _run_v3_stage2_validation() -> dict[str, float]:
        nonlocal val_iterator
        if val_loader is None:
            return {}
        validation_batches = max(1, int(training_cfg.get("validation_batches", 4)))
        sample_batches = max(0, int(training_cfg.get("validation_sample_batches", 1)))
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        model.eval()
        try:
            for batch_index in range(validation_batches):
                if val_iterator is None:
                    val_iterator = iter(val_loader)
                try:
                    validation_item = next(val_iterator)
                except StopIteration:
                    val_iterator = iter(val_loader)
                    validation_item = next(val_iterator)
                validation_batch = _move_v3_batch(
                    validation_item, device, stage=stage
                )
                with autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    validation_output = training_forward(
                        validation_batch,
                        operation="validation",
                        sample=batch_index < sample_batches,
                        seed=int(cfg.get("seed", 42)) + batch_index,
                    )
                    validation_output = _reduce_v3_parallel_output(
                        validation_output, len(device_ids)
                    )
                for key, value in validation_output.items():
                    if isinstance(value, torch.Tensor) and value.numel() == 1:
                        totals[key] = totals.get(key, 0.0) + _scalar(value)
                        counts[key] = counts.get(key, 0) + 1
        finally:
            model.train()
        return {
            f"val/{key}": total / max(1, counts[key])
            for key, total in totals.items()
        }

    while global_step < max_steps:
        iter_start_time = time.perf_counter()
        if use_synthetic:
            batch = _v3_synthetic_batch(cfg, device)
            item = None
        else:
            if next_batch_futures:
                item, transfer_item = next_batch_futures.pop(0).result()
                next_batch_futures.append(
                    batch_executor.submit(_fetch_v3_model_batch)
                )
            else:
                item, transfer_item = _fetch_v3_model_batch()
            diversity_cfg = dict(data_cfg.get("siglip_task_diversity", {}))
            minimum_optimizer_tasks = int(
                diversity_cfg.get("min_unique_tasks_per_optimizer_batch", 0)
            )
            siglip_enabled = _v3_stage1_siglip_enabled(cfg)
            if stage == "v3_stage1_pretrain" and siglip_enabled and minimum_optimizer_tasks > 0:
                optimizer_task_ids = {
                    str(value)
                    for value in item.get("task_ids", [])
                    if value not in (None, "")
                }
                if len(optimizer_task_ids) < minimum_optimizer_tasks:
                    raise RuntimeError(
                        "V3 SigLIP optimizer-batch task-diversity contract violated: "
                        f"unique_tasks={len(optimizer_task_ids)} "
                        f"required={minimum_optimizer_tasks} "
                        f"batch_size={len(item.get('task_ids', []))}"
                    )
            temporal_diversity_enabled, temporal_exclusion_frames = (
                _v3_siglip_temporal_diversity(data_cfg)
                if siglip_enabled
                else (False, 0)
            )
            if stage == "v3_stage1_pretrain" and temporal_diversity_enabled:
                _validate_v3_optimizer_temporal_diversity(
                    item,
                    expected_batch_size=optimizer_batch_size,
                    exclusion_frames=temporal_exclusion_frames,
                )
            data_wait_seconds = time.perf_counter() - iter_start_time
            profile_this_step = (
                (micro_step + 1) % grad_accum == 0
                and step_profiler.should_profile(micro_step + 1)
            )
            if profile_this_step:
                step_profiler.start_step(data_wait_seconds=data_wait_seconds, iter_start_time=iter_start_time)
            batch = _move_v3_batch(transfer_item, device, stage=stage)
            if profile_this_step:
                step_profiler.mark("h2d_ms")
        if use_synthetic:
            profile_this_step = False
        with autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            output = training_forward(
                batch, optimizer_step=global_step
            )
            output = _reduce_v3_parallel_output(output, len(device_ids))
            loss = output["loss"] / grad_accum
        if not bool(torch.isfinite(loss.detach()).item()):
            scalar_outputs = {
                key: float(value.detach().float().cpu())
                for key, value in output.items()
                if isinstance(value, torch.Tensor) and value.numel() == 1
            }
            nonfinite_inputs = {
                key: int((~torch.isfinite(value.detach())).sum().cpu())
                for key, value in batch.items()
                if isinstance(value, torch.Tensor)
                and (value.is_floating_point() or value.is_complex())
                and not bool(torch.isfinite(value.detach()).all().item())
            }
            host_nonfinite: dict[str, dict[str, int]] = {}
            if not use_synthetic:
                for source_name, source_item in (
                    ("merged_cpu", item),
                    ("pinned_cpu", transfer_item),
                ):
                    source_bad = {
                        key: int((~torch.isfinite(value.detach())).sum())
                        for key, value in source_item.items()
                        if isinstance(value, torch.Tensor)
                        and (value.is_floating_point() or value.is_complex())
                        and not bool(torch.isfinite(value.detach()).all().item())
                    }
                    if source_bad:
                        host_nonfinite[source_name] = source_bad
            message = (
                "V3 produced a non-finite loss before backward: "
                f"step={global_step}, scalar_outputs={scalar_outputs}, "
                f"nonfinite_inputs={nonfinite_inputs}, "
                f"host_nonfinite={host_nonfinite}"
            )
            if not skip_nonfinite_updates:
                raise FloatingPointError(message)
            consecutive_nonfinite_updates += 1
            total_nonfinite_updates += 1
            optimizer.zero_grad(set_to_none=True)
            micro_step -= micro_step % grad_accum
            print(
                f"[v3:train] skipped non-finite forward update "
                f"({consecutive_nonfinite_updates}/{max_consecutive_nonfinite_updates}, "
                f"total={total_nonfinite_updates}): {message}",
                flush=True,
            )
            if consecutive_nonfinite_updates >= max_consecutive_nonfinite_updates:
                raise FloatingPointError(
                    "V3 exceeded max_consecutive_nonfinite_updates after forward: "
                    f"{consecutive_nonfinite_updates}"
                )
            continue
        if profile_this_step:
            step_profiler.mark("forward_ms")
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if profile_this_step:
            step_profiler.mark("backward_ms")
        micro_step += 1
        if micro_step % grad_accum != 0:
            continue
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        nonfinite_gradient_names = [
            name
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
            and not bool(torch.isfinite(parameter.grad.detach()).all().item())
        ]
        if nonfinite_gradient_names:
            message = (
                f"V3 produced non-finite gradients at step={global_step}: "
                f"{nonfinite_gradient_names[:20]}"
            )
            if not skip_nonfinite_updates:
                raise FloatingPointError(message)
            consecutive_nonfinite_updates += 1
            total_nonfinite_updates += 1
            optimizer.zero_grad(set_to_none=True)
            print(
                f"[v3:train] skipped non-finite gradient update "
                f"({consecutive_nonfinite_updates}/{max_consecutive_nonfinite_updates}, "
                f"total={total_nonfinite_updates}): {message}",
                flush=True,
            )
            if consecutive_nonfinite_updates >= max_consecutive_nonfinite_updates:
                raise FloatingPointError(
                    "V3 exceeded max_consecutive_nonfinite_updates after backward: "
                    f"{consecutive_nonfinite_updates}"
                )
            continue
        consecutive_nonfinite_updates = 0
        action_parameters = [p for p in model.action_student.parameters() if p.grad is not None]
        action_grad_norm = torch.norm(torch.stack([p.grad.detach().float().norm() for p in action_parameters])) if action_parameters else torch.zeros((), device=device)
        decoder_parameters = [p for p in model.decoder.parameters() if p.grad is not None]
        decoder_grad_norm = torch.norm(torch.stack([p.grad.detach().float().norm() for p in decoder_parameters])) if decoder_parameters else torch.zeros((), device=device)
        action_mae_decoder = getattr(model, "action_mae_decoder", None)
        action_mae_decoder_parameters = (
            [p for p in action_mae_decoder.parameters() if p.grad is not None]
            if action_mae_decoder is not None
            else []
        )
        action_mae_decoder_grad_norm = (
            torch.norm(torch.stack([
                p.grad.detach().float().norm() for p in action_mae_decoder_parameters
            ]))
            if action_mae_decoder_parameters
            else torch.zeros((), device=device)
        )
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        if profile_this_step:
            step_profiler.mark("optim_ms")
        global_step += 1
        if calibration_mode and device.type == "cuda":
            calibration_reserved_history.append(int(torch.cuda.memory_reserved(device)))
        ema_momentum = model.post_optimizer_step(step=global_step, total_steps=max_steps)
        frozen_visual = (
            getattr(model, "visual_encoder", None)
            if stage == "v3_stage2_latent_flow"
            else model.encoder.visual_encoder
        )
        if frozen_visual is not None and any(
            parameter.grad is not None for parameter in frozen_visual.parameters()
        ):
            raise RuntimeError("Frozen V-JEPA received gradients in V3")
        if stage == "v3_stage2_latent_flow" and (
            any(parameter.grad is not None for parameter in model.action_student.parameters())
            or any(parameter.grad is not None for parameter in model.decoder.parameters())
        ):
            raise RuntimeError("Frozen V3 action codec received gradients in Stage-2")
        metrics = {
            key: _scalar(value)
            for key, value in output.items()
            if isinstance(value, torch.Tensor) and value.numel() == 1
        }
        metrics["action_grad_norm"] = _scalar(action_grad_norm)
        metrics["decoder_grad_norm"] = _scalar(decoder_grad_norm)
        metrics["action_mae_decoder_grad_norm"] = _scalar(action_mae_decoder_grad_norm)
        metrics["teacher_ema_momentum"] = float(ema_momentum)
        metrics["nonfinite_updates_skipped"] = float(total_nonfinite_updates)
        if item is not None:
            task_ids = [str(value) for value in item.get("task_ids", []) if value not in (None, "")]
            metrics["unique_tasks_per_batch"] = float(len(set(task_ids)))
            valid_rows = max(1.0, float(
                item["future_action"].shape[0]
                if stage == "v3_stage2_latent_flow"
                else item["demo_action"].shape[0]
            ))
            metrics["siglip_negative_pairs_per_valid_row"] = metrics.get("siglip_negative_pairs", 0.0) / valid_rows
            batch_sampler = getattr(loader, "batch_sampler", None)
            if batch_sampler is not None and hasattr(batch_sampler, "io_metrics"):
                metrics.update({f"sampler_{key}": value for key, value in batch_sampler.io_metrics().items()})
        if wandb_run is not None and wandb is not None:
            wandb.log(_v3_wandb_payload(
                metrics,
                global_step=global_step,
                learning_rate=float(optimizer.param_groups[0]["lr"]),
            ))
        progress.update(1)
        logical_epoch = min(
            epochs,
            (max(1, global_step) - 1) // steps_per_epoch + 1,
        )
        progress.set_postfix(
            # Significant-digit formatting keeps ordinary losses compact while
            # switching to scientific notation instead of rounding tiny values
            # such as 1.23e-5 to 0.0000.
            loss=f"{metrics['loss']:.8g}",
            epoch=f"{logical_epoch}/{epochs}",
        )
        periodic_checkpoint_due = save_every > 0 and global_step % save_every == 0
        if periodic_checkpoint_due or global_step in save_at_steps:
            batch_sampler = getattr(loader, "batch_sampler", None)
            torch.save(
                _v3_checkpoint_payload(
                    model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                    cfg=cfg, stage=stage, global_step=global_step,
                    normalizer_metadata=normalizer_metadata,
                    sampler_state=batch_sampler.state_dict() if hasattr(batch_sampler, "state_dict") else None,
                ),
                checkpoint_dir / f"checkpoint_step_{global_step}.pth",
            )
        val_every = int(training_cfg.get("val_every_steps", 0))
        if (
            stage == "v3_stage2_latent_flow"
            and val_loader is not None
            and val_every > 0
            and global_step % val_every == 0
        ):
            validation_metrics = _run_v3_stage2_validation()
            if validation_metrics:
                print(
                    "[v3:stage2:val] "
                    + " ".join(
                        f"{key}={value:.6f}"
                        for key, value in sorted(validation_metrics.items())
                    ),
                    flush=True,
                )
                if wandb_run is not None and wandb is not None:
                    wandb.log({"global_step": global_step, **validation_metrics})
        if profile_this_step:
            step_profiler.mark("callback_ms")
            step_profiler.finish(
                raw_step=micro_step,
                optimizer_step=global_step,
                epoch=logical_epoch,
                pbar=progress,
            )
    progress.close()
    if batch_executor is not None:
        # ThreadPoolExecutor workers are non-daemon.  Leaving the currently
        # running shard-prefetch future behind makes calibration/training hang
        # after the final step (most visibly for large batches).  Cancel work
        # that has not started and wait for the single active fetch to release
        # its DataLoader/page-cache resources before returning.
        batch_executor.shutdown(wait=True, cancel_futures=True)
        next_batch_futures.clear()
    if calibration_mode:
        if device.type != "cuda":
            raise RuntimeError("V3 batch calibration requires CUDA")
        peak_bytes = int(torch.cuda.max_memory_reserved(device))
        total_bytes = int(torch.cuda.get_device_properties(device).total_memory)
        reserve_bytes = max(6 << 30, int(total_bytes * 0.08))
        end_reserved = int(torch.cuda.memory_reserved(device))
        tail = calibration_reserved_history[-10:]
        stable_memory = len(tail) < 10 or max(tail) - min(tail) <= 512 << 20
        result = {
            "per_device_batch_size": optimizer_batch_size,
            "gradient_accumulation_steps": grad_accum,
            "peak_memory_gib": peak_bytes / (1 << 30),
            "total_memory_gib": total_bytes / (1 << 30),
            "reserve_memory_gib": reserve_bytes / (1 << 30),
            "reserved_growth_gib": max(0, end_reserved - calibration_start_reserved) / (1 << 30),
            "steady_state_memory_span_gib": (max(tail) - min(tail)) / (1 << 30) if tail else 0.0,
            "memory_stable": stable_memory,
            "eligible": peak_bytes <= total_bytes - reserve_bytes and stable_memory,
            "config_hash": _v3_batch_config_hash(cfg),
            "gpu_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "steps": max_steps,
            "wall_step_seconds": (time.perf_counter() - calibration_start_time) / max(1, max_steps),
        }
        output_path = Path(args.calibration_output or (output_dir / f"batch_calibration_bs{batch_size}.json"))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        print(f"[v3-calibration] {json.dumps(result, sort_keys=True)}")
        if wandb_run is not None and wandb is not None:
            wandb.finish()
        return
    batch_sampler = getattr(loader, "batch_sampler", None)
    torch.save(
        _v3_checkpoint_payload(
            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            cfg=cfg, stage=stage, global_step=global_step,
            normalizer_metadata=normalizer_metadata,
            sampler_state=batch_sampler.state_dict() if hasattr(batch_sampler, "state_dict") else None,
        ),
        checkpoint_dir / "final_checkpoint.pth",
    )
    if stage == "v3_stage1_pretrain":
        torch.save(model.action_encoder_export(normalizer_metadata), checkpoint_dir / "v3_action_encoder_only.pth")
    elif stage == "v3_decoder_train":
        torch.save(
            model.encoder_decoder_export(normalizer_metadata),
            checkpoint_dir / "v3_action_representation_with_decoder.pth",
        )
    if wandb_run is not None and wandb is not None:
        wandb.finish()


def main() -> None:
    install_termination_signal_handlers()
    parser = argparse.ArgumentParser(description="Unified DexterousMapping trainer")
    parser.add_argument("--config", "--config_path", dest="config", required=True, help="YAML config path")
    parser.add_argument(
        "--method",
        choices=["baseline_direct_action", "v2_latent_action", "v3_action_representation"],
        default=None,
    )
    parser.add_argument(
        "--stage",
        choices=[
            "stage1_pretrain", "stage2_latent_policy", "legacy_stage1", "legacy_stage2", "legacy_stage3",
            "v3_stage1_pretrain", "v3_decoder_train", "v3_stage2_latent_flow",
        ],
        default=None,
    )
    parser.add_argument("--dry-run", action="store_true", help="Build and validate without training")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--checkpoint_dir", default=None, help="Directory for saved training checkpoints")
    parser.add_argument("--resume", default=None, help="从 v2/legacy 训练 checkpoint 恢复训练")
    parser.add_argument("--stage1_checkpoint", default=None, help="Stage-2 初始化用的 Stage-1 checkpoint 路径")
    parser.add_argument(
        "--latent_stats_path",
        default=None,
        help="Override model.latent_codec.statistics_path for V3 Stage-2",
    )
    parser.add_argument(
        "--trust_legacy_stage1_checkpoint_normalizer",
        "--trust-legacy-stage1-checkpoint-normalizer",
        action="store_true",
        help=(
            "允许加载缺少 action_normalizer metadata 的旧 Stage-1 checkpoint。"
            "仅在确认该 checkpoint 与当前 data.statistics_path 使用同一套 action normalizer 时使用"
        ),
    )
    parser.add_argument("--dataloader_num_workers", type=int, default=None)
    parser.add_argument("--batch-size-override", "--batch_size_override", type=int, default=0)
    parser.add_argument(
        "--calibration-steps", type=int, default=0,
        help="Run a short real training trial, write calibration JSON, and skip checkpoints",
    )
    parser.add_argument("--calibration-output", default=None)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument(
        "--no_wandb", "--no-wandb", action="store_true",
        help="Disable Weights & Biases even when the config enables it",
    )
    parser.add_argument("--wandb_project", default=None)
    parser.add_argument("--wandb_run_name", default=None)
    parser.add_argument("--wandb_init_timeout", type=int, default=None, help="WandB init timeout in seconds")
    parser.add_argument("--log_dir", default=None, help="Directory for terminal training logs")
    parser.add_argument("--no_log_file", action="store_true", help="Do not mirror terminal output to logs/")
    args = parser.parse_args()

    cfg = _merge_cli_experiment_overrides(load_config(args.config), args)
    if args.latent_stats_path:
        cfg.setdefault("model", {}).setdefault("latent_codec", {})[
            "statistics_path"
        ] = args.latent_stats_path
    _apply_runtime_defaults(cfg, args)
    _apply_v3_batch_size_selection(cfg, args)
    validate_experiment_config(cfg)
    experiment = cfg["experiment"]
    method = experiment["method"]
    log_prefix = f"{method}_{experiment['stage']}"
    with tee_terminal_to_log(
        log_dir=args.log_dir,
        prefix=log_prefix,
        enabled=(not args.dry_run and not args.no_log_file),
    ):
        if method == "baseline_direct_action":
            if args.dry_run:
                model = build_model_from_config(cfg)
                print(f"✅ dry-run ok: built baseline {model.__class__.__name__}")
                return
            _dispatch_legacy(cfg, args)
            return

        if method == "v3_action_representation":
            _run_v3_training(cfg, args)
            return

        _run_v2_synthetic_training(cfg, args)


if __name__ == "__main__":
    main()
