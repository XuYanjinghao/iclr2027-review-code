#!/usr/bin/env python
# coding=utf-8
"""
新版 v2 Stage-2 tiny train 启动器。

这个脚本只做三件事：
1. 读取 tiny 控制配置和正式 v2 Stage-2 配置。
2. 生成一份小样本训练用的 resolved YAML。
3. 调用统一训练入口 `python -m train.train`，确保 tiny train 和长训共用同一套代码路径。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import signal
import subprocess
import sys
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_CONDA_ENV = "dex_env"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.common.config_loader import load_config
from train.common.runtime_cleanup import cap_num_workers, install_termination_signal_handlers


def resolve_project_path(path_like: str | Path | None) -> Path | None:
    if path_like is None:
        return None
    path_str = str(path_like).strip()
    if not path_str:
        return None
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def dump_yaml(path: Path, cfg: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as fp:
        yaml.safe_dump(cfg, fp, sort_keys=False, allow_unicode=True)


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)


def task_id_sort_key(task_id: str) -> tuple[int, int | str, int]:
    match = re.match(r"task_C(\d+)_T(\d+)(?:_N(\d+))?$", task_id)
    if match:
        n_value = int(match.group(3)) if match.group(3) is not None else -1
        return (0, int(match.group(1)) * 1_000_000 + int(match.group(2)), n_value)
    return (1, task_id, -1)


def filter_stale_coarse_hoi4d_tasks(task_ids: list[str]) -> list[str]:
    fine_prefixes = set()
    for task_id in task_ids:
        match = re.match(r"task_C(\d+)_T(\d+)_N(\d+)$", task_id)
        if match:
            fine_prefixes.add(f"task_C{match.group(1)}_T{match.group(2)}")
    if not fine_prefixes:
        return task_ids
    return [task_id for task_id in task_ids if task_id not in fine_prefixes]


def discover_task_ids(dataset_path: Path) -> list[str]:
    meta_path = dataset_path / "dataset_meta.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as fp:
            meta = json.load(fp)
        task_ids = [str(item["task_id"]) for item in meta.get("task_list", []) if "task_id" in item]
    else:
        task_ids = [
            child.name
            for child in dataset_path.iterdir()
            if child.is_dir() and child.name.startswith("task_")
        ]
    return filter_stale_coarse_hoi4d_tasks(sorted(task_ids, key=task_id_sort_key))


def iter_stage2_dataset_paths(cfg: dict[str, Any]) -> list[Path]:
    data_cfg = dict(cfg.get("data", {}))
    paths: list[Path] = []

    for path_like in data_cfg.get("dataset_paths", []) or []:
        path = resolve_project_path(path_like)
        if path is not None:
            paths.append(path)

    for group_cfg in data_cfg.get("dataset_groups", []) or []:
        if isinstance(group_cfg, (str, Path)):
            path = resolve_project_path(group_cfg)
            if path is not None:
                paths.append(path)
            continue
        group = dict(group_cfg or {})
        for path_like in group.get("dataset_paths", group.get("paths", [])) or []:
            path = resolve_project_path(path_like)
            if path is not None:
                paths.append(path)

    sources = data_cfg.get("dataset_sources")
    if isinstance(sources, Mapping):
        for source_cfg in sources.values():
            source = dict(source_cfg or {})
            for path_like in source.get("dataset_paths", source.get("paths", [])) or []:
                path = resolve_project_path(path_like)
                if path is not None:
                    paths.append(path)

    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def build_task_filter(cfg: dict[str, Any], tasks_per_dataset: int) -> list[str] | None:
    if tasks_per_dataset <= 0:
        return None

    selected: list[str] = []
    existing_paths = 0
    print("\nTiny task_filter:")
    for dataset_path in iter_stage2_dataset_paths(cfg):
        if not dataset_path.exists():
            print(f"  跳过不存在的数据集: {dataset_path}")
            continue
        task_ids = discover_task_ids(dataset_path)
        keep = task_ids[: min(tasks_per_dataset, len(task_ids))]
        selected.extend(keep)
        existing_paths += 1
        preview = ", ".join(keep[:3]) + (" ..." if len(keep) > 3 else "")
        print(f"  {dataset_path.name}: {len(keep)}/{len(task_ids)} 个任务 [{preview}]")

    if not selected:
        print("  未发现可用任务，保持原配置中的 data.task_filter。")
        return None

    deduped = list(dict.fromkeys(selected))
    deduped.sort(key=task_id_sort_key)
    print(f"  合计: {len(deduped)} 个 task_id，来自 {existing_paths} 个数据集路径")
    return deduped


def read_checkpoint_progress(path: Path | None) -> tuple[int, int]:
    if path is None:
        return 0, 0
    import torch

    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        return 0, 0
    global_step = int(checkpoint.get("global_step", checkpoint.get("steps", 0)) or 0)
    epoch = int(checkpoint.get("epoch", 0) or 0)
    return max(0, global_step), max(0, epoch)


def optional_int(value: Any, default: int) -> int:
    if value is None:
        if default is None:
            raise ValueError("缺少必需的整数配置项")
        return int(default)
    return int(value)


def optional_float(value: Any, default: float | None) -> float | None:
    if value is None:
        return default
    return float(value)


def first_not_none(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [str(value)]
    return [str(item) for item in value]


def build_resolved_stage2_config(
    args: argparse.Namespace,
    tiny_cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    common_cfg = dict(tiny_cfg.get("common", {}))
    stage_cfg = dict(tiny_cfg.get("stage2", {}))
    validation_cfg = dict(stage_cfg.get("validation", {}))

    config_path = resolve_project_path(
        args.stage2_config
        or stage_cfg.get("config_path")
        or "configs/train/v2_stage2_latent_policy.yaml"
    )
    if config_path is None or not config_path.exists():
        raise FileNotFoundError(f"找不到 Stage-2 配置: {config_path}")

    cfg = load_config(config_path)
    cfg = copy.deepcopy(cfg)
    experiment_cfg = dict(cfg.get("experiment", {}))
    experiment_cfg["method"] = "v2_latent_action"
    experiment_cfg["stage"] = "stage2_latent_policy"
    cfg["experiment"] = experiment_cfg

    seed = optional_int(args.seed, common_cfg.get("seed", cfg.get("seed", 42)))
    device = str(args.device or common_cfg.get("device", cfg.get("device", "auto")))
    cfg["seed"] = seed
    cfg["device"] = device

    model_cfg = copy.deepcopy(dict(cfg.get("model", {})))
    data_cfg = copy.deepcopy(dict(cfg.get("data", {})))
    training_cfg = copy.deepcopy(dict(cfg.get("training", {})))
    stage2_train_cfg = copy.deepcopy(dict(training_cfg.get("stage2", {})))

    dataset_groups_override = first_not_none(
        stage_cfg.get("dataset_groups_override"),
        stage_cfg.get("dataset_groups"),
    )
    if dataset_groups_override is not None:
        data_cfg["dataset_groups"] = copy.deepcopy(dataset_groups_override)
        data_cfg.pop("dataset_paths", None)
        data_cfg.pop("dataset_sources", None)

    steps = optional_int(args.steps, first_not_none(stage_cfg.get("steps"), training_cfg.get("max_steps"), 50))
    if steps <= 0:
        raise ValueError("tiny train 的 steps 必须 > 0")

    resume_path = resolve_project_path(
        args.resume_checkpoint
        or args.resume
        or stage_cfg.get("resume_checkpoint")
    )
    resume_step, resume_epoch = read_checkpoint_progress(resume_path)
    target_steps = resume_step + steps if resume_path is not None else steps
    default_epochs = resume_epoch + max(steps, 1) if resume_path is not None else max(steps, 1)
    epochs = optional_int(args.epochs, first_not_none(stage_cfg.get("epochs"), default_epochs))
    if resume_path is not None and epochs <= resume_epoch:
        epochs = resume_epoch + max(steps, 1)

    batch_size = optional_int(
        args.batch_size,
        first_not_none(stage_cfg.get("batch_size"), training_cfg.get("batch_size"), 1),
    )
    grad_accum = optional_int(
        args.gradient_accumulation_steps,
        first_not_none(stage_cfg.get("gradient_accumulation_steps"), 1),
    )
    lr = optional_float(args.lr, stage_cfg.get("lr"))

    training_cfg["batch_size"] = batch_size
    training_cfg["gradient_accumulation_steps"] = max(1, grad_accum)
    training_cfg["max_steps"] = target_steps
    training_cfg["epochs"] = epochs
    training_cfg["save_freq"] = int(stage_cfg.get("save_freq", 0))
    training_cfg["enable_warmup"] = bool(stage_cfg.get("enable_warmup", False))
    training_cfg["warmup_steps"] = int(stage_cfg.get("warmup_steps", 0))
    training_cfg["lr_schedule"] = str(stage_cfg.get("lr_schedule", training_cfg.get("lr_schedule", "constant")))
    if "loss_weights" in stage_cfg:
        training_cfg["loss_weights"] = {
            **dict(training_cfg.get("loss_weights", {})),
            **dict(stage_cfg.get("loss_weights", {})),
        }
    if "progress_leave" in stage_cfg:
        training_cfg["progress_leave"] = bool(stage_cfg["progress_leave"])
    step_profiler_cfg = {
        **dict(training_cfg.get("step_profiler", {})),
        **dict(stage_cfg.get("step_profiler", {})),
    }
    if "step_profiler_enabled" in stage_cfg:
        step_profiler_cfg["enabled"] = bool(stage_cfg.get("step_profiler_enabled", False))
    training_cfg["step_profiler"] = step_profiler_cfg
    if lr is not None:
        training_cfg["base_lr"] = lr

    val_every_steps = int(stage_cfg.get("val_every_steps", validation_cfg.get("val_every_steps", 0)) or 0)
    val_every_epochs = int(stage_cfg.get("val_every_epochs", validation_cfg.get("val_every_epochs", 0)) or 0)
    if val_every_steps > 0:
        training_cfg["val_every_unit"] = "steps"
        training_cfg["val_every"] = val_every_steps
    elif val_every_epochs > 0:
        training_cfg["val_every_unit"] = "epochs"
        training_cfg["val_every"] = val_every_epochs
    else:
        training_cfg["val_every_unit"] = "final"
        training_cfg["val_every"] = 0
    val_max_batches_override = first_not_none(
        args.val_max_batches,
        stage_cfg.get("val_max_batches"),
        validation_cfg.get("val_max_batches"),
    )
    if val_max_batches_override is not None:
        training_cfg["val_max_batches"] = int(val_max_batches_override)

    stage1_checkpoint = resolve_project_path(
        args.stage1_checkpoint
        or stage_cfg.get("stage1_checkpoint_override")
        or stage_cfg.get("stage1_checkpoint")
    )
    init_checkpoint = resolve_project_path(args.init_checkpoint or stage_cfg.get("init_checkpoint"))

    if stage1_checkpoint is not None:
        stage2_train_cfg["stage1_checkpoint"] = str(stage1_checkpoint)
    if init_checkpoint is not None:
        stage2_train_cfg["init_checkpoint"] = str(init_checkpoint)
    else:
        stage2_train_cfg.pop("init_checkpoint", None)
    if resume_path is not None:
        stage2_train_cfg["resume_checkpoint"] = str(resume_path)
    else:
        stage2_train_cfg.pop("resume_checkpoint", None)
        training_cfg.pop("resume_checkpoint", None)

    training_cfg["stage2"] = stage2_train_cfg

    tasks_per_dataset = optional_int(
        args.tasks_per_dataset,
        first_not_none(common_cfg.get("tasks_per_dataset"), stage_cfg.get("tasks_per_dataset"), 1),
    )
    if not args.synthetic:
        explicit_task_filter = first_not_none(
            stage_cfg.get("task_filter_override"),
            stage_cfg.get("task_filter"),
            common_cfg.get("task_filter"),
        )
        if explicit_task_filter:
            data_cfg["task_filter"] = normalize_string_list(explicit_task_filter)
            print("\nTiny task_filter:")
            print(f"  使用手动指定任务: {data_cfg['task_filter']}")
        else:
            task_filter = build_task_filter({"data": data_cfg}, tasks_per_dataset)
            if task_filter is not None:
                data_cfg["task_filter"] = task_filter

    sample_mode = str(args.sample_mode or common_cfg.get("sample_mode", "first")).strip().lower()
    max_train_combinations_raw = first_not_none(
        args.max_train_combinations,
        stage_cfg.get("max_train_combinations"),
        stage_cfg.get("num_train_samples"),
    )
    max_val_combinations_raw = first_not_none(
        args.max_val_combinations,
        first_not_none(
            stage_cfg.get("max_val_combinations"),
            validation_cfg.get("num_val_samples"),
            stage_cfg.get("num_val_samples"),
        ),
    )
    max_train_combinations = (
        int(max_train_combinations_raw)
        if max_train_combinations_raw is not None
        else None
    )
    max_val_combinations = (
        int(max_val_combinations_raw)
        if max_val_combinations_raw is not None
        else None
    )
    if max_train_combinations is not None or max_val_combinations is not None:
        tiny_subset_cfg: dict[str, Any] = {
            "enabled": True,
            "sample_mode": sample_mode,
        }
        if max_train_combinations is not None:
            tiny_subset_cfg["max_train_combinations"] = max_train_combinations
        if max_val_combinations is not None:
            tiny_subset_cfg["max_val_combinations"] = max_val_combinations
        if "repeat_train_combinations" in stage_cfg:
            tiny_subset_cfg["repeat_train_combinations"] = int(stage_cfg["repeat_train_combinations"])
        data_cfg["tiny_subset"] = tiny_subset_cfg
    else:
        data_cfg.pop("tiny_subset", None)
    data_cfg["drop_last"] = False
    actor_stride_override = first_not_none(
        args.actor_stride,
        stage_cfg.get("actor_stride"),
        common_cfg.get("actor_stride"),
    )
    if actor_stride_override is not None:
        data_cfg["actor_stride"] = max(0, int(actor_stride_override))
    if "augmentation" in stage_cfg:
        data_cfg["augmentation"] = {
            **dict(data_cfg.get("augmentation", {})),
            **dict(stage_cfg.get("augmentation", {})),
        }
    if "augmentation_enabled" in stage_cfg:
        augmentation_cfg = dict(data_cfg.get("augmentation", {}))
        augmentation_cfg["enabled"] = bool(stage_cfg["augmentation_enabled"])
        data_cfg["augmentation"] = augmentation_cfg
    max_num_workers = stage_cfg.get("max_num_workers")
    train_num_workers = cap_num_workers(
        int(args.num_workers if args.num_workers is not None else stage_cfg.get("num_workers", 0)),
        max_num_workers,
        label="[tiny_overfit:train]",
    )
    if args.val_num_workers is not None:
        val_num_workers = int(args.val_num_workers)
    else:
        val_num_workers = int(stage_cfg.get("val_num_workers", 0))
    val_num_workers = cap_num_workers(
        val_num_workers,
        stage_cfg.get("val_max_num_workers", max_num_workers),
        label="[tiny_overfit:val]",
    )
    data_cfg["num_workers"] = train_num_workers
    data_cfg["val_num_workers"] = val_num_workers
    data_cfg["persistent_workers"] = bool(stage_cfg.get("persistent_workers", train_num_workers > 0))
    data_cfg["val_persistent_workers"] = bool(stage_cfg.get("val_persistent_workers", False))
    data_cfg["pin_memory"] = bool(stage_cfg.get("pin_memory", data_cfg.get("pin_memory", True)))
    data_cfg["preload_to_memory"] = bool(stage_cfg.get("preload_to_memory", False))
    for key in (
        "prefetch_factor",
        "val_prefetch_factor",
        "video_decode_threads",
        "video_cache_size",
        "episode_cache_size",
        "parquet_cache_size",
    ):
        if key in stage_cfg:
            data_cfg[key] = int(stage_cfg[key])
    if "multiprocessing_context" in stage_cfg:
        data_cfg["multiprocessing_context"] = str(stage_cfg["multiprocessing_context"])

    sequence_packing_cfg = {
        **dict(data_cfg.get("sequence_packing", {})),
        **dict(stage_cfg.get("sequence_packing", {})),
    }
    sequence_packing_cfg["enabled"] = bool(sequence_packing_cfg.get("enabled", False))
    data_cfg["sequence_packing"] = sequence_packing_cfg

    accumulation_mixing_cfg = {
        **dict(data_cfg.get("accumulation_mixing", {})),
        **dict(stage_cfg.get("accumulation_mixing", {})),
    }
    accumulation_mixing_cfg["enabled"] = bool(accumulation_mixing_cfg.get("enabled", False))
    data_cfg["accumulation_mixing"] = accumulation_mixing_cfg

    synthetic_cfg = dict(data_cfg.get("synthetic", {}))
    synthetic_cfg["enabled"] = bool(args.synthetic or stage_cfg.get("synthetic", synthetic_cfg.get("enabled", False)))
    if "synthetic_batch_size" in stage_cfg:
        synthetic_cfg["batch_size"] = int(stage_cfg["synthetic_batch_size"])
    data_cfg["synthetic"] = synthetic_cfg

    disabled_visual_token_pooling = False
    visual_cache_cfg = dict(data_cfg.get("visual_feature_cache", {}))
    if (
        bool(visual_cache_cfg.get("enabled", False))
        and str(visual_cache_cfg.get("format", "")).lower() == "pooled"
    ):
        intent_cfg = copy.deepcopy(dict(model_cfg.get("intent_encoder", {})))
        visual_encoder_cfg = copy.deepcopy(dict(intent_cfg.get("visual_encoder", {})))
        pooling_cfg = copy.deepcopy(dict(visual_encoder_cfg.get("visual_token_pooling", {})))
        if (
            str(visual_encoder_cfg.get("feature_source", "precomputed")).lower() == "precomputed"
            and bool(pooling_cfg.get("enabled", False))
        ):
            # pooled cache 已经在预计算阶段完成空间池化，训练时不能再按 patch 网格池化一次。
            pooling_cfg["enabled"] = False
            visual_encoder_cfg["visual_token_pooling"] = pooling_cfg
            intent_cfg["visual_encoder"] = visual_encoder_cfg
            model_cfg["intent_encoder"] = intent_cfg
            disabled_visual_token_pooling = True

    cfg["model"] = model_cfg
    cfg["data"] = data_cfg
    cfg["training"] = training_cfg

    run_tag = str(stage_cfg.get("run_tag") or datetime.now().strftime("tiny_v2_stage2_%Y%m%d_%H%M%S"))
    output_dir = resolve_project_path(args.output_dir or stage_cfg.get("output_dir") or f"outputs/tinytrain/{run_tag}")
    checkpoint_dir = resolve_project_path(
        args.checkpoint_dir
        or stage_cfg.get("checkpoint_dir")
        or f"checkpoints/tinytrain/{run_tag}"
    )
    log_dir = resolve_project_path(args.log_dir or stage_cfg.get("log_dir") or "logs/tinytrain")
    assert output_dir is not None and checkpoint_dir is not None and log_dir is not None

    run_info = {
        "config_path": str(config_path),
        "output_dir": str(output_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "log_dir": str(log_dir),
        "steps": steps,
        "target_steps": target_steps,
        "resume_start_step": resume_step,
        "resume_epoch": resume_epoch,
        "epochs": epochs,
        "batch_size": batch_size,
        "gradient_accumulation_steps": max(1, grad_accum),
        "tasks_per_dataset": tasks_per_dataset,
        "max_train_combinations": max_train_combinations,
        "max_val_combinations": max_val_combinations,
        "repeat_train_combinations": int(stage_cfg.get("repeat_train_combinations", 1)),
        "sample_mode": sample_mode,
        "actor_stride": int(data_cfg.get("actor_stride", 0)),
        "task_filter": list(data_cfg.get("task_filter", [])),
        "dataset_groups": copy.deepcopy(data_cfg.get("dataset_groups", [])),
        "device": device,
        "seed": seed,
        "num_workers": train_num_workers,
        "val_num_workers": val_num_workers,
        "pin_memory": bool(data_cfg["pin_memory"]),
        "prefetch_factor": data_cfg.get("prefetch_factor"),
        "val_prefetch_factor": data_cfg.get("val_prefetch_factor"),
        "multiprocessing_context": data_cfg.get("multiprocessing_context"),
        "max_num_workers": max_num_workers,
        "video_decode_threads": data_cfg.get("video_decode_threads"),
        "video_cache_size": data_cfg.get("video_cache_size"),
        "episode_cache_size": data_cfg.get("episode_cache_size"),
        "parquet_cache_size": data_cfg.get("parquet_cache_size"),
        "disabled_visual_token_pooling": disabled_visual_token_pooling,
        "stage1_checkpoint": str(stage1_checkpoint) if stage1_checkpoint else None,
        "init_checkpoint": str(init_checkpoint) if init_checkpoint else None,
        "resume_checkpoint": str(resume_path) if resume_path else None,
        "synthetic": synthetic_cfg["enabled"],
    }
    return cfg, run_info


def build_train_command(
    args: argparse.Namespace,
    tiny_cfg: dict[str, Any],
    resolved_config_path: Path,
    run_info: dict[str, Any],
) -> tuple[list[str], dict[str, str]]:
    wandb_cfg = dict(tiny_cfg.get("wandb", {}))
    stage_cfg = dict(tiny_cfg.get("stage2", {}))
    use_wandb = bool(wandb_cfg.get("enabled", False))
    if args.use_wandb is True:
        use_wandb = True
    if args.no_wandb:
        use_wandb = False
    wandb_mode = str(args.wandb_mode or wandb_cfg.get("mode", "online"))
    if wandb_mode == "disabled":
        use_wandb = False

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "train.train",
        "--config",
        str(resolved_config_path),
        "--output_dir",
        str(run_info["output_dir"]),
        "--checkpoint_dir",
        str(run_info["checkpoint_dir"]),
        "--log_dir",
        str(run_info["log_dir"]),
        "--dataloader_num_workers",
        str(int(run_info["num_workers"])),
    ]
    if args.dry_run:
        cmd.extend(["--dry-run", "--no_log_file"])
    if use_wandb:
        cmd.append("--use_wandb")
        cmd.extend([
            "--wandb_project",
            str(args.wandb_project or wandb_cfg.get("project", "dexterous-tiny-overfit")),
            "--wandb_run_name",
            str(args.wandb_run_name or f"tiny_v2_stage2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
        ])

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    if wandb_mode:
        env["WANDB_MODE"] = wandb_mode
    return cmd, env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行新版 v2 Stage-2 tiny train。")
    parser.add_argument("--stage", choices=["stage2", "stage1", "both"], default="stage2")
    parser.add_argument("--tiny_config", type=Path, default=PROJECT_ROOT / "configs" / "train" / "tiny_overfit_config.yaml")
    parser.add_argument("--stage2_config", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--checkpoint_dir", type=Path, default=None)
    parser.add_argument("--log_dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--tasks_per_dataset", type=int, default=None)
    parser.add_argument("--actor_stride", type=int, default=None)
    parser.add_argument("--max_train_combinations", type=int, default=None)
    parser.add_argument("--max_val_combinations", type=int, default=None)
    parser.add_argument("--val_max_batches", type=int, default=None)
    parser.add_argument("--sample_mode", choices=["first", "random"], default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--val_num_workers", type=int, default=None)
    parser.add_argument("--stage1_checkpoint", type=Path, default=None)
    parser.add_argument("--init_checkpoint", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--resume_checkpoint", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true", help="使用随机张量 smoke，不访问真实数据。")
    parser.add_argument("--dry_run", action="store_true", help="只构建模型和配置，不进入训练循环。")
    parser.add_argument("--print_config_only", action="store_true", help="只写 resolved 配置，不启动训练。")
    parser.add_argument("--use_wandb", action="store_true", default=None)
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--wandb_mode", type=str, default=None)
    return parser.parse_args()


def main() -> int:
    install_termination_signal_handlers()
    args = parse_args()
    if args.stage != "stage2":
        raise SystemExit("新版 tiny_overfit.py 目前只支持 --stage stage2。")
    if not args.tiny_config.exists():
        raise FileNotFoundError(f"找不到 tiny 配置: {args.tiny_config}")

    conda_env = os.environ.get("CONDA_DEFAULT_ENV")
    if conda_env and conda_env != EXPECTED_CONDA_ENV:
        print(f"⚠️ 当前 Conda 环境是 {conda_env}，建议使用 {EXPECTED_CONDA_ENV}。")

    tiny_cfg = load_config(args.tiny_config)
    resolved_cfg, run_info = build_resolved_stage2_config(args, tiny_cfg)

    output_dir = ensure_dir(Path(run_info["output_dir"]))
    ensure_dir(Path(run_info["checkpoint_dir"]))
    ensure_dir(Path(run_info["log_dir"]))
    resolved_config_path = output_dir / "resolved_tiny_stage2_config.yaml"
    metadata_path = output_dir / "tiny_stage2_run_info.json"
    dump_yaml(resolved_config_path, resolved_cfg)
    dump_json(metadata_path, run_info)

    print("\n" + "=" * 80)
    print("v2 Stage-2 Tiny Train")
    print("=" * 80)
    print(f"Resolved 配置: {resolved_config_path}")
    print(f"运行信息: {metadata_path}")
    print(f"输出目录: {run_info['output_dir']}")
    print(f"Checkpoint 目录: {run_info['checkpoint_dir']}")
    print(f"steps: {run_info['steps']} -> target_steps: {run_info['target_steps']}")
    print(
        f"tiny combinations: train={run_info['max_train_combinations']}, "
        f"val={run_info['max_val_combinations']}, "
        f"repeat_train={run_info['repeat_train_combinations']}, "
        f"actor_stride={run_info['actor_stride']}"
    )
    if run_info.get("task_filter"):
        print(f"task_filter: {run_info['task_filter']}")
    print(
        f"DataLoader: train_workers={run_info['num_workers']}, "
        f"val_workers={run_info['val_num_workers']}, "
        f"prefetch={run_info['prefetch_factor']}/{run_info['val_prefetch_factor']}, "
        f"mp_context={run_info['multiprocessing_context'] or 'default'}, "
        f"decode_threads={run_info['video_decode_threads']}, "
        f"cache(video/episode/parquet)="
        f"{run_info['video_cache_size']}/{run_info['episode_cache_size']}/{run_info['parquet_cache_size']}, "
        f"pin_memory={run_info['pin_memory']}"
    )
    if run_info.get("disabled_visual_token_pooling"):
        print("Visual pooling: 已检测到 pooled cache，resolved 配置中已关闭二次 visual_token_pooling")
    print(f"Stage-1 checkpoint: {run_info['stage1_checkpoint'] or '<from base config / none>'}")
    print(f"Init checkpoint: {run_info['init_checkpoint'] or '<none>'}")
    print(f"Resume checkpoint: {run_info['resume_checkpoint'] or '<none>'}")
    print("=" * 80)

    if args.print_config_only:
        print("已按要求只生成配置，不启动训练。")
        return 0

    cmd, env = build_train_command(args, tiny_cfg, resolved_config_path, run_info)
    print("运行命令:")
    print(" ".join(str(item) for item in cmd))
    print("=" * 80)
    process = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, start_new_session=True)
    try:
        return int(process.wait())
    except KeyboardInterrupt:
        print("\n收到中断信号，正在终止 tiny train 子进程组...")
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=15)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            print("子进程组未及时退出，发送 SIGKILL。")
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
