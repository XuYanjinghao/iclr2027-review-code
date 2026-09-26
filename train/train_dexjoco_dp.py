#!/usr/bin/env python3
"""Standalone trainer for the isolated DexJoCo DP-T baseline.

This entrypoint deliberately does not dispatch through ``train/train.py`` and
does not instantiate any existing v2 runner.  Existing experiment methods and
configuration inheritance therefore remain untouched.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dexjoco_dp_dataset import DexJoCoDPDataCollator, DexJoCoDPDataset
from models.baselines.dexjoco_dp import DexJoCoDiffusionTransformerPolicy
from train.common.config_loader import load_config


def _resolve_path(value: str | Path) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path.resolve())


def _resolve_dataset_groups(data_cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for index, raw_group in enumerate(data_cfg.get("dataset_groups", [])):
        group = dict(raw_group)
        paths = group.get("dataset_paths", group.get("paths", []))
        group["dataset_paths"] = [_resolve_path(path) for path in paths]
        group.pop("paths", None)
        group.setdefault("name", f"dexjoco_dp_group_{index}")
        groups.append(group)
    if not groups:
        raise ValueError("data.dataset_groups must contain at least one DexJoCo dataset")
    return groups


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_worker_threads(data_cfg: Mapping[str, Any]) -> None:
    value = str(max(1, int(data_cfg.get("worker_intraop_threads", 1))))
    os.environ["DEX_DP_WORKER_THREADS"] = value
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


def _worker_init_fn(_worker_id: int) -> None:
    threads = max(1, int(os.environ.get("DEX_DP_WORKER_THREADS", "1")))
    torch.set_num_threads(threads)
    try:
        import pyarrow

        pyarrow.set_cpu_count(threads)
        pyarrow.set_io_thread_count(threads)
    except ImportError:
        pass
    try:
        import cv2

        cv2.setNumThreads(0)
    except ImportError:
        pass


def _device_from_config(value: Any) -> torch.device:
    text = str(value or "auto").lower()
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(text)


def validate_config(cfg: Mapping[str, Any]) -> None:
    experiment = dict(cfg.get("experiment", {}))
    if experiment.get("method") != "dexjoco_dp_t":
        raise ValueError("standalone trainer requires experiment.method: dexjoco_dp_t")
    if experiment.get("implementation") != "standalone":
        raise ValueError("DexJoCo DP must declare experiment.implementation: standalone")
    if str(experiment.get("visual_pretraining", "none")).lower() != "none":
        raise ValueError("strict DexJoCo DP baseline does not load visual pretraining")

    model_cfg = dict(cfg.get("model", {}))
    if model_cfg.get("variant") != "transformer":
        raise ValueError("this entrypoint implements the DexJoCo DP-T variant")
    if int(model_cfg.get("observation_horizon", 0)) <= 0:
        raise ValueError("model.observation_horizon must be positive")
    if int(model_cfg.get("prediction_horizon", 0)) <= 0:
        raise ValueError("model.prediction_horizon must be positive")
    if not 0 < int(model_cfg.get("action_horizon", 0)) <= int(
        model_cfg.get("prediction_horizon", 0)
    ):
        raise ValueError("model.action_horizon must be in [1, prediction_horizon]")

    data_cfg = dict(cfg.get("data", {}))
    cameras = list(data_cfg.get("camera_names", []))
    if len(cameras) != int(model_cfg.get("num_cameras", 0)):
        raise ValueError(
            "model.num_cameras must equal len(data.camera_names): "
            f"{model_cfg.get('num_cameras')} != {len(cameras)}"
        )
    representation = dict(data_cfg.get("action_normalizer", {})).get("representation")
    if representation != "absolute_d324":
        raise ValueError("the supplied DexJoCo adapter currently requires absolute_d324")
    forbidden = {
        "intent_encoder",
        "condition_adapters",
        "latent_dit_policy",
        "flow_matching",
        "stage1_checkpoint",
        "task_id_conditioning",
    }
    leaked = sorted(forbidden.intersection(model_cfg))
    if leaked:
        raise ValueError(f"standalone DP config contains v2-only model keys: {leaked}")


def build_dataset(cfg: Mapping[str, Any], *, split: str) -> DexJoCoDPDataset:
    model_cfg = dict(cfg["model"])
    data_cfg = dict(cfg["data"])
    dataset = DexJoCoDPDataset(
        dataset_paths=[],
        dataset_sources=_resolve_dataset_groups(data_cfg),
        min_episode_frames=2,
        pred_horizon=int(model_cfg["prediction_horizon"]),
        context_frames=0,
        sparse_sample_rate=1,
        image_size=int(model_cfg["image_size"]),
        split=split,
        val_ratio=float(data_cfg.get("val_ratio", 0.0)),
        preload_to_memory=False,
        augment=False,
        statistics_path=data_cfg.get("statistics_path"),
        state_statistics_path=data_cfg.get("state_statistics_path"),
        shuffle_combinations=split == "train",
        actor_stride=int(data_cfg.get("actor_stride", 1)),
        allow_self_combination=bool(data_cfg.get("allow_self_combination", True)),
        future_wrist_target_mode=str(data_cfg.get("future_wrist_target_mode", "absolute")),
        action_normalizer_representation=dict(data_cfg["action_normalizer"])["representation"],
        pair_mode=str(data_cfg.get("pair_mode", "actor_window_fixed_intent")),
        actor_history_frames=int(model_cfg["observation_horizon"]) - 1,
        # Compatibility selector only: caches are disabled, so the parent
        # dataset returns raw RGB history rather than precomputed features.
        actor_visual_precompute="cached_vjepa",
        target_visual_frames=1,
        load_target_visual=False,
        task_match_key="dataset_task_id",
        temporal_sampling=dict(data_cfg.get("temporal_sampling", {"enabled": False})),
        camera_names=list(data_cfg["camera_names"]),
        visual_feature_cache={"enabled": False},
        stage1_latent_cache={"enabled": False},
        compact_combinations=True,
        video_cache_size=0,
        parquet_cache_size=8,
        episode_cache_size=2,
        dp_state_cache_size=int(data_cfg.get("episode_state_cache_size", 16)),
        video_decode_threads=1,
        required_data_schema=data_cfg.get("required_data_schema"),
    )
    if len(dataset) == 0:
        raise RuntimeError("DexJoCo DP dataset produced no actor windows")
    return dataset


def build_loader(cfg: Mapping[str, Any], dataset: DexJoCoDPDataset) -> DataLoader:
    data_cfg = dict(cfg["data"])
    training_cfg = dict(cfg["training"])
    num_workers = max(0, int(data_cfg.get("num_workers", 0)))
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": int(training_cfg["batch_size"]),
        "shuffle": True,
        "drop_last": True,
        "num_workers": num_workers,
        "pin_memory": bool(data_cfg.get("pin_memory", torch.cuda.is_available())),
        "collate_fn": DexJoCoDPDataCollator(),
        "worker_init_fn": _worker_init_fn,
    }
    if num_workers:
        _configure_worker_threads(data_cfg)
        kwargs["persistent_workers"] = bool(data_cfg.get("persistent_workers", True))
        kwargs["prefetch_factor"] = int(data_cfg.get("prefetch_factor", 2))
        context = str(data_cfg.get("multiprocessing_context", "fork")).strip().lower()
        if context not in {"fork", "spawn", "forkserver"}:
            raise ValueError("data.multiprocessing_context must be fork, spawn, or forkserver")
        kwargs["multiprocessing_context"] = context
    print(
        "[dexjoco-dp] DataLoader: "
        f"batch_size={kwargs['batch_size']}, num_workers={num_workers}, "
        f"persistent_workers={kwargs.get('persistent_workers', False)}, "
        f"prefetch_factor={kwargs.get('prefetch_factor')}, "
        f"mp_context={kwargs.get('multiprocessing_context', 'none')}, "
        f"worker_threads={data_cfg.get('worker_intraop_threads', 1)}",
        flush=True,
    )
    return DataLoader(**kwargs)


class ExponentialMovingAverage:
    def __init__(
        self,
        model: torch.nn.Module,
        decay: float,
        *,
        trainable_only: bool = False,
    ) -> None:
        self.decay = float(decay)
        self.trainable_only = bool(trainable_only)
        self.trainable_names = {
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        self.model = copy.deepcopy(model).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        source = model.state_dict()
        for name, value in self.model.state_dict().items():
            if self.trainable_only and name not in self.trainable_names:
                continue
            source_value = source[name].detach()
            if value.is_floating_point():
                value.mul_(self.decay).add_(source_value, alpha=1.0 - self.decay)
            else:
                value.copy_(source_value)


def _run_directory(cfg: Mapping[str, Any]) -> tuple[Path, Path]:
    runtime = dict(cfg["runtime"])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = Path(_resolve_path(runtime["output_dir"]))
    checkpoint = Path(_resolve_path(runtime["checkpoint_dir"]))
    if bool(runtime.get("create_run_subdir", True)):
        output = output / f"dexjoco_dp_t_{timestamp}"
        checkpoint = checkpoint / f"dexjoco_dp_t_{timestamp}"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint.mkdir(parents=True, exist_ok=True)
    return output, checkpoint


def _save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    ema: ExponentialMovingAverage,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    cfg: Mapping[str, Any],
) -> None:
    torch.save(
        {
            "format": "dexjoco_dp_t_standalone_v1",
            "step": int(step),
            "model": model.state_dict(),
            "ema_model": ema.model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": dict(cfg),
        },
        path,
    )


def _resume(
    path: str,
    *,
    model: torch.nn.Module,
    ema: ExponentialMovingAverage,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> int:
    checkpoint = torch.load(_resolve_path(path), map_location="cpu")
    if checkpoint.get("format") != "dexjoco_dp_t_standalone_v1":
        raise ValueError("checkpoint is not an isolated DexJoCo DP-T checkpoint")
    model.load_state_dict(checkpoint["model"], strict=True)
    ema.model.load_state_dict(checkpoint["ema_model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    return int(checkpoint["step"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    validate_config(cfg)
    seed = int(cfg.get("seed", 42))
    _seed_everything(seed)
    if args.dry_run:
        device = _device_from_config(cfg.get("device", "auto"))
        model = DexJoCoDiffusionTransformerPolicy(cfg["model"])
        trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            json.dumps(
                {
                    "method": "dexjoco_dp_t",
                    "device": str(device),
                    "trainable_parameters": trainable_parameters,
                    "visual_pretraining": "none",
                    "intent_conditioning": False,
                },
                indent=2,
            )
        )
        return

    dataset = build_dataset(cfg, split="train")
    data_cfg = dict(cfg["data"])
    replay_cache_dir = _resolve_path(
        data_cfg.get(
            "replay_cache_dir",
            "outputs/dexjoco_dp_replay_cache/dexjoco_dp_t_d324",
        )
    )
    dataset.prepare_replay_cache(
        replay_cache_dir,
        rebuild=bool(data_cfg.get("rebuild_replay_cache", False)),
    )
    loader = build_loader(cfg, dataset)
    # Match the repository's proven infra: fork and prefetch workers before a
    # CUDA context, model, optimizer, or EMA exists in the parent process.
    rng_state = torch.get_rng_state()
    loader_iterator = iter(loader)
    torch.set_rng_state(rng_state)

    device = _device_from_config(cfg.get("device", "auto"))
    model = DexJoCoDiffusionTransformerPolicy(cfg["model"])
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        json.dumps(
            {
                "method": "dexjoco_dp_t",
                "device": str(device),
                "trainable_parameters": trainable_parameters,
                "visual_pretraining": "none",
                "intent_conditioning": False,
                "replay_cache": replay_cache_dir,
            },
            indent=2,
        ),
        flush=True,
    )
    model.to(device)
    training_cfg = dict(cfg["training"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        betas=tuple(float(value) for value in training_cfg.get("betas", [0.9, 0.95])),
        weight_decay=float(training_cfg.get("weight_decay", 0.0)),
    )
    max_steps = int(args.max_steps or training_cfg["max_steps"])
    warmup = int(training_cfg.get("warmup_steps", 0))

    def lr_multiplier(step: int) -> float:
        if warmup and step < warmup:
            return max(step, 1) / warmup
        progress = (step - warmup) / max(max_steps - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    ema = ExponentialMovingAverage(model, float(training_cfg.get("ema_decay", 0.9999)))
    start_step = 0
    resume_path = args.resume or training_cfg.get("resume_checkpoint")
    if resume_path:
        start_step = _resume(
            str(resume_path),
            model=model,
            ema=ema,
            optimizer=optimizer,
            scheduler=scheduler,
        )

    output_dir, checkpoint_dir = _run_directory(cfg)
    (output_dir / "resolved_config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log_every = max(1, int(training_cfg.get("log_every", 50)))
    save_every = max(1, int(training_cfg.get("save_every", 10_000)))
    grad_clip = float(training_cfg.get("grad_clip", 1.0))
    model.train()
    step = start_step
    last_step_finished = time.perf_counter()
    while step < max_steps:
        try:
            batch = next(loader_iterator)
        except StopIteration:
            loader_iterator = iter(loader)
            batch = next(loader_iterator)
        data_seconds = time.perf_counter() - last_step_finished
        step_started = time.perf_counter()
        if step < max_steps:
            images = batch["images"].to(device, non_blocking=True)
            proprio = batch["proprio"].to(device, non_blocking=True)
            action = batch["action"].to(device, non_blocking=True)
            action_mask = batch["action_valid_mask"].to(device, non_blocking=True)
            losses = model.compute_loss(
                images=images,
                proprio=proprio,
                action=action,
                action_valid_mask=action_mask,
            )
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            step += 1
            if step % log_every == 0:
                compute_seconds = time.perf_counter() - step_started
                print(
                    json.dumps(
                        {
                            "step": step,
                            "loss": float(losses["loss"].detach().cpu()),
                            "lr": float(optimizer.param_groups[0]["lr"]),
                            "data_seconds": round(data_seconds, 4),
                            "compute_seconds": round(compute_seconds, 4),
                        }
                    ),
                    flush=True,
                )
            if step % save_every == 0 or step == max_steps:
                _save_checkpoint(
                    checkpoint_dir / f"checkpoint_step_{step}.pth",
                    model=model,
                    ema=ema,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    cfg=cfg,
                )
            last_step_finished = time.perf_counter()


if __name__ == "__main__":
    main()
