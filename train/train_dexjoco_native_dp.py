#!/usr/bin/env python3
"""Train the isolated DexJoCo DP-T baseline in native raw46/raw44 space."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dexjoco_native_dp_dataset import DexJoCoNativeDPDataCollator, DexJoCoNativeDPDataset
from dataset.dexjoco_latent_dp_dataset import (
    DexJoCoLatentDPDataset,
    fit_or_load_latent_normalizer,
    validate_latent_normalizer,
)
from dataset.latent_dp_cache_config import resolve_latent_dp_precompute_config
from models.baselines.dexjoco_dp import DexJoCoDiffusionTransformerPolicy
from models.baselines.dexjoco_latent_dp import DexJoCoLatentDiffusionTransformerPolicy
from train.common.config_loader import load_config
from train.train_dexjoco_dp import (
    ExponentialMovingAverage,
    _configure_worker_threads,
    _device_from_config,
    _resolve_dataset_groups,
    _resolve_path,
    _seed_everything,
    _worker_init_fn,
)


def validate_config(cfg):
    experiment, model, data = cfg["experiment"], cfg["model"], cfg["data"]
    method = str(experiment.get("method"))
    if method not in {"dexjoco_dp_t_native44", "dexjoco_dp_t_native44_latent"}:
        raise ValueError(
            "native trainer requires experiment.method=dexjoco_dp_t_native44 "
            "or dexjoco_dp_t_native44_latent"
        )
    if experiment.get("visual_pretraining") != "none":
        raise ValueError("native DexJoCo DP must train visual encoders from scratch")
    if int(model.get("action_dim", 0)) != 44 or int(model.get("proprio_dim", 0)) != 46:
        raise ValueError("native DexJoCo DP requires action_dim=44 and proprio_dim=46")
    if data.get("representation") != "dexjoco_native_raw46_raw44":
        raise ValueError("data.representation must be dexjoco_native_raw46_raw44")
    if method == "dexjoco_dp_t_native44_latent":
        if str(model.get("diffusion_target")) != "stage1_latent":
            raise ValueError("latent native DP requires model.diffusion_target=stage1_latent")
        if int(model.get("latent_dim", 0)) <= 0 or int(model.get("latent_horizon", 0)) <= 0:
            raise ValueError("model.latent_dim and model.latent_horizon must be positive")
        forbidden = {"intent_encoder", "condition_adapters", "latent_dit_policy", "flow_matching"}
        leaked = sorted(forbidden.intersection(model))
        if leaked:
            raise ValueError(f"standalone latent DP contains V2-only model keys: {leaked}")
        if not isinstance(data.get("latent_cache"), dict):
            raise ValueError("latent native DP requires data.latent_cache")


def _is_latent(cfg):
    return cfg["experiment"].get("method") == "dexjoco_dp_t_native44_latent"


def build_model(cfg):
    if _is_latent(cfg):
        return DexJoCoLatentDiffusionTransformerPolicy(cfg["model"])
    return DexJoCoDiffusionTransformerPolicy(cfg["model"])


def build_dataset(cfg):
    model, data = cfg["model"], cfg["data"]
    dataset_cls = DexJoCoLatentDPDataset if _is_latent(cfg) else DexJoCoNativeDPDataset
    prediction_horizon = (
        int(model["latent_horizon"]) if _is_latent(cfg) else int(model["prediction_horizon"])
    )
    return dataset_cls(
        dataset_paths=[], dataset_sources=_resolve_dataset_groups(data), min_episode_frames=2,
        pred_horizon=prediction_horizon, context_frames=0, sparse_sample_rate=1,
        image_size=int(model["image_size"]), split="train", val_ratio=float(data.get("val_ratio", 0)),
        preload_to_memory=False, augment=False,
        statistics_path=data["source_d324_action_statistics_path"],
        state_statistics_path=data["source_d324_state_statistics_path"],
        shuffle_combinations=True, actor_stride=int(data.get("actor_stride", 1)),
        allow_self_combination=True, future_wrist_target_mode="absolute",
        action_normalizer_representation="absolute_d324", pair_mode="actor_window_fixed_intent",
        actor_history_frames=int(model["observation_horizon"]) - 1,
        actor_visual_precompute="cached_vjepa", target_visual_frames=1, load_target_visual=False,
        task_match_key="dataset_task_id", temporal_sampling={"enabled": False},
        camera_names=list(data["camera_names"]), visual_feature_cache={"enabled": False},
        stage1_latent_cache={"enabled": False}, compact_combinations=True, video_cache_size=0,
        parquet_cache_size=8, episode_cache_size=2, dp_state_cache_size=0,
        video_decode_threads=1, required_data_schema=data.get("required_data_schema"),
    )


def save_checkpoint(
    path, model, ema, optimizer, scheduler, step, cfg, *, latent_normalizer=None
):
    checkpoint_format = (
        "dexjoco_dp_t_native44_latent_v1" if _is_latent(cfg) else "dexjoco_dp_t_native44_v1"
    )
    payload = {"format": checkpoint_format, "step": step, "model": model.state_dict(),
               "ema_model": ema.model.state_dict(), "optimizer": optimizer.state_dict(),
               "scheduler": scheduler.state_dict(), "config": dict(cfg)}
    if latent_normalizer is not None:
        payload["latent_normalizer"] = dict(latent_normalizer)
    torch.save(payload, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prepare-data-only", action="store_true")
    parser.add_argument(
        "--data-preflight",
        action="store_true",
        help="load one real actor-only batch, validate its contract, then exit",
    )
    parser.add_argument("--preflight-batch-size", type=int, default=2)
    parser.add_argument("--preflight-num-workers", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    validate_config(cfg)
    if args.data_preflight and not _is_latent(cfg):
        raise ValueError("--data-preflight is only defined for the standalone latent DP route")
    _seed_everything(int(cfg.get("seed", 42)))
    if args.dry_run:
        model = build_model(cfg)
        print(json.dumps({"method": cfg["experiment"]["method"], "action_dim": 44, "proprio_dim": 46,
                          "diffusion_target": cfg["model"].get("diffusion_target", "action"),
                          "intent_conditioning": False,
                          "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                          "frozen_parameters": sum(p.numel() for p in model.parameters() if not p.requires_grad)}, indent=2))
        return
    dataset = build_dataset(cfg)
    data = cfg["data"]
    d324_cache = _resolve_path(data["source_d324_replay_cache_dir"])
    native_cache = _resolve_path(data["native_replay_cache_dir"])
    dataset.prepare_native_replay_cache(d324_cache, native_cache, rebuild=bool(data.get("rebuild_native_cache", False)),
                                        allegro_model_path=data.get("allegro_model_path"))
    namespace = None
    latent_normalizer = None
    if _is_latent(cfg):
        latent_cfg = dict(data["latent_cache"])
        cache_root = Path(_resolve_path(latent_cfg["cache_dir"]))
        _, namespace = resolve_latent_dp_precompute_config(
            cfg,
            project_root=PROJECT_ROOT,
        )
        cache_root = cache_root / "by_encoder" / namespace
        print(
            f"[dexjoco-latent-dp] resolved encoder cache namespace: {namespace}",
            flush=True,
        )
        normalization_cfg = dict(data.get("latent_normalization", {}))
        if not bool(normalization_cfg.get("enabled", False)):
            raise ValueError(
                "standalone latent DDPM requires data.latent_normalization.enabled=true"
            )
        configured_statistics_path = normalization_cfg.get("statistics_path")
        latent_statistics_path = (
            Path(_resolve_path(configured_statistics_path))
            if configured_statistics_path
            else Path(_resolve_path(cfg["runtime"]["output_dir"])) / "latent_normalizer.json"
        )
        latent_normalizer = fit_or_load_latent_normalizer(
            cache_root,
            split="train",
            latent_dim=int(cfg["model"]["latent_dim"]),
            statistics_path=latent_statistics_path,
            force=bool(normalization_cfg.get("refit", False)),
            std_floor=float(normalization_cfg.get("std_floor", 1e-6)),
        )
        data["latent_normalization"] = {
            **normalization_cfg,
            "statistics_path": str(latent_statistics_path.resolve()),
            "manifest_sha256": latent_normalizer["manifest_sha256"],
        }
        cfg["data"] = data
        dataset.attach_latent_targets(
            cache_dir=cache_root,
            latent_horizon=int(cfg["model"]["latent_horizon"]),
            latent_dim=int(cfg["model"]["latent_dim"]),
            cache_version=int(latent_cfg.get("required_cache_version", 0)),
            semantics_signature=str(latent_cfg.get("semantics_signature", "")),
            latent_normalizer=latent_normalizer,
        )
    if args.prepare_data_only:
        print(json.dumps({"native_replay_cache": native_cache, "state_dim": 46, "action_dim": 44}, indent=2))
        return
    workers = (
        int(args.preflight_num_workers)
        if args.data_preflight
        else int(data.get("num_workers", 8))
    )
    batch_size = (
        int(args.preflight_batch_size)
        if args.data_preflight
        else int(cfg["training"]["batch_size"])
    )
    if batch_size <= 0 or workers < 0:
        raise ValueError("DataLoader batch size must be positive and num_workers non-negative")
    _configure_worker_threads(data)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=workers, pin_memory=bool(data.get("pin_memory", True)),
        persistent_workers=workers > 0, prefetch_factor=int(data.get("prefetch_factor", 2)) if workers else None,
        multiprocessing_context=str(data.get("multiprocessing_context", "fork")) if workers else None,
        collate_fn=DexJoCoNativeDPDataCollator(), worker_init_fn=_worker_init_fn,
    )
    iterator = iter(loader)
    if args.data_preflight:
        batch = next(iterator)
        expected = {
            "images": (batch_size, int(cfg["model"]["observation_horizon"]), 2, 3,
                       int(cfg["model"]["image_size"]), int(cfg["model"]["image_size"])),
            "proprio": (batch_size, int(cfg["model"]["observation_horizon"]), 46),
            "action": (batch_size, int(cfg["model"]["latent_horizon"]),
                       int(cfg["model"]["latent_dim"])),
            "action_valid_mask": (batch_size, int(cfg["model"]["latent_horizon"]),
                                  int(cfg["model"]["latent_dim"])),
            "decoded_action": (batch_size, int(cfg["model"]["latent_horizon"]), 44),
            "decoded_action_valid_mask": (
                batch_size, int(cfg["model"]["latent_horizon"]), 44
            ),
        }
        actual = {key: tuple(batch[key].shape) for key in expected}
        mismatches = {
            key: {"actual": actual[key], "expected": shape}
            for key, shape in expected.items()
            if actual[key] != shape
        }
        nonfinite = [key for key in expected if not torch.isfinite(batch[key]).all()]
        if mismatches or nonfinite:
            raise ValueError(
                f"standalone latent DP data preflight failed: "
                f"shape_mismatches={mismatches}, nonfinite={nonfinite}"
            )
        print(json.dumps({
            "status": "PASS",
            "dataset": "actor_only_latent_dp",
            "intent_loaded": False,
            "cache_namespace": namespace,
            "batch_shapes": {key: list(value) for key, value in actual.items()},
        }, indent=2))
        return
    model = build_model(cfg)
    if latent_normalizer is not None:
        model.set_latent_normalizer(latent_normalizer)
    device = _device_from_config(cfg.get("device", "auto"))
    model.to(device)
    train = cfg["training"]
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=float(train["learning_rate"]),
                                  betas=tuple(train.get("betas", [0.9, 0.95])), weight_decay=float(train.get("weight_decay", 0.001)))
    max_steps = int(args.max_steps or train["max_steps"])
    warmup = int(train.get("warmup_steps", 1000))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(s, 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(max_steps - warmup, 1))))
    ema = ExponentialMovingAverage(
        model,
        float(train.get("ema_decay", 0.9999)),
        trainable_only=_is_latent(cfg),
    )
    start_step = 0
    resume_path = args.resume or train.get("resume_checkpoint")
    if resume_path:
        checkpoint = torch.load(_resolve_path(resume_path), map_location="cpu", weights_only=False)
        expected_format = (
            "dexjoco_dp_t_native44_latent_v1" if _is_latent(cfg) else "dexjoco_dp_t_native44_v1"
        )
        if checkpoint.get("format") != expected_format:
            raise ValueError(f"resume checkpoint format must be {expected_format}")
        if _is_latent(cfg):
            resumed_normalizer = validate_latent_normalizer(
                checkpoint.get("latent_normalizer", {}),
                latent_dim=int(cfg["model"]["latent_dim"]),
            )
            if resumed_normalizer.get("manifest_sha256") != latent_normalizer.get("manifest_sha256"):
                raise ValueError("resume checkpoint latent normalizer does not match current cache manifest")
        model.load_state_dict(checkpoint["model"], strict=True)
        ema.model.load_state_dict(checkpoint["ema_model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_step = int(checkpoint["step"])
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_prefix = str(cfg["runtime"].get("run_name_prefix", cfg["experiment"]["method"]))
    output = Path(_resolve_path(cfg["runtime"]["output_dir"])) / f"{run_prefix}_{stamp}"
    checkpoints = Path(_resolve_path(cfg["runtime"]["checkpoint_dir"])) / f"{run_prefix}_{stamp}"
    output.mkdir(parents=True, exist_ok=True); checkpoints.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    model.train()
    for step in range(start_step + 1, max_steps + 1):
        try: batch = next(iterator)
        except StopIteration: iterator = iter(loader); batch = next(iterator)
        losses = model.compute_loss(images=batch["images"].to(device, non_blocking=True),
                                    proprio=batch["proprio"].to(device, non_blocking=True),
                                    action=batch["action"].to(device, non_blocking=True),
                                    action_valid_mask=batch["action_valid_mask"].to(device, non_blocking=True),
                                    **({
                                        "decoded_action": batch["decoded_action"].to(device, non_blocking=True),
                                        "decoded_action_valid_mask": batch["decoded_action_valid_mask"].to(
                                            device, non_blocking=True
                                        ),
                                        "loss_weights": train.get("loss_weights"),
                                    } if _is_latent(cfg) else {}))
        optimizer.zero_grad(set_to_none=True); losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(train.get("grad_clip", 1.0)))
        optimizer.step(); scheduler.step(); ema.update(model)
        if step % int(train.get("log_every", 50)) == 0:
            metrics = {
                key: float(value.detach().cpu())
                for key, value in losses.items()
                if torch.is_tensor(value) and value.numel() == 1
            }
            print(json.dumps({"step": step, **metrics, "lr": optimizer.param_groups[0]["lr"]}), flush=True)
        if step % int(train.get("save_every", 10000)) == 0 or step == max_steps:
            save_checkpoint(
                checkpoints / f"checkpoint_step_{step}.pth",
                model,
                ema,
                optimizer,
                scheduler,
                step,
                cfg,
                latent_normalizer=latent_normalizer,
            )


if __name__ == "__main__":
    main()
