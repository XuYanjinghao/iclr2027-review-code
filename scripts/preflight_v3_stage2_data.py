#!/usr/bin/env python3
"""Smoke-test real V3 Stage-2 data, dense cache, and collator contracts."""

from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.common.config import load_config, validate_experiment_config  # noqa: E402
from train.common.runtime_cleanup import shutdown_dataloader  # noqa: E402
from train.train import _build_v2_stage1_real_loader  # noqa: E402


def _validate_batch(
    batch: dict[str, Any],
    *,
    label: str,
    feature_source: str,
    num_cameras: int,
) -> None:
    action = batch.get("future_action")
    action_valid = batch.get("future_valid")
    state = batch.get("actor_state")
    state_valid = batch.get("actor_state_valid_mask")
    if not isinstance(action, torch.Tensor) or action.ndim != 3 or action.shape[1:] != (30, 324):
        raise RuntimeError(f"[{label}] future_action must be [B,30,324]")
    if not isinstance(action_valid, torch.Tensor) or action_valid.shape != action.shape:
        raise RuntimeError(f"[{label}] future_valid must match future_action")
    if not isinstance(state, torch.Tensor) or state.shape != (action.shape[0], 324):
        raise RuntimeError(f"[{label}] actor_state must be [B,324]")
    if not isinstance(state_valid, torch.Tensor) or state_valid.shape != state.shape:
        raise RuntimeError(f"[{label}] actor_state_valid_mask must match actor_state")
    visual_q = batch.get("actor_images_q")
    visual_scale = batch.get("actor_images_scale")
    quantized = isinstance(visual_q, torch.Tensor)
    visual = visual_q if quantized else batch.get("actor_images")
    if not isinstance(visual, torch.Tensor):
        raise RuntimeError(f"[{label}] actor_images/actor_images_q is missing")
    if feature_source in {"precomputed", "dense_cache"}:
        expected = (action.shape[0], num_cameras, 576, 1024)
        if quantized:
            expected_scale = (action.shape[0], num_cameras, 576, 1)
            if visual.dtype != torch.int8:
                raise RuntimeError(
                    f"[{label}] actor_images_q dtype={visual.dtype}, expected torch.int8"
                )
            if not isinstance(visual_scale, torch.Tensor) or tuple(visual_scale.shape) != expected_scale:
                raise RuntimeError(
                    f"[{label}] actor_images_scale={getattr(visual_scale, 'shape', None)}, "
                    f"expected {expected_scale}"
                )
            if visual_scale.dtype != torch.float16:
                raise RuntimeError(
                    f"[{label}] actor_images_scale dtype={visual_scale.dtype}, expected torch.float16"
                )
    else:
        expected = (action.shape[0], 2, num_cameras, 3, 384, 384)
    if tuple(visual.shape) != expected:
        raise RuntimeError(f"[{label}] actor_images={tuple(visual.shape)}, expected {expected}")
    camera_valid = batch.get("actor_camera_valid_mask")
    frame_valid = batch.get("actor_frame_validity")
    if not isinstance(camera_valid, torch.Tensor) or camera_valid.shape != (action.shape[0], num_cameras):
        raise RuntimeError(
            f"[{label}] actor_camera_valid_mask must be [B,{num_cameras}]"
        )
    if not isinstance(frame_valid, torch.Tensor) or frame_valid.shape != (action.shape[0], 2):
        raise RuntimeError(f"[{label}] actor_frame_validity must be [B,2]")
    if not bool(camera_valid.any()) or not bool(frame_valid.any()):
        raise RuntimeError(f"[{label}] visual validity is empty")
    print(
        f"[v3-stage2-data:{label}] PASS action={tuple(action.shape)} "
        f"state={tuple(state.shape)} visual={tuple(visual.shape)} "
        f"visual_dtype={visual.dtype}"
    )


def _validate_each_source(
    loader: Any, *, split: str, feature_source: str, num_cameras: int
) -> None:
    dataset = loader.dataset
    children = list(getattr(dataset, "datasets", []) or [])
    names = list(getattr(dataset, "dataset_names", []) or [])
    cumulative = list(getattr(dataset, "cumulative_sizes", []) or [])
    if not children or len(cumulative) != len(children) + 1:
        _validate_batch(
            next(iter(loader)),
            label=split,
            feature_source=feature_source,
            num_cameras=num_cameras,
        )
        return
    for index, child in enumerate(children):
        if len(child) <= 0:
            raise RuntimeError(f"[{split}] source {names[index] if index < len(names) else index!r} is empty")
        sample = dataset[int(cumulative[index])]
        _validate_batch(
            loader.collate_fn([sample]),
            label=f"{split}:{names[index] if index < len(names) else index}",
            feature_source=feature_source,
            num_cameras=num_cameras,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--splits", nargs="+", choices=["train", "val"], default=["train", "val"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("batch-size must be > 0 and num-workers must be >= 0")

    cfg = copy.deepcopy(load_config(args.config))
    validate_experiment_config(cfg)
    experiment = dict(cfg.get("experiment", {}))
    if experiment.get("method") != "v3_action_representation" or experiment.get("stage") != "v3_stage2_latent_flow":
        raise ValueError("preflight_v3_stage2_data only accepts a V3 Stage-2 config")
    visual_cfg = dict(dict(cfg.get("model", {})).get("actor_visual", {}))
    feature_source = str(visual_cfg.get("feature_source", "raw_video"))
    num_cameras = int(visual_cfg.get("num_cameras", 0))
    cfg.setdefault("training", {})["batch_size"] = int(args.batch_size)
    cfg.setdefault("data", {})["train_loader_batch_size"] = int(args.batch_size)
    cfg["data"]["drop_last"] = False
    loader_args = SimpleNamespace(dataloader_num_workers=int(args.num_workers))
    for split in args.splits:
        loader = None
        try:
            loader = _build_v2_stage1_real_loader(cfg, loader_args, split=split, shuffle=False)
            if not math.isfinite(float(len(loader.dataset))) or len(loader.dataset) <= 0:
                raise RuntimeError(f"[{split}] invalid dataset size: {len(loader.dataset)}")
            _validate_each_source(
                loader,
                split=split,
                feature_source=feature_source,
                num_cameras=num_cameras,
            )
        finally:
            shutdown_dataloader(loader)
    print("[v3-stage2-data] PASS: every source satisfies state/action/cache/collator contracts")


if __name__ == "__main__":
    main()
