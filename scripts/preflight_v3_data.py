#!/usr/bin/env python
"""Strict real-data smoke test for V3 action representation training."""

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


def _configure_preflight_batch(cfg: dict[str, Any], batch_size: int) -> None:
    """Make the copied config internally consistent for a tiny data smoke test."""
    cfg.setdefault("training", {})["batch_size"] = int(batch_size)
    data_cfg = cfg.setdefault("data", {})
    data_cfg["train_loader_batch_size"] = int(batch_size)
    data_cfg["drop_last"] = False

    # These constraints protect real optimizer pools.  A one-sample smoke test
    # validates tensors and source coverage, so enforcing them here is both
    # meaningless and incompatible with drop_last=False.
    data_cfg["siglip_task_diversity"] = {}
    data_cfg["siglip_temporal_diversity"] = {"enabled": False}
    shard_cfg = data_cfg.get("sharded_records")
    if isinstance(shard_cfg, dict):
        shard_cfg["min_unique_tasks_per_batch"] = 0
        shard_cfg["min_unique_task_fraction"] = 0.0
        shard_cfg["strict_task_diversity"] = False


def _configured_sharded_splits(cfg: dict[str, Any]) -> set[str]:
    data_cfg = dict(cfg.get("data", {}))
    shard_cfg = dict(data_cfg.get("sharded_records", {}))
    if not bool(shard_cfg.get("enabled", False)):
        return set()
    sources = [dict(value) for value in shard_cfg.get("sources", [])]
    declarations = sources or [shard_cfg]
    return {
        str(source["split"])
        for source in declarations
        if source.get("split") not in (None, "")
    }


def _validate_v3_batch(
    batch: dict[str, Any],
    *,
    label: str,
    feature_source: str,
    require_visual: bool = True,
) -> None:
    action = batch.get("demo_action")
    validity = batch.get("valid_mask")
    if not isinstance(action, torch.Tensor) or action.ndim != 3 or action.shape[1:] != (30, 324):
        raise RuntimeError(f"[{label}] action must be [B,30,324], got {getattr(action, 'shape', None)}")
    if not isinstance(validity, torch.Tensor) or validity.shape != action.shape:
        raise RuntimeError(f"[{label}] valid_mask must exactly match action")
    if not bool(torch.isfinite(action).all()) or not bool(validity.bool().any()):
        raise RuntimeError(f"[{label}] action contains NaN/Inf or has no valid DoF")
    sources = list(batch.get("action_sources", []))
    if len(sources) != action.shape[0] or any(source != "action" for source in sources):
        raise RuntimeError(f"[{label}] explicit parquet action contract failed: {sources}")
    schemas = list(batch.get("data_schemas", []))
    if len(schemas) != action.shape[0] or any(schema in (None, "") for schema in schemas):
        raise RuntimeError(f"[{label}] missing D324 data_schema marker: {schemas}")

    if not require_visual:
        print(
            f"[v3-data:{label}] PASS action={tuple(action.shape)} visual=disabled "
            f"schemas={sorted(set(str(value) for value in schemas))}"
        )
        return

    visual = batch.get("demo_vision_features")
    visual_q = batch.get("demo_vision_features_q")
    visual_scale = batch.get("demo_vision_features_scale")
    vision_mask = batch.get("vision_attention_mask")
    quantized_visual = isinstance(visual_q, torch.Tensor)
    if not isinstance(vision_mask, torch.Tensor) or (
        not isinstance(visual, torch.Tensor) and not quantized_visual
    ):
        raise RuntimeError(f"[{label}] visual features/mask are missing")
    if feature_source == "raw_video":
        if quantized_visual:
            raise RuntimeError(f"[{label}] raw video cannot use INT8 dense-cache tensors")
        if visual.ndim != 6 or visual.shape[1:] != (4, 1, 3, 384, 384):
            raise RuntimeError(f"[{label}] raw video must be [B,4,1,3,384,384], got {tuple(visual.shape)}")
    elif quantized_visual:
        if visual_q.dtype != torch.int8 or visual_q.ndim != 5 or visual_q.shape[1:] != (1, 2, 576, 1024):
            raise RuntimeError(
                f"[{label}] INT8 dense cache must be [B,1,2,576,1024] int8, "
                f"got {tuple(visual_q.shape)} {visual_q.dtype}"
            )
        if (
            not isinstance(visual_scale, torch.Tensor)
            or visual_scale.dtype != torch.float16
            or visual_scale.shape != (*visual_q.shape[:-1], 1)
            or not bool(torch.isfinite(visual_scale).all())
            or not bool((visual_scale > 0).all())
        ):
            raise RuntimeError(
                f"[{label}] INT8 scale must be positive finite [B,1,2,576,1] FP16, "
                f"got {getattr(visual_scale, 'shape', None)} "
                f"{getattr(visual_scale, 'dtype', None)}"
            )
        visual = visual_q
    elif visual.ndim != 5 or visual.shape[1:] != (1, 2, 576, 1024):
        raise RuntimeError(f"[{label}] dense cache must be [B,1,2,576,1024], got {tuple(visual.shape)}")
    if not bool(vision_mask.bool().any()):
        raise RuntimeError(f"[{label}] visual validity is empty")
    print(
        f"[v3-data:{label}] PASS action={tuple(action.shape)} visual={tuple(visual.shape)} "
        f"schemas={sorted(set(str(value) for value in schemas))}"
    )


def _validate_each_source(
    loader: Any,
    *,
    split: str,
    feature_source: str,
    require_visual: bool,
) -> None:
    dataset = loader.dataset
    children = list(getattr(dataset, "datasets", []) or [])
    names = list(getattr(dataset, "dataset_names", []) or [])
    cumulative = list(getattr(dataset, "cumulative_sizes", []) or [])
    if not children or len(cumulative) != len(children) + 1:
        _validate_v3_batch(
            next(iter(loader)),
            label=split,
            feature_source=feature_source,
            require_visual=require_visual,
        )
        return
    for index, child in enumerate(children):
        source_name = names[index] if index < len(names) else str(index)
        if len(child) <= 0:
            raise RuntimeError(f"[{split}] source {source_name!r} has no samples")
        if hasattr(dataset, "subset_position_for_source_range"):
            subset_position = dataset.subset_position_for_source_range(
                int(cumulative[index]), int(cumulative[index + 1])
            )
            sample = dataset[subset_position]
        else:
            sample = dataset[int(cumulative[index])]
        _validate_v3_batch(
            loader.collate_fn([sample]),
            label=f"{split}:{source_name}",
            feature_source=feature_source,
            require_visual=require_visual,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V3 real action/dense-cache preflight")
    parser.add_argument("--config", required=True)
    parser.add_argument("--splits", nargs="+", choices=["train", "val"], default=["train", "val"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("batch-size must be > 0 and num-workers must be >= 0")
    cfg = copy.deepcopy(load_config(args.config))
    validate_experiment_config(cfg)
    experiment = dict(cfg.get("experiment", {}))
    if experiment.get("method") != "v3_action_representation" or experiment.get("stage") != "v3_stage1_pretrain":
        raise ValueError("preflight_v3_data only accepts a V3 Stage-1 config")
    feature_source = str(dict(dict(cfg["model"])["v3_encoder"])["visual"].get("feature_source", "raw_video"))
    loss_weights = dict(dict(cfg.get("training", {})).get("loss_weights", {}))
    require_visual = float(loss_weights.get("siglip", 1.0)) > 0.0
    _configure_preflight_batch(cfg, args.batch_size)
    configured_sharded_splits = _configured_sharded_splits(cfg)
    loader_args = SimpleNamespace(dataloader_num_workers=int(args.num_workers))
    for split in args.splits:
        if configured_sharded_splits and split not in configured_sharded_splits:
            print(
                f"[v3-data:{split}] SKIP: sharded sources are configured only for "
                f"{sorted(configured_sharded_splits)}"
            )
            continue
        loader = None
        try:
            loader = _build_v2_stage1_real_loader(cfg, loader_args, split=split, shuffle=False)
            if not math.isfinite(float(len(loader.dataset))) or len(loader.dataset) <= 0:
                raise RuntimeError(f"[{split}] invalid dataset size: {len(loader.dataset)}")
            _validate_each_source(
                loader,
                split=split,
                feature_source=feature_source,
                require_visual=require_visual,
            )
        finally:
            shutdown_dataloader(loader)
    print("[v3-data] PASS: every source satisfies explicit-action, shape, schema and visual-cache contracts")


if __name__ == "__main__":
    main()
