#!/usr/bin/env python
"""Load and collate real v2 samples before committing to a long training run."""

from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.common.config import load_config, validate_experiment_config  # noqa: E402
from train.common.runtime_cleanup import shutdown_dataloader  # noqa: E402
from train.train import (  # noqa: E402
    _build_v2_stage1_real_loader,
    _build_v2_stage2_real_loader,
)


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _walk(value: Any, prefix: str = "batch") -> Iterable[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _walk(child, f"{prefix}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _walk(child, f"{prefix}[{index}]")
    else:
        yield prefix, value


def _validate_batch(batch: Any, *, split: str) -> None:
    tensors: list[tuple[str, torch.Tensor]] = []
    for name, value in _walk(batch):
        if isinstance(value, torch.Tensor):
            tensors.append((name, value))
            if value.numel() == 0:
                raise RuntimeError(f"[{split}] 空 tensor: {name}, shape={tuple(value.shape)}")
            if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                bad = int((~torch.isfinite(value)).sum().item())
                raise RuntimeError(f"[{split}] {name} 含 {bad} 个 NaN/Inf")
    if not tensors:
        raise RuntimeError(f"[{split}] collator 没有返回任何 tensor")

    mask_names = ("attention_mask", "valid_mask", "vision_attention_mask")
    masks = [(name, value) for name, value in tensors if name.endswith(mask_names)]
    if masks and not any(float(mask.to(torch.float32).sum().item()) > 0 for _, mask in masks):
        raise RuntimeError(f"[{split}] 所有 attention/valid mask 均为空")

    print(f"[data-preflight:{split}] tensors={len(tensors)}")
    for name, value in tensors[:24]:
        print(f"  {name}: shape={tuple(value.shape)}, dtype={value.dtype}")
    if len(tensors) > 24:
        print(f"  ... 其余 {len(tensors) - 24} 个 tensor 已省略")


def _validate_stage1_sources(loader: Any, *, split: str) -> None:
    """Read one real sample from every configured source, not only concat index 0."""
    dataset = loader.dataset
    children = list(getattr(dataset, "datasets", []) or [])
    names = list(getattr(dataset, "dataset_names", []) or [])
    cumulative = list(getattr(dataset, "cumulative_sizes", []) or [])
    if not children or len(cumulative) != len(children) + 1:
        return
    for index, child in enumerate(children):
        if len(child) <= 0:
            raise RuntimeError(f"[{split}] 数据源 {names[index]!r} 没有样本")
        source_name = names[index] if index < len(names) else str(index)
        sample = dataset[int(cumulative[index])]
        batch = loader.collate_fn([sample])
        _validate_batch(batch, split=f"{split}:{source_name}")
        print(f"[data-preflight:{split}] source={source_name} PASS")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="v2 真实数据 + cache + collator smoke preflight")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val"],
        default=["train", "val"],
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size 必须 > 0")
    if args.num_workers < 0:
        raise ValueError("--num-workers 必须 >= 0")

    config_path = _resolve_path(args.config)
    cfg = copy.deepcopy(load_config(config_path))
    validate_experiment_config(cfg)
    stage = str(dict(cfg.get("experiment", {})).get("stage"))
    if stage not in {"stage1_pretrain", "stage2_latent_policy"}:
        raise ValueError(f"仅支持 v2 stage1_pretrain/stage2_latent_policy，收到 {stage!r}")
    cfg.setdefault("training", {})["batch_size"] = int(args.batch_size)
    cfg.setdefault("data", {})["drop_last"] = False
    loader_args = SimpleNamespace(dataloader_num_workers=int(args.num_workers))

    print(
        f"[data-preflight] config={config_path}, stage={stage}, "
        f"splits={args.splits}, batch_size={args.batch_size}, workers={args.num_workers}"
    )
    for split in args.splits:
        loader = None
        try:
            if stage == "stage1_pretrain":
                loader = _build_v2_stage1_real_loader(
                    cfg,
                    loader_args,
                    split=split,
                    shuffle=False,
                )
            else:
                loader = _build_v2_stage2_real_loader(
                    cfg,
                    loader_args,
                    split=split,
                    shuffle=False,
                )
            batch = next(iter(loader))
            _validate_batch(batch, split=split)
            if stage == "stage1_pretrain":
                _validate_stage1_sources(loader, split=split)
            dataset_size = len(loader.dataset)
            if not math.isfinite(float(dataset_size)) or dataset_size <= 0:
                raise RuntimeError(f"[{split}] dataset size 非法: {dataset_size}")
            print(f"[data-preflight:{split}] PASS, dataset_size={dataset_size}")
        finally:
            shutdown_dataloader(loader)
    print("[data-preflight] PASS：真实数据读取、离线 cache 和 collator 均正常。")


if __name__ == "__main__":
    main()
