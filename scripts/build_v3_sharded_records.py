#!/usr/bin/env python
"""Convert the existing dense V-JEPA cache into self-contained V3 shards."""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, Sequence

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.action_preprocessing import action_normalizer_metadata  # noqa: E402
from dataset.v3.sharded_records import V3ShardWriter, V3ShardedRecordDataset, verify_v3_shard_dataset  # noqa: E402
from dataset.vjepa_feature_cache import stable_json_hash  # noqa: E402
from train.common.config import load_config, validate_experiment_config  # noqa: E402
from train.train import _build_v2_stage1_real_loader  # noqa: E402


class TaskInterleavedIndexSampler(Sampler[int]):
    """Deterministic global order that spreads large tasks across output shards."""

    def __init__(self, records: Sequence[Mapping[str, Any]], *, seed: int, start: int = 0, limit: int = 0):
        self.records = records
        self.seed = int(seed)
        self.start = max(0, int(start))
        self.limit = max(0, int(limit))

    def _order(self) -> Iterator[int]:
        rng = random.Random(self.seed)
        queues: dict[str, deque[int]] = defaultdict(deque)
        for index, record in enumerate(self.records):
            key = f"{record.get('dataset_name', '')}::{record.get('task_id', '')}"
            queues[key].append(index)
        active = list(queues)
        while active:
            rng.shuffle(active)
            next_active = []
            for task in active:
                indices = queues[task]
                yield indices.popleft()
                if indices:
                    next_active.append(task)
            active = next_active

    def __iter__(self) -> Iterator[int]:
        stop = None if self.limit <= 0 else self.start + self.limit
        yield from itertools.islice(self._order(), self.start, stop)

    def __len__(self) -> int:
        remaining = max(0, len(self.records) - self.start)
        return min(remaining, self.limit) if self.limit > 0 else remaining


class IndexedDataset(Dataset):
    """Attach the stable source row used by post-conversion bitwise verification."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        sample = dict(self.dataset[int(index)])
        sample["source_index"] = int(index)
        return sample

    def __getattr__(self, name: str):
        return getattr(self.dataset, name)


def _normalizer_metadata(dataset) -> dict[str, Any]:
    by_dataset = getattr(dataset, "preprocess_stats_by_dataset", None)
    if by_dataset:
        return {"per_dataset": {name: action_normalizer_metadata(stats) for name, stats in by_dataset.items()}}
    stats = getattr(dataset, "preprocess_stats", None)
    return action_normalizer_metadata(stats) if stats else {}


def _batch_samples(batch: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    count = int(batch["demo_action"].shape[0])
    for row in range(count):
        def scalar(name: str, default: int) -> int:
            value = batch.get(name)
            return int(value[row].item()) if isinstance(value, torch.Tensor) else default

        yield {
            "demo_vision_features": batch["demo_vision_features"][row],
            "demo_action": batch["demo_action"][row],
            "valid_mask": batch["valid_mask"][row],
            "vision_attention_mask": batch["vision_attention_mask"][row],
            "camera_valid_mask": batch["camera_valid_mask"][row],
            "dataset_name": batch.get("dataset_names", [""] * count)[row],
            "task_id": batch.get("task_ids", [""] * count)[row],
            "equivalence_id": batch.get("equivalence_ids", [None] * count)[row],
            "episode_index": scalar("episode_index", -1),
            "window_start": scalar("window_start", 0),
            "window_end": scalar("window_end", 30),
            "source_index": scalar("source_index", -1),
        }


def _archive_incompatible_output(
    output: str | Path,
    *,
    expected_identity: str,
) -> Path | None:
    """Atomically preserve a completed/partial shard tree with another identity."""
    root = Path(output).expanduser().resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing_identity = str(manifest.get("cache_identity", ""))
    if existing_identity == str(expected_identity):
        return None

    safe_identity = existing_identity or "unknown"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = root.with_name(f"{root.name}.incompatible-{safe_identity}-{timestamp}")
    archived = base
    suffix = 1
    while archived.exists():
        archived = base.with_name(f"{base.name}-{suffix}")
        suffix += 1
    root.rename(archived)
    print(
        "[v3-shards] archived incompatible output: "
        f"{root} -> {archived} "
        f"({existing_identity or 'missing identity'} != {expected_identity})",
        file=sys.stderr,
    )
    return archived


def build(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    validate_experiment_config(cfg)
    cache_cfg = dict(dict(cfg.get("data", {})).get("visual_feature_cache", {}))
    if not bool(cache_cfg.get("enabled", False)):
        raise ValueError("Shard conversion requires an existing enabled visual_feature_cache")
    cfg = dict(cfg)
    cfg["data"] = dict(cfg.get("data", {}))
    cfg["data"]["sharded_records"] = {
        **dict(cfg["data"].get("sharded_records", {})),
        "enabled": False,
    }
    cfg["training"] = {**dict(cfg.get("training", {})), "batch_size": int(args.load_batch_size)}
    source_loader = _build_v2_stage1_real_loader(
        cfg,
        SimpleNamespace(dataloader_num_workers=0),
        split=args.split,
        shuffle=False,
    )
    dataset = source_loader.dataset
    records = dataset.get_sample_length_records()
    identity = "v3_records_" + stable_json_hash({
        "visual": dict(dict(cfg.get("model", {})).get("v3_encoder", {})).get("visual", {}),
        "temporal_sampling": dict(cfg.get("data", {})).get("temporal_sampling", {}),
        "normalizer": _normalizer_metadata(dataset),
    })
    if args.archive_incompatible:
        _archive_incompatible_output(args.output, expected_identity=identity)
    writer = V3ShardWriter(
        args.output,
        records_per_shard=args.records_per_shard,
        cache_identity=identity,
        action_normalizer=_normalizer_metadata(dataset),
        resume=args.resume,
    )
    remaining_limit = 0
    if args.max_samples > 0:
        remaining_limit = max(0, args.max_samples - writer.resume_sample_count)
        if remaining_limit == 0:
            manifest = writer.finalize()
            print(json.dumps({
                "output": str(Path(args.output).expanduser().resolve()),
                "sample_count": manifest["sample_count"],
                "shard_count": len(manifest["shards"]),
                "cache_identity": manifest["cache_identity"],
                "already_complete": True,
            }, ensure_ascii=False, indent=2))
            return
    sampler = TaskInterleavedIndexSampler(
        records,
        seed=args.seed,
        start=writer.resume_sample_count,
        limit=remaining_limit,
    )
    loader_kwargs: dict[str, Any] = {
        "dataset": IndexedDataset(dataset),
        "batch_size": args.load_batch_size,
        "sampler": sampler,
        "num_workers": args.num_workers,
        "collate_fn": source_loader.collate_fn,
        "pin_memory": False,
    }
    if args.num_workers > 0:
        loader_kwargs.update({"persistent_workers": True, "prefetch_factor": args.prefetch_factor})
    loader = DataLoader(**loader_kwargs)
    converted = writer.resume_sample_count
    target_sample_count = converted + len(sampler)
    for batch in loader:
        for sample in _batch_samples(batch):
            writer.add(sample)
            converted += 1
        if converted % max(args.records_per_shard, 1) == 0:
            print(f"[v3-shards] converted={converted}/{target_sample_count}")
    manifest = writer.finalize()
    print(json.dumps({
        "output": str(Path(args.output).expanduser().resolve()),
        "sample_count": manifest["sample_count"],
        "shard_count": len(manifest["shards"]),
        "cache_identity": manifest["cache_identity"],
    }, ensure_ascii=False, indent=2))


def compare_with_source(args: argparse.Namespace) -> dict[str, int]:
    cfg = load_config(args.config)
    validate_experiment_config(cfg)
    cfg = dict(cfg)
    cfg["data"] = dict(cfg.get("data", {}))
    cfg["data"]["sharded_records"] = {
        **dict(cfg["data"].get("sharded_records", {})),
        "enabled": False,
    }
    cfg["training"] = {**dict(cfg.get("training", {})), "batch_size": 1}
    source_loader = _build_v2_stage1_real_loader(
        cfg, SimpleNamespace(dataloader_num_workers=0), split=args.split, shuffle=False
    )
    source = source_loader.dataset
    sharded = V3ShardedRecordDataset(args.output)
    count = min(max(0, int(args.compare_source_samples)), len(sharded))
    rng = random.Random(args.seed)
    selected = rng.sample(range(len(sharded)), count)
    selected.sort(key=lambda index: (sharded.records[index]["shard_id"], sharded.records[index]["row_id"]))
    tensor_keys = (
        "demo_vision_features", "demo_action", "valid_mask",
        "vision_attention_mask", "camera_valid_mask",
    )
    for index in selected:
        record = sharded.records[index]
        source_index = int(record["source_index"])
        if source_index < 0:
            raise ValueError(f"Shard row {index} has no source_index")
        expected_batch = source_loader.collate_fn([source[source_index]])
        expected = next(_batch_samples(expected_batch))
        actual = sharded[index]
        for key in tensor_keys:
            if not torch.equal(torch.as_tensor(actual[key]), torch.as_tensor(expected[key])):
                raise ValueError(f"Source comparison failed at shard row={index} source={source_index} key={key}")
        for key in ("dataset_name", "task_id", "equivalence_id", "episode_index", "window_start", "window_end"):
            if actual.get(key) != expected.get(key):
                raise ValueError(f"Metadata comparison failed at shard row={index} source={source_index} key={key}")
    return {"source_samples_compared": count}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="train", choices=["train", "val"])
    parser.add_argument("--records-per-shard", type=int, default=1024)
    parser.add_argument("--load-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--archive-incompatible",
        action="store_true",
        help="atomically rename an existing output whose cache identity differs before rebuilding",
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--skip-checksums", action="store_true")
    parser.add_argument("--compare-source-samples", type=int, default=0)
    args = parser.parse_args()
    if args.verify_only:
        result = verify_v3_shard_dataset(args.output, verify_checksums=not args.skip_checksums)
        if args.compare_source_samples > 0:
            result.update(compare_with_source(args))
        print(json.dumps(result, indent=2))
        return
    build(args)


if __name__ == "__main__":
    main()
