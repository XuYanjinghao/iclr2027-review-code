#!/usr/bin/env python
"""Build a deterministic, task-diverse subset made only of complete V3 shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd


INDEX_COLUMNS = (
    "sample_id",
    "source_index",
    "dataset_name",
    "task_id",
    "equivalence_id",
    "episode_index",
    "window_start",
    "window_end",
    "shard_id",
    "row_id",
    "cache_identity",
)


def _sha256(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _complete_shards(frame: pd.DataFrame, records_per_shard: int) -> list[int]:
    grouped = frame.groupby("shard_id", sort=True)["row_id"]
    summary = grouped.agg(["size", "min", "max", "nunique"])
    complete = summary[
        (summary["size"] == records_per_shard)
        & (summary["nunique"] == records_per_shard)
        & (summary["min"] == 0)
        & (summary["max"] == records_per_shard - 1)
    ]
    return [int(value) for value in complete.index]


def _select_shards(
    frame: pd.DataFrame,
    candidates: list[int],
    *,
    count: int,
    seed: int,
) -> list[int]:
    """Greedily cover unseen tasks, then unseen episodes, with seeded tie breaks."""
    if count > len(candidates):
        raise ValueError(f"requested {count} complete shards, only {len(candidates)} are available")

    shard_tasks = {
        int(shard_id): frozenset(group["task_id"].astype(str))
        for shard_id, group in frame[frame["shard_id"].isin(candidates)].groupby("shard_id")
    }
    shard_episodes = {
        int(shard_id): frozenset(
            zip(group["task_id"].astype(str), group["episode_index"].astype(int))
        )
        for shard_id, group in frame[frame["shard_id"].isin(candidates)].groupby("shard_id")
    }
    rng = random.Random(seed)
    tie_break = {shard_id: rng.random() for shard_id in candidates}
    remaining = set(candidates)
    selected: list[int] = []
    covered_tasks: set[str] = set()
    covered_episodes: set[tuple[str, int]] = set()
    while len(selected) < count:
        shard_id = max(
            remaining,
            key=lambda value: (
                len(shard_tasks[value] - covered_tasks),
                len(shard_episodes[value] - covered_episodes),
                len(shard_tasks[value]),
                tie_break[value],
            ),
        )
        selected.append(shard_id)
        remaining.remove(shard_id)
        covered_tasks.update(shard_tasks[shard_id])
        covered_episodes.update(shard_episodes[shard_id])
    return selected


def build(args: argparse.Namespace) -> None:
    source_index = Path(args.source_index).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    metadata_path = output.with_suffix(output.suffix + ".json")
    frame = pd.read_parquet(source_index, columns=list(INDEX_COLUMNS))
    frame = frame[frame["dataset_name"].astype(str) == args.dataset_name].copy()
    if frame.empty:
        raise ValueError(f"source index has no rows for dataset {args.dataset_name!r}")
    identities = sorted(frame["cache_identity"].astype(str).unique())
    if len(identities) != 1:
        raise ValueError(f"expected one cache identity, got {identities}")

    candidates = _complete_shards(frame, args.records_per_shard)
    selected_shards = _select_shards(
        frame,
        candidates,
        count=args.num_shards,
        seed=args.seed,
    )
    subset = frame[frame["shard_id"].astype(int).isin(selected_shards)].copy()
    subset = subset.sort_values(["shard_id", "row_id"], kind="stable").reset_index(drop=True)
    expected_count = args.num_shards * args.records_per_shard
    if len(subset) != expected_count:
        raise RuntimeError(f"subset rows={len(subset)}, expected={expected_count}")
    if subset[["shard_id", "row_id"]].duplicated().any():
        raise RuntimeError("subset contains duplicate shard/row locations")

    task_counts = subset["task_id"].astype(str).value_counts()
    episode_count = int(
        subset[["task_id", "episode_index"]].drop_duplicates().shape[0]
    )
    metadata = {
        "version": 1,
        "selection": "complete_shards_greedy_task_then_episode_coverage",
        "seed": args.seed,
        "source_index": str(source_index),
        "source_index_sha256": _sha256(source_index),
        "dataset_name": args.dataset_name,
        "cache_identity": identities[0],
        "records_per_shard": args.records_per_shard,
        "selected_shards": selected_shards,
        "shard_count": len(selected_shards),
        "sample_count": len(subset),
        "nominal_seconds_per_sample": args.seconds_per_sample,
        "nominal_hours": len(subset) * args.seconds_per_sample / 3600.0,
        "unique_tasks": int(task_counts.size),
        "unique_task_episodes": episode_count,
        "task_counts": {str(key): int(value) for key, value in task_counts.items()},
    }

    if args.verify_only:
        if not output.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"subset is incomplete: {output} / {metadata_path}")
        actual = pd.read_parquet(output, columns=list(INDEX_COLUMNS))
        if not actual.equals(subset):
            raise ValueError("persisted subset differs from deterministic selection")
        persisted = json.loads(metadata_path.read_text(encoding="utf-8"))
        if persisted.get("output_sha256") != _sha256(output):
            raise ValueError("subset parquet checksum mismatch")
        expected_metadata = {**metadata, "output_sha256": persisted["output_sha256"]}
        if persisted != expected_metadata:
            raise ValueError("subset metadata differs from deterministic selection")
        print(json.dumps({**persisted, "output": str(output), "verified": True}, indent=2))
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    metadata_temporary = metadata_path.with_name(f".{metadata_path.name}.tmp-{os.getpid()}")
    try:
        subset.to_parquet(temporary, index=False)
        os.replace(temporary, output)
        metadata["output_sha256"] = _sha256(output)
        metadata_temporary.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(metadata_temporary, metadata_path)
    finally:
        temporary.unlink(missing_ok=True)
        metadata_temporary.unlink(missing_ok=True)
    print(json.dumps({**metadata, "output": str(output)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--records-per-shard", type=int, default=1024)
    parser.add_argument("--seconds-per-sample", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-only", action="store_true")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
