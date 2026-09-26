#!/usr/bin/env python3
"""Precompute physical D324 episodes as native raw44 SQLite rows."""

from __future__ import annotations

import argparse
import copy
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.universal_raw52 import d324_to_universal_raw52  # noqa: E402
from dataset.native_action_cache import NativeActionCacheWriter, initialize_native_action_cache  # noqa: E402
from dex_runtime.windows_local.d324_adapter import D324AdapterConfig, DexJoCoD324Adapter  # noqa: E402
from train.common.config_loader import load_config  # noqa: E402
from train.train import _build_v2_stage1_real_loader  # noqa: E402


_WORKER_ADAPTER = None


class PhysicalEpisodeDataset(Dataset):
    def __init__(self, records, *, allegro_model_path=None):
        self.records = records
        self.allegro_model_path = allegro_model_path

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        global _WORKER_ADAPTER
        dataset_name, task_id, task_dataset, episode = self.records[index]
        if str(dataset_name).lower() == "dexjoco" and _WORKER_ADAPTER is None:
            _WORKER_ADAPTER = DexJoCoD324Adapter(
                D324AdapterConfig(
                    hand_qpos_source="allegro_fk",
                    allegro_model_path=self.allegro_model_path,
                )
            )
        if _WORKER_ADAPTER is not None:
            _WORKER_ADAPTER.reset()
        d324, d324_mask = task_dataset.load_raw_action_episode(episode)
        action, mask = d324_to_universal_raw52(
            d324,
            d324_mask,
            dataset_name=dataset_name,
            allegro_model_path=self.allegro_model_path,
            adapter=_WORKER_ADAPTER,
        )
        return (
            (str(dataset_name), str(task_id), int(episode["episode_index"])),
            action,
            mask,
        )


def _identity_collate(items):
    return items


def _physical_records(native_dataset):
    combined = native_dataset.dataset
    records = []
    for dataset_name, source_dataset in zip(combined.dataset_names, combined.datasets):
        for task_id, task_dataset in source_dataset.task_datasets.items():
            records.extend(
                (dataset_name, task_id, task_dataset, episode)
                for episode in task_dataset.source_episodes
            )
    return records


def _filter_cached_records(records, cache_path):
    connection = sqlite3.connect(f"file:{cache_path}?mode=ro", uri=True, timeout=60.0)
    try:
        cached = set(
            connection.execute(
                "SELECT dataset_name, task_id, episode_index FROM native_episodes"
            )
        )
    finally:
        connection.close()
    if not cached:
        return records
    pending = [
        record
        for record in records
        if (str(record[0]), str(record[1]), int(record[3]["episode_index"])) not in cached
    ]
    print(f"[native-cache] resume cached={len(records) - len(pending)} pending={len(pending)}")
    return pending


def precompute_split(cfg, *, split, cache_path, workers, batch_size, max_episodes=None):
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("data", {})["require_native_action_cache"] = False
    args = SimpleNamespace(dataloader_num_workers=0)
    source_loader = _build_v2_stage1_real_loader(cfg, args, split=split, shuffle=False)
    records = _physical_records(source_loader.dataset)
    full_record_count = len(records)
    limited = max_episodes is not None and 0 < int(max_episodes) < full_record_count
    if max_episodes is not None and max_episodes > 0:
        records = records[: int(max_episodes)]
    total_records = len(records)
    records = _filter_cached_records(records, cache_path)
    print(
        f"[native-cache] split={split} physical_episodes={total_records} "
        f"pending={len(records)}"
    )
    if not records:
        writer = NativeActionCacheWriter(cache_path)
        try:
            if not limited:
                writer.set_metadata(f"complete:{split}", str(total_records))
        finally:
            writer.close()
        return
    loader = DataLoader(
        PhysicalEpisodeDataset(
            records,
            allegro_model_path=cfg.get("data", {}).get("allegro_model_path"),
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers > 0 else None,
        multiprocessing_context="fork" if workers > 0 else None,
        collate_fn=_identity_collate,
        in_order=False,
    )
    iterator = iter(loader)
    writer = NativeActionCacheWriter(cache_path)
    try:
        for batch in tqdm(iterator, total=len(loader), desc=f"native-cache:{split}"):
            writer.put_many(batch)
        if not limited:
            writer.set_metadata(f"complete:{split}", str(total_records))
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache-path", default=None)
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=("train", "val"))
    parser.add_argument("--num-workers", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(Path(args.config).expanduser().resolve())
    configured = args.cache_path or cfg.get("data", {}).get("native_action_cache_path")
    if not configured:
        raise ValueError("native action cache path is required")
    cache_path = initialize_native_action_cache(configured)
    print(json.dumps({"cache_path": str(cache_path), "splits": args.splits}, indent=2))
    for split in args.splits:
        precompute_split(
            cfg,
            split=split,
            cache_path=cache_path,
            workers=max(0, args.num_workers),
            batch_size=max(1, args.batch_size),
            max_episodes=args.max_episodes,
        )


if __name__ == "__main__":
    main()
