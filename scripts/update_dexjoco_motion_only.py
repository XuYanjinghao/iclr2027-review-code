#!/usr/bin/env python3
"""Recompute DexJoCo D324 motion columns in place without touching videos.

The output episode order may differ from the source order because the original
converter supports global parallel scheduling.  This updater therefore uses
``meta/episodes.jsonl`` as the authoritative source-to-output mapping.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dataset.converter.dexjoco_converter import (  # noqa: E402
    DEXJOCO_ACTION_SEMANTICS,
    DEXJOCO_REPRESENTATION,
    SOURCE_SUBSETS,
    TCP_TO_ALLEGRO_PALM_POSITION,
    TCP_TO_ALLEGRO_PALM_QUAT_WXYZ,
    DexJoCoConverter,
    _stack_list_column,
    default_allegro_model_path,
    validate_allegro_model,
)


MOTION_COLUMNS = (
    "observation.state",
    "observation.state_valid_mask",
    "valid_mask",
    "action",
    "action_valid_mask",
)


class StreamingStats:
    def __init__(self, width: int) -> None:
        self.count = 0
        self.total = np.zeros(width, dtype=np.float64)
        self.total_sq = np.zeros(width, dtype=np.float64)
        self.minimum = np.full(width, np.inf, dtype=np.float64)
        self.maximum = np.full(width, -np.inf, dtype=np.float64)

    def update(self, values: np.ndarray) -> None:
        values64 = np.asarray(values, dtype=np.float64)
        self.count += values64.shape[0]
        self.total += values64.sum(axis=0)
        self.total_sq += np.square(values64).sum(axis=0)
        self.minimum = np.minimum(self.minimum, values64.min(axis=0))
        self.maximum = np.maximum(self.maximum, values64.max(axis=0))

    def result(self) -> Dict[str, List[float]]:
        mean = self.total / self.count
        variance = np.maximum(self.total_sq / self.count - np.square(mean), 0.0)
        return {
            "mean": mean.astype(np.float32).tolist(),
            "std": np.sqrt(variance).astype(np.float32).tolist(),
            "min": self.minimum.astype(np.float32).tolist(),
            "max": self.maximum.astype(np.float32).tolist(),
        }


def _list_array(values: np.ndarray) -> pa.ListArray:
    values = np.ascontiguousarray(values, dtype=np.float32)
    offsets = pa.array(
        np.arange(values.shape[0] + 1, dtype=np.int32) * values.shape[1],
        type=pa.int32(),
    )
    flat = pa.array(values.reshape(-1), type=pa.float32())
    return pa.ListArray.from_arrays(offsets, flat)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return sorted(records, key=lambda item: int(item["episode_index"]))


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _atomic_write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _update_json_metadata(task_path: Path, episodes: List[Dict[str, Any]], stats: Dict[str, Any]) -> None:
    for record in episodes:
        record["action_semantics"] = DEXJOCO_ACTION_SEMANTICS
        metadata = record.setdefault("episode_metadata", {})
        metadata["representation"] = DEXJOCO_REPRESENTATION
        metadata["action_semantics"] = DEXJOCO_ACTION_SEMANTICS
    _atomic_write_jsonl(task_path / "meta" / "episodes.jsonl", episodes)

    stats_path = task_path / "meta" / "stats.json"
    old_stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    old_stats.update(stats)
    _atomic_write_json(stats_path, old_stats)

    info_path = task_path / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info.update({
        "representation": DEXJOCO_REPRESENTATION,
        "action_semantics": DEXJOCO_ACTION_SEMANTICS,
        "canonical_hand_order": ["left", "right"],
    })
    _atomic_write_json(info_path, info)


def preflight_task(converter: DexJoCoConverter, task_id: str, source_episodes: List[Dict[str, Any]]) -> None:
    task_path = converter.output_path / task_id
    parquet_path = task_path / "data" / "chunk-000" / "file-000.parquet"
    episodes_path = task_path / "meta" / "episodes.jsonl"
    if not parquet_path.exists() or not episodes_path.exists():
        raise FileNotFoundError(f"Incomplete converted task: {task_path}")
    output_episodes = _read_jsonl(episodes_path)
    source_by_id = {episode["episode_id"]: episode for episode in source_episodes}
    for output_episode in output_episodes:
        episode_id = output_episode["episode_id"]
        if episode_id not in source_by_id:
            raise ValueError(f"{task_id}: output episode is missing from source: {episode_id}")
        source_episode = source_by_id[episode_id]
        source_length = int(source_episode["dataset_to_index"]) - int(source_episode["dataset_from_index"])
        if int(output_episode["num_frames"]) > source_length:
            raise ValueError(f"{task_id}/{episode_id}: output is longer than source")
    metadata = pq.read_metadata(parquet_path)
    expected_rows = sum(int(record["num_frames"]) for record in output_episodes)
    if metadata.num_rows != expected_rows:
        raise ValueError(f"{task_id}: parquet rows={metadata.num_rows}, episode metadata rows={expected_rows}")


def update_task(converter: DexJoCoConverter, task_id: str, source_episodes: List[Dict[str, Any]]) -> Dict[str, int]:
    task_path = converter.output_path / task_id
    parquet_path = task_path / "data" / "chunk-000" / "file-000.parquet"
    episodes_path = task_path / "meta" / "episodes.jsonl"
    if not parquet_path.exists() or not episodes_path.exists():
        raise FileNotFoundError(f"Incomplete converted task: {task_path}")

    output_episodes = _read_jsonl(episodes_path)
    source_by_id = {episode["episode_id"]: episode for episode in source_episodes}
    missing = [record["episode_id"] for record in output_episodes if record["episode_id"] not in source_by_id]
    if missing:
        raise ValueError(f"{task_id}: {len(missing)} output episodes are missing from source, first={missing[0]}")

    base_columns = ["episode_index", "frame_index", "timestamp"]
    table = pq.read_table(parquet_path, columns=base_columns)
    expected_rows = sum(int(record["num_frames"]) for record in output_episodes)
    if table.num_rows != expected_rows:
        raise ValueError(f"{task_id}: parquet rows={table.num_rows}, episode metadata rows={expected_rows}")

    state_chunks: List[pa.Array] = []
    action_chunks: List[pa.Array] = []
    state_mask_chunks: List[pa.Array] = []
    action_mask_chunks: List[pa.Array] = []
    state_stats = StreamingStats(324)
    action_stats = StreamingStats(324)
    row_offset = 0

    for output_episode in output_episodes:
        source_episode = source_by_id[output_episode["episode_id"]]
        length = int(output_episode["num_frames"])
        source_path = Path(source_episode["task_dir"]) / "data" / "chunk-000" / "file-000.parquet"
        source_table = converter._read_task_data_table(source_path)
        start = int(source_episode["dataset_from_index"])
        available = int(source_episode["dataset_to_index"]) - start
        if length > available:
            raise ValueError(
                f"{task_id}/{output_episode['episode_id']}: output length={length} exceeds source={available}"
            )
        state_raw = _stack_list_column(source_table["observation.state"].slice(start, length))
        action_raw = _stack_list_column(source_table["action"].slice(start, length))
        state, action, state_mask, action_mask = converter._convert_raw_arrays(state_raw, action_raw)

        episode_index = np.asarray(table["episode_index"].slice(row_offset, length).to_pylist())
        frame_index = np.asarray(table["frame_index"].slice(row_offset, length).to_pylist())
        expected_episode_index = int(output_episode["episode_index"])
        if not np.all(episode_index == expected_episode_index) or not np.array_equal(frame_index, np.arange(length)):
            raise ValueError(f"{task_id}: output row ordering mismatch at episode {expected_episode_index}")
        row_offset += length

        state_chunks.append(_list_array(state))
        action_chunks.append(_list_array(action))
        state_mask_chunks.append(_list_array(state_mask))
        action_mask_chunks.append(_list_array(action_mask))
        state_stats.update(state)
        action_stats.update(action)

    arrays = {
        "episode_index": table["episode_index"],
        "frame_index": table["frame_index"],
        "timestamp": table["timestamp"],
        "observation.state": pa.chunked_array(state_chunks, type=pa.list_(pa.float32())),
        "observation.state_valid_mask": pa.chunked_array(state_mask_chunks, type=pa.list_(pa.float32())),
        "valid_mask": pa.chunked_array(state_mask_chunks, type=pa.list_(pa.float32())),
        "action": pa.chunked_array(action_chunks, type=pa.list_(pa.float32())),
        "action_valid_mask": pa.chunked_array(action_mask_chunks, type=pa.list_(pa.float32())),
    }
    output_table = pa.table(arrays)
    temp_path = parquet_path.with_name(f".{parquet_path.name}.motion-v3.tmp")
    try:
        pq.write_table(output_table, temp_path)
        check = pq.read_metadata(temp_path)
        if check.num_rows != expected_rows:
            raise ValueError(f"{task_id}: temporary parquet verification failed")
        os.replace(temp_path, parquet_path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise

    _update_json_metadata(
        task_path,
        output_episodes,
        {"observation.state": state_stats.result(), "action": action_stats.result()},
    )
    return {"episodes": len(output_episodes), "frames": expected_rows}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", required=True, type=Path)
    parser.add_argument("--output-path", required=True, type=Path)
    parser.add_argument("--allegro-model-path", type=Path, default=default_allegro_model_path())
    parser.add_argument("--subsets", nargs="+", default=SOURCE_SUBSETS)
    parser.add_argument("--task", action="append", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validate_allegro_model(args.allegro_model_path)
    converter = DexJoCoConverter(
        input_path=str(args.input_path),
        output_path=str(args.output_path),
        allegro_model_path=str(args.allegro_model_path),
        subsets=args.subsets,
        task_filter=args.task,
        skip_videos=True,
        parquet_cache_size=2,
        create_output_dir=False,
    )
    tasks = converter.identify_tasks()
    if not tasks:
        raise ValueError("No DexJoCo source tasks found")

    for task_id, source_episodes in tasks.items():
        preflight_task(converter, task_id, source_episodes)
    print(f"preflight passed: tasks={len(tasks)}", flush=True)

    total_episodes = 0
    total_frames = 0
    for task_id, source_episodes in tasks.items():
        result = update_task(converter, task_id, source_episodes)
        total_episodes += result["episodes"]
        total_frames += result["frames"]
        print(f"updated {task_id}: episodes={result['episodes']} frames={result['frames']}", flush=True)

    dataset_meta_path = args.output_path / "dataset_meta.json"
    if dataset_meta_path.exists():
        dataset_meta = json.loads(dataset_meta_path.read_text())
        conversion_info = dataset_meta.setdefault("conversion_info", {})
        conversion_info.update({
            "source_root_frame": "panda_attachment_site_tcp",
            "d324_root_frame": "allegro_palm",
            "tcp_to_allegro_palm_position": TCP_TO_ALLEGRO_PALM_POSITION.tolist(),
            "tcp_to_allegro_palm_quat_wxyz": TCP_TO_ALLEGRO_PALM_QUAT_WXYZ.tolist(),
            "representation": DEXJOCO_REPRESENTATION,
            "action_semantics": DEXJOCO_ACTION_SEMANTICS,
            "motion_only_update": True,
        })
        _atomic_write_json(dataset_meta_path, dataset_meta)

    print(
        f"complete: tasks={len(tasks)} episodes={total_episodes} frames={total_frames}; "
        "videos were not read or written",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
