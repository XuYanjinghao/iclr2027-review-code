#!/usr/bin/env python3
"""Convert EgoVerse semantic20 virtual clips to action-only LeRobot tasks.

The semantic dataset reuses parent MP4 files and stores half-open frame bounds
in ``semantic_segments_manifest.jsonl``.  This tool converts each referenced
raw EgoVerse episode to Canonical D324 once, slices it at those exact bounds,
and rebuilds next-state actions at every segment boundary.  It never decodes or
rewrites video.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.converter.canonical_hand_d324 import REPRESENTATION_NAME  # noqa: E402
from dataset.converter.egodex_converter import _RunningStats, _json_value  # noqa: E402
from dataset.converter.egodex_geometry import SCHEMA_NAME  # noqa: E402
from dataset.converter.egoverse_converter import EgoVerseConverter  # noqa: E402


DEFAULT_SOURCE_ROOT = Path(
    "/data/archive/anonymous/egoverse_mecka_human_bimanual_task10"
)
DEFAULT_SEMANTIC_ROOT = Path(
    "/data/archive/anonymous/processed_data/EgoVerse_384_semantic20_v1"
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must contain an object")
            records.append(value)
    return records


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(_json_value(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(_json_value(record), ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _slice_converted_episode(
    converted: Mapping[str, Any],
    segment: Mapping[str, Any],
) -> dict[str, Any]:
    """Slice one canonical episode and enforce segment-local action semantics."""
    start = int(segment["start_frame"])
    end = int(segment["end_frame"])
    source_length = int(converted["num_frames"])
    if not (0 <= start < end <= source_length):
        raise ValueError(
            f"Invalid semantic bounds for {segment.get('segment_id')}: "
            f"[{start}, {end}) outside [0, {source_length})"
        )
    length = end - start
    state = np.asarray(converted["observation.state"])[start:end].copy()
    state_mask = np.asarray(
        converted["observation.state_valid_mask"]
    )[start:end].copy()
    action = np.concatenate([state[1:], state[-1:]], axis=0)
    action_mask = np.concatenate(
        [state_mask[1:], np.zeros_like(state_mask[-1:])], axis=0
    )
    fps = float(segment.get("source_fps", 30.0))
    timestamps = np.arange(length, dtype=np.float32) / fps
    target_indices = np.minimum(
        np.arange(length, dtype=np.int64) + 1, length - 1
    )

    sliced = {
        "episode_id": str(segment["segment_id"]),
        "source_id": str(segment["segment_id"]),
        "task_id": str(segment["task_id"]),
        "num_frames": length,
        "timestamp": timestamps,
        "observation.state": state,
        "observation.state_valid_mask": state_mask,
        "valid_mask": state_mask.copy(),
        "action": action,
        "action_valid_mask": action_mask,
        "camera_pose_world": np.asarray(converted["camera_pose_world"])[start:end],
        "wrist_pose_world": np.asarray(converted["wrist_pose_world"])[start:end],
        "hand_joints_world": np.asarray(converted["hand_joints_world"])[start:end],
        "hand_joint_confidence": np.asarray(
            converted["hand_joint_confidence"]
        )[start:end],
        "action_target_frame_index": target_indices,
        "action_target_timestamp": timestamps[target_indices],
        "canonical_fk_rmse": np.asarray(converted["canonical_fk_rmse"])[start:end],
        "quality_flags": np.asarray(converted["quality_flags"])[start:end],
    }
    parent_metadata = dict(converted.get("episode_metadata") or {})
    parent_metadata.update(
        {
            "source_id": str(segment["source_id"]),
            "segment_id": str(segment["segment_id"]),
            "source_segment_index": int(segment["source_segment_index"]),
            "source_start_frame": start,
            "source_end_frame": end,
            "source_num_frames": int(segment["source_num_frames"]),
            "segment_text": str(segment.get("segment_text", "")),
            "parent_task_description": str(
                segment.get("parent_task_description", "")
            ),
            "annotation_fallback": bool(segment.get("annotation_fallback", False)),
            "virtual_video_file": str(segment["video_file"]),
            "video_frame_interval": "start_inclusive_end_exclusive",
        }
    )
    sliced["episode_metadata"] = parent_metadata
    return sliced


def _task_complete(task_path: Path, expected_segments: list[dict[str, Any]]) -> bool:
    success_path = task_path / "meta" / "_ACTION_SUCCESS.json"
    episodes_path = task_path / "meta" / "episodes.jsonl"
    parquet_path = task_path / "data" / "chunk-000" / "file-000.parquet"
    try:
        success = json.loads(success_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    return (
        parquet_path.is_file()
        and episodes_path.is_file()
        and int(success.get("expected_episodes", -1)) == len(expected_segments)
        and success.get("segment_ids")
        == [str(item["segment_id"]) for item in expected_segments]
        and success.get("representation") == REPRESENTATION_NAME
    )


def _converter(source_root: Path, semantic_root: Path) -> EgoVerseConverter:
    return EgoVerseConverter(
        input_path=str(source_root),
        output_path=str(semantic_root),
        apply_camera_alignment=False,
        apply_augmentation=False,
        target_image_size=384,
        fps=30.0,
        num_workers=1,
        parallel_mode="serial",
        resume=True,
        manifest_name="task_stratified_manifest.csv",
        skip_videos=True,
        convert_videos=False,
        convert_actions=True,
        validation_percent=1,
        split_seed=42,
        confidence_threshold=0.05,
        min_valid_joints=12,
        max_canonical_fk_rmse_m=0.02,
        max_rotation_jump_degrees=90.0,
        canonical_smoothing_window=5,
        checksum_sources=False,
        min_free_gb=0,
    )


def _convert_task(
    source_root: str,
    semantic_root: str,
    task_id: str,
    segments: list[dict[str, Any]],
    source_episodes: dict[str, dict[str, Any]],
    overwrite: bool,
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_root = Path(semantic_root)
    task_path = output_root / task_id
    if not overwrite and _task_complete(task_path, segments):
        return {
            "task_id": task_id,
            "segments": len(segments),
            "frames": sum(int(item["num_frames"]) for item in segments),
            "status": "skipped",
        }

    converter = _converter(Path(source_root), output_root)
    converted_sources: dict[str, dict[str, Any]] = {}
    state_stats = _RunningStats()
    action_stats = _RunningStats()
    tables = []
    episodes_meta = []
    for segment in segments:
        source_id = str(segment["source_id"])
        if source_id not in converted_sources:
            converted_sources[source_id] = converter.convert_episode(
                source_episodes[source_id], task_id
            )
        sliced = _slice_converted_episode(converted_sources[source_id], segment)
        episode_index = int(segment["episode_index"])
        tables.append(converter._episode_table(sliced, episode_index))
        state_stats.update(sliced["observation.state"])
        action_stats.update(sliced["action"])
        episodes_meta.append(
            {
                "episode_index": episode_index,
                "episode_id": str(segment["segment_id"]),
                "source_id": source_id,
                "segment_id": str(segment["segment_id"]),
                "num_frames": int(segment["num_frames"]),
                "task_id": task_id,
                "camera_names": ["first_person"],
                "action_semantics": "next_observation_state",
                "video_file": str(segment["video_file"]),
                "video_start_frame": int(segment["start_frame"]),
                "video_end_frame": int(segment["end_frame"]),
                "episode_metadata": sliced["episode_metadata"],
                "parquet_shard": "file-000.parquet",
            }
        )

    data_dir = task_path / "data" / "chunk-000"
    meta_dir = task_path / "meta"
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    final_parquet = data_dir / "file-000.parquet"
    temporary_parquet = data_dir / "file-000.tmp.parquet"
    if temporary_parquet.exists():
        temporary_parquet.unlink()
    table = pa.concat_tables(tables)
    pq.write_table(table, temporary_parquet, compression="zstd")
    os.replace(temporary_parquet, final_parquet)
    _atomic_jsonl(meta_dir / "episodes.jsonl", episodes_meta)
    _atomic_jsonl(
        meta_dir / "conversion_manifest.jsonl",
        (
            {
                "status": "complete",
                "source_id": item["source_id"],
                "segment_id": item["segment_id"],
                "episode_index": item["episode_index"],
                "parquet_shard": item["parquet_shard"],
            }
            for item in episodes_meta
        ),
    )
    converter._save_task_metadata(
        task_path,
        task_id,
        episodes_meta,
        state_stats,
        action_stats,
        completed=True,
        expected_episodes=len(segments),
    )
    info_path = meta_dir / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info.update(
        {
            "source_dataset": "EgoVerse_semantic20",
            "video_storage": "virtual_parent_mp4_segments",
            "video_frame_interval": "start_inclusive_end_exclusive",
        }
    )
    _atomic_json(info_path, info)
    _atomic_json(
        meta_dir / "_ACTION_SUCCESS.json",
        {
            "task_id": task_id,
            "expected_episodes": len(segments),
            "total_frames": sum(int(item["num_frames"]) for item in segments),
            "data_schema": SCHEMA_NAME,
            "representation": REPRESENTATION_NAME,
            "segment_ids": [str(item["segment_id"]) for item in segments],
            "completed_at": datetime.now().isoformat(timespec="seconds"),
        },
    )
    return {
        "task_id": task_id,
        "segments": len(segments),
        "frames": sum(int(item["num_frames"]) for item in segments),
        "source_episodes": len(converted_sources),
        "status": "converted",
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--semantic-root", type=Path, default=DEFAULT_SEMANTIC_ROOT)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest_path = args.semantic_root / "semantic_segments_manifest.jsonl"
    records = _read_jsonl(manifest_path)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_task[str(record["task_id"])].append(record)
    for task_records in by_task.values():
        task_records.sort(key=lambda item: int(item["episode_index"]))
    task_items = sorted(by_task.items())
    if args.max_tasks > 0:
        task_items = task_items[: args.max_tasks]

    planner = _converter(args.source_root, args.semantic_root)
    source_episodes = {
        str(episode["source_id"]): episode
        for episodes in planner.identify_tasks().values()
        for episode in episodes
    }
    requested_sources = {str(item["source_id"]) for _, items in task_items for item in items}
    missing = sorted(requested_sources.difference(source_episodes))
    if missing:
        raise RuntimeError(
            f"Semantic manifest references {len(missing)} missing source episodes: "
            + ", ".join(missing[:10])
        )

    print(
        f"[semantic action-only] tasks={len(task_items)} "
        f"segments={sum(len(items) for _, items in task_items)} "
        f"sources={len(requested_sources)} workers={args.workers}",
        flush=True,
    )
    summaries: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(
                _convert_task,
                str(args.source_root),
                str(args.semantic_root),
                task_id,
                segments,
                {str(item["source_id"]): source_episodes[str(item["source_id"])] for item in segments},
                bool(args.overwrite),
            ): task_id
            for task_id, segments in task_items
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            summary = future.result()
            summaries.append(summary)
            if completed % 25 == 0 or completed == len(futures):
                converted = sum(item["status"] == "converted" for item in summaries)
                print(
                    f"[semantic action-only] {completed}/{len(futures)} "
                    f"converted={converted} skipped={completed - converted}",
                    flush=True,
                )

    full_run = args.max_tasks <= 0
    if full_run:
        actions_manifest = []
        for record in records:
            enriched = dict(record)
            enriched.update(
                {
                    "action_task_path": str(args.semantic_root / str(record["task_id"])),
                    "action_episode_index": int(record["episode_index"]),
                    "action_schema": SCHEMA_NAME,
                    "action_representation": REPRESENTATION_NAME,
                    "action_semantics": "next_observation_state",
                }
            )
            actions_manifest.append(enriched)
        _atomic_jsonl(args.semantic_root / "semantic_actions_manifest.jsonl", actions_manifest)
        summary = {
            "mode": "semantic_action_only",
            "tasks": len(task_items),
            "segments": len(records),
            "frames": sum(int(item["num_frames"]) for item in records),
            "source_episodes": len(requested_sources),
            "data_schema": SCHEMA_NAME,
            "representation": REPRESENTATION_NAME,
            "action_semantics": "next_observation_state",
            "video_storage": "virtual_parent_mp4_segments",
            "completed_at": datetime.now().isoformat(timespec="seconds"),
        }
        _atomic_json(args.semantic_root / "action_conversion_meta.json", summary)
        _atomic_json(args.semantic_root / "_ACTION_SUCCESS.json", summary)


if __name__ == "__main__":
    main()
