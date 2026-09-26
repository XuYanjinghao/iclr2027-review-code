#!/usr/bin/env python3
"""Convert complete EgoVerse hybrid trajectories to full-episode D324 actions.

The hybrid download already contains official MP4 files and non-image Zarr
trajectory arrays.  Videos are reused from ``video_only_conversion_manifest``;
this tool writes only Canonical D324 parquet/meta records.  Every source episode
remains intact and no semantic or fixed-duration splitting is performed.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.converter.canonical_hand_d324 import REPRESENTATION_NAME
from dataset.converter.egodex_geometry import SCHEMA_NAME
from dataset.converter.egoverse_converter import EgoVerseConverter
from scripts.convert_egoverse_hybrid_videos import _safe_task_ids


DEFAULT_INPUT = Path("/data/archive/anonymous/egoverse_human_hybrid")
DEFAULT_OUTPUT = Path(
    "/data/archive/anonymous/processed_data/EgoVerse_human_hybrid_384_video_v1"
)


class HybridEgoVerseConverter(EgoVerseConverter):
    """Use official hybrid MP4 metadata while reusing the D324 converter."""

    def convert_episode(self, episode_info: dict[str, Any], task_id: str) -> dict[str, Any]:
        converted = super().convert_episode(episode_info, task_id)
        metadata = dict(converted.get("episode_metadata") or {})
        metadata["source_dataset"] = "EgoVerse_human_hybrid"
        metadata["video_source"] = {
            "storage": "official_hybrid_mp4",
            "path": str(episode_info["source_video"]),
            "width": 640,
            "height": 360,
            "fps": 30.0,
            "num_frames": int(converted["num_frames"]),
        }
        metadata["converted_video_file"] = str(episode_info["_existing_video_file"])
        metadata["semantic_split"] = False
        converted["episode_metadata"] = metadata
        return converted


_WORKER_CONVERTER: HybridEgoVerseConverter | None = None


def _converter_kwargs(input_root: Path, output_root: Path) -> dict[str, Any]:
    return {
        "input_path": str(input_root),
        "output_path": str(output_root),
        "apply_camera_alignment": False,
        "apply_augmentation": False,
        "target_image_size": 384,
        "fps": 30.0,
        "num_workers": 1,
        "worker_device": "cpu",
        "parallel_mode": "serial",
        "resume": True,
        "manifest_name": "all_human_hybrid_manifest.csv",
        "skip_videos": True,
        "convert_videos": False,
        "convert_actions": True,
        "video_manifest_name": "video_only_conversion_manifest.jsonl",
        # Preserve the earlier action/meta tree under _legacy_mano_v3 before
        # replacing it with canonical camera-v4 D324. Videos stay in place.
        "archive_legacy_actions": True,
        "validation_percent": 1,
        "split_seed": 42,
        "confidence_threshold": 0.05,
        "min_valid_joints": 12,
        "max_canonical_fk_rmse_m": 0.02,
        "max_rotation_jump_degrees": 90.0,
        "canonical_smoothing_window": 5,
        "checksum_sources": False,
        "min_free_gb": 0,
    }


def _worker(
    kwargs: dict[str, Any],
    task_id: str,
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    global _WORKER_CONVERTER
    if _WORKER_CONVERTER is None:
        _WORKER_CONVERTER = HybridEgoVerseConverter(**kwargs)
    return _WORKER_CONVERTER._convert_task(task_id, episodes)


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"episode_hash", "task", "num_frames"}
    missing = required.difference(rows[0] if rows else {})
    if missing:
        raise ValueError(f"Hybrid manifest is missing columns: {sorted(missing)}")
    if not rows:
        raise ValueError(f"Hybrid manifest is empty: {path}")
    return rows


def build_tasks(
    rows: list[dict[str, str]],
    complete_ids: set[str],
    input_root: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Build jobs with indices assigned from the immutable full manifest."""
    task_ids = _safe_task_ids(str(row["task"]).strip() for row in rows)
    next_index: dict[str, int] = defaultdict(int)
    tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        source_id = str(row["episode_hash"]).strip()
        source_task = str(row["task"]).strip()
        task_id = task_ids[source_task]
        episode_index = next_index[task_id]
        next_index[task_id] += 1
        if source_id not in complete_ids:
            continue
        episode_root = input_root / source_id
        zarr_root = episode_root / "zarr"
        source_video = episode_root / "video.mp4"
        if not (zarr_root / "zarr.json").is_file() or not source_video.is_file():
            raise FileNotFoundError(f"Completed hybrid source is incomplete: {episode_root}")
        tasks[task_id].append(
            {
                "episode_id": source_id,
                "source_id": source_id,
                "task_id": task_id,
                "source_task": source_task,
                "episode_path": str(zarr_root),
                "source_video": str(source_video),
                "manifest_metadata": {
                    key: value for key, value in row.items() if value not in (None, "")
                },
                "hdf5_path": str(zarr_root / "zarr.json"),
                # The inherited metadata/resume contract needs a stable source
                # video stat; the hybrid MP4 replaces images.front_1 metadata.
                "video_path": str(source_video),
                "_output_episode_index": episode_index,
            }
        )
    return dict(sorted(tasks.items()))


def _load_video_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                records[str(record["source_id"])] = record
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid video record at {path}:{line_number}") from exc
    return records


def attach_video_records(
    tasks: Mapping[str, list[dict[str, Any]]],
    records: Mapping[str, Mapping[str, Any]],
    output_root: Path,
) -> None:
    seen: dict[str, dict[int, str]] = defaultdict(dict)
    missing: list[str] = []
    for task_id, episodes in tasks.items():
        for episode in episodes:
            source_id = str(episode["source_id"])
            record = records.get(source_id)
            if record is None:
                missing.append(source_id)
                continue
            if str(record["task_id"]) != task_id:
                raise ValueError(f"Video task mismatch for {source_id}")
            episode_index = int(record["episode_index"])
            if episode_index != int(episode["_output_episode_index"]):
                raise ValueError(f"Video episode index mismatch for {source_id}")
            previous = seen[task_id].get(episode_index)
            if previous is not None and previous != source_id:
                raise ValueError(f"Video episode index collision in {task_id}: {episode_index}")
            seen[task_id][episode_index] = source_id
            relative_video = Path(str(record["video_file"]))
            if relative_video.is_absolute() or ".." in relative_video.parts:
                raise ValueError(f"Unsafe video path for {source_id}: {relative_video}")
            if not (output_root / relative_video).is_file():
                missing.append(source_id)
                continue
            episode["_existing_video_file"] = str(relative_video)
            episode["_existing_video_num_frames"] = int(record["num_frames"])
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} committed videos; examples: {', '.join(missing[:8])}"
        )


def _task_complete(task_path: Path, episodes: list[dict[str, Any]]) -> bool:
    success_path = task_path / "meta" / "_SUCCESS.json"
    episodes_path = task_path / "meta" / "episodes.jsonl"
    try:
        success = json.loads(success_path.read_text(encoding="utf-8"))
        completed_ids = {
            str(json.loads(line)["source_id"])
            for line in episodes_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False
    expected_ids = {str(item["source_id"]) for item in episodes}
    return (
        success.get("data_schema") == SCHEMA_NAME
        and success.get("representation") == REPRESENTATION_NAME
        and int(success.get("expected_episodes", -1)) == len(episodes)
        and completed_ids == expected_ids
    )


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _bounded_results(
    executor: ProcessPoolExecutor,
    items: Iterator[tuple[str, list[dict[str, Any]]]],
    kwargs: dict[str, Any],
    max_pending: int,
):
    pending: dict[Future[dict[str, Any]], str] = {}

    def fill() -> None:
        while len(pending) < max_pending:
            try:
                task_id, episodes = next(items)
            except StopIteration:
                return
            pending[executor.submit(_worker, kwargs, task_id, episodes)] = task_id

    fill()
    while pending:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            task_id = pending.pop(future)
            try:
                yield task_id, future.result(), None
            except Exception as exc:
                yield task_id, None, exc
        fill()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help="Convert only this resolved task id (repeatable).",
    )
    parser.add_argument("--min-free-gb", type=float, default=100.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_root = args.input.expanduser().resolve()
    output_root = args.output.expanduser().resolve()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    free_gb = os.statvfs(output_root).f_bavail * os.statvfs(output_root).f_frsize / 1024**3
    if free_gb < args.min_free_gb:
        raise RuntimeError(f"Only {free_gb:.1f} GiB free; need {args.min_free_gb:.1f} GiB")

    rows = _read_manifest(input_root / "all_human_hybrid_manifest.csv")
    completed_dir = input_root / ".egoverse_state" / "hybrid_completed"
    complete_ids = {entry.name for entry in os.scandir(completed_dir) if entry.is_file()}
    tasks = build_tasks(rows, complete_ids, input_root)
    video_records = _load_video_records(output_root / "video_only_conversion_manifest.jsonl")
    attach_video_records(tasks, video_records, output_root)
    if sum(map(len, tasks.values())) != len(complete_ids):
        raise RuntimeError("Manifest/completion marker mismatch")

    items = list(tasks.items())
    if args.task_id:
        requested = set(map(str, args.task_id))
        unknown = sorted(requested.difference(tasks))
        if unknown:
            raise KeyError(f"Unknown hybrid task ids: {unknown}")
        items = [(task_id, episodes) for task_id, episodes in items if task_id in requested]
    if args.max_tasks > 0:
        items = items[: args.max_tasks]
    already = [(task_id, episodes) for task_id, episodes in items if _task_complete(output_root / task_id, episodes)]
    pending = [(task_id, episodes) for task_id, episodes in items if not _task_complete(output_root / task_id, episodes)]
    # Longest-processing-time-first scheduling prevents very large labels
    # (some contain tens of thousands of episodes) from becoming a serial tail
    # after all small tasks have finished.
    pending.sort(key=lambda item: len(item[1]), reverse=True)
    print(
        f"[hybrid action] tasks={len(items)} episodes={sum(len(x) for _, x in items)} "
        f"already_complete={len(already)} pending_tasks={len(pending)} workers={args.workers}",
        flush=True,
    )

    kwargs = _converter_kwargs(input_root, output_root)
    failures_path = output_root / "hybrid_action_conversion_failures.jsonl"
    converted_tasks = converted_episodes = failed_tasks = 0
    context = multiprocessing.get_context("spawn")
    with failures_path.open("a", encoding="utf-8") as failure_handle:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as executor:
            for completed, (task_id, summary, error) in enumerate(
                _bounded_results(executor, iter(pending), kwargs, max(args.workers * 2, 1)),
                start=1,
            ):
                if error is not None:
                    failed_tasks += 1
                    failure_handle.write(json.dumps({
                        "task_id": task_id,
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "failed_at": datetime.now().isoformat(timespec="seconds"),
                    }, ensure_ascii=False) + "\n")
                    failure_handle.flush()
                    print(f"[hybrid action] FAILED task={task_id}: {type(error).__name__}: {error}", flush=True)
                else:
                    assert summary is not None
                    converted_tasks += 1
                    converted_episodes += int(summary["num_episodes"])
                if completed % 25 == 0 or completed == len(pending):
                    print(
                        f"[hybrid action] {completed}/{len(pending)} "
                        f"converted_tasks={converted_tasks} converted_episodes={converted_episodes} "
                        f"failed_tasks={failed_tasks}",
                        flush=True,
                    )

    full_run = args.max_tasks <= 0 and not args.task_id
    successful_tasks = len(already) + converted_tasks
    summary = {
        "mode": "egoverse_human_hybrid_full_episode_action_only",
        "tasks": len(items),
        "episodes": sum(len(x) for _, x in items),
        "already_complete_tasks": len(already),
        "converted_tasks_this_run": converted_tasks,
        "converted_episodes_this_run": converted_episodes,
        "failed_tasks_this_run": failed_tasks,
        "successful_tasks": successful_tasks,
        "data_schema": SCHEMA_NAME,
        "representation": REPRESENTATION_NAME,
        "action_semantics": "next_observation_state",
        "semantic_split": False,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }
    _atomic_json(output_root / "_HYBRID_ACTION_RUN_SUMMARY.json", summary)
    if full_run and failed_tasks == 0 and successful_tasks == len(items):
        _atomic_json(output_root / "_HYBRID_ACTION_SUCCESS.json", summary)
    return 0 if failed_tasks == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
