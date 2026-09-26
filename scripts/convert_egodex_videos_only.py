"""Convert only EgoDex videos by reusing the existing EgoDex converter.

This entrypoint deliberately does not run ``convert_episode`` or
``convert_dataset``: those methods include MANO fitting and action/parquet
generation.  Video probing, frame alignment, crop parameters, and encoding are
delegated to the existing ``EgoDexConverter`` implementation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "conversion" / "egodex_conversion_part1_part3.yaml"
VIDEO_KEY = "observation.images.first_person"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert EgoDex MP4 files only, reusing EgoDexConverter's existing "
            "probe/alignment/crop/encode implementation."
        )
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Existing EgoDex conversion YAML config.",
    )
    parser.add_argument("--input", help="Override the EgoDex input path.")
    parser.add_argument("--output", help="Override the EgoDex output path.")
    parser.add_argument("--num-workers", type=int, help="Concurrent ffmpeg jobs.")
    parser.add_argument("--start-from-task", help="Start at this task name.")
    parser.add_argument(
        "--max-episodes-per-task",
        type=int,
        help="Optional per-task limit, useful for a smoke test.",
    )
    parser.add_argument(
        "--max-frames-per-episode",
        type=int,
        help="Optional frame limit, useful for a smoke test.",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        help="Override the config's output free-space safety threshold.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reuse already valid output videos (default: value from config).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run discovery and print counts without encoding.",
    )
    return parser.parse_args()


def build_converter(cli: argparse.Namespace) -> Any:
    # Delay project imports so ``--help`` works even outside the project env.
    from dataset.converter.convert_all_datasets import (
        DATASET_SPECS,
        DEFAULT_OPTIONS,
        _normalize_merged_options,
        build_converter_kwargs,
        load_config_file,
        parse_path_overrides,
    )
    from dataset.converter.egodex_converter import EgoDexConverter

    merged = dict(DEFAULT_OPTIONS)
    merged.update(load_config_file(cli.config))
    if cli.input:
        merged["input_path"] = {"EgoDex": cli.input}
    if cli.output:
        merged["output_path"] = {"EgoDex": cli.output}
    if cli.num_workers is not None:
        merged["num_workers"] = cli.num_workers
    if cli.start_from_task is not None:
        merged["start_from_task"] = cli.start_from_task
    if cli.max_episodes_per_task is not None:
        merged["max_episodes_per_task"] = cli.max_episodes_per_task
    if cli.max_frames_per_episode is not None:
        merged["max_frames_per_episode"] = cli.max_frames_per_episode
    if cli.min_free_gb is not None:
        merged["egodex_min_free_gb"] = cli.min_free_gb
    if cli.resume is not None:
        merged["resume"] = cli.resume
    merged["dry_run"] = cli.dry_run
    merged["skip_videos"] = False
    options = argparse.Namespace(**_normalize_merged_options(merged))

    input_overrides = parse_path_overrides(options.input_path)
    output_overrides = parse_path_overrides(options.output_path)
    spec = DATASET_SPECS["EgoDex"]
    input_path = input_overrides.get(
        "EgoDex", Path(options.input_base_dir).expanduser() / spec.input_subdir
    )
    output_path = output_overrides.get(
        "EgoDex", Path(options.output_base_dir).expanduser() / spec.output_subdir
    )
    kwargs = build_converter_kwargs(
        options,
        spec,
        input_path,
        output_path,
        options.start_from_task,
    )
    return EgoDexConverter(**kwargs)


def annotation_frame_count(hdf5_path: Path) -> int:
    """Read only the frame count needed by the original alignment method."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("EgoDex video alignment requires h5py") from exc
    with h5py.File(hdf5_path, "r") as handle:
        return int(handle["transforms/camera"].shape[0])


def valid_existing_video(
    converter: Any,
    source: Path,
    destination: Path,
    expected_frames: int,
) -> bool:
    from dataset.converter.egodex_geometry import probe_video

    if not converter.resume or not destination.is_file():
        return False
    if destination.stat().st_mtime_ns < source.stat().st_mtime_ns:
        return False
    try:
        encoded = probe_video(destination, converter.ffprobe_binary)
    except Exception:
        return False
    return (
        encoded.get("codec_name") == "h264"
        and int(encoded.get("width", -1)) == converter.target_image_size
        and int(encoded.get("height", -1)) == converter.target_image_size
        and (
            encoded.get("num_frames") is None
            or int(encoded["num_frames"]) == expected_frames
        )
    )


def convert_one_video(
    converter: Any,
    task_id: str,
    episode_index: int,
    episode: dict[str, Any],
) -> dict[str, Any]:
    from dataset.converter.egodex_geometry import image_resize_crop_parameters

    source = Path(episode["video_path"])
    annotation_frames = annotation_frame_count(Path(episode["hdf5_path"]))
    video_probe, frame_count, quality_notes = converter._align_video_length(
        source, annotation_frames
    )
    if converter.max_frames_per_episode is not None:
        frame_count = min(frame_count, int(converter.max_frames_per_episode))
    parameters = image_resize_crop_parameters(
        int(video_probe["width"]),
        int(video_probe["height"]),
        converter.target_image_size,
    )
    destination = (
        converter.output_path
        / task_id
        / "videos"
        / "chunk-000"
        / VIDEO_KEY
        / f"file-{episode_index:06d}.mp4"
    )
    skipped = valid_existing_video(converter, source, destination, frame_count)
    if not skipped:
        converter._encode_video(source, destination, frame_count, parameters)
    return {
        "status": "skipped" if skipped else "converted",
        "source_id": episode["source_id"],
        "source_video": str(source),
        "task_id": task_id,
        "episode_index": episode_index,
        "num_frames": frame_count,
        "video_file": str(destination.relative_to(converter.output_path)),
        "quality_notes": quality_notes,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }


def append_manifest(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_manifest_records(path: Path) -> dict[str, dict[str, Any]]:
    """Load the latest successful record for every stable EgoDex source id."""
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                record = json.loads(line)
                source_id = str(record["source_id"])
                video_file = str(record["video_file"])
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"Invalid video-only manifest record at {path}:{line_number}"
                ) from exc
            if record.get("status") in {"converted", "skipped"}:
                record["source_id"] = source_id
                record["video_file"] = video_file
                records[source_id] = record
    return records


def _episode_index_from_video_file(video_file: str) -> int:
    name = Path(video_file).name
    if not name.startswith("file-") or not name.endswith(".mp4"):
        raise ValueError(f"Unexpected EgoDex video filename in manifest: {video_file}")
    try:
        return int(name[len("file-") : -len(".mp4")])
    except ValueError as exc:
        raise ValueError(
            f"Unexpected EgoDex video filename in manifest: {video_file}"
        ) from exc


def plan_unconverted_videos(
    tasks: dict[str, list[dict[str, Any]]],
    output_path: Path,
    manifest_records: dict[str, dict[str, Any]],
) -> tuple[dict[str, list[tuple[int, dict[str, Any]]]], int]:
    """Plan only missing sources while preserving previously assigned file ids.

    Parts may be extracted incrementally. Therefore an episode's current
    position in ``identify_tasks()`` is not a stable output id: adding part2
    between part1 and part3 changes all later positions. The manifest's
    source-id mapping is the durable resume index.
    """
    planned: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    already_converted = 0
    for task_id, episodes in tasks.items():
        video_dir = (
            output_path
            / task_id
            / "videos"
            / "chunk-000"
            / VIDEO_KEY
        )
        reserved_indices: set[int] = set()
        for path in video_dir.glob("file-*.mp4"):
            try:
                reserved_indices.add(_episode_index_from_video_file(path.name))
            except ValueError:
                # Interrupted ffmpeg runs leave randomized ``*.tmp.mp4``
                # files. They are not committed conversion outputs.
                continue
        for record in manifest_records.values():
            if record.get("task_id") == task_id:
                reserved_indices.add(
                    _episode_index_from_video_file(record["video_file"])
                )
        next_index = max(reserved_indices, default=-1) + 1
        task_jobs: list[tuple[int, dict[str, Any]]] = []
        for episode in episodes:
            source_id = str(episode["source_id"])
            record = manifest_records.get(source_id)
            if record is not None:
                if record.get("task_id") != task_id:
                    raise ValueError(
                        f"Manifest task mismatch for {source_id}: "
                        f"{record.get('task_id')} != {task_id}"
                    )
                destination = output_path / record["video_file"]
                if destination.is_file():
                    already_converted += 1
                    continue
                episode_index = _episode_index_from_video_file(record["video_file"])
            else:
                while next_index in reserved_indices:
                    next_index += 1
                episode_index = next_index
                reserved_indices.add(episode_index)
                next_index += 1
            task_jobs.append((episode_index, episode))
        if task_jobs:
            planned[task_id] = task_jobs
    return planned, already_converted


def main() -> int:
    cli = parse_args()
    converter = build_converter(cli)
    manifest_path = converter.output_path / "video_only_conversion_manifest.jsonl"
    manifest_records = load_manifest_records(manifest_path)
    tasks = converter._resolve_start_task(converter.identify_tasks())
    jobs_by_task, already_converted = plan_unconverted_videos(
        tasks, converter.output_path, manifest_records
    )
    total_videos = sum(len(episodes) for episodes in tasks.values())
    pending_videos = sum(len(jobs) for jobs in jobs_by_task.values())
    if cli.dry_run:
        print(f"input_path: {converter.input_path}")
        print(f"output_path: {converter.output_path}")
        print(f"tasks: {len(tasks)}")
        print(f"videos: {sum(len(items) for items in tasks.values())}")
        print(f"already_converted: {already_converted}")
        print(f"pending_videos: {pending_videos}")
        print(f"tasks_with_pending_videos: {len(jobs_by_task)}")
        for task_id, jobs in jobs_by_task.items():
            print(f"  {task_id}: {len(jobs)} pending")
        return 0

    converter._preflight()
    if not total_videos:
        raise RuntimeError(f"No paired EgoDex videos found under {converter.input_path}")

    print(
        f"[EgoDex video-only] tasks={len(tasks)} videos={total_videos} "
        f"already_converted={already_converted} pending={pending_videos} "
        f"workers={converter.num_workers} output={converter.output_path}",
        flush=True,
    )
    converted = skipped = completed = 0
    with ThreadPoolExecutor(max_workers=converter.num_workers) as executor:
        # Bound the number of live futures by processing one task at a time.
        for task_id, jobs in jobs_by_task.items():
            futures = {
                executor.submit(
                    convert_one_video, converter, task_id, index, episode
                ): episode["source_id"]
                for index, episode in jobs
            }
            for future in as_completed(futures):
                source_id = futures[future]
                try:
                    record = future.result()
                except Exception as exc:
                    raise RuntimeError(
                        f"Video conversion failed for {task_id}/{source_id}"
                    ) from exc
                append_manifest(manifest_path, record)
                completed += 1
                converted += record["status"] == "converted"
                skipped += record["status"] == "skipped"
                if completed % 25 == 0 or completed == pending_videos:
                    print(
                        f"[EgoDex video-only] {completed}/{pending_videos} "
                        f"converted={converted} skipped={skipped}",
                        flush=True,
                    )

    summary = {
        "mode": "video_only",
        "tasks": len(tasks),
        "videos": total_videos,
        "already_converted": already_converted,
        "pending_videos": pending_videos,
        "converted": converted,
        "skipped": skipped,
        "resolution": [converter.target_image_size, converter.target_image_size],
        "codec": "h264",
        "manifest": manifest_path.name,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }
    converter._atomic_json(converter.output_path / "_VIDEO_ONLY_SUCCESS.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
