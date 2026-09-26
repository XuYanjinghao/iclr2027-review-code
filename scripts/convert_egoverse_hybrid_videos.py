#!/usr/bin/env python3
"""Convert downloaded EgoVerse hybrid MP4 files without semantic splitting.

The all-human hybrid download stores one rendered ``video.mp4`` and non-image
Zarr arrays per source episode.  This entrypoint converts each complete source
video to the same 384px first-person H.264 layout used by the earlier EgoVerse
video-only conversion.  Every source episode remains one output episode; no
semantic annotations are read and no duration filtering or clip splitting is
performed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = Path("/data/archive/anonymous/egoverse_human_hybrid")
DEFAULT_OUTPUT = Path(
    "/data/archive/anonymous/processed_data/EgoVerse_human_hybrid_384_video_v1"
)
DEFAULT_FFMPEG = Path("/path/to/conda/envs/dex_env/bin/ffmpeg")
DEFAULT_FFPROBE = Path("/path/to/conda/envs/dex_env/bin/ffprobe")
VIDEO_KEY = "observation.images.first_person"


@dataclass(frozen=True)
class VideoJob:
    source_id: str
    source_task: str
    task_id: str
    episode_index: int
    manifest_num_frames: int
    source_video: Path
    source_zarr: Path
    relative_video: Path
    destination: Path


def _safe_task_ids(task_names: Iterable[str]) -> dict[str, str]:
    # Keep this identical to EgoVerseConverter without importing its optional
    # Zarr/scipy dependencies into a video-only process.
    import hashlib
    import re
    from collections import defaultdict

    grouped: dict[str, list[str]] = defaultdict(list)
    for task_name in sorted(set(task_names)):
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", task_name.strip()).strip("._-")
        grouped[slug or "unknown_task"].append(task_name)
    result: dict[str, str] = {}
    for slug, originals in grouped.items():
        for original in originals:
            if len(originals) == 1:
                result[original] = slug
            else:
                suffix = hashlib.sha256(original.encode("utf-8")).hexdigest()[:8]
                result[original] = f"{slug}__{suffix}"
    return result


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


def _completed_source_ids(path: Path) -> set[str]:
    if not path.is_dir():
        raise FileNotFoundError(f"Hybrid completion marker directory is missing: {path}")
    return {entry.name for entry in os.scandir(path) if entry.is_file()}


def _probe_video(path: Path, ffprobe: str) -> dict[str, Any]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {path}")
    stream = streams[0]

    def rate(value: str | None) -> float:
        if not value:
            return 0.0
        numerator, _, denominator = value.partition("/")
        denominator_value = float(denominator or 1)
        return float(numerator) / denominator_value if denominator_value else 0.0

    fps = rate(stream.get("avg_frame_rate")) or rate(stream.get("r_frame_rate"))
    frames_raw = stream.get("nb_frames")
    frames = int(frames_raw) if frames_raw not in (None, "N/A") else None
    duration_raw = stream.get("duration")
    duration = (
        float(duration_raw) if duration_raw not in (None, "N/A") else None
    )
    if frames is None and fps > 0 and duration is not None:
        frames = int(round(duration * fps))
    return {
        "codec_name": stream.get("codec_name"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "num_frames": frames,
        "duration": duration,
    }


def _resize_crop(width: int, height: int, target_size: int) -> dict[str, int]:
    if width <= 0 or height <= 0 or target_size <= 0:
        raise ValueError("Video dimensions and target size must be positive")
    scale = target_size / min(width, height)
    resized_width = max(target_size, int(round(width * scale)))
    resized_height = max(target_size, int(round(height * scale)))
    return {
        "resized_width": resized_width,
        "resized_height": resized_height,
        "crop_left": (resized_width - target_size) // 2,
        "crop_top": (resized_height - target_size) // 2,
    }


def _video_filter_graph(
    width: int,
    height: int,
    target_size: int,
    output_fps: float,
) -> str:
    """Resize/crop and assign every decoded source frame a 30 FPS timestamp.

    Some official hybrid MP4s contain exactly the manifest frame count but
    advertise an integer rate below 30 FPS.  The action/Zarr timeline is still
    defined at 30 FPS.  ``setpts`` repairs that container timing without
    dropping, duplicating, or interpolating any source frame.
    """
    if output_fps <= 0:
        raise ValueError("Output FPS must be positive")
    parameters = _resize_crop(width, height, target_size)
    return (
        f"scale={parameters['resized_width']}:{parameters['resized_height']}:"
        "flags=lanczos,"
        f"crop={target_size}:{target_size}:"
        f"{parameters['crop_left']}:{parameters['crop_top']},"
        f"setpts=N/({output_fps:g}*TB),fps={output_fps:g}"
    )


def _record_matches_source(record: Mapping[str, Any], job: VideoJob) -> bool:
    try:
        source_stat = job.source_video.stat()
        destination = Path(str(record["output_video"]))
        return (
            str(record.get("status")) in {"converted", "skipped"}
            and str(record.get("source_id")) == job.source_id
            and destination == job.destination
            and destination.is_file()
            and int(record.get("source_size", -1)) == source_stat.st_size
            and int(record.get("source_mtime_ns", -1)) == source_stat.st_mtime_ns
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _load_latest_records(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return latest
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                latest[str(record["source_id"])] = record
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid record at {path}:{line_number}") from exc
    return latest


def _convert_one(
    job: VideoJob,
    *,
    ffmpeg: str,
    ffprobe: str,
    target_size: int,
    expected_fps: float,
    crf: int,
    preset: str,
    gop: int,
    resume: bool,
) -> dict[str, Any]:
    source_probe = _probe_video(job.source_video, ffprobe)
    frame_count = source_probe.get("num_frames")
    if frame_count is None or int(frame_count) <= 0:
        raise ValueError(f"Could not determine frame count for {job.source_video}")
    frame_count = int(frame_count)
    source_fps = float(source_probe["fps"])
    if source_fps <= 0:
        raise ValueError(f"Could not determine source FPS for {job.source_video}")

    status = "converted"
    if resume and job.destination.is_file():
        output_probe = _probe_video(job.destination, ffprobe)
        if (
            job.destination.stat().st_mtime_ns >= job.source_video.stat().st_mtime_ns
            and output_probe.get("codec_name") == "h264"
            and int(output_probe.get("width", -1)) == target_size
            and int(output_probe.get("height", -1)) == target_size
            and int(output_probe.get("num_frames", -1)) == frame_count
            and abs(float(output_probe.get("fps", 0.0)) - expected_fps) <= 1e-4
        ):
            status = "skipped"

    if status == "converted":
        filter_graph = _video_filter_graph(
            int(source_probe["width"]),
            int(source_probe["height"]),
            target_size,
            expected_fps,
        )
        job.destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=job.destination.stem + ".",
            suffix=".tmp.mp4",
            dir=job.destination.parent,
        )
        os.close(fd)
        temporary = Path(temporary_name)
        command = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(job.source_video),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            filter_graph,
            "-frames:v",
            str(frame_count),
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            preset,
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(gop),
            "-keyint_min",
            str(gop),
            "-sc_threshold",
            "0",
            "-vsync",
            "0",
            "-movflags",
            "+faststart",
            str(temporary),
        ]
        try:
            subprocess.run(command, check=True)
            output_probe = _probe_video(temporary, ffprobe)
            if (
                output_probe.get("codec_name") != "h264"
                or int(output_probe.get("width", -1)) != target_size
                or int(output_probe.get("height", -1)) != target_size
                or int(output_probe.get("num_frames", -1)) != frame_count
                or abs(float(output_probe.get("fps", 0.0)) - expected_fps) > 1e-4
            ):
                raise RuntimeError(
                    f"Encoded video verification failed for {job.source_video}: "
                    f"{output_probe}"
                )
            os.replace(temporary, job.destination)
        finally:
            temporary.unlink(missing_ok=True)

    source_stat = job.source_video.stat()
    quality_notes: list[str] = []
    if job.manifest_num_frames != frame_count:
        quality_notes.append(
            f"manifest_frame_difference={frame_count - job.manifest_num_frames}"
        )
    if abs(source_fps - expected_fps) > 1e-4:
        quality_notes.append(
            f"source_fps_retimestamped={source_fps:g}->{expected_fps:g}"
        )
    return {
        "status": status,
        "source_id": job.source_id,
        "source_task": job.source_task,
        "source_video": str(job.source_video),
        "source_zarr": str(job.source_zarr),
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "task_id": job.task_id,
        "episode_index": job.episode_index,
        "num_frames": frame_count,
        "fps": expected_fps,
        "source_fps": source_fps,
        "source_width": int(source_probe["width"]),
        "source_height": int(source_probe["height"]),
        "video_file": str(job.relative_video),
        "output_video": str(job.destination),
        "quality_notes": quality_notes,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }


def _jobs(
    rows: list[dict[str, str]],
    complete_ids: set[str],
    input_root: Path,
    output_root: Path,
) -> tuple[list[VideoJob], int]:
    task_ids = _safe_task_ids(str(row["task"]).strip() for row in rows)
    next_episode_index: dict[str, int] = {}
    jobs: list[VideoJob] = []
    missing_complete_sources = 0
    for row in rows:
        source_id = str(row["episode_hash"]).strip()
        source_task = str(row["task"]).strip()
        task_id = task_ids[source_task]
        episode_index = next_episode_index.get(task_id, 0)
        next_episode_index[task_id] = episode_index + 1
        # Assign indices from the immutable full manifest, not only from the
        # currently downloaded subset.  This keeps existing output paths stable
        # when additional completion markers appear later.
        if source_id not in complete_ids:
            continue
        episode_root = input_root / source_id
        source_video = episode_root / "video.mp4"
        if not source_video.is_file():
            missing_complete_sources += 1
            continue
        relative_video = (
            Path(task_id)
            / "videos"
            / "chunk-000"
            / VIDEO_KEY
            / f"file-{episode_index:06d}.mp4"
        )
        destination = output_root / relative_video
        jobs.append(
            VideoJob(
                source_id=source_id,
                source_task=source_task,
                task_id=task_id,
                episode_index=episode_index,
                manifest_num_frames=int(float(row["num_frames"] or 0)),
                source_video=source_video,
                source_zarr=episode_root / "zarr",
                relative_video=relative_video,
                destination=destination,
            )
        )
    return jobs, missing_complete_sources


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _append_record(handle: Any, record: Mapping[str, Any], *, sync: bool) -> None:
    handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
    handle.flush()
    if sync:
        os.fsync(handle.fileno())


def _bounded_results(
    executor: ThreadPoolExecutor,
    jobs: Iterator[VideoJob],
    worker: Any,
    *,
    max_pending: int,
) -> Iterator[tuple[VideoJob, dict[str, Any] | None, Exception | None]]:
    pending: dict[Future[dict[str, Any]], VideoJob] = {}

    def fill() -> None:
        while len(pending) < max_pending:
            try:
                job = next(jobs)
            except StopIteration:
                return
            pending[executor.submit(worker, job)] = job

    fill()
    while pending:
        completed, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in completed:
            job = pending.pop(future)
            try:
                yield job, future.result(), None
            except Exception as exc:
                yield job, None, exc
        fill()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--completed-dir", type=Path)
    parser.add_argument("--ffmpeg-binary", default=str(DEFAULT_FFMPEG))
    parser.add_argument("--ffprobe-binary", default=str(DEFAULT_FFPROBE))
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--gop", type=int, default=30)
    parser.add_argument("--max-videos", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--min-free-gb", type=float, default=100.0)
    parser.add_argument(
        "--skip-on-error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record a failed source and continue the full batch (default: true).",
    )
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_root = args.input.expanduser().resolve()
    output_root = args.output.expanduser().resolve()
    manifest_path = (
        args.manifest.expanduser().resolve()
        if args.manifest
        else input_root / "all_human_hybrid_manifest.csv"
    )
    completed_dir = (
        args.completed_dir.expanduser().resolve()
        if args.completed_dir
        else input_root / ".egoverse_state" / "hybrid_completed"
    )
    for binary in (args.ffmpeg_binary, args.ffprobe_binary):
        if shutil.which(binary) is None:
            raise RuntimeError(f"Required video binary is unavailable: {binary}")
    if args.num_workers <= 0 or args.resolution <= 0 or args.fps <= 0:
        raise ValueError("workers, resolution, and FPS must be positive")

    rows = _read_manifest(manifest_path)
    complete_ids = _completed_source_ids(completed_dir)
    all_jobs, missing_complete_sources = _jobs(
        rows, complete_ids, input_root, output_root
    )
    if len(all_jobs) != len(complete_ids) - missing_complete_sources:
        raise RuntimeError(
            "Hybrid manifest/completion marker mismatch: "
            f"jobs={len(all_jobs)} markers={len(complete_ids)} "
            f"missing_videos={missing_complete_sources}"
        )
    selected_jobs = all_jobs[max(0, args.start_index) :]
    if args.max_videos > 0:
        selected_jobs = selected_jobs[: args.max_videos]

    manifest_output = output_root / "video_only_conversion_manifest.jsonl"
    latest = _load_latest_records(manifest_output) if args.resume else {}
    already_complete = [
        job
        for job in selected_jobs
        if job.source_id in latest
        and _record_matches_source(latest[job.source_id], job)
    ]
    already_ids = {job.source_id for job in already_complete}
    pending_jobs = [job for job in selected_jobs if job.source_id not in already_ids]
    source_frames = sum(job.manifest_num_frames for job in selected_jobs)
    print(
        f"[EgoVerse hybrid video-only] manifest={len(rows)} "
        f"complete_markers={len(complete_ids)} jobs={len(all_jobs)} "
        f"selected={len(selected_jobs)} already_complete={len(already_complete)} "
        f"pending={len(pending_jobs)} nominal_hours={source_frames / args.fps / 3600:.3f} "
        f"output={output_root}",
        flush=True,
    )
    if missing_complete_sources:
        raise RuntimeError(
            f"{missing_complete_sources} completed hybrid episodes lack video.mp4"
        )
    if args.dry_run:
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(output_root).free / 1024**3
    if free_gb < args.min_free_gb:
        raise RuntimeError(
            f"Only {free_gb:.1f} GiB free at {output_root}; "
            f"at least {args.min_free_gb:.1f} GiB is required"
        )

    worker = lambda job: _convert_one(
        job,
        ffmpeg=args.ffmpeg_binary,
        ffprobe=args.ffprobe_binary,
        target_size=args.resolution,
        expected_fps=args.fps,
        crf=args.crf,
        preset=args.preset,
        gop=args.gop,
        resume=args.resume,
    )
    converted = skipped = failed = completed = frames = 0
    failures_output = output_root / "video_only_conversion_failures.jsonl"
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    with (
        manifest_output.open("a", encoding="utf-8") as handle,
        failures_output.open("a", encoding="utf-8") as failure_handle,
    ):
        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            for job, record, error in _bounded_results(
                executor,
                iter(pending_jobs),
                worker,
                max_pending=max(args.num_workers * 4, 1),
            ):
                completed += 1
                if error is not None:
                    failed += 1
                    failure_record = {
                        "status": "failed",
                        "source_id": job.source_id,
                        "source_task": job.source_task,
                        "source_video": str(job.source_video),
                        "source_zarr": str(job.source_zarr),
                        "task_id": job.task_id,
                        "episode_index": job.episode_index,
                        "video_file": str(job.relative_video),
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "failed_at": datetime.now().isoformat(timespec="seconds"),
                    }
                    _append_record(
                        failure_handle,
                        failure_record,
                        sync=(failed % 10 == 0),
                    )
                    print(
                        f"[EgoVerse hybrid video-only] FAILED "
                        f"source={job.source_id} error={type(error).__name__}: {error}",
                        flush=True,
                    )
                    if not args.skip_on_error:
                        raise error
                    continue
                assert record is not None
                converted += int(record["status"] == "converted")
                skipped += int(record["status"] == "skipped")
                frames += int(record["num_frames"])
                _append_record(handle, record, sync=(completed % 100 == 0))
                if completed % 50 == 0 or completed == len(pending_jobs):
                    print(
                        f"[EgoVerse hybrid video-only] {completed}/{len(pending_jobs)} "
                        f"converted={converted} skipped={skipped} failed={failed} "
                        f"hours={frames / args.fps / 3600:.3f}",
                        flush=True,
                    )
        handle.flush()
        os.fsync(handle.fileno())
        failure_handle.flush()
        os.fsync(failure_handle.fileno())

    full_selection = (
        args.start_index <= 0
        and args.max_videos <= 0
        and len(selected_jobs) == len(all_jobs)
    )
    summary = {
        "mode": "egoverse_hybrid_video_only_no_semantic_split",
        "source_root": str(input_root),
        "source_manifest": str(manifest_path),
        "manifest_episodes": len(rows),
        "complete_source_episodes": len(all_jobs),
        "selected_episodes": len(selected_jobs),
        "already_complete": len(already_complete),
        "processed_this_run": completed,
        "converted_this_run": converted,
        "skipped_this_run": skipped,
        "failed_this_run": failed,
        "resolution": [args.resolution, args.resolution],
        "fps": args.fps,
        "codec": "h264",
        "crf": args.crf,
        "preset": args.preset,
        "gop": args.gop,
        "semantic_split": False,
        "manifest": manifest_output.name,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }
    _atomic_json(output_root / "_RUN_SUMMARY.json", summary)
    if (
        full_selection
        and failed == 0
        and len(already_complete) + completed == len(all_jobs)
    ):
        _atomic_json(output_root / "_VIDEO_ONLY_SUCCESS.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
