#!/usr/bin/env python3
"""Build a portable real-robot D324 dataset with materialized square videos.

The source dataset keeps videos as symlinks to the cleaned recordings.  This
script preserves the parquet/meta contract, but encodes every camera into an
actual file using the exact Stage-2 spatial preprocessing rule: resize the
short edge to ``image_size`` and take a centered square crop.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


DEFAULT_FFMPEG = Path("/path/to/conda/envs/dex_env/bin/ffmpeg")
DEFAULT_FFPROBE = Path("/path/to/conda/envs/dex_env/bin/ffprobe")
CAMERAS = ("first_person", "wrist_left", "wrist_right")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("outputs/real_robot_d324_final_world_v1"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/real_robot_d324_final_world_v1_384"),
    )
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--spatial-mode", choices=("crop", "pad"), default="crop")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ffmpeg-threads", type=int, default=2)
    parser.add_argument("--ffmpeg", type=Path, default=DEFAULT_FFMPEG)
    parser.add_argument("--ffprobe", type=Path, default=DEFAULT_FFPROBE)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def probe_video(ffprobe: Path, path: Path) -> dict:
    result = subprocess.run(
        [
            str(ffprobe),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise RuntimeError(f"no video stream: {path}")
    stream = streams[0]
    stream["width"] = int(stream["width"])
    stream["height"] = int(stream["height"])
    stream["nb_frames"] = int(stream.get("nb_frames") or 0)
    return stream


def resize_crop_filter(width: int, height: int, image_size: int) -> str:
    scale = image_size / min(width, height)
    resized_width = max(image_size, int(round(width * scale)))
    resized_height = max(image_size, int(round(height * scale)))
    crop_left = (resized_width - image_size) // 2
    crop_top = (resized_height - image_size) // 2
    return (
        f"scale={resized_width}:{resized_height}:flags=bilinear,"
        f"crop={image_size}:{image_size}:{crop_left}:{crop_top}:exact=1"
    )


def resize_pad_filter(width: int, height: int, image_size: int) -> str:
    scale = image_size / max(width, height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    pad_left = (image_size - resized_width) // 2
    pad_top = (image_size - resized_height) // 2
    return (
        f"scale={resized_width}:{resized_height}:flags=bilinear,"
        f"pad={image_size}:{image_size}:{pad_left}:{pad_top}:color=black"
    )


def materialize_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def convert_video(job: dict) -> dict:
    source = Path(job["source"])
    output = Path(job["output"])
    expected_frames = int(job["expected_frames"])
    image_size = int(job["image_size"])
    ffprobe = Path(job["ffprobe"])
    if output.is_file() and not job["force"]:
        probe = probe_video(ffprobe, output)
        if (
            probe["width"] == image_size
            and probe["height"] == image_size
            and probe["nb_frames"] == expected_frames
        ):
            return {**job, "status": "skipped", "probe": probe}

    source_probe = probe_video(ffprobe, source)
    if source_probe["nb_frames"] != expected_frames:
        raise RuntimeError(
            f"source frame mismatch for {source}: "
            f"{source_probe['nb_frames']} != {expected_frames}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=output.stem + ".", suffix=".tmp.mp4", dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        subprocess.run(
            [
                str(job["ffmpeg"]),
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                (
                    resize_pad_filter if job["spatial_mode"] == "pad"
                    else resize_crop_filter
                )(source_probe["width"], source_probe["height"], image_size),
                "-c:v",
                "libx264",
                "-preset",
                str(job["preset"]),
                "-crf",
                str(job["crf"]),
                "-pix_fmt",
                "yuv420p",
                "-g",
                "30",
                "-keyint_min",
                "30",
                "-sc_threshold",
                "0",
                "-threads",
                str(job["ffmpeg_threads"]),
                "-movflags",
                "+faststart",
                str(temporary),
            ],
            check=True,
        )
        probe = probe_video(ffprobe, temporary)
        if (
            probe["width"] != image_size
            or probe["height"] != image_size
            or probe["nb_frames"] != expected_frames
        ):
            raise RuntimeError(
                f"converted video contract mismatch for {source}: {probe}"
            )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {**job, "status": "converted", "probe": probe}


def main() -> int:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if source == output:
        raise SystemExit("--output must differ from --source")
    if not (source / "dataset_meta.json").is_file():
        raise SystemExit(f"not a converted dataset: {source}")
    for executable in (args.ffmpeg, args.ffprobe):
        if not executable.is_file():
            raise SystemExit(f"missing executable: {executable}")
    if args.image_size <= 0 or args.workers <= 0 or args.ffmpeg_threads <= 0:
        raise SystemExit("image size, workers, and ffmpeg threads must be positive")

    output.mkdir(parents=True, exist_ok=True)
    for filename in ("dataset_meta.json", "conversion_validation.json"):
        if (source / filename).is_file():
            shutil.copy2(source / filename, output / filename)

    jobs: list[dict] = []
    task_summaries: list[dict] = []
    for task_root in sorted(source.glob("task*")):
        if not (task_root / "meta" / "episodes.jsonl").is_file():
            continue
        output_task = output / task_root.name
        shutil.copytree(
            task_root / "meta", output_task / "meta", dirs_exist_ok=True
        )
        for parquet in sorted((task_root / "data").rglob("*.parquet")):
            materialize_file(parquet, output_task / parquet.relative_to(task_root))
        records = [
            json.loads(line)
            for line in (task_root / "meta" / "episodes.jsonl").read_text().splitlines()
        ]
        for record in records:
            episode_index = int(record["episode_index"])
            expected_frames = int(record["num_frames"])
            for camera in CAMERAS:
                relative = (
                    Path("videos")
                    / "chunk-000"
                    / f"observation.images.{camera}"
                    / f"file-{episode_index:06d}.mp4"
                )
                input_video = task_root / relative
                if not input_video.is_file():
                    raise FileNotFoundError(input_video)
                jobs.append(
                    {
                        "task": task_root.name,
                        "episode_index": episode_index,
                        "camera": camera,
                        "source": str(input_video.resolve()),
                        "output": str(output_task / relative),
                        "expected_frames": expected_frames,
                        "image_size": args.image_size,
                        "spatial_mode": args.spatial_mode,
                        "ffmpeg": str(args.ffmpeg),
                        "ffprobe": str(args.ffprobe),
                        "preset": args.preset,
                        "crf": args.crf,
                        "ffmpeg_threads": args.ffmpeg_threads,
                        "force": args.force,
                    }
                )
        task_summaries.append(
            {"task_id": task_root.name, "num_episodes": len(records)}
        )

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(convert_video, job) for job in jobs]
        for completed, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            print(
                f"[{completed}/{len(jobs)}] {result['status']} "
                f"{result['task']} episode={result['episode_index']} "
                f"camera={result['camera']}",
                flush=True,
            )

    for task in task_summaries:
        info_path = output / task["task_id"] / "meta" / "info.json"
        info = json.loads(info_path.read_text())
        info.update(
            {
                "video_resolution": [args.image_size, args.image_size],
                "video_codec": "h264",
                "video_storage": "materialized_portable",
                "video_spatial_preprocessing": (
                    "resize_long_edge_then_center_pad_black_bilinear"
                    if args.spatial_mode == "pad"
                    else "resize_short_edge_then_center_crop_bilinear"
                ),
            }
        )
        write_json(info_path, info)

    dataset_meta_path = output / "dataset_meta.json"
    dataset_meta = json.loads(dataset_meta_path.read_text())
    dataset_meta.update(
        {
            "camera_names": list(CAMERAS),
            "video_resolution": [args.image_size, args.image_size],
            "video_codec": "h264",
            "video_storage": "materialized_portable",
            "video_spatial_preprocessing": (
                "resize_long_edge_then_center_pad_black_bilinear"
                if args.spatial_mode == "pad"
                else "resize_short_edge_then_center_crop_bilinear"
            ),
        }
    )
    write_json(dataset_meta_path, dataset_meta)

    converted = sum(result["status"] == "converted" for result in results)
    skipped = sum(result["status"] == "skipped" for result in results)
    source_bytes = sum(Path(job["source"]).stat().st_size for job in jobs)
    output_bytes = sum(Path(job["output"]).stat().st_size for job in jobs)
    release = {
        "status": "ready",
        "source_dataset": str(source),
        "output_dataset": str(output),
        "image_size": [args.image_size, args.image_size],
        "fps": args.fps,
        "spatial_preprocessing": (
            "resize_long_edge_then_center_pad_black_bilinear"
            if args.spatial_mode == "pad"
            else "resize_short_edge_then_center_crop_bilinear"
        ),
        "video_count": len(results),
        "converted_videos": converted,
        "skipped_existing_videos": skipped,
        "all_videos_materialized": all(
            Path(result["output"]).is_file()
            and not Path(result["output"]).is_symlink()
            for result in results
        ),
        "all_frame_counts_match": all(
            int(result["probe"]["nb_frames"]) == int(result["expected_frames"])
            for result in results
        ),
        "source_video_bytes": source_bytes,
        "output_video_bytes": output_bytes,
        "video_size_ratio": output_bytes / source_bytes if source_bytes else None,
        "tasks": task_summaries,
        "encoding": {
            "codec": "libx264",
            "crf": args.crf,
            "preset": args.preset,
            "pixel_format": "yuv420p",
            "gop": 30,
        },
    }
    write_json(output / "portable_video_conversion.json", release)
    write_json(output / "_SUCCESS.json", release)
    print(json.dumps(release, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
