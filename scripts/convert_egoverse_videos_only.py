"""Convert only EgoVerse videos by reusing the existing EgoVerse converter.

This entrypoint does not call ``convert_episode`` or ``convert_dataset``,
because those methods also load hand annotations, fit MANO, and write action
parquet. Video encoding itself is delegated to
``EgoVerseConverter._encode_video``.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.convert_egodex_videos_only import (  # noqa: E402
    VIDEO_KEY,
    append_manifest,
    valid_existing_video,
)


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "conversion" / "egoverse_conversion.yaml"


class IndexedShardedJPEGArray:
    """Read EgoVerse's indexed one-JPEG Zarr subchunks without scalar overhead."""

    _EMPTY_INDEX = (2**64 - 1, 2**64 - 1)

    def __init__(self, path: str | Path) -> None:
        from numcodecs import Zstd

        self.path = Path(path)
        metadata = json.loads(
            (self.path / "zarr.json").read_text(encoding="utf-8")
        )
        self.shape = tuple(int(value) for value in metadata["shape"])
        if len(self.shape) != 1:
            raise ValueError(f"Expected one-dimensional JPEG array: {self.path}")
        shard_codecs = [
            codec
            for codec in metadata.get("codecs", [])
            if codec.get("name") == "sharding_indexed"
        ]
        if len(shard_codecs) != 1:
            raise ValueError(f"Expected one sharding_indexed codec: {self.path}")
        outer_chunk = metadata["chunk_grid"]["configuration"]["chunk_shape"]
        shard_config = shard_codecs[0]["configuration"]
        inner_chunk = shard_config["chunk_shape"]
        inner_codecs = [codec.get("name") for codec in shard_config["codecs"]]
        index_codecs = [
            codec.get("name") for codec in shard_config["index_codecs"]
        ]
        if (
            outer_chunk != [1000]
            or inner_chunk != [1]
            or inner_codecs != ["vlen-bytes", "zstd"]
            or index_codecs != ["bytes", "crc32c"]
            or shard_config.get("index_location") != "end"
        ):
            raise ValueError(
                f"Unsupported EgoVerse JPEG shard layout in {self.path}"
            )
        self._frames_per_shard = int(outer_chunk[0])
        self._index_size = self._frames_per_shard * 16
        self._zstd = Zstd()
        self._loaded_shard = -1
        self._payload = b""
        self._index = b""

    def _load_shard(self, shard_index: int) -> None:
        if shard_index == self._loaded_shard:
            return
        import google_crc32c

        shard_path = self.path / "c" / str(shard_index)
        payload = shard_path.read_bytes()
        index_with_checksum = payload[-(self._index_size + 4) :]
        if len(index_with_checksum) != self._index_size + 4:
            raise ValueError(f"Truncated EgoVerse image shard: {shard_path}")
        index = index_with_checksum[:-4]
        expected_crc = index_with_checksum[-4:]
        actual_crc = google_crc32c.value(index).to_bytes(4, "little")
        if actual_crc != expected_crc:
            raise ValueError(f"Index CRC32C mismatch: {shard_path}")
        self._loaded_shard = shard_index
        self._payload = payload
        self._index = index

    def __getitem__(self, frame_index: int) -> bytes:
        if not isinstance(frame_index, int):
            raise TypeError("IndexedShardedJPEGArray supports integer indexing only")
        if frame_index < 0:
            frame_index += self.shape[0]
        if not 0 <= frame_index < self.shape[0]:
            raise IndexError(frame_index)
        shard_index, inner_index = divmod(
            frame_index, self._frames_per_shard
        )
        self._load_shard(shard_index)
        offset, length = struct.unpack_from(
            "<QQ", self._index, inner_index * 16
        )
        if (offset, length) == self._EMPTY_INDEX:
            raise ValueError(f"Missing JPEG frame {frame_index} in {self.path}")
        encoded = self._payload[offset : offset + length]
        decoded = self._zstd.decode(encoded)
        if len(decoded) < 8:
            raise ValueError(f"Truncated VLen JPEG frame {frame_index}")
        item_count, jpeg_length = struct.unpack_from("<II", decoded, 0)
        if item_count != 1 or jpeg_length != len(decoded) - 8:
            raise ValueError(
                f"Invalid VLen JPEG frame {frame_index}: "
                f"count={item_count}, length={jpeg_length}, bytes={len(decoded)}"
            )
        return decoded[8:]


def install_indexed_jpeg_reader() -> None:
    """Make the original encoder use efficient indexed EgoVerse frame reads."""
    import zarr

    original_open_array = zarr.open_array

    def open_array(store: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            path = Path(store)
        except TypeError:
            return original_open_array(store, *args, **kwargs)
        if path.name == "images.front_1" and (path / "zarr.json").is_file():
            return IndexedShardedJPEGArray(path)
        return original_open_array(store, *args, **kwargs)

    zarr.open_array = open_array


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert EgoVerse Zarr images to MP4 only, reusing "
            "EgoVerseConverter's existing encoder."
        )
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Existing EgoVerse conversion YAML config.",
    )
    parser.add_argument("--input", help="Override the EgoVerse input path.")
    parser.add_argument("--output", help="Override the EgoVerse output path.")
    parser.add_argument("--ffmpeg-binary", help="Override the ffmpeg executable.")
    parser.add_argument("--ffprobe-binary", help="Override the ffprobe executable.")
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
        "--max-videos",
        type=int,
        help="Optional global video limit, useful for a smoke test.",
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
    # Delay project imports so ``--help`` works outside the project environment.
    from dataset.converter.convert_all_datasets import (
        DATASET_SPECS,
        DEFAULT_OPTIONS,
        _normalize_merged_options,
        build_converter_kwargs,
        load_config_file,
        parse_path_overrides,
    )
    from dataset.converter.egoverse_converter import EgoVerseConverter

    merged = dict(DEFAULT_OPTIONS)
    merged.update(load_config_file(cli.config))
    if cli.input:
        merged["input_path"] = {"EgoVerse": cli.input}
    if cli.output:
        merged["output_path"] = {"EgoVerse": cli.output}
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
    spec = DATASET_SPECS["EgoVerse"]
    input_path = input_overrides.get(
        "EgoVerse", Path(options.input_base_dir).expanduser() / spec.input_subdir
    )
    output_path = output_overrides.get(
        "EgoVerse", Path(options.output_base_dir).expanduser() / spec.output_subdir
    )
    kwargs = build_converter_kwargs(
        options,
        spec,
        input_path,
        output_path,
        options.start_from_task,
    )
    converter = EgoVerseConverter(**kwargs)
    if cli.ffmpeg_binary:
        converter.ffmpeg_binary = cli.ffmpeg_binary
    if cli.ffprobe_binary:
        converter.ffprobe_binary = cli.ffprobe_binary
    return converter


def video_metadata(
    converter: Any,
    episode: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Read only the Zarr metadata needed by the original video encoder."""
    from dataset.converter.egodex_geometry import image_resize_crop_parameters

    episode_path = Path(episode["episode_path"])
    root_metadata = json.loads(
        (episode_path / "zarr.json").read_text(encoding="utf-8")
    )
    attrs = dict(root_metadata.get("attributes") or {})
    images = IndexedShardedJPEGArray(episode_path / "images.front_1")
    declared_frames = int(attrs.get("total_frames", 0))
    image_frames = int(images.shape[0])
    if declared_frames <= 0 or image_frames != declared_frames:
        raise ValueError(
            f"{episode_path} has inconsistent video length: "
            f"declared={declared_frames}, images.front_1={image_frames}"
        )
    source_fps = float(attrs.get("fps", converter.fps))
    if abs(source_fps - float(converter.fps)) > 1e-4:
        raise ValueError(
            f"{episode_path} fps={source_fps} does not match "
            f"configured fps={converter.fps}"
        )
    image_feature = (attrs.get("features") or {}).get("images.front_1") or {}
    image_shape = image_feature.get("shape")
    if not isinstance(image_shape, list) or len(image_shape) != 3:
        raise ValueError(
            f"{episode_path} has invalid images.front_1 feature metadata"
        )
    parameters = image_resize_crop_parameters(
        int(image_shape[1]),
        int(image_shape[0]),
        converter.target_image_size,
    )
    parameters["source_fps"] = source_fps
    return declared_frames, parameters


def convert_one_video(
    converter: Any,
    task_id: str,
    episode_index: int,
    episode: dict[str, Any],
) -> dict[str, Any]:
    frame_count, parameters = video_metadata(converter, episode)
    if converter.max_frames_per_episode is not None:
        frame_count = min(frame_count, int(converter.max_frames_per_episode))
    source = Path(episode["episode_path"])
    source_image_metadata = Path(episode["video_path"])
    destination = (
        converter.output_path
        / task_id
        / "videos"
        / "chunk-000"
        / VIDEO_KEY
        / f"file-{episode_index:06d}.mp4"
    )
    skipped = valid_existing_video(
        converter,
        source_image_metadata,
        destination,
        frame_count,
    )
    if not skipped:
        converter._encode_video(source, destination, frame_count, parameters)
    return {
        "status": "skipped" if skipped else "converted",
        "source_id": episode["source_id"],
        "source_zarr": str(source),
        "task_id": task_id,
        "episode_index": episode_index,
        "num_frames": frame_count,
        "video_file": str(destination.relative_to(converter.output_path)),
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }


def limit_tasks(
    tasks: dict[str, list[dict[str, Any]]],
    max_videos: int | None,
) -> dict[str, list[dict[str, Any]]]:
    if max_videos is None:
        return tasks
    remaining = max(0, int(max_videos))
    limited: dict[str, list[dict[str, Any]]] = {}
    for task_id, episodes in tasks.items():
        if remaining == 0:
            break
        selected = episodes[:remaining]
        if selected:
            limited[task_id] = selected
            remaining -= len(selected)
    return limited


def main() -> int:
    cli = parse_args()
    converter = build_converter(cli)
    install_indexed_jpeg_reader()
    tasks = limit_tasks(
        converter._resolve_start_task(converter.identify_tasks()),
        cli.max_videos,
    )
    if cli.dry_run:
        print(f"input_path: {converter.input_path}")
        print(f"output_path: {converter.output_path}")
        print(f"tasks: {len(tasks)}")
        print(f"videos: {sum(len(items) for items in tasks.values())}")
        for index, (task_id, episodes) in enumerate(tasks.items()):
            if index >= 50:
                print(f"  ... {len(tasks) - 50} more tasks")
                break
            print(f"  {task_id}: {len(episodes)}")
        return 0

    converter._preflight()
    total_videos = sum(len(episodes) for episodes in tasks.values())
    if not total_videos:
        raise RuntimeError(
            f"No complete EgoVerse episodes found under {converter.input_path}"
        )
    print(
        f"[EgoVerse video-only] tasks={len(tasks)} videos={total_videos} "
        f"workers={converter.num_workers} output={converter.output_path}",
        flush=True,
    )
    manifest_path = converter.output_path / "video_only_conversion_manifest.jsonl"
    converted = skipped = completed = 0
    with ThreadPoolExecutor(max_workers=converter.num_workers) as executor:
        # EgoVerse has thousands of mostly single-episode task labels, so
        # schedule globally rather than serializing one task at a time.
        futures = {
            executor.submit(
                convert_one_video,
                converter,
                task_id,
                episode_index,
                episode,
            ): (task_id, episode["source_id"])
            for task_id, episodes in tasks.items()
            for episode_index, episode in enumerate(episodes)
        }
        for future in as_completed(futures):
            task_id, source_id = futures[future]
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
            if completed % 10 == 0 or completed == total_videos:
                print(
                    f"[EgoVerse video-only] {completed}/{total_videos} "
                    f"converted={converted} skipped={skipped}",
                    flush=True,
                )

    summary = {
        "mode": "video_only",
        "tasks": len(tasks),
        "videos": total_videos,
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
