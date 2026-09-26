#!/usr/bin/env python
"""Build a lossless virtual EgoVerse dataset from semantic time boundaries.

The output manifest points at the already-converted MP4 files and records an
exclusive frame interval for each retained segment.  No video is re-encoded.
Semantic annotations longer than ``--max-seconds`` are dropped, not subdivided.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class SegmentCandidate:
    text: str
    start_frame: int
    end_frame: int
    annotation_fallback: bool = False

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            yield value


def _read_csv_by_source_id(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {
            str(row["episode_hash"]): dict(row)
            for row in csv.DictReader(handle)
            if row.get("episode_hash")
        }


def _decode_vlen_bytes(raw: bytes, expected_count: int) -> list[bytes]:
    if len(raw) < 4:
        raise ValueError("Invalid vlen-bytes payload")
    count = struct.unpack_from("<I", raw, 0)[0]
    if count != expected_count:
        raise ValueError(f"Expected {expected_count} values, decoded {count}")
    offset = 4
    values: list[bytes] = []
    for _ in range(count):
        if offset + 4 > len(raw):
            raise ValueError("Truncated vlen-bytes length table")
        length = struct.unpack_from("<I", raw, offset)[0]
        offset += 4
        end = offset + length
        if end > len(raw):
            raise ValueError("Truncated vlen-bytes value")
        values.append(raw[offset:end])
        offset = end
    return values


def read_zarr3_annotations(array_dir: Path) -> list[dict[str, Any]]:
    """Decode the one-shard Zarr v3 annotation arrays used by EgoVerse."""
    metadata_path = array_dir / "zarr.json"
    shard_path = array_dir / "c" / "0"
    if not metadata_path.is_file() or not shard_path.is_file():
        return []
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    count = int(metadata["shape"][0])
    shard = shard_path.read_bytes()
    if len(shard) < 20:
        raise ValueError(f"Invalid Zarr shard: {shard_path}")
    block_offset, block_length = struct.unpack_from("<QQ", shard, len(shard) - 20)
    compressed = shard[block_offset : block_offset + block_length]
    try:
        from numcodecs import Zstd
    except ImportError as exc:
        raise RuntimeError(
            "numcodecs is required; run this script in the emimic environment"
        ) from exc
    decoded = Zstd().decode(compressed)
    values = _decode_vlen_bytes(bytes(decoded), count)
    annotations: list[dict[str, Any]] = []
    for value in values:
        item = json.loads(value.decode("utf-8"))
        if isinstance(item, dict):
            annotations.append(item)
    return annotations


def select_segments(
    annotations: Iterable[Mapping[str, Any]],
    *,
    total_frames: int,
    fps: float,
    max_seconds: float,
    fallback_text: str,
) -> tuple[list[SegmentCandidate], Counter[str]]:
    """Validate semantic intervals and apply the strict duration threshold."""
    annotations = list(annotations)
    stats: Counter[str] = Counter()
    candidates: list[SegmentCandidate] = []
    for annotation in annotations:
        try:
            start = int(annotation["start_idx"])
            end = int(annotation["end_idx"])
        except (KeyError, TypeError, ValueError):
            stats["invalid_annotation"] += 1
            continue
        if start < 0 or end <= start or end > total_frames:
            stats["invalid_bounds"] += 1
            continue
        duration = (end - start) / fps
        if duration > max_seconds + 1e-9:
            stats["dropped_over_limit"] += 1
            stats["dropped_frames"] += end - start
            continue
        candidates.append(
            SegmentCandidate(
                text=str(annotation.get("text") or fallback_text),
                start_frame=start,
                end_frame=end,
            )
        )
        stats["kept_annotated"] += 1
        stats["kept_frames"] += end - start

    if not candidates and not stats["dropped_over_limit"] and not annotations:
        if total_frames / fps <= max_seconds + 1e-9:
            candidates.append(
                SegmentCandidate(
                    text=fallback_text,
                    start_frame=0,
                    end_frame=total_frames,
                    annotation_fallback=True,
                )
            )
            stats["kept_fallback"] += 1
            stats["kept_frames"] += total_frames
        else:
            stats["dropped_missing_annotation_over_limit"] += 1
            stats["dropped_frames"] += total_frames
    return candidates, stats


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _quantile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    conversion_root = args.conversion_root.resolve()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    rows = _read_csv_by_source_id(args.source_manifest.resolve())

    latest: dict[str, dict[str, Any]] = {}
    for item in _iter_jsonl(args.conversion_manifest.resolve()):
        if item.get("video_file"):
            latest[str(item["video_file"])] = item

    stats: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    next_episode_index: defaultdict[str, int] = defaultdict(int)
    for item in sorted(
        latest.values(),
        key=lambda value: (
            str(value.get("task_id", "")),
            int(value.get("episode_index", 0)),
            str(value.get("source_id", "")),
        ),
    ):
        source_id = str(item["source_id"])
        source_row = rows.get(source_id, {})
        total_frames = int(item["num_frames"])
        source_video = (conversion_root / str(item["video_file"])).resolve()
        if not source_video.is_file():
            stats["missing_video"] += 1
            continue
        annotations = read_zarr3_annotations(source_root / source_id / "annotations")
        fallback_text = str(
            source_row.get("task_description")
            or source_row.get("task")
            or item.get("task_id")
            or source_id
        )
        selected, item_stats = select_segments(
            annotations,
            total_frames=total_frames,
            fps=args.fps,
            max_seconds=args.max_seconds,
            fallback_text=fallback_text,
        )
        stats.update(item_stats)
        stats["source_episodes"] += 1
        if annotations:
            stats["episodes_with_annotations"] += 1
        else:
            stats["episodes_without_annotations"] += 1

        task_id = str(item.get("task_id") or source_row.get("task") or "unknown")
        for source_segment_index, segment in enumerate(selected):
            episode_index = next_episode_index[task_id]
            next_episode_index[task_id] += 1
            segment_id = f"{source_id}__s{source_segment_index:03d}"
            try:
                objects = json.loads(source_row.get("objects", "[]"))
            except json.JSONDecodeError:
                objects = []
            records.append(
                {
                    "status": "virtual_segment",
                    "segment_id": segment_id,
                    "source_id": source_id,
                    "split_group_id": source_id,
                    "task_id": task_id,
                    "parent_task_id": task_id,
                    "episode_index": episode_index,
                    "source_episode_index": int(item.get("episode_index", 0)),
                    "source_segment_index": source_segment_index,
                    "video_file": str(source_video),
                    "start_frame": segment.start_frame,
                    "end_frame": segment.end_frame,
                    "num_frames": segment.num_frames,
                    "duration_seconds": segment.num_frames / args.fps,
                    "source_num_frames": total_frames,
                    "source_fps": args.fps,
                    "segment_text": segment.text,
                    "parent_task_description": fallback_text,
                    "scene": source_row.get("scene", ""),
                    "objects": objects,
                    "annotation_fallback": segment.annotation_fallback,
                }
            )

    records.sort(
        key=lambda value: (
            value["task_id"],
            value["episode_index"],
            value["source_id"],
            value["start_frame"],
        )
    )
    manifest_lines = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        for record in records
    )
    durations = sorted(float(record["duration_seconds"]) for record in records)
    source_seconds = stats["source_episodes"] and sum(
        int(item["num_frames"]) for item in latest.values()
    ) / args.fps
    kept_seconds = stats["kept_frames"] / args.fps
    summary = {
        "dataset_name": "EgoVerse_semantic20",
        "format": "virtual_video_segments_v1",
        "source_conversion_root": str(conversion_root),
        "source_manifest": str(args.source_manifest.resolve()),
        "max_seconds": args.max_seconds,
        "source_fps": args.fps,
        "policy": {
            "boundary": "semantic_annotation",
            "over_limit": "drop",
            "missing_annotation": "keep_whole_only_if_within_limit",
            "frame_interval": "start_inclusive_end_exclusive",
            "video_encoding": "none_reuses_source_mp4",
        },
        "counts": dict(sorted(stats.items())),
        "retained_segments": len(records),
        "retained_source_episodes": len({record["source_id"] for record in records}),
        "retained_seconds": kept_seconds,
        "source_seconds": source_seconds,
        "retained_time_fraction": kept_seconds / source_seconds if source_seconds else 0.0,
        "duration_seconds": {
            "min": durations[0] if durations else 0.0,
            "median": _quantile(durations, 0.5),
            "p90": _quantile(durations, 0.9),
            "p95": _quantile(durations, 0.95),
            "max": durations[-1] if durations else 0.0,
        },
    }
    _atomic_write_text(output_root / "semantic_segments_manifest.jsonl", manifest_lines)
    metadata = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    _atomic_write_text(output_root / "dataset_meta.json", metadata)
    _atomic_write_text(output_root / "_SUCCESS.json", metadata)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/data/archive/anonymous/egoverse_mecka_human_bimanual_task10"),
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=Path(
            "/data/archive/anonymous/egoverse_mecka_human_bimanual_task10/"
            "task_stratified_manifest.csv"
        ),
    )
    parser.add_argument(
        "--conversion-root",
        type=Path,
        default=Path("/data/archive/anonymous/processed_data/EgoVerse_384_d324_camera_v3"),
    )
    parser.add_argument(
        "--conversion-manifest",
        type=Path,
        default=Path(
            "/data/archive/anonymous/processed_data/EgoVerse_384_d324_camera_v3/"
            "video_only_conversion_manifest.jsonl"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/data/archive/anonymous/processed_data/EgoVerse_384_semantic20_v1"),
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.fps <= 0 or args.max_seconds <= 0:
        raise ValueError("--fps and --max-seconds must be positive")
    print(json.dumps(build_dataset(args), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
