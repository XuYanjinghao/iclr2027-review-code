#!/usr/bin/env python
"""Create a deterministic duration-filtered video conversion manifest."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            yield value


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def filter_manifest(
    source: Path,
    output: Path,
    *,
    fps: float,
    max_seconds: float,
) -> dict[str, Any]:
    latest: dict[str, dict[str, Any]] = {}
    for item in _iter_jsonl(source):
        video_file = item.get("video_file")
        if video_file:
            latest[str(video_file)] = item

    max_frames = int(fps * max_seconds + 1e-9)
    kept = [
        item
        for item in latest.values()
        if int(item.get("num_frames", max_frames + 1)) <= max_frames
    ]
    kept.sort(
        key=lambda item: (
            str(item.get("task_id", "")),
            int(item.get("episode_index", 0)),
            str(item.get("source_id", "")),
        )
    )
    lines = "".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in kept
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(output, lines)
    summary = {
        "source_manifest": str(source.resolve()),
        "filtered_manifest": str(output.resolve()),
        "fps": fps,
        "max_seconds": max_seconds,
        "max_frames_inclusive": max_frames,
        "source_videos": len(latest),
        "kept_videos": len(kept),
        "dropped_videos": len(latest) - len(kept),
        "kept_fraction": len(kept) / len(latest) if latest else 0.0,
        "policy": "keep num_frames <= fps * max_seconds",
    }
    _atomic_write(
        output.with_suffix(".summary.json"),
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    args = parser.parse_args()
    if args.fps <= 0 or args.max_seconds <= 0:
        raise ValueError("--fps and --max-seconds must be positive")
    print(
        json.dumps(
            filter_manifest(
                args.source.resolve(),
                args.output.resolve(),
                fps=args.fps,
                max_seconds=args.max_seconds,
            ),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
