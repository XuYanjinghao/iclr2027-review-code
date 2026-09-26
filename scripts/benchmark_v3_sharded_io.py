#!/usr/bin/env python
"""Measure sequential shard throughput against a calibrated V3 consumer rate."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.v3.sharded_records import V3_VISUAL_BYTES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--chunk-mib", type=int, default=32)
    parser.add_argument("--safety-factor", type=float, default=1.5)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    calibration = json.loads(Path(args.calibration).expanduser().read_text(encoding="utf-8"))
    selected = manifest.get("shards", [])[: max(1, args.shards)]
    if not selected:
        raise ValueError(f"No shards in {root}")
    chunk_bytes = max(1, args.chunk_mib) << 20
    buffer = bytearray(chunk_bytes)
    view = memoryview(buffer)
    total_bytes = 0
    start = time.perf_counter()
    for shard in selected:
        with (root / shard["path"]).open("rb", buffering=0) as stream:
            while count := stream.readinto(view):
                total_bytes += int(count)
    elapsed = time.perf_counter() - start
    available = total_bytes / max(elapsed, 1e-9)
    batch_size = int(calibration["per_device_batch_size"])
    step_seconds = float(calibration["wall_step_seconds"])
    required = batch_size * V3_VISUAL_BYTES / max(step_seconds, 1e-9) * float(args.safety_factor)
    result = {
        "eligible": available >= required,
        "batch_size": batch_size,
        "calibrated_wall_step_seconds": step_seconds,
        "measured_sequential_mib_s": available / (1 << 20),
        "required_sequential_mib_s": required / (1 << 20),
        "safety_factor": float(args.safety_factor),
        "bytes_read": total_bytes,
        "elapsed_seconds": elapsed,
        "nvme_staging_recommended": available < required,
    }
    encoded = json.dumps(result, indent=2, sort_keys=True)
    print(encoded)
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded + "\n", encoding="utf-8")
    if not result["eligible"]:
        raise SystemExit(4)


if __name__ == "__main__":
    main()
