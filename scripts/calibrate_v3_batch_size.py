#!/usr/bin/env python
"""Find the largest reproducible V3 microbatch with a configured memory reserve."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.v3_pipeline_marker import _load_config


OOM_MARKERS = ("CUDA out of memory", "OutOfMemoryError", "CUDA error: out of memory")


def _aligned(value: int, step: int) -> int:
    return max(step, value // step * step)


def _ceil_aligned(value: int, step: int) -> int:
    return max(step, (value + step - 1) // step * step)


def _candidate_step(config_path: str | Path, requested_step: int) -> tuple[int, int]:
    """Return a search quantum whose candidates satisfy loader chunking."""
    cfg, _ = _load_config(Path(config_path))
    training_batch = int(dict(cfg.get("training", {})).get("batch_size", 1))
    loader_batch = int(
        dict(cfg.get("data", {})).get("train_loader_batch_size", training_batch)
    )
    if loader_batch <= 0:
        raise ValueError("data.train_loader_batch_size must be > 0")
    return math.lcm(max(1, int(requested_step)), loader_batch), loader_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-batch-size", type=int, default=8)
    parser.add_argument("--max-batch-size", type=int, default=256)
    parser.add_argument("--batch-step", type=int, default=8)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--work-dir", default="/tmp/v3_batch_calibration")
    args = parser.parse_args()
    step, loader_batch = _candidate_step(args.config, args.batch_step)
    minimum = _ceil_aligned(args.min_batch_size, step)
    maximum = _aligned(args.max_batch_size, step)
    if maximum < minimum:
        raise ValueError(
            "max-batch-size must include at least one candidate aligned to "
            f"train_loader_batch_size={loader_batch} and batch_step={args.batch_step}"
        )
    print(
        "[v3-calibration] candidate alignment: "
        f"loader_batch_size={loader_batch}, requested_step={args.batch_step}, "
        f"effective_step={step}, range={minimum}..{maximum}",
        flush=True,
    )
    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    results: dict[int, dict | None] = {}

    def trial(batch_size: int) -> bool:
        if batch_size in results:
            return results[batch_size] is not None and bool(results[batch_size].get("eligible"))
        result_path = work_dir / f"batch_calibration_bs{batch_size}.json"
        output_dir = work_dir / f"run_bs{batch_size}"
        command = [
            sys.executable, "-u", "-m", "train.train",
            "--config", args.config,
            "--batch-size-override", str(batch_size),
            "--calibration-steps", str(args.steps),
            "--calibration-output", str(result_path),
            "--dataloader_num_workers", str(args.num_workers),
            "--output_dir", str(output_dir),
            "--checkpoint_dir", str(output_dir),
            "--no_log_file",
        ]
        print("[v3-calibration]", " ".join(command), flush=True)
        completed = subprocess.run(
            command,
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "WANDB_MODE": "disabled"},
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        log_path = work_dir / f"batch_calibration_bs{batch_size}.log"
        log_path.write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0:
            if any(marker in completed.stdout for marker in OOM_MARKERS):
                results[batch_size] = None
                print(f"[v3-calibration] batch={batch_size} OOM")
                return False
            raise RuntimeError(
                f"V3 calibration batch={batch_size} failed with exit={completed.returncode}; see {log_path}"
            )
        result = json.loads(result_path.read_text(encoding="utf-8"))
        results[batch_size] = result
        print(
            f"[v3-calibration] batch={batch_size} peak={result['peak_memory_gib']:.2f}GiB "
            f"eligible={result['eligible']}"
        )
        return bool(result["eligible"])

    if not trial(minimum):
        raise RuntimeError(f"Minimum batch size {minimum} is not eligible")
    best = minimum
    candidate = minimum
    first_failure = maximum + step
    while candidate < maximum:
        candidate = min(maximum, _aligned(candidate * 2, step))
        if trial(candidate):
            best = candidate
            if candidate == maximum:
                break
        else:
            first_failure = candidate
            break
    low = best + step
    high = min(maximum, first_failure - step)
    while low <= high:
        slots = (high - low) // step
        candidate = low + (slots // 2) * step
        if trial(candidate):
            best = candidate
            low = candidate + step
        else:
            high = candidate - step
    selected_path = work_dir / f"batch_calibration_bs{best}.json"
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(selected_path, output)
    print(json.dumps({"selected_batch_size": best, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
