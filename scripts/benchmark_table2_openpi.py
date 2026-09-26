#!/usr/bin/env python
"""Benchmark the official JAX π0.5 policy with a native DROID observation."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import jax
import numpy as np
from flax import nnx

from openpi.policies import policy_config
from openpi.shared import download
from openpi.training import config as training_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--config-name", default="pi05_droid")
    parser.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_droid")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260923)
    args = parser.parse_args()

    if len(jax.devices("gpu")) != 1:
        raise RuntimeError(f"exactly one JAX GPU is required, found {jax.devices('gpu')}")
    rng = np.random.default_rng(args.seed)
    config = training_config.get_config(args.config_name)
    checkpoint = download.maybe_download(args.checkpoint)
    policy = policy_config.create_trained_policy(config, checkpoint)
    observation = {
        "observation/exterior_image_1_left": rng.integers(
            0, 256, size=(224, 224, 3), dtype=np.uint8
        ),
        "observation/wrist_image_left": rng.integers(
            0, 256, size=(224, 224, 3), dtype=np.uint8
        ),
        "observation/joint_position": rng.random(7, dtype=np.float32),
        "observation/gripper_position": rng.random(1, dtype=np.float32),
        "prompt": "do something",
    }

    def infer() -> dict:
        result = policy.infer(observation)
        actions = np.asarray(result["actions"])
        if not np.all(np.isfinite(actions)):
            raise RuntimeError("π0.5 produced non-finite actions")
        return result

    for _ in range(args.warmup):
        infer()

    samples: list[float] = []
    for _ in range(args.iterations):
        started = time.perf_counter_ns()
        infer()
        samples.append((time.perf_counter_ns() - started) / 1_000_000.0)

    state = nnx.state(policy._model)
    leaves = jax.tree.leaves(state)
    parameters = int(sum(int(np.prod(value.shape)) for value in leaves if hasattr(value, "shape")))
    stats = {
        "median": statistics.median(samples),
        "mean": statistics.fmean(samples),
        "std": statistics.pstdev(samples),
        "p5": float(np.percentile(samples, 5)),
        "p95": float(np.percentile(samples, 95)),
        "min": min(samples),
        "max": max(samples),
        "samples": samples,
    }
    result = {
        "schema_version": 1,
        "method": "pi0.5",
        "checkpoint": str(checkpoint),
        "config_name": args.config_name,
        "implementation": "official openpi JAX",
        "parameters": {"total": parameters},
        "protocol": {
            "single_process": True,
            "batch_size": 1,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "camera_count": 2,
            "image_size": 224,
            "seed": args.seed,
            "jax_backend": jax.default_backend(),
        },
        "latency_ms": stats,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**result, "latency_ms": {k: v for k, v in stats.items() if k != "samples"}}))


if __name__ == "__main__":
    main()
