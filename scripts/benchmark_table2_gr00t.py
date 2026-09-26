#!/usr/bin/env python
"""Benchmark the official GR00T N1.5 policy with its native GR-1 input."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from gr00t.experiment.data_config import load_data_config
from gr00t.model.policy import Gr00tPolicy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", default="nvidia/GR00T-N1.5-3B")
    parser.add_argument("--embodiment-tag", default="gr1")
    parser.add_argument("--data-config", default="fourier_gr1_arms_waist")
    parser.add_argument("--denoising-steps", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260923)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one CUDA GPU must be visible")
    rng = np.random.default_rng(args.seed)
    data_config = load_data_config(args.data_config)
    policy = Gr00tPolicy(
        model_path=args.model_path,
        modality_config=data_config.modality_config(),
        modality_transform=data_config.transform(),
        embodiment_tag=args.embodiment_tag,
        denoising_steps=args.denoising_steps,
        device="cuda:0",
    )
    observation = {
        "video.ego_view": rng.integers(0, 256, (1, 256, 256, 3), dtype=np.uint8),
        "state.left_arm": rng.random((1, 7), dtype=np.float32),
        "state.right_arm": rng.random((1, 7), dtype=np.float32),
        "state.left_hand": rng.random((1, 6), dtype=np.float32),
        "state.right_hand": rng.random((1, 6), dtype=np.float32),
        "state.waist": rng.random((1, 3), dtype=np.float32),
        "annotation.human.coarse_action": ["do your thing!"],
    }

    def infer() -> dict:
        result = policy.get_action(observation)
        for value in result.values():
            array = np.asarray(value)
            if not np.all(np.isfinite(array)):
                raise RuntimeError("GR00T produced non-finite actions")
        return result

    for _ in range(args.warmup):
        infer()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples: list[float] = []
    for _ in range(args.iterations):
        torch.cuda.synchronize()
        started = time.perf_counter_ns()
        infer()
        torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - started) / 1_000_000.0)

    parameters = sum(parameter.numel() for parameter in policy.model.parameters())
    trainable = sum(parameter.numel() for parameter in policy.model.parameters() if parameter.requires_grad)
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
        "method": "GR00T N1.5",
        "checkpoint": args.model_path,
        "implementation": "official NVIDIA Isaac-GR00T n1.5-release",
        "parameters": {"total": parameters, "trainable": trainable},
        "memory_bytes": {
            "peak_allocated": int(torch.cuda.max_memory_allocated()),
            "peak_reserved": int(torch.cuda.max_memory_reserved()),
        },
        "protocol": {
            "single_process": True,
            "batch_size": 1,
            "amp": "bfloat16",
            "denoising_steps": args.denoising_steps,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "camera_count": 1,
            "input_image_size": 256,
            "vision_tile_size": 224,
            "seed": args.seed,
        },
        "latency_ms": stats,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**result, "latency_ms": {k: v for k, v in stats.items() if k != "samples"}}))


if __name__ == "__main__":
    main()
