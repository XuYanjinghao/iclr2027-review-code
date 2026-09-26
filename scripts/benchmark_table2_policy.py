#!/usr/bin/env python
"""Measure Table-2 deployment metrics for the in-process DexJoCo V3 policy.

The timed region is the complete policy call: observation conversion, image/state
preprocessing, visual encoding, action generation, decoding, CPU copy, and action
postprocessing. Model construction, checkpoint I/O, torch.compile, and warmup are
excluded. The script intentionally runs one process and one batch on one visible GPU.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from dex_runtime.windows_local.http_policy_client import DexJoCoRequestSpec
from dex_runtime.windows_local.local_policy_client import DexJoCoLocalPolicyClient


warnings.filterwarnings(
    "ignore",
    message=r"`torch\.backends\.cuda\.sdp_kernel\(\)` is deprecated.*",
    category=FutureWarning,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task-id", default="pick_bucket")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--use-rtc", action="store_true")
    return parser.parse_args()


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is forbidden for Table 2")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Expose exactly one GPU (for example CUDA_VISIBLE_DEVICES=0); "
            f"found {torch.cuda.device_count()}"
        )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    checkpoint = str(Path(args.checkpoint).resolve())
    config = str(Path(args.config).resolve())

    context_before = int(torch.cuda.memory_allocated(device))
    client = DexJoCoLocalPolicyClient(
        runner_mode="v3_stage2",
        config_path=config,
        checkpoint_path=checkpoint,
        device="cuda",
        use_amp=True,
        visual_mode="rgb",
        allow_synthetic_demo=True,
        policy_hz=30.0,
        controller_hz=30.0,
        rtc_execute_horizon=8,
        max_rtc_delay_steps=12,
    )
    client.encode_demo("table2", "synthetic", task_id=args.task_id)
    backend = client.runner.backend
    camera_count = len(client.expected_camera_names)
    rgb = np.random.default_rng(args.seed).integers(
        0,
        256,
        size=(camera_count, args.image_size, args.image_size, 3),
        dtype=np.uint8,
    )
    proprio = np.zeros(client.health()["dof"], dtype=np.float32)
    camera_mask = np.ones(camera_count, dtype=bool)

    def infer(step: int) -> None:
        spec = DexJoCoRequestSpec(
            robot_id="table2",
            task_id=args.task_id,
            episode_id="table2",
            step=step,
            metadata={},
        )
        if args.use_rtc:
            observation = client._observation(
                spec=spec,
                proprio_d324=proprio,
                rgb=rgb,
                visual_features=None,
                vision_attention_mask=None,
                camera_valid_mask=camera_mask,
            )
            horizon = int(client.health()["horizon"])
            dof = int(client.health()["dof"])
            client.runner.infer_strict(
                observation,
                previous_action_chunk=np.zeros((horizon, dof), dtype=np.float32),
                inference_delay=0,
                execute_horizon=min(8, horizon),
                prefix_attention_schedule="exp",
                max_guidance_weight=5.0,
            )
        else:
            client.infer(
                spec=spec,
                proprio_d324=proprio,
                rgb=rgb,
                camera_valid_mask=camera_mask,
            )

    for step in range(args.warmup):
        infer(step)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    latencies_ms: list[float] = []
    for offset in range(args.iterations):
        torch.cuda.synchronize(device)
        started = time.perf_counter_ns()
        infer(args.warmup + offset)
        torch.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)

    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    parameters = sum(parameter.numel() for parameter in backend.model.parameters())
    trainable = sum(
        parameter.numel() for parameter in backend.model.parameters() if parameter.requires_grad
    )
    # A deployment-only graph has already omitted the online DiT and action
    # encoder.  Retain the subtraction below for auditing legacy/full runners so
    # both paths report the same active-inference definition.
    inactive_modules = (
        ()
        if getattr(backend.model, "deployment_only", False)
        else (backend.model.dit, backend.model.action_student)
    )
    inactive_parameters = {
        id(parameter): parameter
        for module in inactive_modules
        for parameter in module.parameters()
    }
    active_parameters = parameters - sum(
        parameter.numel() for parameter in inactive_parameters.values()
    )
    result = {
        "schema_version": 1,
        "method": "ARPG",
        "checkpoint": checkpoint,
        "config": config,
        "task_id": args.task_id,
        "protocol": {
            "gpu_visible_index": 0,
            "gpu_name": torch.cuda.get_device_name(device),
            "single_process": True,
            "batch_size": 1,
            "amp": True,
            "rtc": bool(args.use_rtc),
            "warmup": args.warmup,
            "iterations": args.iterations,
            "camera_count": camera_count,
            "image_size": args.image_size,
            "seed": args.seed,
            "deployment_only": bool(
                getattr(backend.model, "deployment_only", False)
            ),
        },
        "parameters": {
            "active_inference": active_parameters,
            "resident_total": parameters,
            "trainable": trainable,
        },
        "memory_bytes": {
            "context_before_load": context_before,
            "steady_allocated": int(torch.cuda.memory_allocated(device)),
            "peak_allocated": peak_allocated,
            "peak_reserved": peak_reserved,
        },
        "latency_ms": {
            "median": statistics.median(latencies_ms),
            "mean": statistics.fmean(latencies_ms),
            "std": statistics.pstdev(latencies_ms),
            "p5": percentile(latencies_ms, 5),
            "p95": percentile(latencies_ms, 95),
            "min": min(latencies_ms),
            "max": max(latencies_ms),
            "samples": latencies_ms,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "latency_ms"}))
    print(json.dumps({"latency_ms": {key: value for key, value in result["latency_ms"].items() if key != "samples"}}))


if __name__ == "__main__":
    main()
