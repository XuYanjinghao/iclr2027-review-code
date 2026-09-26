#!/usr/bin/env python
"""Run one benchmark command and record its process-level NVML peak VRAM."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pynvml


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--interval-ms", type=float, default=5.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command is required after --")
    return args, command


def descendants(root_pid: int) -> set[int]:
    children: dict[int, list[int]] = {}
    proc = Path("/proc")
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().split()
            parent = int(fields[3])
            children.setdefault(parent, []).append(int(entry.name))
        # A short-lived download/worker process can disappear between listing
        # /proc and opening its stat file. Treat every OS-level lookup race as
        # a skipped sample; the next 5 ms poll will observe the stable tree.
        except (OSError, ValueError, IndexError):
            continue
    found = {root_pid}
    pending = [root_pid]
    while pending:
        for child in children.get(pending.pop(), []):
            if child not in found:
                found.add(child)
                pending.append(child)
    return found


def main() -> int:
    args, command = parse_args()
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    baseline_total = int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
    process = subprocess.Popen(command, env=os.environ.copy())
    peak_process = 0
    peak_device = baseline_total
    samples = 0
    stop = threading.Event()

    try:
        while process.poll() is None:
            pids = descendants(process.pid)
            used = 0
            try:
                compute = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            except pynvml.NVMLError:
                compute = []
            for item in compute:
                if int(item.pid) in pids and item.usedGpuMemory is not None:
                    used += int(item.usedGpuMemory)
            peak_process = max(peak_process, used)
            peak_device = max(peak_device, int(pynvml.nvmlDeviceGetMemoryInfo(handle).used))
            samples += 1
            stop.wait(args.interval_ms / 1000.0)
        return_code = process.wait()
    finally:
        pynvml.nvmlShutdown()

    result = {
        "schema_version": 1,
        "gpu_physical_index": args.gpu,
        "sampling_interval_ms": args.interval_ms,
        "samples": samples,
        "command": command,
        "return_code": return_code,
        "baseline_device_used_bytes": baseline_total,
        "peak_process_used_bytes": peak_process,
        "peak_device_used_bytes": peak_device,
        "peak_device_increment_bytes": max(0, peak_device - baseline_total),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    return return_code


if __name__ == "__main__":
    sys.exit(main())
