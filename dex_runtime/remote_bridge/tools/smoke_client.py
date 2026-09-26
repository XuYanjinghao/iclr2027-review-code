"""Small HTTP smoke client for the runtime bridge.

This script intentionally avoids importing Isaac Sim or Dex model code. It is
safe to run from WSL or Windows as long as `requests` and `numpy` are installed.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict

import numpy as np
import requests


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke-test a Dex runtime bridge server.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--demo-id", default="demo_001")
    parser.add_argument("--demo-path", default=None)
    parser.add_argument("--robot-id", default="hand12")
    parser.add_argument("--platform-id", default="smoke")
    parser.add_argument("--proprio-dim", type=int, default=324)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--print-action-head", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    base_url = args.base_url.rstrip("/")

    health = _request("GET", f"{base_url}/health", timeout=args.timeout)
    print("health:")
    print(json.dumps(health, indent=2, ensure_ascii=False))

    encode_payload: Dict[str, Any] = {
        "demo_id": args.demo_id,
        "demo_path": args.demo_path,
        "platform_id": args.platform_id,
    }
    encoded = _request("POST", f"{base_url}/encode_demo", json=encode_payload, timeout=args.timeout)
    print("encode_demo:")
    print(json.dumps(encoded, indent=2, ensure_ascii=False))

    for step in range(max(args.steps, 1)):
        proprio = np.zeros(args.proprio_dim, dtype=np.float32)
        infer_payload = {
            "robot_id": args.robot_id,
            "platform_id": args.platform_id,
            "step": step,
            "proprio": proprio.tolist(),
            "timestamp": time.time(),
        }
        out = _request("POST", f"{base_url}/infer", json=infer_payload, timeout=args.timeout)
        if out.get("status") != "ok":
            raise RuntimeError(f"infer failed: {out}")
        action = np.asarray(out["action"], dtype=np.float32)
        print(
            f"infer step={step} shape={tuple(action.shape)} "
            f"min={float(action.min()):.6f} max={float(action.max()):.6f} "
            f"latency_ms={out.get('latency_ms')}"
        )
        if args.print_action_head:
            print(action[:1, :8])
    return 0


def _request(method: str, url: str, **kwargs: Any) -> Any:
    response = requests.request(method, url, **kwargs)
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    raise SystemExit(main())
