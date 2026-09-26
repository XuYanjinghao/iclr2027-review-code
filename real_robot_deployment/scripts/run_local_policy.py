#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from real_robot_deploy.config import load_config
from real_robot_deploy.controller import RISK_ACK, run_local_policy


def main() -> None:
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(
        description="Single-PC cameras + V3 Stage2 inference + dual-arm control"
    )
    parser.add_argument("--config", default=str(ROOT / "configs/deployment.yaml"))
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--acknowledge-risk", default="")
    args = parser.parse_args()
    run_local_policy(
        load_config(args.config),
        task_id=args.task_id,
        execute=args.execute,
        risk_ack=args.acknowledge_risk,
    )


if __name__ == "__main__":
    main()
