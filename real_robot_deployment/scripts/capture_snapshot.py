#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from real_robot_deploy.cameras import RealSenseRig
from real_robot_deploy.config import load_config
from real_robot_deploy.hardware import DualRobotHardware


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture one read-only real-robot snapshot")
    parser.add_argument("--config", default=str(ROOT / "configs/deployment.yaml"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    cameras = RealSenseRig(config["cameras"])
    hardware = DualRobotHardware(config, execute=False)
    try:
        cameras.open()
        hardware.open()
        state = hardware.read_state()
        images, _ = cameras.capture()
        np.savez_compressed(
            args.output,
            left_arm_q=state.left_arm_q,
            right_arm_q=state.right_arm_q,
            left_hand_deg=state.left_hand_deg,
            right_hand_deg=state.right_hand_deg,
            images=np.asarray(images, dtype=np.uint8),
        )
    finally:
        hardware.close()
        cameras.close()
    print(Path(args.output).resolve())


if __name__ == "__main__":
    main()
