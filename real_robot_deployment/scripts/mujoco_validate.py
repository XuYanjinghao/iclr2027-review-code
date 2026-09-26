#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from real_robot_deploy.action_decoder import SafeActionDecoder
from real_robot_deploy.config import load_config
from real_robot_deploy.controller import _next_seed
from real_robot_deploy.d324 import load_codec
from real_robot_deploy.hardware import PhysicalState
from real_robot_deploy.local_policy import LocalStage2Policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict locally and replay the D324 chunk in MuJoCo")
    parser.add_argument("--config", default=str(ROOT / "configs/deployment.yaml"))
    parser.add_argument("--snapshot", required=True, help="NPZ from capture_snapshot.py")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--output", required=True, help="MP4 output")
    parser.add_argument("--camera", default="third_person")
    args = parser.parse_args()
    os.chdir(ROOT)
    config = load_config(args.config)
    snapshot = np.load(args.snapshot)
    state = PhysicalState(
        left_arm_q=snapshot["left_arm_q"], right_arm_q=snapshot["right_arm_q"],
        left_hand_deg=snapshot["left_hand_deg"], right_hand_deg=snapshot["right_hand_deg"],
        sampled_at=0.0,
    )
    images = list(snapshot["images"])
    codec = load_codec(config)
    decoder = SafeActionDecoder(codec, config["safety"])
    policy = LocalStage2Policy(config)
    policy.start_episode(episode_id="mujoco-validation", task_id=args.task_id)
    action = policy.predict(step=0, state_d324=decoder.state_to_d324(state), rgb_by_camera=images)

    import mujoco
    renderer = mujoco.Renderer(codec.model, height=480, width=640)
    writer = cv2.VideoWriter(
        str(Path(args.output).resolve()), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480)
    )
    seed = state
    try:
        for target in action:
            command, _ = decoder.decode(target, seed)
            codec.data.qpos[codec.arm_addr["left"]] = command.left_arm_q
            codec.data.qpos[codec.arm_addr["right"]] = command.right_arm_q
            from dataset.converter.real_robot_d324 import dex12_deg_to_q20
            codec.data.qpos[codec.hand_addr["left"]] = dex12_deg_to_q20(command.left_hand_deg)
            codec.data.qpos[codec.hand_addr["right"]] = dex12_deg_to_q20(command.right_hand_deg)
            mujoco.mj_forward(codec.model, codec.data)
            try:
                renderer.update_scene(codec.data, camera=args.camera)
            except ValueError:
                renderer.update_scene(codec.data)
            writer.write(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
            seed = _next_seed(command)
    finally:
        writer.release()
        renderer.close()
    print(Path(args.output).resolve())


if __name__ == "__main__":
    main()
