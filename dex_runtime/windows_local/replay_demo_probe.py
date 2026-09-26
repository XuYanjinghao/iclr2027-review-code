"""Replay processed DexJoCo D324 actions through the Windows-local simulator."""

from __future__ import annotations

import argparse
import os
import platform
from pathlib import Path

if platform.system() == "Windows":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import yaml

from .d324_adapter import D324AdapterConfig, DexJoCoD324Adapter
from .demo_replay import load_replay_episode, slice_replay_vectors
from .vendor import ensure_vendored_dexjoco

ensure_vendored_dexjoco()
from dexjoco_openpi_client.dexjoco_openpi_env import DexJoCoOpenPIEnv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("dex_runtime/third_party/dexjoco_sim/configs/rand_obj/water_plant.yaml"))
    parser.add_argument("--demo-path", type=Path, default=Path(r"D:\code\processed_data"))
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--replay-column", choices=("action", "observation.state"), default="action")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render-mode", choices=("rgb_array", "human"), default="rgb_array")
    parser.add_argument("--hand-qpos-source", choices=("allegro_fk", "first16", "zeros"), default="allegro_fk")
    parser.add_argument("--single-arm-side", choices=("right", "left"), default="right")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    task = str(cfg["env_name"])
    episode = load_replay_episode(
        args.demo_path,
        task_id=task,
        episode_index=args.episode_index,
        column=args.replay_column,
    )
    frame_indices, actions = slice_replay_vectors(
        episode,
        start_frame=args.start_frame,
        max_steps=args.steps,
        frame_stride=args.frame_stride,
    )
    dual_arm = cfg["robot_type"] == "dual_arm"

    env = DexJoCoOpenPIEnv(
        env_name=task,
        camera_mapping=cfg["camera_mapping"],
        seed=int(args.seed),
        rand_full=False,
        randomize_dynamics=False,
        dual_arm=dual_arm,
        prompt=cfg["prompt"],
        render_mode=args.render_mode,
        password=cfg.get("password"),
    )
    adapter = DexJoCoD324Adapter(
        D324AdapterConfig(
            single_arm_side=args.single_arm_side,
            hand_qpos_source=args.hand_qpos_source,
        )
    )

    env.start()
    try:
        env.reset()
        adapter.reset()
        print(
            f"task={task} episode={args.episode_index} column={args.replay_column} "
            f"frames={int(frame_indices[0])}:{int(frame_indices[-1])} count={len(frame_indices)}"
        )
        for local_step, (frame_idx, target) in enumerate(zip(frame_indices, actions)):
            current_before = adapter.observation_to_proprio_d324(env.get_obs(), dual_arm=dual_arm)
            target_pos = target[162 + 96 : 162 + 99]
            before_pos = current_before[162 + 96 : 162 + 99]
            env_action = adapter.action_d324_to_env_action(target, dual_arm=dual_arm)
            env.step(env_action)
            current_after = adapter.observation_to_proprio_d324(env.get_obs(), dual_arm=dual_arm)
            after_pos = current_after[162 + 96 : 162 + 99]
            if local_step < 5 or local_step % 4 == 3 or local_step == len(actions) - 1:
                print(
                    f"step={local_step:03d} frame={frame_idx:03d} "
                    f"target={_fmt(target_pos)} before={_fmt(before_pos)} after={_fmt(after_pos)} "
                    f"after_err={_fmt(after_pos - target_pos)}"
                )
        final = adapter.observation_to_proprio_d324(env.get_obs(), dual_arm=dual_arm)[162 + 96 : 162 + 99]
        final_target = actions[-1, 162 + 96 : 162 + 99]
        print(f"final_env_right={_fmt(final)} final_demo_target={_fmt(final_target)} final_err={_fmt(final - final_target)}")
    finally:
        env.close()
    return 0


def _fmt(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    return "[" + ", ".join(f"{float(x):+.4f}" for x in arr) + "]"


if __name__ == "__main__":
    raise SystemExit(main())
