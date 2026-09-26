"""Replay raw DexJoCo actions directly and after raw->D324->raw round-trip."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import imageio
import pyarrow.parquet as pq
import yaml

from dataset.dexjoco_native import d324_to_native_action, native_action_to_d324
from dex_runtime.windows_local.d324_adapter import D324AdapterConfig, DexJoCoD324Adapter
from validation.validate_native_oracle_roundtrip import measure
from dex_runtime.windows_local.vendor import ensure_vendored_dexjoco

ensure_vendored_dexjoco()
from dexjoco_openpi_client.dexjoco_openpi_env import DexJoCoOpenPIEnv


def _load_actions(path: Path, episode_index: int) -> np.ndarray:
    table = pq.read_table(path, columns=["episode_index", "action"])
    episodes = np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)
    values = np.asarray(table["action"].combine_chunks().values).reshape(-1, 22).astype(np.float32)
    selected = values[episodes == int(episode_index)]
    if selected.size == 0:
        raise ValueError(f"episode_index={episode_index} not found in {path}")
    return selected


def _adapter(model_path: str | None) -> DexJoCoD324Adapter:
    return DexJoCoD324Adapter(
        D324AdapterConfig(
            single_arm_side="right",
            hand_qpos_source="allegro_fk",
            allegro_model_path=model_path,
            max_wrist_delta=None,
            max_hand_delta=None,
        )
    )


def _replay(
    *, config: dict[str, object], actions: np.ndarray, seed: int, transformed: bool,
    max_steps: int, model_path: str | None, video_dir: Path | None,
) -> dict[str, object]:
    adapter = _adapter(model_path)
    if transformed:
        d324 = native_action_to_d324(actions, dual_arm=False, adapter=adapter)
        recovered, _ = d324_to_native_action(d324, adapter=_adapter(model_path))
        replay_actions = recovered[:, :22]
        conversion = measure(actions, replay_actions)
    else:
        replay_actions = actions
        conversion = None

    env = DexJoCoOpenPIEnv(
        env_name=str(config["env_name"]),
        camera_mapping=config["camera_mapping"],
        seed=int(seed),
        rand_full=False,
        randomize_dynamics=False,
        dual_arm=False,
        prompt=str(config["prompt"]),
        render_mode="rgb_array",
        password=config.get("password"),
    )
    steps = min(len(replay_actions), int(max_steps)) if max_steps > 0 else len(replay_actions)
    executed = 0
    writers: dict[str, object] = {}
    try:
        env.start()
        env.reset()
        if video_dir is not None:
            video_dir.mkdir(parents=True, exist_ok=True)
            writers = {
                name: imageio.get_writer(video_dir / f"{name}.mp4", fps=30)
                for name in env.get_raw_images()
            }
            for name, writer in writers.items():
                writer.append_data(env.get_raw_images()[name])
        for action in replay_actions[:steps]:
            env.step(np.asarray(action, dtype=np.float32))
            executed += 1
            for name, writer in writers.items():
                writer.append_data(env.get_raw_images()[name])
            if env.is_done:
                break
        return {
            "seed": int(seed),
            "transformed": bool(transformed),
            "source_frames": int(len(actions)),
            "executed_steps": int(executed),
            "success": bool(env.is_success),
            "is_done": bool(env.is_done),
            "conversion": conversion,
            "video_dir": str(video_dir) if video_dir is not None else None,
        }
    finally:
        for writer in writers.values():
            writer.close()
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--episode-index", type=int, nargs="+", default=[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--allegro-model-path", default="assets/robots/wonik_allegro")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, default=None)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for episode_index in args.episode_index:
        actions = _load_actions(args.parquet, episode_index)
        for transformed, label in ((False, "A_raw"), (True, "B_roundtrip")):
            video_dir = (
                args.video_dir / f"episode_{episode_index:03d}" / label
                if args.video_dir is not None else None
            )
            rows.append(_replay(config=config, actions=actions, seed=args.seed + episode_index, transformed=transformed, max_steps=args.max_steps, model_path=args.allegro_model_path, video_dir=video_dir))
            output = {"parquet": str(args.parquet), "episodes": args.episode_index, "results": rows}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
            print(
                f"episode={episode_index} variant={label} success={rows[-1]['success']} "
                f"steps={rows[-1]['executed_steps']}",
                flush=True,
            )
    output = {"parquet": str(args.parquet), "episodes": args.episode_index, "results": rows}
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
