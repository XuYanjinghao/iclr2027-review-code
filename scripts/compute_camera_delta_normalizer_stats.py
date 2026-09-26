"""Compute actor-current-camera quantile statistics from Canonical D324 v4."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.action_preprocessing import save_action_normalizer_stats  # noqa: E402
from dataset.camera_delta import (  # noqa: E402
    camera_delta_d324_from_absolute,
    fit_camera_delta_quantile_action_normalizer,
)
from dataset.converter.egodex_geometry import SCHEMA_NAME  # noqa: E402
from dataset.temporal_sampling import build_temporal_sampling_plan  # noqa: E402


def _task_dirs(root: Path) -> list[Path]:
    if (root / "meta" / "info.json").exists():
        return [root]
    return sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and (path / "meta" / "info.json").exists()
    )


def _episode_splits(task: Path) -> dict[int, str]:
    result: dict[int, str] = {}
    path = task / "meta" / "episodes.jsonl"
    if not path.exists():
        return result
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        split = str((row.get("episode_metadata") or {}).get("split", "train"))
        result[int(row["episode_index"])] = split
    return result


def iter_camera_delta_blocks(
    dataset_root: Path,
    *,
    split: str,
    horizon: int,
    stride: int,
    source_fps: float,
    action_fps: float,
    video_fps: float,
    max_video_frames: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    columns = [
        "episode_index",
        "frame_index",
        "observation.state",
        "observation.state_valid_mask",
        "action",
        "action_valid_mask",
        "observation.camera_pose_world",
        "action_target_frame_index",
        "timestamp",
    ]
    for task in _task_dirs(dataset_root):
        info = json.loads((task / "meta" / "info.json").read_text(encoding="utf-8"))
        if info.get("data_schema") != SCHEMA_NAME:
            raise ValueError(
                f"{task} schema={info.get('data_schema')!r}; expected {SCHEMA_NAME!r}"
            )
        if info.get("representation") != "canonical_hand_d324_v1":
            raise ValueError(
                f"{task} representation={info.get('representation')!r}; "
                "expected 'canonical_hand_d324_v1'"
            )
        splits = _episode_splits(task)
        for parquet_path in sorted((task / "data").rglob("*.parquet")):
            frame = pd.read_parquet(parquet_path, columns=columns)
            for episode_index, episode in frame.groupby("episode_index", sort=True):
                if split != "all" and splits.get(int(episode_index), "train") != split:
                    continue
                episode = episode.sort_values("frame_index").reset_index(drop=True)
                states = np.asarray(episode["observation.state"].tolist(), dtype=np.float32)
                state_masks = np.asarray(
                    episode["observation.state_valid_mask"].tolist(), dtype=np.float32
                )
                actions = np.asarray(episode["action"].tolist(), dtype=np.float32)
                action_masks = np.asarray(
                    episode["action_valid_mask"].tolist(), dtype=np.float32
                )
                cameras = np.asarray(
                    episode["observation.camera_pose_world"].tolist(), dtype=np.float32
                ).reshape(-1, 4, 4)
                target_indices = episode["action_target_frame_index"].to_numpy(dtype=np.int64)
                target_indices = np.clip(target_indices, 0, len(cameras) - 1)
                sampling = build_temporal_sampling_plan(
                    num_frames=len(episode),
                    config={
                        "enabled": True,
                        "mode": "video_action_target_fps",
                        "video_fps": video_fps,
                        "action_fps": action_fps,
                        "max_video_frames": max_video_frames,
                        "source_fps_fallback": source_fps,
                    },
                    timestamps=episode["timestamp"].to_numpy(dtype=np.float64),
                    metadata_fps=source_fps,
                )
                action_indices = sampling.action_indices
                states = states[action_indices]
                state_masks = state_masks[action_indices]
                actions = actions[action_indices]
                action_masks = action_masks[action_indices]
                anchor_cameras = cameras[action_indices]
                target_cameras = cameras[target_indices[action_indices]]
                max_start = len(actions) - horizon
                if max_start < 0:
                    starts = [0]
                else:
                    starts = range(0, max_start + 1, max(1, stride))
                for start in starts:
                    end = min(start + horizon, len(actions))
                    yield camera_delta_d324_from_absolute(
                        actions[start:end],
                        states[start],
                        anchor_cameras[start],
                        target_cameras[start:end],
                        action_masks[start:end],
                        anchor_valid_mask=state_masks[start],
                    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("train", "val", "all"), default="train")
    parser.add_argument("--prediction-horizon", type=int, default=50)
    parser.add_argument("--actor-stride", type=int, default=2)
    parser.add_argument("--source-fps", type=float, default=30.0)
    parser.add_argument("--action-fps", type=float, default=20.0)
    parser.add_argument("--video-fps", type=float, default=2.0)
    parser.add_argument("--max-video-frames", type=int, default=64)
    parser.add_argument("--q-low", type=float, default=0.01)
    parser.add_argument("--q-high", type=float, default=0.99)
    parser.add_argument("--max-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_path).expanduser().resolve()
    stats = fit_camera_delta_quantile_action_normalizer(
        iter_camera_delta_blocks(
            root,
            split=args.split,
            horizon=args.prediction_horizon,
            stride=args.actor_stride,
            source_fps=args.source_fps,
            action_fps=args.action_fps,
            video_fps=args.video_fps,
            max_video_frames=args.max_video_frames,
        ),
        q_low=args.q_low,
        q_high=args.q_high,
        max_samples=args.max_samples,
        seed=args.seed,
        source=str(root),
        metadata={
            "semantic_field": "action",
            "data_schema": SCHEMA_NAME,
            "source_representation": "canonical_hand_d324_v1",
            "source_fps": args.source_fps,
            "action_fps": args.action_fps,
            "video_fps": args.video_fps,
            "max_video_frames": args.max_video_frames,
            "actor_stride": args.actor_stride,
            "prediction_horizon": args.prediction_horizon,
            "dataset_split": args.split,
        },
    )
    output = save_action_normalizer_stats(stats, args.output)
    print(f"saved camera-delta normalizer: {output}")
    print(f"sampled frames: {stats['num_sampled_frames']}")


if __name__ == "__main__":
    main()
