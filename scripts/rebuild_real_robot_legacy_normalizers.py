#!/usr/bin/env python3
"""Rebuild the legacy real-robot normalizers used by the action codec."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.action_preprocessing import (  # noqa: E402
    action_normalizer_fingerprint,
    fit_absolute_quantile_action_normalizer,
    save_action_normalizer_stats,
)


def _numpy_column(path: Path, column: str) -> np.ndarray:
    array = pq.read_table(path, columns=[column])[column].combine_chunks()
    return (
        array.values.to_numpy(zero_copy_only=False)
        .reshape(len(array), 324)
        .astype(np.float32, copy=False)
    )


def _normalizer_blocks(dataset_root: Path, field: str):
    task_roots = sorted(
        path
        for path in dataset_root.iterdir()
        if path.is_dir() and (path / "meta" / "info.json").is_file()
    )
    for task_root in task_roots:
        windows_by_episode: dict[int, list[tuple[int, int]]] = {}
        allowlist = task_root / "meta" / "training_windows.jsonl"
        for line in allowlist.read_text(encoding="utf-8").splitlines():
            value = json.loads(line)
            windows_by_episode.setdefault(int(value["episode_index"]), []).append(
                (
                    int(value["action_start_frame"]),
                    int(value["action_end_frame_inclusive"]) + 1,
                )
            )

        for parquet_path in sorted((task_root / "data").rglob("*.parquet")):
            episode_column = pq.read_table(
                parquet_path, columns=["episode_index"]
            )["episode_index"]
            episode_index = int(episode_column[0].as_py())
            values = _numpy_column(parquet_path, field)
            selected = np.zeros(len(values), dtype=bool)
            for start, stop in windows_by_episode.get(episode_index, []):
                selected[start:stop] = True
            if np.any(selected):
                block = values[selected]
                yield block, np.ones_like(block, dtype=np.float32)


def _fit(dataset_root: Path, field: str) -> dict:
    suffix = "" if field == "action" else ":state"
    stats = fit_absolute_quantile_action_normalizer(
        _normalizer_blocks(dataset_root, field),
        source=f"real_robot_final_1p5x:approved_windows{suffix}",
    )
    stats.update(
        {
            "data_schema": "d324_state_action_v2",
            "source_representation": "dexhand021_fk_d324_v1",
            "source_dataset": "RealRobot-Cleaned-1p5x",
            "frame_selection": "union_of_approved_30_frame_training_windows",
            "semantic_field": "action" if field == "action" else "state",
        }
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--action-output", type=Path, required=True)
    parser.add_argument("--state-output", type=Path, required=True)
    args = parser.parse_args()

    action = _fit(args.dataset_root, "action")
    state = _fit(args.dataset_root, "observation.state")
    save_action_normalizer_stats(action, args.action_output)
    save_action_normalizer_stats(state, args.state_output)
    print(
        json.dumps(
            {
                "action_output": str(args.action_output),
                "action_fingerprint": action_normalizer_fingerprint(action),
                "action_seen_frames": action["num_seen_frames"],
                "action_sampled_frames": action["num_sampled_frames"],
                "state_output": str(args.state_output),
                "state_fingerprint": action_normalizer_fingerprint(state),
                "state_seen_frames": state["num_seen_frames"],
                "state_sampled_frames": state["num_sampled_frames"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
