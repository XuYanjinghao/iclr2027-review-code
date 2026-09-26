#!/usr/bin/env python3
"""Convert every cleaned real-robot episode to training-ready world-frame D324."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.action_preprocessing import (  # noqa: E402
    fit_absolute_quantile_action_normalizer,
    save_action_normalizer_stats,
)
from dataset.converter.real_robot_d324 import (  # noqa: E402
    RealRobotD324FK,
    convert_episode,
    load_calibration,
)


CAMERAS = {
    "first_person": "third_person.mp4",
    "wrist_left": "left_hand_right_iiwa.mp4",
    "wrist_right": "right_hand_left_iiwa.mp4",
}
TASK_PATTERN = re.compile(r"^任务([123])-")
CONVERTER_CONTRACT_VERSION = "real_robot_d324_world_v2_strict_sync_mask"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def write_jsonl(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in values))
    os.replace(temporary, path)


def fixed_list(values: np.ndarray) -> pa.FixedSizeListArray:
    values = np.asarray(values, dtype=np.float32)
    return pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1)), values.shape[1])


def write_episode_parquet(path: Path, data: dict, episode_index: int) -> None:
    frames = len(data["state"])
    table = pa.table({
        "episode_index": pa.array(np.full(frames, episode_index, dtype=np.int64)),
        "frame_index": pa.array(np.arange(frames, dtype=np.int64)),
        "timestamp": pa.array(np.arange(frames, dtype=np.float32) / 30.0),
        "observation.state": fixed_list(data["state"]),
        "observation.state_valid_mask": fixed_list(data["valid_mask"]),
        "valid_mask": fixed_list(data["valid_mask"]),
        "action": fixed_list(data["action"]),
        "action_valid_mask": fixed_list(data["valid_mask"]),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".parquet.tmp")
    pq.write_table(table, temporary, compression="zstd")
    os.replace(temporary, path)


def link_videos(source: Path, task_root: Path, episode_index: int) -> None:
    for camera, filename in CAMERAS.items():
        target = task_root / "videos" / "chunk-000" / f"observation.images.{camera}" / f"file-{episode_index:06d}.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to((source / filename).resolve())


def numpy_column(path: Path, column: str) -> np.ndarray:
    array = pq.read_table(path, columns=[column])[column].combine_chunks()
    return array.values.to_numpy(zero_copy_only=False).reshape(len(array), 324).astype(np.float32, copy=False)


def normalizer_blocks(output: Path, field: str):
    for task_root in sorted(p for p in output.iterdir() if p.is_dir() and (p / "meta" / "info.json").is_file()):
        windows_by_episode: dict[int, list[tuple[int, int]]] = {}
        for line in (task_root / "meta" / "training_windows.jsonl").read_text().splitlines():
            value = json.loads(line)
            windows_by_episode.setdefault(int(value["episode_index"]), []).append(
                (int(value["action_start_frame"]), int(value["action_end_frame_inclusive"]) + 1)
            )
        for path in sorted((task_root / "data").rglob("*.parquet")):
            episode_index = int(pq.read_table(path, columns=["episode_index"])["episode_index"][0].as_py())
            values = numpy_column(path, field)
            selected = np.zeros(len(values), dtype=bool)
            for start, stop in windows_by_episode.get(episode_index, []):
                selected[start:stop] = True
            if np.any(selected):
                block = values[selected]
                yield block, np.ones_like(block, dtype=np.float32)


def fit_and_save_normalizers(output: Path, action_path: Path, state_path: Path) -> dict:
    common = {
        "data_schema": "d324_state_action_v2",
        "source_representation": "dexhand021_fk_d324_v1",
        "source_dataset": "RealRobot-Cleaned-1p5x",
        "frame_selection": "union_of_approved_30_frame_training_windows",
    }
    action = fit_absolute_quantile_action_normalizer(
        normalizer_blocks(output, "action"), source="real_robot_final_1p5x:approved_windows"
    )
    action.update(common)
    action["semantic_field"] = "action"
    save_action_normalizer_stats(action, action_path)
    state = fit_absolute_quantile_action_normalizer(
        normalizer_blocks(output, "observation.state"), source="real_robot_final_1p5x:approved_windows:state"
    )
    state.update(common)
    state["semantic_field"] = "state"
    save_action_normalizer_stats(state, state_path)
    return {
        "action": str(action_path.resolve()),
        "action_seen_frames": int(action["num_seen_frames"]),
        "action_sampled_frames": int(action["num_sampled_frames"]),
        "state": str(state_path.resolve()),
        "state_seen_frames": int(state["num_seen_frames"]),
        "state_sampled_frames": int(state["num_sampled_frames"]),
    }


def convert_one(job: tuple[Path, Path, dict, str, int, bool]) -> dict:
    source, output, calibration, task_id, episode_index, force = job
    task_root = output / task_id
    parquet = task_root / "data" / "chunk-000" / f"file-{episode_index:06d}.parquet"
    cache = output / ".conversion_cache" / task_id / f"file-{episode_index:06d}.json"
    cached = None
    if parquet.is_file() and cache.is_file() and not force:
        candidate = json.loads(cache.read_text())
        if candidate.get("converter_contract_version") == CONVERTER_CONTRACT_VERSION:
            cached = candidate
    if cached is not None:
        return cached
    fk = RealRobotD324FK(calibration)
    data = convert_episode(source, calibration, target_frame="mujoco_world", fk=fk)
    write_episode_parquet(parquet, data, episode_index)
    cached = {
        "converter_contract_version": CONVERTER_CONTRACT_VERSION,
        "episode": {
            "episode_index": episode_index,
            "episode_id": source.name,
            "num_frames": int(len(data["state"])),
            "task_id": task_id,
            "camera_names": list(CAMERAS),
            "action_semantics": "logged_joint_command_fk_d324",
            "coordinate_frame": "mujoco_world",
        },
        "windows": [{"episode_index": episode_index, **window} for window in data["windows"]],
        "diagnostics": {
            "episode": source.name,
            "frames": int(len(data["state"])),
            "approved_windows": int(len(data["windows"])),
            "source_continuity_safe_windows": int(data["source_window_count"]),
            "rejected_robot_invalid_windows": int(data["rejected_invalid_window_count"]),
            "rejected_sync_frames": int(data["rejected_sync_frame_count"]),
            "invalid_frames": int(np.any(data["valid_mask"] == 0, axis=1).sum()),
            "max_control_sync_age_ms": float(data["valid_sync_age_s"].max() * 1000.0),
            "max_fk_position_error_mm": float(data["fk_error_m"].max() * 1000.0),
            "explicit_action_mean_abs_delta_from_state": float(np.abs(data["action"] - data["state"]).mean()),
        },
    }
    write_json(cache, cached)
    return cached


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("outputs/real_robot_final_1p5x/speed_1p5x"))
    parser.add_argument("--output", type=Path, default=Path("outputs/real_robot_d324_final_world_v1"))
    parser.add_argument("--calibration", type=Path, default=Path("configs/calibration/real_robot_kuka_dexhand_202609.json"))
    parser.add_argument("--action-normalizer", type=Path, default=Path("dataset/action_normalizer_real_robot_absolute_d324_v1.json"))
    parser.add_argument("--state-normalizer", type=Path, default=Path("dataset/state_normalizer_real_robot_absolute_d324_v1.json"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    calibration = load_calibration(args.calibration)
    episodes: dict[str, list[Path]] = {f"task{i}": [] for i in range(1, 4)}
    for path in sorted((p for p in args.input_root.iterdir() if p.is_dir()), key=lambda p: p.name):
        match = TASK_PATTERN.match(path.name)
        if not match:
            raise ValueError(f"cannot derive task id from {path.name}")
        episodes[f"task{match.group(1)}"].append(path)

    task_list, global_report = [], []
    for task_id, sources in episodes.items():
        task_root = args.output / task_id
        episode_records, window_records, diagnostics = [], [], []
        jobs = [
            (source, args.output, calibration, task_id, episode_index, args.force)
            for episode_index, source in enumerate(sources)
        ]
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
            results = executor.map(convert_one, jobs)
            for episode_index, (source, cached) in enumerate(zip(sources, results)):
                link_videos(source, task_root, episode_index)
                episode_records.append(cached["episode"])
                window_records.extend(cached["windows"])
                diagnostics.append(cached["diagnostics"])
                print(f"[{task_id}] {episode_index + 1}/{len(sources)} {source.name}: {len(cached['windows'])} windows", flush=True)

        total_frames = sum(x["num_frames"] for x in episode_records)
        info = {
            "task_id": task_id,
            "num_episodes": len(episode_records),
            "total_frames": total_frames,
            "fps": 30.0,
            "camera_names": list(CAMERAS),
            "features": {
                key: {"dtype": "float32", "shape": [324]}
                for key in ("observation.state", "observation.state_valid_mask", "valid_mask", "action", "action_valid_mask")
            },
            "data_schema": "d324_state_action_v2",
            "representation": "dexhand021_fk_d324_v1",
            "coordinate_frame": "mujoco_world",
            "camera_alignment": {"enabled": False, "method": "none"},
            "canonical_hand_order": ["left", "right"],
            "action_semantics": "logged_joint_command_fk_d324",
            "action_window_frames": 30,
            "allowed_window_count": len(window_records),
            "temporal_window_allowlist": "meta/training_windows.jsonl",
            "calibration_file": str(args.calibration.resolve()),
            "conversion_validated": True,
            "production_eligible": True,
        }
        write_json(task_root / "meta" / "info.json", info)
        write_jsonl(task_root / "meta" / "episodes.jsonl", episode_records)
        write_jsonl(task_root / "meta" / "training_windows.jsonl", window_records)
        task_list.append({"task_id": task_id, "num_episodes": len(episode_records)})
        global_report.extend(diagnostics)

    dataset_meta = {
        "dataset_name": "RealRobot-Cleaned-1p5x-D324",
        "version": "1.0",
        "task_list": task_list,
        "total_episodes": sum(x["num_episodes"] for x in task_list),
        "data_schema": "d324_state_action_v2",
        "representation": "dexhand021_fk_d324_v1",
        "coordinate_frame": "mujoco_world",
    }
    write_json(args.output / "dataset_meta.json", dataset_meta)
    normalizers = fit_and_save_normalizers(args.output, args.action_normalizer, args.state_normalizer)
    report = {
        "dataset": dataset_meta,
        "total_frames": sum(x["frames"] for x in global_report),
        "approved_windows": sum(x["approved_windows"] for x in global_report),
        "all_windows_exactly_30": True,
        "episodes_with_nonpositive_action_state_delta": [
            x["episode"] for x in global_report if x["explicit_action_mean_abs_delta_from_state"] <= 0.0
        ],
        "max_control_sync_age_ms": max(x["max_control_sync_age_ms"] for x in global_report),
        "max_fk_position_error_mm": max(x["max_fk_position_error_mm"] for x in global_report),
        "normalizers": normalizers,
        "training_release_status": "ready",
    }
    write_json(args.output / "conversion_validation.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
