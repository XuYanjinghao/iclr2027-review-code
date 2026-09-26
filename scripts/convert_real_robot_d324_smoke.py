#!/usr/bin/env python3
"""Create a two-episode, explicit-action D324 smoke dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.converter.real_robot_d324 import convert_episode, load_calibration


CAMERAS = {
    "first_person": "third_person.mp4",
    "wrist_left": "left_hand_right_iiwa.mp4",
    "wrist_right": "right_hand_left_iiwa.mp4",
}


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("outputs/real_robot_final_1p5x/speed_1p5x"))
    parser.add_argument("--episodes", nargs="+", default=["任务3-25run_20260919_134245", "任务3-27run_20260919_141151"])
    parser.add_argument("--calibration", type=Path, default=Path("configs/calibration/real_robot_kuka_dexhand_202609.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/validation/real_robot_d324_smoke_world_v1/task3"))
    parser.add_argument("--target-frame", choices=["mujoco_world", "third_person_camera_opencv"], default="mujoco_world")
    parser.add_argument("--reference-normalizer", type=Path, default=Path("dataset/action_normalizer_dexjoco_absolute_d324_v1.json"))
    args = parser.parse_args()

    calibration = load_calibration(args.calibration, require_camera=args.target_frame != "mujoco_world")
    converted = [convert_episode(args.input_root / name, calibration, target_frame=args.target_frame) for name in args.episodes]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = {k: [] for k in ("episode_index", "frame_index", "timestamp", "observation.state", "observation.state_valid_mask", "valid_mask", "action", "action_valid_mask")}
    episodes_meta, windows_meta = [], []
    for episode_index, (name, data) in enumerate(zip(args.episodes, converted)):
        n = len(data["state"])
        for frame_index in range(n):
            rows["episode_index"].append(episode_index)
            rows["frame_index"].append(frame_index)
            rows["timestamp"].append(frame_index / 30.0)
            rows["observation.state"].append(data["state"][frame_index].tolist())
            rows["observation.state_valid_mask"].append(data["valid_mask"][frame_index].tolist())
            rows["valid_mask"].append(data["valid_mask"][frame_index].tolist())
            rows["action"].append(data["action"][frame_index].tolist())
            rows["action_valid_mask"].append(data["valid_mask"][frame_index].tolist())
        episodes_meta.append({
            "episode_index": episode_index, "episode_id": name, "num_frames": n, "task_id": "task3",
            "camera_names": list(CAMERAS), "action_semantics": "logged_joint_command_fk_d324",
            "coordinate_frame": data["coordinate_frame"], "valid_30_frame_windows": len(data["windows"]),
        })
        for window in data["windows"]:
            windows_meta.append({"episode_index": episode_index, **window})
        for camera, source_name in CAMERAS.items():
            destination = args.output / "videos" / "chunk-000" / f"observation.images.{camera}" / f"file-{episode_index:06d}.mp4"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() or destination.is_symlink():
                destination.unlink()
            destination.symlink_to((args.input_root / name / source_name).resolve())

    table = pa.table({
        "episode_index": pa.array(rows["episode_index"], type=pa.int64()),
        "frame_index": pa.array(rows["frame_index"], type=pa.int64()),
        "timestamp": pa.array(rows["timestamp"], type=pa.float32()),
        **{key: pa.array(rows[key], type=pa.list_(pa.float32())) for key in rows if key not in {"episode_index", "frame_index", "timestamp"}},
    })
    parquet = args.output / "data" / "chunk-000" / "file-000.parquet"
    parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet)
    info = {
        "task_id": "task3", "num_episodes": len(converted), "total_frames": table.num_rows, "fps": 30.0,
        "camera_names": list(CAMERAS), "data_schema": "d324_state_action_v2" if args.target_frame == "mujoco_world" else "d324_state_action_camera_v4",
        "representation": "dexhand021_fk_d324_v1", "coordinate_frame": args.target_frame,
        "camera_alignment": {"enabled": args.target_frame != "mujoco_world", "method": "none" if args.target_frame == "mujoco_world" else "verified_rigid_transform"},
        "stage2_coordinate_compatible": True,
        "conversion_validated": True,
        "production_eligible": False,
        "canonical_hand_order": ["left", "right"], "action_semantics": "logged_joint_command_fk_d324",
        "action_window_frames": 30, "allowed_window_count": len(windows_meta),
        "temporal_window_allowlist": "meta/training_windows.jsonl",
        "calibration_file": str(args.calibration.resolve()),
    }
    _write_json(args.output / "meta" / "info.json", info)
    (args.output / "meta" / "episodes.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in episodes_meta))
    (args.output / "meta" / "training_windows.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in windows_meta))
    reference_stats = json.loads(args.reference_normalizer.read_text())
    reference_low = np.asarray(reference_stats["action_q01"], dtype=np.float32)
    reference_high = np.asarray(reference_stats["action_q99"], dtype=np.float32)
    allowed_actions = []
    allowed_masks = []
    for data in converted:
        for window in data["windows"]:
            start = int(window["action_start_frame"])
            stop = int(window["action_end_frame_inclusive"]) + 1
            allowed_actions.append(data["action"][start:stop])
            allowed_masks.append(data["valid_mask"][start:stop] > 0.5)
    audited_actions = np.concatenate(allowed_actions, axis=0)
    audited_masks = np.concatenate(allowed_masks, axis=0)
    out_of_reference = audited_masks & (
        (audited_actions < reference_low) | (audited_actions > reference_high)
    )
    hand_slices = {
        "finger_rotation": np.r_[0:90, 162:252],
        "palm_rotation": np.r_[90:96, 252:258],
        "wrist_position": np.r_[96:99, 258:261],
        "keypoints": np.r_[99:162, 261:324],
    }
    normalizer_audit = {
        "reference": str(args.reference_normalizer.resolve()),
        "audited_action_rows": int(len(audited_actions)),
        "out_of_q01_q99_fraction": float(out_of_reference.sum() / audited_masks.sum()),
        "frames_with_any_out_of_q01_q99": float(np.any(out_of_reference, axis=1).mean()),
        "by_component": {
            name: float(out_of_reference[:, indices].sum() / audited_masks[:, indices].sum())
            for name, indices in hand_slices.items()
        },
    }
    frozen_codec_compatible = normalizer_audit["out_of_q01_q99_fraction"] <= 0.01
    report = {
        "episodes": [
            {
                "episode": name, "frames": len(data["state"]), "windows": len(data["windows"]),
                "source_continuity_safe_windows": data["source_window_count"],
                "rejected_robot_invalid_windows": data["rejected_invalid_window_count"],
                "max_control_sync_age_ms": float(data["valid_sync_age_s"].max() * 1000),
                "max_fk_position_error_mm": float(data["fk_error_m"].max() * 1000),
                "explicit_action_mean_abs_delta_from_state": float(np.abs(data["action"] - data["state"]).mean()),
                "invalid_frames": int(np.any(data["valid_mask"] == 0, axis=1).sum()),
            } for name, data in zip(args.episodes, converted)
        ],
        "left_right_pairing": calibration["physical_pairing"],
        "all_windows_exactly_30": all(x["action_end_frame_inclusive"] - x["action_start_frame"] + 1 == 30 for x in windows_meta),
        "camera_calibration_status": calibration["third_person_camera_from_world"]["status"],
        "camera_extrinsic_required_for_this_dataset": args.target_frame != "mujoco_world",
        "stage2_data_schema": "d324_state_action_v2" if args.target_frame == "mujoco_world" else "d324_state_action_camera_v4",
        "d324_layout": {
            "hand_order": ["left", "right"],
            "finger_rotation_order": ["index", "middle", "pinky", "ring", "thumb"],
            "keypoint_order": ["wrist", "thumb", "index", "middle", "ring", "pinky"],
        },
        "reference_normalizer_audit": normalizer_audit,
        "existing_frozen_codec_compatible": frozen_codec_compatible,
        "training_release_status": "ready" if frozen_codec_compatible else "blocked_retrain_or_adapt_action_codec",
    }
    _write_json(args.output / "validation_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
