#!/usr/bin/env python3
"""Round-trip D324 into real robot commands and render glove-centric replay."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.converter.real_robot_d324 import (  # noqa: E402
    DEX12_SUFFIXES,
    RealRobotD324FK,
    dex12_deg_to_q20,
    load_calibration,
)


def source_commands(episode_dir: Path) -> dict[str, np.ndarray]:
    complete = json.loads((episode_dir / "_COMPLETE.json").read_text())
    timeline = [json.loads(x) for x in (episode_dir / "timeline.jsonl").read_text().splitlines()]
    control = pd.read_csv(complete["matched_control_csv"], low_memory=False)
    query = np.asarray([x["server_time_ns"] for x in timeline], dtype=np.float64) / 1e9
    times = control["time_unix"].to_numpy(dtype=np.float64)
    index = np.clip(np.searchsorted(times, query, side="right") - 1, 0, len(control) - 1)
    rows = control.iloc[index]
    values = {}
    for side in ("left", "right"):
        values[f"{side}_arm"] = rows[[f"{side}_iiwa_cmd_{i}_rad" for i in range(1, 8)]].to_numpy(float)
        values[f"{side}_hand"] = rows[[f"{side}_dex_cmd_{name}_deg" for name in DEX12_SUFFIXES]].to_numpy(float)
    return values


def approved_frame_mask(dataset_root: Path, episode_index: int, frames: int) -> np.ndarray:
    mask = np.zeros(frames, dtype=bool)
    for line in (dataset_root / "meta" / "training_windows.jsonl").read_text().splitlines():
        record = json.loads(line)
        if int(record["episode_index"]) != episode_index:
            continue
        start = int(record["action_start_frame"])
        stop = int(record["action_end_frame_inclusive"]) + 1
        mask[start:stop] = True
    return mask


def render_comparison(
    fk: RealRobotD324FK,
    decoded: dict[str, np.ndarray],
    source_video: Path,
    output: Path,
    *,
    stride: int,
) -> None:
    import mujoco

    renderer = mujoco.Renderer(fk.model, height=480, width=640)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(fk.model, camera)
    camera.lookat[:] = [0.25, 0.0, 0.55]
    camera.distance = 1.9
    camera.azimuth = 135.0
    camera.elevation = -22.0
    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {source_video}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".mp4v.mp4")
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), 30.0 / stride, (1920, 540))
    if not writer.isOpened():
        raise RuntimeError(f"cannot create {temporary}")
    left_arm_display = fk.arm_addr["left"]
    right_arm_display = fk.arm_addr["right"]
    for frame_index in range(len(decoded["left_hand"])):
        ok, image = capture.read()
        if not ok:
            break
        if frame_index % stride:
            continue
        # Same glove-centric convention used by DualRealTwinViewer during collection:
        # left channel (physical right iiwa + left hand) is shown on simulation left.
        fk.data.qpos[left_arm_display] = decoded["right_arm"][frame_index]
        fk.data.qpos[right_arm_display] = decoded["left_arm"][frame_index]
        fk.data.qpos[fk.hand_addr["left"]] = dex12_deg_to_q20(decoded["left_hand"][frame_index])
        fk.data.qpos[fk.hand_addr["right"]] = dex12_deg_to_q20(decoded["right_hand"][frame_index])
        fk.data.qvel[:] = 0.0
        mujoco.mj_forward(fk.model, fk.data)
        renderer.update_scene(fk.data, camera=camera)
        sim = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        real = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
        sim = cv2.resize(sim, (960, 540), interpolation=cv2.INTER_AREA)
        cv2.putText(real, "recorded third_person", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(sim, "D324 round-trip MuJoCo (glove-centric)", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(sim, f"frame {frame_index}", (24, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(np.concatenate([real, sim], axis=1))
    writer.release()
    capture.release()
    renderer.close()
    ffmpeg = Path(sys.executable).parent / "ffmpeg"
    if ffmpeg.exists():
        import subprocess
        subprocess.run([
            str(ffmpeg), "-y", "-loglevel", "error", "-i", str(temporary),
            "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(output),
        ], check=True)
        temporary.unlink()
    else:
        temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("outputs/validation/real_robot_d324_smoke_world_v1/task3"))
    parser.add_argument("--source-root", type=Path, default=Path("outputs/real_robot_final_1p5x/speed_1p5x"))
    parser.add_argument("--calibration", type=Path, default=Path("configs/calibration/real_robot_kuka_dexhand_202609.json"))
    parser.add_argument("--render-stride", type=int, default=3)
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--episode", action="append", default=[])
    args = parser.parse_args()
    calibration = load_calibration(args.calibration)
    fk = RealRobotD324FK(calibration)
    table = pq.read_table(args.dataset / "data" / "chunk-000" / "file-000.parquet").to_pandas()
    episode_records = [json.loads(x) for x in (args.dataset / "meta" / "episodes.jsonl").read_text().splitlines()]
    if args.episode:
        selected = set(args.episode)
        episode_records = [x for x in episode_records if x["episode_id"] in selected]
        missing = selected - {x["episode_id"] for x in episode_records}
        if missing:
            raise ValueError(f"unknown episode(s): {sorted(missing)}")
    reports = []
    for episode in episode_records:
        episode_index = int(episode["episode_index"])
        name = episode["episode_id"]
        frame_table = table[table["episode_index"] == episode_index].sort_values("frame_index")
        actions = np.stack(frame_table["action"].to_numpy()).astype(np.float64)
        valid = np.stack(frame_table["action_valid_mask"].to_numpy()).all(axis=1)
        source = source_commands(args.source_root / name)
        approved = approved_frame_mask(args.dataset, episode_index, len(actions)) & valid
        decoded = {
            "left_hand": np.zeros((len(actions), 12)),
            "right_hand": np.zeros((len(actions), 12)),
            "left_arm": np.zeros((len(actions), 7)),
            "right_arm": np.zeros((len(actions), 7)),
        }
        # Runtime-equivalent initial seeds: current measured configuration at episode start.
        decoded["right_arm"][0] = source["right_arm"][0]
        decoded["left_arm"][0] = source["left_arm"][0]
        decoded["left_hand"][0] = source["left_hand"][0]
        decoded["right_hand"][0] = source["right_hand"][0]
        arm_pos, arm_rot, hand_error, hand_kp = [], [], [], []
        for frame_index, action in enumerate(actions):
            if frame_index:
                for key in decoded:
                    decoded[key][frame_index] = decoded[key][frame_index - 1]
            if not valid[frame_index]:
                continue
            for canonical_side, arm_side in (("left", "right"), ("right", "left")):
                offset = 0 if canonical_side == "left" else 162
                d162 = action[offset:offset + 162]
                hand, hand_diag = fk.decode_hand_d162(
                    canonical_side, d162, decoded[f"{canonical_side}_hand"][frame_index]
                )
                arm, arm_diag = fk.solve_arm_ik(
                    canonical_side, d162, decoded[f"{arm_side}_arm"][frame_index]
                )
                decoded[f"{canonical_side}_hand"][frame_index] = hand
                decoded[f"{arm_side}_arm"][frame_index] = arm
                if approved[frame_index]:
                    hand_error.extend(np.abs(hand - source[f"{canonical_side}_hand"][frame_index]).tolist())
                    hand_kp.append(hand_diag["keypoint_rmse_mm"])
                    arm_pos.append(arm_diag["position_error_m"] * 1000.0)
                    arm_rot.append(arm_diag["rotation_error_deg"])
        replay_dir = args.dataset / "replay"
        np.savez_compressed(replay_dir / f"{name}_decoded_commands.npz", **decoded) if replay_dir.exists() else None
        replay_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(replay_dir / f"{name}_decoded_commands.npz", **decoded)
        video_output = replay_dir / f"{name}_side_by_side.mp4"
        if not args.skip_render:
            render_comparison(
                fk, decoded, args.source_root / name / "third_person.mp4", video_output,
                stride=max(1, args.render_stride),
            )
        reports.append({
            "episode": name,
            "audited_action_frames": int(approved.sum()),
            "hand_command_mae_deg": float(np.mean(hand_error)),
            "hand_command_p95_deg": float(np.quantile(hand_error, 0.95)),
            "hand_command_max_deg": float(np.max(hand_error)),
            "hand_keypoint_rmse_p95_mm": float(np.quantile(hand_kp, 0.95)),
            "arm_eef_position_p95_mm": float(np.quantile(arm_pos, 0.95)),
            "arm_eef_position_max_mm": float(np.max(arm_pos)),
            "arm_eef_rotation_p95_deg": float(np.quantile(arm_rot, 0.95)),
            "arm_eef_rotation_max_deg": float(np.max(arm_rot)),
            "side_by_side_video": str(video_output.resolve()),
        })
        print(json.dumps(reports[-1], ensure_ascii=False), flush=True)
    release = {
        "episodes": reports,
        "thresholds": {
            "hand_command_p95_deg": 0.5,
            "arm_eef_position_p95_mm": 1.0,
            "arm_eef_rotation_p95_deg": 0.5,
        },
    }
    release["roundtrip_pass"] = all(
        x["hand_command_p95_deg"] <= 0.5
        and x["arm_eef_position_p95_mm"] <= 1.0
        and x["arm_eef_rotation_p95_deg"] <= 0.5
        for x in reports
    )
    path = args.dataset / "roundtrip_validation.json"
    path.write_text(json.dumps(release, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(release, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
