#!/usr/bin/env python
"""Overlay converted DexJoCo state/control targets on their source video.

DexJoCo D324 packets use simulation-world wrist positions, while the generic
stored-joints renderer expects camera-frame points.  This validator loads the
task's MuJoCo camera extrinsics and field of view, transforms the converted
state and action packets into the source camera frame, and overlays both:

    cyan/green    = left/right observation.state visible in the current frame
    magenta/orange = left/right absolute controller action target

Only the standard DexJoCo subset is supported.  The rand_full subset changes
the main camera per episode but does not store the selected replay-camera index
in its LeRobot parquet metadata, so an exact world-to-image projection cannot
be recovered from the converted dataset alone.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
import pyarrow.parquet as pq
import torch
from tqdm import trange


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dataset.converter.dexjoco_converter import (  # noqa: E402
    DexJoCoConverter,
    _stack_list_column,
    default_allegro_model_path,
)
from validation.mano_vis import _draw_d324_joints_overlay_frame  # noqa: E402


STANDARD_SUBSET = "dexjoco_lerobot_datasets"
XML_ROOT = (
    PROJECT_ROOT
    / "dex_runtime"
    / "third_party"
    / "dexjoco_sim"
    / "dexjoco"
    / "sim"
    / "envs"
    / "xmls"
)

TASK_XML_FILES = {
    "click_mouse": "arena_arm_hand_monitor_mouse.xml",
    "hammer_nail": "arena_arm_hand_hammer_nail.xml",
    "water_plant": "arena_arm_hand_plant.xml",
    "pick_bucket": "arena_arm_hand_bucket_pick.xml",
    "fold_glasses": "arena_arm_hand_glass_v2.xml",
    "pinch_tongs": "arena_arm_hand_table_tongs.xml",
    "bimanual_hanoi": "arena_arm_hand_bimanual_hanoi.xml",
    "bimanual_assembly": "arena_arm_hand_bimanual_assembly.xml",
    "bimanual_microwave_cook": "arena_arm_hand_microwave_cook.xml",
    "bimanual_photograph": "arena_arm_hand_bimanual_photograph.xml",
    "bimanual_unlock_ipad": "arena_arm_hand_ipad.xml",
}

SOURCE_TO_MUJOCO_CAMERA = {
    "observation.images.front": "front",
    "observation.images.ego": "back",
    "observation.images.ego_left": "left",
    "observation.images.ego_right": "right",
}

def parse_args() -> argparse.Namespace:
    data_root = PROJECT_ROOT.parent / "data" / "DexJoCo-Datasets-LeRobot"
    parser = argparse.ArgumentParser(
        description="将 DexJoCo 转换后的 state/action 投影到对应源视频"
    )
    parser.add_argument("--input_path", default=str(data_root))
    parser.add_argument(
        "--converted_path",
        default=None,
        help=(
            "直接读取已转换输出目录；设置后 --episode 表示输出 episode_index，"
            "不会从源 parquet 重新运行转换"
        ),
    )
    parser.add_argument("--subset", default=STANDARD_SUBSET)
    parser.add_argument("--task", default="click_mouse", choices=sorted(TASK_XML_FILES))
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--num_frames", type=int, default=180)
    parser.add_argument("--start_frame", type=int, default=0)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument(
        "--overlay",
        choices=("action", "state", "both"),
        default="both",
        help="Choose which stored D324 packet to project on the video.",
    )
    parser.add_argument(
        "--allegro_model_path",
        default=str(default_allegro_model_path()),
    )
    parser.add_argument(
        "--output",
        default=str(
            PROJECT_ROOT
            / "outputs"
            / "validation"
            / "dexjoco_conversion"
            / "click_mouse_ep000_state_action_overlay.mp4"
        ),
    )
    return parser.parse_args()


def _read_converted_video_frames(
    video_path: Path,
    start_frame: int,
    num_frames: int,
) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open converted video: {video_path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    try:
        for _ in range(num_frames):
            ok, frame_bgr = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(
            f"No converted frames at offset {start_frame}: {video_path}"
        )
    return np.stack(frames)


def _load_converted_episode(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    task_path = Path(args.converted_path) / args.task
    episodes_path = task_path / "meta" / "episodes.jsonl"
    records = [
        json.loads(line)
        for line in episodes_path.read_text().splitlines()
        if line.strip()
    ]
    records.sort(key=lambda record: int(record["episode_index"]))
    matches = [record for record in records if int(record["episode_index"]) == args.episode]
    if not matches:
        raise KeyError(f"output episode_index={args.episode} not found in {task_path}")
    record = matches[0]
    metadata = record.get("episode_metadata", {})
    if metadata.get("source_subset") != STANDARD_SUBSET:
        raise ValueError(
            "Exact overlay only supports converted episodes from "
            f"{STANDARD_SUBSET}; got {metadata.get('source_subset')!r}"
        )

    episode_length = int(record["num_frames"])
    if args.start_frame < 0 or args.start_frame >= episode_length:
        raise ValueError(
            f"start_frame={args.start_frame} outside converted episode length={episode_length}"
        )
    frame_count = min(args.num_frames, episode_length - args.start_frame)
    row_offset = sum(
        int(previous["num_frames"])
        for previous in records
        if int(previous["episode_index"]) < args.episode
    ) + args.start_frame
    table = pq.read_table(
        task_path / "data" / "chunk-000" / "file-000.parquet",
        columns=[
            "episode_index",
            "observation.state",
            "observation.state_valid_mask",
            "action",
            "action_valid_mask",
        ],
    ).slice(row_offset, frame_count)
    episode_indices = np.asarray(table["episode_index"].to_pylist())
    if table.num_rows != frame_count or not np.all(episode_indices == args.episode):
        raise ValueError(
            f"Converted parquet row mapping mismatch for {args.task}/{args.episode}"
        )

    video_path = (
        task_path
        / "videos"
        / "chunk-000"
        / "observation.images.first_person"
        / f"file-{args.episode:06d}.mp4"
    )
    frames = _read_converted_video_frames(video_path, args.start_frame, frame_count)
    frame_count = min(frame_count, len(frames))
    loaded = {
        "frames": frames[:frame_count],
        "state": _stack_list_column(table["observation.state"])[:frame_count],
        "action": _stack_list_column(table["action"])[:frame_count],
        "state_mask": _stack_list_column(table["observation.state_valid_mask"])[:frame_count],
        "action_mask": _stack_list_column(table["action_valid_mask"])[:frame_count],
    }
    episode = {
        "fps": float(args.fps or 30.0),
        "camera_map": metadata.get("source_camera_map", {}),
        "source_episode_index": int(metadata["source_episode_index"]),
        "source_subset": metadata["source_subset"],
        "output_episode_index": int(record["episode_index"]),
        "video_path": str(video_path),
        "coordinate_frame": metadata.get("coordinate_frame", "mujoco_world"),
        "camera_geometry": metadata.get("camera_geometry"),
    }
    if "first_person" not in episode["camera_map"]:
        episode["camera_map"]["first_person"] = metadata["source_camera_key"]
    return episode, loaded


def _camera_parameters(
    task: str,
    source_camera_key: str,
    image_width: int,
    image_height: int,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor, dict[str, Any]]:
    xml_name = TASK_XML_FILES[task]
    try:
        camera_name = SOURCE_TO_MUJOCO_CAMERA[source_camera_key]
    except KeyError as exc:
        raise KeyError(
            f"No exact MuJoCo camera mapping for source key {source_camera_key!r}"
        ) from exc
    xml_path = XML_ROOT / xml_name
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    camera_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name
    )
    if camera_id < 0:
        raise KeyError(f"camera {camera_name!r} not found in {xml_path}")

    world_from_camera_rotation = np.asarray(
        data.cam_xmat[camera_id], dtype=np.float64
    ).reshape(3, 3)
    camera_position_world = np.asarray(
        data.cam_xpos[camera_id], dtype=np.float64
    ).copy()
    fovy_degrees = float(model.cam_fovy[camera_id])
    fy = 0.5 * image_height / np.tan(np.deg2rad(fovy_degrees) / 2.0)
    fx = fy
    intrinsic = torch.tensor(
        [
            [fx, 0.0, image_width / 2.0],
            [0.0, fy, image_height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    metadata = {
        "xml_path": str(xml_path),
        "camera_name": camera_name,
        "camera_position_world": camera_position_world.tolist(),
        "world_from_camera_rotation": world_from_camera_rotation.tolist(),
        "fovy_degrees": fovy_degrees,
        "intrinsic": intrinsic.numpy().tolist(),
    }
    return (
        camera_position_world,
        world_from_camera_rotation,
        intrinsic,
        metadata,
    )


def _world_points_to_cv_camera(
    points_world: np.ndarray,
    camera_position_world: np.ndarray,
    world_from_camera_rotation: np.ndarray,
) -> np.ndarray:
    """Convert MuJoCo world points to +Z-forward, +Y-down camera coordinates."""
    points_mj_camera = (
        points_world - camera_position_world
    ) @ world_from_camera_rotation
    return points_mj_camera * np.asarray([1.0, -1.0, -1.0], dtype=np.float64)


def _d324_world_to_camera(
    packets: np.ndarray,
    camera_position_world: np.ndarray,
    world_from_camera_rotation: np.ndarray,
) -> np.ndarray:
    packets = np.asarray(packets, dtype=np.float32)
    converted = packets.copy()
    for hand_offset in (0, 162):
        wrist_slice = slice(hand_offset + 96, hand_offset + 99)
        joints_slice = slice(hand_offset + 99, hand_offset + 162)
        wrist_world = packets[:, wrist_slice]
        joints_relative_world = packets[:, joints_slice].reshape(-1, 21, 3)
        joints_world = joints_relative_world + wrist_world[:, None, :]

        wrist_camera = _world_points_to_cv_camera(
            wrist_world,
            camera_position_world,
            world_from_camera_rotation,
        )
        joints_camera = _world_points_to_cv_camera(
            joints_world,
            camera_position_world,
            world_from_camera_rotation,
        )
        converted[:, wrist_slice] = wrist_camera.astype(np.float32)
        converted[:, joints_slice] = (
            joints_camera - wrist_camera[:, None, :]
        ).reshape(-1, 63).astype(np.float32)
    return converted


def _project_points(points_camera: np.ndarray, intrinsic: torch.Tensor) -> np.ndarray:
    focal = intrinsic.numpy()
    z = points_camera[:, 2]
    uv = np.full((len(points_camera), 2), np.nan, dtype=np.float32)
    valid = z > 1e-6
    uv[valid, 0] = focal[0, 0] * points_camera[valid, 0] / z[valid] + focal[0, 2]
    uv[valid, 1] = focal[1, 1] * points_camera[valid, 1] / z[valid] + focal[1, 2]
    return uv


def _draw_packet(
    frame: np.ndarray,
    packet: np.ndarray,
    intrinsic: torch.Tensor,
    colors: dict[str, tuple[int, int, int]],
    *,
    thickness: int,
    radius: int,
) -> np.ndarray:
    rendered = frame
    for side, hand_offset in (("left", 0), ("right", 162)):
        if not np.any(np.abs(packet[hand_offset : hand_offset + 162]) > 1e-8):
            continue
        isolated = np.zeros_like(packet)
        isolated[hand_offset : hand_offset + 162] = packet[
            hand_offset : hand_offset + 162
        ]
        color = colors[side]
        rendered = _draw_d324_joints_overlay_frame(
            action_d324_frame=isolated,
            camera_intrinsic=intrinsic,
            raw_frame=rendered,
            joints_are_wrist_relative=True,
            joint_colors={side: color},
            line_thickness=thickness,
            joint_radius=radius,
            wrist_radius=radius + 1,
            outline_thickness=1,
            finger_palette=[color] * 5,
            palm_color=color,
        )
    return rendered


def _visible_joint_fraction(
    packets_camera: np.ndarray,
    masks: np.ndarray,
    intrinsic: torch.Tensor,
    width: int,
    height: int,
) -> float:
    visible = 0
    total = 0
    for packet, mask in zip(packets_camera, masks):
        for hand_offset in (0, 162):
            if not np.any(mask[hand_offset : hand_offset + 162] > 0):
                continue
            wrist = packet[hand_offset + 96 : hand_offset + 99]
            relative = packet[hand_offset + 99 : hand_offset + 162].reshape(21, 3)
            points = relative + wrist
            uv = _project_points(points, intrinsic)
            point_valid = np.isfinite(uv).all(axis=1)
            point_valid &= points[:, 2] > 0
            point_valid &= (uv[:, 0] >= 0) & (uv[:, 0] < width)
            point_valid &= (uv[:, 1] >= 0) & (uv[:, 1] < height)
            joint_mask = mask[
                hand_offset + 99 : hand_offset + 162
            ].reshape(21, 3).any(axis=1)
            visible += int(np.count_nonzero(point_valid & joint_mask))
            total += int(np.count_nonzero(joint_mask))
    return float(visible / total) if total else 0.0


def main() -> int:
    args = parse_args()
    if not args.converted_path and args.subset != STANDARD_SUBSET:
        raise ValueError(
            "Exact overlay only supports dexjoco_lerobot_datasets. "
            "rand_full does not record the selected replay-camera index."
        )
    if args.converted_path:
        episode, loaded = _load_converted_episode(args)
        frames = loaded["frames"]
        state_world = loaded["state"]
        action_world = loaded["action"]
        state_mask = loaded["state_mask"]
        action_mask = loaded["action_mask"]
        frame_count = len(frames)
        data_source = "converted_parquet"
    else:
        converter = DexJoCoConverter(
            input_path=args.input_path,
            output_path=str(Path(tempfile.gettempdir()) / "dexjoco_visualization_unused"),
            allegro_model_path=args.allegro_model_path,
            subsets=[args.subset],
            task_filter=[args.task],
            max_episodes_per_task=None,
            max_frames_per_episode=None,
            target_image_size=640,
            fps=30.0,
            num_workers=1,
            parallel_mode="serial",
            skip_videos=False,
            apply_camera_alignment=False,
            apply_augmentation=False,
        )
        tasks = converter.identify_tasks()
        episodes = tasks.get(args.task, [])
        matches = [
            episode
            for episode in episodes
            if episode["source_subset"] == args.subset
            and int(episode["source_episode_index"]) == args.episode
        ]
        if not matches:
            raise KeyError(
                f"episode {args.episode} not found for {args.subset}/{args.task}"
            )

        episode = dict(matches[0])
        requested_stop = args.start_frame + args.num_frames
        episode["dataset_from_index"] += args.start_frame
        episode["video_from_timestamp"] += args.start_frame / float(episode["fps"])
        for record in episode["camera_records"].values():
            record["video_from_timestamp"] += args.start_frame / float(episode["fps"])
        episode["dataset_to_index"] = min(
            int(episode["dataset_to_index"]),
            int(episode["dataset_from_index"]) + args.num_frames,
        )
        episode["length"] = min(
            int(episode["length"]) - args.start_frame,
            args.num_frames,
        )
        if episode["length"] <= 0:
            raise ValueError(
                f"start_frame={args.start_frame} exceeds episode length"
            )

        loaded = converter.load_episode_data(episode)
        frames = loaded["images_by_camera"]["first_person"]
        state_world = loaded["mano_data"]["state"]
        action_world = loaded["mano_data"]["action"]
        state_mask = loaded["state_valid_mask"]
        action_mask = loaded["action_valid_mask"]
        frame_count = min(
            len(frames),
            len(state_world),
            len(action_world),
            requested_stop - args.start_frame,
        )
        frames = frames[:frame_count]
        state_world = state_world[:frame_count]
        action_world = action_world[:frame_count]
        state_mask = state_mask[:frame_count]
        action_mask = action_mask[:frame_count]
        data_source = "source_reconverted"

    height, width = frames.shape[1:3]
    if episode.get("coordinate_frame") == "first_person_camera_opencv":
        camera_metadata = dict(episode.get("camera_geometry") or {})
        intrinsic_value = camera_metadata.get(
            "intrinsic", camera_metadata.get("intrinsic_384")
        )
        if intrinsic_value is None:
            raise ValueError("Camera-frame episode metadata is missing intrinsic")
        intrinsic = torch.as_tensor(intrinsic_value, dtype=torch.float32).reshape(3, 3)
        intrinsic[0] *= width / float(camera_metadata.get("width", 384))
        intrinsic[1] *= height / float(camera_metadata.get("height", 384))
        state_camera = np.asarray(state_world, dtype=np.float32).copy()
        action_camera = np.asarray(action_world, dtype=np.float32).copy()
        coordinate_transform = "none_already_first_person_camera_opencv"
    else:
        (
            camera_position_world,
            world_from_camera_rotation,
            intrinsic,
            camera_metadata,
        ) = _camera_parameters(
            args.task,
            episode["camera_map"]["first_person"],
            width,
            height,
        )
        state_camera = _d324_world_to_camera(
            state_world,
            camera_position_world,
            world_from_camera_rotation,
        )
        action_camera = _d324_world_to_camera(
            action_world,
            camera_position_world,
            world_from_camera_rotation,
        )
        coordinate_transform = "mujoco_world_to_opencv_camera"
    state_camera *= state_mask
    action_camera *= action_mask

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered_frames = []
    state_colors = {
        "left": (35, 205, 255),
        "right": (40, 225, 80),
    }
    action_colors = {
        "left": (255, 75, 220),
        "right": (255, 145, 25),
    }
    for frame_index in trange(frame_count, desc="DexJoCo overlay"):
        frame = frames[frame_index].copy()
        action_status = (
            "valid" if np.any(action_mask[frame_index] > 0) else "INVALID/MASKED"
        )
        if args.overlay in {"state", "both"}:
            frame = _draw_packet(
                frame,
                state_camera[frame_index],
                intrinsic,
                state_colors,
                thickness=3,
                radius=3,
            )
        if args.overlay in {"action", "both"} and np.any(action_mask[frame_index] > 0):
            frame = _draw_packet(
                frame,
                action_camera[frame_index],
                intrinsic,
                action_colors,
                thickness=2,
                radius=2,
            )

        legend = {
            "action": "TARGET L:magenta R:orange",
            "state": "STATE L:cyan R:green",
            "both": "STATE L:cyan R:green   TARGET L:magenta R:orange",
        }[args.overlay]
        cv2.putText(
            frame,
            legend,
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            legend,
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"frame={args.start_frame + frame_index}  action={action_status}",
            (16, height - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"frame={args.start_frame + frame_index}  action={action_status}",
            (16, height - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        rendered_frames.append(frame)

    output_fps = float(args.fps or episode["fps"])
    imageio.mimsave(
        output_path,
        rendered_frames,
        fps=output_fps,
        codec="libx264",
        quality=8,
    )
    report = {
        "data_source": data_source,
        "input_subset": episode.get("source_subset", args.subset),
        "task": args.task,
        "episode": args.episode,
        "output_episode_index": episode.get("output_episode_index"),
        "source_episode_index": episode.get("source_episode_index", args.episode),
        "start_frame": args.start_frame,
        "num_frames": frame_count,
        "fps": output_fps,
        "state_visible_joint_fraction": _visible_joint_fraction(
            state_camera, state_mask, intrinsic, width, height
        ),
        "action_visible_joint_fraction": _visible_joint_fraction(
            action_camera, action_mask, intrinsic, width, height
        ),
        "invalid_action_frames": np.flatnonzero(
            np.sum(action_mask, axis=1) == 0
        ).tolist(),
        "camera": camera_metadata,
        "stored_coordinate_frame": episode.get("coordinate_frame", "mujoco_world"),
        "coordinate_transform": coordinate_transform,
        "overlay": args.overlay,
        "output_video": str(output_path),
    }
    report_path = output_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"video: {output_path}")
    print(f"report: {report_path}")
    print(
        "visible joints: "
        f"state={report['state_visible_joint_fraction']:.3f}, "
        f"action={report['action_visible_joint_fraction']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
