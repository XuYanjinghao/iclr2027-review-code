#!/usr/bin/env python3
"""Convert small EgoDex/EgoVerse clips to Canonical-Hand-D324 and visualize FK.

Run EgoDex with the Dex environment (h5py) and EgoVerse with the EgoMimic
environment (zarr), for example:

  dex_env/bin/python scripts/render_canonical_hand_d324_samples.py \
      --dataset egodex
  emimic/bin/python scripts/render_canonical_hand_d324_samples.py \
      --dataset egoverse

The left panel displays source 21-joint observations.  The right panel displays
analytic fixed-skeleton FK reconstructed only from the D324 wrist pose and 15
local rotations.  White rings on the right are the source observations.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.converter.canonical_hand_d324 import (
    FINGER_CHAINS,
    decode_hand_fk,
    encode_bimanual_d324,
    fit_canonical_skeleton,
    rotation_6d_to_matrix,
    temporal_smooth_joints,
)


DEFAULT_EGODEX = (
    "part3/open_close_insert_remove_tupperware/3794",
    "part1/assemble_disassemble_legos/2133",
)
DEFAULT_EGOVERSE = (
    "696bb0f2736a3883c3d67c97",
    "69b1c3d9300882c93a0c0205",
)
HAND_COLORS = {
    "left": (40, 145, 255),   # BGR orange
    "right": (255, 205, 35),  # BGR cyan
}
PALM_EDGES = ((0, 5), (5, 9), (9, 13), (13, 17), (17, 0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("egodex", "egoverse"))
    parser.add_argument("--source-id", action="append", dest="source_ids")
    parser.add_argument("--clip-frames", type=int, default=180)
    parser.add_argument(
        "--egodex-root",
        default="/data/archive/anonymous/egodex/extracted",
    )
    parser.add_argument(
        "--egoverse-root",
        default="/data/archive/anonymous/egoverse_mecka_human_bimanual_task10",
    )
    parser.add_argument(
        "--egoverse-video-root",
        default="/data/archive/anonymous/processed_data/EgoVerse_384_d324_camera_v3",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "outputs" / "canonical_hand_d324_visualization"),
    )
    parser.add_argument(
        "--ffmpeg",
        default="/path/to/conda/envs/dex_env/bin/ffmpeg",
    )
    return parser.parse_args()


def world_to_camera(points_world: np.ndarray, camera_world: np.ndarray) -> np.ndarray:
    rotation = camera_world[:, :3, :3]
    translation = camera_world[:, :3, 3]
    return np.einsum(
        "tij,thkj->thki",
        np.transpose(rotation, (0, 2, 1)),
        points_world - translation[:, None, None],
    ).astype(np.float32)


def resize_crop_parameters(width: int, height: int, target: int = 384) -> dict[str, Any]:
    scale = target / float(min(width, height))
    resized_width = max(target, int(round(width * scale)))
    resized_height = max(target, int(round(height * scale)))
    crop_left = (resized_width - target) // 2
    crop_top = (resized_height - target) // 2
    transform = np.asarray(
        [
            [resized_width / width, 0.0, -crop_left],
            [0.0, resized_height / height, -crop_top],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return {
        "resized_width": resized_width,
        "resized_height": resized_height,
        "crop_left": crop_left,
        "crop_top": crop_top,
        "transform": transform,
    }


def process_frame(frame: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    resized = cv2.resize(
        frame,
        (parameters["resized_width"], parameters["resized_height"]),
        interpolation=cv2.INTER_AREA,
    )
    left = parameters["crop_left"]
    top = parameters["crop_top"]
    return resized[top : top + 384, left : left + 384]


def _pose_wxyz_to_matrix(poses: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    poses = np.asarray(poses, dtype=np.float64)
    matrices = np.broadcast_to(np.eye(4), (len(poses), 4, 4)).copy()
    matrices[:, :3, 3] = np.nan_to_num(poses[:, :3])
    quaternions = poses[:, 3:7]
    valid = np.all(np.isfinite(poses), axis=1) & (
        np.linalg.norm(quaternions, axis=1) > 1e-8
    )
    if np.any(valid):
        xyzw = quaternions[valid][:, [1, 2, 3, 0]]
        xyzw /= np.linalg.norm(xyzw, axis=1, keepdims=True)
        matrices[valid, :3, :3] = Rotation.from_quat(xyzw).as_matrix()
    return matrices.astype(np.float32)


def load_egodex(root: Path, source_id: str) -> dict[str, Any]:
    import h5py

    from dataset.converter.egodex_geometry import egodex_joint_names

    hdf5_path = root / f"{source_id}.hdf5"
    video_path = root / f"{source_id}.mp4"
    with h5py.File(hdf5_path, "r") as handle:
        camera = np.asarray(handle["transforms/camera"], dtype=np.float32)
        intrinsic = np.asarray(handle["camera/intrinsic"], dtype=np.float32)
        joints = []
        confidences = []
        confidence_group = handle.get("confidences")
        for hand in ("left", "right"):
            names = egodex_joint_names(hand)
            transforms = np.stack(
                [
                    np.asarray(handle[f"transforms/{name}"], dtype=np.float32)
                    for name in names
                ],
                axis=1,
            )
            joints.append(transforms[:, :, :3, 3])
            confidences.append(
                np.stack(
                    [
                        (
                            np.asarray(confidence_group[name], dtype=np.float32)
                            if confidence_group is not None and name in confidence_group
                            else np.ones(len(camera), dtype=np.float32)
                        )
                        for name in names
                    ],
                    axis=1,
                )
            )
    joints_world = np.stack(joints, axis=1)
    confidence = np.stack(confidences, axis=1)
    cap = cv2.VideoCapture(str(video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    image_parameters = resize_crop_parameters(width, height)
    length = min(len(camera), video_frames)
    return {
        "source_id": source_id,
        "joints_camera": world_to_camera(joints_world[:length], camera[:length]),
        "confidence": confidence[:length],
        "intrinsic": image_parameters["transform"] @ intrinsic,
        "video_path": video_path,
        "video_is_processed": False,
        "image_parameters": image_parameters,
        "fps": fps,
    }


def _egoverse_video_records(video_root: Path) -> dict[str, dict[str, Any]]:
    manifest = video_root / "video_only_conversion_manifest.jsonl"
    records: dict[str, dict[str, Any]] = {}
    with manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("status") in {"converted", "skipped"}:
                records[record["source_id"]] = record
    return records


def load_egoverse(
    root: Path,
    video_root: Path,
    source_id: str,
    video_records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    import zarr

    episode_path = root / source_id
    group = zarr.open_group(str(episode_path), mode="r")
    attrs = dict(group.attrs)
    head = np.asarray(group["obs_head_pose"][:], dtype=np.float32)
    camera = _pose_wxyz_to_matrix(head)
    joints_world = np.stack(
        [
            np.asarray(group[f"{hand}.obs_keypoints"][:], dtype=np.float32).reshape(-1, 21, 3)
            for hand in ("left", "right")
        ],
        axis=1,
    )
    confidence = np.all(np.isfinite(joints_world), axis=-1).astype(np.float32)
    present = np.any(np.abs(np.nan_to_num(joints_world)) > 1e-8, axis=(2, 3))
    confidence *= present[:, :, None]
    intrinsic = np.asarray(attrs["intrinsics"]["front_1"], dtype=np.float32)[:, :3]
    image_shape = attrs["features"]["images.front_1"]["shape"]
    image_parameters = resize_crop_parameters(int(image_shape[1]), int(image_shape[0]))
    record = video_records[source_id]
    video_path = video_root / record["video_file"]
    length = min(len(camera), len(joints_world), int(record["num_frames"]))
    return {
        "source_id": source_id,
        "task_id": record["task_id"],
        "joints_camera": world_to_camera(joints_world[:length], camera[:length]),
        "confidence": confidence[:length],
        "intrinsic": image_parameters["transform"] @ intrinsic,
        "video_path": video_path,
        "video_is_processed": True,
        "image_parameters": image_parameters,
        "fps": float(attrs.get("fps", 30.0)),
    }


def project(points: np.ndarray, intrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.all(np.isfinite(points), axis=1) & (points[:, 2] > 1e-4)
    pixels = np.full((len(points), 2), -10000, dtype=np.int32)
    if np.any(valid):
        homogeneous = (intrinsic @ points[valid].T).T
        pixels[valid] = np.rint(
            homogeneous[:, :2] / homogeneous[:, 2:3]
        ).astype(np.int32)
    return pixels, valid


def select_clip(data: dict[str, Any], clip_frames: int) -> tuple[int, int]:
    joints = data["joints_camera"]
    length = len(joints)
    window = min(length, clip_frames)
    if length <= window:
        return 0, length
    intrinsic = data["intrinsic"]
    visibility = np.zeros((length, 2), dtype=np.float32)
    for hand_index in range(2):
        points = joints[:, hand_index].reshape(-1, 3)
        pixels, valid = project(points, intrinsic)
        valid &= (
            (pixels[:, 0] >= 0)
            & (pixels[:, 0] < 384)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < 384)
        )
        visibility[:, hand_index] = valid.reshape(length, 21).mean(axis=1)
    confidence = (data["confidence"] >= 0.05).mean(axis=2)
    # Prefer clips where both hands are visible; a simple mean can select a
    # one-hand-dominant window with the other hand mostly outside the crop.
    per_frame = (
        0.4 * visibility.mean(axis=1)
        + 0.4 * visibility.min(axis=1)
        + 0.2 * confidence.mean(axis=1)
    )
    wrist = joints[:, :, 0]

    best_start, best_score = 0, -np.inf
    for start in range(0, length - window + 1, max(15, window // 6)):
        end = start + window
        motion = np.linalg.norm(np.diff(wrist[start:end], axis=0), axis=-1)
        motion_score = min(float(np.nanmean(motion)) / 0.01, 1.0)
        score = float(np.nanmean(per_frame[start:end])) + 0.08 * motion_score
        if score > best_score:
            best_start, best_score = start, score
    return best_start, best_start + window


def draw_skeleton(
    image: np.ndarray,
    joints: np.ndarray,
    intrinsic: np.ndarray,
    color: tuple[int, int, int],
    *,
    joint_valid: np.ndarray | None = None,
    rings_only: bool = False,
) -> None:
    pixels, valid = project(joints, intrinsic)
    height, width = image.shape[:2]
    valid &= (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < height)
    )
    if joint_valid is not None:
        valid &= np.asarray(joint_valid, dtype=bool)
    if not rings_only:
        for chain in FINGER_CHAINS:
            for start, end in zip(chain[:-1], chain[1:]):
                if valid[start] and valid[end]:
                    cv2.line(image, tuple(pixels[start]), tuple(pixels[end]), color, 2, cv2.LINE_AA)
        for start, end in PALM_EDGES:
            if valid[start] and valid[end]:
                cv2.line(image, tuple(pixels[start]), tuple(pixels[end]), color, 2, cv2.LINE_AA)
    for index, pixel in enumerate(pixels):
        if not valid[index]:
            continue
        radius = 4 if index == 0 else 2
        if rings_only:
            cv2.circle(image, tuple(pixel), radius + 1, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.circle(image, tuple(pixel), radius, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.circle(image, tuple(pixel), radius, color, -1, cv2.LINE_AA)
            cv2.circle(image, tuple(pixel), radius, (10, 10, 10), 1, cv2.LINE_AA)


def draw_palm_axes(
    image: np.ndarray,
    wrist: np.ndarray,
    frame: np.ndarray,
    intrinsic: np.ndarray,
    scale: float = 0.045,
) -> None:
    axis_colors = ((0, 0, 255), (0, 255, 0), (255, 70, 30))
    origin_pixel, origin_valid = project(wrist[None], intrinsic)
    if not origin_valid[0]:
        return
    for axis_index, color in enumerate(axis_colors):
        endpoint = wrist + scale * frame[:, axis_index]
        endpoint_pixel, endpoint_valid = project(endpoint[None], intrinsic)
        if endpoint_valid[0]:
            cv2.line(
                image,
                tuple(origin_pixel[0]),
                tuple(endpoint_pixel[0]),
                color,
                2,
                cv2.LINE_AA,
            )


def add_title(image: np.ndarray, text: str) -> None:
    cv2.rectangle(image, (0, 0), (image.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(
        image,
        text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.57,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def transcode_h264(temporary: Path, destination: Path, ffmpeg: str) -> None:
    command = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(temporary),
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    subprocess.run(command, check=True)
    temporary.unlink()


def render_sample(
    data: dict[str, Any],
    output_root: Path,
    dataset: str,
    clip_frames: int,
    ffmpeg: str,
) -> dict[str, Any]:
    start, end = select_clip(data, clip_frames)
    joints = data["joints_camera"][start:end]
    confidence = data["confidence"][start:end]
    hand_present = (
        np.all(np.isfinite(joints), axis=(2, 3))
        & (np.linalg.norm(joints[:, :, 0], axis=-1) > 1e-8)
        & ((confidence >= 0.05).sum(axis=2) >= 12)
    )
    rotation_joints = np.stack(
        [
            temporal_smooth_joints(
                joints[:, hand_index],
                hand_present[:, hand_index],
                median_window=5,
            )
            for hand_index in range(2)
        ],
        axis=1,
    )
    d324, valid = encode_bimanual_d324(
        joints,
        hand_present,
        rotation_joints_camera=rotation_joints,
    )
    skeletons = []
    reconstructed = np.zeros_like(joints)
    for hand_index, hand_slice in enumerate((slice(0, 162), slice(162, 324))):
        skeleton = fit_canonical_skeleton(joints[:, hand_index], valid[:, hand_index])
        decoded, decoded_valid = decode_hand_fk(d324[:, hand_slice], skeleton)
        reconstructed[:, hand_index] = decoded
        valid[:, hand_index] &= decoded_valid
        skeletons.append(skeleton)

    errors = np.linalg.norm(reconstructed - joints, axis=-1)
    error_valid = valid[:, :, None] & np.isfinite(errors)
    valid_errors = errors[error_valid]
    per_hand_median = [
        float(np.median(errors[valid[:, hand_index], hand_index]) * 1000.0)
        if np.any(valid[:, hand_index])
        else None
        for hand_index in range(2)
    ]

    safe_id = data["source_id"].replace("/", "__")
    output_root.mkdir(parents=True, exist_ok=True)
    final_path = output_root / f"{dataset}__{safe_id}__canonical_d324_fk.mp4"
    temporary = output_root / f".{final_path.stem}.mp4v.mp4"
    writer = cv2.VideoWriter(
        str(temporary),
        cv2.VideoWriter_fourcc(*"mp4v"),
        data["fps"],
        (768, 438),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {temporary}")

    cap = cv2.VideoCapture(str(data["video_path"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    rendered = 0
    try:
        for local_index in range(end - start):
            ok, frame = cap.read()
            if not ok:
                break
            if not data["video_is_processed"]:
                frame = process_frame(frame, data["image_parameters"])
            elif frame.shape[:2] != (384, 384):
                frame = cv2.resize(frame, (384, 384), interpolation=cv2.INTER_AREA)

            source_panel = frame.copy()
            fk_panel = frame.copy()
            for hand_index, side in enumerate(("left", "right")):
                joint_valid = confidence[local_index, hand_index] >= 0.05
                draw_skeleton(
                    source_panel,
                    joints[local_index, hand_index],
                    data["intrinsic"],
                    HAND_COLORS[side],
                    joint_valid=joint_valid,
                )
                if valid[local_index, hand_index]:
                    draw_skeleton(
                        fk_panel,
                        reconstructed[local_index, hand_index],
                        data["intrinsic"],
                        HAND_COLORS[side],
                    )
                    hand_offset = 0 if hand_index == 0 else 162
                    palm = rotation_6d_to_matrix(
                        d324[local_index, hand_offset + 90 : hand_offset + 96]
                    )
                    draw_palm_axes(
                        fk_panel,
                        d324[local_index, hand_offset + 96 : hand_offset + 99],
                        palm,
                        data["intrinsic"],
                    )
                draw_skeleton(
                    fk_panel,
                    joints[local_index, hand_index],
                    data["intrinsic"],
                    (255, 255, 255),
                    joint_valid=joint_valid,
                    rings_only=True,
                )
            add_title(source_panel, "Original 21 joints")
            add_title(fk_panel, "Canonical D324 FK | rings=original")

            footer = np.zeros((54, 768, 3), dtype=np.uint8)
            frame_errors = errors[local_index]
            status = (
                f"source frame {start + local_index:04d} | "
                f"FK RMSE L/R {np.sqrt(np.mean(frame_errors[0] ** 2)) * 1000:.1f}/"
                f"{np.sqrt(np.mean(frame_errors[1] ** 2)) * 1000:.1f} mm | "
                f"valid {int(valid[local_index, 0])}/{int(valid[local_index, 1])}"
            )
            label = f"{dataset} | {data.get('task_id', data['source_id'])} | {data['source_id']}"
            cv2.putText(footer, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(footer, status, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (230, 230, 230), 1, cv2.LINE_AA)
            writer.write(np.vstack([np.hstack([source_panel, fk_panel]), footer]))
            rendered += 1
    finally:
        cap.release()
        writer.release()
    transcode_h264(temporary, final_path, ffmpeg)

    npz_path = output_root / f"{dataset}__{safe_id}__canonical_d324.npz"
    np.savez_compressed(
        npz_path,
        d324=d324,
        valid_mask=np.repeat(valid[:, :, None], 162, axis=2).reshape(len(valid), 324),
        original_joints_camera=joints,
        fk_joints_camera=reconstructed,
        rotation_source_joints_camera=rotation_joints,
        left_mcp_offsets=skeletons[0].mcp_offsets,
        left_phalanx_lengths=skeletons[0].phalanx_lengths,
        right_mcp_offsets=skeletons[1].mcp_offsets,
        right_phalanx_lengths=skeletons[1].phalanx_lengths,
        source_frame_start=np.asarray(start),
    )
    return {
        "dataset": dataset,
        "source_id": data["source_id"],
        "task_id": data.get("task_id"),
        "source_frame_start": start,
        "source_frame_end": start + rendered,
        "frames": rendered,
        "video": str(final_path),
        "d324_npz": str(npz_path),
        "valid_ratio_left": float(valid[:, 0].mean()),
        "valid_ratio_right": float(valid[:, 1].mean()),
        "fk_joint_error_median_mm": float(np.median(valid_errors) * 1000.0),
        "fk_joint_error_p95_mm": float(np.percentile(valid_errors, 95) * 1000.0),
        "fk_joint_error_median_left_mm": per_hand_median[0],
        "fk_joint_error_median_right_mm": per_hand_median[1],
    }


def main() -> None:
    args = parse_args()
    output_root = Path(args.output)
    if not Path(args.ffmpeg).is_file() and shutil.which(args.ffmpeg) is None:
        raise FileNotFoundError(f"FFmpeg not found: {args.ffmpeg}")

    if args.dataset == "egodex":
        source_ids = tuple(args.source_ids or DEFAULT_EGODEX)
        loader = lambda source_id: load_egodex(Path(args.egodex_root), source_id)
    else:
        source_ids = tuple(args.source_ids or DEFAULT_EGOVERSE)
        records = _egoverse_video_records(Path(args.egoverse_video_root))
        loader = lambda source_id: load_egoverse(
            Path(args.egoverse_root),
            Path(args.egoverse_video_root),
            source_id,
            records,
        )

    summaries = []
    for index, source_id in enumerate(source_ids, start=1):
        print(f"[{index}/{len(source_ids)}] {args.dataset}: {source_id}", flush=True)
        data = loader(source_id)
        summary = render_sample(
            data,
            output_root,
            args.dataset,
            args.clip_frames,
            args.ffmpeg,
        )
        summaries.append(summary)
        print(
            f"  frames={summary['frames']} median={summary['fk_joint_error_median_mm']:.2f} mm "
            f"-> {summary['video']}",
            flush=True,
        )

    summary_path = output_root / f"summary_{args.dataset}.json"
    summary_path.write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
