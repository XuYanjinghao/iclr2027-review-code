#!/usr/bin/env python3
"""Render persisted EgoDex MANO 120/80 fits over their processed videos.

Each output is a diagnostic side-by-side video:
  left:  source EgoDex 21-joint observations
  right: fitted MANO mesh/skeleton, with source observations as white rings

The script reads the already-converted parquet state and episode beta values. It
does not refit MANO, so the visualization corresponds to the persisted 120
shape-iteration / 80 pose-iteration conversion result.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/codex-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/codex-cache")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.converter.mano_utils import create_mano_layer
from validation.mano_utils import rot6d_to_aa
from validation.mano_vis import (
    get_face_visibility_and_depth,
    project_vertices_to_2d,
    render_hand_mesh,
)


DEFAULT_SOURCES = (
    "part1/add_remove_lid/1381",
    "part1/arrange_topple_dominoes/333",
    "part1/assemble_disassemble_legos/2133",
    "part1/add_remove_lid/1599",
)

CHAINS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
)
PALM = ((0, 5), (5, 9), (9, 13), (13, 17), (17, 0))
HAND_COLORS = {
    "left": (255, 145, 35),
    "right": (35, 205, 255),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processed-root",
        default="/data/archive/anonymous/processed_data/EgoDex_384_d324_camera_v3",
    )
    parser.add_argument(
        "--mano-model-path",
        default=str(PROJECT_ROOT.parent / "weights" / "MANO"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "outputs" / "egodex_mano12080_overlay_validation"),
    )
    parser.add_argument("--source-id", action="append", dest="source_ids")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--fps", type=float, default=None)
    return parser.parse_args()


def load_episode_record(processed_root: Path, source_id: str) -> tuple[Path, dict[str, Any]]:
    parts = source_id.split("/")
    if len(parts) != 3:
        raise ValueError(f"Expected source id part/task/id, got {source_id!r}")
    task = parts[1]
    task_root = processed_root / task
    episodes_path = task_root / "meta" / "episodes.jsonl"
    if not episodes_path.exists():
        raise FileNotFoundError(episodes_path)
    with episodes_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("source_id") == source_id:
                return task_root, record
    raise KeyError(f"Source id not found in {episodes_path}: {source_id}")


def fixed_list_to_numpy(column, width: int, dtype=np.float32) -> np.ndarray:
    combined = column.combine_chunks()
    return np.asarray(combined.values.to_numpy(zero_copy_only=False), dtype=dtype).reshape(-1, width)


def load_episode_arrays(task_root: Path, record: dict[str, Any]) -> dict[str, np.ndarray]:
    shard = task_root / "data" / "chunk-000" / record["parquet_shard"]
    table = pq.read_table(
        shard,
        columns=[
            "episode_index",
            "frame_index",
            "observation.state",
            "observation.state_valid_mask",
            "observation.camera_pose_world",
            "observation.hand_joints_world",
            "observation.hand_joint_confidence",
            "observation.mano_fit_rmse",
            "quality.flags",
        ],
        filters=[("episode_index", "=", int(record["episode_index"]))],
    )
    order = pc.sort_indices(table, sort_keys=[("frame_index", "ascending")])
    table = pc.take(table, order)
    return {
        "state": fixed_list_to_numpy(table["observation.state"], 324),
        "valid": fixed_list_to_numpy(table["observation.state_valid_mask"], 324),
        "camera": fixed_list_to_numpy(table["observation.camera_pose_world"], 16).reshape(-1, 4, 4),
        "joints_world": fixed_list_to_numpy(table["observation.hand_joints_world"], 126).reshape(-1, 2, 21, 3),
        "confidence": fixed_list_to_numpy(table["observation.hand_joint_confidence"], 42).reshape(-1, 2, 21),
        "rmse": fixed_list_to_numpy(table["observation.mano_fit_rmse"], 2),
        "quality": np.asarray(table["quality.flags"].combine_chunks().to_numpy(), dtype=np.int32),
    }


def world_to_camera(points_world: np.ndarray, camera_pose_world: np.ndarray) -> np.ndarray:
    rotation = camera_pose_world[:, :3, :3]
    translation = camera_pose_world[:, :3, 3]
    return np.einsum(
        "tij,thkj->thki",
        np.transpose(rotation, (0, 2, 1)),
        points_world - translation[:, None, None],
    ).astype(np.float32)


def reconstruct_hand(
    d162: np.ndarray,
    valid: np.ndarray,
    beta: np.ndarray,
    side: str,
    mano_model_path: str,
) -> dict[str, torch.Tensor]:
    frame_valid = np.any(valid > 0.5, axis=1)
    frames = len(d162)
    vertices = np.zeros((frames, 778, 3), dtype=np.float32)
    joints = np.zeros((frames, 21, 3), dtype=np.float32)

    if np.any(frame_valid):
        selected = d162[frame_valid]
        pose_aa = rot6d_to_aa(
            torch.from_numpy(selected[:, :90].reshape(-1, 6))
        ).reshape(-1, 45)
        orient_aa = rot6d_to_aa(torch.from_numpy(selected[:, 90:96]))
        layer = create_mano_layer(
            mano_model_path,
            is_rhand=side == "right",
            use_pca=False,
            flat_hand_mean=False,
            device="cpu",
        )
        betas = torch.from_numpy(beta.astype(np.float32)).reshape(1, 10).expand(len(selected), -1)
        with torch.no_grad():
            output = layer.forward(
                orient_aa,
                pose_aa,
                betas=betas,
                return_vertices=True,
            )
        output_joints = output["joints_21"].cpu().numpy()
        output_vertices = output["vertices"].cpu().numpy()
        wrist_target = selected[:, 96:99]
        offset = wrist_target - output_joints[:, 0]
        vertices[frame_valid] = output_vertices + offset[:, None]
        joints[frame_valid] = output_joints + offset[:, None]
        faces = np.asarray(layer.mano.faces, dtype=np.int64)
    else:
        faces = np.zeros((0, 3), dtype=np.int64)

    return {
        "verts": torch.from_numpy(vertices),
        "joints": torch.from_numpy(joints),
        "faces": torch.from_numpy(faces),
        "valid": torch.from_numpy(frame_valid),
    }


def project(points: np.ndarray, intrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    depth_valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 1e-4)
    uv = np.full((len(points), 2), -10000, dtype=np.int32)
    if np.any(depth_valid):
        projected = (intrinsic @ points[depth_valid].T).T
        uv[depth_valid] = np.rint(projected[:, :2] / projected[:, 2:3]).astype(np.int32)
    return uv, depth_valid


def draw_skeleton(
    image: np.ndarray,
    joints: np.ndarray,
    intrinsic: np.ndarray,
    *,
    color: tuple[int, int, int],
    joint_valid: np.ndarray | None = None,
    line_width: int = 2,
    rings_only: bool = False,
) -> np.ndarray:
    height, width = image.shape[:2]
    uv, depth_valid = project(joints, intrinsic)
    valid = depth_valid & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    if joint_valid is not None:
        valid &= np.asarray(joint_valid, dtype=bool)

    if not rings_only:
        for chain in CHAINS:
            for start, end in zip(chain[:-1], chain[1:]):
                if valid[start] and valid[end]:
                    cv2.line(image, tuple(uv[start]), tuple(uv[end]), color, line_width, cv2.LINE_AA)
        for start, end in PALM:
            if valid[start] and valid[end]:
                cv2.line(image, tuple(uv[start]), tuple(uv[end]), color, line_width, cv2.LINE_AA)

    for index, point in enumerate(uv):
        if not valid[index]:
            continue
        radius = 4 if index == 0 else 2
        if rings_only:
            cv2.circle(image, tuple(point), radius + 1, (15, 15, 15), 2, cv2.LINE_AA)
            cv2.circle(image, tuple(point), radius, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.circle(image, tuple(point), radius, color, -1, cv2.LINE_AA)
            cv2.circle(image, tuple(point), radius, (10, 10, 10), 1, cv2.LINE_AA)
    return image


def add_title(image: np.ndarray, title: str) -> None:
    cv2.rectangle(image, (0, 0), (image.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(image, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)


def render_episode(
    task_root: Path,
    record: dict[str, Any],
    arrays: dict[str, np.ndarray],
    hands: dict[str, dict[str, torch.Tensor]],
    output_path: Path,
    *,
    max_frames: int | None,
    requested_fps: float | None,
) -> dict[str, Any]:
    metadata = record["episode_metadata"]
    intrinsic = np.asarray(metadata["camera_intrinsic_processed"], dtype=np.float32)
    video_path = (
        task_root
        / "videos"
        / "chunk-000"
        / "observation.images.first_person"
        / record["video_file"]
    )
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    observed_camera = world_to_camera(arrays["joints_world"], arrays["camera"])
    cap = cv2.VideoCapture(str(video_path))
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    fps = requested_fps or source_fps
    length = len(arrays["state"])
    if max_frames is not None:
        length = min(length, max_frames)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=None,
    )
    rendered = 0
    try:
        for frame_index in range(length):
            ok, bgr = cap.read()
            if not ok:
                break
            raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            source_panel = raw.copy()
            fit_panel = raw.copy()

            for hand_index, side in enumerate(("left", "right")):
                source_valid = arrays["confidence"][frame_index, hand_index] >= 0.05
                draw_skeleton(
                    source_panel,
                    observed_camera[frame_index, hand_index],
                    intrinsic,
                    color=HAND_COLORS[side],
                    joint_valid=source_valid,
                )

                hand = hands[side]
                if bool(hand["valid"][frame_index]):
                    vertices_3d = hand["verts"][frame_index]
                    vertices_2d = project_vertices_to_2d(vertices_3d, torch.from_numpy(intrinsic))
                    face_depths, _ = get_face_visibility_and_depth(vertices_3d, hand["faces"])
                    fit_panel = render_hand_mesh(
                        fit_panel,
                        vertices_2d,
                        hand["faces"].numpy(),
                        face_depths,
                        side,
                    )
                    draw_skeleton(
                        fit_panel,
                        hand["joints"][frame_index].numpy(),
                        intrinsic,
                        color=HAND_COLORS[side],
                        line_width=2,
                    )
                draw_skeleton(
                    fit_panel,
                    observed_camera[frame_index, hand_index],
                    intrinsic,
                    color=(255, 255, 255),
                    joint_valid=source_valid,
                    rings_only=True,
                )

            add_title(source_panel, "EgoDex observed 3D joints")
            add_title(fit_panel, "MANO 120/80 | rings = EgoDex")
            footer = np.zeros((54, source_panel.shape[1] * 2, 3), dtype=np.uint8)
            rmse_mm = arrays["rmse"][frame_index] * 1000.0
            left_ok = bool(hands["left"]["valid"][frame_index])
            right_ok = bool(hands["right"]["valid"][frame_index])
            status = (
                f"frame {frame_index:04d} | RMSE L/R {rmse_mm[0]:.1f}/{rmse_mm[1]:.1f} mm | "
                f"valid L/R {int(left_ok)}/{int(right_ok)} | QC 0x{int(arrays['quality'][frame_index]):02x}"
            )
            cv2.putText(footer, record["source_id"], (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(footer, status, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA)
            writer.append_data(np.vstack([np.hstack([source_panel, fit_panel]), footer]))
            rendered += 1
    finally:
        cap.release()
        writer.close()

    fit_meta = metadata["mano_fit"]
    return {
        "source_id": record["source_id"],
        "output": str(output_path),
        "frames": rendered,
        "fps": fps,
        "left_valid_ratio": fit_meta["left_valid_ratio"],
        "right_valid_ratio": fit_meta["right_valid_ratio"],
        "quality_flagged_ratio": metadata["quality_flagged_ratio"],
        "left_median_rmse_mm": fit_meta["left_median_rmse_m"] * 1000.0,
        "right_median_rmse_mm": fit_meta["right_median_rmse_m"] * 1000.0,
    }


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    output_root = Path(args.output)
    source_ids = tuple(args.source_ids or DEFAULT_SOURCES)
    summaries = []

    for sample_index, source_id in enumerate(source_ids, start=1):
        print(f"[{sample_index}/{len(source_ids)}] Loading persisted fit: {source_id}", flush=True)
        task_root, record = load_episode_record(processed_root, source_id)
        arrays = load_episode_arrays(task_root, record)
        if args.max_frames is not None:
            limit = min(len(arrays["state"]), args.max_frames)
            arrays = {key: value[:limit] for key, value in arrays.items()}

        fit_meta = record["episode_metadata"]["mano_fit"]
        hands = {
            "left": reconstruct_hand(
                arrays["state"][:, :162],
                arrays["valid"][:, :162],
                np.asarray(fit_meta["left_beta"], dtype=np.float32),
                "left",
                args.mano_model_path,
            ),
            "right": reconstruct_hand(
                arrays["state"][:, 162:],
                arrays["valid"][:, 162:],
                np.asarray(fit_meta["right_beta"], dtype=np.float32),
                "right",
                args.mano_model_path,
            ),
        }
        filename = source_id.replace("/", "__") + "__mano12080_overlay.mp4"
        summary = render_episode(
            task_root,
            record,
            arrays,
            hands,
            output_root / filename,
            max_frames=args.max_frames,
            requested_fps=args.fps,
        )
        summaries.append(summary)
        print(f"  wrote {summary['frames']} frames -> {summary['output']}", flush=True)

    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
