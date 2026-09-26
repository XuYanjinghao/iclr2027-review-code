"""Pure geometry and metadata helpers for the canonical camera-v4 converters."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

import numpy as np


SCHEMA_NAME = "d324_state_action_camera_v4"
LEGACY_SCHEMA_NAME = "d324_state_action_camera_v3"
MANO21_SUFFIXES = (
    "Hand",
    "ThumbKnuckle",
    "ThumbIntermediateBase",
    "ThumbIntermediateTip",
    "ThumbTip",
    "IndexFingerKnuckle",
    "IndexFingerIntermediateBase",
    "IndexFingerIntermediateTip",
    "IndexFingerTip",
    "MiddleFingerKnuckle",
    "MiddleFingerIntermediateBase",
    "MiddleFingerIntermediateTip",
    "MiddleFingerTip",
    "RingFingerKnuckle",
    "RingFingerIntermediateBase",
    "RingFingerIntermediateTip",
    "RingFingerTip",
    "LittleFingerKnuckle",
    "LittleFingerIntermediateBase",
    "LittleFingerIntermediateTip",
    "LittleFingerTip",
)

QUALITY_NONFINITE = 1 << 0
QUALITY_CAMERA_NONRIGID = 1 << 1
QUALITY_TIMESTAMP = 1 << 2
QUALITY_CAMERA_VELOCITY = 1 << 3
QUALITY_WRIST_VELOCITY = 1 << 4
QUALITY_ACCELERATION = 1 << 5
QUALITY_CANONICAL_FK = 1 << 6
# Kept as an import-compatible alias for tools that inspect legacy v3 outputs.
QUALITY_MANO_FIT = QUALITY_CANONICAL_FK
QUALITY_ROTATION_JUMP = 1 << 7


def egodex_joint_names(hand: str) -> tuple[str, ...]:
    prefix = str(hand).strip().lower()
    if prefix not in {"left", "right"}:
        raise ValueError(f"hand must be left/right, got {hand!r}")
    return tuple(prefix + suffix for suffix in MANO21_SUFFIXES)


def image_resize_crop_parameters(
    width: int,
    height: int,
    target_size: int = 384,
) -> dict[str, Any]:
    """Match FFmpeg scale-short-side + center-crop using integer dimensions."""
    if width <= 0 or height <= 0 or target_size <= 0:
        raise ValueError("width, height, and target_size must be positive")
    scale = float(target_size) / float(min(width, height))
    resized_width = max(target_size, int(round(width * scale)))
    resized_height = max(target_size, int(round(height * scale)))
    crop_left = (resized_width - target_size) // 2
    crop_top = (resized_height - target_size) // 2
    actual_scale_x = resized_width / float(width)
    actual_scale_y = resized_height / float(height)
    transform = np.asarray(
        [
            [actual_scale_x, 0.0, -float(crop_left)],
            [0.0, actual_scale_y, -float(crop_top)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return {
        "source_width": int(width),
        "source_height": int(height),
        "target_width": int(target_size),
        "target_height": int(target_size),
        "scale": scale,
        "scale_x": actual_scale_x,
        "scale_y": actual_scale_y,
        "resized_width": resized_width,
        "resized_height": resized_height,
        "crop_left": crop_left,
        "crop_top": crop_top,
        "image_transform": transform,
    }


def transform_intrinsics(
    intrinsic: np.ndarray,
    parameters: Mapping[str, Any],
) -> np.ndarray:
    intrinsic = np.asarray(intrinsic, dtype=np.float32)
    if intrinsic.shape != (3, 3):
        raise ValueError(f"Expected intrinsic [3,3], got {intrinsic.shape}")
    transform = np.asarray(parameters["image_transform"], dtype=np.float32)
    return (transform @ intrinsic).astype(np.float32)


def project_points(intrinsic: np.ndarray, points_camera: np.ndarray) -> np.ndarray:
    points = np.asarray(points_camera, dtype=np.float32)
    projected = np.einsum("ij,...j->...i", np.asarray(intrinsic, dtype=np.float32), points)
    return projected[..., :2] / projected[..., 2:3]


def deterministic_session_split(
    session_id: str,
    *,
    validation_percent: int = 1,
    seed: int = 42,
) -> str:
    if not 0 <= int(validation_percent) <= 100:
        raise ValueError("validation_percent must be in [0,100]")
    payload = f"egodex-v3|{seed}|{session_id}".encode("utf-8")
    bucket = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % 100
    return "val" if bucket < int(validation_percent) else "train"


def _robust_outliers(values: np.ndarray, threshold: float = 8.0) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(values)
    result = np.zeros(values.shape, dtype=bool)
    if finite.sum() < 4:
        return result
    median = np.median(values[finite])
    mad = np.median(np.abs(values[finite] - median))
    scale = max(1.4826 * float(mad), 1e-8)
    result[finite] = np.abs(values[finite] - median) / scale > threshold
    return result


def compute_quality_flags(
    camera_pose_world: np.ndarray,
    wrist_pose_world: np.ndarray,
    timestamps: np.ndarray,
    mano_fit_rmse: np.ndarray,
    *,
    max_fit_rmse_m: float = 0.03,
) -> np.ndarray:
    """Return non-destructive per-frame quality bit flags."""
    camera = np.asarray(camera_pose_world, dtype=np.float32)
    wrists = np.asarray(wrist_pose_world, dtype=np.float32)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    fit = np.asarray(mano_fit_rmse, dtype=np.float32)
    length = len(timestamps)
    flags = np.zeros(length, dtype=np.int32)
    finite = (
        np.all(np.isfinite(camera.reshape(length, -1)), axis=1)
        & np.all(np.isfinite(wrists.reshape(length, -1)), axis=1)
    )
    flags[~finite] |= QUALITY_NONFINITE
    rigid = np.asarray([_pose_matrix_is_rigid(pose) for pose in camera], dtype=bool)
    flags[~rigid] |= QUALITY_CAMERA_NONRIGID
    if length > 1:
        dt = np.diff(timestamps)
        invalid_time = (~np.isfinite(dt)) | (dt <= 0)
        flags[np.flatnonzero(invalid_time) + 1] |= QUALITY_TIMESTAMP
        safe_dt = np.maximum(dt, 1e-6)
        camera_speed = np.linalg.norm(np.diff(camera[:, :3, 3], axis=0), axis=1) / safe_dt
        wrist_positions = wrists[:, :, :3, 3]
        wrist_speed = np.nanmax(
            np.linalg.norm(np.diff(wrist_positions, axis=0), axis=-1), axis=1
        ) / safe_dt
        flags[np.flatnonzero(_robust_outliers(camera_speed)) + 1] |= QUALITY_CAMERA_VELOCITY
        flags[np.flatnonzero(_robust_outliers(wrist_speed)) + 1] |= QUALITY_WRIST_VELOCITY
        if length > 2:
            acceleration = np.abs(np.diff(wrist_speed)) / np.maximum(safe_dt[1:], 1e-6)
            flags[np.flatnonzero(_robust_outliers(acceleration)) + 2] |= QUALITY_ACCELERATION
    bad_fit = np.any((~np.isfinite(fit)) | (fit > max_fit_rmse_m), axis=1)
    flags[bad_fit] |= QUALITY_MANO_FIT
    return flags


def compute_canonical_quality_flags(
    camera_pose_world: np.ndarray,
    wrist_pose_world: np.ndarray,
    timestamps: np.ndarray,
    canonical_fk_rmse: np.ndarray,
    rotation_jump_degrees: np.ndarray,
    *,
    max_canonical_fk_rmse_m: float = 0.02,
    max_rotation_jump_degrees: float = 90.0,
) -> np.ndarray:
    """Return non-destructive QC flags for Canonical D324.

    Missing hands are represented by the D324 validity mask, so a missing-hand
    NaN diagnostic is not itself treated as an FK failure.  Only observed,
    finite diagnostics that exceed their configured threshold set a flag.
    """

    reconstruction = np.asarray(canonical_fk_rmse, dtype=np.float32)
    jumps = np.asarray(rotation_jump_degrees, dtype=np.float32)
    if reconstruction.ndim != 2 or reconstruction.shape[1] != 2:
        raise ValueError(
            "canonical_fk_rmse must have shape [T,2], got "
            f"{reconstruction.shape}"
        )
    if jumps.shape != reconstruction.shape:
        raise ValueError(
            "rotation_jump_degrees must match canonical_fk_rmse, got "
            f"{jumps.shape} vs {reconstruction.shape}"
        )

    # Reuse the representation-independent camera/time/motion checks.  Passing
    # zero residuals avoids applying the legacy MANO-specific threshold.
    flags = compute_quality_flags(
        camera_pose_world,
        wrist_pose_world,
        timestamps,
        np.zeros_like(reconstruction),
        max_fit_rmse_m=np.inf,
    )
    bad_reconstruction = np.any(
        np.isfinite(reconstruction)
        & (reconstruction > float(max_canonical_fk_rmse_m)),
        axis=1,
    )
    bad_jump = np.any(
        np.isfinite(jumps)
        & (jumps > float(max_rotation_jump_degrees)),
        axis=1,
    )
    flags[bad_reconstruction] |= QUALITY_CANONICAL_FK
    flags[bad_jump] |= QUALITY_ROTATION_JUMP
    return flags


def _pose_matrix_is_rigid(pose: np.ndarray, atol: float = 1e-3) -> bool:
    pose = np.asarray(pose, dtype=np.float32)
    if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
        return False
    rotation = pose[:3, :3]
    return bool(
        np.max(np.abs(rotation.T @ rotation - np.eye(3, dtype=np.float32))) <= atol
        and abs(float(np.linalg.det(rotation)) - 1.0) <= 5 * atol
        and np.max(np.abs(pose[3] - np.asarray([0, 0, 0, 1], dtype=np.float32))) <= atol
    )


def sha256_file(path: str | Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def probe_video(path: str | Path, ffprobe_binary: str = "ffprobe") -> dict[str, Any]:
    command = [
        ffprobe_binary,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {path}")
    stream = streams[0]

    def parse_rate(value: str | None) -> float:
        if not value:
            return 0.0
        numerator, _, denominator = value.partition("/")
        denom = float(denominator or 1)
        return float(numerator) / denom if denom else 0.0

    fps = parse_rate(stream.get("avg_frame_rate")) or parse_rate(stream.get("r_frame_rate"))
    frames_raw = stream.get("nb_frames")
    frames = int(frames_raw) if frames_raw not in (None, "N/A") else None
    if frames is None and fps > 0 and stream.get("duration") not in (None, "N/A"):
        frames = int(round(float(stream["duration"]) * fps))
    return {
        "codec_name": stream.get("codec_name"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(fps),
        "num_frames": frames,
        "duration": float(stream["duration"]) if stream.get("duration") not in (None, "N/A") else None,
    }
