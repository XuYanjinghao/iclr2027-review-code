"""Dataset-independent bimanual hand representation built from 21 keypoints.

This module intentionally does not depend on MANO or ARKit joint frames.  It
constructs a canonical palm frame and 15 local finger rotations directly from
the thumb-first 21-joint geometry:

    per hand = 15 * 6D local rotations
             + 6D canonical palm orientation
             + 3D absolute wrist position
             + 21 * 3D wrist-relative joints
             = 162 dimensions

The companion analytic FK decoder is mainly a diagnostic: it reconstructs the
hand using the encoded rotations and a fixed per-clip skeleton.  It lets us
verify that the rotation fields preserve the observed articulation without an
iterative parametric-hand fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


REPRESENTATION_NAME = "canonical_hand_d324_v1"

FINGER_CHAINS = (
    (0, 1, 2, 3, 4),       # thumb
    (0, 5, 6, 7, 8),       # index
    (0, 9, 10, 11, 12),    # middle
    (0, 13, 14, 15, 16),   # ring
    (0, 17, 18, 19, 20),   # little
)


@dataclass(frozen=True)
class CanonicalSkeleton:
    """Fixed geometry needed to decode rotations with analytic FK."""

    mcp_offsets: np.ndarray  # [5, 3], expressed in the canonical palm frame
    phalanx_lengths: np.ndarray  # [5, 3], MCP-PIP, PIP-DIP, DIP-tip


def _normalize(vector: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    valid = norm[..., 0] > eps
    return vector / np.maximum(norm, eps), valid


def rotation_matrix_to_6d(matrix: np.ndarray) -> np.ndarray:
    """Store the first two rotation-matrix columns in column-major order."""

    matrix = np.asarray(matrix, dtype=np.float32)
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)


def rotation_6d_to_matrix(rotation: np.ndarray) -> np.ndarray:
    """Continuous 6D rotation representation to an orthonormal matrix."""

    rotation = np.asarray(rotation, dtype=np.float32)
    first, first_valid = _normalize(rotation[..., :3])
    second = rotation[..., 3:6]
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second, second_valid = _normalize(second)
    third = np.cross(first, second)
    matrix = np.stack([first, second, third], axis=-1)
    valid = first_valid & second_valid & np.all(np.isfinite(matrix), axis=(-2, -1))
    if np.any(~valid):
        matrix = matrix.copy()
        matrix[~valid] = np.eye(3, dtype=np.float32)
    return matrix.astype(np.float32)


def temporal_smooth_joints(
    joints_camera: np.ndarray,
    frame_valid: np.ndarray | None = None,
    *,
    median_window: int = 5,
) -> np.ndarray:
    """Robustly smooth keypoints before extracting rotation directions.

    Positions stored in D162 remain untouched; this filter is only for the
    redundant rotation fields, whose bone directions are sensitive to
    sub-millimetre fingertip jitter.  Filtering is performed independently on
    contiguous valid spans and therefore never bridges a missing-hand gap.
    """

    joints = np.asarray(joints_camera, dtype=np.float32)
    if joints.ndim != 3 or joints.shape[1:] != (21, 3):
        raise ValueError(f"Expected joints [T,21,3], got {joints.shape}")
    if median_window < 1 or median_window % 2 == 0:
        raise ValueError("median_window must be a positive odd integer")
    if frame_valid is None:
        valid = np.all(np.isfinite(joints), axis=(1, 2))
    else:
        valid = np.asarray(frame_valid, dtype=bool)
    result = joints.copy()
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        return result

    split_points = np.flatnonzero(np.diff(indices) > 1) + 1
    for span in np.split(indices, split_points):
        if len(span) < 2:
            continue
        values = joints[span]
        window = min(median_window, len(span) if len(span) % 2 else len(span) - 1)
        if window >= 3:
            radius = window // 2
            padded = np.pad(values, ((radius, radius), (0, 0), (0, 0)), mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(
                padded, window_shape=window, axis=0
            )
            values = np.median(windows, axis=-1).astype(np.float32)
        if len(span) >= 3:
            padded = np.pad(values, ((1, 1), (0, 0), (0, 0)), mode="edge")
            values = (
                0.25 * padded[:-2]
                + 0.5 * padded[1:-1]
                + 0.25 * padded[2:]
            ).astype(np.float32)
        result[span] = values
    return result


def _canonical_palm_frames(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct wrist-centered anatomical frames from MCP geometry."""

    across = joints[:, 5] - joints[:, 17]  # little MCP -> index MCP
    forward = joints[:, 9] - joints[:, 0]  # wrist -> middle MCP
    x_axis, valid_x = _normalize(across)
    forward = forward - np.sum(forward * x_axis, axis=-1, keepdims=True) * x_axis
    y_axis, valid_y = _normalize(forward)
    z_axis, valid_z = _normalize(np.cross(x_axis, y_axis))
    y_axis, valid_y2 = _normalize(np.cross(z_axis, x_axis))
    frames = np.stack([x_axis, y_axis, z_axis], axis=-1).astype(np.float32)
    valid = valid_x & valid_y & valid_z & valid_y2
    return frames, valid


def _outgoing_bone_frames(
    joints: np.ndarray,
    joint_index: int,
    child_index: int,
    palm_frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a continuous frame whose x axis follows the outgoing bone.

    A frame defined only by ``bone_direction`` and the palm normal becomes
    singular when a flexed finger points along that normal.  We therefore use
    the palm normal to initialize twist and parallel-transport the secondary
    axis through time.  This removes artificial 180-degree twist flips without
    changing the observed bone direction.
    """

    x_axis, valid_x = _normalize(joints[:, child_index] - joints[:, joint_index])
    palm_normal = palm_frames[:, :, 2]
    z_axis = np.zeros_like(x_axis)
    valid_z = np.zeros(len(joints), dtype=bool)
    previous_z: np.ndarray | None = None
    for frame_index in range(len(joints)):
        if not valid_x[frame_index]:
            previous_z = None
            continue
        references = []
        if previous_z is not None:
            references.append(previous_z)
        references.extend(
            [
                palm_normal[frame_index],
                palm_frames[frame_index, :, 0],
                palm_frames[frame_index, :, 1],
            ]
        )
        for reference in references:
            candidate = reference - np.dot(
                reference, x_axis[frame_index]
            ) * x_axis[frame_index]
            norm = float(np.linalg.norm(candidate))
            if norm <= 1e-8:
                continue
            candidate = candidate / norm
            if previous_z is not None and np.dot(candidate, previous_z) < 0:
                candidate = -candidate
            z_axis[frame_index] = candidate
            valid_z[frame_index] = True
            previous_z = candidate
            break
        if not valid_z[frame_index]:
            previous_z = None

    y_axis, valid_y = _normalize(np.cross(z_axis, x_axis))
    z_axis, valid_z2 = _normalize(np.cross(x_axis, y_axis))
    frames = np.stack([x_axis, y_axis, z_axis], axis=-1).astype(np.float32)
    return frames, valid_x & valid_y & valid_z & valid_z2


def fit_canonical_skeleton(
    joints_camera: np.ndarray,
    frame_valid: np.ndarray | None = None,
) -> CanonicalSkeleton:
    """Estimate fixed palm offsets and bone lengths using robust medians."""

    joints = np.asarray(joints_camera, dtype=np.float32)
    if joints.ndim != 3 or joints.shape[1:] != (21, 3):
        raise ValueError(f"Expected joints [T,21,3], got {joints.shape}")
    palm_frames, geometry_valid = _canonical_palm_frames(joints)
    finite = np.all(np.isfinite(joints), axis=(1, 2))
    valid = geometry_valid & finite
    if frame_valid is not None:
        valid &= np.asarray(frame_valid, dtype=bool)
    if not np.any(valid):
        raise ValueError("No valid frames available for canonical skeleton")

    wrist = joints[:, 0]
    offsets = []
    lengths = []
    for chain in FINGER_CHAINS:
        mcp = chain[1]
        offset_camera = joints[:, mcp] - wrist
        offset_palm = np.einsum(
            "tji,tj->ti", palm_frames, offset_camera
        )
        offsets.append(np.nanmedian(offset_palm[valid], axis=0))
        lengths.append(
            [
                float(
                    np.nanmedian(
                        np.linalg.norm(
                            joints[valid, end] - joints[valid, start], axis=-1
                        )
                    )
                )
                for start, end in zip(chain[1:-1], chain[2:])
            ]
        )
    return CanonicalSkeleton(
        mcp_offsets=np.asarray(offsets, dtype=np.float32),
        phalanx_lengths=np.asarray(lengths, dtype=np.float32),
    )


def encode_hand_d162(
    joints_camera: np.ndarray,
    frame_valid: np.ndarray | None = None,
    rotation_joints_camera: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode one hand as canonical D162 without optimization."""

    joints = np.asarray(joints_camera, dtype=np.float32)
    if joints.ndim != 3 or joints.shape[1:] != (21, 3):
        raise ValueError(f"Expected joints [T,21,3], got {joints.shape}")
    rotation_joints = (
        joints
        if rotation_joints_camera is None
        else np.asarray(rotation_joints_camera, dtype=np.float32)
    )
    if rotation_joints.shape != joints.shape:
        raise ValueError(
            f"rotation_joints_camera must have shape {joints.shape}, got "
            f"{rotation_joints.shape}"
        )
    frames = len(joints)
    palm_frames, valid = _canonical_palm_frames(rotation_joints)
    valid &= np.all(np.isfinite(joints), axis=(1, 2))
    valid &= np.all(np.isfinite(rotation_joints), axis=(1, 2))
    valid &= np.linalg.norm(joints[:, 0], axis=-1) > 1e-8
    if frame_valid is not None:
        valid &= np.asarray(frame_valid, dtype=bool)

    local_rotations = []
    for chain in FINGER_CHAINS:
        parent_frame = palm_frames
        for joint_index, child_index in zip(chain[1:-1], chain[2:]):
            joint_frame, joint_valid = _outgoing_bone_frames(
                rotation_joints, joint_index, child_index, palm_frames
            )
            local = np.einsum(
                "tji,tjk->tik", parent_frame, joint_frame
            ).astype(np.float32)
            local_rotations.append(local)
            valid &= joint_valid
            parent_frame = joint_frame

    local_6d = rotation_matrix_to_6d(
        np.stack(local_rotations, axis=1)
    ).reshape(frames, 90)
    palm_6d = rotation_matrix_to_6d(palm_frames)
    wrist = joints[:, 0]
    joints_relative = joints - wrist[:, None]
    d162 = np.concatenate(
        [local_6d, palm_6d, wrist, joints_relative.reshape(frames, 63)],
        axis=1,
    ).astype(np.float32)
    d162[~valid] = 0.0
    return d162, valid


def decode_hand_fk(
    d162: np.ndarray,
    skeleton: CanonicalSkeleton,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode wrist/palm and 15 rotations through fixed-skeleton analytic FK."""

    values = np.asarray(d162, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 162:
        raise ValueError(f"Expected D162 [T,162], got {values.shape}")
    frames = len(values)
    local = rotation_6d_to_matrix(values[:, :90].reshape(frames, 15, 6))
    palm = rotation_6d_to_matrix(values[:, 90:96])
    wrist = values[:, 96:99]
    reconstructed = np.zeros((frames, 21, 3), dtype=np.float32)
    reconstructed[:, 0] = wrist

    rotation_index = 0
    for finger_index, chain in enumerate(FINGER_CHAINS):
        reconstructed[:, chain[1]] = wrist + np.einsum(
            "tij,j->ti", palm, skeleton.mcp_offsets[finger_index]
        )
        parent_frame = palm
        current_position = reconstructed[:, chain[1]]
        for segment_index, child_index in enumerate(chain[2:]):
            joint_frame = np.einsum(
                "tij,tjk->tik", parent_frame, local[:, rotation_index]
            )
            current_position = current_position + (
                joint_frame[:, :, 0]
                * skeleton.phalanx_lengths[finger_index, segment_index]
            )
            reconstructed[:, child_index] = current_position
            parent_frame = joint_frame
            rotation_index += 1

    valid = np.any(np.abs(values) > 1e-8, axis=1)
    reconstructed[~valid] = 0.0
    return reconstructed, valid


def encode_bimanual_d324(
    joints_camera: np.ndarray,
    frame_valid: np.ndarray | None = None,
    rotation_joints_camera: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode [T,2,21,3] ordered as left then right into D324."""

    joints = np.asarray(joints_camera, dtype=np.float32)
    if joints.ndim != 4 or joints.shape[1:] != (2, 21, 3):
        raise ValueError(f"Expected bimanual joints [T,2,21,3], got {joints.shape}")
    if frame_valid is None:
        frame_valid = np.ones((len(joints), 2), dtype=bool)
    rotation_joints = joints if rotation_joints_camera is None else np.asarray(
        rotation_joints_camera, dtype=np.float32
    )
    if rotation_joints.shape != joints.shape:
        raise ValueError(
            f"rotation_joints_camera must have shape {joints.shape}, got "
            f"{rotation_joints.shape}"
        )
    left, left_valid = encode_hand_d162(
        joints[:, 0], frame_valid[:, 0], rotation_joints[:, 0]
    )
    right, right_valid = encode_hand_d162(
        joints[:, 1], frame_valid[:, 1], rotation_joints[:, 1]
    )
    return np.concatenate([left, right], axis=1), np.stack([left_valid, right_valid], axis=1)
