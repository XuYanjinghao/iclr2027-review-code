"""Camera-referenced D324 action conversion.

The stored D324 packets remain absolute in each observation camera.  This
module derives an action chunk whose wrist motion and wrist-relative joints
are all expressed in the actor's current camera frame.  It intentionally has
no torch dependency so conversion, statistics, and loader tests share exactly
the same geometry implementation.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np

from .action_preprocessing import (
    ACTION_DIM,
    HAND_DIM,
    HAND_OFFSETS,
    JOINTS_REL_SLICE,
    MIN_SCALE,
    WRIST_POS_SLICE,
    WRIST_ROT_SLICE,
    _matrix_to_rotation_6d,
    _rotation_6d_to_matrix,
    expand_action_to_d324,
    expand_valid_mask_to_d324,
    normalize_action_values,
    validate_action_normalizer_stats,
)


CAMERA_DELTA_REPRESENTATION = "camera_delta_d324_v1"
CAMERA_DELTA_STATS_VERSION = "camera_delta_quantile_v1"
CAMERA_DELTA_REFERENCE = "actor_current_frame"


def _poses(value: np.ndarray, *, length: int | None = None) -> np.ndarray:
    poses = np.asarray(value, dtype=np.float32)
    if poses.shape == (4, 4):
        poses = poses[None]
    if poses.ndim == 2 and poses.shape[-1] == 16:
        poses = poses.reshape(-1, 4, 4)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Expected camera poses [T,4,4] or [T,16], got {poses.shape}")
    if length is not None and poses.shape[0] != length:
        raise ValueError(f"Expected {length} target camera poses, got {poses.shape[0]}")
    return poses


def _pose_is_valid(pose: np.ndarray, atol: float = 1e-3) -> bool:
    if not np.all(np.isfinite(pose)):
        return False
    rotation = pose[:3, :3]
    return bool(
        np.max(np.abs(rotation.T @ rotation - np.eye(3, dtype=np.float32))) <= atol
        and abs(float(np.linalg.det(rotation)) - 1.0) <= 5 * atol
        and np.max(np.abs(pose[3] - np.asarray([0, 0, 0, 1], dtype=np.float32))) <= atol
    )


def camera_delta_d324_from_absolute(
    action_abs: np.ndarray,
    anchor_state_abs: np.ndarray,
    anchor_camera_pose_world: np.ndarray,
    target_camera_poses_world: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    anchor_valid_mask: np.ndarray | None = None,
    target_camera_valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert future absolute D324 packets to one actor-camera reference.

    Camera poses follow ``T_world_from_camera``.  ``action_abs[k]`` is expressed
    in the corresponding target camera ``target_camera_poses_world[k]``.
    """
    actions = expand_action_to_d324(action_abs).astype(np.float32, copy=False)
    anchor = np.asarray(anchor_state_abs, dtype=np.float32).reshape(-1)
    if anchor.shape == (HAND_DIM,):
        anchor = np.concatenate([anchor, np.zeros_like(anchor)])
    if anchor.shape != (ACTION_DIM,):
        raise ValueError(f"Expected anchor state [324], got {anchor.shape}")

    target_poses = _poses(target_camera_poses_world, length=len(actions))
    anchor_pose = _poses(anchor_camera_pose_world)
    if len(anchor_pose) != 1:
        raise ValueError("anchor_camera_pose_world must contain exactly one pose")
    anchor_pose = anchor_pose[0]

    mask = expand_valid_mask_to_d324(valid_mask, actions)
    if anchor_valid_mask is None:
        anchor_mask = np.ones(ACTION_DIM, dtype=np.float32)
    else:
        anchor_mask = np.asarray(anchor_valid_mask, dtype=np.float32).reshape(-1)
        if anchor_mask.shape == (HAND_DIM,):
            anchor_mask = np.concatenate([anchor_mask, np.zeros_like(anchor_mask)])
        if anchor_mask.shape != (ACTION_DIM,):
            raise ValueError(f"Expected anchor_valid_mask [324], got {anchor_mask.shape}")

    if target_camera_valid_mask is None:
        camera_valid = np.asarray([_pose_is_valid(p) for p in target_poses], dtype=bool)
    else:
        camera_valid = np.asarray(target_camera_valid_mask, dtype=bool).reshape(-1)
        if camera_valid.shape != (len(actions),):
            raise ValueError(
                f"Expected target_camera_valid_mask [{len(actions)}], got {camera_valid.shape}"
            )
        camera_valid &= np.asarray([_pose_is_valid(p) for p in target_poses], dtype=bool)
    anchor_camera_valid = _pose_is_valid(anchor_pose)

    output = actions.copy()
    rw_ca = anchor_pose[:3, :3]
    tw_ca = anchor_pose[:3, 3]
    for offset in HAND_OFFSETS:
        hand = slice(offset, offset + HAND_DIM)
        rot = slice(offset + WRIST_ROT_SLICE.start, offset + WRIST_ROT_SLICE.stop)
        pos = slice(offset + WRIST_POS_SLICE.start, offset + WRIST_POS_SLICE.stop)
        joints = slice(offset + JOINTS_REL_SLICE.start, offset + JOINTS_REL_SLICE.stop)

        anchor_hand_valid = bool(np.any(anchor_mask[hand] > 0.5))
        row_valid = camera_valid & anchor_camera_valid & anchor_hand_valid
        mask[:, hand] *= row_valid[:, None].astype(np.float32)

        r_ca_ha = _rotation_6d_to_matrix(anchor[rot])
        p_ca_ha = anchor[pos]
        r_ck_hk = _rotation_6d_to_matrix(actions[:, rot])
        rw_ck = target_poses[:, :3, :3]
        tw_ck = target_poses[:, :3, 3]
        r_ca_ck = np.einsum("ij,njk->nik", rw_ca.T, rw_ck)
        r_ca_hk = np.einsum("nij,njk->nik", r_ca_ck, r_ck_hk)
        r_delta = np.einsum("nij,jk->nik", r_ca_hk, r_ca_ha.T)
        output[:, rot] = _matrix_to_rotation_6d(r_delta)

        p_ck_hk = actions[:, pos]
        p_w_hk = np.einsum("nij,nj->ni", rw_ck, p_ck_hk) + tw_ck
        p_ca_hk = np.einsum("ij,nj->ni", rw_ca.T, p_w_hk - tw_ca)
        output[:, pos] = p_ca_hk - p_ca_ha

        joints_ck = actions[:, joints].reshape(-1, 21, 3)
        joints_ca = np.einsum("nij,nkj->nki", r_ca_ck, joints_ck)
        output[:, joints] = joints_ca.reshape(-1, 63)

    output *= mask
    return output.astype(np.float32), mask.astype(np.float32)


def camera_delta_d324_to_absolute(
    action_delta: np.ndarray,
    anchor_state_abs: np.ndarray,
    anchor_camera_pose_world: np.ndarray,
    target_camera_poses_world: np.ndarray,
) -> np.ndarray:
    """Invert :func:`camera_delta_d324_from_absolute`."""
    delta = expand_action_to_d324(action_delta).astype(np.float32, copy=False)
    anchor = np.asarray(anchor_state_abs, dtype=np.float32).reshape(-1)
    if anchor.shape == (HAND_DIM,):
        anchor = np.concatenate([anchor, np.zeros_like(anchor)])
    if anchor.shape != (ACTION_DIM,):
        raise ValueError(f"Expected anchor state [324], got {anchor.shape}")
    target_poses = _poses(target_camera_poses_world, length=len(delta))
    anchor_pose = _poses(anchor_camera_pose_world)[0]

    output = delta.copy()
    rw_ca = anchor_pose[:3, :3]
    tw_ca = anchor_pose[:3, 3]
    for offset in HAND_OFFSETS:
        rot = slice(offset + WRIST_ROT_SLICE.start, offset + WRIST_ROT_SLICE.stop)
        pos = slice(offset + WRIST_POS_SLICE.start, offset + WRIST_POS_SLICE.stop)
        joints = slice(offset + JOINTS_REL_SLICE.start, offset + JOINTS_REL_SLICE.stop)

        r_ca_ha = _rotation_6d_to_matrix(anchor[rot])
        r_delta = _rotation_6d_to_matrix(delta[:, rot])
        r_ca_hk = np.einsum("nij,jk->nik", r_delta, r_ca_ha)
        rw_ck = target_poses[:, :3, :3]
        tw_ck = target_poses[:, :3, 3]
        r_ck_ca = np.einsum("nij,jk->nik", np.transpose(rw_ck, (0, 2, 1)), rw_ca)
        r_ck_hk = np.einsum("nij,njk->nik", r_ck_ca, r_ca_hk)
        output[:, rot] = _matrix_to_rotation_6d(r_ck_hk)

        p_ca_hk = delta[:, pos] + anchor[pos]
        p_w_hk = np.einsum("ij,nj->ni", rw_ca, p_ca_hk) + tw_ca
        p_ck_hk = np.einsum("nij,nj->ni", np.transpose(rw_ck, (0, 2, 1)), p_w_hk - tw_ck)
        output[:, pos] = p_ck_hk

        joints_ca = delta[:, joints].reshape(-1, 21, 3)
        joints_ck = np.einsum("nij,nkj->nki", r_ck_ca, joints_ca)
        output[:, joints] = joints_ck.reshape(-1, 63)
    return output.astype(np.float32)


def make_camera_delta_action_sample(
    action_abs: np.ndarray,
    anchor_state_abs: np.ndarray,
    anchor_camera_pose_world: np.ndarray,
    target_camera_poses_world: np.ndarray,
    valid_mask: np.ndarray,
    stats: Mapping[str, Any] | None,
    *,
    anchor_valid_mask: np.ndarray | None = None,
    target_camera_valid_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    delta, combined_mask = camera_delta_d324_from_absolute(
        action_abs,
        anchor_state_abs,
        anchor_camera_pose_world,
        target_camera_poses_world,
        valid_mask,
        anchor_valid_mask=anchor_valid_mask,
        target_camera_valid_mask=target_camera_valid_mask,
    )
    return {
        "raw_action_abs": expand_action_to_d324(action_abs).astype(np.float32),
        "anchor_state": np.asarray(anchor_state_abs, dtype=np.float32).reshape(ACTION_DIM),
        "action_camera_delta": delta,
        "action_norm": normalize_action_values(delta, stats, combined_mask),
        "valid_mask": combined_mask,
    }


def fit_camera_delta_quantile_action_normalizer(
    blocks: Iterable[tuple[np.ndarray, np.ndarray]],
    *,
    q_low: float = 0.01,
    q_high: float = 0.99,
    max_samples: int = 200_000,
    seed: int = 42,
    source: str = "camera_delta_blocks",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit quantiles from already-derived ``(camera_delta, valid_mask)`` blocks."""
    rng = np.random.default_rng(seed)
    samples = np.zeros((max_samples, ACTION_DIM), dtype=np.float32)
    masks = np.zeros_like(samples)
    seen = kept = 0
    for values, valid_mask in blocks:
        values = expand_action_to_d324(values)
        valid_mask = expand_valid_mask_to_d324(valid_mask, values)
        for row, row_mask in zip(values, valid_mask):
            if not np.any(row_mask > 0.5):
                continue
            seen += 1
            if kept < max_samples:
                slot = kept
                kept += 1
            else:
                slot = int(rng.integers(0, seen))
                if slot >= max_samples:
                    continue
            samples[slot], masks[slot] = row, row_mask
    if kept == 0:
        raise ValueError("Cannot fit camera-delta normalizer: no valid frames")

    q01 = np.empty(ACTION_DIM, dtype=np.float32)
    q99 = np.empty(ACTION_DIM, dtype=np.float32)
    valid_counts = np.zeros(ACTION_DIM, dtype=np.int64)
    for dim in range(ACTION_DIM):
        values = samples[:kept, dim][masks[:kept, dim] > 0.5]
        valid_counts[dim] = len(values)
        if len(values) == 0:
            q01[dim], q99[dim] = -1.0, 1.0
        else:
            q01[dim] = np.quantile(values, q_low)
            q99[dim] = np.quantile(values, q_high)
            if q99[dim] - q01[dim] < MIN_SCALE:
                center = 0.5 * (q01[dim] + q99[dim])
                q01[dim], q99[dim] = center - 1.0, center + 1.0

    payload: dict[str, Any] = {
        "statistics_version": CAMERA_DELTA_STATS_VERSION,
        "normalization": "quantile",
        "representation": CAMERA_DELTA_REPRESENTATION,
        "reference_frame": CAMERA_DELTA_REFERENCE,
        "action_dim": ACTION_DIM,
        "q_low": float(q_low),
        "q_high": float(q_high),
        "action_q01": q01,
        "action_q99": q99,
        "num_seen_frames": seen,
        "num_sampled_frames": kept,
        "valid_counts": valid_counts.tolist(),
        "source": source,
    }
    payload.update(dict(metadata or {}))
    return validate_action_normalizer_stats(payload)
