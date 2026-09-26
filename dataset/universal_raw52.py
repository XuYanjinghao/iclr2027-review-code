"""Dataset-independent five-finger bimanual raw52 action conversion."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from dataset.dexjoco_native import d324_to_native_action
from dex_runtime.windows_local.d324_adapter import (
    D162_DIM,
    D324_DIM,
    HAND_POSE_SLICE,
    JOINTS_REL_SLICE,
    WRIST_POS_SLICE,
    WRIST_ROT6D_SLICE,
)
from dataset.converter.canonical_hand_d324 import rotation_6d_to_matrix


RAW26_DIM = 26
RAW52_DIM = 52
FINGER_NAMES = ("index", "middle", "ring", "thumb", "little")
FINGER_DIM = 4

# D162 stores index, middle, pinky, ring, thumb rotation triplets.
_D162_SLOTS = {"index": 0, "middle": 3, "little": 6, "ring": 9, "thumb": 12}
# D162 keypoint chains: wrist, MCP, PIP, DIP, fingertip.
_JOINT_CHAINS = {
    "thumb": (0, 1, 2, 3, 4),
    "index": (0, 5, 6, 7, 8),
    "middle": (0, 9, 10, 11, 12),
    "ring": (0, 13, 14, 15, 16),
    "little": (0, 17, 18, 19, 20),
}


def _angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = np.linalg.norm(a, axis=-1)
    b_norm = np.linalg.norm(b, axis=-1)
    denom = np.maximum(a_norm * b_norm, 1e-8)
    cosine = np.clip(np.sum(a * b, axis=-1) / denom, -1.0, 1.0)
    return np.arccos(cosine).astype(np.float32)


def _hand_d162_to_raw26(hand: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hand = np.asarray(hand, dtype=np.float32).reshape(-1, D162_DIM)
    mask = np.asarray(mask, dtype=np.float32).reshape(-1, D162_DIM)
    frames = len(hand)
    out = np.zeros((frames, RAW26_DIM), dtype=np.float32)
    out_mask = np.zeros_like(out)
    out[:, :3] = hand[:, WRIST_POS_SLICE]
    wrist_matrix = rotation_6d_to_matrix(hand[:, WRIST_ROT6D_SLICE])
    out[:, 3:6] = R.from_matrix(wrist_matrix).as_rotvec().astype(np.float32)
    hand_valid = np.any(mask > 0.5, axis=1)
    out_mask[hand_valid, :6] = 1.0
    joints_world = hand[:, JOINTS_REL_SLICE].reshape(frames, 21, 3)
    # D162 keypoints are wrist-relative but still expressed in the source
    # frame. Rotate them into the encoded palm frame so finger articulation is
    # invariant to camera and wrist orientation.
    joints = np.einsum("tji,tkj->tki", wrist_matrix, joints_world).astype(np.float32)
    joints_valid = np.any(mask[:, JOINTS_REL_SLICE] > 0.5, axis=1)
    for finger_index, finger in enumerate(FINGER_NAMES):
        chain = _JOINT_CHAINS[finger]
        mcp = joints[:, chain[1]] - joints[:, chain[0]]
        pip = joints[:, chain[2]] - joints[:, chain[1]]
        dip = joints[:, chain[3]] - joints[:, chain[2]]
        tip = joints[:, chain[4]] - joints[:, chain[3]]
        # Geometry-derived articulation is representation-independent. The
        # MCP spread angle is measured in the wrist-relative palm plane; the
        # remaining values are joint bend angles (straight = 0).
        mcp_abduction = np.arctan2(mcp[:, 0], np.maximum(np.abs(mcp[:, 1]), 1e-6))
        mcp_flexion = _angle_between(mcp, pip)
        pip_flexion = _angle_between(pip, dip)
        dip_flexion = _angle_between(dip, tip)
        start = 6 + finger_index * FINGER_DIM
        out[:, start : start + 4] = np.stack(
            [mcp_abduction, mcp_flexion, pip_flexion, dip_flexion], axis=1
        )
        finger_valid = joints_valid & np.all(np.isfinite(out[:, start : start + 4]), axis=1)
        out_mask[finger_valid, start : start + 4] = 1.0
    return out, out_mask


def d324_to_universal_raw52(
    values: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    dataset_name: str,
    allegro_model_path: str | None = None,
    adapter=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert one source episode/window to universal raw52.

    DexJoCo uses the existing Allegro raw44 bridge and receives a zero/masked
    little finger. Human datasets use geometry directly and never enter IK.
    """
    rows = np.asarray(values, dtype=np.float32).reshape(-1, D324_DIM)
    masks = np.ones_like(rows) if valid_mask is None else np.asarray(valid_mask, dtype=np.float32).reshape(-1, D324_DIM)
    name = str(dataset_name).lower()
    if name == "dexjoco":
        raw44, mask44 = d324_to_native_action(
            rows, masks, allegro_model_path=allegro_model_path, adapter=adapter
        )
        out = np.zeros((len(rows), RAW52_DIM), dtype=np.float32)
        out_mask = np.zeros_like(out)
        # Legacy raw44 is [right_raw22, left_raw22], while universal raw52 is
        # [left_raw26, right_raw26]. Reorder explicitly during embedding.
        for source, target in ((22, 0), (0, 26)):
            out[:, target : target + 22] = raw44[:, source : source + 22]
            out_mask[:, target : target + 22] = mask44[:, source : source + 22]
        return out, out_mask
    left, left_mask = _hand_d162_to_raw26(rows[:, :D162_DIM], masks[:, :D162_DIM])
    right, right_mask = _hand_d162_to_raw26(rows[:, D162_DIM:], masks[:, D162_DIM:])
    return np.concatenate([left, right], axis=1), np.concatenate([left_mask, right_mask], axis=1)


def fit_universal_raw52_stats(values: np.ndarray, mask: np.ndarray, *, semantic_field: str) -> dict[str, object]:
    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    q01 = np.full(values.shape[1], -1.0, dtype=np.float32)
    q99 = np.full(values.shape[1], 1.0, dtype=np.float32)
    for dim in range(values.shape[1]):
        selected = values[mask[:, dim] > 0.5, dim]
        if selected.size:
            q01[dim] = np.quantile(selected, 0.01)
            q99[dim] = np.quantile(selected, 0.99)
            if q99[dim] - q01[dim] < 1e-6:
                q01[dim] -= 1.0
                q99[dim] += 1.0
    return {
        "statistics_version": "universal_raw52_quantile_v1",
        "representation": "universal_raw52_v1",
        "normalization": "quantile",
        "semantic_field": semantic_field,
        "action_dim": RAW52_DIM,
        "dim": RAW52_DIM,
        "q01": q01.tolist(),
        "q99": q99.tolist(),
    }


def normalize_universal_raw52(values: np.ndarray, stats: dict[str, object]) -> np.ndarray:
    low = np.asarray(stats["q01"], dtype=np.float32)
    high = np.asarray(stats["q99"], dtype=np.float32)
    return np.clip(2.0 * (np.asarray(values, dtype=np.float32) - low) / np.maximum(high - low, 1e-6) - 1.0, -1.0, 1.0)
