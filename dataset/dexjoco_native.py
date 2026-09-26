"""DexJoCo native robot-space extraction from the repository D324 format.

Native state uses ``[right_tcp_pose7, left_tcp_pose7, right_qpos16,
left_qpos16]`` (46D). Native action uses ``[right_raw22, left_raw22]`` (44D),
where raw22 is ``[tcp_position3, tcp_rotvec3, allegro_qpos16]``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
from scipy.spatial.transform import Rotation as R

from dex_runtime.windows_local.d324_adapter import D324AdapterConfig, DexJoCoD324Adapter


NATIVE_STATE_DIM = 46
NATIVE_ACTION_DIM = 44
RAW22_DIM = 22


def d324_to_native_action(
    values: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    allegro_model_path: str | None = None,
    adapter: DexJoCoD324Adapter | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert D324 palm/FK packets into right-first DexJoCo raw44 targets."""
    rows = np.asarray(values, dtype=np.float32).reshape(-1, 324)
    masks = np.ones_like(rows) if valid_mask is None else np.asarray(valid_mask, dtype=np.float32).reshape(-1, 324)
    out = np.zeros((len(rows), NATIVE_ACTION_DIM), dtype=np.float32)
    out_mask = np.zeros_like(out)
    adapter = adapter or DexJoCoD324Adapter(
        D324AdapterConfig(hand_qpos_source="allegro_fk", allegro_model_path=allegro_model_path)
    )
    for index, row in enumerate(rows):
        right_valid = bool(np.any(masks[index, 162:] > 0.5))
        left_valid = bool(np.any(masks[index, :162] > 0.5))
        if right_valid:
            out[index, :RAW22_DIM] = adapter._d162_to_raw22(row[162:], hand_side="right")
            out_mask[index, :RAW22_DIM] = 1.0
        if left_valid:
            out[index, RAW22_DIM:] = adapter._d162_to_raw22(row[:162], hand_side="left")
            out_mask[index, RAW22_DIM:] = 1.0
    return out, out_mask


def native_action_to_d324(
    raw44: np.ndarray,
    *,
    dual_arm: bool = True,
    allegro_model_path: str | None = None,
    adapter: DexJoCoD324Adapter | None = None,
) -> np.ndarray:
    """Pack native raw22/raw44 targets through the runtime observation path.

    This is intentionally the inverse half of :func:`d324_to_native_action`:
    TCP pose and Allegro qpos are first laid out as the simulator's raw state,
    then converted to D324 by ``DexJoCoD324Adapter``.  It is useful for an
    oracle round-trip test because it exercises exactly the deployment FK/IK
    code, including the palm mount transform.
    """
    action = np.asarray(raw44, dtype=np.float32)
    width = NATIVE_ACTION_DIM if dual_arm else RAW22_DIM
    action = action.reshape(-1, width)
    if adapter is None:
        adapter = DexJoCoD324Adapter(
            D324AdapterConfig(
                hand_qpos_source="allegro_fk",
                allegro_model_path=allegro_model_path,
                max_wrist_delta=None,
                max_hand_delta=None,
            )
        )
    out = np.zeros((len(action), 324), dtype=np.float32)
    if dual_arm:
        states, _ = native_action_to_state(action, np.ones_like(action))
    else:
        # The single-arm runtime contract is [tcp_pose7, qpos16], not the
        # right/left-padded 46D dual-arm state layout.
        states = np.zeros((len(action), 23), dtype=np.float32)
        states[:, :3] = action[:, :3]
        states[:, 3:7] = R.from_rotvec(action[:, 3:6]).as_quat(
            scalar_first=True
        ).astype(np.float32)
        states[:, 7:23] = action[:, 6:22]
    for index, state in enumerate(states):
        out[index] = adapter.observation_to_proprio_d324(
            {"state": state}, dual_arm=dual_arm
        )
    return out


def native_action_to_state(raw44: np.ndarray, action_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw44 rotvec targets to the raw46 proprio quaternion layout."""
    action = np.asarray(raw44, dtype=np.float32).reshape(-1, NATIVE_ACTION_DIM)
    mask = np.asarray(action_mask, dtype=np.float32).reshape(-1, NATIVE_ACTION_DIM)
    state = np.zeros((len(action), NATIVE_STATE_DIM), dtype=np.float32)
    state_mask = np.zeros_like(state)
    # raw46: right pose7, left pose7, right hand16, left hand16.
    for side, action_start, pose_start, hand_start in (
        ("right", 0, 0, 14),
        ("left", 22, 7, 30),
    ):
        del side
        valid = np.any(mask[:, action_start : action_start + RAW22_DIM] > 0.5, axis=1)
        if not np.any(valid):
            continue
        state[valid, pose_start : pose_start + 3] = action[valid, action_start : action_start + 3]
        state[valid, pose_start + 3 : pose_start + 7] = R.from_rotvec(
            action[valid, action_start + 3 : action_start + 6]
        ).as_quat(scalar_first=True).astype(np.float32)
        state[valid, hand_start : hand_start + 16] = action[
            valid, action_start + 6 : action_start + 22
        ]
        state_mask[valid, pose_start : pose_start + 7] = 1.0
        state_mask[valid, hand_start : hand_start + 16] = 1.0
    return state, state_mask


def d324_to_native_state(
    values: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    allegro_model_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    raw44, raw44_mask = d324_to_native_action(
        values, valid_mask, allegro_model_path=allegro_model_path
    )
    return native_action_to_state(raw44, raw44_mask)


def fit_native_quantile_stats(
    values: np.ndarray,
    valid_mask: np.ndarray,
    *,
    semantic_field: str,
    q_low: float = 0.01,
    q_high: float = 0.99,
) -> dict[str, object]:
    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(valid_mask, dtype=np.float32)
    # Inactive hand dimensions should map physical zero to normalized zero.
    low = -np.ones(values.shape[1], dtype=np.float32)
    high = np.ones(values.shape[1], dtype=np.float32)
    for dim in range(values.shape[1]):
        selected = values[mask[:, dim] > 0.5, dim]
        if selected.size:
            low[dim] = np.quantile(selected, q_low)
            high[dim] = np.quantile(selected, q_high)
            if high[dim] - low[dim] < 1e-6:
                low[dim] -= 1.0
                high[dim] += 1.0
    return {
        "statistics_version": "dexjoco_native_quantile_v1",
        "normalization": "quantile",
        "representation": "dexjoco_native",
        "semantic_field": semantic_field,
        "dim": int(values.shape[1]),
        "q_low": float(q_low),
        "q_high": float(q_high),
        "q01": low.tolist(),
        "q99": high.tolist(),
    }


def normalize_native(values: np.ndarray, stats: Mapping[str, object]) -> np.ndarray:
    low = np.asarray(stats["q01"], dtype=np.float32)
    high = np.asarray(stats["q99"], dtype=np.float32)
    scale = np.maximum(high - low, 1e-6)
    return np.clip(2.0 * (np.asarray(values, dtype=np.float32) - low) / scale - 1.0, -1.0, 1.0)


def unnormalize_native(values: np.ndarray, stats: Mapping[str, object]) -> np.ndarray:
    low = np.asarray(stats["q01"], dtype=np.float32)
    high = np.asarray(stats["q99"], dtype=np.float32)
    bounded = np.clip(np.asarray(values, dtype=np.float32), -1.0, 1.0)
    return (0.5 * (bounded + 1.0) * np.maximum(high - low, 1e-6) + low).astype(np.float32)
