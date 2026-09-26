"""Adapters between DexJoCo OpenPI observations/actions and MANO-D324 packets.

The model-side D324 layout follows docs/data conversion semantics:

    [left_d162 | right_d162]

Each D162 block is:

    [15 MANO-like finger rotations in 6D,
     wrist/root rotation in 6D,
     absolute wrist position,
     21 wrist-relative keypoints]

DexJoCo's simulator-side layout is Allegro raw control. This adapter keeps the
two spaces explicit and mirrors dataset.converter.dexjoco_converter so runtime
proprio/action packets are in the same representation used during training.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

if platform.system() == "Windows":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from scipy.spatial.transform import Rotation as R


D324_DIM = 324
D162_DIM = 162
HAND_QPOS_DIM = 16
LEFT_SLICE = slice(0, D162_DIM)
RIGHT_SLICE = slice(D162_DIM, D324_DIM)
HAND_POSE_SLICE = slice(0, 90)
WRIST_ROT6D_SLICE = slice(90, 96)
WRIST_POS_SLICE = slice(96, 99)
JOINTS_REL_SLICE = slice(99, 162)

# Fixed mount from the DexJoCo attachment-site TCP to the Allegro palm. These
# values must stay aligned with dataset.converter.dexjoco_converter.
TCP_TO_ALLEGRO_PALM_POSITION = np.asarray([0.05, 0.0, 0.03], dtype=np.float32)
TCP_TO_ALLEGRO_PALM_QUAT_WXYZ = np.asarray(
    [0.0, np.sqrt(0.5), 0.0, np.sqrt(0.5)], dtype=np.float32
)

FINGER_PREFIXES = {
    "index": "ff",
    "middle": "mf",
    "ring": "rf",
    "thumb": "th",
}

# D162 hand_pose_6d order from docs/converter:
# Index, Middle, Pinky, Ring, Thumb; each has MCP/PIP/DIP.
D162_FINGER_SLOT = {
    "index": 0,
    "middle": 3,
    "pinky": 6,
    "ring": 9,
    "thumb": 12,
}

FINGER_QPOS_SLICES = {
    "index": slice(0, 4),
    "middle": slice(4, 8),
    "ring": slice(8, 12),
    "thumb": slice(12, 16),
}

HandSource = Literal["allegro_fk", "first16", "zeros"]
HandSide = Literal["left", "right"]
DualArmHandMapping = Literal["canonical", "legacy_swapped"]


@dataclass(frozen=True)
class D324AdapterConfig:
    """Conversion choices for DexJoCo <-> D324 bridging.

    hand_qpos_source="allegro_fk" is the paper/eval path. It uses the same
    Allegro FK mapping as dataset.converter.dexjoco_converter. The older
    first16/zeros paths are kept only as explicit smoke-test fallbacks.
    """

    single_arm_side: HandSide = "right"
    hand_qpos_source: HandSource = "allegro_fk"
    dual_arm_hand_mapping: DualArmHandMapping = "canonical"
    allegro_model_path: str | None = None
    max_wrist_delta: float | None = None
    max_hand_delta: float | None = None


@dataclass(frozen=True)
class ParsedHandFrame:
    wrist_pos: np.ndarray
    wrist_quat_wxyz: np.ndarray
    qpos: np.ndarray


class DexJoCoD324Adapter:
    """Convert between DexJoCoOpenPIEnv state/action and D324 tensors."""

    def __init__(self, config: D324AdapterConfig | None = None) -> None:
        self.config = config or D324AdapterConfig()
        if self.config.dual_arm_hand_mapping not in {"canonical", "legacy_swapped"}:
            raise ValueError(
                "dual_arm_hand_mapping must be 'canonical' or 'legacy_swapped', "
                f"got {self.config.dual_arm_hand_mapping!r}"
            )
        self._previous_env_action: np.ndarray | None = None
        self._previous_qpos: dict[HandSide, np.ndarray] = {}
        self._fk: dict[HandSide, Any] = {}

    def reset(self) -> None:
        self._previous_env_action = None
        self._previous_qpos.clear()

    def observation_to_proprio_d324(self, obs: dict[str, object], dual_arm: bool) -> np.ndarray:
        state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
        proprio = np.zeros(D324_DIM, dtype=np.float32)
        if dual_arm:
            if state.size < 46:
                raise ValueError(f"dual-arm DexJoCo state must have at least 46 values, got {state.size}")

            raw_right = ParsedHandFrame(
                wrist_pos=state[0:3],
                wrist_quat_wxyz=_normalize_quat_wxyz(state[3:7]),
                qpos=state[14:30],
            )
            raw_left = ParsedHandFrame(
                wrist_pos=state[7:10],
                wrist_quat_wxyz=_normalize_quat_wxyz(state[10:14]),
                qpos=state[30:46],
            )
            if self.config.dual_arm_hand_mapping == "legacy_swapped":
                converter_left, converter_right = raw_right, raw_left
            else:
                converter_left, converter_right = raw_left, raw_right
            proprio[LEFT_SLICE] = self._pack_hand_d162(converter_left, "left")
            proprio[RIGHT_SLICE] = self._pack_hand_d162(converter_right, "right")
            self._seed_previous_env_action(raw_right, raw_left)
        else:
            if state.size < 23:
                raise ValueError(f"single-arm DexJoCo state must have at least 23 values, got {state.size}")
            side = self.config.single_arm_side
            side_slice = RIGHT_SLICE if side == "right" else LEFT_SLICE
            frame = ParsedHandFrame(
                wrist_pos=state[:3],
                wrist_quat_wxyz=_normalize_quat_wxyz(state[3:7]),
                qpos=state[7:23],
            )
            proprio[side_slice] = self._pack_hand_d162(frame, side)
            self._seed_previous_env_action(frame)
        return proprio

    def action_d324_to_env_action(self, action_d324: np.ndarray | list[float], dual_arm: bool) -> np.ndarray:
        action = _as_d324(action_d324)
        if dual_arm:
            if self.config.dual_arm_hand_mapping == "legacy_swapped":
                sim_right = self._d162_to_raw22(action[LEFT_SLICE], hand_side="left")
                sim_left = self._d162_to_raw22(action[RIGHT_SLICE], hand_side="right")
            else:
                sim_right = self._d162_to_raw22(action[RIGHT_SLICE], hand_side="right")
                sim_left = self._d162_to_raw22(action[LEFT_SLICE], hand_side="left")
            env_action = np.concatenate([sim_right, sim_left]).astype(np.float32)
        else:
            side = self.config.single_arm_side
            side_slice = RIGHT_SLICE if side == "right" else LEFT_SLICE
            env_action = self._d162_to_raw22(action[side_slice], hand_side=side)

        env_action = self._limit_delta(env_action)
        self._previous_env_action = env_action.copy()
        return env_action.astype(np.float32, copy=False)

    def native_action_to_env_action(self, action_raw44: np.ndarray | list[float], dual_arm: bool) -> np.ndarray:
        """Execute an already-native right-first raw44 target without D324 IK."""
        action = np.asarray(action_raw44, dtype=np.float32).reshape(-1)
        if action.shape != (44,):
            raise ValueError(f"native action must have shape [44], got {action.shape}")
        env_action = action if dual_arm else action[:22]
        env_action = self._limit_delta(env_action)
        self._previous_env_action = env_action.copy()
        return env_action.astype(np.float32, copy=False)

    def describe_wrist_delta(
        self,
        current_d324: np.ndarray | list[float],
        action_d324: np.ndarray | list[float],
        dual_arm: bool,
        *,
        include_all_hands: bool = False,
    ) -> list[dict[str, np.ndarray | str]]:
        """Return world-frame wrist target diagnostics for one D324 action."""
        current = _as_d324(current_d324)
        action = _as_d324(action_d324)
        if dual_arm:
            if self.config.dual_arm_hand_mapping == "legacy_swapped":
                specs = [
                    ("sim_right<-d324_left", LEFT_SLICE),
                    ("sim_left<-d324_right", RIGHT_SLICE),
                ]
            else:
                specs = [
                    ("sim_right<-d324_right", RIGHT_SLICE),
                    ("sim_left<-d324_left", LEFT_SLICE),
                ]
        else:
            side = self.config.single_arm_side
            side_slice = RIGHT_SLICE if side == "right" else LEFT_SLICE
            if include_all_hands:
                specs = [
                    ("d324_left", LEFT_SLICE),
                    ("d324_right", RIGHT_SLICE),
                ]
            else:
                specs = [(f"single_{side}", side_slice)]

        rows: list[dict[str, np.ndarray | str]] = []
        for label, hand_slice in specs:
            current_hand = current[hand_slice]
            action_hand = action[hand_slice]
            current_pos = current_hand[WRIST_POS_SLICE].copy()
            target_pos = action_hand[WRIST_POS_SLICE].copy()
            current_rotvec = _rot6d_to_rotvec(current_hand[WRIST_ROT6D_SLICE])
            target_rotvec = _rot6d_to_rotvec(action_hand[WRIST_ROT6D_SLICE])
            relative_rotvec = (
                R.from_rotvec(current_rotvec).inv() * R.from_rotvec(target_rotvec)
            ).as_rotvec().astype(np.float32)
            rows.append(
                {
                    "side": label,
                    "current_pos": current_pos,
                    "target_pos": target_pos,
                    "delta_pos": (target_pos - current_pos).astype(np.float32),
                    "current_rotvec": current_rotvec,
                    "target_rotvec": target_rotvec,
                    "relative_rotvec": relative_rotvec,
                }
            )
        return rows

    def _pack_hand_d162(self, frame: ParsedHandFrame, hand_side: HandSide) -> np.ndarray:
        # DexJoCo observes/controls the attachment-site TCP, while the v3 D324
        # training representation stores the mounted Allegro palm pose.
        frame = _tcp_frame_to_allegro_palm(frame)
        if self.config.hand_qpos_source != "allegro_fk":
            return _pack_d162_legacy(frame.wrist_pos, frame.wrist_quat_wxyz, frame.qpos)

        fk = self._get_fk(hand_side)
        d162 = np.zeros(D162_DIM, dtype=np.float32)
        d162[HAND_POSE_SLICE] = fk.finger_rot6d(frame.qpos)
        d162[WRIST_ROT6D_SLICE] = _quat_wxyz_to_rot6d(frame.wrist_quat_wxyz)
        d162[WRIST_POS_SLICE] = np.asarray(frame.wrist_pos, dtype=np.float32)

        joints_abs = fk.forward(frame)
        joints_rel = joints_abs - np.asarray(frame.wrist_pos, dtype=np.float32).reshape(1, 3)
        # Allegro has four fingers; converter masks pinky rotations/keypoints.
        joints_rel[17:21] = 0.0
        d162[JOINTS_REL_SLICE] = joints_rel.reshape(-1)
        return d162

    def _d162_to_raw22(self, d162: np.ndarray, *, hand_side: HandSide) -> np.ndarray:
        hand = np.asarray(d162, dtype=np.float32).reshape(-1)
        if hand.shape != (D162_DIM,):
            raise ValueError(f"D162 block must have shape [162], got {hand.shape}")
        palm_pos = hand[WRIST_POS_SLICE]
        palm_rotvec = _rot6d_to_rotvec(hand[WRIST_ROT6D_SLICE])
        wrist_pos, wrist_rotvec = _allegro_palm_pose_to_tcp(palm_pos, palm_rotvec)

        if self.config.hand_qpos_source == "zeros":
            qpos16 = np.zeros(HAND_QPOS_DIM, dtype=np.float32)
        elif self.config.hand_qpos_source == "first16":
            qpos16 = hand[:HAND_QPOS_DIM].astype(np.float32, copy=True)
        elif self.config.hand_qpos_source == "allegro_fk":
            qpos16 = self._d162_to_allegro_qpos(hand, hand_side=hand_side)
        else:
            raise ValueError(f"unsupported hand_qpos_source: {self.config.hand_qpos_source!r}")
        return np.concatenate([wrist_pos, wrist_rotvec, qpos16]).astype(np.float32)

    def _d162_to_allegro_qpos(self, d162: np.ndarray, *, hand_side: HandSide) -> np.ndarray:
        fk = self._get_fk(hand_side)
        hand_pose = np.asarray(d162[HAND_POSE_SLICE], dtype=np.float32)
        previous = self._previous_qpos.get(hand_side)
        qpos = np.zeros(HAND_QPOS_DIM, dtype=np.float32) if previous is None else previous.copy()

        for finger, q_slice in FINGER_QPOS_SLICES.items():
            prefix = FINGER_PREFIXES[finger]
            slot = D162_FINGER_SLOT[finger]
            target_mcp = _rotation_6d_to_matrix(hand_pose[slot * 6 : (slot + 1) * 6])
            target_pip = _rotation_6d_to_matrix(hand_pose[(slot + 1) * 6 : (slot + 2) * 6])
            target_dip = _rotation_6d_to_matrix(hand_pose[(slot + 2) * 6 : (slot + 3) * 6])

            qpos[q_slice.start + 0 : q_slice.start + 2] = _invert_two_axis_rotation(
                fk,
                prefix,
                target_mcp,
            )
            qpos[q_slice.start + 2] = _single_axis_angle(fk, prefix, 2, target_pip)
            qpos[q_slice.start + 3] = _single_axis_angle(fk, prefix, 3, target_dip)

        self._previous_qpos[hand_side] = qpos.copy()
        return qpos.astype(np.float32)

    def _get_fk(self, hand_side: HandSide):
        if hand_side not in self._fk:
            AllegroFK, default_allegro_model_path = _load_allegro_fk_symbols()
            model_path = Path(self.config.allegro_model_path) if self.config.allegro_model_path else default_allegro_model_path()
            self._fk[hand_side] = AllegroFK(model_path, hand_side)
        return self._fk[hand_side]

    def _seed_previous_env_action(
        self,
        right_or_single: ParsedHandFrame,
        left: ParsedHandFrame | None = None,
    ) -> None:
        """Initialize the rate limiter from the first observed robot pose."""
        if self._previous_env_action is not None:
            return
        right_raw = _parsed_hand_to_raw22(right_or_single)
        if left is None:
            self._previous_env_action = right_raw
        else:
            self._previous_env_action = np.concatenate(
                [right_raw, _parsed_hand_to_raw22(left)]
            ).astype(np.float32)

    def _limit_delta(self, env_action: np.ndarray) -> np.ndarray:
        if self._previous_env_action is None:
            return env_action
        out = env_action.copy()
        if self.config.max_wrist_delta is not None:
            max_delta = abs(float(self.config.max_wrist_delta))
            wrist_slices = [(slice(0, 3), slice(3, 6))]
            if out.size == 44:
                wrist_slices.append((slice(22, 25), slice(25, 28)))
            for pos_slice, rotvec_slice in wrist_slices:
                out[pos_slice] = self._previous_env_action[pos_slice] + np.clip(
                    out[pos_slice] - self._previous_env_action[pos_slice],
                    -max_delta,
                    max_delta,
                )
                # Rotvec components are discontinuous at +/-pi. Limit the
                # physical relative rotation, not their coordinate difference.
                out[rotvec_slice] = _limit_rotvec_delta_geodesic(
                    self._previous_env_action[rotvec_slice],
                    out[rotvec_slice],
                    max_delta,
                )
        if self.config.max_hand_delta is not None:
            max_delta = abs(float(self.config.max_hand_delta))
            hand_slices = [slice(6, 22)]
            if out.size == 44:
                hand_slices.append(slice(28, 44))
            for slc in hand_slices:
                out[slc] = self._previous_env_action[slc] + np.clip(
                    out[slc] - self._previous_env_action[slc], -max_delta, max_delta
                )
        return out


def _load_allegro_fk_symbols():
    from dataset.converter.dexjoco_converter import AllegroFK, default_allegro_model_path

    return AllegroFK, default_allegro_model_path


def _pack_d162_legacy(wrist_pos: np.ndarray, wrist_quat_wxyz: np.ndarray, qpos: np.ndarray) -> np.ndarray:
    out = np.zeros(D162_DIM, dtype=np.float32)
    out[:HAND_QPOS_DIM] = np.asarray(qpos, dtype=np.float32).reshape(-1)[:HAND_QPOS_DIM]
    out[WRIST_ROT6D_SLICE] = _quat_wxyz_to_rot6d(wrist_quat_wxyz)
    out[WRIST_POS_SLICE] = np.asarray(wrist_pos, dtype=np.float32).reshape(3)
    return out


def _parsed_hand_to_raw22(frame: ParsedHandFrame) -> np.ndarray:
    quat = _normalize_quat_wxyz(frame.wrist_quat_wxyz)
    rotvec = R.from_quat(quat, scalar_first=True).as_rotvec().astype(np.float32)
    return np.concatenate(
        [
            np.asarray(frame.wrist_pos, dtype=np.float32).reshape(3),
            rotvec,
            np.asarray(frame.qpos, dtype=np.float32).reshape(-1)[:HAND_QPOS_DIM],
        ]
    ).astype(np.float32)


def _tcp_frame_to_allegro_palm(frame: ParsedHandFrame) -> ParsedHandFrame:
    """Convert a DexJoCo attachment-site TCP frame to the D324 palm frame."""
    tcp_rotation = R.from_quat(
        _normalize_quat_wxyz(frame.wrist_quat_wxyz), scalar_first=True
    )
    mount_rotation = R.from_quat(TCP_TO_ALLEGRO_PALM_QUAT_WXYZ, scalar_first=True)
    palm_position = np.asarray(frame.wrist_pos, dtype=np.float64) + tcp_rotation.apply(
        TCP_TO_ALLEGRO_PALM_POSITION
    )
    palm_quat = (tcp_rotation * mount_rotation).as_quat(scalar_first=True)
    return ParsedHandFrame(
        wrist_pos=palm_position.astype(np.float32),
        wrist_quat_wxyz=palm_quat.astype(np.float32),
        qpos=np.asarray(frame.qpos, dtype=np.float32),
    )


def _allegro_palm_pose_to_tcp(
    palm_position: np.ndarray,
    palm_rotvec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a D324 palm target to DexJoCo's controlled TCP target."""
    palm_rotation = R.from_rotvec(np.asarray(palm_rotvec, dtype=np.float64))
    mount_rotation = R.from_quat(TCP_TO_ALLEGRO_PALM_QUAT_WXYZ, scalar_first=True)
    tcp_rotation = palm_rotation * mount_rotation.inv()
    tcp_position = np.asarray(palm_position, dtype=np.float64) - tcp_rotation.apply(
        TCP_TO_ALLEGRO_PALM_POSITION
    )
    return (
        tcp_position.astype(np.float32),
        tcp_rotation.as_rotvec().astype(np.float32),
    )


def _limit_rotvec_delta_geodesic(
    previous_rotvec: np.ndarray,
    target_rotvec: np.ndarray,
    max_angle: float,
) -> np.ndarray:
    """Limit an SO(3) target along its shortest relative-rotation path."""
    previous = R.from_rotvec(np.asarray(previous_rotvec, dtype=np.float64).reshape(3))
    target = R.from_rotvec(np.asarray(target_rotvec, dtype=np.float64).reshape(3))
    relative_rotvec = (previous.inv() * target).as_rotvec()
    angle = float(np.linalg.norm(relative_rotvec))
    if angle > max_angle and angle > 1e-12:
        relative_rotvec *= max_angle / angle
    limited = previous * R.from_rotvec(relative_rotvec)
    return limited.as_rotvec().astype(np.float32)


def _invert_two_axis_rotation(fk: Any, prefix: str, target_matrix: np.ndarray) -> np.ndarray:
    """Analytically invert the merged Allegro MCP rotation.

    The official models use signed Z->Y axes for the three regular fingers
    and signed X->Z axes for the thumb.  D324 stores the product of those two
    local rotations, so both cases have a direct atan2 inverse.
    """
    matrix = np.asarray(target_matrix, dtype=np.float64).reshape(3, 3)
    axis0 = _normalized_axis(fk, f"{prefix}j0")
    axis1 = _normalized_axis(fk, f"{prefix}j1")

    if _axis_family(axis0) == 2 and _axis_family(axis1) == 1:
        # R = Rz(s0*q0) Ry(s1*q1)
        angle0 = np.arctan2(-matrix[0, 1], matrix[1, 1])
        angle1 = np.arctan2(-matrix[2, 0], matrix[2, 2])
    elif _axis_family(axis0) == 0 and _axis_family(axis1) == 2:
        # R = Rx(s0*q0) Rz(s1*q1)
        angle0 = np.arctan2(-matrix[1, 2], matrix[2, 2])
        angle1 = np.arctan2(-matrix[0, 1], matrix[0, 0])
    else:
        raise ValueError(
            f"unsupported Allegro MCP axes for {prefix}: {axis0.tolist()} then {axis1.tolist()}"
        )

    values = np.asarray(
        [angle0 / _axis_sign(axis0), angle1 / _axis_sign(axis1)],
        dtype=np.float64,
    )
    for index in range(2):
        joint_id = fk._joint_id(f"{prefix}j{index}")
        lower, upper = np.asarray(fk.model.jnt_range[joint_id], dtype=np.float64)
        values[index] = np.clip(values[index], lower, upper)
    return values.astype(np.float32)


def _normalized_axis(fk: Any, joint_name: str) -> np.ndarray:
    axis = np.asarray(fk._joint_axes[joint_name], dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        raise ValueError(f"joint {joint_name} has a zero rotation axis")
    return axis / norm


def _axis_family(axis: np.ndarray) -> int:
    family = int(np.argmax(np.abs(axis)))
    expected = np.zeros(3, dtype=np.float64)
    expected[family] = np.sign(axis[family])
    if not np.allclose(axis, expected, atol=1e-6):
        raise ValueError(f"expected a signed coordinate axis, got {axis.tolist()}")
    return family


def _axis_sign(axis: np.ndarray) -> float:
    return float(axis[_axis_family(axis)])


def _single_axis_angle(fk: Any, prefix: str, joint_index: int, target_matrix: np.ndarray) -> float:
    axis = np.asarray(fk._joint_axes[f"{prefix}j{joint_index}"], dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-8)
    rotvec = R.from_matrix(np.asarray(target_matrix, dtype=np.float64)).as_rotvec()
    return float(np.dot(rotvec, axis))


def _normalize_quat_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat_wxyz, dtype=np.float32).reshape(4)
    norm = float(np.linalg.norm(quat))
    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return (quat / norm).astype(np.float32)


def _quat_wxyz_to_rot6d(quat_wxyz: np.ndarray) -> np.ndarray:
    quat = _normalize_quat_wxyz(quat_wxyz)
    matrix = R.from_quat(quat, scalar_first=True).as_matrix().astype(np.float32)
    return matrix[:, :2].reshape(-1, order="F").astype(np.float32)


def _rot6d_to_rotvec(rot6d: np.ndarray) -> np.ndarray:
    matrix = _rotation_6d_to_matrix(rot6d)
    return R.from_matrix(matrix).as_rotvec().astype(np.float32)


def _rotation_6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot6d, dtype=np.float32).reshape(6)
    a1 = rot[:3]
    a2 = rot[3:6]
    b1_norm = float(np.linalg.norm(a1))
    b1 = np.array([1.0, 0.0, 0.0], dtype=np.float32) if b1_norm < 1e-8 else a1 / b1_norm
    b2 = a2 - float(np.dot(b1, a2)) * b1
    if float(np.linalg.norm(b2)) < 1e-8:
        b2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(b1, b2))) > 0.95:
            b2 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        b2 = b2 - float(np.dot(b1, b2)) * b1
    b2 = b2 / max(float(np.linalg.norm(b2)), 1e-8)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1).astype(np.float32)


def _as_d324(value: np.ndarray | list[float]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.shape != (D324_DIM,):
        raise ValueError(f"action_d324 must have shape [324], got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("action_d324 contains NaN or Inf")
    return array
