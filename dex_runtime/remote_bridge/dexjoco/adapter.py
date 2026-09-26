"""DexJoCo benchmark action adapter.

模型服务返回的是项目统一的 absolute `mano_d324` 动作。DexJoCo 环境常见输入有
两类：继续吃 D324，或吃源 benchmark 的 Allegro raw action（单手 22 维/双手
44 维）。这里保留默认 D324 直通，同时提供 raw22/raw44 的可插拔转换入口。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Optional

import numpy as np


HAND_DIM = 162
ACTION_DIM = 324
WRIST_ROT_SLICE = slice(90, 96)
WRIST_POS_SLICE = slice(96, 99)

HandSide = Literal["left", "right"]
ActionFormat = Literal["d324", "raw22", "raw44", "custom"]
HandMode = Literal["auto", "left", "right", "both"]


@dataclass(frozen=True)
class DexJoCoHandCommand:
    side: HandSide
    d162: np.ndarray
    wrist_position: np.ndarray
    wrist_rot6d: np.ndarray
    wrist_rotvec: np.ndarray
    qpos16: Optional[np.ndarray] = None


@dataclass(frozen=True)
class DexJoCoControlTarget:
    action: np.ndarray
    action_format: str
    hands: dict[str, DexJoCoHandCommand] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class DexJoCoActionAdapterConfig:
    action_format: ActionFormat = "d324"
    hand_mode: HandMode = "auto"
    joint_limit_low: float | np.ndarray = -np.inf
    joint_limit_high: float | np.ndarray = np.inf
    max_delta: float | np.ndarray | None = None
    smoothing_alpha: float = 1.0
    active_threshold: float = 1e-6


HandJointMapper = Callable[[HandSide, np.ndarray], np.ndarray]
CustomActionMapper = Callable[[np.ndarray, dict[str, DexJoCoHandCommand]], np.ndarray]


class DexJoCoActionAdapter:
    """把模型 D324 action chunk 的单步输出转换为 DexJoCo 可执行动作。"""

    def __init__(
        self,
        config: DexJoCoActionAdapterConfig | None = None,
        *,
        hand_joint_mapper: Optional[HandJointMapper] = None,
        custom_action_mapper: Optional[CustomActionMapper] = None,
    ) -> None:
        self.config = config or DexJoCoActionAdapterConfig()
        self.hand_joint_mapper = hand_joint_mapper
        self.custom_action_mapper = custom_action_mapper
        self._previous: Optional[np.ndarray] = None
        self._validate_config()

    def reset(self) -> None:
        self._previous = None

    def adapt(self, action_d324: np.ndarray | list[float]) -> DexJoCoControlTarget:
        vector = _as_vector(action_d324, ACTION_DIM, "action_d324")
        filtered = self._filter(vector)
        hands = self._extract_hands(filtered)

        if self.custom_action_mapper is not None:
            env_action = np.asarray(self.custom_action_mapper(filtered.copy(), hands), dtype=np.float32).reshape(-1)
            fmt = "custom"
        elif self.config.action_format == "d324":
            env_action = filtered.copy()
            fmt = "d324"
        elif self.config.action_format == "raw22":
            env_action = self._to_raw22(hands)
            fmt = "raw22"
        elif self.config.action_format == "raw44":
            env_action = self._to_raw44(hands)
            fmt = "raw44"
        else:
            raise ValueError(f"不支持的 DexJoCo action_format: {self.config.action_format!r}")

        return DexJoCoControlTarget(
            action=env_action.astype(np.float32, copy=False),
            action_format=fmt,
            hands=hands,
            metadata={
                "hand_mode": self.config.hand_mode,
                "active_hands": sorted(hands.keys()),
                "has_hand_joint_mapper": self.hand_joint_mapper is not None,
            },
        )

    def __call__(self, action_d324: np.ndarray | list[float]) -> DexJoCoControlTarget:
        return self.adapt(action_d324)

    def _filter(self, vector: np.ndarray) -> np.ndarray:
        value = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        value = self._clip(value)
        if self._previous is not None and self.config.max_delta is not None:
            max_delta = np.abs(_broadcast(self.config.max_delta, ACTION_DIM, "max_delta"))
            value = self._previous + np.clip(value - self._previous, -max_delta, max_delta)
        if self._previous is not None and self.config.smoothing_alpha < 1.0:
            alpha = float(self.config.smoothing_alpha)
            value = alpha * value + (1.0 - alpha) * self._previous
        value = self._clip(value)
        self._previous = value.copy()
        return value

    def _clip(self, vector: np.ndarray) -> np.ndarray:
        low = _broadcast(self.config.joint_limit_low, ACTION_DIM, "joint_limit_low")
        high = _broadcast(self.config.joint_limit_high, ACTION_DIM, "joint_limit_high")
        return np.clip(vector, low, high)

    def _extract_hands(self, action: np.ndarray) -> dict[str, DexJoCoHandCommand]:
        selected = _selected_sides(action, mode=self.config.hand_mode, threshold=self.config.active_threshold)
        hands: dict[str, DexJoCoHandCommand] = {}
        for side in selected:
            d162 = action[:HAND_DIM] if side == "left" else action[HAND_DIM:]
            qpos = None
            if self.hand_joint_mapper is not None:
                qpos = _as_vector(self.hand_joint_mapper(side, d162.copy()), 16, f"{side}_qpos")
            hands[side] = DexJoCoHandCommand(
                side=side,
                d162=d162.copy(),
                wrist_position=d162[WRIST_POS_SLICE].copy(),
                wrist_rot6d=d162[WRIST_ROT_SLICE].copy(),
                wrist_rotvec=_rot6d_to_rotvec(d162[WRIST_ROT_SLICE]),
                qpos16=None if qpos is None else qpos.copy(),
            )
        return hands

    def _to_raw22(self, hands: dict[str, DexJoCoHandCommand]) -> np.ndarray:
        side = "right" if "right" in hands else next(iter(hands), None)
        if side is None:
            return np.zeros(22, dtype=np.float32)
        hand = hands[side]
        if hand.qpos16 is None:
            raise ValueError("action_format=raw22 需要提供 hand_joint_mapper，把 D162 转成 Allegro qpos16")
        return np.concatenate([hand.wrist_position, hand.wrist_rotvec, hand.qpos16], axis=0).astype(np.float32)

    def _to_raw44(self, hands: dict[str, DexJoCoHandCommand]) -> np.ndarray:
        parts = []
        # DexJoCo/OpenPI raw44 使用 right raw22 后接 left raw22。
        for side in ("right", "left"):
            hand = hands.get(side)
            if hand is None:
                parts.append(np.zeros(22, dtype=np.float32))
                continue
            if hand.qpos16 is None:
                raise ValueError("action_format=raw44 需要提供 hand_joint_mapper，把 D162 转成 Allegro qpos16")
            parts.append(np.concatenate([hand.wrist_position, hand.wrist_rotvec, hand.qpos16], axis=0))
        return np.concatenate(parts, axis=0).astype(np.float32)

    def _validate_config(self) -> None:
        if not 0.0 <= float(self.config.smoothing_alpha) <= 1.0:
            raise ValueError("smoothing_alpha 必须在 [0, 1] 内")
        _broadcast(self.config.joint_limit_low, ACTION_DIM, "joint_limit_low")
        _broadcast(self.config.joint_limit_high, ACTION_DIM, "joint_limit_high")
        if self.config.max_delta is not None:
            _broadcast(self.config.max_delta, ACTION_DIM, "max_delta")


def _selected_sides(action: np.ndarray, *, mode: HandMode, threshold: float) -> list[HandSide]:
    if mode == "left":
        return ["left"]
    if mode == "right":
        return ["right"]
    if mode == "both":
        return ["left", "right"]
    left_active = float(np.linalg.norm(action[:HAND_DIM])) > threshold
    right_active = float(np.linalg.norm(action[HAND_DIM:])) > threshold
    if left_active and right_active:
        return ["left", "right"]
    if left_active:
        return ["left"]
    if right_active:
        return ["right"]
    return ["right"]


def _rot6d_to_rotvec(rot6d: np.ndarray) -> np.ndarray:
    matrix = _rotation_6d_to_matrix(rot6d)
    trace = float(np.trace(matrix))
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(cos_theta))
    if theta < 1e-6:
        return np.zeros(3, dtype=np.float32)
    axis = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ],
        dtype=np.float32,
    )
    axis = axis / max(2.0 * float(np.sin(theta)), 1e-6)
    return (axis * theta).astype(np.float32)


def _rotation_6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    rot = _as_vector(rot6d, 6, "rot6d").astype(np.float32)
    a1 = rot[:3]
    a2 = rot[3:6]
    b1 = a1 / max(float(np.linalg.norm(a1)), 1e-6)
    b2 = a2 - float(np.dot(b1, a2)) * b1
    if float(np.linalg.norm(b2)) < 1e-6:
        b2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(b1, b2))) > 0.95:
            b2 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        b2 = b2 - float(np.dot(b1, b2)) * b1
    b2 = b2 / max(float(np.linalg.norm(b2)), 1e-6)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1).astype(np.float32)


def _as_vector(value: np.ndarray | list[float], length: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.shape != (length,):
        raise ValueError(f"{name} shape 应为 [{length}]，实际为 {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 只能包含有限数值")
    return array


def _broadcast(value: float | np.ndarray, length: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape == ():
        return np.full(length, float(array), dtype=np.float32)
    if array.shape != (length,):
        raise ValueError(f"{name} 必须是标量或 shape [{length}]，实际为 {array.shape}")
    return array
