from __future__ import annotations

from dataclasses import dataclass
from math import pi
from typing import Iterable

import numpy as np


IIWA_JOINT_LIMITS_DEG = np.array([170.0, 120.0, 170.0, 120.0, 170.0, 120.0, 175.0], dtype=float)
IIWA_JOINT_LIMITS_RAD = np.deg2rad(IIWA_JOINT_LIMITS_DEG)


@dataclass(frozen=True)
class LimitViolation:
    joint_index: int
    value_rad: float
    lower_rad: float
    upper_rad: float


def deg_to_rad(values: Iterable[float]) -> np.ndarray:
    return np.deg2rad(np.asarray(list(values), dtype=float))


def rad_to_deg(values: Iterable[float]) -> np.ndarray:
    return np.rad2deg(np.asarray(list(values), dtype=float))


def default_joint_limits() -> list[tuple[float, float]]:
    return [(-float(limit), float(limit)) for limit in IIWA_JOINT_LIMITS_RAD]


def as_joint_vector(values: Iterable[float], name: str = "关节向量") -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    if array.shape != (7,):
        raise ValueError(f"{name} 必须刚好包含 7 个值，当前形状为 {array.shape}。")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 包含 NaN 或 Inf。")
    return array


def check_joint_limits(q: Iterable[float], limits: Iterable[tuple[float, float]]) -> list[LimitViolation]:
    q_array = as_joint_vector(q)
    violations: list[LimitViolation] = []
    for index, (value, (lower, upper)) in enumerate(zip(q_array, limits), start=1):
        if value < lower or value > upper:
            violations.append(
                LimitViolation(
                    joint_index=index,
                    value_rad=float(value),
                    lower_rad=float(lower),
                    upper_rad=float(upper),
                )
            )
    return violations


def require_joint_limits(q: Iterable[float], limits: Iterable[tuple[float, float]]) -> np.ndarray:
    q_array = as_joint_vector(q)
    violations = check_joint_limits(q_array, limits)
    if violations:
        parts = [
            (
                f"a{v.joint_index}={v.value_rad:.6f} rad "
                f"({v.value_rad * 180.0 / pi:.3f} deg), "
                f"allowed [{v.lower_rad:.6f}, {v.upper_rad:.6f}] rad"
            )
            for v in violations
        ]
        raise ValueError("关节目标超过限位: " + "; ".join(parts))
    return q_array


def clip_to_joint_limits(q: Iterable[float], limits: Iterable[tuple[float, float]]) -> np.ndarray:
    q_array = as_joint_vector(q)
    lower = np.array([pair[0] for pair in limits], dtype=float)
    upper = np.array([pair[1] for pair in limits], dtype=float)
    return np.clip(q_array, lower, upper)


def limit_step(previous: Iterable[float], target: Iterable[float], max_step_rad: float) -> np.ndarray:
    prev_array = as_joint_vector(previous, "上一帧关节向量")
    target_array = as_joint_vector(target, "目标关节向量")
    max_step = abs(float(max_step_rad))
    if max_step <= 0.0:
        return target_array
    delta = np.clip(target_array - prev_array, -max_step, max_step)
    return prev_array + delta


def interpolate_joint_path(
    start: Iterable[float],
    target: Iterable[float],
    duration: float,
    rate: float,
    max_step_rad: float | None = None,
) -> list[np.ndarray]:
    start_array = as_joint_vector(start, "起始关节向量")
    target_array = as_joint_vector(target, "目标关节向量")
    steps = max(2, int(round(float(duration) * float(rate))))
    path: list[np.ndarray] = []
    previous = start_array
    for index in range(steps):
        alpha = index / float(steps - 1)
        smooth = alpha * alpha * (3.0 - 2.0 * alpha)
        q = start_array + (target_array - start_array) * smooth
        if max_step_rad is not None:
            q = limit_step(previous, q, max_step_rad)
        path.append(q.copy())
        previous = q
    return path
