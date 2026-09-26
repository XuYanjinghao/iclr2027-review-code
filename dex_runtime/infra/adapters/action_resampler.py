"""Geometry-aware policy-rate to controller-rate action resampling."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def rotation_6d_to_matrix(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64).reshape(6)
    a1 = _normalize(value[:3])
    a2 = value[3:]
    b2 = _normalize(a2 - np.dot(a1, a2) * a1)
    b3 = np.cross(a1, b2)
    return np.stack([a1, b2, b3], axis=-1)


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float64)
    return np.concatenate([m[:, 0], m[:, 1]], axis=0).astype(np.float32)


def _matrix_to_quat_xyzw(matrix: np.ndarray) -> np.ndarray:
    # Stable enough for the small interpolation intervals used by the
    # controller; this avoids making scipy a runtime requirement.
    m = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2.0
        q = np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
                      (m[1, 0] - m[0, 1]) / s, 0.25 * s])
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = ((1, 2) if i == 0 else (0, 2) if i == 1 else (0, 1))
        s = np.sqrt(max(1e-12, 1.0 + m[i, i] - m[j, j] - m[k, k])) * 2.0
        q = np.zeros(4, dtype=np.float64)
        q[i] = 0.25 * s
        q[3] = (m[k, j] - m[j, k]) / s
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
    return _normalize(q)


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = _normalize(np.asarray(q, dtype=np.float64))
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def slerp_rotation_6d(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    qa = _matrix_to_quat_xyzw(rotation_6d_to_matrix(a))
    qb = _matrix_to_quat_xyzw(rotation_6d_to_matrix(b))
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    if dot > 0.9995:
        q = _normalize((1.0 - alpha) * qa + alpha * qb)
    else:
        theta = np.arccos(np.clip(dot, -1.0, 1.0))
        q = (np.sin((1.0 - alpha) * theta) * qa + np.sin(alpha * theta) * qb) / np.sin(theta)
    return matrix_to_rotation_6d(_quat_to_matrix(q))


def resample_d324_actions(
    actions: np.ndarray,
    source_timestamps: Iterable[float],
    target_timestamps: Iterable[float],
    *,
    rotation_slices: tuple[slice, ...] | None = None,
) -> np.ndarray:
    """Resample D324 targets with linear non-rotation and SO(3) rotation interpolation."""
    values = np.asarray(actions, dtype=np.float32)
    source = np.asarray(tuple(source_timestamps), dtype=np.float64)
    target = np.asarray(tuple(target_timestamps), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 324:
        raise ValueError(f"actions must have shape [N,324], got {values.shape}")
    if source.shape != (values.shape[0],) or source.size == 0:
        raise ValueError("source_timestamps must match actions and be non-empty")
    if np.any(np.diff(source) <= 0):
        raise ValueError("source_timestamps must be strictly increasing")
    if target.size == 0:
        return np.empty((0, values.shape[1]), dtype=np.float32)
    result = np.empty((target.size, values.shape[1]), dtype=np.float32)
    if rotation_slices is None:
        rotation_slices = tuple(
            slice(hand + slot * 6, hand + (slot + 1) * 6)
            for hand in (0, 162)
            for slot in range(16)
        )
    for i, t in enumerate(target):
        right = int(np.searchsorted(source, t, side="left"))
        if right <= 0:
            left, right, alpha = 0, 0, 0.0
        elif right >= source.size:
            left, right, alpha = source.size - 1, source.size - 1, 0.0
        else:
            left = right - 1
            alpha = float((t - source[left]) / (source[right] - source[left]))
        if left == right:
            result[i] = values[left]
        else:
            result[i] = (1.0 - alpha) * values[left] + alpha * values[right]
            for slc in rotation_slices:
                result[i, slc] = slerp_rotation_6d(values[left, slc], values[right, slc], alpha)
    return result


def resample_native_actions(
    actions: np.ndarray,
    source_timestamps: Iterable[float],
    target_timestamps: Iterable[float],
) -> np.ndarray:
    """Resample DexJoCo raw22/raw44 with geodesic rotvec interpolation."""
    from scipy.spatial.transform import Rotation as R

    values = np.asarray(actions, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] not in {22, 44}:
        raise ValueError(f"native actions must be [N,22] or [N,44], got {values.shape}")
    source = np.asarray(tuple(source_timestamps), dtype=np.float64)
    target = np.asarray(tuple(target_timestamps), dtype=np.float64)
    result = np.empty((len(target), values.shape[1]), dtype=np.float32)
    rotation_starts = (3,) if values.shape[1] == 22 else (3, 25)
    for i, timestamp in enumerate(target):
        right = int(np.searchsorted(source, timestamp, side="left"))
        if right <= 0:
            left, right, alpha = 0, 0, 0.0
        elif right >= len(source):
            left, right, alpha = len(source) - 1, len(source) - 1, 0.0
        else:
            left = right - 1
            alpha = float((timestamp - source[left]) / (source[right] - source[left]))
        result[i] = values[left] if left == right else (1.0 - alpha) * values[left] + alpha * values[right]
        if left != right:
            for start in rotation_starts:
                r0, r1 = R.from_rotvec(values[left, start:start + 3]), R.from_rotvec(values[right, start:start + 3])
                result[i, start:start + 3] = (r0 * R.from_rotvec((r0.inv() * r1).as_rotvec() * alpha)).as_rotvec()
    return result


def resample_actions(actions, source_timestamps, target_timestamps):
    values = np.asarray(actions)
    if values.ndim == 2 and values.shape[1] == 324:
        return resample_d324_actions(values, source_timestamps, target_timestamps)
    return resample_native_actions(values, source_timestamps, target_timestamps)
