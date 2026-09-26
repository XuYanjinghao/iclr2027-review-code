"""Shared D324 action relative conversion and normalization utilities."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


ACTION_DIM = 324
HAND_DIM = 162
WRIST_ROT_SLICE = slice(90, 96)
WRIST_POS_SLICE = slice(96, 99)
JOINTS_REL_SLICE = slice(99, 162)
HAND_OFFSETS = (0, 162)
IDENTITY_6D = np.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
DEFAULT_Q_LOW = 0.01
DEFAULT_Q_HIGH = 0.99
MIN_SCALE = 1e-6
ACTION_NORMALIZER_REPRESENTATIONS = {
    "absolute_d324": {
        "statistics_version": "absolute_quantile_v1",
        "future_wrist_target_mode": "absolute",
    },
    "relative_to_anchor": {
        "statistics_version": "relative_quantile_v1",
        "future_wrist_target_mode": "residual_to_actor",
    },
    "camera_delta_d324_v1": {
        "statistics_version": "camera_delta_quantile_v1",
        "future_wrist_target_mode": "camera_delta",
    },
    "dexjoco_native44": {
        "statistics_version": "dexjoco_native_quantile_v1",
        "future_wrist_target_mode": "absolute",
    },
    "universal_raw52_v1": {
        "statistics_version": "universal_raw52_quantile_v1",
        "future_wrist_target_mode": "absolute",
    },
}
ACTION_NORMALIZER_REPRESENTATION_ALIASES = {
    "absolute": "absolute_d324",
    "absolute_d324": "absolute_d324",
    "abs_d324": "absolute_d324",
    "relative": "relative_to_anchor",
    "relative_to_anchor": "relative_to_anchor",
    "residual": "relative_to_anchor",
    "residual_to_actor": "relative_to_anchor",
    "camera_delta": "camera_delta_d324_v1",
    "camera_delta_d324": "camera_delta_d324_v1",
    "camera_delta_d324_v1": "camera_delta_d324_v1",
    "dexjoco_native": "dexjoco_native44",
    "dexjoco_native44": "dexjoco_native44",
    "native44": "dexjoco_native44",
    "universal_raw52": "universal_raw52_v1",
    "universal_raw52_v1": "universal_raw52_v1",
}


def _as_float32_array(value: Any, *, shape: tuple[int, ...] | None = None) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if shape is not None and arr.shape != shape:
        raise ValueError(f"Expected shape {shape}, got {arr.shape}")
    return arr


def resolve_action_normalizer_representation(value: Any = None) -> str:
    """Resolve the explicit action-normalizer representation config value."""
    if isinstance(value, Mapping):
        if "action_normalizer" in value and isinstance(value["action_normalizer"], Mapping):
            value = value["action_normalizer"]
        value = value.get("representation", value.get("action_normalizer_representation", "absolute_d324"))
    if value is None:
        value = "absolute_d324"
    key = str(value).strip().lower()
    try:
        return ACTION_NORMALIZER_REPRESENTATION_ALIASES[key]
    except KeyError as exc:
        raise ValueError(
            "data.action_normalizer.representation must be one of "
            f"{sorted(ACTION_NORMALIZER_REPRESENTATIONS)}, got {value!r}"
        ) from exc


def expected_action_normalizer_identity(representation: Any) -> dict[str, str]:
    resolved = resolve_action_normalizer_representation(representation)
    identity = ACTION_NORMALIZER_REPRESENTATIONS[resolved]
    return {
        "representation": resolved,
        "statistics_version": identity["statistics_version"],
        "future_wrist_target_mode": identity["future_wrist_target_mode"],
    }


def action_normalizer_fingerprint(stats: Mapping[str, Any]) -> str:
    """Stable hash of the action normalizer semantics and quantile arrays."""
    q01, q99 = normalizer_quantiles(stats)
    payload = {
        "statistics_version": str(stats.get("statistics_version", "")),
        "representation": str(stats.get("representation", "")),
        "normalization": str(stats.get("normalization", "")),
        "action_dim": int(stats.get("action_dim", ACTION_DIM)),
        "q_low": float(stats.get("q_low", DEFAULT_Q_LOW)),
        "q_high": float(stats.get("q_high", DEFAULT_Q_HIGH)),
        "semantic_field": str(stats.get("semantic_field", "")),
        "reference_frame": str(stats.get("reference_frame", "")),
        "data_schema": str(stats.get("data_schema", "")),
        "source_representation": str(stats.get("source_representation", "")),
        "source_data_schemas": stats.get("source_data_schemas"),
        "source_representations": stats.get("source_representations"),
        "source_fps": stats.get("source_fps"),
        "action_fps": stats.get("action_fps"),
        "video_fps": stats.get("video_fps"),
        "max_video_frames": stats.get("max_video_frames"),
        "actor_stride": stats.get("actor_stride"),
        "prediction_horizon": stats.get("prediction_horizon"),
        "dataset_split": str(stats.get("dataset_split", "")),
    }
    # New artifacts cryptographically bind their selected task/domain coverage.
    # Keep these conditional so legacy artifacts without the fields retain
    # their historical fingerprint and checkpoint compatibility.
    if "task_filter" in stats:
        payload["task_filter"] = sorted(str(value) for value in stats["task_filter"])
    if "source_kind_filter" in stats:
        payload["source_kind_filter"] = sorted(
            str(value) for value in stats["source_kind_filter"]
        )
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8"))
    digest.update(np.asarray(q01, dtype=np.float32).tobytes())
    digest.update(np.asarray(q99, dtype=np.float32).tobytes())
    return digest.hexdigest()


def legacy_action_normalizer_fingerprint_v1(stats: Mapping[str, Any]) -> str:
    """Hash normalizer stats using the metadata schema used by older checkpoints."""
    q01, q99 = normalizer_quantiles(stats)
    payload = {
        "statistics_version": str(stats.get("statistics_version", "")),
        "representation": str(stats.get("representation", "")),
        "normalization": str(stats.get("normalization", "")),
        "action_dim": int(stats.get("action_dim", ACTION_DIM)),
        "q_low": float(stats.get("q_low", DEFAULT_Q_LOW)),
        "q_high": float(stats.get("q_high", DEFAULT_Q_HIGH)),
        "semantic_field": str(stats.get("semantic_field", "")),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8"))
    digest.update(np.asarray(q01, dtype=np.float32).tobytes())
    digest.update(np.asarray(q99, dtype=np.float32).tobytes())
    return digest.hexdigest()


def action_normalizer_metadata(stats: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "statistics_version": stats.get("statistics_version"),
        "representation": stats.get("representation"),
        "normalization": stats.get("normalization"),
        "statistics_path": stats.get("statistics_path"),
        "statistics_sha256": stats.get("statistics_sha256") or action_normalizer_fingerprint(stats),
        "semantic_field": stats.get("semantic_field"),
        "reference_frame": stats.get("reference_frame"),
        "data_schema": stats.get("data_schema"),
        "source_representation": stats.get("source_representation"),
        "source_data_schemas": stats.get("source_data_schemas"),
        "source_representations": stats.get("source_representations"),
        "source_fps": stats.get("source_fps"),
        "action_fps": stats.get("action_fps"),
        "video_fps": stats.get("video_fps"),
        "max_video_frames": stats.get("max_video_frames"),
        "actor_stride": stats.get("actor_stride"),
        "prediction_horizon": stats.get("prediction_horizon"),
        "dataset_split": stats.get("dataset_split"),
        "task_filter": stats.get("task_filter"),
        "source_kind_filter": stats.get("source_kind_filter"),
    }


def require_matching_action_normalizer_metadata(
    stats: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
    *,
    context: str,
) -> None:
    if not metadata:
        raise ValueError(
            f"{context} 缺少 action_normalizer metadata，无法证明 checkpoint/cache "
            "与当前 stats 文件一致；请重新生成对应 artifact。"
        )
    actual = action_normalizer_metadata(stats)
    expected = dict(metadata)
    key_pairs = [
        ("statistics_version", "statistics_version"),
        ("representation", "representation"),
        ("normalization", "normalization"),
        ("statistics_sha256", "statistics_sha256"),
        ("semantic_field", "semantic_field"),
        ("reference_frame", "reference_frame"),
        ("data_schema", "data_schema"),
        ("source_representation", "source_representation"),
        ("source_data_schemas", "source_data_schemas"),
        ("source_representations", "source_representations"),
        ("source_fps", "source_fps"),
        ("action_fps", "action_fps"),
        ("video_fps", "video_fps"),
        ("max_video_frames", "max_video_frames"),
        ("actor_stride", "actor_stride"),
        ("prediction_horizon", "prediction_horizon"),
        ("dataset_split", "dataset_split"),
        ("task_filter", "task_filter"),
        ("source_kind_filter", "source_kind_filter"),
    ]
    mismatches = []
    for actual_key, expected_key in key_pairs:
        actual_value = actual.get(actual_key)
        expected_value = expected.get(expected_key)
        if str(actual_value) != str(expected_value):
            mismatches.append(f"{expected_key}: artifact={expected_value!r}, current={actual_value!r}")
    if mismatches:
        raise ValueError(
            f"{context} 的 action normalizer metadata 与当前 stats 不一致："
            + "; ".join(mismatches)
            + "。请使用同一个 action normalizer 重新训练/重新生成 cache。"
        )


def _rotation_6d_to_matrix(rot_6d: np.ndarray) -> np.ndarray:
    """Convert 6D rotation columns [R[:,0], R[:,1]] to rotation matrices."""
    rot = np.asarray(rot_6d, dtype=np.float32)
    original_shape = rot.shape[:-1]
    rot = rot.reshape(-1, 6)
    a1 = rot[:, 0:3]
    a2 = rot[:, 3:6]

    a1_norm = np.linalg.norm(a1, axis=-1, keepdims=True)
    b1 = a1 / np.maximum(a1_norm, MIN_SCALE)
    tiny = (a1_norm[:, 0] < MIN_SCALE)
    if np.any(tiny):
        b1[tiny] = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)

    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2_raw = a2 - proj
    b2_norm = np.linalg.norm(b2_raw, axis=-1, keepdims=True)
    b2 = b2_raw / np.maximum(b2_norm, MIN_SCALE)
    tiny = (b2_norm[:, 0] < MIN_SCALE)
    if np.any(tiny):
        fallback = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
        alt = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
        use_alt = np.abs(np.sum(b1[tiny] * fallback, axis=-1)) > 0.95
        replacement = np.repeat(fallback[None, :], int(tiny.sum()), axis=0)
        replacement[use_alt] = alt
        replacement = replacement - np.sum(b1[tiny] * replacement, axis=-1, keepdims=True) * b1[tiny]
        replacement = replacement / np.maximum(np.linalg.norm(replacement, axis=-1, keepdims=True), MIN_SCALE)
        b2[tiny] = replacement

    b3 = np.cross(b1, b2)
    mats = np.stack([b1, b2, b3], axis=-1).astype(np.float32)
    return mats.reshape(*original_shape, 3, 3)


def _matrix_to_rotation_6d(rot_mat: np.ndarray) -> np.ndarray:
    """Convert rotation matrices to 6D columns [R[:,0], R[:,1]]."""
    mat = np.asarray(rot_mat, dtype=np.float32)
    return np.concatenate([mat[..., :, 0], mat[..., :, 1]], axis=-1).astype(np.float32)


def _left_multiply_3x3(left: np.ndarray, right_batch: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float32).reshape(3, 3)
    right = np.asarray(right_batch, dtype=np.float32).reshape(-1, 3, 3)
    return np.sum(left[None, :, :, None] * right[:, None, :, :], axis=2).astype(np.float32)


def _right_multiply_points(points: np.ndarray, right: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    mat = np.asarray(right, dtype=np.float32).reshape(3, 3)
    return np.sum(pts[..., :, None] * mat.reshape(*([1] * (pts.ndim - 1)), 3, 3), axis=-2).astype(np.float32)


def expand_action_to_d324(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32)
    if action.ndim != 2:
        raise ValueError(f"Expected action shape [T, D], got {action.shape}")
    if action.shape[1] == ACTION_DIM:
        return action
    if action.shape[1] == HAND_DIM:
        return np.concatenate([action, np.zeros_like(action)], axis=-1)
    raise ValueError(f"Expected action dim 162 or 324, got {action.shape[1]}")


def expand_valid_mask_to_d324(valid_mask: np.ndarray | None, action_abs: np.ndarray) -> np.ndarray:
    action_abs = expand_action_to_d324(action_abs)
    if valid_mask is None:
        left_active = np.any(np.abs(action_abs[:, :HAND_DIM]) > 1e-6, axis=1, keepdims=True)
        right_active = np.any(np.abs(action_abs[:, HAND_DIM:]) > 1e-6, axis=1, keepdims=True)
        return np.concatenate(
            [
                np.repeat(left_active.astype(np.float32), HAND_DIM, axis=1),
                np.repeat(right_active.astype(np.float32), HAND_DIM, axis=1),
            ],
            axis=1,
        ).astype(np.float32)

    mask = np.asarray(valid_mask, dtype=np.float32)
    if mask.shape == (action_abs.shape[0], HAND_DIM):
        mask = np.concatenate([mask, np.zeros_like(mask)], axis=-1)
    if mask.shape != action_abs.shape:
        raise ValueError(f"Expected valid_mask shape {action_abs.shape}, got {mask.shape}")
    return mask.astype(np.float32)


def action_abs_to_relative(
    action_abs: np.ndarray,
    anchor_state: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert processed D324 absolute wrist poses to an anchor-relative action."""
    action_abs = expand_action_to_d324(action_abs).astype(np.float32, copy=False)
    if action_abs.shape[0] == 0:
        raise ValueError("Cannot relativize an empty action sequence.")
    anchor = action_abs[0] if anchor_state is None else np.asarray(anchor_state, dtype=np.float32)
    if anchor.shape[-1] == HAND_DIM:
        anchor = np.concatenate([anchor, np.zeros_like(anchor)], axis=-1)
    anchor = anchor.reshape(ACTION_DIM).astype(np.float32)

    mask = expand_valid_mask_to_d324(valid_mask, action_abs) if valid_mask is not None else None
    action_rel = action_abs.copy()
    for offset in HAND_OFFSETS:
        hand = slice(offset, offset + HAND_DIM)
        rot_slice = slice(offset + WRIST_ROT_SLICE.start, offset + WRIST_ROT_SLICE.stop)
        pos_slice = slice(offset + WRIST_POS_SLICE.start, offset + WRIST_POS_SLICE.stop)
        joints_slice = slice(offset + JOINTS_REL_SLICE.start, offset + JOINTS_REL_SLICE.stop)

        r_anchor = _rotation_6d_to_matrix(anchor[rot_slice])
        p_anchor = anchor[pos_slice]
        r_future = _rotation_6d_to_matrix(action_abs[:, rot_slice])
        r_rel = _left_multiply_3x3(r_anchor.T, r_future)
        action_rel[:, rot_slice] = _matrix_to_rotation_6d(r_rel)
        action_rel[:, pos_slice] = _right_multiply_points(
            action_abs[:, pos_slice] - p_anchor.reshape(1, 3),
            r_anchor,
        )

        joints = action_abs[:, joints_slice].reshape(action_abs.shape[0], 21, 3)
        action_rel[:, joints_slice] = _right_multiply_points(joints, r_anchor).reshape(action_abs.shape[0], 63)
        if mask is not None and np.all(mask[:, hand] <= 0.5):
            action_rel[:, hand] = 0.0

    if mask is None:
        mask = expand_valid_mask_to_d324(None, action_abs)
    action_rel = (action_rel * mask).astype(np.float32)
    return action_rel, anchor


def action_relative_to_abs(action_rel: np.ndarray, anchor_state: np.ndarray) -> np.ndarray:
    """Recover absolute D324 action from anchor-relative representation."""
    action_rel = expand_action_to_d324(action_rel).astype(np.float32, copy=False)
    anchor = np.asarray(anchor_state, dtype=np.float32)
    if anchor.shape[-1] == HAND_DIM:
        anchor = np.concatenate([anchor, np.zeros_like(anchor)], axis=-1)
    anchor = anchor.reshape(ACTION_DIM).astype(np.float32)
    action_abs = action_rel.copy()

    for offset in HAND_OFFSETS:
        rot_slice = slice(offset + WRIST_ROT_SLICE.start, offset + WRIST_ROT_SLICE.stop)
        pos_slice = slice(offset + WRIST_POS_SLICE.start, offset + WRIST_POS_SLICE.stop)
        joints_slice = slice(offset + JOINTS_REL_SLICE.start, offset + JOINTS_REL_SLICE.stop)

        r_anchor = _rotation_6d_to_matrix(anchor[rot_slice])
        p_anchor = anchor[pos_slice]
        r_rel = _rotation_6d_to_matrix(action_rel[:, rot_slice])
        r_abs = _left_multiply_3x3(r_anchor, r_rel)
        action_abs[:, rot_slice] = _matrix_to_rotation_6d(r_abs)
        action_abs[:, pos_slice] = _right_multiply_points(action_rel[:, pos_slice], r_anchor.T) + p_anchor.reshape(1, 3)

        joints = action_rel[:, joints_slice].reshape(action_rel.shape[0], 21, 3)
        action_abs[:, joints_slice] = _right_multiply_points(joints, r_anchor.T).reshape(action_rel.shape[0], 63)

    return action_abs.astype(np.float32)


def _uses_absolute_d324_stats(stats: Mapping[str, Any] | None) -> bool:
    if stats is None:
        return False
    return (
        str(stats.get("representation", "")) == "absolute_d324"
        or str(stats.get("statistics_version", "")) == "absolute_quantile_v1"
    )


def normalize_action_values(
    action_values: np.ndarray,
    stats: Mapping[str, Any] | None,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    if stats is None:
        out = np.asarray(action_values, dtype=np.float32).copy()
    else:
        q01, q99 = normalizer_quantiles(stats)
        scale = np.maximum(q99 - q01, MIN_SCALE).reshape(1, -1)
        low = q01.reshape(1, -1)
        high = q99.reshape(1, -1)
        clipped = np.clip(np.asarray(action_values, dtype=np.float32), low, high)
        out = (2.0 * (clipped - low) / scale - 1.0).astype(np.float32)
    if valid_mask is not None:
        out = out * expand_valid_mask_to_d324(valid_mask, out)
    return out.astype(np.float32)


def normalize_action_rel(
    action_rel: np.ndarray,
    stats: Mapping[str, Any] | None,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    return normalize_action_values(action_rel, stats, valid_mask)


def unnormalize_action_norm(action_norm: np.ndarray, stats: Mapping[str, Any]) -> np.ndarray:
    q01, q99 = normalizer_quantiles(stats)
    scale = np.maximum(q99 - q01, MIN_SCALE).reshape(1, -1)
    # 训练时物理量会先裁剪到 q01/q99；推理必须保持同一支持集，避免
    # flow/diffusion 的越界输出被线性外推成危险的大幅物理动作。
    bounded = np.clip(np.asarray(action_norm, dtype=np.float32), -1.0, 1.0)
    return ((bounded + 1.0) * 0.5 * scale + q01.reshape(1, -1)).astype(np.float32)


def action_norm_to_absolute(
    action_norm: np.ndarray,
    stats: Mapping[str, Any],
    anchor_state: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Invert normalized action predictions back to absolute D324."""
    action_values = unnormalize_action_norm(action_norm, stats)
    if valid_mask is not None:
        action_values = action_values * expand_valid_mask_to_d324(valid_mask, action_values)
    if _uses_absolute_d324_stats(stats):
        return action_values.astype(np.float32)
    return action_relative_to_abs(action_values, anchor_state)


def normalizer_quantiles(stats: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    action_dim = int(stats.get("action_dim", stats.get("dim", ACTION_DIM)))
    if "action_q01" in stats and "action_q99" in stats:
        return (
            _as_float32_array(stats["action_q01"], shape=(action_dim,)),
            _as_float32_array(stats["action_q99"], shape=(action_dim,)),
        )
    if "q01" in stats and "q99" in stats:
        return (
            _as_float32_array(stats["q01"], shape=(action_dim,)),
            _as_float32_array(stats["q99"], shape=(action_dim,)),
        )
    raise ValueError(
        "Action normalizer stats must contain action_q01/action_q99. "
        f"Received keys: {sorted(stats.keys())}"
    )


def validate_action_normalizer_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    q01, q99 = normalizer_quantiles(stats)
    q01 = q01.astype(np.float32, copy=True)
    q99 = q99.astype(np.float32, copy=True)
    degenerate = (q99 - q01) < MIN_SCALE
    if np.any(degenerate):
        center = 0.5 * (q01[degenerate] + q99[degenerate])
        q01[degenerate] = center - 1.0
        q99[degenerate] = center + 1.0
    clean: dict[str, Any] = {}
    for key, value in stats.items():
        if isinstance(value, (str, bool)) or value is None:
            clean[key] = value
        elif np.isscalar(value):
            clean[key] = value.item() if hasattr(value, "item") else value
        else:
            try:
                clean[key] = np.asarray(value, dtype=np.float32)
            except (TypeError, ValueError):
                clean[key] = value
    clean["action_q01"] = q01
    clean["action_q99"] = q99.astype(np.float32)
    clean.setdefault("statistics_version", "relative_quantile_v1")
    clean.setdefault("normalization", "quantile")
    clean.setdefault("representation", "relative_to_anchor")
    clean.setdefault("action_dim", int(q01.shape[0]))
    clean.setdefault("q_low", DEFAULT_Q_LOW)
    clean.setdefault("q_high", DEFAULT_Q_HIGH)
    clean["statistics_sha256"] = action_normalizer_fingerprint(clean)
    return clean


def require_relative_action_normalizer_stats(
    stats: Mapping[str, Any],
    *,
    stats_path: str | Path | None = None,
) -> Mapping[str, Any]:
    """Validate stats used by v2 Stage-2 relative-to-anchor action decoding."""
    version = str(stats.get("statistics_version", ""))
    representation = str(stats.get("representation", ""))
    if version == "relative_quantile_v1" and representation == "relative_to_anchor":
        return stats
    where = "" if stats_path is None else f" at {stats_path}"
    raise ValueError(
        "v2 Stage-2 expects relative quantile action normalizer stats"
        f"{where}: statistics_version='relative_quantile_v1', "
        "representation='relative_to_anchor'. "
        f"Got statistics_version={version!r}, representation={representation!r}. "
        "Use dataset/action_normalizer_relative_quantile.json or recompute "
        "relative-to-anchor quantile stats for the same training data."
    )


def require_absolute_action_normalizer_stats(
    stats: Mapping[str, Any],
    *,
    stats_path: str | Path | None = None,
) -> Mapping[str, Any]:
    """Validate stats used by absolute-D324 action normalization/decoding."""
    version = str(stats.get("statistics_version", ""))
    representation = str(stats.get("representation", ""))
    if version == "absolute_quantile_v1" and representation == "absolute_d324":
        return stats
    where = "" if stats_path is None else f" at {stats_path}"
    raise ValueError(
        "v2 Stage-2 expects absolute D324 quantile action normalizer stats"
        f"{where}: statistics_version='absolute_quantile_v1', "
        "representation='absolute_d324'. "
        f"Got statistics_version={version!r}, representation={representation!r}. "
        "Use dataset/action_normalizer_absolute_quantile.json or recompute "
        "absolute-D324 quantile stats for the same training data."
    )


def require_camera_delta_action_normalizer_stats(
    stats: Mapping[str, Any],
    *,
    stats_path: str | Path | None = None,
) -> Mapping[str, Any]:
    """Validate stats for actor-current-camera D324 delta actions."""
    version = str(stats.get("statistics_version", ""))
    representation = str(stats.get("representation", ""))
    reference_frame = str(stats.get("reference_frame", ""))
    if (
        version == "camera_delta_quantile_v1"
        and representation == "camera_delta_d324_v1"
        and reference_frame == "actor_current_frame"
    ):
        return stats
    where = "" if stats_path is None else f" at {stats_path}"
    raise ValueError(
        "camera-delta Stage-2 expects dedicated quantile stats"
        f"{where}: statistics_version='camera_delta_quantile_v1', "
        "representation='camera_delta_d324_v1', "
        "reference_frame='actor_current_frame'. "
        f"Got version={version!r}, representation={representation!r}, "
        f"reference_frame={reference_frame!r}."
    )


def require_action_normalizer_stats(
    stats: Mapping[str, Any],
    *,
    representation: Any = "absolute_d324",
    stats_path: str | Path | None = None,
) -> Mapping[str, Any]:
    resolved = resolve_action_normalizer_representation(representation)
    if resolved == "absolute_d324":
        return require_absolute_action_normalizer_stats(stats, stats_path=stats_path)
    if resolved == "relative_to_anchor":
        return require_relative_action_normalizer_stats(stats, stats_path=stats_path)
    if resolved == "camera_delta_d324_v1":
        return require_camera_delta_action_normalizer_stats(stats, stats_path=stats_path)
    if resolved == "dexjoco_native44":
        version = str(stats.get("statistics_version", ""))
        representation_name = str(stats.get("representation", ""))
        if (
            version == "dexjoco_native_quantile_v1"
            and representation_name in {"dexjoco_native", "dexjoco_native44"}
            and int(stats.get("action_dim", stats.get("dim", 0))) == 44
        ):
            return stats
        raise ValueError(
            "native Stage-1 expects a 44-D DexJoCo native quantile normalizer; "
            f"got version={version!r}, representation={representation_name!r}, "
            f"dim={stats.get('action_dim', stats.get('dim'))!r}"
        )
    raise AssertionError(f"Unhandled action normalizer representation: {resolved}")


def load_action_normalizer_stats(path: str | Path) -> dict[str, Any]:
    stats_path = Path(path).expanduser()
    if not stats_path.exists():
        raise FileNotFoundError(f"Action normalizer stats file does not exist: {stats_path}")
    with stats_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    stats = validate_action_normalizer_stats(raw)
    stats["statistics_path"] = str(stats_path)
    stats["statistics_sha256"] = action_normalizer_fingerprint(stats)
    return stats


def stats_to_jsonable(stats: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in stats.items():
        if isinstance(value, np.ndarray):
            out[key] = value.tolist()
        elif np.isscalar(value):
            out[key] = value.item() if hasattr(value, "item") else value
        else:
            out[key] = value
    return out


def save_action_normalizer_stats(stats: Mapping[str, Any], path: str | Path) -> Path:
    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(stats_to_jsonable(validate_action_normalizer_stats(stats)), f, indent=2)
    return out_path


def fit_quantile_action_normalizer(
    raw_blocks: Iterable[tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    q_low: float = DEFAULT_Q_LOW,
    q_high: float = DEFAULT_Q_HIGH,
    max_samples: int = 200_000,
    seed: int = 0,
    source: str = "auto_fit",
) -> dict[str, Any]:
    """Fit per-dimension q_low/q_high stats after converting raw D324 to relative."""
    max_samples = max(1, int(max_samples))
    rng = np.random.default_rng(seed)
    samples = np.zeros((max_samples, ACTION_DIM), dtype=np.float32)
    masks = np.zeros((max_samples, ACTION_DIM), dtype=np.float32)
    seen = 0
    kept = 0

    for block in raw_blocks:
        if len(block) == 2:
            action_abs, valid_mask = block
            anchor_state = None
        elif len(block) == 3:
            action_abs, valid_mask, anchor_state = block
        else:
            raise ValueError(f"Expected raw block tuple of length 2 or 3, got {len(block)}")
        action_abs = expand_action_to_d324(action_abs)
        valid_mask = expand_valid_mask_to_d324(valid_mask, action_abs)
        if action_abs.shape[0] == 0:
            continue
        anchor = action_abs[0] if anchor_state is None else anchor_state
        action_rel, _ = action_abs_to_relative(action_abs, anchor, valid_mask)
        frame_valid = np.any(valid_mask > 0.5, axis=1)
        for row, mask in zip(action_rel[frame_valid], valid_mask[frame_valid]):
            seen += 1
            if kept < max_samples:
                slot = kept
                kept += 1
            else:
                slot = int(rng.integers(0, seen))
                if slot >= max_samples:
                    continue
            samples[slot] = row
            masks[slot] = mask

    if kept == 0:
        raise ValueError("Cannot fit action normalizer: no valid action frames were found.")

    samples = samples[:kept]
    masks = masks[:kept]
    q01 = np.zeros(ACTION_DIM, dtype=np.float32)
    q99 = np.ones(ACTION_DIM, dtype=np.float32)
    valid_counts = np.zeros(ACTION_DIM, dtype=np.int64)
    for dim in range(ACTION_DIM):
        values = samples[masks[:, dim] > 0.5, dim]
        valid_counts[dim] = int(values.size)
        if values.size == 0:
            q01[dim] = -1.0
            q99[dim] = 1.0
            continue
        q01[dim] = float(np.quantile(values, q_low))
        q99[dim] = float(np.quantile(values, q_high))
        if q99[dim] - q01[dim] < MIN_SCALE:
            center = 0.5 * (q01[dim] + q99[dim])
            q01[dim] = center - 1.0
            q99[dim] = center + 1.0

    return validate_action_normalizer_stats(
        {
            "statistics_version": "relative_quantile_v1",
            "normalization": "quantile",
            "representation": "relative_to_anchor",
            "action_dim": ACTION_DIM,
            "q_low": float(q_low),
            "q_high": float(q_high),
            "action_q01": q01,
            "action_q99": q99,
            "num_seen_frames": int(seen),
            "num_sampled_frames": int(kept),
            "valid_counts": valid_counts.astype(np.int64).tolist(),
            "source": source,
            "anchor_policy_stage1": "first_frame",
            "anchor_policy_stage2": "actor_current_frame",
        }
    )


def fit_absolute_quantile_action_normalizer(
    raw_blocks: Iterable[tuple[np.ndarray, np.ndarray]],
    *,
    q_low: float = DEFAULT_Q_LOW,
    q_high: float = DEFAULT_Q_HIGH,
    max_samples: int = 200_000,
    seed: int = 0,
    source: str = "auto_fit_absolute",
) -> dict[str, Any]:
    """Fit per-dimension q_low/q_high stats directly on absolute D324 packets."""
    max_samples = max(1, int(max_samples))
    rng = np.random.default_rng(seed)
    samples = np.zeros((max_samples, ACTION_DIM), dtype=np.float32)
    masks = np.zeros((max_samples, ACTION_DIM), dtype=np.float32)
    seen = 0
    kept = 0

    for action_abs, valid_mask in raw_blocks:
        action_abs = expand_action_to_d324(action_abs)
        valid_mask = expand_valid_mask_to_d324(valid_mask, action_abs)
        if action_abs.shape[0] == 0:
            continue
        frame_valid = np.any(valid_mask > 0.5, axis=1)
        for row, mask in zip(action_abs[frame_valid], valid_mask[frame_valid]):
            seen += 1
            if kept < max_samples:
                slot = kept
                kept += 1
            else:
                slot = int(rng.integers(0, seen))
                if slot >= max_samples:
                    continue
            samples[slot] = row
            masks[slot] = mask

    if kept == 0:
        raise ValueError("Cannot fit absolute action normalizer: no valid action frames were found.")

    samples = samples[:kept]
    masks = masks[:kept]
    q01 = np.zeros(ACTION_DIM, dtype=np.float32)
    q99 = np.ones(ACTION_DIM, dtype=np.float32)
    valid_counts = np.zeros(ACTION_DIM, dtype=np.int64)
    for dim in range(ACTION_DIM):
        values = samples[masks[:, dim] > 0.5, dim]
        valid_counts[dim] = int(values.size)
        if values.size == 0:
            q01[dim] = -1.0
            q99[dim] = 1.0
            continue
        q01[dim] = float(np.quantile(values, q_low))
        q99[dim] = float(np.quantile(values, q_high))
        if q99[dim] - q01[dim] < MIN_SCALE:
            center = 0.5 * (q01[dim] + q99[dim])
            q01[dim] = center - 1.0
            q99[dim] = center + 1.0

    return validate_action_normalizer_stats(
        {
            "statistics_version": "absolute_quantile_v1",
            "normalization": "quantile",
            "representation": "absolute_d324",
            "action_dim": ACTION_DIM,
            "q_low": float(q_low),
            "q_high": float(q_high),
            "action_q01": q01,
            "action_q99": q99,
            "num_seen_frames": int(seen),
            "num_sampled_frames": int(kept),
            "valid_counts": valid_counts.astype(np.int64).tolist(),
            "source": source,
        }
    )


def make_processed_action_sample(
    action_abs: np.ndarray,
    valid_mask: np.ndarray,
    stats: Mapping[str, Any] | None,
    *,
    anchor_state: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    action_abs = expand_action_to_d324(action_abs).astype(np.float32, copy=False)
    valid_mask = expand_valid_mask_to_d324(valid_mask, action_abs)
    action_rel, anchor = action_abs_to_relative(action_abs, anchor_state, valid_mask)
    action_target = action_abs if _uses_absolute_d324_stats(stats) else action_rel
    action_norm = normalize_action_values(action_target, stats, valid_mask)
    return {
        "raw_action_abs": action_abs.astype(np.float32),
        "anchor_state": anchor.astype(np.float32),
        "action_rel": action_rel.astype(np.float32),
        "action_norm": action_norm.astype(np.float32),
        "valid_mask": valid_mask.astype(np.float32),
    }
