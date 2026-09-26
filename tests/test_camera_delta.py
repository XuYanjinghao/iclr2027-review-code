import numpy as np
import pytest

from dataset.action_preprocessing import (
    HAND_OFFSETS,
    JOINTS_REL_SLICE,
    WRIST_POS_SLICE,
    WRIST_ROT_SLICE,
    _matrix_to_rotation_6d,
    require_action_normalizer_stats,
)
from dataset.camera_delta import (
    camera_delta_d324_from_absolute,
    camera_delta_d324_to_absolute,
    fit_camera_delta_quantile_action_normalizer,
)


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    matrix = rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(matrix)
    if np.linalg.det(q) < 0:
        q[:, -1] *= -1
    return q.astype(np.float32)


def _pose(rng: np.random.Generator) -> np.ndarray:
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = _random_rotation(rng)
    out[:3, 3] = rng.normal(scale=0.3, size=3)
    return out


def test_camera_delta_round_trip_random_se3():
    rng = np.random.default_rng(9)
    length = 12
    anchor = rng.normal(scale=0.1, size=324).astype(np.float32)
    actions = rng.normal(scale=0.1, size=(length, 324)).astype(np.float32)
    for offset in HAND_OFFSETS:
        rot = slice(offset + WRIST_ROT_SLICE.start, offset + WRIST_ROT_SLICE.stop)
        anchor[rot] = _matrix_to_rotation_6d(_random_rotation(rng))
        actions[:, rot] = np.stack(
            [_matrix_to_rotation_6d(_random_rotation(rng)) for _ in range(length)]
        )
    anchor_camera = _pose(rng)
    target_cameras = np.stack([_pose(rng) for _ in range(length)])
    valid = np.ones_like(actions)

    delta, delta_mask = camera_delta_d324_from_absolute(
        actions, anchor, anchor_camera, target_cameras, valid
    )
    recovered = camera_delta_d324_to_absolute(
        delta, anchor, anchor_camera, target_cameras
    )

    assert np.all(delta_mask == 1)
    for offset in HAND_OFFSETS:
        pos = slice(offset + WRIST_POS_SLICE.start, offset + WRIST_POS_SLICE.stop)
        joints = slice(offset + JOINTS_REL_SLICE.start, offset + JOINTS_REL_SLICE.stop)
        assert np.max(np.abs(recovered[:, pos] - actions[:, pos])) < 1e-5
        assert np.max(np.abs(recovered[:, joints] - actions[:, joints])) < 1e-5
        r0 = slice(offset + WRIST_ROT_SLICE.start, offset + WRIST_ROT_SLICE.stop)
        # 6D values are canonicalized by the round-trip; compare represented matrices.
        from dataset.action_preprocessing import _rotation_6d_to_matrix

        recovered_rotation = _rotation_6d_to_matrix(recovered[:, r0])
        expected_rotation = _rotation_6d_to_matrix(actions[:, r0])
        assert np.max(np.abs(recovered_rotation - expected_rotation)) < 1e-5
        relative = np.einsum(
            "nij,njk->nik",
            np.transpose(recovered_rotation, (0, 2, 1)),
            expected_rotation,
        )
        cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
        assert np.max(np.arccos(cosine)) < 1e-4


def test_camera_delta_masks_invalid_anchor_camera():
    actions = np.zeros((2, 324), dtype=np.float32)
    anchor = np.zeros(324, dtype=np.float32)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0)
    bad_anchor = np.eye(4, dtype=np.float32)
    bad_anchor[0, 0] = 2.0
    _, mask = camera_delta_d324_from_absolute(
        actions,
        anchor,
        bad_anchor,
        poses,
        np.ones_like(actions),
    )
    assert np.all(mask == 0)


def test_camera_delta_normalizer_has_isolated_identity():
    values = np.ones((4, 324), dtype=np.float32)
    mask = np.ones_like(values)
    stats = fit_camera_delta_quantile_action_normalizer(
        [(values, mask)],
        metadata={
            "semantic_field": "action",
            "data_schema": "d324_state_action_camera_v4",
            "prediction_horizon": 50,
        },
    )
    assert stats["representation"] == "camera_delta_d324_v1"
    assert stats["statistics_version"] == "camera_delta_quantile_v1"
    assert stats["reference_frame"] == "actor_current_frame"
    require_action_normalizer_stats(stats, representation="camera_delta_d324_v1")
    with pytest.raises(ValueError):
        require_action_normalizer_stats(stats, representation="absolute_d324")
