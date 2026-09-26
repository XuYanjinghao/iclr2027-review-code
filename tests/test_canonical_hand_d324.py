from __future__ import annotations

import numpy as np

from dataset.converter.canonical_hand_d324 import (
    CanonicalSkeleton,
    decode_hand_fk,
    encode_hand_d162,
    fit_canonical_skeleton,
    rotation_6d_to_matrix,
    rotation_matrix_to_6d,
    temporal_smooth_joints,
)


def _synthetic_hand(frames: int = 24) -> tuple[np.ndarray, CanonicalSkeleton]:
    mcp_offsets = np.asarray(
        [
            [-0.030, 0.025, 0.000],
            [-0.028, 0.075, 0.000],
            [-0.010, 0.082, 0.000],
            [0.010, 0.078, 0.000],
            [0.028, 0.067, 0.000],
        ],
        dtype=np.float32,
    )
    lengths = np.asarray(
        [
            [0.030, 0.024, 0.020],
            [0.038, 0.025, 0.020],
            [0.041, 0.028, 0.022],
            [0.038, 0.026, 0.021],
            [0.032, 0.021, 0.018],
        ],
        dtype=np.float32,
    )
    skeleton = CanonicalSkeleton(mcp_offsets=mcp_offsets, phalanx_lengths=lengths)
    d162 = np.zeros((frames, 162), dtype=np.float32)
    identity_6d = np.asarray([1, 0, 0, 0, 1, 0], dtype=np.float32)
    d162[:, :90] = np.tile(identity_6d, (frames, 15))
    d162[:, 90:96] = identity_6d
    d162[:, 96:99] = np.asarray([0.0, 0.0, 0.6], dtype=np.float32)
    joints, _ = decode_hand_fk(d162, skeleton)
    return joints, skeleton


def test_rotation_6d_roundtrip() -> None:
    rng = np.random.default_rng(7)
    matrices = []
    for _ in range(32):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, -1] *= -1
        matrices.append(q)
    matrices = np.asarray(matrices, dtype=np.float32)
    recovered = rotation_6d_to_matrix(rotation_matrix_to_6d(matrices))
    np.testing.assert_allclose(recovered, matrices, atol=1e-5)


def test_encode_decode_fixed_skeleton() -> None:
    joints, _ = _synthetic_hand()
    skeleton = fit_canonical_skeleton(joints)
    d162, valid = encode_hand_d162(joints)
    reconstructed, decoded_valid = decode_hand_fk(d162, skeleton)
    assert np.all(valid)
    assert np.all(decoded_valid)
    np.testing.assert_allclose(reconstructed, joints, atol=1e-5)


def test_temporal_smoothing_does_not_bridge_invalid_gap() -> None:
    joints, _ = _synthetic_hand(frames=12)
    joints[:5, :, 0] += np.asarray([0.0, 0.01, -0.01, 0.008, 0.0])[:, None]
    joints[7:, :, 0] += np.asarray([0.0, -0.01, 0.01, -0.008, 0.0])[:, None]
    valid = np.ones(12, dtype=bool)
    valid[5:7] = False
    original_gap = joints[5:7].copy()
    smoothed = temporal_smooth_joints(joints, valid)
    np.testing.assert_array_equal(smoothed[5:7], original_gap)
    assert np.all(np.isfinite(smoothed))
