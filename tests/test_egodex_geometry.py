import numpy as np

from dataset.converter.egodex_geometry import (
    QUALITY_CANONICAL_FK,
    QUALITY_CAMERA_NONRIGID,
    QUALITY_MANO_FIT,
    QUALITY_ROTATION_JUMP,
    compute_canonical_quality_flags,
    compute_quality_flags,
    deterministic_session_split,
    image_resize_crop_parameters,
    project_points,
    transform_intrinsics,
)


def test_landscape_resize_crop_intrinsics_preserves_projection():
    params = image_resize_crop_parameters(1920, 1080, 384)
    assert params["resized_height"] == 384
    assert params["target_width"] == params["target_height"] == 384
    intrinsic = np.asarray([[900, 0, 960], [0, 900, 540], [0, 0, 1]], dtype=np.float32)
    points = np.asarray([[0.1, -0.2, 1.2], [-0.3, 0.4, 2.0]], dtype=np.float32)
    original = project_points(intrinsic, points)
    expected = np.stack(
        [
            original[:, 0] * params["scale_x"] - params["crop_left"],
            original[:, 1] * params["scale_y"] - params["crop_top"],
        ],
        axis=-1,
    )
    actual = project_points(transform_intrinsics(intrinsic, params), points)
    assert np.max(np.abs(actual - expected)) < 0.5


def test_portrait_resize_crop_is_square():
    params = image_resize_crop_parameters(1080, 1920, 384)
    assert params["resized_width"] == 384
    assert params["crop_left"] == 0
    assert params["resized_height"] >= 384
    intrinsic = np.asarray([[700, 0, 540], [0, 700, 960], [0, 0, 1]], dtype=np.float32)
    points = np.asarray([[0.1, -0.1, 1.0], [-0.2, 0.3, 1.5]], dtype=np.float32)
    original = project_points(intrinsic, points)
    expected = np.stack(
        [
            original[:, 0] * params["scale_x"] - params["crop_left"],
            original[:, 1] * params["scale_y"] - params["crop_top"],
        ],
        axis=-1,
    )
    actual = project_points(transform_intrinsics(intrinsic, params), points)
    assert np.max(np.abs(actual - expected)) < 0.5


def test_session_split_is_deterministic():
    first = deterministic_session_split("2025-04-07_12-27-01.mov", seed=42)
    second = deterministic_session_split("2025-04-07_12-27-01.mov", seed=42)
    assert first == second
    assert first in {"train", "val"}


def test_quality_flags_are_non_destructive_bitmask():
    cameras = np.repeat(np.eye(4, dtype=np.float32)[None], 4, axis=0)
    wrists = np.repeat(np.eye(4, dtype=np.float32)[None, None], 8, axis=0).reshape(4, 2, 4, 4)
    timestamps = np.arange(4, dtype=np.float32) / 30
    rmse = np.zeros((4, 2), dtype=np.float32)
    cameras[1, 0, 0] = 2.0
    rmse[2, 0] = 0.04
    flags = compute_quality_flags(cameras, wrists, timestamps, rmse)
    assert flags.dtype == np.int32
    assert flags[1] & QUALITY_CAMERA_NONRIGID
    assert flags[2] & QUALITY_MANO_FIT


def test_canonical_quality_ignores_missing_hand_and_flags_real_outliers():
    cameras = np.repeat(np.eye(4, dtype=np.float32)[None], 3, axis=0)
    wrists = np.repeat(
        np.eye(4, dtype=np.float32)[None, None], 6, axis=0
    ).reshape(3, 2, 4, 4)
    timestamps = np.arange(3, dtype=np.float32) / 30
    rmse = np.asarray([[0.001, np.nan], [0.03, np.nan], [0.002, np.nan]])
    jumps = np.asarray([[0.0, np.nan], [5.0, np.nan], [120.0, np.nan]])
    flags = compute_canonical_quality_flags(
        cameras,
        wrists,
        timestamps,
        rmse,
        jumps,
    )
    assert flags[0] == 0
    assert flags[1] & QUALITY_CANONICAL_FK
    assert flags[2] & QUALITY_ROTATION_JUMP
