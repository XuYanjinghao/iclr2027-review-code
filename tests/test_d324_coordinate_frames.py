from __future__ import annotations

import numpy as np

from dataset.action_preprocessing import (
    HAND_OFFSETS,
    JOINTS_REL_SLICE,
    WRIST_POS_SLICE,
    WRIST_ROT_SLICE,
    _matrix_to_rotation_6d,
    _rotation_6d_to_matrix,
)
from dataset.d324_coordinate_frames import (
    dexjoco_task_world_to_first_person_opencv,
    invert_rigid_transform,
    mujoco_camera_world_to_opencv,
    transform_absolute_d324,
)


def _rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def test_absolute_d324_rigid_transform_round_trip() -> None:
    rng = np.random.default_rng(7)
    packets = rng.normal(size=(5, 324)).astype(np.float32)
    for offset in HAND_OFFSETS:
        wrist_rotation = slice(
            offset + WRIST_ROT_SLICE.start, offset + WRIST_ROT_SLICE.stop
        )
        packets[:, wrist_rotation] = _matrix_to_rotation_6d(
            np.stack([_rotation_z(float(value)) for value in np.linspace(-1, 1, 5)])
        )
    rotation = _rotation_z(0.63)
    translation = np.asarray([0.3, -0.2, 1.1], dtype=np.float32)
    transformed = transform_absolute_d324(packets, rotation, translation)
    recovered = transform_absolute_d324(
        transformed, rotation.T, -rotation.T @ translation
    )

    for offset in HAND_OFFSETS:
        wrist_rotation = slice(
            offset + WRIST_ROT_SLICE.start, offset + WRIST_ROT_SLICE.stop
        )
        np.testing.assert_allclose(
            _rotation_6d_to_matrix(recovered[:, wrist_rotation]),
            _rotation_6d_to_matrix(packets[:, wrist_rotation]),
            atol=1e-5,
        )
        for component in (WRIST_POS_SLICE, JOINTS_REL_SLICE):
            section = slice(offset + component.start, offset + component.stop)
            np.testing.assert_allclose(recovered[:, section], packets[:, section], atol=1e-5)
    # Finger-local rotations and all other non-geometric fields stay bytewise unchanged.
    np.testing.assert_array_equal(recovered[:, :90], packets[:, :90])


def test_mujoco_to_opencv_camera_axes() -> None:
    position = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
    rotation, translation = mujoco_camera_world_to_opencv(position, np.eye(3))
    points_world = np.asarray(
        [[2.0, 2.0, 3.0], [1.0, 3.0, 3.0], [1.0, 2.0, 2.0]], dtype=np.float32
    )
    points_camera = np.einsum("ij,nj->ni", rotation, points_world) + translation
    np.testing.assert_allclose(
        points_camera,
        np.asarray([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
        atol=1e-6,
    )


def test_all_dexjoco_fixed_first_person_transforms_round_trip() -> None:
    tasks = (
        "click_mouse",
        "hammer_nail",
        "water_plant",
        "pick_bucket",
        "fold_glasses",
        "pinch_tongs",
        "bimanual_hanoi",
        "bimanual_assembly",
        "bimanual_microwave_cook",
        "bimanual_photograph",
        "bimanual_unlock_ipad",
    )
    rng = np.random.default_rng(19)
    packets = rng.normal(size=(3, 324)).astype(np.float32)
    for offset in HAND_OFFSETS:
        wrist_rotation = slice(
            offset + WRIST_ROT_SLICE.start, offset + WRIST_ROT_SLICE.stop
        )
        packets[:, wrist_rotation] = _matrix_to_rotation_6d(
            np.stack([_rotation_z(float(value)) for value in (0.1, -0.3, 0.8)])
        )
    for task in tasks:
        rotation, translation = dexjoco_task_world_to_first_person_opencv(task)
        inverse_rotation, inverse_translation = invert_rigid_transform(
            rotation, translation
        )
        camera = transform_absolute_d324(packets, rotation, translation)
        recovered = transform_absolute_d324(
            camera, inverse_rotation, inverse_translation
        )
        np.testing.assert_allclose(recovered, packets, atol=2e-5)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-5)
