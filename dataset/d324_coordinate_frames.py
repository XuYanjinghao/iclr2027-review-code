"""Rigid coordinate-frame transforms for absolute D324 packets.

The D324 layout stores local finger rotations, an absolute wrist rotation and
position, and wrist-relative keypoints.  Changing the external reference frame
therefore leaves finger rotations untouched, applies the full SE(3) transform
to the wrist pose, and applies only the frame rotation to relative keypoints.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import numpy as np

from .action_preprocessing import (
    ACTION_DIM,
    HAND_OFFSETS,
    JOINTS_REL_SLICE,
    WRIST_POS_SLICE,
    WRIST_ROT_SLICE,
    _matrix_to_rotation_6d,
    _rotation_6d_to_matrix,
)

FIRST_PERSON_CAMERA_OPENCV = "first_person_camera_opencv"
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEXJOCO_XML_ROOT = (
    _PROJECT_ROOT
    / "dex_runtime"
    / "third_party"
    / "dexjoco_sim"
    / "dexjoco"
    / "sim"
    / "envs"
    / "xmls"
)
_DEXJOCO_TASK_FIRST_PERSON_CAMERA = {
    "click_mouse": ("arena_arm_hand_monitor_mouse.xml", "right"),
    "hammer_nail": ("arena_arm_hand_hammer_nail.xml", "front"),
    "water_plant": ("arena_arm_hand_plant.xml", "front"),
    "pick_bucket": ("arena_arm_hand_bucket_pick.xml", "front"),
    "fold_glasses": ("arena_arm_hand_glass_v2.xml", "front"),
    "pinch_tongs": ("arena_arm_hand_table_tongs.xml", "front"),
    "bimanual_hanoi": ("arena_arm_hand_bimanual_hanoi.xml", "back"),
    "bimanual_assembly": ("arena_arm_hand_bimanual_assembly.xml", "back"),
    "bimanual_microwave_cook": ("arena_arm_hand_microwave_cook.xml", "back"),
    "bimanual_photograph": ("arena_arm_hand_bimanual_photograph.xml", "back"),
    "bimanual_unlock_ipad": ("arena_arm_hand_ipad.xml", "back"),
}


def mujoco_camera_world_to_opencv(
    camera_position_world: np.ndarray,
    world_from_mujoco_camera_rotation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``R_camera_from_world, t_camera_from_world`` for OpenCV axes.

    MuJoCo cameras use +X right, +Y up, -Z forward.  The returned frame uses
    the OpenCV convention +X right, +Y down, +Z forward.
    """
    position = np.asarray(camera_position_world, dtype=np.float32).reshape(3)
    world_from_camera = np.asarray(
        world_from_mujoco_camera_rotation, dtype=np.float32
    ).reshape(3, 3)
    cv_from_mujoco = np.diag(np.asarray([1.0, -1.0, -1.0], dtype=np.float32))
    camera_from_world = cv_from_mujoco @ world_from_camera.T
    translation = -camera_from_world @ position
    return camera_from_world.astype(np.float32), translation.astype(np.float32)

@lru_cache(maxsize=None)
def dexjoco_task_world_to_first_person_opencv(
    task: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover a standard/randobj task's fixed first-person camera transform."""
    try:
        xml_name, camera_name = _DEXJOCO_TASK_FIRST_PERSON_CAMERA[str(task)]
    except KeyError as exc:
        raise KeyError(f"No fixed DexJoCo first-person camera for task {task!r}") from exc
    import mujoco

    xml_path = _DEXJOCO_XML_ROOT / xml_name
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if camera_id < 0:
        raise KeyError(f"camera {camera_name!r} not found in {xml_path}")
    position = np.asarray(data.cam_xpos[camera_id], dtype=np.float32).copy()
    world_from_camera = np.asarray(
        data.cam_xmat[camera_id], dtype=np.float32
    ).reshape(3, 3).copy()
    return mujoco_camera_world_to_opencv(position, world_from_camera)


def invert_rigid_transform(
    rotation_target_from_source: np.ndarray,
    translation_target_from_source: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert ``p_target = R @ p_source + t`` using the rigid rotation transpose."""
    rotation = np.asarray(rotation_target_from_source, dtype=np.float32).reshape(3, 3)
    translation = np.asarray(translation_target_from_source, dtype=np.float32).reshape(3)
    inverse_rotation = rotation.T.copy()
    inverse_translation = -inverse_rotation @ translation
    return inverse_rotation, inverse_translation.astype(np.float32)


def transform_absolute_d324(
    packets: np.ndarray,
    rotation_target_from_source: np.ndarray,
    translation_target_from_source: np.ndarray,
) -> np.ndarray:
    """Transform absolute D324 packets between rigid Cartesian frames.

    ``rotation_target_from_source`` and ``translation_target_from_source``
    follow ``p_target = R_target_from_source @ p_source + t``.
    """
    source = np.asarray(packets, dtype=np.float32)
    squeeze = source.ndim == 1
    if squeeze:
        source = source[None]
    if source.ndim != 2 or source.shape[1] != ACTION_DIM:
        raise ValueError(f"Expected D324 packets [T,324], got {source.shape}")
    rotation = np.asarray(rotation_target_from_source, dtype=np.float32).reshape(3, 3)
    translation = np.asarray(translation_target_from_source, dtype=np.float32).reshape(3)
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
        raise ValueError("Coordinate transform rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4):
        raise ValueError("Coordinate transform rotation must be right-handed")

    output = source.copy()
    for offset in HAND_OFFSETS:
        wrist_rotation = slice(
            offset + WRIST_ROT_SLICE.start, offset + WRIST_ROT_SLICE.stop
        )
        wrist_position = slice(
            offset + WRIST_POS_SLICE.start, offset + WRIST_POS_SLICE.stop
        )
        joints_relative = slice(
            offset + JOINTS_REL_SLICE.start, offset + JOINTS_REL_SLICE.stop
        )

        source_wrist_rotation = _rotation_6d_to_matrix(source[:, wrist_rotation])
        target_wrist_rotation = np.einsum(
            "ij,njk->nik", rotation, source_wrist_rotation
        )
        output[:, wrist_rotation] = _matrix_to_rotation_6d(target_wrist_rotation)

        output[:, wrist_position] = np.einsum(
            "ij,nj->ni", rotation, source[:, wrist_position]
        ) + translation

        source_joints = source[:, joints_relative].reshape(-1, 21, 3)
        target_joints = np.einsum("ij,nkj->nki", rotation, source_joints)
        output[:, joints_relative] = target_joints.reshape(-1, 63)

    return output[0] if squeeze else output

