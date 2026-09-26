from __future__ import annotations

import numpy as np

from scripts.convert_egoverse_semantic_actions import _slice_converted_episode


def test_slice_rebuilds_next_state_at_semantic_boundary() -> None:
    state = np.arange(5 * 324, dtype=np.float32).reshape(5, 324)
    mask = np.ones_like(state)
    converted = {
        "num_frames": 5,
        "observation.state": state,
        "observation.state_valid_mask": mask,
        "camera_pose_world": np.zeros((5, 4, 4), dtype=np.float32),
        "wrist_pose_world": np.zeros((5, 2, 4, 4), dtype=np.float32),
        "hand_joints_world": np.zeros((5, 126), dtype=np.float32),
        "hand_joint_confidence": np.ones((5, 42), dtype=np.float32),
        "canonical_fk_rmse": np.zeros((5, 2), dtype=np.float32),
        "quality_flags": np.zeros(5, dtype=np.int32),
        "episode_metadata": {"split": "train"},
    }
    segment = {
        "segment_id": "source__s000",
        "source_id": "source",
        "source_segment_index": 0,
        "task_id": "task",
        "start_frame": 1,
        "end_frame": 4,
        "source_num_frames": 5,
        "source_fps": 30.0,
        "video_file": "/parent.mp4",
    }

    sliced = _slice_converted_episode(converted, segment)

    np.testing.assert_array_equal(sliced["observation.state"], state[1:4])
    np.testing.assert_array_equal(sliced["action"][0], state[2])
    np.testing.assert_array_equal(sliced["action"][1], state[3])
    np.testing.assert_array_equal(sliced["action"][2], state[3])
    assert np.all(sliced["action_valid_mask"][-1] == 0)
    assert sliced["action_target_frame_index"].tolist() == [1, 2, 2]
    assert sliced["episode_metadata"]["source_start_frame"] == 1
