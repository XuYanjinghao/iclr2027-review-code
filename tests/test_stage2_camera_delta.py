import numpy as np
import torch
from pathlib import Path

from dataset.action_preprocessing import HAND_OFFSETS, WRIST_POS_SLICE
from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset
from train.common.config import validate_experiment_config
from train.common.config_loader import load_config


def test_stage2_actor_window_derives_camera_delta_and_keeps_absolute():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.pred_horizon = 2
    dataset.load_target_visual = False
    dataset.target_visual_frames = 1
    dataset.action_normalizer_representation = "camera_delta_d324_v1"
    dataset.actor_visual_precompute = "cached_vjepa"
    dataset._episode_cache = {}
    dataset._history_frame_indices = lambda start: ([start], [True])
    dataset._select_vision_window = (
        lambda features, indices, validity, **_: (
            features[indices],
            torch.as_tensor(validity, dtype=torch.bool),
        )
    )

    length = 5
    states = torch.zeros(length, 324)
    actions = torch.zeros(length, 324)
    for offset in HAND_OFFSETS:
        pos = slice(offset + WRIST_POS_SLICE.start, offset + WRIST_POS_SLICE.stop)
        states[:, pos] = torch.arange(length, dtype=torch.float32)[:, None] * 0.1
        actions[:, pos] = torch.arange(1, length + 1, dtype=torch.float32)[:, None] * 0.1
    poses = torch.eye(4).repeat(length, 1, 1)
    data = {
        "demo_action": actions.clone(),
        "demo_vision_features": torch.zeros(length, 1),
        "raw_action_abs": actions,
        "raw_state_abs": states,
        "valid_mask": torch.ones(length, 324),
        "state_valid_mask": torch.ones(length, 324),
        "target_camera_pose_world": poses,
        "target_camera_pose_valid_mask": torch.ones(length, dtype=torch.bool),
        "camera_pose_world": poses,
        "camera_valid_mask": torch.ones(1, dtype=torch.bool),
    }
    lerobot_ds = type(
        "FakeLeRobotDataset",
        (),
        {
            "__getitem__": lambda self, index: data,
            "preprocess_stats": None,
            "state_preprocess_stats": None,
        },
    )()
    dataset.episodes = [{"lerobot_ds": lerobot_ds, "local_ep_idx": 0}]

    result = dataset._load_actor_episode(0, start_idx=1)

    assert torch.equal(result["action_gt_raw_abs"], actions[1:3])
    assert result["action_gt_camera_delta"].shape == (2, 324)
    for offset in HAND_OFFSETS:
        pos = slice(offset + WRIST_POS_SLICE.start, offset + WRIST_POS_SLICE.stop)
        expected = actions[1:3, pos] - states[1, pos]
        assert torch.allclose(result["action_gt_camera_delta"][:, pos], expected)
    assert torch.all(result["action_gt_valid_mask"] == 1)


def test_egodex_camera_delta_config_keeps_three_normalizer_roles_isolated():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "train" / "v2_stage2_egodex_camera_delta.yaml")
    validate_experiment_config(config)
    data = config["data"]
    assert data["required_data_schema"] == "d324_state_action_camera_v4"
    assert data["action_normalizer"]["representation"] == "camera_delta_d324_v1"
    assert data["statistics_path"] != data["state_statistics_path"]
    assert data["statistics_path"] != data["intent_action_statistics_path"]
    assert data["state_statistics_path"] != data["intent_action_statistics_path"]
    assert data["stage1_latent_cache"]["enabled"] is False
