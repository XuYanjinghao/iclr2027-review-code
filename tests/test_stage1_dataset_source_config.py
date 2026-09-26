import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dataset.lerobot_dataset import LeRobotDataset
from train.train import PROJECT_ROOT, _resolve_paths


def test_stage1_path_resolution_preserves_source_controls() -> None:
    resolved = _resolve_paths(
        [
            {
                "name": "EgoDex",
                "path": "egodex_root",
                "task_filter": ["fry_bread"],
                "required_data_schema": "d324_state_action_camera_v4",
                "max_train_episodes_per_task": 4,
                "max_val_episodes_per_task": 1,
                "episode_limit_mode": "shortest",
            }
        ]
    )

    assert resolved[0]["path"] == str((PROJECT_ROOT / "egodex_root").resolve())
    assert resolved[0]["task_filter"] == ["fry_bread"]
    assert resolved[0]["required_data_schema"] == "d324_state_action_camera_v4"
    assert resolved[0]["max_train_episodes_per_task"] == 4
    assert resolved[0]["max_val_episodes_per_task"] == 1
    assert resolved[0]["episode_limit_mode"] == "shortest"


def test_episode_limit_shortest_is_deterministic() -> None:
    dataset = LeRobotDataset.__new__(LeRobotDataset)
    dataset.max_episodes = 2
    dataset.episode_limit_mode = "shortest"
    dataset.episode_limit_seed = 42
    dataset.verbose = False
    episodes = [
        {"episode_index": 3, "num_frames": 30},
        {"episode_index": 1, "num_frames": 10},
        {"episode_index": 2, "num_frames": 10},
        {"episode_index": 0, "num_frames": 20},
    ]

    selected = dataset._limit_episodes(episodes)

    assert [episode["episode_index"] for episode in selected] == [1, 2]


def test_episode_limit_random_is_reproducible() -> None:
    dataset = LeRobotDataset.__new__(LeRobotDataset)
    dataset.max_episodes = 3
    dataset.episode_limit_mode = "random"
    dataset.episode_limit_seed = 7
    dataset.verbose = False
    episodes = [{"episode_index": index, "num_frames": 10} for index in range(10)]

    first = dataset._limit_episodes(episodes)
    second = dataset._limit_episodes(episodes)

    assert first == second


def test_declared_mixed_normalizer_is_accepted_per_source() -> None:
    dataset = LeRobotDataset.__new__(LeRobotDataset)
    dataset.dataset_path = Path("/tmp/canonical_source")
    dataset.stage = "stage1"
    dataset.required_data_schema = "d324_state_action_camera_v4"
    dataset.state_preprocess_stats = None
    dataset.preprocess_stats = {
        "semantic_field": "action",
        "data_schema": "mixed",
        "source_representation": "mixed",
        "source_data_schemas": [
            "d324_state_action_camera_v4",
            "d324_state_action_v2",
        ],
        "source_representations": [
            "canonical_hand_d324_v1",
            "unspecified",
        ],
    }

    dataset._require_normalizer_semantics()
