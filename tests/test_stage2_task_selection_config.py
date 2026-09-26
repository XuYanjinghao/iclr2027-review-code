import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset
from train.train import PROJECT_ROOT, _resolve_paths


def test_stage2_dataset_sources_keep_group_and_path_task_filters():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)

    entries = dataset._normalize_dataset_sources(
        dataset_paths=[],
        dataset_sources=[
            {
                "name": "DexJoCo",
                "robot_id": "dexhand",
                "task_filter": ["group_task"],
                "dataset_paths": [
                    {
                        "path": "../processed_data/dexjoco_a",
                        "task_filter": ["path_task_a", "path_task_b"],
                    },
                    "../processed_data/dexjoco_b",
                ],
            }
        ],
    )

    assert entries[0]["path"] == "../processed_data/dexjoco_a"
    assert entries[0]["task_filter"] == ["path_task_a", "path_task_b"]
    assert entries[1]["path"] == "../processed_data/dexjoco_b"
    assert entries[1]["task_filter"] == ["group_task"]


def test_train_path_resolution_preserves_per_path_task_filter():
    resolved = _resolve_paths(
        [
            {
                "path": "relative_dataset_root",
                "task_filter": ["task_a"],
            },
            "legacy_dataset_root",
        ]
    )

    assert resolved[0]["path"] == str((PROJECT_ROOT / "relative_dataset_root").resolve())
    assert resolved[0]["task_filter"] == ["task_a"]
    assert resolved[1] == str((PROJECT_ROOT / "legacy_dataset_root").resolve())
