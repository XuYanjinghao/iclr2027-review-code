import json

from dataset.lerobot_dataset import LeRobotDataset
from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset


def test_source_kind_aliases_are_normalized() -> None:
    assert LeRobotDataset._normalize_source_kind_filter(["randobj"]) == {"standard"}
    assert LeRobotDataset._normalize_source_kind_filter(["rand_full"]) == {"rand_full"}
    assert LeRobotDataset._normalize_source_kind_filter(["standard", "randfull"]) == {
        "standard",
        "rand_full",
    }


def test_episode_source_kind_filter_uses_conversion_metadata(tmp_path) -> None:
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    records = [
        {
            "episode_index": 0,
            "episode_metadata": {"source_kind": "standard"},
        },
        {
            "episode_index": 1,
            "episode_metadata": {"source_kind": "rand_full"},
        },
    ]
    (meta_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records), encoding="utf-8"
    )
    dataset = LeRobotDataset.__new__(LeRobotDataset)
    dataset.dataset_path = tmp_path
    dataset.source_kind_filter = {"standard"}
    dataset.verbose = False

    episodes = [{"episode_index": 0}, {"episode_index": 1}]
    assert dataset._filter_episodes_by_source_kind(episodes) == [{"episode_index": 0}]


def test_stage2_group_propagates_source_kind_filter() -> None:
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    entries = dataset._normalize_dataset_sources(
        [],
        [
            {
                "name": "dexjoco-randobj",
                "dataset_paths": ["/datasets/dexjoco"],
                "source_kind_filter": ["randobj"],
            }
        ],
    )
    assert entries[0]["source_kind_filter"] == ["randobj"]
