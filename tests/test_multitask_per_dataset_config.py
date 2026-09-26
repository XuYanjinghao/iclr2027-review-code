import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import dataset.task_lerobot_dataset as task_module
import dataset.v2.native_action_block_dataset as native_module
from dataset.action_preprocessing import ACTION_DIM, save_action_normalizer_stats


def _write_stats(path: Path, offset: float, *, semantic_field: str = "action") -> None:
    save_action_normalizer_stats(
        {
            "statistics_version": "absolute_quantile_v1",
            "normalization": "quantile",
            "representation": "absolute_d324",
            "semantic_field": semantic_field,
            "action_q01": np.full(ACTION_DIM, offset, dtype=np.float32),
            "action_q99": np.full(ACTION_DIM, offset + 2.0, dtype=np.float32),
        },
        path,
    )


def test_multitask_loader_routes_stats_cameras_and_cache_per_dataset(tmp_path, monkeypatch):
    source_a = tmp_path / "source_a"
    source_b = tmp_path / "source_b"
    source_a.mkdir()
    source_b.mkdir()
    stats_a = tmp_path / "stats_a.json"
    stats_b = tmp_path / "stats_b.json"
    _write_stats(stats_a, 0.0)
    _write_stats(stats_b, 10.0)
    calls = []

    class FakeTaskDataset:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.preprocess_stats = kwargs["preprocess_stats"]
            self.task_datasets = {}
            self.episodes = []

        def __len__(self):
            return 0

        def set_action_normalizer_stats(self, stats, *, source="provided"):
            self.preprocess_stats = stats

    monkeypatch.setattr(task_module, "TaskLeRobotDataset", FakeTaskDataset)

    dataset = task_module.MultiTaskLeRobotDataset(
        dataset_paths=[
            {
                "name": "A",
                "path": str(source_a),
                "statistics_path": str(stats_a),
                "camera_names": ["first_person"],
                "visual_feature_cache": {"cache_dir": "cache_a"},
                "max_episode_duration_seconds": 20.0,
                "include_max_episode_duration": False,
            },
            {
                "name": "B",
                "path": str(source_b),
                "statistics_path": str(stats_b),
                "camera_names": ["first_person", "wrist_left"],
                "visual_feature_cache": {"cache_dir": "cache_b"},
            },
        ],
        visual_feature_cache={"enabled": True, "format": "pooled"},
        auto_fit_normalizer=False,
    )

    assert dataset.preprocess_stats is None
    assert set(dataset.preprocess_stats_by_dataset) == {"A", "B"}
    assert calls[0]["camera_names"] == ["first_person"]
    assert calls[1]["camera_names"] == ["first_person", "wrist_left"]
    assert calls[0]["visual_feature_cache"]["cache_dir"] == "cache_a"
    assert calls[1]["visual_feature_cache"]["cache_dir"] == "cache_b"
    assert calls[0]["max_episode_duration_seconds"] == 20.0
    assert calls[0]["include_max_episode_duration"] is False
    assert calls[1]["max_episode_duration_seconds"] == 0.0
    assert calls[1]["include_max_episode_duration"] is True
    assert calls[0]["preprocess_stats"]["action_q01"][0] == 0.0
    assert calls[1]["preprocess_stats"]["action_q01"][0] == 10.0


def test_multitask_stage2_routes_distinct_per_source_state_stats(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    action_stats = tmp_path / "action.json"
    state_stats = tmp_path / "state.json"
    _write_stats(action_stats, 1.0, semantic_field="action")
    _write_stats(state_stats, 20.0, semantic_field="state")
    calls = []

    class FakeTaskDataset:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.preprocess_stats = kwargs["preprocess_stats"]
            self.state_preprocess_stats = kwargs["state_preprocess_stats"]
            self.task_datasets = {}
            self.episodes = []

        def __len__(self):
            return 0

        def set_action_normalizer_stats(self, stats, *, source="provided"):
            self.preprocess_stats = stats

    monkeypatch.setattr(task_module, "TaskLeRobotDataset", FakeTaskDataset)
    dataset = task_module.MultiTaskLeRobotDataset(
        dataset_paths=[{
            "name": "Dex",
            "path": str(source),
            "statistics_path": str(action_stats),
            "state_statistics_path": str(state_stats),
        }],
        stage="stage2",
        auto_fit_normalizer=False,
    )
    assert calls[0]["stage"] == "stage2"
    assert calls[0]["preprocess_stats"]["semantic_field"] == "action"
    assert calls[0]["state_preprocess_stats"]["semantic_field"] == "state"
    assert calls[0]["preprocess_stats"]["action_q01"][0] == 1.0
    assert calls[0]["state_preprocess_stats"]["action_q01"][0] == 20.0
    assert set(dataset.state_preprocess_stats_by_dataset) == {"Dex"}


def test_native44_wrapper_routes_independent_stats_by_dataset(tmp_path, monkeypatch):
    def write_native(path: Path, offset: float) -> None:
        path.write_text(
            __import__("json").dumps(
                {
                    "representation": "dexjoco_native44",
                    "normalization": "quantile",
                    "semantic_field": "action",
                    "q01": [offset] * 44,
                    "q99": [offset + 2.0] * 44,
                    "prediction_horizon": 30,
                }
            ),
            encoding="utf-8",
        )

    stats_a = tmp_path / "native_a.json"
    stats_b = tmp_path / "native_b.json"
    write_native(stats_a, 0.0)
    write_native(stats_b, 10.0)

    class Source:
        def iter_raw_action_blocks(self):
            return iter(())

    class Combined:
        dataset_names = ["A", "B"]
        datasets = [Source(), Source()]

        def __len__(self):
            return 2

        def __getitem__(self, index):
            return {
                "dataset_name": self.dataset_names[index],
                "raw_action_abs": torch.ones(30, 324),
                "valid_mask": torch.ones(30, 324),
            }

    monkeypatch.setattr(
        native_module,
        "d324_to_native_action",
        lambda action, mask, **kwargs: (
            np.ones((30, 44), dtype=np.float32),
            np.ones((30, 44), dtype=np.float32),
        ),
    )
    dataset = native_module.DexJoCoNativeActionBlockDataset(
        Combined(),
        statistics_paths={"A": stats_a, "B": stats_b},
        split="train",
    )

    sample_a = dataset[0]
    sample_b = dataset[1]

    assert set(dataset.preprocess_stats_by_dataset) == {"A", "B"}
    assert sample_a["normalizer_stats"]["q01"][0] == 0.0
    assert sample_b["normalizer_stats"]["q01"][0] == 10.0
    assert not torch.equal(sample_a["demo_action"], sample_b["demo_action"])


def test_native44_normalizer_samples_physical_episodes_before_ik():
    class Leaf:
        def __init__(self):
            self.source_episodes = [{"episode_index": index} for index in range(100)]
            self.loaded = []

        def _load_action_and_valid_mask(self, episode):
            self.loaded.append(episode["episode_index"])
            value = float(episode["episode_index"])
            return (
                np.full((30, 324), value, dtype=np.float32),
                np.ones((30, 324), dtype=np.float32),
            )

    class Tasks:
        def __init__(self, leaf):
            self.task_datasets = {"task": leaf}

    leaf = Leaf()
    blocks = list(
        native_module.DexJoCoNativeActionBlockDataset._sample_raw_episode_blocks(
            Tasks(leaf),
            max_episodes=25,
            rng=np.random.default_rng(7),
        )
    )

    assert len(blocks) == 25
    assert len(leaf.loaded) == 25
    assert len(set(leaf.loaded)) == 25


def test_native44_normalizer_reuses_dense_parquet_shards():
    class Leaf:
        def __init__(self):
            self.source_episodes = [
                {"episode_index": index, "parquet_file": "dense.parquet"}
                for index in range(100)
            ]
            self.cached_reads = 0
            self.pushdown_reads = 0

        def _load_action_and_valid_mask(self, episode):
            self.cached_reads += 1
            return np.zeros((1, 324), np.float32), np.ones((1, 324), np.float32)

        def load_raw_action_episode(self, episode):
            self.pushdown_reads += 1
            return np.zeros((1, 324), np.float32), np.ones((1, 324), np.float32)

    leaf = Leaf()
    blocks = list(
        native_module.DexJoCoNativeActionBlockDataset._sample_raw_episode_blocks(
            leaf,
            max_episodes=100,
            rng=np.random.default_rng(3),
        )
    )

    assert len(blocks) == 100
    assert leaf.cached_reads == 100
    assert leaf.pushdown_reads == 0


def test_native44_autofit_canonicalizes_representation(tmp_path, monkeypatch):
    class Leaf:
        source_episodes = [{"episode_index": 0}]

        def load_raw_action_episode(self, episode):
            return np.zeros((2, 324), np.float32), np.ones((2, 324), np.float32)

    class Combined:
        dataset_names = ["A"]
        datasets = [Leaf()]

        def __len__(self):
            return 0

    monkeypatch.setattr(
        native_module,
        "d324_to_native_action",
        lambda action, mask, **kwargs: (
            np.zeros((len(action), 44), np.float32),
            np.ones((len(action), 44), np.float32),
        ),
    )
    monkeypatch.setattr(
        native_module,
        "fit_native_quantile_stats",
        lambda *args, **kwargs: {
            "representation": "dexjoco_native",
            "q01": np.zeros(44, np.float32),
            "q99": np.ones(44, np.float32),
        },
    )
    stats_path = tmp_path / "native.json"
    dataset = native_module.DexJoCoNativeActionBlockDataset(
        Combined(),
        statistics_path=stats_path,
        split="train",
        auto_fit=True,
        max_samples=2,
        samples_per_episode=2,
    )

    assert dataset.preprocess_stats["representation"] == "dexjoco_native44"
    assert stats_path.is_file()
