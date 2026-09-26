from __future__ import annotations

import json

import numpy as np
import torch

import dataset.v2.native_action_block_dataset as native_module
from dataset.native_action_cache import NativeActionCache, NativeActionCacheWriter


def test_native_action_cache_roundtrip(tmp_path):
    path = tmp_path / "native.sqlite3"
    key = ("EgoDex", "task_a", 12)
    action = np.arange(60 * 44, dtype=np.float32).reshape(60, 44)
    mask = np.ones((60, 44), dtype=np.float32)
    writer = NativeActionCacheWriter(path)
    writer.put_many([(key, action, mask)])
    writer.close()

    cached = NativeActionCache(path).get(key, window_start=30)
    assert cached is not None
    np.testing.assert_array_equal(cached[0], action[30:60])
    np.testing.assert_array_equal(cached[1], mask[30:60])


def test_native_wrapper_uses_cache_without_ik(tmp_path, monkeypatch):
    stats_path = tmp_path / "stats.json"
    stats_path.write_text(
        json.dumps(
            {
                "representation": "universal_raw52_v1",
                "normalization": "quantile",
                "semantic_field": "action",
                "q01": [-1.0] * 52,
                "q99": [1.0] * 52,
                "prediction_horizon": 30,
            }
        ),
        encoding="utf-8",
    )
    cache_path = tmp_path / "native.sqlite3"
    key = ("EgoDex", "task_a", 12)
    action = np.full((60, 52), 0.25, dtype=np.float32)
    mask = np.ones((60, 52), dtype=np.float32)
    writer = NativeActionCacheWriter(cache_path)
    writer.put_many([(key, action, mask)])
    writer.close()

    class Source:
        def iter_raw_action_blocks(self):
            return iter(())

    class Combined:
        dataset_names = ["EgoDex"]
        datasets = [Source()]

        def __len__(self):
            return 1

        def __getitem__(self, index):
            return {
                "dataset_name": "EgoDex",
                "task_id": "task_a",
                "episode_index": 12,
                "window_start": 30,
                "raw_action_abs": torch.zeros(30, 324),
                "valid_mask": torch.ones(30, 324),
            }

    monkeypatch.setattr(
        native_module,
        "d324_to_universal_raw52",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("IK must not run")),
    )
    dataset = native_module.DexJoCoNativeActionBlockDataset(
        Combined(),
        statistics_path=stats_path,
        split="train",
        native_action_cache_path=cache_path,
        require_native_action_cache=True,
    )
    sample = dataset[0]
    assert sample["native_action_cache_hit"] is True
    np.testing.assert_allclose(sample["raw_action_abs"].numpy(), action[30:60])
