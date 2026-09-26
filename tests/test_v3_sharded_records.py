from __future__ import annotations

import json
import os

import pandas as pd
import pytest
import torch
from safetensors.torch import load_file, save_file

from dataset.v3.sharded_records import (
    TaskDiverseShardBatchSampler,
    V3ConcatenatedShardedRecordDataset,
    V3ShardWriter,
    V3ShardedRecordDataset,
    verify_v3_shard_dataset,
)
from scripts.quantize_v3_sharded_records import main as quantize_main
from scripts.build_v3_factorized_action_shards import _task_action_ready
from scripts.build_v3_sharded_records import _archive_incompatible_output
from scripts.calibrate_v3_batch_size import _candidate_step
from train.common.config import load_config, validate_experiment_config
from train.train import (
    _build_v3_sharded_loader,
    _validate_v3_optimizer_temporal_diversity,
)


def _sample(index: int) -> dict:
    return {
        "demo_vision_features": torch.full((1, 2, 576, 1024), index, dtype=torch.float16),
        "demo_action": torch.full((30, 324), float(index), dtype=torch.float32),
        "valid_mask": torch.ones(30, 324),
        "vision_attention_mask": torch.ones(2, dtype=torch.bool),
        "camera_valid_mask": torch.ones(1, dtype=torch.bool),
        "dataset_name": "source-a",
        "task_id": f"task-{index % 6}",
        "equivalence_id": None,
        "episode_index": index,
        "window_start": index * 30,
        "window_end": (index + 1) * 30,
    }


def test_factorized_builder_defers_until_atomic_action_success(tmp_path):
    task = tmp_path / "task-a" / "meta"
    task.mkdir(parents=True)
    assert not _task_action_ready(tmp_path, "task-a")
    (task / "_SUCCESS.json").write_text(json.dumps({
        "data_schema": "d324_state_action_camera_v4",
        "representation": "canonical_hand_d324_v1",
        "success_episodes": 3,
        "expected_episodes": 4,
    }))
    assert not _task_action_ready(tmp_path, "task-a")
    (task / "_SUCCESS.json").write_text(json.dumps({
        "data_schema": "d324_state_action_camera_v4",
        "representation": "canonical_hand_d324_v1",
        "success_episodes": 4,
        "expected_episodes": 4,
    }))
    assert _task_action_ready(tmp_path, "task-a")


def _build(root, count: int = 12):
    writer = V3ShardWriter(root, records_per_shard=4, cache_identity="unit-test")
    for index in range(count):
        writer.add(_sample(index))
    return writer.finalize()


def test_v3_shard_round_trip_and_strict_verification(tmp_path):
    manifest = _build(tmp_path)
    assert manifest["sample_count"] == 12
    assert verify_v3_shard_dataset(tmp_path) == {"sample_count": 12, "shard_count": 3}
    dataset = V3ShardedRecordDataset(tmp_path, max_open_shards=2)
    sample = dataset[7]
    assert sample["demo_vision_features"].dtype == torch.float16
    assert torch.equal(sample["demo_vision_features"], _sample(7)["demo_vision_features"])
    assert torch.equal(sample["demo_action"], _sample(7)["demo_action"])
    assert sample["window_start"] == 210
    assert sample["sample_id"] == 7
    assert dataset.records[7]["source_index"] == -1


def test_v3_int8_shards_preserve_layout_and_dequantize_on_device(tmp_path, monkeypatch):
    source = tmp_path / "fp16"
    output = tmp_path / "int8"
    work = tmp_path / "nvme-work"
    _build(source, count=4)
    monkeypatch.setattr(
        "sys.argv",
        [
            "quantize_v3_sharded_records.py",
            "--source-root", str(source),
            "--output-root", str(output),
            "--work-dir", str(work),
            "--batch-shards", "2",
            "--stage-source",
        ],
    )
    quantize_main()

    assert verify_v3_shard_dataset(output) == {"sample_count": 4, "shard_count": 1}
    dataset = V3ShardedRecordDataset(output, expected_cache_identity="unit-test_int8pt_v1")
    sample = dataset[3]
    assert "demo_vision_features" not in sample
    assert sample["demo_vision_features_q"].dtype == torch.int8
    assert sample["demo_vision_features_scale"].dtype == torch.float16
    restored = sample["demo_vision_features_q"].half() * sample["demo_vision_features_scale"]
    assert torch.allclose(restored, _sample(3)["demo_vision_features"], atol=0.03, rtol=0.01)
    source_index = pd.read_parquet(source / "index.parquet")
    output_index = pd.read_parquet(output / "index.parquet")
    assert output_index[["shard_id", "row_id"]].equals(source_index[["shard_id", "row_id"]])

    cfg = {
        "seed": 42,
        "training": {"batch_size": 4},
        "data": {
            "train_loader_batch_size": 4,
            "drop_last": True,
            "num_workers": 0,
            "sharded_records": {
                "root": str(output),
                "split": "train",
                "read_ahead": False,
                "expected_cache_identity": "unit-test_int8pt_v1",
            },
        },
    }
    args = type("Args", (), {"dataloader_num_workers": 0})()
    batch = next(iter(_build_v3_sharded_loader(cfg, args, split="train", shuffle=False)))
    assert batch["demo_vision_features_q"].shape == (4, 1, 2, 576, 1024)
    assert batch["demo_vision_features_scale"].shape == (4, 1, 2, 576, 1)


def test_factorized_visual_action_shards_round_trip_and_stage_as_one_logical_shard(tmp_path):
    source = tmp_path / "source"
    int8 = tmp_path / "int8"
    factorized = tmp_path / "factorized"
    staging = tmp_path / "staging"
    _build(source, count=4)
    monkeypatch_args = [
        "quantize_v3_sharded_records.py", "--source-root", str(source),
        "--output-root", str(int8),
    ]
    from unittest.mock import patch
    with patch("sys.argv", monkeypatch_args):
        quantize_main()

    factorized.mkdir()
    (factorized / "visual").mkdir()
    (factorized / "actions").mkdir()
    tensors = load_file(int8 / "shard-000000.safetensors")
    save_file(
        {key: tensors[key] for key in (
            "visual_features_q", "visual_features_scale", "vision_mask", "camera_valid"
        )},
        factorized / "visual" / "visual-shard-000000.safetensors",
    )
    save_file(
        {key: tensors[key] for key in ("action", "valid_mask")},
        factorized / "actions" / "action-shard-000000.safetensors",
    )
    index = pd.read_parquet(int8 / "index.parquet")
    index = index.iloc[[0, 2, 3]].reset_index(drop=True)
    index.to_parquet(factorized / "index.parquet", index=False)
    source_manifest = json.loads((int8 / "manifest.json").read_text())
    manifest = {
        **{key: value for key, value in source_manifest.items() if key != "shards"},
        "storage_layout": "factorized_visual_action_v1",
        "visual_root": "visual",
        "action_root": "actions",
        "sample_count": 3,
        "shards": [{
            "shard_id": 0,
            "sample_count": 3,
            "visual_sample_count": 4,
            "visual_path": "visual-shard-000000.safetensors",
            "action_path": "action-shard-000000.safetensors",
        }],
    }
    (factorized / "manifest.json").write_text(json.dumps(manifest))

    dataset = V3ShardedRecordDataset(factorized, staging_dir=staging)
    sampler = TaskDiverseShardBatchSampler(
        dataset, batch_size=3, macroblock_shards=1, read_ahead=True,
        min_unique_tasks_per_batch=3, strict_task_diversity=True,
    )
    assert len(next(iter(sampler))) == 3
    sample = dataset[2]
    assert torch.equal(sample["demo_action"], _sample(3)["demo_action"])
    assert sample["demo_vision_features_q"].dtype == torch.int8
    assert len(list(dataset.staging_dir.glob("*.safetensors"))) == 2

    action_only = V3ShardedRecordDataset(
        factorized, staging_dir=staging, include_visual=False
    )
    assert action_only.source_shard_paths(0) == (
        factorized / "actions" / "action-shard-000000.safetensors",
    )
    action_sample = action_only[2]
    assert torch.equal(action_sample["demo_action"], _sample(3)["demo_action"])
    assert "demo_vision_features_q" not in action_sample
    assert "vision_attention_mask" not in action_sample
    assert verify_v3_shard_dataset(factorized, verify_checksums=False) == {
        "sample_count": 3, "shard_count": 1,
    }


def test_multiple_shard_archives_have_collision_free_logical_shards(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    staging = tmp_path / "staging"
    _build(first, count=4)
    writer = V3ShardWriter(second, records_per_shard=4, cache_identity="unit-test-second")
    for index in range(4):
        writer.add(_sample(100 + index))
    writer.finalize()

    dataset = V3ConcatenatedShardedRecordDataset([
        V3ShardedRecordDataset(first),
        V3ShardedRecordDataset(second),
    ])
    assert len(dataset) == 8
    assert set(int(value) for value in dataset.records.column("shard_id")) == {0, 1}
    assert torch.equal(dataset[4]["demo_action"], _sample(100)["demo_action"])

    cfg = {
        "seed": 42,
        "training": {"batch_size": 8},
        "data": {
            "train_loader_batch_size": 4,
            "drop_last": True,
            "num_workers": 0,
            "sharded_records": {
                "sources": [{"root": str(first)}, {"root": str(second)}],
                "macroblock_shards": 2,
                "staging_dir": str(staging),
                "read_ahead": True,
            },
        },
    }
    args = type("Args", (), {"dataloader_num_workers": 0})()
    loader = _build_v3_sharded_loader(cfg, args, split="train", shuffle=False)
    batches = list(loader)
    assert sum(len(batch["demo_action"]) for batch in batches) == 8
    first_staged = loader.dataset.datasets[0].shard_path(0)
    second_staged = loader.dataset.datasets[1].shard_path(0)
    assert first_staged.is_file() and second_staged.is_file()
    assert first_staged != second_staged
    assert first_staged.parent.name == "unit-test"
    assert second_staged.parent.name == "unit-test-second"


def test_v3_shard_filtered_index_is_strict_and_reuses_tensor_shards(tmp_path):
    _build(tmp_path)
    full_index = pd.read_parquet(tmp_path / "index.parquet")
    filtered = full_index.loc[full_index["sample_id"].isin([1, 4, 7])]
    filtered_path = tmp_path / "filtered.parquet"
    filtered.to_parquet(filtered_path, index=False)

    with pytest.raises(ValueError, match="count mismatch"):
        V3ShardedRecordDataset(tmp_path, index_path=filtered_path)

    dataset = V3ShardedRecordDataset(
        tmp_path,
        index_path=filtered_path,
        allow_index_subset=True,
        expected_cache_identity="unit-test",
        expected_dataset_names=["source-a"],
    )
    assert len(dataset) == 3
    assert [record["sample_id"] for record in dataset.records] == [1, 4, 7]
    assert torch.equal(dataset[2]["demo_action"], _sample(7)["demo_action"])


def test_v3_shard_filtered_index_rejects_wrong_dataset_contract(tmp_path):
    _build(tmp_path)
    with pytest.raises(ValueError, match="dataset mismatch"):
        V3ShardedRecordDataset(
            tmp_path,
            allow_index_subset=True,
            expected_dataset_names=["EgoDex", "EgoVerse"],
        )


def test_task_diverse_sampler_is_without_replacement_and_changes_by_epoch(tmp_path):
    _build(tmp_path)
    dataset = V3ShardedRecordDataset(tmp_path)
    sampler = TaskDiverseShardBatchSampler(
        dataset, batch_size=4, macroblock_shards=2, seed=17, read_ahead=False
    )
    epoch_zero = list(sampler)
    assert sorted(index for batch in epoch_zero for index in batch) == list(range(12))
    assert all(len({dataset.records[index]["task_id"] for index in batch}) == 4 for batch in epoch_zero)
    sampler.set_epoch(1)
    epoch_one = list(sampler)
    assert sorted(index for batch in epoch_one for index in batch) == list(range(12))
    assert epoch_one != epoch_zero

def test_task_diverse_sampler_accepts_list_backed_stage2_visual_records():
    class ListBackedDataset:
        manifest = {"records_per_shard": 2}
        staging_dir = None
        records = [
            {
                "shard_id": index // 2,
                "task_id": f"task-{index % 2}",
                "dataset_name": "DexJoCo",
                "episode_index": index,
                "window_start": index * 30,
            }
            for index in range(4)
        ]

    sampler = TaskDiverseShardBatchSampler(
        ListBackedDataset(),
        batch_size=2,
        drop_last=False,
        shuffle=False,
        read_ahead=False,
    )

    assert sorted(index for batch in sampler for index in batch) == list(range(4))
    assert sampler._equivalence_ids == (None, None, None, None)


def test_task_diversity_contract_fails_closed_for_siglip(tmp_path):
    writer = V3ShardWriter(tmp_path, records_per_shard=4, cache_identity="unit-test")
    for index in range(8):
        sample = _sample(index)
        sample["task_id"] = "only-task"
        writer.add(sample)
    writer.finalize()
    dataset = V3ShardedRecordDataset(tmp_path)
    sampler = TaskDiverseShardBatchSampler(
        dataset, batch_size=4, macroblock_shards=2, read_ahead=False,
        min_unique_tasks_per_batch=2, strict_task_diversity=True,
    )
    with pytest.raises(RuntimeError, match="task-diversity contract"):
        list(sampler)


def test_loader_chunks_are_jointly_diverse_for_one_optimizer_batch(tmp_path):
    writer = V3ShardWriter(tmp_path, records_per_shard=4, cache_identity="unit-test")
    for index in range(16):
        sample = _sample(index)
        sample["task_id"] = f"task-{index % 8}"
        writer.add(sample)
    writer.finalize()
    dataset = V3ShardedRecordDataset(tmp_path)
    sampler = TaskDiverseShardBatchSampler(
        dataset,
        batch_size=4,
        optimizer_batch_size=8,
        macroblock_shards=4,
        read_ahead=False,
        min_unique_tasks_per_batch=4,
        min_unique_tasks_per_optimizer_batch=8,
        strict_task_diversity=True,
    )
    batches = list(sampler)
    for start in range(0, len(batches), 2):
        optimizer_indices = batches[start] + batches[start + 1]
        assert len({dataset.records[index]["task_id"] for index in optimizer_indices}) == 8


def test_temporal_sampler_enforces_complete_unique_non_adjacent_optimizer_pools(tmp_path):
    writer = V3ShardWriter(tmp_path, records_per_shard=4, cache_identity="unit-test")
    for index in range(24):
        sample = _sample(index)
        sample["task_id"] = "same-task"
        sample["episode_index"] = index % 8
        sample["window_start"] = (index // 8) * 30
        sample["window_end"] = sample["window_start"] + 30
        writer.add(sample)
    writer.finalize()
    dataset = V3ShardedRecordDataset(tmp_path)
    sampler = TaskDiverseShardBatchSampler(
        dataset,
        batch_size=4,
        optimizer_batch_size=8,
        macroblock_shards=1,
        read_ahead=False,
        temporal_exclusion_frames=60,
        strict_temporal_diversity=True,
    )

    batches = list(sampler)

    assert len(batches) == 6
    assert sorted(index for batch in batches for index in batch) == list(range(24))
    for start in range(0, len(batches), 2):
        pool = batches[start] + batches[start + 1]
        assert len(pool) == len(set(pool)) == 8
        starts_by_episode = {}
        for index in pool:
            record = dataset.records[index]
            starts_by_episode.setdefault(record["episode_index"], []).append(record["window_start"])
        assert all(
            all(right - left > 60 for left, right in zip(sorted(starts), sorted(starts)[1:]))
            for starts in starts_by_episode.values()
        )


def test_temporal_sampler_fails_closed_when_full_pool_cannot_be_scheduled(tmp_path):
    writer = V3ShardWriter(tmp_path, records_per_shard=4, cache_identity="unit-test")
    for index in range(8):
        sample = _sample(index)
        sample["task_id"] = "same-task"
        sample["episode_index"] = 0
        sample["window_start"] = 0
        sample["window_end"] = 30
        writer.add(sample)
    writer.finalize()
    dataset = V3ShardedRecordDataset(tmp_path)
    sampler = TaskDiverseShardBatchSampler(
        dataset,
        batch_size=4,
        optimizer_batch_size=4,
        macroblock_shards=1,
        read_ahead=False,
        temporal_exclusion_frames=60,
        strict_temporal_diversity=True,
    )

    with pytest.raises(RuntimeError, match="cannot schedule final carry"):
        list(sampler)


def test_optimizer_temporal_runtime_guard_rejects_duplicate_or_neighbor_clip():
    base = {
        "dataset_names": ["source-a"] * 4,
        "task_ids": ["same-task"] * 4,
        "episode_index": torch.tensor([0, 0, 1, 1]),
        "window_start": torch.tensor([0, 90, 0, 90]),
        "sample_id": torch.tensor([0, 1, 2, 3]),
    }
    _validate_v3_optimizer_temporal_diversity(
        base, expected_batch_size=4, exclusion_frames=60
    )

    neighboring = {**base, "window_start": torch.tensor([0, 60, 0, 90])}
    with pytest.raises(RuntimeError, match="required_delta_frames>60"):
        _validate_v3_optimizer_temporal_diversity(
            neighboring, expected_batch_size=4, exclusion_frames=60
        )

    duplicate = {**base, "sample_id": torch.tensor([0, 0, 2, 3])}
    with pytest.raises(RuntimeError, match="unique_samples=3"):
        _validate_v3_optimizer_temporal_diversity(
            duplicate, expected_batch_size=4, exclusion_frames=60
        )


def test_task_diverse_sampler_resume_skips_only_consumed_batches(tmp_path):
    _build(tmp_path)
    dataset = V3ShardedRecordDataset(tmp_path)
    baseline = TaskDiverseShardBatchSampler(dataset, batch_size=4, read_ahead=False, seed=9)
    batches = list(baseline)
    resumed = TaskDiverseShardBatchSampler(dataset, batch_size=4, read_ahead=False, seed=9)
    resumed.load_state_dict({"epoch": 0, "batches_consumed": 1})
    assert list(resumed) == batches[1:]


def test_sampler_resume_does_not_stage_fully_consumed_shard_groups(tmp_path):
    source = tmp_path / "source"
    staging = tmp_path / "staging"
    _build(source, count=12)

    baseline_dataset = V3ShardedRecordDataset(source)
    baseline = TaskDiverseShardBatchSampler(
        baseline_dataset,
        batch_size=4,
        macroblock_shards=1,
        read_ahead=False,
        shuffle=False,
        seed=9,
    )
    batches = list(baseline)

    resumed_dataset = V3ShardedRecordDataset(source, staging_dir=staging)
    resumed = TaskDiverseShardBatchSampler(
        resumed_dataset,
        batch_size=4,
        macroblock_shards=1,
        read_ahead=True,
        staging_capacity_gib=1,
        shuffle=False,
        seed=9,
    )
    resumed.load_state_dict({"epoch": 0, "batches_consumed": 1})

    assert list(resumed) == batches[1:]
    consumed_shard = resumed_dataset.source_shard_path(2)
    assert not resumed_dataset.staged_path_for_source(consumed_shard).exists()
    for shard_id in (0, 1):
        source_shard = resumed_dataset.source_shard_path(shard_id)
        assert resumed_dataset.staged_path_for_source(source_shard).exists()


def test_sampler_can_stage_shards_on_fast_storage(tmp_path):
    source = tmp_path / "source"
    staging = tmp_path / "staging"
    _build(source, count=8)
    dataset = V3ShardedRecordDataset(source, staging_dir=staging)
    sampler = TaskDiverseShardBatchSampler(
        dataset,
        batch_size=4,
        macroblock_shards=1,
        read_ahead=True,
        staging_capacity_gib=1,
    )
    batches = list(sampler)
    assert sorted(index for batch in batches for index in batch) == list(range(8))
    assert dataset.staging_dir is not None
    assert list(dataset.staging_dir.glob("*.safetensors"))
    assert dataset.shard_path(0).parent == dataset.staging_dir


@pytest.mark.parametrize("read_ahead", [False, True])
def test_sampler_drops_consumed_page_cache_after_safe_group_lag(
    tmp_path, monkeypatch, read_ahead
):
    _build(tmp_path, count=12)
    dataset = V3ShardedRecordDataset(tmp_path)
    dropped = []

    monkeypatch.setattr(
        "dataset.v3.sharded_records.os.posix_fadvise",
        lambda descriptor, offset, length, advice: dropped.append(
            (descriptor, offset, length, advice)
        ),
    )
    sampler = TaskDiverseShardBatchSampler(
        dataset,
        batch_size=4,
        macroblock_shards=1,
        shuffle=False,
        read_ahead=read_ahead,
        drop_consumed_cache=True,
        cache_release_lag_groups=2,
    )

    assert len(list(sampler)) == 3
    assert sampler._readahead is not None
    sampler._readahead.close()
    assert len(dropped) == 1
    assert dropped[0][1:] == (0, 0, os.POSIX_FADV_DONTNEED)
    assert sampler.io_metrics()["cache_drop_requests"] == 1.0
    assert sampler.io_metrics()["cache_drop_bytes"] > 0


def test_sampler_releases_previous_epoch_cache_tail(tmp_path, monkeypatch):
    _build(tmp_path, count=12)
    dataset = V3ShardedRecordDataset(tmp_path)
    dropped = []
    monkeypatch.setattr(
        "dataset.v3.sharded_records.os.posix_fadvise",
        lambda descriptor, offset, length, advice: dropped.append(descriptor),
    )
    sampler = TaskDiverseShardBatchSampler(
        dataset,
        batch_size=4,
        macroblock_shards=1,
        shuffle=False,
        read_ahead=False,
        drop_consumed_cache=True,
        cache_release_lag_groups=2,
    )

    assert len(list(sampler)) == 3
    sampler.set_epoch(1)
    iterator = iter(sampler)
    next(iterator)
    iterator.close()
    assert sampler._readahead is not None
    sampler._readahead.close()
    # One old group was dropped during epoch 0; its protected two-group tail
    # is released only after epoch 1 begins.
    assert len(dropped) == 3


def test_staged_shard_eviction_race_falls_back_to_archive(tmp_path, monkeypatch):
    source = tmp_path / "source"
    staging = tmp_path / "staging"
    _build(source, count=4)
    dataset = V3ShardedRecordDataset(source, staging_dir=staging)
    source_path = dataset.source_shard_path(0)
    staged_path = dataset.staged_path_for_source(source_path)
    staged_path.parent.mkdir(parents=True)
    staged_path.write_bytes(source_path.read_bytes())

    real_load_file = load_file
    attempted_paths = []

    def evict_before_open(path, *args, **kwargs):
        path = type(source_path)(path)
        attempted_paths.append(path)
        if path == staged_path:
            path.unlink()
            raise FileNotFoundError(path)
        return real_load_file(path, *args, **kwargs)

    monkeypatch.setattr("dataset.v3.sharded_records.load_file", evict_before_open)
    sample = dataset[0]

    assert attempted_paths == [staged_path, source_path]
    assert torch.equal(sample["demo_action"], _sample(0)["demo_action"])


def test_v3_shard_checksum_detects_corruption(tmp_path):
    manifest = _build(tmp_path, count=4)
    path = tmp_path / manifest["shards"][0]["path"]
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        verify_v3_shard_dataset(tmp_path)


def test_v3_shard_resume_rejects_identity_or_layout_change(tmp_path):
    _build(tmp_path, count=4)
    with pytest.raises(ValueError, match="cache identity"):
        V3ShardWriter(tmp_path, records_per_shard=4, cache_identity="different", resume=True)
    with pytest.raises(ValueError, match="records_per_shard"):
        V3ShardWriter(tmp_path, records_per_shard=8, cache_identity="unit-test", resume=True)


def test_incompatible_shard_output_is_archived_without_deletion(tmp_path):
    root = tmp_path / "train"
    _build(root, count=4)

    archived = _archive_incompatible_output(root, expected_identity="replacement")

    assert archived is not None
    assert not root.exists()
    assert archived.is_dir()
    assert archived.name.startswith("train.incompatible-unit-test-")
    assert (archived / "manifest.json").is_file()
    assert len(V3ShardedRecordDataset(archived)) == 4


def test_matching_shard_output_is_not_archived(tmp_path):
    root = tmp_path / "train"
    _build(root, count=4)

    assert _archive_incompatible_output(root, expected_identity="unit-test") is None
    assert root.is_dir()


def test_batch_calibration_candidates_align_to_loader_chunks(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        "data:\n  train_loader_batch_size: 64\ntraining:\n  batch_size: 256\n",
        encoding="utf-8",
    )

    assert _candidate_step(config, 8) == (64, 64)
    assert _candidate_step(config, 96) == (192, 64)


def test_sharded_loader_uses_loader_chunk_size(tmp_path):
    root = tmp_path / "shards" / "train"
    _build(root, count=12)
    cfg = {
        "seed": 42,
        "training": {"batch_size": 8},
        "data": {
            "train_loader_batch_size": 4,
            "drop_last": True,
            "num_workers": 0,
            "sharded_records": {
                "root": str(tmp_path / "shards"),
                "read_ahead": False,
            },
        },
    }
    args = type("Args", (), {"dataloader_num_workers": 0})()

    loader = _build_v3_sharded_loader(cfg, args, split="train", shuffle=True)

    assert loader.batch_sampler.batch_size == 4
    assert len(next(iter(loader))["demo_action"]) == 4


def test_sharded_config_is_valid_and_requires_calibration():
    cfg = load_config("configs/train/v3_stage1_action_representation_sharded.yaml")
    validate_experiment_config(cfg)
    assert cfg["data"]["sharded_records"]["enabled"] is True
    assert cfg["training"]["batch_size_calibration"]["required"] is True
    assert cfg["training"]["max_samples"] == 4_000_000
    assert cfg["training"]["epochs"] == 5


def test_factorized_human_config_keeps_same_task_clips_as_siglip_negatives():
    cfg = load_config(
        "configs/train/v3_stage1_action_representation_all_human_dexjoco_factorized.yaml"
    )
    validate_experiment_config(cfg)
    assert cfg["model"]["v3_encoder"]["alignment"]["ignore_same_task_negatives"] is False
    assert cfg["data"]["sharded_records"]["strict_task_diversity"] is False
    assert cfg["data"]["siglip_task_diversity"]["min_unique_tasks_per_optimizer_batch"] == 0
    assert cfg["data"]["siglip_temporal_diversity"] == {
        "enabled": True,
        "exclusion_seconds": 2.0,
        "timebase_fps": 30.0,
    }
    assert cfg["training"]["max_samples"] == 11_148_288
    assert cfg["training"]["epochs"] == 3
    assert cfg["training"]["save_every_steps"] == 500
    assert cfg["training"]["save_at_steps"] == [10_000]
