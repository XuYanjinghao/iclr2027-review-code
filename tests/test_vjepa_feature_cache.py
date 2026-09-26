import json
import os
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.action_preprocessing import ACTION_DIM, HAND_DIM, IDENTITY_6D
from dataset.lerobot_dataset import LeRobotDataset, _read_parquet_episode
from dataset.task_lerobot_dataset import TaskLeRobotDataset
from dataset.segment_packing import DataCollatorForPackedSegments, SegmentPackingConfig, pack_cached_vjepa_segments
from dataset.temporal_sampling import normalize_temporal_sampling_config
from dataset.vjepa_feature_cache import (
    build_vjepa_feature_metadata,
    normalize_visual_feature_cache_config,
    source_dataset_slug,
    validate_vjepa_feature_metadata,
    visual_encoder_metadata,
    vjepa_feature_cache_path,
)
from scripts.precompute_vjepa_features import (
    _DirectVideoPrecomputeDataset,
    _can_use_fast_verify_index,
    _cache_file_has_content,
    _cache_targets_ready_with_policy,
    _write_cache_identity,
    _collate_raw_video_batch,
    _compact_cpu_tensor,
    _filter_records_for_resume,
    _iter_fast_verify_records,
    _iter_sampled_verify_records,
    _merge_precompute_chunks,
    _dataset_specs,
    _pad_temporal_tokens,
    _RangeBatchSampler,
    _resolve_cache_targets,
    _resolve_visual_encoder_cfg,
    _trim_invalid_camera_tail,
    build_manifest_record,
    normalize_batch_size,
    normalize_feature_formats,
)
from scripts.compute_action_normalizer_stats import _iter_raw_blocks


def _make_tiny_lerobot_task(tmp_path: Path) -> Path:
    task_path = tmp_path / "processed" / "task_demo"
    data_dir = task_path / "data" / "chunk-000"
    meta_dir = task_path / "meta"
    data_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)

    action = np.zeros((3, ACTION_DIM), dtype=np.float32)
    action[:, 90:96] = IDENTITY_6D
    action[:, HAND_DIM + 90:HAND_DIM + 96] = IDENTITY_6D
    valid = np.ones_like(action, dtype=np.float32)
    rows = {
        "episode_index": np.zeros(3, dtype=np.int64),
        "frame_index": np.arange(3, dtype=np.int64),
        "timestamp": np.asarray([0.0, 0.25, 0.5], dtype=np.float32),
    }
    for dim in range(ACTION_DIM):
        rows[f"observation.state.{dim}"] = action[:, dim]
        rows[f"observation.valid_mask.{dim}"] = valid[:, dim]
    pd.DataFrame(rows).to_parquet(data_dir / "episode.parquet")
    (meta_dir / "info.json").write_text(
        json.dumps(
            {
                "fps": 4,
                "camera_names": ["first_person", "wrist_left"],
                "features": {
                    "observation.images.first_person": {},
                    "observation.images.wrist_left": {},
                },
            }
        ),
        encoding="utf-8",
    )
    return task_path


def _temporal_cfg():
    return normalize_temporal_sampling_config(
        {
            "enabled": True,
            "mode": "video_4fps_action_native",
            "video_fps": 4.0,
            "max_video_frames": 4,
            "source_fps_fallback": 4.0,
        }
    )


def test_precompute_resolves_v3_stage2_actor_visual_branch():
    visual = _resolve_visual_encoder_cfg(
        {
            "model": {
                "actor_visual": {
                    "type": "vjepa2_1",
                    "feature_source": "dense_cache",
                    "camera_names": ["first_person", "wrist_left", "wrist_right"],
                }
            }
        }
    )
    assert visual["type"] == "vjepa2_1"
    assert visual["feature_source"] == "dense_cache"
    assert visual["camera_names"] == ["first_person", "wrist_left", "wrist_right"]


def test_dense_cache_metadata_uses_raw_encoder_identity():
    metadata = visual_encoder_metadata(
        {
            "type": "vjepa2_1",
            "feature_source": "dense_cache",
            "camera_slot_policy": "fixed_config_slots",
        },
        project_root=PROJECT_ROOT,
    )
    assert metadata["feature_source"] == "raw_video"
    assert metadata["camera_slot_policy"] == "fixed_config_slots"


def test_lerobot_dataset_loads_cached_vjepa_features_without_video_decode(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)
    cache_dir = "vjepa_feature_cache"
    temporal_cfg = _temporal_cfg()
    cache_path = vjepa_feature_cache_path(
        cache_dir,
        dataset_path=task_path,
        episode_index=0,
        feature_format="pooled",
        cache_layout="dataset_root",
    )
    features = torch.randn(2, 2, 4, 6)
    metadata = build_vjepa_feature_metadata(
        dataset_path=task_path,
        episode_index=0,
        camera_names=["first_person", "wrist_left"],
        temporal_sampling=temporal_cfg,
        image_size=8,
        sparse_sample_rate=1,
        max_episode_frames=0,
        feature_format="pooled",
        feature_shape=list(features.shape),
        feature_dtype="float32",
    )
    cache_path.parent.mkdir(parents=True)
    torch.save(
        {
            "features": features,
            "vision_attention_mask": torch.tensor([True, False]),
            "camera_valid_mask": torch.tensor([True, False]),
            "metadata": metadata,
        },
        cache_path,
    )

    dataset = LeRobotDataset(
        dataset_path=str(task_path),
        sparse_sample_rate=1,
        image_size=8,
        split="train",
        val_ratio=0.0,
        temporal_sampling=temporal_cfg,
        camera_names=["first_person", "wrist_left"],
        visual_feature_cache={
            "enabled": True,
            "cache_dir": str(cache_dir),
            "cache_layout": "dataset_root",
            "format": "pooled",
            "missing_policy": "error",
            "strict_metadata": True,
        },
        auto_fit_normalizer=False,
        verbose=False,
    )

    sample = dataset[0]

    assert sample["visual_feature_kind"] == "vjepa_precomputed"
    assert sample["demo_vision_features"].shape == (2, 2, 4, 6)
    assert sample["vision_attention_mask"].tolist() == [True, False]
    assert sample["camera_valid_mask"].tolist() == [True, False]
    assert sample["demo_action"].shape[-1] == ACTION_DIM


def test_window_cache_paths_and_metadata_are_window_specific(tmp_path):
    task_path = tmp_path / "task"
    task_path.mkdir()
    first = vjepa_feature_cache_path(
        "cache",
        dataset_path=task_path,
        episode_index=7,
        feature_format="pooled",
        cache_layout="dataset_root",
        window_start=0,
    )
    second = vjepa_feature_cache_path(
        "cache",
        dataset_path=task_path,
        episode_index=7,
        feature_format="pooled",
        cache_layout="dataset_root",
        window_start=30,
    )
    assert first != second
    assert first.name == "episode_000007_start_000000.pt"
    assert second.name == "episode_000007_start_000030.pt"

    expected = build_vjepa_feature_metadata(
        dataset_path=task_path,
        episode_index=7,
        camera_names=["first_person"],
        temporal_sampling=_temporal_cfg(),
        image_size=8,
        feature_format="pooled",
        window_start=30,
        window_end=60,
        sampled_frame_indices=[30, 37, 45, 52],
        action_normalizer={"statistics_sha256": "dataset-b"},
    )
    wrong_window = build_vjepa_feature_metadata(
        dataset_path=task_path,
        episode_index=7,
        camera_names=["first_person"],
        temporal_sampling=_temporal_cfg(),
        image_size=8,
        feature_format="pooled",
        window_start=0,
        window_end=30,
        sampled_frame_indices=[0, 7, 15, 22],
        action_normalizer={"statistics_sha256": "dataset-b"},
    )
    with pytest.raises(ValueError, match="window_start"):
        validate_vjepa_feature_metadata(wrong_window, expected)

    episode_metadata = build_vjepa_feature_metadata(
        dataset_path=task_path,
        episode_index=7,
        camera_names=["first_person"],
        temporal_sampling=_temporal_cfg(),
        image_size=8,
        feature_format="pooled",
    )
    with pytest.raises(ValueError, match="cache_granularity"):
        validate_vjepa_feature_metadata(episode_metadata, expected)


def test_parquet_episode_reader_pushes_down_episode_filter(tmp_path):
    parquet_path = tmp_path / "episodes.parquet"
    pd.DataFrame(
        {
            "episode_index": [3, 3, 9, 9],
            "frame_index": [0, 1, 0, 1],
            "value": [30, 31, 90, 91],
        }
    ).to_parquet(parquet_path, row_group_size=2)

    selected = _read_parquet_episode(str(parquet_path), 9)

    assert selected["episode_index"].tolist() == [9, 9]
    assert selected["value"].tolist() == [90, 91]


def test_episode_index_cache_is_compact_and_reusable(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)
    dataset = LeRobotDataset(
        dataset_path=str(task_path),
        sparse_sample_rate=1,
        image_size=8,
        split="train",
        val_ratio=0.0,
        auto_fit_normalizer=False,
        disable_episode_split=True,
        verbose=False,
    )
    cache_path = task_path / "episode_index_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8"))

    assert cache["version"] == "1.6-virtual-video"
    assert cache["episodes"] == [
        {
            "episode_index": 0,
            "num_frames": 3,
            "parquet_file": str(task_path / "data" / "chunk-000" / "episode.parquet"),
        }
    ]

    reloaded = LeRobotDataset(
        dataset_path=str(task_path),
        sparse_sample_rate=1,
        image_size=8,
        split="train",
        val_ratio=0.0,
        auto_fit_normalizer=False,
        disable_episode_split=True,
        verbose=False,
    )
    assert reloaded.episodes == dataset.episodes


def test_temporal_windows_and_task_routes_can_stay_lazy(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)
    temporal_cfg = normalize_temporal_sampling_config(
        {
            "enabled": True,
            "mode": "video_action_target_fps",
            "video_fps": 2.0,
            "action_fps": 4.0,
            "max_video_frames": 2,
            "window_action_frames": 2,
            "enumerate_windows": True,
            "window_stride": 1,
            "source_fps_fallback": 4.0,
        }
    )
    dataset = LeRobotDataset(
        dataset_path=str(task_path),
        split="train",
        val_ratio=0.0,
        disable_episode_split=True,
        temporal_sampling=temporal_cfg,
        auto_fit_normalizer=False,
        lazy_temporal_windows=True,
        verbose=False,
    )

    assert not isinstance(dataset.episodes, list)
    assert len(dataset) == 2
    assert dataset.episodes[0]["window_start"] == 0
    assert dataset.episodes[1]["window_start"] == 1
    assert dataset.episodes[-1]["window_end"] == 3

    task_dataset = TaskLeRobotDataset(
        dataset_path=str(task_path.parent),
        split="train",
        val_ratio=0.0,
        temporal_sampling=temporal_cfg,
        auto_fit_normalizer=False,
        lazy_episode_index=True,
        lazy_temporal_windows=True,
        index_build_workers=1,
    )

    assert not isinstance(task_dataset.episodes, list)
    assert len(task_dataset) == 2
    assert task_dataset.episodes[1]["task_id"] == "task_demo"
    assert task_dataset.episodes[1]["episode_data"]["window_start"] == 1
    assert list(task_dataset.task_to_episodes["task_demo"]) == [0, 1]

    restored = pickle.loads(pickle.dumps(task_dataset))
    assert restored._compact_worker_state is True
    assert len(restored.episodes) == 2
    restored_leaf = restored._get_worker_task_dataset("task_demo")
    assert not isinstance(restored_leaf.source_episodes, list)
    assert restored_leaf.episodes[1]["window_start"] == 1


def test_explicit_window_end_is_not_recomputed_from_jittered_timestamps(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)
    parquet_path = task_path / "data" / "chunk-000" / "episode.parquet"
    frame_table = pd.read_parquet(parquet_path)
    # The final timestamp is just below the nominal 0.5-second boundary. A
    # second duration-based search would incorrectly turn [0, 2) into [0, 3).
    frame_table["timestamp"] = np.asarray([0.0, 0.24, 0.49], dtype=np.float32)
    frame_table.to_parquet(parquet_path)
    temporal_cfg = normalize_temporal_sampling_config(
        {
            "enabled": True,
            "mode": "video_action_target_fps",
            "video_fps": 2.0,
            "action_fps": 4.0,
            "max_video_frames": 2,
            "window_action_frames": 2,
            "window_duration_seconds": 0.5,
            "enumerate_windows": True,
            "window_stride": 1,
            "source_fps_fallback": 4.0,
        }
    )
    dataset = LeRobotDataset(
        dataset_path=str(task_path),
        split="train",
        val_ratio=0.0,
        disable_episode_split=True,
        temporal_sampling=temporal_cfg,
        auto_fit_normalizer=False,
        verbose=False,
    )
    captured = {}

    def fake_load(self, **kwargs):
        captured.update(kwargs)
        return (
            torch.zeros(2, 1, 1, 4),
            torch.ones(1, dtype=torch.bool),
            torch.ones(2, dtype=torch.bool),
            {},
        )

    dataset.visual_feature_cache["enabled"] = True
    dataset._load_cached_vjepa_features = types.MethodType(fake_load, dataset)
    sample = dataset[0]

    assert captured["window_start"] == 0
    assert captured["window_end"] == 2
    assert sample["window_end"] == 2


def test_action_only_explicit_window_is_sliced_before_dense_extraction(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)
    temporal_cfg = normalize_temporal_sampling_config(
        {
            "enabled": True,
            "mode": "video_action_target_fps",
            "video_fps": 2.0,
            "action_fps": 4.0,
            "max_video_frames": 2,
            "window_action_frames": 2,
            "window_duration_seconds": 0.5,
            "enumerate_windows": True,
            "window_stride": 1,
            "source_fps_fallback": 4.0,
        }
    )
    dataset = LeRobotDataset(
        dataset_path=str(task_path),
        split="train",
        val_ratio=0.0,
        disable_episode_split=True,
        temporal_sampling=temporal_cfg,
        auto_fit_normalizer=False,
        load_visual=False,
        verbose=False,
    )
    original_extract = dataset._extract_state_action_and_valid_masks
    extracted_lengths = []

    def recording_extract(self, frame, *, context):
        extracted_lengths.append(len(frame))
        return original_extract(frame, context=context)

    dataset._extract_state_action_and_valid_masks = types.MethodType(
        recording_extract, dataset
    )
    sample = dataset[1]

    assert dataset.episodes[1]["window_start"] == 1
    assert dataset.episodes[1]["window_end"] == 3
    assert extracted_lengths == [2]
    assert sample["sampled_action_indices"].tolist() == [1, 2]
    assert tuple(sample["demo_action"].shape) == (2, 324)
    source = pd.read_parquet(
        task_path / "data" / "chunk-000" / "episode.parquet"
    )
    expected = source[
        [f"observation.state.{dim}" for dim in range(ACTION_DIM)]
    ].to_numpy(dtype=np.float32)[1:3]
    np.testing.assert_allclose(sample["raw_action_abs"].numpy(), expected)


def test_sampled_verify_uses_a_few_windows_per_task_without_dataset_expansion(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)
    LeRobotDataset(
        dataset_path=str(task_path),
        split="train",
        val_ratio=0.0,
        auto_fit_normalizer=False,
        disable_episode_split=True,
        verbose=False,
    )
    config = {
        "data": {
            "dataset_paths": [str(task_path.parent)],
            "camera_names": ["first_person"],
            "temporal_sampling": {
                "enabled": True,
                "mode": "video_action_target_fps",
                "video_fps": 2.0,
                "action_fps": 4.0,
                "max_video_frames": 2,
                "window_action_frames": 2,
                "enumerate_windows": True,
                "window_stride": 1,
                "source_fps_fallback": 4.0,
            },
        }
    }

    records = list(
        _iter_sampled_verify_records(config, samples_per_task=2, seed=7)
    )
    assert len(records) == 2
    assert {record["task_id"] for record in records} == {"task_demo"}
    assert {record["window_start"] for record in records} == {0, 1}
    assert all(len(record["sampled_frame_indices"]) == 1 for record in records)


def test_normalizer_reader_honors_per_task_frame_budget(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)

    blocks = list(
        _iter_raw_blocks(
            [task_path],
            split="all",
            val_ratio=0.0,
            field="action",
            max_frames_per_task=2,
        )
    )

    assert sum(len(values) for values, _ in blocks) == 2
    assert all(values.shape[-1] == ACTION_DIM for values, _ in blocks)


def test_episode_duration_filter_can_exclude_exact_boundary(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)

    excluded = LeRobotDataset(
        dataset_path=str(task_path),
        split="train",
        val_ratio=0.0,
        disable_episode_split=True,
        auto_fit_normalizer=False,
        max_episode_duration_seconds=0.75,
        include_max_episode_duration=False,
        verbose=False,
    )
    included = LeRobotDataset(
        dataset_path=str(task_path),
        split="train",
        val_ratio=0.0,
        disable_episode_split=True,
        auto_fit_normalizer=False,
        max_episode_duration_seconds=0.75,
        include_max_episode_duration=True,
        verbose=False,
    )

    assert len(excluded) == 0
    assert len(included) == 1


def test_fast_verify_index_uses_duration_filter_without_building_dataset(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)
    LeRobotDataset(
        dataset_path=str(task_path),
        split="train",
        val_ratio=0.0,
        disable_episode_split=True,
        auto_fit_normalizer=False,
        verbose=False,
    )
    source_root = task_path.parent
    config = {
        "data": {
            "dataset_paths": [
                {
                    "path": str(source_root),
                    "max_episode_duration_seconds": 0.75,
                    "include_max_episode_duration": False,
                }
            ]
        }
    }

    assert _can_use_fast_verify_index(config, ["train", "val"])
    assert list(_iter_fast_verify_records(config)) == []

    config["data"]["dataset_paths"][0]["include_max_episode_duration"] = True
    records = list(_iter_fast_verify_records(config))
    assert len(records) == 1
    assert records[0]["source_dataset_path"] == str(task_path.resolve())
    assert records[0]["episode_index"] == 0


def test_task_dataset_spawn_state_is_compact_and_lazy(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)
    dataset = TaskLeRobotDataset(
        dataset_path=str(task_path.parent),
        split="train",
        val_ratio=0.0,
        auto_fit_normalizer=False,
        compact_spawn_state=True,
        index_build_workers=1,
    )

    restored = pickle.loads(pickle.dumps(dataset))

    assert len(restored) == len(dataset) == 1
    assert restored.task_datasets == {}
    assert restored._compact_worker_state is True
    assert restored.episodes == (("task_demo", 0),)
    lazy_task = restored._get_worker_task_dataset("task_demo")
    assert len(lazy_task) == 1
    assert restored._get_worker_task_dataset("task_demo") is lazy_task


def test_parallel_normalizer_reader_matches_serial_order(tmp_path):
    task_paths = [
        _make_tiny_lerobot_task(tmp_path / "task_a"),
        _make_tiny_lerobot_task(tmp_path / "task_b"),
    ]

    serial = list(
        _iter_raw_blocks(
            task_paths,
            split="all",
            val_ratio=0.0,
            field="action",
            max_frames_per_task=2,
            read_workers=1,
        )
    )
    parallel = list(
        _iter_raw_blocks(
            task_paths,
            split="all",
            val_ratio=0.0,
            field="action",
            max_frames_per_task=2,
            read_workers=2,
        )
    )

    assert len(parallel) == len(serial)
    for (serial_values, serial_masks), (parallel_values, parallel_masks) in zip(
        serial, parallel
    ):
        np.testing.assert_array_equal(parallel_values, serial_values)
        np.testing.assert_array_equal(parallel_masks, serial_masks)


def test_temporal_vjepa_metadata_ignores_legacy_sparse_rate():
    temporal_cfg = _temporal_cfg()
    cached = build_vjepa_feature_metadata(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling=temporal_cfg,
        image_size=384,
        sparse_sample_rate=8,
        max_episode_frames=0,
        feature_format="pooled",
    )
    expected = build_vjepa_feature_metadata(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling=temporal_cfg,
        image_size=384,
        sparse_sample_rate=999,
        max_episode_frames=999,
        feature_format="pooled",
    )

    assert "sparse_sample_rate" not in expected
    assert "max_episode_frames" not in expected
    validate_vjepa_feature_metadata(cached, expected, strict=True)


def test_vjepa_metadata_ignores_action_sampling_and_nonvisual_mode():
    cached_temporal = {
        **_temporal_cfg(),
        "mode": "video_4fps_action_native",
    }
    expected_temporal = {
        **_temporal_cfg(),
        "mode": "video_action_target_fps",
        "action_fps": 20.0,
    }
    cached = build_vjepa_feature_metadata(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling=cached_temporal,
        image_size=384,
        feature_format="pooled",
    )
    expected = build_vjepa_feature_metadata(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling=expected_temporal,
        image_size=384,
        feature_format="pooled",
    )

    assert cached["temporal_sampling"] != expected["temporal_sampling"]
    assert cached["visual_temporal_sampling"] == expected["visual_temporal_sampling"]
    validate_vjepa_feature_metadata(cached, expected, strict=True)


def test_vjepa_metadata_still_rejects_visual_sampling_change():
    cached = build_vjepa_feature_metadata(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling=_temporal_cfg(),
        image_size=384,
        feature_format="pooled",
    )
    expected = build_vjepa_feature_metadata(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling={**_temporal_cfg(), "video_fps": 2.0},
        image_size=384,
        feature_format="pooled",
    )

    with pytest.raises(ValueError, match="visual_temporal_sampling"):
        validate_vjepa_feature_metadata(cached, expected, strict=True)


def test_visual_only_cache_identity_allows_action_schema_migration():
    cached = build_vjepa_feature_metadata(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling=_temporal_cfg(),
        image_size=384,
        feature_format="pooled",
        data_schema="d324_state_action_camera_v3",
        action_representation="absolute_d324",
    )
    expected = build_vjepa_feature_metadata(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling=_temporal_cfg(),
        image_size=384,
        feature_format="pooled",
        data_schema="d324_state_action_camera_v4",
        action_representation="absolute_d324",
    )

    with pytest.raises(ValueError, match="data_schema"):
        validate_vjepa_feature_metadata(cached, expected, strict=True)
    validate_vjepa_feature_metadata(
        cached,
        expected,
        strict=True,
        identity_policy="visual_only",
    )


def test_legacy_vjepa_metadata_still_checks_sparse_rate():
    temporal_cfg = dict(_temporal_cfg(), enabled=False)
    cached = build_vjepa_feature_metadata(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling=temporal_cfg,
        image_size=384,
        sparse_sample_rate=8,
        max_episode_frames=0,
        feature_format="pooled",
    )
    expected = build_vjepa_feature_metadata(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling=temporal_cfg,
        image_size=384,
        sparse_sample_rate=4,
        max_episode_frames=0,
        feature_format="pooled",
    )

    with pytest.raises(ValueError, match="sparse_sample_rate"):
        validate_vjepa_feature_metadata(cached, expected, strict=True)


def test_vjepa_metadata_checks_layer_aggregation_when_declared():
    temporal_cfg = _temporal_cfg()
    base_encoder = {
        "type": "vjepa2_1",
        "feature_source": "raw_video",
        "weights_path": "weights.pt",
        "checkpoint_key": "ema_encoder",
        "image_size": 384,
        "patch_size": 16,
        "tubelet_size": 2,
        "max_frames_per_forward": 64,
        "frames_per_forward_stride": 0,
    }
    cached = build_vjepa_feature_metadata(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling=temporal_cfg,
        image_size=384,
        feature_format="pooled",
        visual_encoder={
            **base_encoder,
            "layer_aggregation": {
                "enabled": True,
                "last_k": 1,
                "mode": "sum",
                "normalize_each_layer": True,
                "scale": "mean",
            },
        },
    )
    expected = build_vjepa_feature_metadata(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling=temporal_cfg,
        image_size=384,
        feature_format="pooled",
        visual_encoder={
            **base_encoder,
            "layer_aggregation": {
                "enabled": True,
                "last_k": 7,
                "mode": "sum",
                "normalize_each_layer": True,
                "scale": "mean",
            },
        },
    )

    with pytest.raises(ValueError, match="visual_encoder"):
        validate_vjepa_feature_metadata(cached, expected, strict=True)


def test_vjepa_metadata_accepts_legacy_encoder_without_file_identity():
    common = dict(
        dataset_path="dataset_a/task_demo",
        episode_index=0,
        camera_names=["first_person"],
        temporal_sampling=_temporal_cfg(),
        image_size=384,
        feature_format="pooled",
    )
    legacy_encoder = {
        "type": "vjepa2_1",
        "feature_source": "raw_video",
        "weights_path": "weights.pt",
    }
    cached = build_vjepa_feature_metadata(
        **common,
        visual_encoder=legacy_encoder,
    )
    expected = build_vjepa_feature_metadata(
        **common,
        visual_encoder={
            **legacy_encoder,
            "weights_file_identity": {
                "resolved_path": "/weights.pt",
                "exists": True,
                "size": 123,
            },
        },
    )

    validate_vjepa_feature_metadata(cached, expected, strict=True)

    incompatible = build_vjepa_feature_metadata(
        **common,
        visual_encoder={
            **expected["visual_encoder"],
            "weights_path": "different_weights.pt",
        },
    )
    with pytest.raises(ValueError, match="visual_encoder"):
        validate_vjepa_feature_metadata(cached, incompatible, strict=True)


def test_source_dataset_cache_layout_uses_dataset_local_dir(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)

    cache_path = vjepa_feature_cache_path(
        "vjepa_feature_cache",
        dataset_path=task_path,
        episode_index=3,
        feature_format="pooled",
        cache_layout="source_dataset",
    )

    assert (
        cache_path
        == task_path.resolve() / "vjepa_feature_cache" / "pooled" / "episode_000003.pt"
    )


def test_dataset_root_cache_layout_uses_parent_dataset_dir(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)

    cache_path = vjepa_feature_cache_path(
        "vjepa_feature_cache",
        dataset_path=task_path,
        episode_index=3,
        feature_format="pooled",
        cache_layout="dataset_root",
    )

    assert (
        cache_path
        == task_path.parent.resolve()
        / "vjepa_feature_cache"
        / "pooled"
        / source_dataset_slug(task_path)
        / "episode_000003.pt"
    )


def test_lerobot_dataset_errors_when_vjepa_cache_missing(tmp_path):
    task_path = _make_tiny_lerobot_task(tmp_path)

    dataset = LeRobotDataset(
        dataset_path=str(task_path),
        sparse_sample_rate=1,
        image_size=8,
        split="train",
        val_ratio=0.0,
        temporal_sampling=_temporal_cfg(),
        camera_names=["first_person", "wrist_left"],
        visual_feature_cache={
            "enabled": True,
            "cache_dir": str(tmp_path / "missing_cache"),
            "format": "pooled",
            "missing_policy": "error",
            "strict_metadata": True,
        },
        auto_fit_normalizer=False,
        verbose=False,
    )

    with pytest.raises(FileNotFoundError, match="缺少离线 V-JEPA 特征缓存"):
        _ = dataset[0]


def test_precompute_helpers_normalize_formats_and_manifest(tmp_path):
    assert normalize_feature_formats("both") == ["pooled", "unpooled"]
    assert normalize_batch_size("3") == 3
    with pytest.raises(ValueError, match="batch_size"):
        normalize_batch_size(0)

    metadata = {
        "source_dataset_path": str(tmp_path / "task_demo"),
        "source_dataset_slug": "processed__task_demo__abc",
        "episode_index": 7,
        "feature_shape": [2, 32, 144, 1024],
        "feature_dtype": "float16",
        "metadata_hash": "deadbeef",
    }

    record = build_manifest_record(
        split="train",
        cache_path=tmp_path / "cache.pt",
        metadata=metadata,
        feature_format="pooled",
    )
    assert record["split"] == "train"
    assert record["episode_index"] == 7
    assert record["feature_format"] == "pooled"
    assert record["metadata_hash"] == "deadbeef"


def test_precompute_dataset_specs_preserve_per_source_settings(tmp_path):
    root = tmp_path / "source"
    cfg = {
        "data": {
            "dataset_paths": [
                {
                    "name": "EgoDex",
                    "path": str(root),
                    "camera_names": ["first_person"],
                    "required_data_schema": "d324_state_action_camera_v4",
                    "statistics_path": "dataset/egodex.json",
                    "visual_feature_cache": {
                        "cache_dir": "egodex_cache",
                        "identity_policy": "visual_only",
                    },
                }
            ]
        }
    }

    specs = _dataset_specs(cfg)

    assert specs == [
        {
            "name": "EgoDex",
            "path": str(root.resolve()),
            "camera_names": ["first_person"],
            "required_data_schema": "d324_state_action_camera_v4",
            "statistics_path": "dataset/egodex.json",
            "visual_feature_cache": {
                "cache_dir": "egodex_cache",
                "identity_policy": "visual_only",
            },
            "task_filter": None,
        }
    ]


def test_precompute_cache_targets_use_per_source_cache_directory(tmp_path):
    dataset_root = tmp_path / "source"
    task = dataset_root / "task"
    record = {
        "source_dataset_path": str(task),
        "dataset_root_path": str(dataset_root),
        "episode_index": 4,
        "visual_feature_cache": {"cache_dir": "source_specific_cache"},
    }

    paths, manifest = _resolve_cache_targets(
        record,
        cache_dir="global_cache",
        feature_formats=["pooled"],
        cache_layout="dataset_root",
        manifest_name="manifest.jsonl",
    )

    assert str(paths["pooled"]).startswith(
        str(dataset_root / "source_specific_cache")
    )
    assert manifest == dataset_root / "source_specific_cache" / "manifest.jsonl"

def test_precompute_cache_content_detection_requires_non_empty_file(tmp_path):
    missing_path = tmp_path / "missing.pt"
    empty_path = tmp_path / "empty.pt"
    valid_path = tmp_path / "valid.pt"

    empty_path.touch()
    torch.save({"features": torch.ones(1)}, valid_path)

    assert not _cache_file_has_content(missing_path)
    assert not _cache_file_has_content(empty_path)
    assert _cache_file_has_content(valid_path)


def test_precompute_resume_filters_to_first_missing_cache(tmp_path):
    records = [
        {
            "source_dataset_path": str(tmp_path / "dataset" / f"task_{idx}"),
            "dataset_root_path": str(tmp_path / "dataset"),
            "episode_index": idx,
        }
        for idx in range(3)
    ]
    cache_kwargs = {
        "cache_dir": tmp_path / "cache",
        "feature_formats": ["pooled"],
        "cache_layout": "global",
        "manifest_name": "manifest.jsonl",
    }
    ready_paths, _ = _resolve_cache_targets(records[0], **cache_kwargs)
    ready_path = ready_paths["pooled"]
    ready_path.parent.mkdir(parents=True)
    torch.save({"features": torch.ones(1)}, ready_path)

    filtered, skipped, manifest_paths = _filter_records_for_resume(records, **cache_kwargs)

    assert skipped == 1
    assert filtered == records[1:]
    assert manifest_paths == {Path(cache_kwargs["cache_dir"]) / "manifest.jsonl"}


def test_precompute_resume_rejects_cache_with_different_identity(tmp_path):
    record = {
        "source_dataset_path": str(tmp_path / "dataset" / "task"),
        "dataset_root_path": str(tmp_path / "dataset"),
        "episode_index": 0,
    }
    cache_kwargs = {
        "cache_dir": tmp_path / "cache",
        "feature_formats": ["pooled"],
        "cache_layout": "global",
        "manifest_name": "manifest.jsonl",
    }
    paths, _ = _resolve_cache_targets(record, **cache_kwargs)
    cache_path = paths["pooled"]
    cache_path.parent.mkdir(parents=True)
    torch.save({"features": torch.ones(1)}, cache_path)
    _write_cache_identity(cache_path, "old-encoder")

    filtered, skipped, _ = _filter_records_for_resume(
        [record],
        **cache_kwargs,
        identity_for_record=lambda _: {"pooled": "new-encoder"},
    )

    assert skipped == 0
    assert filtered == [record]


def test_precompute_resume_accepts_matching_cache_identity(tmp_path):
    record = {
        "source_dataset_path": str(tmp_path / "dataset" / "task"),
        "dataset_root_path": str(tmp_path / "dataset"),
        "episode_index": 0,
    }
    cache_kwargs = {
        "cache_dir": tmp_path / "cache",
        "feature_formats": ["pooled"],
        "cache_layout": "global",
        "manifest_name": "manifest.jsonl",
    }
    paths, _ = _resolve_cache_targets(record, **cache_kwargs)
    cache_path = paths["pooled"]
    cache_path.parent.mkdir(parents=True)
    torch.save({"features": torch.ones(1)}, cache_path)
    _write_cache_identity(cache_path, "current-encoder")

    filtered, skipped, _ = _filter_records_for_resume(
        [record],
        **cache_kwargs,
        identity_for_record=lambda _: {"pooled": "current-encoder"},
    )

    assert skipped == 1
    assert filtered == []


def test_precompute_visual_only_reuses_cache_with_old_action_identity(tmp_path):
    dataset_path = tmp_path / "dataset" / "task"
    record = {
        "source_dataset_path": str(dataset_path),
        "episode_index": 0,
        "visual_feature_cache": {
            "identity_policy": "visual_only",
            "strict_metadata": True,
        },
    }
    temporal = {
        "enabled": True,
        "mode": "video_action_target_fps",
        "video_fps": 4.0,
        "action_fps": 30.0,
        "max_video_frames": 4,
        "window_action_frames": 30,
        "window_stride": 30,
        "enumerate_windows": True,
        "random_window": False,
        "source_fps_fallback": 30.0,
    }

    def metadata(action_normalizer):
        return build_vjepa_feature_metadata(
            dataset_path=dataset_path,
            episode_index=0,
            camera_names=["first_person"],
            temporal_sampling=temporal,
            image_size=384,
            feature_format="pooled",
            visual_encoder={"type": "vjepa2_1", "weights": "same"},
            visual_token_pooling={"spatial_grid": 8},
            action_normalizer=action_normalizer,
            window_start=0,
            window_end=30,
            sampled_frame_indices=[0, 7, 15, 22],
        )

    old_metadata = metadata(
        {"representation": "dexjoco_native44", "statistics_sha256": "old"}
    )
    expected_metadata = metadata(None)
    cache_path = tmp_path / "cache" / "pooled" / "episode_000000_start_000000.pt"
    cache_path.parent.mkdir(parents=True)
    torch.save({"features": torch.ones(1), "metadata": old_metadata}, cache_path)
    _write_cache_identity(cache_path, old_metadata["metadata_hash"])

    ready = _cache_targets_ready_with_policy(
        record,
        {"pooled": cache_path},
        {"pooled": expected_metadata["metadata_hash"]},
        expected_metadata_for_record=lambda _record, _fmt: expected_metadata,
        compatibility_cache={},
    )

    assert ready is True


def test_precompute_visual_only_rejects_different_visual_sampling(tmp_path):
    dataset_path = tmp_path / "dataset" / "task"
    record = {
        "source_dataset_path": str(dataset_path),
        "episode_index": 0,
        "visual_feature_cache": {"identity_policy": "visual_only"},
    }
    base = {
        "enabled": True,
        "mode": "video_action_target_fps",
        "action_fps": 30.0,
        "max_video_frames": 4,
        "window_action_frames": 30,
        "window_stride": 30,
        "enumerate_windows": True,
        "random_window": False,
        "source_fps_fallback": 30.0,
    }

    def metadata(video_fps):
        return build_vjepa_feature_metadata(
            dataset_path=dataset_path,
            episode_index=0,
            camera_names=["first_person"],
            temporal_sampling={**base, "video_fps": video_fps},
            image_size=384,
            feature_format="pooled",
            visual_encoder={"type": "vjepa2_1", "weights": "same"},
            visual_token_pooling={"spatial_grid": 8},
            window_start=0,
            window_end=30,
            sampled_frame_indices=[0, 7, 15, 22],
        )

    cached_metadata = metadata(4.0)
    expected_metadata = metadata(2.0)
    cache_path = tmp_path / "cache" / "pooled" / "episode_000000_start_000000.pt"
    cache_path.parent.mkdir(parents=True)
    torch.save({"features": torch.ones(1), "metadata": cached_metadata}, cache_path)
    _write_cache_identity(cache_path, cached_metadata["metadata_hash"])

    ready = _cache_targets_ready_with_policy(
        record,
        {"pooled": cache_path},
        {"pooled": expected_metadata["metadata_hash"]},
        expected_metadata_for_record=lambda _record, _fmt: expected_metadata,
        compatibility_cache={},
    )

    assert ready is False


def test_precompute_resume_binary_searches_contiguous_prefix(tmp_path, monkeypatch):
    records = [
        {
            "source_dataset_path": str(tmp_path / "dataset" / "task"),
            "dataset_root_path": str(tmp_path / "dataset"),
            "episode_index": index,
        }
        for index in range(1024)
    ]
    checks = []

    def fake_ready(path, *, expected_identity=None):
        episode_index = int(Path(path).stem.split("_")[-1])
        checks.append(episode_index)
        return episode_index < 700

    monkeypatch.setattr(
        "scripts.precompute_vjepa_features._cache_file_has_content",
        fake_ready,
    )
    filtered, skipped, _ = _filter_records_for_resume(
        records,
        cache_dir=tmp_path / "cache",
        feature_formats=["pooled"],
        cache_layout="global",
        manifest_name="manifest.jsonl",
        binary_search=True,
    )

    assert skipped == 700
    assert filtered == records[700:]
    assert len(checks) <= 11


def test_precompute_range_batch_sampler_is_lazy_and_contiguous():
    sampler = _RangeBatchSampler(700, 710, 4)

    assert len(sampler) == 3
    assert list(sampler) == [[700, 701, 702, 703], [704, 705, 706, 707], [708, 709]]


def test_precompute_decode_chunks_merge_into_large_inference_batches():
    def chunk(start: int, rows: int):
        indices = list(range(start, start + rows))
        return (
            indices,
            torch.full((rows, 4, 1, 3, 2, 2), float(start)),
            torch.ones(rows, 4, dtype=torch.bool),
            torch.ones(rows, 1, dtype=torch.bool),
            [4] * rows,
            [[0, 1, 2, 3] for _ in range(rows)],
        )

    merged = list(
        _merge_precompute_chunks(
            [chunk(0, 2), chunk(2, 2), chunk(4, 2)],
            target_batch_size=4,
        )
    )

    assert [len(batch[0]) for batch in merged] == [4, 2]
    assert merged[0][0] == [0, 1, 2, 3]
    assert merged[0][1].shape == (4, 4, 1, 3, 2, 2)
    assert merged[1][0] == [4, 5]


def test_direct_video_precompute_groups_adjacent_windows_into_one_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    video_path = (
        tmp_path
        / "videos/chunk-000/observation.images.first_person/file-000000.mp4"
    )
    video_path.parent.mkdir(parents=True)
    video_path.touch()
    calls: list[list[int]] = []

    class Decoded:
        def __init__(self, values):
            self.values = values

        def asnumpy(self):
            return self.values

    class FakeReader:
        def __init__(self, *_args, **_kwargs):
            pass

        def __len__(self):
            return 10

        def get_batch(self, indices):
            calls.append(list(indices))
            frames = np.stack(
                [np.full((4, 4, 3), index, dtype=np.uint8) for index in indices]
            )
            return Decoded(frames)

    monkeypatch.setattr("scripts.precompute_vjepa_features.VideoReader", FakeReader)
    records = [
        {
            "source_dataset_path": str(tmp_path),
            "episode_index": 0,
            "camera_names": ["first_person"],
            # Conventional metadata may carry only a basename; it must not be
            # mistaken for an external virtual-video path.
            "video_file": "file-000000.mp4",
            "sampled_frame_indices": sampled,
        }
        for sampled in ([0, 1, 2, 3], [1, 2, 3, 4])
    ]
    dataset = _DirectVideoPrecomputeDataset(
        records,
        image_size=4,
        video_decode_threads=1,
    )

    decoded = dataset.__getitems__([0, 1])

    assert calls == [[0, 1, 2, 3, 4]]
    assert [item[0] for item in decoded] == [0, 1]
    assert decoded[0][1]["demo_vision_features"].shape == (4, 1, 3, 4, 4)
    assert decoded[1][1]["sampled_video_indices"] == [1, 2, 3, 4]


def test_direct_video_precompute_reads_virtual_segment_from_parent_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    parent_video = tmp_path / "parent.mp4"
    parent_video.touch()
    calls: list[list[int]] = []

    class Decoded:
        def __init__(self, values):
            self.values = values

        def asnumpy(self):
            return self.values

    class FakeReader:
        def __init__(self, path, **_kwargs):
            assert Path(path) == parent_video

        def __len__(self):
            return 1000

        def get_batch(self, indices):
            calls.append(list(indices))
            frames = np.stack(
                [
                    np.full((4, 4, 3), index % 256, dtype=np.uint8)
                    for index in indices
                ]
            )
            return Decoded(frames)

    monkeypatch.setattr("scripts.precompute_vjepa_features.VideoReader", FakeReader)
    dataset = _DirectVideoPrecomputeDataset(
        [
            {
                "source_dataset_path": str(tmp_path / "virtual_task"),
                "episode_index": 7,
                "camera_names": ["first_person"],
                "video_file": str(parent_video),
                "video_start_frame": 249,
                "video_end_frame": 339,
                # V3 samples four 4-FPS frames from one 30-frame/1-second window.
                "sampled_frame_indices": [0, 7, 15, 22],
            }
        ],
        image_size=4,
        video_decode_threads=1,
    )

    decoded = dataset.__getitems__([0])

    assert calls == [[249, 256, 264, 271]]
    assert decoded[0][1]["sampled_video_indices"] == [0, 7, 15, 22]


def test_direct_video_precompute_preserves_missing_camera_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    for camera_name in ("first_person", "wrist_right"):
        video_path = (
            tmp_path
            / f"videos/chunk-000/observation.images.{camera_name}/file-000000.mp4"
        )
        video_path.parent.mkdir(parents=True)
        video_path.touch()

    class Decoded:
        def __init__(self, values):
            self.values = values

        def asnumpy(self):
            return self.values

    class FakeReader:
        def __init__(self, *_args, **_kwargs):
            pass

        def __len__(self):
            return 10

        def get_batch(self, indices):
            return Decoded(
                np.stack(
                    [np.full((4, 4, 3), index + 1, dtype=np.uint8) for index in indices]
                )
            )

    monkeypatch.setattr("scripts.precompute_vjepa_features.VideoReader", FakeReader)
    dataset = _DirectVideoPrecomputeDataset(
        [
            {
                "source_dataset_path": str(tmp_path),
                "episode_index": 0,
                "camera_names": ["first_person", "wrist_left", "wrist_right"],
                "video_file": "file-000000.mp4",
                "sampled_frame_indices": [0, 1],
            }
        ],
        image_size=4,
        video_decode_threads=1,
    )

    sample = dataset[0][1]

    assert sample["demo_vision_features"].shape == (2, 3, 3, 4, 4)
    assert sample["camera_valid_mask"].tolist() == [True, False, True]
    assert torch.count_nonzero(sample["demo_vision_features"][:, 1]) == 0


def test_direct_video_precompute_rejects_episode_with_no_available_camera(tmp_path: Path):
    dataset = _DirectVideoPrecomputeDataset(
        [
            {
                "source_dataset_path": str(tmp_path),
                "episode_index": 9,
                "camera_names": ["first_person", "wrist_left", "wrist_right"],
                "sampled_frame_indices": [0, 1],
            }
        ],
        image_size=4,
        video_decode_threads=1,
    )

    with pytest.raises(FileNotFoundError, match="all configured camera videos are missing"):
        dataset[0]


def test_visual_encoder_metadata_detects_checkpoint_replaced_in_place(tmp_path):
    weights_path = tmp_path / "encoder.pt"
    weights_path.write_bytes(b"old-weights")
    visual_cfg = {"type": "vjepa2_1", "weights_path": str(weights_path)}
    before = visual_encoder_metadata(visual_cfg, project_root=PROJECT_ROOT)

    previous_mtime_ns = weights_path.stat().st_mtime_ns
    replacement_path = tmp_path / "replacement.pt"
    replacement_path.write_bytes(b"new-weights")
    # Even if a deployment tool preserves path, size and mtime, ctime/inode
    # identity must still invalidate features generated by the previous file.
    os.utime(replacement_path, ns=(previous_mtime_ns, previous_mtime_ns))
    os.replace(replacement_path, weights_path)
    after = visual_encoder_metadata(visual_cfg, project_root=PROJECT_ROOT)

    assert before["weights_path"] == after["weights_path"]
    assert before["weights_file_identity"] != after["weights_file_identity"]


def test_vjepa_cache_namespace_reuses_directory_after_a_b_a_switch(tmp_path):
    weights_a = tmp_path / "encoder_a.pt"
    weights_b = tmp_path / "encoder_b.pt"
    weights_a.write_bytes(b"encoder-a")
    weights_b.write_bytes(b"encoder-b")

    def normalized_cache(weights_path: Path):
        encoder = visual_encoder_metadata(
            {"type": "vjepa2_1", "weights_path": str(weights_path)},
            project_root=PROJECT_ROOT,
        )
        return normalize_visual_feature_cache_config(
            {
                "enabled": True,
                "cache_dir": tmp_path / "cache",
                "visual_encoder": encoder,
            },
            project_root=PROJECT_ROOT,
        )

    cache_a_first = normalized_cache(weights_a)
    cache_b = normalized_cache(weights_b)
    cache_a_again = normalized_cache(weights_a)

    assert cache_a_first["cache_dir"] == cache_a_again["cache_dir"]
    assert cache_a_first["cache_namespace"] == cache_a_again["cache_namespace"]
    assert cache_a_first["cache_dir"] != cache_b["cache_dir"]
    assert cache_a_first["cache_dir"].parent.name == "by_encoder"


def test_precompute_collates_raw_video_batch_with_padding_and_masks():
    samples = [
        {
            "demo_vision_features": torch.ones(2, 2, 3, 4, 4, dtype=torch.uint8),
            "camera_valid_mask": torch.tensor([True, False]),
        },
        {
            "demo_vision_features": torch.full((3, 1, 3, 4, 4), 2, dtype=torch.uint8),
        },
    ]

    video, frame_validity, camera_validity, frame_counts = _collate_raw_video_batch(samples)

    assert video.shape == (2, 3, 2, 3, 4, 4)
    assert frame_validity.tolist() == [[True, True, False], [True, True, True]]
    assert camera_validity.tolist() == [[True, False], [True, False]]
    assert frame_counts == [2, 3]
    assert torch.count_nonzero(video[0, 2]) == 0


def test_precompute_temporal_padding_returns_per_sample_token_masks():
    features = torch.ones(2, 2, 2, 4, 6)

    padded, mask = _pad_temporal_tokens(
        features,
        target_tokens=4,
        frame_counts=[2, 3],
        tubelet_size=2,
    )

    assert padded.shape == (2, 2, 4, 4, 6)
    assert mask.tolist() == [[True, False, False, False], [True, True, False, False]]
    assert torch.count_nonzero(padded[:, :, 2:]) == 0


def test_precompute_trims_only_trailing_invalid_camera_slots_and_compacts_storage():
    features = torch.arange(4 * 2 * 1 * 3, dtype=torch.float16).reshape(4, 2, 1, 3)

    trimmed, valid, trimmed_count = _trim_invalid_camera_tail(
        features,
        torch.tensor([True, False, True, False]),
    )
    assert trimmed.shape == (3, 2, 1, 3)
    assert valid.tolist() == [True, False, True]
    assert trimmed_count == 1
    assert torch.equal(trimmed[2], features[2])

    single, valid_single, trimmed_count = _trim_invalid_camera_tail(
        features,
        torch.tensor([True, False, False, False]),
    )
    assert single.shape == (1, 2, 1, 3)
    assert valid_single.tolist() == [True]
    assert trimmed_count == 3

    empty, valid_empty, trimmed_count = _trim_invalid_camera_tail(
        features,
        torch.tensor([False, False, False, False]),
    )
    assert empty.shape == (1, 2, 1, 3)
    assert valid_empty.tolist() == [False]
    assert trimmed_count == 3

    view = features[:1]
    compact = _compact_cpu_tensor(view)
    assert compact.untyped_storage().nbytes() == compact.numel() * compact.element_size()


def _cached_vjepa_sample(
    *,
    vision_len: int,
    action_len: int,
    camera_valid_mask: list[bool],
    value: float,
    valid_vision_len: int | None = None,
) -> dict:
    action_dim = 4
    vision_mask = torch.zeros(vision_len, dtype=torch.bool)
    vision_mask[: int(valid_vision_len if valid_vision_len is not None else vision_len)] = True
    return {
        "visual_feature_kind": "vjepa_precomputed",
        "demo_vision_features": torch.full((2, vision_len, 4, 6), value),
        "vision_attention_mask": vision_mask,
        "camera_valid_mask": torch.tensor(camera_valid_mask, dtype=torch.bool),
        "demo_action": torch.full((action_len, action_dim), value),
        "valid_mask": torch.ones(action_len, action_dim),
        "raw_action_abs": torch.full((action_len, action_dim), value),
        "action_rel": torch.full((action_len, action_dim), value),
        "action_norm": torch.full((action_len, action_dim), value),
        "anchor_state": torch.zeros(action_dim),
        "episode_length": action_len,
        "original_episode_length": action_len,
        "sampled_video_length": vision_len,
        "sampled_action_length": action_len,
        "source_fps": 30.0,
        "episode_index": int(value),
    }


def test_segment_packing_outputs_fixed_shapes_and_aligned_boundaries():
    cfg = SegmentPackingConfig(
        enabled=True,
        visual_token_capacity=5,
        action_frame_capacity=12,
        max_segments_per_pack=3,
        packs_per_microbatch=1,
        t_patch=4,
    )
    packed = pack_cached_vjepa_segments(
        [
            _cached_vjepa_sample(vision_len=2, action_len=3, camera_valid_mask=[True, False], value=1.0),
            _cached_vjepa_sample(vision_len=3, action_len=5, camera_valid_mask=[False, True], value=2.0),
        ],
        cfg,
    )

    assert packed["demo_vision_features"].shape == (2, 5, 4, 6)
    assert packed["demo_action"].shape == (12, 4)
    assert packed["valid_mask"].shape == (12, 4)
    assert packed["vision_segment_ids"].tolist() == [0, 0, 1, 1, 1]
    assert packed["vision_local_time_ids"].tolist() == [0, 1, 0, 1, 2]
    assert packed["action_segment_ids"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    assert packed["action_local_time_ids"].tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7]
    assert packed["attention_mask"].tolist() == [
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        False,
    ]
    assert packed["segment_camera_valid_mask"].tolist()[:2] == [[True, False], [False, True]]
    assert packed["camera_valid_mask"].tolist() == [True, True]
    assert packed["batch_video_length_ratio"].item() == pytest.approx(3.0 / 2.0)
    assert packed["batch_action_length_ratio"].item() == pytest.approx(5.0 / 3.0)


def test_segment_packing_ignores_padded_cached_vjepa_tokens():
    cfg = SegmentPackingConfig(
        enabled=True,
        visual_token_capacity=64,
        action_frame_capacity=64,
        max_segments_per_pack=2,
        packs_per_microbatch=1,
        t_patch=4,
    )
    packed = pack_cached_vjepa_segments(
        [
            _cached_vjepa_sample(
                vision_len=64,
                valid_vision_len=32,
                action_len=16,
                camera_valid_mask=[True, False],
                value=1.0,
            ),
            _cached_vjepa_sample(
                vision_len=64,
                valid_vision_len=32,
                action_len=16,
                camera_valid_mask=[False, True],
                value=2.0,
            ),
        ],
        cfg,
    )

    assert packed["vision_attention_mask"].sum().item() == 64
    assert packed["segment_visual_start"].tolist()[:2] == [0, 32]
    assert packed["segment_visual_length"].tolist()[:2] == [32, 32]
    assert packed["vision_segment_ids"].tolist() == [0] * 32 + [1] * 32
    assert packed["vision_local_time_ids"].tolist() == list(range(32)) + list(range(32))


def test_packed_segment_collator_reduces_runtime_metrics_to_scalars():
    cfg = SegmentPackingConfig(
        enabled=True,
        visual_token_capacity=6,
        action_frame_capacity=12,
        max_segments_per_pack=2,
        packs_per_microbatch=2,
        t_patch=4,
    )
    first = pack_cached_vjepa_segments(
        [
            _cached_vjepa_sample(vision_len=2, action_len=3, camera_valid_mask=[True, False], value=1.0),
            _cached_vjepa_sample(vision_len=4, action_len=5, camera_valid_mask=[False, True], value=2.0),
        ],
        cfg,
    )
    second = pack_cached_vjepa_segments(
        [_cached_vjepa_sample(vision_len=3, action_len=7, camera_valid_mask=[True, True], value=3.0)],
        cfg,
    )

    batch = DataCollatorForPackedSegments()([first, second])

    assert batch["sample_count"].item() == 3
    assert batch["batch_padded_video_frames"].item() == 12
    assert batch["batch_padded_action_frames"].item() == 24
    assert batch["batch_video_length_ratio"].shape == torch.Size([])
    assert batch["batch_action_length_ratio"].shape == torch.Size([])
    assert batch["vision_frame_utilization"].shape == torch.Size([])
    assert batch["batch_video_length_ratio"].item() == pytest.approx(2.0)
    assert batch["batch_action_length_ratio"].item() == pytest.approx(7.0 / 3.0)
