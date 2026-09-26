from __future__ import annotations

import sys
from pathlib import Path
from types import MethodType

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.packing import (
    AccumulationBalancedBatchSampler,
    FixedSizeBatchSampler,
    PaddedBudgetPackBatchSampler,
)
from dataset.lerobot_dataset import LeRobotDataset
from dataset.temporal_sampling import (
    build_temporal_sampling_plan,
    normalize_temporal_sampling_config,
)
from models.v2.losses import temporal_smooth_loss
from models.v2.vjepa2 import FrozenVJEPA2VideoEncoder


def _cfg(*, mode: str = "video_4fps_action_native", video_fps: float = 4.0) -> dict:
    return {
        "enabled": True,
        "mode": mode,
        "video_fps": video_fps,
        "max_video_frames": 64,
        "source_fps_fallback": 30.0,
    }


def test_disabled_stage2_options_do_not_churn_normalized_cache_config():
    implicit = normalize_temporal_sampling_config(_cfg())
    explicit = normalize_temporal_sampling_config(
        {
            **_cfg(),
            "causal_visual_context": False,
            "allow_action_upsampling": False,
        }
    )

    assert explicit == implicit
    assert "causal_visual_context" not in explicit
    assert "allow_action_upsampling" not in explicit


def test_enabled_stage2_options_remain_in_normalized_config():
    normalized = normalize_temporal_sampling_config(
        {
            **_cfg(),
            "causal_visual_context": True,
            "allow_action_upsampling": True,
        }
    )

    assert normalized["causal_visual_context"] is True
    assert normalized["allow_action_upsampling"] is True


def test_independent_action_target_fps_resamples_short_and_caps_long_actions():
    config = {
        **_cfg(mode="video_action_target_fps", video_fps=2.0),
        "action_fps": 20.0,
    }
    short = build_temporal_sampling_plan(
        num_frames=300,
        config=config,
        metadata_fps=30.0,
    )
    assert not short.is_long
    assert short.video_indices.size == 20
    assert short.action_indices.size == 200
    assert short.max_duration_seconds == 32.0
    assert short.max_action_frames == 640
    assert short.action_fps == 20.0
    assert np.all(np.diff(short.action_indices) > 0)

    long = build_temporal_sampling_plan(
        num_frames=1200,
        config=config,
        metadata_fps=30.0,
    )
    assert long.is_long
    assert long.video_indices.size == 64
    assert long.action_indices.size == 640
    assert long.action_indices[0] == 0
    assert long.action_indices[-1] == 1199


def test_action_target_fps_is_required_and_must_be_positive():
    with np.testing.assert_raises_regex(ValueError, "action_fps is required"):
        build_temporal_sampling_plan(
            num_frames=30,
            config=_cfg(mode="video_action_target_fps"),
            metadata_fps=30.0,
        )


def test_one_second_native44_block_has_thirty_actions_and_four_video_frames():
    plan = build_temporal_sampling_plan(
        num_frames=30,
        config={
            "enabled": True,
            "mode": "video_action_target_fps",
            "video_fps": 4.0,
            "action_fps": 30.0,
            "max_video_frames": 4,
            "source_fps_fallback": 30.0,
            "window_action_frames": 30,
            "random_window": True,
        },
        metadata_fps=30.0,
    )

    assert plan.duration_seconds == 1.0
    assert plan.action_indices.tolist() == list(range(30))
    assert plan.video_indices.size == 4
    assert plan.video_indices.tolist() == [0, 7, 15, 22]

    with np.testing.assert_raises_regex(ValueError, "action_fps must be > 0"):
        build_temporal_sampling_plan(
            num_frames=30,
            config={**_cfg(mode="video_action_target_fps"), "action_fps": 0},
            metadata_fps=30.0,
        )


def test_explicit_windows_cover_every_valid_start_without_reusing_short_episodes():
    dataset = object.__new__(LeRobotDataset)
    dataset.temporal_sampling = normalize_temporal_sampling_config(
        {
            "enabled": True,
            "mode": "video_action_target_fps",
            "video_fps": 4.0,
            "action_fps": 30.0,
            "window_action_frames": 30,
            "enumerate_windows": True,
            "window_stride": 1,
        }
    )
    dataset.verbose = False
    episodes = [
        {"episode_index": 3, "num_frames": 32},
        {"episode_index": 4, "num_frames": 29},
    ]

    windows = dataset._expand_temporal_windows(episodes)

    assert [(item["window_start"], item["window_end"]) for item in windows] == [
        (0, 30),
        (1, 31),
        (2, 32),
    ]
    assert all(item["episode_index"] == 3 for item in windows)


def test_non_overlapping_windows_drop_incomplete_tail():
    dataset = object.__new__(LeRobotDataset)
    dataset.temporal_sampling = normalize_temporal_sampling_config(
        {
            "enabled": True,
            "mode": "video_action_target_fps",
            "video_fps": 4.0,
            "action_fps": 30.0,
            "window_action_frames": 30,
            "enumerate_windows": True,
            "window_stride": 30,
        }
    )
    dataset.verbose = False

    windows = dataset._expand_temporal_windows(
        [{"episode_index": 9, "num_frames": 61}]
    )

    assert [(item["window_start"], item["window_end"]) for item in windows] == [
        (0, 30),
        (30, 60),
    ]


def test_mixed_fps_window_enumeration_uses_source_frame_units():
    dataset = object.__new__(LeRobotDataset)
    dataset.temporal_sampling = normalize_temporal_sampling_config({
        "enabled": True,
        "mode": "video_action_target_fps",
        "video_fps": 4.0,
        "action_fps": 30.0,
        "max_video_frames": 2,
        "window_action_frames": 30,
        "window_duration_seconds": 1.0,
        "enumerate_windows": True,
        "window_stride": 30,
        "allow_action_upsampling": True,
        "causal_visual_context": True,
        "source_fps_fallback": 15.0,
    })
    dataset.meta_info = {"fps": 15.0}
    dataset.lazy_temporal_windows = False
    dataset.verbose = False
    windows = dataset._expand_temporal_windows([
        {"episode_index": 1, "num_frames": 15},
        {"episode_index": 2, "num_frames": 30},
    ])
    assert [(item["episode_index"], item["window_start"], item["window_end"]) for item in windows] == [
        (1, 0, 15),
        (2, 0, 15),
        (2, 15, 30),
    ]


def test_native_sampling_keeps_short_actions_and_caps_long_actions():
    short = build_temporal_sampling_plan(
        num_frames=300,
        config=_cfg(),
        metadata_fps=30.0,
    )
    assert not short.is_long
    assert short.video_indices.size == 40
    assert short.action_indices.size == 300
    assert short.max_duration_seconds == 16.0
    assert short.max_action_frames == 480

    long = build_temporal_sampling_plan(
        num_frames=600,
        config=_cfg(),
        metadata_fps=30.0,
    )
    assert long.is_long
    assert long.video_indices.size == 64
    assert long.action_indices.size == 480
    assert long.video_indices[0] == 0
    assert long.video_indices[-1] == 599
    assert long.action_indices[0] == 0
    assert long.action_indices[-1] == 599


def test_aligned_sampling_uses_shared_indices():
    plan = build_temporal_sampling_plan(
        num_frames=300,
        config=_cfg(mode="aligned_4fps"),
        metadata_fps=30.0,
    )
    assert plan.video_indices.size == 40
    np.testing.assert_array_equal(plan.action_indices, plan.video_indices)


def test_dynamic_duration_changes_with_video_fps():
    plan = build_temporal_sampling_plan(
        num_frames=300,
        config=_cfg(video_fps=8.0),
        metadata_fps=30.0,
    )
    assert plan.max_duration_seconds == 8.0
    assert plan.is_long
    assert plan.video_indices.size == 64
    assert plan.action_indices.size == 240


def test_timestamp_fps_has_priority_and_irregular_timeline_is_supported():
    timestamps = np.asarray([0.0, 0.10, 0.21, 0.31, 0.40, 0.51, 0.61, 0.70, 0.81, 0.91])
    plan = build_temporal_sampling_plan(
        num_frames=len(timestamps),
        config=_cfg(),
        timestamps=timestamps,
        metadata_fps=30.0,
    )
    assert 9.0 < plan.source_fps < 11.0
    assert plan.video_indices.size == 5
    assert np.all(np.diff(plan.video_indices) > 0)


def test_padded_budget_pack_sampler_covers_each_sample_once():
    lengths = [
        {"video_frames": 16, "action_frames": 120, "source_fps": 30.0},
        {"video_frames": 16, "action_frames": 120, "source_fps": 30.0},
        {"video_frames": 32, "action_frames": 240, "source_fps": 30.0},
        {"video_frames": 64, "action_frames": 480, "source_fps": 30.0},
        {"video_frames": 8, "action_frames": 60, "source_fps": 30.0},
    ]
    sampler = PaddedBudgetPackBatchSampler(
        lengths,
        target_padded_packs=1.0,
        max_video_frames=64,
        target_video_fps=4.0,
        shuffle=True,
        bucket_size_multiplier=10,
        max_length_ratio=4.0,
        max_samples_per_batch=4,
        seed=7,
    )
    batches = list(iter(sampler))
    flattened = [index for batch in batches for index in batch]
    assert sorted(flattened) == list(range(len(lengths)))
    assert len(flattened) == len(set(flattened))
    for batch in batches:
        video_costs = [
            float(lengths[index]["video_frames"]) / 64.0
            for index in batch
        ]
        action_costs = [
            float(lengths[index]["action_frames"])
            / float(lengths[index]["source_fps"])
            * 4.0
            / 64.0
            for index in batch
        ]
        assert len(batch) * max(video_costs) <= 1.0 + 1e-6
        assert len(batch) * max(action_costs) <= 1.0 + 1e-6

    sampler.set_epoch(3)
    epoch_three_a = list(iter(sampler))
    sampler.set_epoch(3)
    epoch_three_b = list(iter(sampler))
    assert epoch_three_a == epoch_three_b


def test_padded_budget_pack_uses_sampled_action_fps_when_available():
    sampler = PaddedBudgetPackBatchSampler(
        [
            {
                "video_frames": 20,
                "action_frames": 200,
                "source_fps": 30.0,
                "action_fps": 20.0,
            }
        ],
        target_padded_packs=1.0,
        max_video_frames=64,
        target_video_fps=2.0,
        shuffle=False,
    )
    video_cost, action_cost, primary_cost = sampler._costs(0)
    assert video_cost == 20.0 / 64.0
    assert action_cost == 20.0 / 64.0
    assert primary_cost == 20.0 / 64.0


def test_accumulation_balanced_sampler_mixes_short_and_long_microbatches():
    lengths = [
        {"video_frames": 8, "action_frames": 60, "source_fps": 30.0, "dataset_name": "A"},
        {"video_frames": 10, "action_frames": 75, "source_fps": 30.0, "dataset_name": "A"},
        {"video_frames": 12, "action_frames": 90, "source_fps": 30.0, "dataset_name": "B"},
        {"video_frames": 14, "action_frames": 105, "source_fps": 30.0, "dataset_name": "B"},
        {"video_frames": 50, "action_frames": 375, "source_fps": 30.0, "dataset_name": "A"},
        {"video_frames": 52, "action_frames": 390, "source_fps": 30.0, "dataset_name": "A"},
        {"video_frames": 54, "action_frames": 405, "source_fps": 30.0, "dataset_name": "B"},
        {"video_frames": 56, "action_frames": 420, "source_fps": 30.0, "dataset_name": "B"},
    ]
    base_sampler = FixedSizeBatchSampler(
        len(lengths),
        batch_size=1,
        drop_last=False,
        shuffle=False,
    )
    sampler = AccumulationBalancedBatchSampler(
        base_sampler,
        lengths,
        grad_accum_steps=4,
        max_video_frames=64,
        target_video_fps=4.0,
        shuffle=False,
        length_bins=2,
        balance_keys=["dataset_name"],
    )

    batches = list(iter(sampler))
    flattened = [index for batch in batches for index in batch]
    assert sorted(flattened) == list(range(len(lengths)))

    for start in range(0, len(batches), 4):
        group = batches[start : start + 4]
        scores = [lengths[batch[0]]["video_frames"] for batch in group]
        assert any(score < 50 for score in scores)
        assert any(score >= 50 for score in scores)


def test_accumulation_balanced_sampler_prefers_source_diversity():
    lengths = [
        {"episode_length": 1, "dataset_name": "A", "task_id": "t1"},
        {"episode_length": 2, "dataset_name": "A", "task_id": "t2"},
        {"episode_length": 3, "dataset_name": "B", "task_id": "t1"},
        {"episode_length": 4, "dataset_name": "B", "task_id": "t2"},
        {"episode_length": 101, "dataset_name": "A", "task_id": "t1"},
        {"episode_length": 102, "dataset_name": "A", "task_id": "t2"},
        {"episode_length": 103, "dataset_name": "B", "task_id": "t1"},
        {"episode_length": 104, "dataset_name": "B", "task_id": "t2"},
    ]
    base_sampler = FixedSizeBatchSampler(
        len(lengths),
        batch_size=1,
        drop_last=False,
        shuffle=False,
    )
    sampler = AccumulationBalancedBatchSampler(
        base_sampler,
        lengths,
        grad_accum_steps=4,
        shuffle=False,
        length_bins=2,
        balance_keys=["dataset_name", "task_id"],
    )

    batches = list(iter(sampler))
    first_update = [batch[0] for batch in batches[:4]]
    datasets = {lengths[index]["dataset_name"] for index in first_update}
    tasks = {lengths[index]["task_id"] for index in first_update}
    assert datasets == {"A", "B"}
    assert tasks == {"t1", "t2"}


def test_vjepa_variable_length_forward_never_encodes_padding_frames():
    encoder = FrozenVJEPA2VideoEncoder.__new__(FrozenVJEPA2VideoEncoder)
    encoder.tubelet_size = 1
    encoder.max_frames_per_forward = 0
    encoder.frames_per_forward_stride = 0
    seen_lengths = []

    def fake_preprocess(self, video, frame_validity=None):
        seen_lengths.append(int(video.shape[1]))
        return video.float()

    def fake_encode(self, x):
        return x[..., :1].reshape(x.shape[0], x.shape[1], 1, 1)

    encoder._preprocess = MethodType(fake_preprocess, encoder)
    encoder._encode_preprocessed = MethodType(fake_encode, encoder)

    video = torch.arange(8, dtype=torch.float32).reshape(2, 4, 1, 1, 1)
    validity = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, True],
        ]
    )
    out = FrozenVJEPA2VideoEncoder.forward(
        encoder,
        video,
        frame_validity=validity,
    )

    assert sorted(seen_lengths) == [2, 4]
    assert out.shape == (2, 4, 1, 1)
    assert torch.equal(out[0, 2:], torch.zeros_like(out[0, 2:]))


def test_vjepa_multicamera_forward_skips_invalid_cameras():
    encoder = FrozenVJEPA2VideoEncoder.__new__(FrozenVJEPA2VideoEncoder)
    encoder.tubelet_size = 1
    encoder.max_frames_per_forward = 0
    encoder.frames_per_forward_stride = 0
    seen_batch_sizes = []

    def fake_preprocess(self, video, frame_validity=None):
        seen_batch_sizes.append(int(video.shape[0]))
        return video.float()

    def fake_encode(self, x):
        return x[:, :, :1, 0, 0].unsqueeze(-1)

    encoder._preprocess = MethodType(fake_preprocess, encoder)
    encoder._encode_preprocessed = MethodType(fake_encode, encoder)

    video = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2, 1, 1, 1)
    camera_validity = torch.tensor(
        [
            [True, False],
            [False, True],
        ]
    )
    out = FrozenVJEPA2VideoEncoder.forward(
        encoder,
        video,
        camera_validity=camera_validity,
    )

    assert seen_batch_sizes == [2]
    assert out.shape == (2, 2, 3, 1, 1)
    assert torch.equal(out[0, 1], torch.zeros_like(out[0, 1]))
    assert torch.equal(out[1, 0], torch.zeros_like(out[1, 0]))


def test_smooth_loss_does_not_cross_into_padding():
    pred = torch.tensor([[[0.0], [0.0], [100.0]]])
    target = torch.zeros_like(pred)
    valid = torch.tensor([[[1.0], [1.0], [0.0]]])
    assert torch.isclose(
        temporal_smooth_loss(pred, target, valid_mask=valid),
        torch.tensor(0.0),
    )
