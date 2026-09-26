import time
from concurrent.futures import ThreadPoolExecutor

import torch

from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset


def test_base_episode_load_is_single_flight_across_loader_threads():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset._episode_cache = {}
    dataset.episode_cache_size = 4
    calls = 0

    class FakeLeRobotDataset:
        def __getitem__(self, _index):
            nonlocal calls
            calls += 1
            time.sleep(0.02)
            return {"episode": 0}

    dataset.episodes = [{"lerobot_ds": FakeLeRobotDataset(), "local_ep_idx": 0}]
    with ThreadPoolExecutor(max_workers=16) as executor:
        results = list(executor.map(dataset._load_base_episode, [0] * 64))

    assert calls == 1
    assert all(result is results[0] for result in results)


def _cached_visual_data(token_count: int) -> dict:
    return {
        "visual_feature_kind": "vjepa_precomputed",
        "sampled_action_indices": torch.arange(60),
        "sampled_video_indices": torch.tensor([0, 10, 20, 30, 40, 50]),
        "vjepa_cache_metadata": {"visual_encoder": {"tubelet_size": 2}},
        "vision_attention_mask": torch.ones(token_count, dtype=torch.bool),
    }


def test_causal_actor_raw_frame_indices_never_choose_future_frame():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.sparse_sample_rate = 1
    data = _cached_visual_data(token_count=3)

    assert dataset._causal_actor_raw_frame_indices(data, 19) == [0, 10]
    assert dataset._causal_actor_raw_frame_indices(data, 1) == [0, 0]
    shifted = {**data, "sampled_video_indices": torch.tensor([10, 20, 30])}
    assert dataset._causal_actor_raw_frame_indices(shifted, 1) == [1, 1]


def test_adjacent_target_tokens_use_next_token_and_zero_tail_overflow():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.sparse_sample_rate = 1
    data = _cached_visual_data(token_count=3)
    vision = torch.arange(1 * 3 * 1 * 2, dtype=torch.float32).reshape(1, 3, 1, 2)

    selected, valid, indices = dataset._select_adjacent_target_visual_tokens(
        vision,
        action_start=25,
        data=data,
        vision_attention_mask=data["vision_attention_mask"],
    )
    assert indices == [1, 2]
    assert valid.tolist() == [True, True]
    assert torch.equal(selected[:, 0], vision[:, 1])
    assert torch.equal(selected[:, 1], vision[:, 2])

    selected, valid, indices = dataset._select_adjacent_target_visual_tokens(
        vision,
        action_start=59,
        data=data,
        vision_attention_mask=data["vision_attention_mask"],
    )
    assert indices == [2, 3]
    assert valid.tolist() == [True, False]
    assert torch.equal(selected[:, 0], vision[:, 2])
    assert torch.count_nonzero(selected[:, 1]).item() == 0


def test_load_actor_episode_without_target_visual_uses_action_timestamps():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.pred_horizon = 2
    dataset.load_target_visual = False
    dataset.target_visual_frames = 4

    raw_action = torch.arange(5 * 324, dtype=torch.float32).reshape(5, 324)
    raw_state = raw_action + 10_000.0
    data = {
        "demo_action": raw_action.clone(),
        "demo_state": raw_state.clone(),
        "demo_vision_features": torch.arange(5, dtype=torch.float32).reshape(5, 1),
        "raw_action_abs": raw_action,
        "raw_state_abs": raw_state,
        "valid_mask": torch.ones(5, 324, dtype=torch.bool),
        "state_valid_mask": torch.ones(5, 324, dtype=torch.bool),
        "vision_attention_mask": torch.ones(5, dtype=torch.bool),
    }
    lerobot_ds = type(
        "FakeLeRobotDataset",
        (),
        {"preprocess_stats": {}, "state_preprocess_stats": {}},
    )()
    dataset.episodes = [{"lerobot_ds": lerobot_ds, "local_ep_idx": 0}]
    dataset._episode_cache = {0: data}
    dataset._history_frame_indices = lambda start_idx: ([start_idx], [True])

    vision_selections = []

    def select_vision(features, frame_indices, frame_validity, **_kwargs):
        vision_selections.append(list(frame_indices))
        return features[frame_indices], torch.as_tensor(frame_validity, dtype=torch.bool)

    dataset._select_vision_window = select_vision
    dataset._process_action_tensors = lambda action, valid_mask, _stats, anchor_state: {
        "action_norm": action,
        "action_rel": action - anchor_state,
    }

    sample = dataset._load_actor_episode(0, start_idx=1)

    assert vision_selections == [[1]]
    assert sample["target_vision"] is None
    assert sample["target_vision_attention_mask"] is None
    assert sample["target_visual_start_t"] == sample["action_start_t"] == 1
    assert sample["target_visual_end_t"] == sample["action_start_t"] == 1
    assert torch.equal(sample["proprio_raw_abs"][0], raw_state[1])
    assert torch.equal(sample["action_gt_raw_abs"][0], raw_action[1])
