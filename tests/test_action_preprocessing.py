import json
import numpy as np
import pytest
import torch
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.action_preprocessing import (
    ACTION_DIM,
    HAND_DIM,
    IDENTITY_6D,
    action_abs_to_relative,
    action_norm_to_absolute,
    action_normalizer_fingerprint,
    action_relative_to_abs,
    fit_quantile_action_normalizer,
    load_action_normalizer_stats,
    make_processed_action_sample,
    require_action_normalizer_stats,
    resolve_action_normalizer_representation,
    save_action_normalizer_stats,
)
from dataset.lerobot_dataset import DataCollatorForHumanDemo
from infer.policy.proprio import require_legacy_stage2_stats


def _empty_action(length: int) -> np.ndarray:
    action = np.zeros((length, ACTION_DIM), dtype=np.float32)
    action[:, 90:96] = IDENTITY_6D
    action[:, HAND_DIM + 90:HAND_DIM + 96] = IDENTITY_6D
    return action


def test_state_and_action_normalizer_fingerprints_include_semantic_field():
    base = {
        "statistics_version": "absolute_quantile_v1",
        "normalization": "quantile",
        "representation": "absolute_d324",
        "action_dim": ACTION_DIM,
        "action_q01": np.zeros(ACTION_DIM, dtype=np.float32),
        "action_q99": np.ones(ACTION_DIM, dtype=np.float32),
    }
    assert action_normalizer_fingerprint({**base, "semantic_field": "state"}) != (
        action_normalizer_fingerprint({**base, "semantic_field": "action"})
    )


def test_absolute_position_is_relativized_before_normalization():
    action = _empty_action(4)
    action[:, 96] = np.asarray([10.0, 11.0, 12.0, 15.0], dtype=np.float32)
    mask = np.zeros_like(action)
    mask[:, :HAND_DIM] = 1.0

    rel, anchor = action_abs_to_relative(action, valid_mask=mask)

    np.testing.assert_allclose(anchor[96], 10.0)
    np.testing.assert_allclose(rel[:, 96], [0.0, 1.0, 2.0, 5.0], atol=1e-6)

    stats = fit_quantile_action_normalizer([(action, mask)], q_low=0.0, q_high=1.0)
    processed = make_processed_action_sample(action, mask, stats)
    np.testing.assert_allclose(processed["action_rel"][:, 96], [0.0, 1.0, 2.0, 5.0], atol=1e-6)
    np.testing.assert_allclose(processed["action_norm"][:, 96], [-1.0, -0.6, -0.2, 1.0], atol=1e-6)
    recovered = action_norm_to_absolute(
        processed["action_norm"],
        stats,
        processed["anchor_state"],
        processed["valid_mask"],
    )
    np.testing.assert_allclose(recovered[:, 96], action[:, 96], atol=1e-5)


def test_d324_relative_round_trip_identity_wrist():
    action = _empty_action(5)
    action[:, 96:99] = np.asarray(
        [[1.0, 2.0, 3.0], [2.0, 2.5, 3.5], [3.0, 4.0, 5.0], [4.0, 4.5, 6.0], [5.0, 6.0, 7.0]],
        dtype=np.float32,
    )
    action[:, 99:162] = np.linspace(-0.5, 0.5, 5 * 63, dtype=np.float32).reshape(5, 63)
    mask = np.zeros_like(action)
    mask[:, :HAND_DIM] = 1.0

    rel, anchor = action_abs_to_relative(action, valid_mask=mask)
    recovered = action_relative_to_abs(rel, anchor)

    np.testing.assert_allclose(recovered[:, :HAND_DIM], action[:, :HAND_DIM], atol=1e-5)


def test_quantile_stats_save_and_load(tmp_path):
    action = _empty_action(3)
    action[:, 96] = np.asarray([3.0, 4.0, 8.0], dtype=np.float32)
    mask = np.zeros_like(action)
    mask[:, :HAND_DIM] = 1.0

    stats = fit_quantile_action_normalizer([(action, mask)], q_low=0.0, q_high=1.0)
    out_path = tmp_path / "action_normalizer_relative_quantile.json"
    save_action_normalizer_stats(stats, out_path)
    loaded = load_action_normalizer_stats(out_path)

    assert loaded["normalization"] == "quantile"
    assert loaded["action_q01"].shape == (ACTION_DIM,)
    assert loaded["action_q99"].shape == (ACTION_DIM,)
    np.testing.assert_allclose(loaded["action_q01"][96], 0.0)
    np.testing.assert_allclose(loaded["action_q99"][96], 5.0)


def test_legacy_stage2_stats_guard_rejects_relative_quantile_stats():
    action = _empty_action(3)
    mask = np.ones_like(action)
    stats = fit_quantile_action_normalizer([(action, mask)], q_low=0.0, q_high=1.0)

    with pytest.raises(ValueError, match="v2_stage2"):
        require_legacy_stage2_stats(stats, stats_path="dataset/action_normalizer_relative_quantile.json")


def test_absolute_quantile_stats_round_trip_without_relative_anchor():
    action = _empty_action(4)
    action[:, 96] = np.asarray([10.0, 11.0, 12.0, 15.0], dtype=np.float32)
    mask = np.zeros_like(action)
    mask[:, :HAND_DIM] = 1.0
    stats = {
        "statistics_version": "absolute_quantile_v1",
        "normalization": "quantile",
        "representation": "absolute_d324",
        "action_q01": np.full(ACTION_DIM, -20.0, dtype=np.float32),
        "action_q99": np.full(ACTION_DIM, 20.0, dtype=np.float32),
    }

    processed = make_processed_action_sample(action, mask, stats)
    np.testing.assert_allclose(processed["action_rel"][:, 96], [0.0, 1.0, 2.0, 5.0], atol=1e-6)
    np.testing.assert_allclose(processed["action_norm"][:, 96], [0.5, 0.55, 0.6, 0.75], atol=1e-6)

    recovered = action_norm_to_absolute(
        processed["action_norm"],
        stats,
        processed["anchor_state"],
        processed["valid_mask"],
    )
    np.testing.assert_allclose(recovered[:, :HAND_DIM], action[:, :HAND_DIM], atol=1e-5)


def test_relative_stats_guard_rejects_absolute_quantile_stats():
    stats = {
        "statistics_version": "absolute_quantile_v1",
        "representation": "absolute_d324",
    }

    from dataset.action_preprocessing import require_relative_action_normalizer_stats

    with pytest.raises(ValueError, match="relative_quantile_v1"):
        require_relative_action_normalizer_stats(
            stats,
            stats_path="dataset/action_normalizer_absolute_quantile.json",
        )


def test_action_normalizer_representation_config_is_explicit():
    assert (
        resolve_action_normalizer_representation(
            {"action_normalizer": {"representation": "absolute_d324"}}
        )
        == "absolute_d324"
    )
    assert resolve_action_normalizer_representation("relative") == "relative_to_anchor"

    stats = {
        "statistics_version": "absolute_quantile_v1",
        "representation": "absolute_d324",
        "action_q01": np.zeros(ACTION_DIM, dtype=np.float32),
        "action_q99": np.ones(ACTION_DIM, dtype=np.float32),
    }
    require_action_normalizer_stats(stats, representation="absolute_d324")
    with pytest.raises(ValueError, match="relative_quantile_v1"):
        require_action_normalizer_stats(stats, representation="relative_to_anchor")


def test_stage1_collator_preserves_processed_debug_fields():
    action = _empty_action(2)
    mask = np.ones_like(action)
    stats = fit_quantile_action_normalizer([(action, mask)], q_low=0.0, q_high=1.0)
    processed = make_processed_action_sample(action, mask, stats)

    instances = []
    for length in (2, 1):
        instances.append(
            {
                "demo_vision_features": torch.zeros(length, 3, 8, 8, dtype=torch.uint8),
                "demo_action": torch.from_numpy(processed["action_norm"][:length]),
                "raw_action_abs": torch.from_numpy(processed["raw_action_abs"][:length]),
                "anchor_state": torch.from_numpy(processed["anchor_state"]),
                "action_rel": torch.from_numpy(processed["action_rel"][:length]),
                "action_norm": torch.from_numpy(processed["action_norm"][:length]),
                "valid_mask": torch.from_numpy(processed["valid_mask"][:length]),
                "normalizer_stats": stats,
                "episode_length": length,
            }
        )

    batch = DataCollatorForHumanDemo(padding_side="right")(instances)

    assert batch["demo_action"].shape == (2, 2, ACTION_DIM)
    assert batch["raw_action_abs"].shape == (2, 2, ACTION_DIM)
    assert batch["action_rel"].shape == (2, 2, ACTION_DIM)
    assert batch["anchor_state"].shape == (2, ACTION_DIM)
    assert batch["normalizer_stats"]["normalization"] == "quantile"
    assert batch["demo_vision_features"].shape == (2, 2, 1, 3, 8, 8)
    assert batch["attention_mask"].tolist() == [[True, True], [True, False]]
    assert batch["vision_attention_mask"].tolist() == [[True, True], [True, False]]
    assert batch["camera_valid_mask"].tolist() == [[True], [True]]
    assert torch.count_nonzero(batch["demo_action"][1, 1]) == 0


def test_stage1_collator_supports_mixed_legacy_and_multicamera_vision():
    action = torch.zeros(2, ACTION_DIM)
    instance_base = {
        "demo_action": action,
        "valid_mask": torch.ones_like(action),
        "episode_length": 2,
    }
    instances = [
        {
            **instance_base,
            "demo_vision_features": torch.zeros(2, 3, 8, 8, dtype=torch.uint8),
        },
        {
            **instance_base,
            "demo_vision_features": torch.ones(2, 3, 3, 8, 8, dtype=torch.uint8),
            "camera_valid_mask": torch.tensor([True, False, True]),
        },
    ]

    batch = DataCollatorForHumanDemo(padding_side="right")(instances)

    assert batch["demo_vision_features"].shape == (2, 2, 3, 3, 8, 8)
    assert batch["camera_valid_mask"].tolist() == [
        [True, False, False],
        [True, False, True],
    ]


def test_stage1_collator_supports_precomputed_multicamera_vjepa_features():
    action = torch.zeros(2, ACTION_DIM)
    instance_base = {
        "visual_feature_kind": "vjepa_precomputed",
        "demo_action": action,
        "valid_mask": torch.ones_like(action),
        "episode_length": 2,
    }
    instances = [
        {
            **instance_base,
            "demo_vision_features": torch.ones(2, 3, 5, 4),  # [V,T,P,D]
            "vision_attention_mask": torch.tensor([True, True, True]),
            "camera_valid_mask": torch.tensor([True, False]),
        },
        {
            **instance_base,
            "demo_vision_features": torch.full((3, 2, 5, 4), 2.0),
            "vision_attention_mask": torch.tensor([True, False]),
            "camera_valid_mask": torch.tensor([True, True, False]),
        },
    ]

    batch = DataCollatorForHumanDemo(padding_side="right")(instances)

    assert batch["visual_feature_kind"] == "vjepa_precomputed"
    assert batch["demo_vision_features"].shape == (2, 3, 3, 5, 4)
    assert batch["vision_attention_mask"].tolist() == [
        [True, True, True],
        [True, False, False],
    ]
    assert batch["camera_valid_mask"].tolist() == [
        [True, False, False],
        [True, True, False],
    ]
    assert torch.all(batch["demo_vision_features"][0, 0, :3] == 1)
    assert torch.all(batch["demo_vision_features"][1, 0, :2] == 2)
    assert torch.count_nonzero(batch["demo_vision_features"][1, :, 2]) == 0


def test_converter_writes_multicamera_video_keys(tmp_path):
    from dataset.converter.base_converter import BaseDatasetConverter

    class TinyConverter(BaseDatasetConverter):
        def identify_tasks(self):
            return {}

        def load_episode_data(self, episode_info):
            raise NotImplementedError

        def convert_to_mano_d162(self, mano_data):
            raise NotImplementedError

    converter = TinyConverter(
        input_path=str(tmp_path / "input"),
        output_path=str(tmp_path / "output"),
        target_image_size=8,
        fps=4,
    )
    task_output = tmp_path / "output" / "task_demo"
    task_state = converter._init_task_state(task_output, "task_demo", "Task Demo", expected_episodes=1)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    converted = {
        "episode_id": "ep0",
        "num_frames": 2,
        "images_by_camera": {
            "first_person": np.stack([frame, frame], axis=0),
            "wrist_left": np.stack([frame + 10, frame + 10], axis=0),
        },
        "observation.state": np.zeros((2, ACTION_DIM), dtype=np.float32),
        "observation.state_valid_mask": np.ones((2, ACTION_DIM), dtype=np.float32),
        "action": np.full((2, ACTION_DIM), 7.0, dtype=np.float32),
        "action_valid_mask": np.full((2, ACTION_DIM), 0.5, dtype=np.float32),
        "action_semantics": "dexjoco_control_target_d324",
        "valid_mask": np.ones((2, ACTION_DIM), dtype=np.float32),
        "timestamp": np.asarray([0.0, 0.25], dtype=np.float32),
    }

    converter._process_converted_into_task_state(task_state, converted)
    np.testing.assert_allclose(task_state["parquet_data"]["action"], 7.0)
    np.testing.assert_allclose(task_state["parquet_data"]["action_valid_mask"], 0.5)
    assert task_state["episodes_meta"][0]["action_semantics"] == "dexjoco_control_target_d324"
    converter._finalize_task_state(task_state)

    assert (task_output / "videos" / "chunk-000" / "observation.images.first_person" / "file-000000.mp4").exists()
    assert (task_output / "videos" / "chunk-000" / "observation.images.wrist_left" / "file-000000.mp4").exists()
    info = json.loads((task_output / "meta" / "info.json").read_text())
    assert info["camera_names"] == ["first_person", "wrist_left"]
    assert info["data_schema"] == "d324_state_action_v2"


def test_converter_without_control_action_falls_back_to_next_state(tmp_path):
    from dataset.converter.base_converter import BaseDatasetConverter

    class TinyConverter(BaseDatasetConverter):
        def identify_tasks(self):
            return {}

        def load_episode_data(self, episode_info):
            raise NotImplementedError

        def convert_to_mano_d162(self, mano_data):
            raise NotImplementedError

    converter = TinyConverter(
        input_path=str(tmp_path / "input"),
        output_path=str(tmp_path / "output"),
        target_image_size=8,
        fps=4,
    )
    task_state = converter._init_task_state(
        tmp_path / "output" / "task_demo", "task_demo", "Task Demo", expected_episodes=1
    )
    states = np.stack(
        [np.zeros(ACTION_DIM, dtype=np.float32), np.ones(ACTION_DIM, dtype=np.float32)],
        axis=0,
    )
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    converter._process_converted_into_task_state(
        task_state,
        {
            "episode_id": "human0",
            "num_frames": 2,
            "images": np.stack([frame, frame], axis=0),
            "observation.state": states,
            "valid_mask": np.ones_like(states),
            "timestamp": np.asarray([0.0, 0.25], dtype=np.float32),
        },
    )

    expected = np.stack([states[1], states[1]], axis=0)
    np.testing.assert_allclose(task_state["parquet_data"]["action"], expected)
    assert task_state["episodes_meta"][0]["action_semantics"] == "next_observation_state"


def test_dexjoco_camera_map_assigns_generic_wrist_to_right_and_prefers_independent_sources():
    from dataset.converter.dexjoco_converter import DexJoCoConverter

    generic_columns = [
        "videos/observation.images.front/file_index",
        "videos/observation.images.wrist/file_index",
    ]
    generic = DexJoCoConverter._select_camera_map("standard", "pinch_tongs", generic_columns)
    assert generic == {
        "first_person": "observation.images.front",
        "wrist_right": "observation.images.wrist",
    }

    independent_columns = generic_columns + [
        "videos/observation.images.wrist_left/file_index",
        "videos/observation.images.wrist_right/file_index",
    ]
    independent = DexJoCoConverter._select_camera_map(
        "standard", "pinch_tongs", independent_columns
    )
    assert independent["wrist_left"] == "observation.images.wrist_left"
    assert independent["wrist_right"] == "observation.images.wrist_right"

    bimanual = DexJoCoConverter._select_camera_map(
        "standard",
        "bimanual_assembly",
        [
            "videos/observation.images.ego/file_index",
            "videos/observation.images.wrist/file_index",
        ],
    )
    assert bimanual == {"first_person": "observation.images.ego"}


def test_dexjoco_writer_preserves_separate_state_and_action_masks(tmp_path):
    from dataset.converter.dexjoco_converter import DexJoCoConverter

    converter = object.__new__(DexJoCoConverter)
    converter._write_converted_videos = lambda *_args: ["first_person"]
    state_mask = np.ones((2, ACTION_DIM), dtype=np.float32)
    action_mask = np.full((2, ACTION_DIM), 0.25, dtype=np.float32)
    task_state = {
        "task_output_path": tmp_path,
        "task_id": "pinch_tongs",
        "task_name": "Pinch Tongs",
        "success_count": 0,
        "camera_names": set(),
        "parquet_data": converter._new_parquet_buffer(),
        "all_states": [],
        "all_actions": [],
        "episodes_meta": [],
    }

    converter._process_converted_into_task_state(
        task_state,
        {
            "episode_id": "ep0",
            "num_frames": 2,
            "observation.state": np.zeros((2, ACTION_DIM), dtype=np.float32),
            "observation.state_valid_mask": state_mask,
            "valid_mask": state_mask,
            "action": np.ones((2, ACTION_DIM), dtype=np.float32),
            "action_valid_mask": action_mask,
            "action_semantics": "dexjoco_control_target_d324",
            "timestamp": np.asarray([0.0, 0.05], dtype=np.float32),
        },
    )

    np.testing.assert_allclose(task_state["parquet_data"]["observation.state_valid_mask"], 1.0)
    np.testing.assert_allclose(task_state["parquet_data"]["action_valid_mask"], 0.25)
    assert task_state["episodes_meta"][0]["action_semantics"] == "dexjoco_control_target_d324"


def test_dexjoco_conversion_masks_empty_control_targets_without_fk_artifacts():
    from dataset.converter.dexjoco_converter import DexJoCoConverter

    converter = object.__new__(DexJoCoConverter)
    converter._pack_hand_d162 = lambda frame, _hand: np.full(
        162, frame.wrist_pos[0], dtype=np.float32
    )

    state_frame = np.concatenate(
        [
            np.asarray([0.5, 0.1, 1.2, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            np.zeros(16, dtype=np.float32),
        ]
    )
    valid_action = np.concatenate(
        [
            np.asarray([0.7, 0.2, 1.3, 0.0, 0.0, 0.0], dtype=np.float32),
            np.zeros(16, dtype=np.float32),
        ]
    )
    state_raw = np.stack([state_frame, state_frame])
    action_raw = np.stack([valid_action, np.zeros(22, dtype=np.float32)])

    state, action, state_mask, action_mask = converter._convert_raw_arrays(
        state_raw, action_raw
    )

    np.testing.assert_allclose(state[:, :162], 0.0)
    np.testing.assert_allclose(action[:, :162], 0.0)
    np.testing.assert_allclose(state[:, 162:198], 0.5)
    np.testing.assert_allclose(action[0, 162:198], 0.7)
    np.testing.assert_allclose(action[1], 0.0)
    assert np.count_nonzero(state_mask[0, 162:]) == 132
    assert np.count_nonzero(state_mask[1, 162:]) == 132
    assert np.count_nonzero(action_mask[0, 162:]) == 132
    assert np.count_nonzero(action_mask[1]) == 0


def test_dexjoco_bimanual_action_validity_returns_canonical_left_right_order():
    from dataset.converter.dexjoco_converter import DexJoCoConverter

    right_raw22 = np.zeros(22, dtype=np.float32)
    left_raw22 = np.zeros(22, dtype=np.float32)
    left_raw22[:3] = [0.4, 0.2, 1.1]

    assert DexJoCoConverter._bimanual_action_validity(
        np.concatenate([right_raw22, left_raw22])
    ) == (True, False)


def test_dexjoco_applies_tcp_to_allegro_palm_mount_transform():
    from dataset.converter.dexjoco_converter import (
        ParsedHandFrame,
        _tcp_frame_to_allegro_palm,
    )

    tcp = ParsedHandFrame(
        wrist_pos=np.asarray([0.4, -0.2, 1.1], dtype=np.float32),
        wrist_quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        qpos=np.arange(16, dtype=np.float32),
    )
    palm = _tcp_frame_to_allegro_palm(tcp)

    np.testing.assert_allclose(
        palm.wrist_pos,
        [0.45, -0.2, 1.13],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        palm.wrist_quat_wxyz,
        [0.0, np.sqrt(0.5), 0.0, np.sqrt(0.5)],
        atol=1e-4,
    )
    np.testing.assert_array_equal(palm.qpos, tcp.qpos)


def test_dexjoco_tcp_to_palm_transform_matches_compiled_mujoco_frames():
    mujoco = pytest.importorskip("mujoco")
    from scipy.spatial.transform import Rotation as R

    from dataset.converter.dexjoco_converter import (
        TCP_TO_ALLEGRO_PALM_POSITION,
        TCP_TO_ALLEGRO_PALM_QUAT_WXYZ,
        _quat_wxyz_to_xyzw,
    )

    xml_path = (
        PROJECT_ROOT
        / "dex_runtime"
        / "third_party"
        / "dexjoco_sim"
        / "dexjoco"
        / "sim"
        / "envs"
        / "xmls"
        / "arena_arm_hand_monitor_mouse.xml"
    )
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    site_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site"
    )
    palm_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "allegro_palm"
    )
    world_from_site = data.site_xmat[site_id].reshape(3, 3)
    world_from_palm = data.xmat[palm_id].reshape(3, 3)
    site_from_palm_position = world_from_site.T @ (
        data.xpos[palm_id] - data.site_xpos[site_id]
    )
    site_from_palm_rotation = world_from_site.T @ world_from_palm

    np.testing.assert_allclose(
        TCP_TO_ALLEGRO_PALM_POSITION,
        site_from_palm_position,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        R.from_quat(
            _quat_wxyz_to_xyzw(TCP_TO_ALLEGRO_PALM_QUAT_WXYZ)
        ).as_matrix(),
        site_from_palm_rotation,
        atol=1e-6,
    )
