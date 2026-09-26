from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).parent.parent))

from dataset.converter.dexjoco_converter import DexJoCoConverter
from dex_runtime.windows_local.d324_adapter import (
    D324AdapterConfig,
    DexJoCoD324Adapter,
    TCP_TO_ALLEGRO_PALM_POSITION,
    TCP_TO_ALLEGRO_PALM_QUAT_WXYZ,
)
from dex_runtime.windows_local.demo_replay import load_replay_episode, slice_replay_vectors
from dex_runtime.windows_local.http_policy_client import DexJoCoRequestSpec
from dex_runtime.windows_local.local_policy_client import DexJoCoLocalPolicyClient
from dex_runtime.windows_local.run_eval import (
    _extract_policy_rgb,
    _make_output_dir,
    _resolve_policy_simulation_args,
    _write_episode_results,
    build_parser,
)
from dex_runtime.windows_local.vendor import ensure_vendored_dexjoco


def _rotvec_to_rot6d(rotvec: np.ndarray | list[float]) -> np.ndarray:
    matrix = R.from_rotvec(np.asarray(rotvec, dtype=np.float32)).as_matrix()
    return matrix[:, :2].reshape(-1, order="F").astype(np.float32)


def test_vendored_dexjoco_path_is_preferred() -> None:
    root = ensure_vendored_dexjoco()
    module = importlib.import_module("dexjoco")
    assert Path(module.__file__).resolve().is_relative_to(root.resolve())


def test_default_simulation_output_is_grouped_under_outputs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    output_dir = _make_output_dir(None, "water_plant", rand_full=False, seed=3)

    assert output_dir == Path("outputs/simulation/water_plant_d324_seed3")
    assert output_dir.is_dir()


def test_explicit_simulation_output_is_preserved(tmp_path: Path) -> None:
    requested_output = tmp_path / "custom-results"

    output_dir = _make_output_dir(requested_output, "water_plant", rand_full=True, seed=3)

    assert output_dir == requested_output
    assert output_dir.is_dir()


def test_episode_results_are_persisted_with_individual_outcomes(tmp_path: Path) -> None:
    results = [
        {"episode": 1, "seed": 7, "success": True, "result": "success"},
        {"episode": 2, "seed": 8, "success": False, "result": "failure"},
    ]

    results_path = _write_episode_results(tmp_path, episodes_requested=3, results=results)
    payload = json.loads(results_path.read_text(encoding="utf-8"))

    assert payload == {
        "episodes_requested": 3,
        "episodes_completed": 2,
        "successes": 1,
        "results": results,
    }
    assert not (tmp_path / "episode_results.json.tmp").exists()


def test_d324_adapter_single_arm_roundtrip_shape() -> None:
    adapter = DexJoCoD324Adapter(D324AdapterConfig(hand_qpos_source="first16"))
    obs = {
        "state": np.concatenate(
            [
                np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                np.arange(16, dtype=np.float32),
            ]
        )
    }

    d324 = adapter.observation_to_proprio_d324(obs, dual_arm=False)
    raw22 = adapter.action_d324_to_env_action(d324, dual_arm=False)

    assert d324.shape == (324,)
    assert raw22.shape == (22,)
    np.testing.assert_allclose(
        d324[162 + 96 : 162 + 99],
        np.array([0.1, 0.2, 0.3], dtype=np.float32) + TCP_TO_ALLEGRO_PALM_POSITION,
        atol=1e-6,
    )
    expected_palm_rotvec = R.from_quat(
        TCP_TO_ALLEGRO_PALM_QUAT_WXYZ, scalar_first=True
    ).as_rotvec()
    np.testing.assert_allclose(
        d324[162 + 90 : 162 + 96],
        _rotvec_to_rot6d(expected_palm_rotvec),
        atol=1e-6,
    )
    np.testing.assert_allclose(raw22[:3], [0.1, 0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(raw22[3:6], np.zeros(3), atol=1e-6)


def test_d324_adapter_mount_constants_match_dataset_converter() -> None:
    from dataset.converter.dexjoco_converter import (
        TCP_TO_ALLEGRO_PALM_POSITION as CONVERTER_MOUNT_POSITION,
        TCP_TO_ALLEGRO_PALM_QUAT_WXYZ as CONVERTER_MOUNT_QUAT,
    )

    np.testing.assert_allclose(TCP_TO_ALLEGRO_PALM_POSITION, CONVERTER_MOUNT_POSITION)
    np.testing.assert_allclose(TCP_TO_ALLEGRO_PALM_QUAT_WXYZ, CONVERTER_MOUNT_QUAT)


def test_d324_adapter_matches_converter_v3_for_nontrivial_tcp_pose() -> None:
    from dataset.converter.dexjoco_converter import (
        ParsedHandFrame,
        _tcp_frame_to_allegro_palm,
    )

    tcp_position = np.asarray([0.42, -0.17, 1.08], dtype=np.float32)
    tcp_rotvec = np.asarray([0.4, -0.2, 1.1], dtype=np.float32)
    tcp_quat = R.from_rotvec(tcp_rotvec).as_quat(scalar_first=True).astype(np.float32)
    qpos = np.linspace(-0.2, 0.5, 16, dtype=np.float32)
    adapter = DexJoCoD324Adapter(D324AdapterConfig(hand_qpos_source="first16"))

    d324 = adapter.observation_to_proprio_d324(
        {"state": np.concatenate([tcp_position, tcp_quat, qpos])}, dual_arm=False
    )
    expected_palm = _tcp_frame_to_allegro_palm(
        ParsedHandFrame(
            wrist_pos=tcp_position,
            wrist_quat_wxyz=tcp_quat,
            qpos=qpos,
        )
    )
    right = d324[162:324]
    expected_palm_rotvec = R.from_quat(
        expected_palm.wrist_quat_wxyz, scalar_first=True
    ).as_rotvec()

    np.testing.assert_allclose(right[96:99], expected_palm.wrist_pos, atol=1e-6)
    np.testing.assert_allclose(
        right[90:96], _rotvec_to_rot6d(expected_palm_rotvec), atol=1e-6
    )

    raw22 = adapter.action_d324_to_env_action(d324, dual_arm=False)
    np.testing.assert_allclose(raw22[:3], tcp_position, atol=1e-6)
    recovered_delta = (
        R.from_rotvec(tcp_rotvec).inv() * R.from_rotvec(raw22[3:6])
    ).magnitude()
    assert recovered_delta < 1e-6
    np.testing.assert_allclose(raw22[6:22], qpos, atol=1e-6)


def test_d324_adapter_first_action_is_limited_from_observed_pose() -> None:
    adapter = DexJoCoD324Adapter(
        D324AdapterConfig(
            hand_qpos_source="first16",
            max_wrist_delta=0.03,
            max_hand_delta=None,
        )
    )
    obs = {
        "state": np.concatenate(
            [
                np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                np.zeros(16, dtype=np.float32),
            ]
        )
    }
    action = adapter.observation_to_proprio_d324(obs, dual_arm=False)
    action[162 + 96 : 162 + 99] = [0.3, -0.2, 0.1]
    action[162 + 90 : 162 + 96] = _rotvec_to_rot6d([0.0, 0.0, 0.3])

    raw22 = adapter.action_d324_to_env_action(action, dual_arm=False)

    np.testing.assert_allclose(raw22[:3], [0.03, -0.03, 0.03], atol=1e-6)
    assert np.isclose(np.linalg.norm(raw22[3:6]), 0.03, atol=1e-6)


def test_d324_adapter_wrist_limiter_uses_shortest_path_across_rotvec_pi_branch() -> None:
    adapter = DexJoCoD324Adapter(
        D324AdapterConfig(
            hand_qpos_source="first16",
            max_wrist_delta=0.03,
            max_hand_delta=None,
        )
    )
    previous_rotvec = np.array([3.0990, -0.0360, -0.0219], dtype=np.float32)
    target_rotvec = np.array([-3.1125, 0.3134, 0.0798], dtype=np.float32)
    previous_quat = R.from_rotvec(previous_rotvec).as_quat(scalar_first=True).astype(np.float32)
    obs = {
        "state": np.concatenate(
            [
                np.zeros(3, dtype=np.float32),
                previous_quat,
                np.zeros(16, dtype=np.float32),
            ]
        )
    }
    action = adapter.observation_to_proprio_d324(obs, dual_arm=False)
    target_quat = R.from_rotvec(target_rotvec).as_quat(scalar_first=True).astype(np.float32)
    target_obs = {
        "state": np.concatenate(
            [np.zeros(3, dtype=np.float32), target_quat, np.zeros(16, dtype=np.float32)]
        )
    }
    target_d324 = adapter.observation_to_proprio_d324(target_obs, dual_arm=False)
    action[162 + 90 : 162 + 96] = target_d324[162 + 90 : 162 + 96]

    raw22 = adapter.action_d324_to_env_action(action, dual_arm=False)
    limited_delta = (
        R.from_rotvec(previous_rotvec).inv() * R.from_rotvec(raw22[3:6])
    ).as_rotvec()
    full_delta = (
        R.from_rotvec(previous_rotvec).inv() * R.from_rotvec(target_rotvec)
    ).as_rotvec()

    assert np.isclose(np.linalg.norm(limited_delta), 0.03, atol=1e-6)
    assert float(np.dot(limited_delta, full_delta)) > 0.0

    for _ in range(10):
        raw22 = adapter.action_d324_to_env_action(action, dual_arm=False)
    remaining = (
        R.from_rotvec(raw22[3:6]).inv() * R.from_rotvec(target_rotvec)
    ).magnitude()
    assert remaining < 1e-6


def test_d324_adapter_dual_arm_outputs_right_first_openpi_layout() -> None:
    adapter = DexJoCoD324Adapter(D324AdapterConfig(hand_qpos_source="first16"))
    right_arm = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    left_arm = np.array([1.1, 1.2, 1.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    right_hand = np.arange(16, dtype=np.float32)
    left_hand = np.arange(16, 32, dtype=np.float32)
    obs = {"state": np.concatenate([right_arm, left_arm, right_hand, left_hand])}

    d324 = adapter.observation_to_proprio_d324(obs, dual_arm=True)
    raw44 = adapter.action_d324_to_env_action(d324, dual_arm=True)

    np.testing.assert_allclose(
        d324[96:99], left_arm[:3] + TCP_TO_ALLEGRO_PALM_POSITION, atol=1e-6
    )
    np.testing.assert_allclose(d324[0:16], left_hand, atol=1e-6)
    np.testing.assert_allclose(
        d324[162 + 96 : 162 + 99],
        right_arm[:3] + TCP_TO_ALLEGRO_PALM_POSITION,
        atol=1e-6,
    )
    np.testing.assert_allclose(d324[162 : 162 + 16], right_hand, atol=1e-6)
    assert raw44.shape == (44,)
    np.testing.assert_allclose(raw44[0:3], right_arm[:3], atol=1e-6)
    np.testing.assert_allclose(raw44[6:22], right_hand, atol=1e-6)
    np.testing.assert_allclose(raw44[22:25], left_arm[:3], atol=1e-6)
    np.testing.assert_allclose(raw44[28:44], left_hand, atol=1e-6)


def test_d324_adapter_dual_arm_legacy_swapped_reproduces_old_mapping() -> None:
    adapter = DexJoCoD324Adapter(
        D324AdapterConfig(hand_qpos_source="first16", dual_arm_hand_mapping="legacy_swapped")
    )
    right_arm = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    left_arm = np.array([1.1, 1.2, 1.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    right_hand = np.arange(16, dtype=np.float32)
    left_hand = np.arange(16, 32, dtype=np.float32)
    obs = {"state": np.concatenate([right_arm, left_arm, right_hand, left_hand])}

    d324 = adapter.observation_to_proprio_d324(obs, dual_arm=True)

    np.testing.assert_allclose(
        d324[96:99], right_arm[:3] + TCP_TO_ALLEGRO_PALM_POSITION, atol=1e-6
    )
    np.testing.assert_allclose(d324[0:16], right_hand, atol=1e-6)
    np.testing.assert_allclose(
        d324[162 + 96 : 162 + 99],
        left_arm[:3] + TCP_TO_ALLEGRO_PALM_POSITION,
        atol=1e-6,
    )
    np.testing.assert_allclose(d324[162 : 162 + 16], left_hand, atol=1e-6)


def test_d324_adapter_dual_arm_action_mapping_modes_are_distinct() -> None:
    canonical = DexJoCoD324Adapter(D324AdapterConfig(hand_qpos_source="first16"))
    legacy = DexJoCoD324Adapter(
        D324AdapterConfig(hand_qpos_source="first16", dual_arm_hand_mapping="legacy_swapped")
    )
    right_arm = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    left_arm = np.array([1.1, 1.2, 1.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    right_hand = np.full(16, 2.0, dtype=np.float32)
    left_hand = np.full(16, 1.0, dtype=np.float32)
    action = canonical.observation_to_proprio_d324(
        {"state": np.concatenate([right_arm, left_arm, right_hand, left_hand])},
        dual_arm=True,
    )

    canonical_raw44 = canonical.action_d324_to_env_action(action, dual_arm=True)
    legacy_raw44 = legacy.action_d324_to_env_action(action, dual_arm=True)

    np.testing.assert_allclose(canonical_raw44[0:3], [0.1, 0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(canonical_raw44[6:22], np.full(16, 2.0, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(canonical_raw44[22:25], [1.1, 1.2, 1.3], atol=1e-6)
    np.testing.assert_allclose(canonical_raw44[28:44], np.full(16, 1.0, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(legacy_raw44[0:3], [1.1, 1.2, 1.3], atol=1e-6)
    np.testing.assert_allclose(legacy_raw44[6:22], np.full(16, 1.0, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(legacy_raw44[22:25], [0.1, 0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(legacy_raw44[28:44], np.full(16, 2.0, dtype=np.float32), atol=1e-6)


def test_dexjoco_converter_parses_bimanual_source_as_right_first() -> None:
    right_pose = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    left_pose = np.array([1.1, 1.2, 1.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    right_hand = np.arange(16, dtype=np.float32)
    left_hand = np.arange(16, 32, dtype=np.float32)
    state = np.concatenate([right_pose, left_pose, right_hand, left_hand])

    left_state, right_state = DexJoCoConverter._parse_bimanual_state(state)

    np.testing.assert_allclose(right_state.wrist_pos, right_pose[:3])
    np.testing.assert_allclose(right_state.qpos, right_hand)
    np.testing.assert_allclose(left_state.wrist_pos, left_pose[:3])
    np.testing.assert_allclose(left_state.qpos, left_hand)

    right_action = np.concatenate(
        [right_pose[:3], np.zeros(3, dtype=np.float32), right_hand]
    )
    left_action = np.concatenate(
        [left_pose[:3], np.zeros(3, dtype=np.float32), left_hand]
    )
    left_parsed, right_parsed = DexJoCoConverter._parse_bimanual_action(
        np.concatenate([right_action, left_action])
    )

    np.testing.assert_allclose(right_parsed.wrist_pos, right_pose[:3])
    np.testing.assert_allclose(right_parsed.qpos, right_hand)
    np.testing.assert_allclose(left_parsed.wrist_pos, left_pose[:3])
    np.testing.assert_allclose(left_parsed.qpos, left_hand)


def test_demo_replay_loader_sorts_frames_and_slices(tmp_path: Path) -> None:
    task_dir = tmp_path / "water_plant"
    (task_dir / "meta").mkdir(parents=True)
    (task_dir / "data" / "chunk-000").mkdir(parents=True)
    (task_dir / "meta" / "info.json").write_text("{}", encoding="utf-8")

    zero = np.zeros(324, dtype=np.float32)
    one = np.ones(324, dtype=np.float32)
    two = np.full(324, 2.0, dtype=np.float32)
    table = pa.table(
        {
            "episode_index": pa.array([0, 0, 0], type=pa.int64()),
            "frame_index": pa.array([2, 0, 1], type=pa.int64()),
            "action": pa.array([two.tolist(), zero.tolist(), one.tolist()], type=pa.list_(pa.float32())),
            "observation.state": pa.array(
                [two.tolist(), zero.tolist(), one.tolist()],
                type=pa.list_(pa.float32()),
            ),
        }
    )
    pq.write_table(table, task_dir / "data" / "chunk-000" / "file-000.parquet")

    episode = load_replay_episode(tmp_path, task_id="water_plant", episode_index=0)

    np.testing.assert_array_equal(episode.frame_indices, [0, 1, 2])
    np.testing.assert_allclose(episode.vectors[:, 0], [0.0, 1.0, 2.0])

    frame_indices, vectors = slice_replay_vectors(episode, start_frame=1, max_steps=1)
    np.testing.assert_array_equal(frame_indices, [1])
    np.testing.assert_allclose(vectors[0], one)


def test_local_dummy_policy_act_and_observe() -> None:
    client = DexJoCoLocalPolicyClient(runner_mode="dummy")
    health = client.validate_health()
    assert health["action_space"] == "mano_d324"

    encoded = client.encode_demo("demo_000", "synthetic", task_id="water_plant", episode_id="000000")
    assert encoded["z_intent_ready"] is True

    spec = DexJoCoRequestSpec(task_id="water_plant", episode_id="000000", step=0)
    result = client.act(
        spec=spec,
        proprio_d324=np.zeros(324, dtype=np.float32),
        return_horizon=4,
        last_executed_step=-1,
    )
    assert result.actions.shape == (4, 324)
    assert result.source == "sync_infer"

    observed = client.observe(
        spec=DexJoCoRequestSpec(task_id="water_plant", episode_id="000000", step=1),
        proprio_d324=np.zeros(324, dtype=np.float32),
        last_executed_step=0,
    )
    assert observed.buffer_remaining >= 0


def test_windows_simulation_profile_resolves_from_policy_config() -> None:
    config = "infer/configs/v2_stage2_encoded_state_latent_space_raw_video.yaml"
    args = build_parser().parse_args(["--policy-config", config, "--mode", "act-print"])

    _resolve_policy_simulation_args(args)

    assert args.runner_mode == "v2_stage2"
    assert args.visual_mode == "rgb"
    assert args.rgb_key == "model"
    assert args.native_robot_space is False


def test_dexjoco_dp_simulation_profile_resolves_from_policy_config() -> None:
    config = "infer/configs/dexjoco_dp_t_d324.yaml"
    args = build_parser().parse_args(["--policy-config", config, "--mode", "act-print"])

    _resolve_policy_simulation_args(args)

    assert args.runner_mode == "dexjoco_dp_t"
    assert args.visual_mode == "rgb"
    assert args.rgb_key == "model"


def test_native_dp_simulation_profile_preserves_boolean_native_space() -> None:
    config = "infer/configs/dexjoco_dp_t_native44.yaml"
    args = build_parser().parse_args(["--policy-config", config, "--mode", "act-print"])

    _resolve_policy_simulation_args(args)

    assert args.runner_mode == "dexjoco_dp_t_native44"
    assert args.native_robot_space is True
    assert args.native_proprio_space is True
    assert args.native_action_space is True


def test_v2_native_variant_profiles_split_input_and_output_spaces() -> None:
    cases = {
        "infer/configs/dexjoco_dp_t_native44_intent_actor_raw_video.yaml": (
            False,
            True,
        ),
        "infer/configs/dexjoco_dp_t_native44_latent_noise_raw_video.yaml": (
            True,
            False,
        ),
    }
    for config, (native_proprio, native_action) in cases.items():
        args = build_parser().parse_args(
            ["--policy-config", config, "--mode", "act-print"]
        )
        _resolve_policy_simulation_args(args)
        assert args.native_proprio_space is native_proprio
        assert args.native_action_space is native_action


def test_windows_parser_accepts_mismatched_checkpoint_normalizer_override() -> None:
    args = build_parser().parse_args(
        ["--mode", "act-print", "--allow-mismatched-checkpoint-normalizer"]
    )

    assert args.allow_mismatched_checkpoint_normalizer is True


def test_windows_infer_default_observes_every_control_step() -> None:
    args = build_parser().parse_args([])

    assert args.exec_horizon == 1


def test_windows_cli_overrides_policy_simulation_profile() -> None:
    config = "infer/configs/v2_stage2_direct_state_latent_space_raw_video.yaml"
    args = build_parser().parse_args(
        [
            "--policy-config",
            config,
            "--mode",
            "act-print",
            "--runner-mode",
            "dummy",
            "--visual-mode",
            "synthetic",
            "--rgb-key",
            "base",
        ]
    )

    _resolve_policy_simulation_args(args)

    assert args.runner_mode == "dummy"
    assert args.visual_mode == "synthetic"
    assert args.rgb_key == "base"


def test_extract_policy_rgb_model_slots_from_raw_images() -> None:
    class _Client:
        supports_multicamera_rgb = True
        expected_camera_names = ["first_person", "wrist_left", "wrist_right", "exterior"]

    base = np.full((384, 384, 3), 10, dtype=np.uint8)
    wrist = np.full((384, 384, 3), 20, dtype=np.uint8)
    obs = {
        "base": np.full((224, 224, 3), 1, dtype=np.uint8),
        "wrist": np.full((224, 224, 3), 2, dtype=np.uint8),
        "state": np.zeros(23, dtype=np.float32),
    }

    rgb, mask = _extract_policy_rgb(
        obs,
        raw_images={"front": base, "wrist": wrist},
        preferred_key="model",
        client=_Client(),
        camera_mapping={"base": "front", "wrist_left": "wrist", "wrist_right": "wrist"},
    )

    assert rgb.shape == (4, 384, 384, 3)
    assert mask.tolist() == [True, False, True, False]
    np.testing.assert_array_equal(rgb[0], base)
    assert np.all(rgb[1] == 0)
    np.testing.assert_array_equal(rgb[2], wrist)
    assert np.all(rgb[3] == 0)


def test_extract_policy_rgb_prefers_independent_wrist_cameras() -> None:
    class _Client:
        supports_multicamera_rgb = True
        expected_camera_names = ["first_person", "wrist_left", "wrist_right"]

    base = np.full((32, 32, 3), 10, dtype=np.uint8)
    generic = np.full((32, 32, 3), 20, dtype=np.uint8)
    wrist_left = np.full((32, 32, 3), 30, dtype=np.uint8)
    wrist_right = np.full((32, 32, 3), 40, dtype=np.uint8)

    rgb, mask = _extract_policy_rgb(
        {"state": np.zeros(46, dtype=np.float32)},
        raw_images={
            "front": base,
            "wrist": generic,
            "wrist_left": wrist_left,
            "wrist_right": wrist_right,
        },
        preferred_key="model",
        client=_Client(),
        camera_mapping={
            "base": "front",
            "wrist_left": "wrist_left",
            "wrist_right": "wrist_right",
        },
        generic_wrist_side=None,
    )

    assert mask.tolist() == [True, True, True]
    np.testing.assert_array_equal(rgb[0], base)
    np.testing.assert_array_equal(rgb[1], wrist_left)
    np.testing.assert_array_equal(rgb[2], wrist_right)
