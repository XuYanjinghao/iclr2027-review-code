from collections import deque
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dex_runtime.linux_loacl.run_batch_eval import (
    EvaluationPlan,
    _automatic_policy_config,
    _episodes_per_seed,
    _evaluation_command,
    _evaluation_seeds,
    _policy_hz_for_plan,
    _resolve_checkpoint_path,
    _task_filters_from_training_config,
    _validate_config,
    _validate_required_asset_sha256,
)
from infer.policy.dexjoco_dp import _runtime_hand_mask, _select_causal_history
from infer.policy.v2_stage2 import (
    V2Stage2PolicyBackend,
    _mask_native_action_for_native_proprio,
    _require_native_normalizer_stats,
)
from infer.policy.v3_stage2 import (
    V3Stage2PolicyBackend,
    _apply_v3_pi_rtc_velocity_correction,
    _expand_bimanual_prefix,
)
from infer.policy.base import PolicyObservation
from infer.policy.session import SessionStore
from train.common.config_loader import load_config


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_formal_evaluation_protocol_is_three_seeds_with_fifty_episodes() -> None:
    config = {
        "checkpoint_path": ["unused.pth"],
        "demo_path": "unused",
        "test_mode": "formal",
        "seeds": [0, 1, 2],
        "runs_per_seed": 50,
    }
    assert _evaluation_seeds(config) == (0, 1, 2)
    assert _episodes_per_seed(config) == 50

    invalid = dict(config, runs_per_seed=49)
    try:
        _validate_config(invalid)
    except ValueError as exc:
        assert "runs_per_seed: 50" in str(exc)
    else:
        raise AssertionError("formal mode accepted a non-formal episode budget")


def test_batch_command_applies_cpu_affinity_and_skips_video(tmp_path: Path) -> None:
    plan = EvaluationPlan(
        checkpoint=tmp_path / "checkpoint.pth",
        run_name="run",
        policy_config=tmp_path / "policy.yaml",
        latent_stats_path=tmp_path / "latent-stats.pt",
        task_names=("click_mouse",),
        task_configs=(tmp_path / "task.yaml",),
        batch_name="batch",
        batch_dir=tmp_path / "batch",
    )
    command = _evaluation_command(
        {
            "demo_path": str(tmp_path),
            "execution_mode": "strict_scheduler",
            "runs_per_seed": 1,
            "cpu_affinity": "0-63,128-191",
            "record_video": False,
        },
        plan,
        plan.task_configs[0],
        tmp_path / "output",
        "cuda",
        seed=0,
    )
    assert command[:3] == ["taskset", "-c", "0-63,128-191"]
    assert "--no-video" in command
    latent_index = command.index("--latent-stats-path")
    assert command[latent_index + 1] == str(plan.latent_stats_path)


def test_batch_command_accepts_per_worker_cpu_affinity(tmp_path: Path) -> None:
    plan = EvaluationPlan(
        checkpoint=tmp_path / "checkpoint.pth",
        run_name="run",
        policy_config=tmp_path / "policy.yaml",
        latent_stats_path=None,
        task_names=("click_mouse",),
        task_configs=(tmp_path / "task.yaml",),
        batch_name="batch",
        batch_dir=tmp_path / "batch",
    )
    command = _evaluation_command(
        {"demo_path": str(tmp_path), "runs_per_seed": 1, "cpu_affinity": "0-3"},
        plan, plan.task_configs[0], tmp_path / "output", "cuda", seed=0,
        cpu_affinity="24-47,72-95",
    )
    assert command[:3] == ["taskset", "-c", "24-47,72-95"]


def test_batch_config_accepts_task_gpu_pool() -> None:
    _validate_config({
        "checkpoint_path": ["unused.pth"],
        "demo_path": "unused",
        "runs_per_seed": 1,
        "max_parallel_evaluations": 3,
        "evaluation_gpu_ids": [0, 1, 2],
        "evaluation_cpu_affinity": {0: "0-23,48-71", 1: "24-47,72-95"},
    })


def test_checkpoint_training_metadata_preserves_all_joint_tasks() -> None:
    expected = (
        "click_mouse",
        "fold_glasses",
        "hammer_nail",
        "pick_bucket",
        "pinch_tongs",
        "water_plant",
        "bimanual_assembly",
        "bimanual_hanoi",
        "bimanual_microwave_cook",
        "bimanual_photograph",
        "bimanual_unlock_ipad",
    )
    config = {"data": {"dataset_paths": [{"task_filter": list(expected)}]}}
    assert _task_filters_from_training_config(config) == expected


def test_formal_asset_sha256_guard_rejects_replaced_file(tmp_path: Path) -> None:
    asset = tmp_path / "normalizer.json"
    asset.write_bytes(b"training statistics")
    expected = hashlib.sha256(asset.read_bytes()).hexdigest()
    _validate_required_asset_sha256(
        {"required_asset_sha256": {str(asset): expected}}
    )
    asset.write_bytes(b"replaced statistics")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        _validate_required_asset_sha256(
            {"required_asset_sha256": {str(asset): expected}}
        )


def test_dp_checkpoint_directory_routes_to_dp_inference_config() -> None:
    assert (
        _automatic_policy_config("dexjoco_dp_t_20260813_160535")
        == "infer/configs/dexjoco_dp_t_d324.yaml"
    )


def test_all_task_v3_checkpoint_routes_to_online_rgb_config() -> None:
    path = _automatic_policy_config(
        "v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached_20260830_120000"
    )
    assert path == (
        "infer/configs/v3_stage2_latent_flow_repa_randobj_decode_loss_raw_video.yaml"
    )
    cfg = load_config(REPO_ROOT / path)
    assert cfg["model"]["actor_visual"]["feature_source"] == "raw_video"
    assert cfg["data"]["stage2_visual_shards"]["enabled"] is False
    assert cfg["simulation"]["runner_mode"] == "v3_stage2"


def test_multirate_h40_checkpoint_routes_to_matching_raw_video_config() -> None:
    assert _automatic_policy_config(
        "v2_stage2_encoded_state_latent_space_REPA_multirate_h40_20260813_201857"
    ) == (
        "infer/configs/"
        "v2_stage2_encoded_state_latent_space_REPA_multirate_h40_raw_video.yaml"
    )

    cfg = load_config(
        REPO_ROOT
        / "infer/configs/"
        / "v2_stage2_encoded_state_latent_space_REPA_multirate_h40_raw_video.yaml"
    )
    assert cfg["common"]["pred_horizon"] == 40
    assert cfg["model"]["action_decoder"]["horizon"] == 40
    assert cfg["simulation"]["visual_mode"] == "rgb"
    assert cfg["model"]["intent_encoder"]["visual_encoder"]["feature_source"] == (
        "raw_video"
    )
    rates = cfg["data"]["role_temporal_sampling"]
    assert (rates["actor"]["video_fps"], rates["actor"]["action_fps"]) == (2.0, 10.0)
    assert (rates["target"]["video_fps"], rates["target"]["action_fps"]) == (6.0, 30.0)


def test_v3_pick_bucket_checkpoints_route_to_matching_raw_video_configs() -> None:
    cases = {
        "v3_stage2_latent_flow_repa_cached_pick_bucket_20260824_000741": (
            "infer/configs/v3_stage2_latent_flow_repa_cached_pick_bucket_raw_video.yaml",
            0.0,
        ),
        "v3_stage2_latent_flow_repa_cached_pick_bucket_decode_loss_20260824_001218": (
            "infer/configs/v3_stage2_latent_flow_repa_cached_pick_bucket_decode_loss_raw_video.yaml",
            1.0,
        ),
    }
    for run_name, (path, decode_weight) in cases.items():
        assert _automatic_policy_config(run_name) == path
        cfg = load_config(REPO_ROOT / path)
        assert cfg["simulation"]["runner_mode"] == "v3_stage2"
        assert cfg["simulation"]["visual_mode"] == "rgb"
        assert cfg["simulation"]["inference_profiling"]["enabled"] is True
        assert cfg["model"]["actor_visual"]["feature_source"] == "raw_video"
        assert cfg["model"]["actor_visual"]["camera_names"] == [
            "first_person",
            "wrist_right",
        ]
        assert cfg["training"]["loss_weights"].get("decode", 0.0) == decode_weight


def test_v3_decoder_prefix_expands_to_d324_and_preserves_inactive_values() -> None:
    prefix = np.arange(2 * 99, dtype=np.float32).reshape(1, -1)
    current = np.full(324, -5.0, dtype=np.float32)
    valid = np.zeros(324, dtype=bool)
    valid[:99] = True

    expanded = _expand_bimanual_prefix(prefix, current, valid)

    assert expanded.shape == (1, 324)
    np.testing.assert_array_equal(expanded[0, :99], prefix[0, :99])
    np.testing.assert_array_equal(expanded[0, 99:162], current[99:162])
    np.testing.assert_array_equal(expanded[0, 162:], current[162:])


def test_v3_rtc_reverses_pi_correction_for_noise_to_clean_integration() -> None:
    latent = torch.tensor([[[1.0]]], requires_grad=True)
    terminal_action = latent.square()
    corrected = _apply_v3_pi_rtc_velocity_correction(
        torch.zeros_like(latent),
        latent,
        terminal_action,
        torch.zeros_like(terminal_action),
        torch.ones(1, 1, 1),
        torch.tensor([0.5]),
        max_guidance_weight=5.0,
    )

    # V3 uses a negative Euler dt. A positive returned velocity therefore
    # moves z toward zero, matching the previous zero-valued action prefix.
    assert torch.allclose(corrected, torch.tensor([[[4.0]]]))


def test_v3_backend_advertises_strict_rtc_support() -> None:
    backend = V3Stage2PolicyBackend.__new__(V3Stage2PolicyBackend)
    backend.store = SessionStore()
    backend.device = torch.device("cpu")
    backend.model = SimpleNamespace(camera_names=("first_person", "wrist_right"))
    backend.pred_horizon = 30
    backend.action_dim = 324
    backend.proprio_dim = 324

    assert backend.health().rtc_supported is True


def _v3_rgb_backend_for_history_test() -> V3Stage2PolicyBackend:
    backend = V3Stage2PolicyBackend.__new__(V3Stage2PolicyBackend)
    backend.device = torch.device("cpu")
    backend.model = SimpleNamespace(num_cameras=2)
    backend.visual_frame_stride = 8
    backend._rgb_history = deque(maxlen=9)
    return backend


def test_v3_runtime_rgb_history_matches_training_causal_indices() -> None:
    backend = _v3_rgb_backend_for_history_test()
    history = np.zeros((31, 2, 4, 4, 3), dtype=np.uint8)
    for step in range(31):
        history[step].fill(step)
    observation = PolicyObservation(
        robot_id="dexhand",
        platform_id="test",
        step=30,
        proprio=np.zeros(324, dtype=np.float32),
        image_rgb=history[-1],
        image_rgb_history=history,
        history_valid_mask=np.ones(31, dtype=bool),
        history_steps=np.arange(31, dtype=np.int64),
    )

    images, frame_validity, _ = backend._actor_images(observation)

    # Training's build_causal_visual_context_indices(30 FPS -> 4 FPS) returns
    # source/action-frame indices [22, 30], i.e. adjacent 4-FPS visual samples.
    assert images.shape == (1, 2, 2, 3, 4, 4)
    assert images[:, :, :, 0, 0, 0].tolist() == [[[22, 22], [30, 30]]]
    assert frame_validity.tolist() == [[True, True]]


def test_v3_runtime_rgb_history_matches_training_episode_start_clamp() -> None:
    backend = _v3_rgb_backend_for_history_test()
    history = np.zeros((4, 2, 4, 4, 3), dtype=np.uint8)
    for step in range(4):
        history[step].fill(step)
    observation = PolicyObservation(
        robot_id="dexhand",
        platform_id="test",
        step=3,
        proprio=np.zeros(324, dtype=np.float32),
        image_rgb=history[-1],
        image_rgb_history=history,
        history_valid_mask=np.ones(4, dtype=bool),
        history_steps=np.arange(4, dtype=np.int64),
    )

    images, frame_validity, _ = backend._actor_images(observation)

    assert images[:, :, :, 0, 0, 0].tolist() == [[[0, 0], [3, 3]]]
    assert frame_validity.tolist() == [[True, True]]


def test_checkpoint_directory_selects_highest_training_step(tmp_path: Path) -> None:
    run = tmp_path / "v3_run"
    run.mkdir()
    (run / "checkpoint_step_5000.pth").touch()
    expected = run / "checkpoint_step_90000.pth"
    expected.touch()
    (run / "checkpoint_step_40000.pth").touch()

    assert _resolve_checkpoint_path(str(tmp_path)) == expected.resolve()


def test_v2_native_variants_route_to_their_matching_configs() -> None:
    cases = {
        "dexjoco_dp_t_native44_intent_actor_20260814_000010": (
            "infer/configs/dexjoco_dp_t_native44_intent_actor_raw_video.yaml",
            "native44_intent_actor_dp_t",
            "mano_d324",
            "dexjoco_native_raw44",
        ),
        "dexjoco_dp_t_native44_latent_noise_20260814_003436": (
            "infer/configs/dexjoco_dp_t_native44_latent_noise_raw_video.yaml",
            "native_observation_latent_dit",
            "dexjoco_native_raw46",
            "mano_d324",
        ),
    }
    for run_name, (path, variant, proprio_space, action_space) in cases.items():
        assert _automatic_policy_config(run_name) == path
        cfg = load_config(REPO_ROOT / path)
        assert cfg["experiment"]["policy_variant"] == variant
        assert cfg["simulation"]["runner_mode"] == "v2_stage2"
        assert cfg["simulation"]["visual_mode"] == "rgb"
        assert cfg["simulation"]["proprio_space"] == proprio_space
        assert cfg["simulation"]["action_space"] == action_space


def test_native44_observation_latent_v2_repa_routes_to_native_stage1_profile() -> None:
    run_name = "dexjoco_dp_native44_observation_latent_v2_repa_20260815_000001"
    path = _automatic_policy_config(run_name)
    assert path == "infer/configs/dexjoco_dp_native44_observation_latent_v2_repa_raw_video.yaml"
    cfg = load_config(REPO_ROOT / path)
    assert cfg["experiment"]["policy_variant"] == "native_observation_latent_dit"
    assert cfg["common"]["action_dim"] == 44
    assert cfg["common"]["pred_horizon"] == 30
    assert cfg["model"]["latent_bottleneck"]["output_dim"] == 64
    assert cfg["model"]["action_decoder"]["action_dim"] == 44
    assert cfg["model"]["native_observation_condition"]["proprio_dim"] == 46
    assert cfg["simulation"]["action_space"] == "dexjoco_native_raw44"
    assert cfg["simulation"]["rtc_policy_hz"] == 20
    assert cfg["inference"]["num_inference_steps"] == 5


def test_native_rtc_policy_rate_override_does_not_change_d324_profiles() -> None:
    native_plan = EvaluationPlan(
        checkpoint=Path("native.pth"),
        run_name="native",
        policy_config=REPO_ROOT
        / "infer/configs/dexjoco_dp_native44_observation_latent_v2_repa_raw_video.yaml",
        task_names=("pick_bucket",),
        task_configs=(),
        batch_name="native",
        batch_dir=Path("native"),
    )
    d324_plan = EvaluationPlan(
        checkpoint=Path("d324.pth"),
        run_name="d324",
        policy_config=REPO_ROOT
        / "infer/configs/v2_stage2_encoded_state_latent_space_REPA_raw_video.yaml",
        task_names=("pick_bucket",),
        task_configs=(),
        batch_name="d324",
        batch_dir=Path("d324"),
    )
    batch = {"execution_mode": "strict_rtc", "policy_hz": 30, "controller_hz": 30}
    assert _policy_hz_for_plan(batch, native_plan) == 20
    assert _policy_hz_for_plan(batch, d324_plan) == 30


def test_native_observation_runtime_accepts_raw46_state_stats_and_masks_raw44() -> None:
    stats = {
        "statistics_version": "dexjoco_native_quantile_v1",
        "representation": "dexjoco_native",
        "semantic_field": "state",
        "dim": 46,
    }
    assert (
        _require_native_normalizer_stats(
            stats, expected_dim=46, semantic_field="state"
        )
        is stats
    )

    raw46 = np.zeros(46, dtype=np.float32)
    raw46[:7] = 1.0
    action = np.ones((3, 44), dtype=np.float32)
    masked = _mask_native_action_for_native_proprio(action, raw46)
    assert masked[:, :22].all()
    assert not masked[:, 22:].any()


def test_native_observation_demo_placeholder_uses_latent_width() -> None:
    backend = V2Stage2PolicyBackend.__new__(V2Stage2PolicyBackend)
    backend.policy_variant = "native_observation_latent_dit"
    backend.model = SimpleNamespace(latent_dim=64)
    backend.store = SessionStore()
    backend._proprio_history = deque()
    backend._rgb_history = deque()

    message = backend.encode_demo(
        demo_id="pick_bucket_ep000", demo_path=None, metadata={}
    )

    assert "does not use demo intent" in message
    assert tuple(backend.store.get().z_intent.shape) == (1, 1, 64)


def test_rtc_action_decode_keeps_native_and_d324_output_spaces_separate() -> None:
    observation_native = PolicyObservation(
        robot_id="dexhand",
        platform_id="test",
        step=0,
        proprio=np.r_[np.ones(7), np.zeros(39)].astype(np.float32),
    )
    native = V2Stage2PolicyBackend.__new__(V2Stage2PolicyBackend)
    native.policy_variant = "native_observation_latent_dit"
    native.stats = {
        "q01": np.full(44, -2.0, dtype=np.float32),
        "q99": np.full(44, 2.0, dtype=np.float32),
    }
    native_action = native._decode_normalized_action(
        np.zeros((3, 44), dtype=np.float32), observation_native
    )
    assert native_action.shape == (3, 44)
    assert not native_action[:, 22:].any()

    observation_d324 = PolicyObservation(
        robot_id="dexhand",
        platform_id="test",
        step=0,
        proprio=np.ones(324, dtype=np.float32),
    )
    d324 = V2Stage2PolicyBackend.__new__(V2Stage2PolicyBackend)
    d324.policy_variant = "latent_dit"
    d324.stats = {
        "statistics_version": "absolute_quantile_v1",
        "representation": "absolute_d324",
        "dim": 324,
        "q01": np.full(324, -1.0, dtype=np.float32),
        "q99": np.full(324, 1.0, dtype=np.float32),
    }
    d324_action = d324._decode_normalized_action(
        np.zeros((3, 324), dtype=np.float32), observation_d324
    )
    assert d324_action.shape == (3, 324)


def test_dp_inference_config_is_actor_only_rgb_scheduler_profile() -> None:
    cfg = load_config(REPO_ROOT / "infer/configs/dexjoco_dp_t_d324.yaml")
    assert cfg["experiment"]["method"] == "dexjoco_dp_t"
    assert cfg["simulation"] == {
        "runner_mode": "dexjoco_dp_t",
        "visual_mode": "rgb",
        "rgb_key": "model",
    }
    assert cfg["data"]["camera_names"] == ["first_person", "wrist_right"]
    assert cfg["model"]["observation_horizon"] == 2
    assert cfg["model"]["action_horizon"] == 8


def test_dp_runtime_history_uses_zero_causal_padding() -> None:
    current = np.ones((1, 2, 4, 4, 3), dtype=np.uint8)
    selected, valid = _select_causal_history(
        current,
        current_step=0,
        desired_steps=[-1, 0],
        row_steps=np.asarray([0]),
        fallback_shape=current.shape[1:],
    )
    assert selected.shape == (2, 2, 4, 4, 3)
    assert valid.tolist() == [False, True]
    assert not selected[0].any()
    assert selected[1].all()


def test_dp_runtime_masks_inactive_d324_hand() -> None:
    proprio = np.zeros((1, 324), dtype=np.float32)
    proprio[0, 162 + 96 : 162 + 99] = [0.4, 0.0, 0.3]
    mask = _runtime_hand_mask(proprio)
    assert mask.shape == (1, 324)
    assert not mask[0, :162].any()
    assert mask[0, 162:].all()
