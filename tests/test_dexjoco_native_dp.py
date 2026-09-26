import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from dataset.dexjoco_native import (
    d324_to_native_action,
    d324_to_native_state,
    native_action_to_d324,
    normalize_native,
    unnormalize_native,
)
from dex_runtime.infra.adapters.action_resampler import resample_native_actions
from dex_runtime.windows_local.d324_adapter import (
    D324AdapterConfig,
    DexJoCoD324Adapter,
    _invert_two_axis_rotation,
    _rotation_6d_to_matrix,
)
from dex_runtime.windows_local.run_eval import _observation_to_native_raw46


def _rot6d(rotation: R) -> np.ndarray:
    return rotation.as_matrix()[:, :2].reshape(-1, order="F").astype(np.float32)


def _single_right_d324() -> tuple[np.ndarray, np.ndarray]:
    d324 = np.zeros((1, 324), dtype=np.float32)
    mask = np.zeros_like(d324)
    base = 162
    d324[0, base + 90 : base + 96] = _rot6d(R.identity())
    d324[0, base + 96 : base + 99] = [0.1, 0.2, 0.3]
    # Identity finger rotations produce a deterministic IK target.
    for slot in range(15):
        d324[0, base + slot * 6 : base + (slot + 1) * 6] = _rot6d(R.identity())
    mask[0, base:] = 1.0
    return d324, mask


def test_d324_extracts_right_first_raw44_and_raw46():
    d324, mask = _single_right_d324()
    action, action_mask = d324_to_native_action(d324, mask)
    state, state_mask = d324_to_native_state(d324, mask)
    assert action.shape == (1, 44)
    assert state.shape == (1, 46)
    assert action_mask[0, :22].all() and not action_mask[0, 22:].any()
    assert state_mask[0, :7].all() and state_mask[0, 14:30].all()
    assert not state_mask[0, 7:14].any() and not state_mask[0, 30:46].any()
    np.testing.assert_allclose(np.linalg.norm(state[0, 3:7]), 1.0, atol=1e-6)


def test_native_normalizer_round_trip():
    stats = {"q01": [-2.0, 0.0], "q99": [2.0, 4.0]}
    values = np.asarray([[1.0, 3.0]], dtype=np.float32)
    np.testing.assert_allclose(unnormalize_native(normalize_native(values, stats), stats), values)


def test_native_rotvec_resampling_uses_shortest_path():
    a = np.zeros((2, 44), dtype=np.float32)
    a[0, 3:6] = [0.0, 0.0, np.pi - 0.1]
    a[1, 3:6] = [0.0, 0.0, -np.pi + 0.1]
    midpoint = resample_native_actions(a, [0.0, 1.0], [0.5])[0]
    assert np.isclose(np.linalg.norm(midpoint[3:6]), np.pi, atol=1e-5)


def test_single_arm_observation_packs_native_raw46():
    state = np.arange(23, dtype=np.float32)
    packed = _observation_to_native_raw46({"state": state}, dual_arm=False)
    np.testing.assert_array_equal(packed[:7], state[:7])
    np.testing.assert_array_equal(packed[14:30], state[7:23])
    np.testing.assert_array_equal(packed[7:14], 0)
    np.testing.assert_array_equal(packed[30:46], 0)


def test_native_configs_are_isolated_and_dimensioned():
    import yaml

    train = yaml.safe_load(Path("configs/train/dexjoco_dp_t_native44.yaml").read_text())
    infer = yaml.safe_load(Path("infer/configs/dexjoco_dp_t_native44.yaml").read_text())
    assert train["experiment"]["method"] == "dexjoco_dp_t_native44"
    assert train["model"]["action_dim"] == 44
    assert train["model"]["proprio_dim"] == 46
    assert infer["simulation"]["native_robot_space"] is True


def test_native_adapter_executes_right_raw22_directly():
    adapter = DexJoCoD324Adapter(D324AdapterConfig(max_wrist_delta=None, max_hand_delta=None))
    raw44 = np.arange(44, dtype=np.float32)
    np.testing.assert_array_equal(adapter.native_action_to_env_action(raw44, dual_arm=False), raw44[:22])
    np.testing.assert_array_equal(adapter.native_action_to_env_action(raw44, dual_arm=True), raw44)


def test_native_raw44_to_d324_preserves_tcp_pose_contract():
    raw44 = np.zeros((1, 44), dtype=np.float32)
    raw44[0, 0:3] = [0.1, 0.2, 0.3]
    raw44[0, 3:6] = [0.1, -0.2, 0.05]
    raw44[0, 22:25] = [-0.1, 0.25, 0.4]
    raw44[0, 25:28] = [-0.05, 0.15, 0.2]
    adapter = DexJoCoD324Adapter(D324AdapterConfig(max_wrist_delta=None, max_hand_delta=None))
    d324 = native_action_to_d324(raw44, adapter=adapter)
    recovered, _ = d324_to_native_action(d324, adapter=adapter)
    np.testing.assert_allclose(recovered[:, :6], raw44[:, :6], atol=2e-5)
    np.testing.assert_allclose(recovered[:, 22:28], raw44[:, 22:28], atol=2e-5)


def test_allegro_mcp_analytic_inverse_matches_fk_for_both_hands():
    from dataset.converter.dexjoco_converter import AllegroFK, default_allegro_model_path

    samples = {
        "ff": np.asarray([0.31, 1.22], dtype=np.float32),
        "mf": np.asarray([-0.28, 0.73], dtype=np.float32),
        "rf": np.asarray([0.17, 1.48], dtype=np.float32),
        "th": np.asarray([1.11, 0.82], dtype=np.float32),
    }
    for side in ("right", "left"):
        fk = AllegroFK(default_allegro_model_path(), side)
        for prefix, expected in samples.items():
            rot6d = fk._local_joint_rotation(prefix, [0, 1], expected)
            actual = _invert_two_axis_rotation(
                fk, prefix, _rotation_6d_to_matrix(rot6d)
            )
            np.testing.assert_allclose(actual, expected, atol=1e-6)
