from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from dex_runtime.infra.contracts.action_contract import ActionContract, ROBOT_DOF
from dex_runtime.infra.contracts.observation_contract import Observation
from dex_runtime.infra.runners.base import InferenceResult, RunnerConfig
from dex_runtime.infra.runners.dummy_runner import DummyRunner
from dex_runtime.infra.server.official_dp_action_chunk_manager import (
    OfficialDPActionChunkManager,
    OfficialDPActionChunkManagerConfig,
    _BufferedAction,
)


class IndexedActionRunner(DummyRunner):
    def __init__(self, horizon: int = 8) -> None:
        super().__init__(
            RunnerConfig(
                action_contract=ActionContract(
                    action_space=ROBOT_DOF,
                    horizon=horizon,
                    dof=44,
                    normalized=False,
                )
            )
        )
        self.observations: list[Observation] = []

    def infer(self, observation: Observation) -> InferenceResult:
        self.observations.append(observation)
        action = np.zeros((self.config.action_contract.horizon, 44), dtype=np.float32)
        action[:, 0] = np.arange(len(action), dtype=np.float32)
        return InferenceResult(action=action, action_contract=self.config.action_contract)


def _observation(step: int) -> Observation:
    return Observation(
        robot_id="dexhand",
        platform_id="test",
        step=step,
        proprio=np.zeros(46, dtype=np.float32),
        timestamp=step / 30.0,
    )


def test_official_dp_stays_during_initial_async_inference_then_discards_late_prefix() -> None:
    runner = IndexedActionRunner(horizon=8)
    manager = OfficialDPActionChunkManager(runner)
    first = manager.act(
        _observation(0), sim_step=0, policy_step=0, timestamp=0.0, return_horizon=1
    )
    assert first.source == "official_dp_stay"
    assert first.prefetch_started
    assert manager._inflight is not None
    manager._inflight.result(timeout=2.0)

    second = manager.act(
        _observation(1), sim_step=1, policy_step=1, timestamp=1 / 30.0, return_horizon=1
    )
    assert second.source == "official_dp_buffer"
    # Chunk timestamp was zero, so action[0] arrived too late and action[1]
    # becomes the command for simulator timestamp one.
    assert second.actions[0, 0] == 1.0
    assert runner.observations[0].metadata["official_dp_repeat_initial_observation"] is True
    assert runner.observations[0].history_steps.tolist() == [-1, 0]
    assert runner.observations[0].proprio_history.shape == (2, 46)


def test_official_dp_replans_below_half_of_action_horizon() -> None:
    runner = IndexedActionRunner(horizon=8)
    manager = OfficialDPActionChunkManager(
        runner,
        OfficialDPActionChunkManagerConfig(replan_ratio=0.5),
    )
    manager._actions.extend(
        _BufferedAction(np.zeros(44, dtype=np.float32), timestamp, 1)
        for timestamp in range(4)
    )
    manager.act(_observation(0), sim_step=0, policy_step=0, timestamp=0.0, return_horizon=1)
    assert manager._inflight is None
    manager.act(
        _observation(1), sim_step=1, policy_step=1, timestamp=1 / 30.0, return_horizon=1
    )
    assert manager._inflight is not None


def test_official_dp_overlap_blend_keeps_old_head_and_adopts_new_tail() -> None:
    runner = IndexedActionRunner(horizon=8)
    manager = OfficialDPActionChunkManager(runner)
    for timestamp in range(4, 8):
        old = np.zeros(44, dtype=np.float32)
        manager._actions.append(_BufferedAction(old, timestamp, 1))
    new = np.full((6, 44), 10.0, dtype=np.float32)
    new[:, 3:6] = 0.0
    new[:, 25:28] = 0.0
    manager._merge_completed_chunk(new, start_timestamp=4, chunk_id=2, now=4)
    values = [float(item.action[0]) for item in manager._actions]
    assert np.allclose(values[:4], [0.0, 10.0 / 3.0, 20.0 / 3.0, 10.0])
    assert np.allclose(values[4:], [10.0, 10.0])


def test_official_dp_uses_geodesic_rotation_interpolation() -> None:
    old = np.zeros(44, dtype=np.float32)
    new = np.zeros(44, dtype=np.float32)
    old[3:6] = [0.0, 0.0, np.deg2rad(170.0)]
    new[3:6] = [0.0, 0.0, np.deg2rad(-170.0)]
    midpoint = OfficialDPActionChunkManager._interpolate_action(old, new, 0.5)
    angle = np.linalg.norm(R.from_rotvec(midpoint[3:6]).as_rotvec())
    assert np.isclose(angle, np.pi, atol=1e-5)
