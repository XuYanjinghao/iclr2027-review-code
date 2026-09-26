from __future__ import annotations

from threading import Event, Thread

import numpy as np
import pytest
import torch

from dex_runtime.infra.adapters.action_resampler import (
    resample_d324_actions,
    rotation_6d_to_matrix,
)
from dex_runtime.infra.contracts.action_contract import ActionContract
from dex_runtime.infra.contracts.observation_contract import Observation
from dex_runtime.infra.contracts.time_axis import TimedActionChunk
from dex_runtime.infra.runners.base import InferenceResult, RunnerConfig
from dex_runtime.infra.runners.dummy_runner import DummyRunner
from dex_runtime.infra.server.strict_action_chunk_manager import (
    StrictActionChunkManager,
    StrictActionChunkManagerConfig,
)
from infer.policy.pi_rtc import (
    apply_pi_rtc_velocity_correction,
    get_prefix_weights,
    pi_rtc_guidance_weight,
)
from models.rdt.model import DexDiT


class RecordingRtcRunner(DummyRunner):
    def __init__(self, config: RunnerConfig) -> None:
        super().__init__(config)
        self.rtc_calls: list[tuple[np.ndarray, int, int, str, float]] = []
        self.rtc_observations: list[Observation] = []

    @property
    def rtc_supported(self) -> bool:
        return True

    def infer(self, observation):
        result = super().infer(observation)
        return InferenceResult(
            action=result.action,
            action_contract=result.action_contract,
            model_action=np.asarray(result.action, dtype=np.float32).copy(),
        )

    def infer_strict(
        self,
        observation,
        *,
        previous_action_chunk,
        inference_delay: int,
        execute_horizon: int,
        prefix_attention_schedule: str = "exp",
        max_guidance_weight: float = 5.0,
    ):
        previous = np.asarray(previous_action_chunk, dtype=np.float32).copy()
        self.rtc_observations.append(observation)
        self.rtc_calls.append(
            (
                previous,
                int(inference_delay),
                int(execute_horizon),
                str(prefix_attention_schedule),
                float(max_guidance_weight),
            )
        )
        return self.infer(observation)


def _timed_test_chunk(
    *,
    start: float = 1.0,
    count: int = 20,
    start_policy_step: int = 0,
) -> TimedActionChunk:
    actions = np.zeros((count, 324), dtype=np.float32)
    actions[:, 96] = np.arange(count, dtype=np.float32)
    return TimedActionChunk(
        start_policy_step=start_policy_step,
        start_timestamp=start,
        policy_dt=0.05,
        actions=actions,
        chunk_id=1,
        model_actions=actions.copy(),
    )


def test_pi_prefix_weights_match_public_exponential_schedule() -> None:
    weights = get_prefix_weights(2, 6, 10, "exp")
    assert weights.shape == (10,)
    assert torch.allclose(weights[:2], torch.ones(2))
    assert torch.all(weights[2:6][:-1] > weights[2:6][1:])
    assert torch.all(weights[6:] == 0)


def test_pi_guidance_weight_matches_public_clipping_formula() -> None:
    weights = pi_rtc_guidance_weight(torch.tensor([0.0, 0.5, 0.9]), 5.0)
    assert torch.allclose(weights, torch.tensor([5.0, 2.0, 5.0]), atol=1e-5)


def test_pi_vjp_correction_backpropagates_through_decoder() -> None:
    latent = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
    terminal_action = latent.square()
    previous = torch.zeros_like(terminal_action)
    weights = torch.ones(1, 1, 1)
    velocity = torch.zeros_like(latent)
    corrected = apply_pi_rtc_velocity_correction(
        velocity,
        latent,
        terminal_action,
        previous,
        weights,
        torch.tensor([0.5]),
        max_guidance_weight=5.0,
    )
    assert torch.allclose(corrected, torch.tensor([[[-4.0, -32.0]]]))


def test_d324_resampler_uses_timestamps_and_rotation_geometry() -> None:
    actions = np.zeros((2, 324), dtype=np.float32)
    actions[0, 3:9] = [1, 0, 0, 0, 1, 0]
    actions[1, 3:9] = [0, 1, 0, -1, 0, 0]
    actions[1, 96] = 1.0
    sampled = resample_d324_actions(actions, [0.0, 0.05], [0.02, 0.04])
    assert sampled.shape == (2, 324)
    assert np.isclose(sampled[0, 96], 0.4, atol=1e-5)
    rot = rotation_6d_to_matrix(sampled[0, 3:9])
    assert np.all(np.isfinite(rot))
    assert abs(float(np.sqrt(np.sum(rot[:, 0] ** 2))) - 1.0) < 1e-5


def test_strict_manager_keeps_controller_and_policy_steps_separate() -> None:
    runner = DummyRunner(RunnerConfig(action_contract=ActionContract(horizon=50, dof=324)))
    runner.encode_demo(demo_id="demo", demo_path=None, metadata={})
    manager = StrictActionChunkManager(runner)
    obs = Observation(
        robot_id="dexhand",
        platform_id="test",
        step=0,
        proprio=np.zeros(324, dtype=np.float32),
        timestamp=0.0,
    )
    first = manager.act(obs, sim_step=0, policy_step=0, timestamp=0.0, return_horizon=1)
    second = manager.act(obs, sim_step=1, policy_step=0, timestamp=0.02, return_horizon=1)
    assert first.controller_steps.tolist() == [0]
    assert second.controller_steps.tolist() == [1]
    assert first.action_timestamps[0] < second.action_timestamps[0]


def test_strict_manager_reset_drains_running_prefetch() -> None:
    runner = DummyRunner(RunnerConfig(action_contract=ActionContract(horizon=50, dof=324)))
    manager = StrictActionChunkManager(runner)
    started = Event()
    release = Event()
    finished = Event()

    def running_prefetch():
        started.set()
        release.wait()
        finished.set()
        return _timed_test_chunk(), 1.0, 0, 0

    manager._inflight = manager._executor.submit(running_prefetch)
    assert started.wait(timeout=1.0)
    reset_thread = Thread(target=manager.reset)
    reset_thread.start()
    reset_thread.join(timeout=0.05)
    assert reset_thread.is_alive()
    release.set()
    reset_thread.join(timeout=1.0)
    assert not reset_thread.is_alive()
    assert finished.is_set()
    assert manager._inflight is None


def test_strict_manager_reset_preserves_device_latency_estimate() -> None:
    runner = DummyRunner(RunnerConfig(action_contract=ActionContract(horizon=50, dof=324)))
    manager = StrictActionChunkManager(runner)
    manager._record_latency(425.0)
    manager.reset()
    assert manager._latency_p95() == pytest.approx(425.0)
    assert manager._latency_ema_ms == pytest.approx(425.0)


def test_strict_scheduler_clamps_return_horizon_to_chunk_time_coverage() -> None:
    runner = DummyRunner(RunnerConfig(action_contract=ActionContract(horizon=8, dof=324)))
    manager = StrictActionChunkManager(
        runner,
        StrictActionChunkManagerConfig(
            policy_hz=20.0,
            controller_hz=50.0,
            safety_margin_ms=0.0,
        ),
    )
    manager._record_latency(1000.0)
    # Eight actions at 20 Hz span 0.35 s, hence at most 18 controller samples.
    assert manager._max_controller_horizon() == 18
    assert manager._recommended_horizon() == 18
    assert manager._effective_horizon(100) == 18


def test_temporal_ensemble_is_opt_in_per_backend() -> None:
    class EnsembleRunner(DummyRunner):
        pass

    runner = EnsembleRunner(RunnerConfig(action_contract=ActionContract(horizon=4, dof=324)))
    runner.backend = type("Backend", (), {"strict_temporal_ensemble_decay": 0.0})()
    manager = StrictActionChunkManager(
        runner,
        StrictActionChunkManagerConfig(policy_hz=20.0, controller_hz=20.0),
    )
    first = _timed_test_chunk(start=0.0, count=4, start_policy_step=0)
    second_actions = np.zeros((4, 324), dtype=np.float32)
    second_actions[:, 96] = 10.0
    second = TimedActionChunk(
        start_policy_step=1,
        start_timestamp=0.05,
        policy_dt=0.05,
        actions=second_actions,
        chunk_id=2,
    )
    manager._chunks = [first, second]
    sampled = manager._resample(np.asarray([0.05]), policy_step=1, mode="strict_scheduler")
    assert np.isclose(sampled[0, 96], 5.5)


def test_strict_rtc_uses_zero_order_hold_without_interpolation() -> None:
    runner = RecordingRtcRunner(RunnerConfig(action_contract=ActionContract(horizon=6, dof=324)))
    manager = StrictActionChunkManager(runner)
    chunk = _timed_test_chunk(start=0.0, count=6)
    manager._chunks = [chunk]
    target_times = np.asarray([0.0, 0.02, 0.04, 0.06, 0.08, 0.10], dtype=np.float64)
    sampled = manager._resample(target_times, policy_step=0, mode="strict_rtc")
    assert sampled[:, 96].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 2.0]


def test_strict_rtc_rejects_scheduler_only_runner() -> None:
    runner = DummyRunner(RunnerConfig(action_contract=ActionContract(horizon=50, dof=324)))
    runner.encode_demo(demo_id="demo", demo_path=None, metadata={})
    manager = StrictActionChunkManager(runner)
    obs = Observation(
        robot_id="dexhand",
        platform_id="test",
        step=0,
        proprio=np.zeros(324, dtype=np.float32),
        timestamp=0.0,
    )
    with pytest.raises(RuntimeError, match="lacks differentiable PI RTC support"):
        manager.act(
            obs,
            sim_step=0,
            policy_step=0,
            timestamp=0.0,
            return_horizon=1,
            execution_mode="strict_rtc",
        )


def test_rtc_previous_chunk_is_shifted_in_model_space_and_zero_padded() -> None:
    runner = RecordingRtcRunner(RunnerConfig(action_contract=ActionContract(horizon=50, dof=324)))
    manager = StrictActionChunkManager(runner, StrictActionChunkManagerConfig(safety_margin_ms=0.0))
    current = _timed_test_chunk(start=1.0, count=50, start_policy_step=10)
    manager._rtc_current_generation = current
    previous = manager._rtc_aligned_previous_chunk(22)
    assert previous.shape == (50, 324)
    assert previous[:38, 96].tolist() == list(np.arange(12, 50, dtype=np.float32))
    assert previous[38:, 96].tolist() == [0.0] * 12


def test_rtc_delay_uses_conservative_max_latency_queue() -> None:
    runner = RecordingRtcRunner(RunnerConfig(action_contract=ActionContract(horizon=50, dof=324)))
    manager = StrictActionChunkManager(runner, StrictActionChunkManagerConfig(safety_margin_ms=0.0))
    manager._record_latency(80.0)
    manager._record_latency(210.0)
    manager._record_latency(120.0)
    assert manager._rtc_delay_steps() == 5
    assert manager._rtc_schedule_parameters() == (5, 12)


def test_rtc_schedule_rejects_pi_constraint_violation() -> None:
    runner = RecordingRtcRunner(RunnerConfig(action_contract=ActionContract(horizon=30, dof=324)))
    manager = StrictActionChunkManager(
        runner,
        StrictActionChunkManagerConfig(
            safety_margin_ms=0.0,
            max_rtc_delay_steps=25,
            rtc_execute_horizon=20,
        ),
    )
    manager._record_latency(1250.0)
    with pytest.raises(RuntimeError, match="d <= s <= H-d"):
        manager._rtc_schedule_parameters()


def test_strict_rtc_bootstrap_then_prefetches_pi_guided_chunk() -> None:
    runner = RecordingRtcRunner(RunnerConfig(action_contract=ActionContract(horizon=50, dof=324)))
    runner.encode_demo(demo_id="demo", demo_path=None, metadata={})
    manager = StrictActionChunkManager(
        runner,
        StrictActionChunkManagerConfig(safety_margin_ms=0.0),
    )
    obs = Observation(
        robot_id="dexhand",
        platform_id="test",
        step=0,
        proprio=np.zeros(324, dtype=np.float32),
        timestamp=0.0,
    )
    first = manager.act(
        obs,
        sim_step=0,
        policy_step=0,
        timestamp=0.0,
        return_horizon=1,
        execution_mode="strict_rtc",
    )
    assert first.source == "rtc_bootstrap"
    manager._record_latency(110.0)
    for policy_step in range(1, 12):
        manager.observe(
            Observation(
                robot_id="dexhand",
                platform_id="test",
                step=policy_step,
                proprio=np.full(324, policy_step, dtype=np.float32),
                timestamp=policy_step * 0.05,
            ),
            sim_step=int(policy_step * 2.5),
            policy_step=policy_step,
            timestamp=policy_step * 0.05,
            execution_mode="strict_rtc",
        )
    boundary_obs = Observation(
        robot_id="dexhand",
        platform_id="test",
        step=12,
        proprio=np.zeros(324, dtype=np.float32),
        timestamp=0.6,
    )
    observed = manager.observe(
        boundary_obs,
        sim_step=30,
        policy_step=12,
        timestamp=0.6,
        execution_mode="strict_rtc",
    )
    assert observed.prefetch_started
    assert manager._inflight is not None
    manager._inflight.result(timeout=2.0)
    manager._consume_prefetch()
    assert len(runner.rtc_calls) == 1
    previous, delay, execute, schedule, beta = runner.rtc_calls[0]
    assert delay == 3
    assert execute == 12
    assert previous.shape == (50, 324)
    assert schedule == "exp"
    assert beta == 5.0
    assert runner.rtc_observations[0].history_steps.tolist() == list(range(13))


def test_dexdit_accepts_per_token_flow_timesteps() -> None:
    model = DexDiT(
        output_dim=4,
        horizon=3,
        hidden_size=16,
        depth=1,
        num_heads=4,
        intent_cond_len=2,
        vision_cond_len=2,
        proprio_dim=4,
        intent_dim=16,
        vision_dim=16,
        dtype=torch.float32,
    ).eval()
    noisy = torch.zeros(2, 3, 4)
    proprio = torch.zeros(2, 1, 4)
    timesteps = torch.tensor([[0.1, 0.2, 0.3], [0.7, 0.8, 0.9]])
    intent = torch.zeros(2, 2, 16)
    vision = torch.zeros(2, 2, 16)
    output = model(noisy, proprio, timesteps, intent, vision)
    assert output.shape == (2, 3, 4)
