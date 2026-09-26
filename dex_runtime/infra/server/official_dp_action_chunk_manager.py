"""DexJoCo's upstream Diffusion Policy asynchronous execution protocol.

This manager intentionally stays separate from the timestamp-resampling and
PI-RTC manager.  It follows the reference evaluator's discrete simulator-step
semantics: infer asynchronously, request a new plan below a half-buffer
threshold, discard actions that arrived late, and blend overlapping plans.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation as R

from dex_runtime.infra.contracts.observation_contract import Observation
from dex_runtime.infra.runners.base import RuntimeRunner
from dex_runtime.infra.server.strict_action_chunk_manager import (
    StrictActResult,
    StrictObserveResult,
)


@dataclass(frozen=True)
class OfficialDPActionChunkManagerConfig:
    controller_hz: float = 30.0
    replan_ratio: float = 0.5

    def __post_init__(self) -> None:
        if self.controller_hz <= 0:
            raise ValueError("controller_hz must be positive")
        if not 0.0 < self.replan_ratio <= 1.0:
            raise ValueError("official DP replan_ratio must be in (0, 1]")


@dataclass(frozen=True)
class _BufferedAction:
    action: np.ndarray
    timestamp: int
    chunk_id: int


class OfficialDPActionChunkManager:
    """Implement the official discrete-step DP action-buffer protocol."""

    def __init__(
        self,
        runner: RuntimeRunner,
        config: OfficialDPActionChunkManagerConfig | None = None,
    ) -> None:
        self.runner = runner
        self.config = config or OfficialDPActionChunkManagerConfig()
        contract = runner.config.action_contract
        if int(contract.dof) not in {22, 44}:
            raise ValueError(
                "official_dp requires native single/dual-arm actions with dof 22 or 44; "
                f"got {contract.dof}"
            )
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dex_official_dp")
        self._actions: deque[_BufferedAction] = deque()
        self._observations: deque[tuple[int, Observation]] = deque(maxlen=2)
        self._inflight: Future[tuple[np.ndarray, int, int, float]] | None = None
        self._next_chunk_id = 1
        self._last_sim_step = -1
        self._last_action: np.ndarray | None = None
        self._latencies: deque[float] = deque(maxlen=64)
        self._latency_ema_ms: float | None = None
        self._stale_discarded = 0
        self._underflow_count = 0
        self._hold_last_count = 0
        self._prefetch_failures = 0
        self._prefetch_started = False

    def reset(self) -> None:
        self._actions.clear()
        self._observations.clear()
        if self._inflight is not None:
            self._inflight.cancel()
            if not self._inflight.cancelled():
                try:
                    self._inflight.result()
                except Exception:
                    pass
        self._inflight = None
        self._next_chunk_id = 1
        self._last_sim_step = -1
        self._last_action = None
        self._latencies.clear()
        self._latency_ema_ms = None
        self._stale_discarded = 0
        self._underflow_count = 0
        self._hold_last_count = 0
        self._prefetch_failures = 0
        self._prefetch_started = False

    def shutdown(self) -> None:
        self.reset()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def observe(
        self,
        observation: Observation,
        *,
        sim_step: int,
        policy_step: int,
        timestamp: float,
        **_: object,
    ) -> StrictObserveResult:
        del policy_step, timestamp
        self._validate_step(sim_step)
        self._record_observation(observation, int(sim_step))
        self._prefetch_started = False
        self._consume_inference(int(sim_step))
        self._maybe_start_inference(observation, int(sim_step))
        return self._observe_result()

    def act(
        self,
        observation: Observation,
        *,
        sim_step: int,
        policy_step: int,
        timestamp: float,
        return_horizon: int = 0,
        **_: object,
    ) -> StrictActResult:
        del policy_step
        if int(return_horizon) not in {0, 1}:
            raise ValueError("official_dp executes exactly one simulator action per call")
        now = int(sim_step)
        self._validate_step(now)
        self._record_observation(observation, now)
        self._prefetch_started = False
        self._consume_inference(now)
        self._maybe_start_inference(observation, now)

        source = "official_dp_buffer"
        chunk_id = 0
        if self._actions and self._actions[0].timestamp == now:
            item = self._actions.popleft()
            action = np.asarray(item.action, dtype=np.float32)
            chunk_id = int(item.chunk_id)
            self._last_action = action.copy()
        else:
            # The upstream evaluator calls env.stay() while inference has not
            # produced an action.  The caller recognizes this source string;
            # zeros are only a shape-correct transport placeholder.
            action = np.zeros(int(self.runner.config.action_contract.dof), dtype=np.float32)
            source = "official_dp_stay"
            self._underflow_count += 1
            self._hold_last_count += 1

        action_time = float(timestamp)
        return StrictActResult(
            actions=action[None],
            action_timestamps=np.asarray([action_time], dtype=np.float64),
            policy_target_timestamps=np.asarray([action_time], dtype=np.float64),
            controller_target_timestamps=np.asarray([action_time], dtype=np.float64),
            controller_steps=np.asarray([now], dtype=np.int64),
            chunk_id=chunk_id,
            buffer_remaining=len(self._actions),
            source=source,
            effective_return_horizon=1,
            recommended_return_horizon=1,
            latency_ms=self._latencies[-1] if self._latencies else None,
            latency_p95_ms=self._latency_p95(),
            latency_ema_ms=self._latency_ema_ms,
            stale_discarded=self._stale_discarded,
            underflow_count=self._underflow_count,
            hold_last_count=self._hold_last_count,
            prefetch_started=self._prefetch_started,
            inflight=self._inflight is not None,
            prefetch_failures=self._prefetch_failures,
            rtc_supported=False,
            rtc_used=False,
            message=f"official_dp replan_ratio={self.config.replan_ratio:g}",
        )

    def _validate_step(self, sim_step: int) -> None:
        if int(sim_step) < self._last_sim_step:
            raise ValueError("sim_step moved backwards")
        self._last_sim_step = max(self._last_sim_step, int(sim_step))

    def _maybe_start_inference(self, observation: Observation, now: int) -> None:
        horizon = int(self.runner.config.action_contract.horizon)
        if self._inflight is not None or len(self._actions) >= self.config.replan_ratio * horizon:
            return
        chunk_id = self._next_chunk_id
        self._next_chunk_id += 1
        metadata = dict(observation.metadata or {})
        metadata["official_dp_repeat_initial_observation"] = True
        history = [item for _, item in self._observations]
        if len(history) == 1:
            history = [history[0], history[0]]
        proprio_history = np.stack(
            [np.asarray(item.proprio, dtype=np.float32) for item in history[-2:]], axis=0
        )
        image_history = None
        if len(history) >= 2 and all(item.image_rgb is not None for item in history[-2:]):
            image_history = np.stack(
                [np.asarray(item.image_rgb) for item in history[-2:]], axis=0
            )
        official_observation = replace(
            observation,
            metadata=metadata,
            proprio_history=proprio_history,
            image_rgb_history=image_history,
            history_valid_mask=np.ones(2, dtype=bool),
            history_steps=np.asarray([now - 1, now], dtype=np.int64),
        )
        self._inflight = self._executor.submit(
            self._infer,
            official_observation,
            now,
            chunk_id,
        )
        self._prefetch_started = True

    def _record_observation(self, observation: Observation, sim_step: int) -> None:
        item = (int(sim_step), observation)
        if self._observations and self._observations[-1][0] == int(sim_step):
            self._observations[-1] = item
        else:
            self._observations.append(item)

    def _infer(
        self,
        observation: Observation,
        start_timestamp: int,
        chunk_id: int,
    ) -> tuple[np.ndarray, int, int, float]:
        started = perf_counter()
        result = self.runner.infer(observation)
        latency_ms = (perf_counter() - started) * 1000.0
        actions = np.asarray(result.action, dtype=np.float32)
        contract = self.runner.config.action_contract
        if actions.shape != (int(contract.horizon), int(contract.dof)):
            raise ValueError(
                f"runner action must match {contract.shape()}, got {list(actions.shape)}"
            )
        return actions, int(start_timestamp), int(chunk_id), latency_ms

    def _consume_inference(self, now: int) -> None:
        while self._actions and self._actions[0].timestamp < now:
            self._actions.popleft()
            self._stale_discarded += 1
        if self._inflight is None or not self._inflight.done():
            return
        try:
            actions, start, chunk_id, latency_ms = self._inflight.result()
            self._record_latency(latency_ms)
            self._merge_completed_chunk(actions, start, chunk_id, now)
        except Exception:
            self._prefetch_failures += 1
        finally:
            self._inflight = None

    def _merge_completed_chunk(
        self,
        actions: np.ndarray,
        start_timestamp: int,
        chunk_id: int,
        now: int,
    ) -> None:
        end = int(start_timestamp) + len(actions)
        if end <= now:
            self._stale_discarded += 1
            return
        clipped = np.asarray(actions[max(0, now - int(start_timestamp)) :], dtype=np.float32)
        new_start = max(now, int(start_timestamp))

        if self._actions:
            if self._actions[0].timestamp != now:
                raise RuntimeError("official DP action buffer must start at the current timestamp")
            buffer_end = self._actions[-1].timestamp + 1
        else:
            buffer_end = now
        overlap_end = min(end, buffer_end)
        overlap_len = max(0, overlap_end - new_start)
        for ts in range(new_start, overlap_end):
            buffer_index = ts - now
            action_index = ts - new_start
            weight = 1.0 if overlap_len == 1 else (ts - new_start) / (overlap_len - 1)
            old = self._actions[buffer_index]
            blended = self._interpolate_action(old.action, clipped[action_index], weight)
            self._actions[buffer_index] = _BufferedAction(blended, ts, int(chunk_id))
        for ts in range(max(buffer_end, new_start), end):
            action_index = ts - new_start
            self._actions.append(
                _BufferedAction(clipped[action_index].copy(), ts, int(chunk_id))
            )

    @staticmethod
    def _interpolate_action(old: np.ndarray, new: np.ndarray, weight: float) -> np.ndarray:
        old = np.asarray(old, dtype=np.float32)
        new = np.asarray(new, dtype=np.float32)
        output = ((1.0 - weight) * old + weight * new).astype(np.float32)
        for rotation_start in (3, 25) if len(output) == 44 else (3,):
            r0 = R.from_rotvec(old[rotation_start : rotation_start + 3])
            r1 = R.from_rotvec(new[rotation_start : rotation_start + 3])
            relative = (r0.inv() * r1).as_rotvec()
            output[rotation_start : rotation_start + 3] = (
                r0 * R.from_rotvec(relative * float(weight))
            ).as_rotvec().astype(np.float32)
        return output

    def _record_latency(self, value: float) -> None:
        value = float(value)
        self._latencies.append(value)
        self._latency_ema_ms = (
            value
            if self._latency_ema_ms is None
            else 0.2 * value + 0.8 * self._latency_ema_ms
        )

    def _latency_p95(self) -> float | None:
        if not self._latencies:
            return None
        return float(np.percentile(np.asarray(self._latencies), 95))

    def _observe_result(self) -> StrictObserveResult:
        return StrictObserveResult(
            buffer_remaining=len(self._actions),
            chunk_id=self._actions[0].chunk_id if self._actions else 0,
            recommended_return_horizon=1,
            latency_p95_ms=self._latency_p95(),
            latency_ema_ms=self._latency_ema_ms,
            stale_discarded=self._stale_discarded,
            underflow_count=self._underflow_count,
            hold_last_count=self._hold_last_count,
            prefetch_started=self._prefetch_started,
            inflight=self._inflight is not None,
            prefetch_failures=self._prefetch_failures,
            rtc_supported=False,
            rtc_used=False,
            message=f"official_dp replan_ratio={self.config.replan_ratio:g}",
        )
