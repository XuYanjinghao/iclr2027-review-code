"""Timestamped action scheduling for strict 20 Hz policy / 50 Hz control."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Optional

import numpy as np

from dex_runtime.infra.adapters.action_resampler import resample_actions
from dex_runtime.infra.contracts.observation_contract import Observation
from dex_runtime.infra.contracts.time_axis import TimedActionChunk
from dex_runtime.infra.runners.base import RuntimeRunner


@dataclass(frozen=True)
class StrictActionChunkManagerConfig:
    policy_hz: float = 20.0
    controller_hz: float = 50.0
    default_return_horizon: int = 0
    safety_margin_ms: float = 40.0
    max_stale_steps: int = 8
    max_stale_time_s: float = 0.0
    latency_window_size: int = 64
    max_rtc_delay_steps: int = 12
    rtc_execute_horizon: int = 12
    rtc_prefix_attention_schedule: str = "exp"
    rtc_max_guidance_weight: float = 5.0
    fallback: str = "hold_last"

    def __post_init__(self) -> None:
        if self.policy_hz <= 0 or self.controller_hz <= 0:
            raise ValueError("policy_hz/controller_hz must be positive")
        if self.controller_hz < self.policy_hz:
            raise ValueError("controller_hz must be >= policy_hz")
        if self.max_rtc_delay_steps < 0:
            raise ValueError("max_rtc_delay_steps must be non-negative")
        if self.rtc_execute_horizon <= 0:
            raise ValueError("rtc_execute_horizon must be positive")
        if self.rtc_prefix_attention_schedule not in {"linear", "exp", "ones", "zeros"}:
            raise ValueError("unsupported rtc_prefix_attention_schedule")
        if self.rtc_max_guidance_weight <= 0:
            raise ValueError("rtc_max_guidance_weight must be positive")


@dataclass(frozen=True)
class StrictActResult:
    actions: np.ndarray
    action_timestamps: np.ndarray
    policy_target_timestamps: np.ndarray
    controller_target_timestamps: np.ndarray
    controller_steps: np.ndarray
    chunk_id: int
    buffer_remaining: int
    source: str
    effective_return_horizon: int
    recommended_return_horizon: int
    latency_ms: float | None
    latency_p95_ms: float | None
    latency_ema_ms: float | None
    stale_discarded: int
    underflow_count: int
    hold_last_count: int
    prefetch_started: bool
    inflight: bool
    prefetch_failures: int
    rtc_supported: bool
    rtc_used: bool
    chunk_start_timestamp: float | None = None
    chunk_end_timestamp: float | None = None
    message: str = ""


@dataclass(frozen=True)
class StrictObserveResult:
    buffer_remaining: int
    chunk_id: int
    recommended_return_horizon: int
    latency_p95_ms: float | None
    latency_ema_ms: float | None
    stale_discarded: int
    underflow_count: int
    hold_last_count: int
    prefetch_started: bool
    inflight: bool
    prefetch_failures: int
    rtc_supported: bool
    rtc_used: bool
    message: str = ""


class StrictActionChunkManager:
    """Keep policy-rate chunks timestamped and resample at controller time."""

    def __init__(self, runner: RuntimeRunner, config: StrictActionChunkManagerConfig | None = None) -> None:
        self.runner = runner
        self.config = config or StrictActionChunkManagerConfig()
        self._chunks: list[TimedActionChunk] = []
        self._latest_observation: Optional[Observation] = None
        self._last_policy_step = -1
        self._last_sim_step = -1
        self._last_timestamp = float("-inf")
        self._last_scheduled_policy_step = -1
        self._next_chunk_id = 1
        self._last_action: Optional[np.ndarray] = None
        self._latencies: deque[float] = deque(maxlen=max(4, self.config.latency_window_size))
        self._latency_ema_ms: float | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dex_strict_prefetch")
        self._inflight: Future[tuple[TimedActionChunk, float, int, int]] | None = None
        self._inflight_policy_step: int | None = None
        self._inflight_mode: str | None = None
        self._stale_discarded = 0
        self._underflow_count = 0
        self._hold_last_count = 0
        self._prefetch_failures = 0
        self._prefetch_started = False
        self._last_rtc_delay_steps = 0
        self._rtc_current_generation: TimedActionChunk | None = None
        self._rtc_next_generation_policy_step: int | None = None
        backend = getattr(runner, "backend", None)
        history_capacity = max(
            32,
            int(getattr(backend, "raw_visual_history_span", 0) or 0),
            int(getattr(backend, "actor_history_frames", 0) or 0) + 1,
        )
        self._policy_observations: deque[tuple[int, Observation]] = deque(maxlen=history_capacity)

    @property
    def rtc_supported(self) -> bool:
        return bool(getattr(self.runner, "rtc_supported", False))

    def reset(self) -> None:
        # Future.cancel() cannot stop an inference that is already running.  A
        # new episode resets mutable backend state, so let any such inference
        # finish before the route calls runner.reset_episode().  Otherwise the
        # old inference races the new episode's bootstrap and can leave the
        # action buffer empty for several controller ticks.
        if self._inflight is not None:
            self._inflight.cancel()
            if not self._inflight.cancelled():
                try:
                    self._inflight.result()
                except Exception:
                    pass
        self._chunks.clear()
        self._latest_observation = None
        self._last_policy_step = -1
        self._last_sim_step = -1
        self._last_timestamp = float("-inf")
        self._last_scheduled_policy_step = -1
        self._next_chunk_id = 1
        self._last_action = None
        # Latency is a property of the loaded model/device, not the simulated
        # episode.  Preserve it across resets so a warm-cache bootstrap does
        # not make the next PI-RTC schedule unrealistically optimistic.
        self._inflight = None
        self._inflight_policy_step = None
        self._inflight_mode = None
        self._stale_discarded = self._underflow_count = self._hold_last_count = 0
        self._prefetch_failures = 0
        self._prefetch_started = False
        self._last_rtc_delay_steps = 0
        self._rtc_current_generation = None
        self._rtc_next_generation_policy_step = None
        self._policy_observations.clear()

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
        last_executed_sim_step: int | None = None,
        last_executed_policy_step: int | None = None,
        execution_mode: str = "strict_scheduler",
    ) -> StrictObserveResult:
        self._validate_mode(execution_mode)
        self._prefetch_started = False
        self._validate_time_axis(sim_step, policy_step, timestamp)
        self._record_policy_observation(observation, policy_step)
        self._latest_observation = observation
        self._last_policy_step = max(self._last_policy_step, int(policy_step))
        self._discard_stale(timestamp, policy_step)
        self._consume_prefetch()
        self._maybe_start_prefetch(timestamp, policy_step, execution_mode)
        return self._observe_result(execution_mode)

    def act(
        self,
        observation: Observation,
        *,
        sim_step: int,
        policy_step: int,
        timestamp: float,
        return_horizon: int = 0,
        last_executed_sim_step: int | None = None,
        last_executed_policy_step: int | None = None,
        execution_mode: str = "strict_scheduler",
    ) -> StrictActResult:
        self._validate_mode(execution_mode)
        self._prefetch_started = False
        self._validate_time_axis(sim_step, policy_step, timestamp)
        self._record_policy_observation(observation, policy_step)
        self._latest_observation = observation
        self._last_policy_step = max(self._last_policy_step, int(policy_step))
        self._discard_stale(timestamp, policy_step)
        self._consume_prefetch()
        effective = self._effective_horizon(return_horizon)
        required_end = timestamp + (effective - 1) / self.config.controller_hz
        source = "buffer"
        latency_ms: float | None = None
        if not self._covers(timestamp, required_end):
            if self._inflight is not None:
                try:
                    chunk, latency, delay_steps, execute_horizon = self._inflight.result(timeout=0.08)
                    inflight_mode = self._inflight_mode or execution_mode
                    self._inflight = None
                    self._inflight_policy_step = None
                    self._inflight_mode = None
                    self._accept_inferred_chunk(
                        chunk,
                        latency,
                        mode=inflight_mode,
                        inference_delay=delay_steps,
                        execute_horizon=execute_horizon,
                    )
                except TimeoutError:
                    pass
                except Exception:
                    self._prefetch_failures += 1
                    self._inflight = None
                    if self._inflight_policy_step is not None:
                        self._last_scheduled_policy_step = min(
                            self._last_scheduled_policy_step,
                            self._inflight_policy_step - 1,
                        )
                    self._inflight_policy_step = None
                    self._inflight_mode = None
            if self._covers(timestamp, required_end):
                source = "prefetch"
        if not self._covers(timestamp, required_end) and policy_step > self._last_scheduled_policy_step:
            chunk_id = self._next_chunk_id
            self._next_chunk_id += 1
            started = perf_counter()
            if execution_mode == "strict_rtc":
                if not self.rtc_supported:
                    raise RuntimeError("strict_rtc requested but runner lacks differentiable PI RTC support")
                if self._rtc_current_generation is None:
                    result = self.runner.infer(self._observation_with_history(observation))
                    delay_steps = 0
                    execute_horizon = self._rtc_execute_horizon()
                    source = "rtc_bootstrap"
                else:
                    delay_steps, execute_horizon = self._rtc_schedule_parameters()
                    previous = self._rtc_aligned_previous_chunk(int(policy_step))
                    result = self.runner.infer_strict(
                        self._observation_with_history(observation),
                        previous_action_chunk=previous,
                        inference_delay=delay_steps,
                        execute_horizon=execute_horizon,
                        prefix_attention_schedule=self.config.rtc_prefix_attention_schedule,
                        max_guidance_weight=self.config.rtc_max_guidance_weight,
                    )
                    source = "rtc_infer"
            else:
                result = self.runner.infer(self._observation_with_history(observation))
                delay_steps = 0
                execute_horizon = 0
                source = "strict_infer"
            latency_ms = (perf_counter() - started) * 1000.0
            self._record_latency(latency_ms)
            self._last_scheduled_policy_step = int(policy_step)
            chunk = self._result_to_timed_chunk(
                result,
                policy_step=int(policy_step),
                timestamp=float(timestamp),
                chunk_id=chunk_id,
            )
            self._accept_inferred_chunk(
                chunk,
                latency_ms,
                mode=execution_mode,
                inference_delay=delay_steps,
                execute_horizon=execute_horizon,
            )
        target_times = timestamp + np.arange(effective, dtype=np.float64) / self.config.controller_hz
        actions = self._resample(target_times, policy_step, execution_mode)
        self._maybe_start_prefetch(timestamp, policy_step, execution_mode)
        steps = int(sim_step) + np.arange(effective, dtype=np.int64)
        active_chunk = self._active_chunk(timestamp)
        policy_target_times = (
            active_chunk.start_timestamp
            + np.arange(len(active_chunk.actions), dtype=np.float64) * active_chunk.policy_dt
            if active_chunk is not None
            else np.empty(0, dtype=np.float64)
        )
        return StrictActResult(
            actions=actions,
            action_timestamps=target_times,
            policy_target_timestamps=policy_target_times,
            controller_target_timestamps=target_times,
            controller_steps=steps,
            chunk_id=active_chunk.chunk_id if active_chunk is not None else 0,
            buffer_remaining=self._buffer_remaining(timestamp),
            source=source,
            effective_return_horizon=effective,
            recommended_return_horizon=self._recommended_horizon(),
            latency_ms=latency_ms,
            latency_p95_ms=self._latency_p95(),
            latency_ema_ms=self._latency_ema_ms,
            stale_discarded=self._stale_discarded,
            underflow_count=self._underflow_count,
            hold_last_count=self._hold_last_count,
            prefetch_started=self._prefetch_started,
            inflight=self._inflight is not None,
            prefetch_failures=self._prefetch_failures,
            rtc_supported=self.rtc_supported,
            rtc_used=execution_mode == "strict_rtc",
            chunk_start_timestamp=active_chunk.start_timestamp if active_chunk is not None else None,
            chunk_end_timestamp=active_chunk.end_timestamp if active_chunk is not None else None,
            message=(
                f"pi_rtc_delay_steps={self._last_rtc_delay_steps} "
                f"execute_horizon={self.config.rtc_execute_horizon} "
                f"schedule={self.config.rtc_prefix_attention_schedule}"
                if execution_mode == "strict_rtc"
                else ""
            ),
        )

    def _validate_mode(self, mode: str) -> None:
        if mode not in {"strict_scheduler", "strict_rtc"}:
            raise ValueError(f"unsupported strict execution_mode={mode!r}")

    def _validate_time_axis(self, sim_step: int, policy_step: int, timestamp: float) -> None:
        if policy_step < self._last_policy_step:
            raise ValueError("policy_step moved backwards")
        if sim_step < self._last_sim_step:
            raise ValueError("sim_step moved backwards")
        if float(timestamp) + 1e-9 < self._last_timestamp:
            raise ValueError("controller timestamp moved backwards")
        self._last_sim_step = max(self._last_sim_step, int(sim_step))
        self._last_timestamp = max(self._last_timestamp, float(timestamp))

    def _record_policy_observation(self, observation: Observation, policy_step: int) -> None:
        step = int(policy_step)
        if self._policy_observations and self._policy_observations[-1][0] == step:
            return
        self._policy_observations.append((step, observation))

    def _observation_with_history(self, observation: Observation) -> Observation:
        if not self._policy_observations:
            return observation
        steps = np.asarray([step for step, _ in self._policy_observations], dtype=np.int64)
        observations = [item for _, item in self._policy_observations]
        proprio_history = np.stack(
            [np.asarray(item.proprio, dtype=np.float32) for item in observations],
            axis=0,
        )
        image_history = None
        if all(item.image_rgb is not None for item in observations):
            images = [np.asarray(item.image_rgb) for item in observations]
            if all(image.shape == images[0].shape for image in images):
                image_history = np.stack(images, axis=0)
        visual_history = None
        if all(item.visual_features is not None for item in observations):
            features = [np.asarray(item.visual_features) for item in observations]
            if all(feature.shape == features[0].shape for feature in features):
                visual_history = np.stack(features, axis=0)
        return replace(
            observation,
            proprio_history=proprio_history,
            image_rgb_history=image_history,
            visual_features_history=visual_history,
            history_valid_mask=np.ones(len(observations), dtype=bool),
            history_steps=steps,
        )

    def _rtc_delay_steps(self) -> int:
        """Use the conservative max latency queue required by PI's online scheduler."""
        latency_ms = max(self._latencies) if self._latencies else 0.0
        latency_ms += float(self.config.safety_margin_ms)
        steps = int(np.ceil(latency_ms / 1000.0 * self.config.policy_hz - 1e-12))
        return min(max(0, steps), int(self.config.max_rtc_delay_steps))

    def _rtc_execute_horizon(self) -> int:
        horizon = int(self.runner.config.action_contract.horizon)
        execute = int(self.config.rtc_execute_horizon)
        if execute > horizon:
            raise ValueError(f"rtc_execute_horizon={execute} exceeds action horizon H={horizon}")
        return execute

    def _rtc_schedule_parameters(self) -> tuple[int, int]:
        horizon = int(self.runner.config.action_contract.horizon)
        delay = self._rtc_delay_steps()
        execute = max(self._rtc_execute_horizon(), delay)
        if execute > horizon - delay:
            raise RuntimeError(
                "PI RTC scheduling constraint violated: requires d <= s <= H-d; "
                f"got d={delay}, s={execute}, H={horizon}. Reduce latency or RTC execute horizon."
            )
        return delay, execute

    def _rtc_aligned_previous_chunk(self, generation_policy_step: int) -> np.ndarray:
        current = self._rtc_current_generation
        if current is None or current.model_actions is None:
            raise RuntimeError("PI RTC requires the previous normalized model-space action chunk")
        model_actions = np.asarray(current.model_actions, dtype=np.float32)
        if model_actions.ndim != 2:
            raise ValueError(f"model action chunk must be [H,D], got {model_actions.shape}")
        offset = int(generation_policy_step) - int(current.start_policy_step)
        if offset < 0:
            raise ValueError("RTC generation policy step precedes the current action chunk")
        previous = np.zeros_like(model_actions)
        if offset < len(model_actions):
            available = model_actions[offset:]
            previous[: len(available)] = available
        return previous

    def _result_to_timed_chunk(
        self,
        result,
        *,
        policy_step: int,
        timestamp: float,
        chunk_id: int,
    ) -> TimedActionChunk:
        action = np.asarray(result.action, dtype=np.float32)
        if action.ndim != 2:
            raise ValueError(f"runner action must be [H,D], got {action.shape}")
        model_action = None
        if result.model_action is not None:
            model_action = np.asarray(result.model_action, dtype=np.float32)
            if model_action.shape != action.shape:
                raise ValueError(
                    f"model_action must match controller action shape {action.shape}, got {model_action.shape}"
                )
        return TimedActionChunk(
            start_policy_step=int(policy_step),
            start_timestamp=float(timestamp),
            policy_dt=1.0 / self.config.policy_hz,
            actions=action,
            chunk_id=int(chunk_id),
            model_actions=model_action,
        )

    def _accept_inferred_chunk(
        self,
        chunk: TimedActionChunk,
        latency_ms: float,
        *,
        mode: str,
        inference_delay: int,
        execute_horizon: int,
    ) -> None:
        if mode != "strict_rtc":
            self._chunks.append(chunk)
            self._chunks.sort(key=lambda item: item.start_timestamp)
            return
        if chunk.model_actions is None:
            raise RuntimeError("PI RTC requires normalized model_action output from the policy backend")
        horizon = len(chunk.actions)
        execute = int(execute_horizon or self._rtc_execute_horizon())
        if self._rtc_current_generation is None:
            execution_chunk = chunk
            effective_delay = 0
        else:
            elapsed = max(0, int(self._last_policy_step) - int(chunk.start_policy_step))
            effective_delay = max(int(inference_delay), elapsed)
            if effective_delay > execute or execute > horizon - effective_delay:
                self._stale_discarded += 1
                raise RuntimeError(
                    "PI RTC inference completed outside its valid execution window: "
                    f"d={effective_delay}, s={execute}, H={horizon}, latency_ms={latency_ms:.1f}"
                )
            execution_chunk = TimedActionChunk(
                start_policy_step=chunk.start_policy_step + effective_delay,
                start_timestamp=chunk.start_timestamp + effective_delay * chunk.policy_dt,
                policy_dt=chunk.policy_dt,
                actions=np.asarray(chunk.actions)[effective_delay:],
                chunk_id=chunk.chunk_id,
                model_actions=np.asarray(chunk.model_actions)[effective_delay:],
            )
        self._chunks.append(execution_chunk)
        self._chunks.sort(key=lambda item: item.start_timestamp)
        self._rtc_current_generation = chunk
        self._rtc_next_generation_policy_step = int(chunk.start_policy_step) + execute
        self._last_rtc_delay_steps = int(effective_delay)

    def _discard_stale(self, timestamp: float, policy_step: int) -> None:
        before = len(self._chunks)
        retained: list[TimedActionChunk] = []
        for chunk in self._chunks:
            end_policy_step = chunk.start_policy_step + max(0, len(chunk.actions) - 1)
            stale_by_step = int(policy_step) - end_policy_step > self.config.max_stale_steps
            stale_by_time = (
                self.config.max_stale_time_s > 0
                and float(timestamp) - chunk.end_timestamp > self.config.max_stale_time_s
            )
            if not stale_by_step and not stale_by_time:
                retained.append(chunk)
        self._chunks = retained
        self._stale_discarded += before - len(self._chunks)

    def _consume_prefetch(self) -> None:
        if self._inflight is None or not self._inflight.done():
            return
        try:
            chunk, latency, delay_steps, execute_horizon = self._inflight.result()
            mode = self._inflight_mode or "strict_scheduler"
            self._accept_inferred_chunk(
                chunk,
                latency,
                mode=mode,
                inference_delay=delay_steps,
                execute_horizon=execute_horizon,
            )
            self._record_latency(latency)
        except Exception:
            self._prefetch_failures += 1
            if self._inflight_policy_step is not None:
                self._last_scheduled_policy_step = min(
                    self._last_scheduled_policy_step,
                    self._inflight_policy_step - 1,
                )
        finally:
            self._inflight = None
            self._inflight_policy_step = None
            self._inflight_mode = None

    def _maybe_start_prefetch(self, timestamp: float, policy_step: int, mode: str) -> None:
        if self._inflight is not None or self._latest_observation is None:
            return
        if not self._chunks:
            return
        if mode == "strict_rtc":
            if not self.rtc_supported:
                raise RuntimeError("strict_rtc requested but runner lacks differentiable PI RTC support")
            if self._rtc_current_generation is None:
                return
            boundary = self._rtc_next_generation_policy_step
            if boundary is None or int(policy_step) < int(boundary):
                return
            next_policy_step = int(policy_step)
            delay_steps, execute_horizon = self._rtc_schedule_parameters()
            previous = self._rtc_aligned_previous_chunk(next_policy_step)
            chunk_start_timestamp = float(timestamp)
        else:
            if self._buffer_remaining(timestamp) > max(2, self._recommended_horizon() * 2):
                return
            next_policy_step = max(int(policy_step) + 1, self._last_scheduled_policy_step + 1)
            delay_steps = 0
            execute_horizon = 0
            previous = None
            chunk_start_timestamp = float(timestamp) + (next_policy_step - int(policy_step)) / self.config.policy_hz
        chunk_id = self._next_chunk_id
        self._next_chunk_id += 1
        if mode == "strict_rtc":
            self._last_rtc_delay_steps = int(delay_steps)
        inference_observation = self._observation_with_history(self._latest_observation)
        self._inflight = self._executor.submit(
            self._infer_timed_chunk,
            inference_observation,
            next_policy_step,
            chunk_start_timestamp,
            mode,
            chunk_id,
            previous,
            delay_steps,
            execute_horizon,
        )
        self._last_scheduled_policy_step = next_policy_step
        self._inflight_policy_step = next_policy_step
        self._inflight_mode = mode
        self._prefetch_started = True

    def _infer_timed_chunk(self, observation: Observation, policy_step: int, timestamp: float,
                           mode: str, chunk_id: int, previous: np.ndarray | None,
                           delay_steps: int, execute_horizon: int) -> tuple[TimedActionChunk, float, int, int]:
        started = perf_counter()
        if mode == "strict_rtc":
            if previous is None:
                raise RuntimeError("PI RTC prefetch requires an aligned previous action chunk")
            result = self.runner.infer_strict(
                observation,
                previous_action_chunk=previous,
                inference_delay=int(delay_steps),
                execute_horizon=int(execute_horizon),
                prefix_attention_schedule=self.config.rtc_prefix_attention_schedule,
                max_guidance_weight=self.config.rtc_max_guidance_weight,
            )
        else:
            result = self.runner.infer(observation)
        latency = (perf_counter() - started) * 1000.0
        chunk = self._result_to_timed_chunk(
            result,
            policy_step=int(policy_step),
            timestamp=float(timestamp),
            chunk_id=chunk_id,
        )
        return chunk, latency, int(delay_steps), int(execute_horizon)

    def _covers(self, start: float, end: float) -> bool:
        cursor = float(start)
        covered = False
        for chunk in sorted(self._chunks, key=lambda item: item.start_timestamp):
            if chunk.end_timestamp + 1e-9 < cursor:
                continue
            if chunk.start_timestamp > cursor + 1e-9:
                return False
            covered = True
            cursor = max(cursor, chunk.end_timestamp)
            if cursor + 1e-9 >= float(end):
                return True
        return covered and cursor + 1e-9 >= float(end)

    def _active_chunk(self, timestamp: float) -> TimedActionChunk | None:
        for chunk in reversed(self._chunks):
            if chunk.start_timestamp <= timestamp + 1e-9 and chunk.end_timestamp + 1e-9 >= timestamp:
                return chunk
        return None

    def _resample(self, target_times: np.ndarray, policy_step: int, mode: str) -> np.ndarray:
        values: list[np.ndarray] = []
        fallback = None if self._last_action is None else self._last_action.copy()
        for target_time in np.asarray(target_times, dtype=np.float64):
            chunks = self._active_chunks(float(target_time))
            if chunks:
                if mode == "strict_rtc":
                    chunk = chunks[-1]
                    policy_index = int(
                        np.floor(
                            (float(target_time) - float(chunk.start_timestamp)) / chunk.policy_dt
                            + 1e-9
                        )
                    )
                    policy_index = min(max(0, policy_index), len(chunk.actions) - 1)
                    sampled = np.asarray(chunk.actions[policy_index], dtype=np.float32)
                else:
                    sampled = self._sample_scheduler_chunks(chunks, float(target_time))
                fallback = np.asarray(sampled, dtype=np.float32).copy()
                values.append(fallback.copy())
                continue
            self._underflow_count += 1
            if fallback is None or self.config.fallback != "hold_last":
                raise RuntimeError("strict action buffer underflow and no hold_last action")
            self._hold_last_count += 1
            values.append(fallback.copy())
        if values:
            result = np.stack(values, axis=0)
            self._last_action = result[-1].copy()
            return result
        return np.empty((0, self.runner.config.action_contract.dof), dtype=np.float32)

    def _active_chunks(self, timestamp: float) -> list[TimedActionChunk]:
        return [
            chunk
            for chunk in self._chunks
            if chunk.start_timestamp <= timestamp + 1e-9
            and chunk.end_timestamp + 1e-9 >= timestamp
        ]

    def _sample_scheduler_chunks(
        self,
        chunks: list[TimedActionChunk],
        timestamp: float,
    ) -> np.ndarray:
        """Sample one or temporally ensemble several overlapping chunks.

        Temporal ensembling is opt-in at the policy backend so existing policy
        runtimes retain their previous newest-chunk behavior.  DexJoCo DP
        enables it to match the asynchronous deployment protocol in the paper.
        """
        backend = getattr(self.runner, "backend", None)
        decay_value = getattr(backend, "strict_temporal_ensemble_decay", None)
        selected = chunks if decay_value is not None else chunks[-1:]
        samples = []
        for chunk in selected:
            source_times = (
                chunk.start_timestamp
                + np.arange(len(chunk.actions), dtype=np.float64) * chunk.policy_dt
            )
            samples.append(
                resample_actions(
                    np.asarray(chunk.actions, dtype=np.float32),
                    source_times,
                    np.asarray([timestamp], dtype=np.float64),
                )[0]
            )
        if len(samples) == 1:
            return samples[0]
        decay = max(0.0, float(decay_value))
        newest_step = max(int(chunk.start_policy_step) for chunk in selected)
        weights = np.asarray(
            [
                np.exp(-decay * (newest_step - int(chunk.start_policy_step)))
                for chunk in selected
            ],
            dtype=np.float64,
        )
        weights /= weights.sum()
        return np.average(np.stack(samples), axis=0, weights=weights).astype(np.float32)

    def _buffer_remaining(self, timestamp: float) -> int:
        return int(sum(max(0, np.floor((c.end_timestamp - timestamp) * self.config.controller_hz) + 1) for c in self._chunks))

    def _latency_p95(self) -> float | None:
        return None if not self._latencies else float(np.percentile(np.asarray(self._latencies), 95))

    def _record_latency(self, latency_ms: float) -> None:
        value = float(latency_ms)
        self._latencies.append(value)
        alpha = 0.2
        self._latency_ema_ms = (
            value
            if self._latency_ema_ms is None
            else alpha * value + (1.0 - alpha) * self._latency_ema_ms
        )

    def _recommended_horizon(self) -> int:
        latency_ms = self._latency_p95() or 0.0
        required = (latency_ms + self.config.safety_margin_ms) / 1000.0 * self.config.controller_hz
        return min(self._max_controller_horizon(), max(1, int(np.ceil(required))))

    def _max_controller_horizon(self) -> int:
        """Maximum controller samples actually covered by one policy chunk."""
        policy_actions = int(self.runner.config.action_contract.horizon)
        duration = max(0, policy_actions - 1) / self.config.policy_hz
        return max(1, int(np.floor(duration * self.config.controller_hz + 1e-9)) + 1)

    def _effective_horizon(self, requested: int) -> int:
        requested_value = int(requested)
        if requested_value <= 0 and int(self.config.default_return_horizon) > 0:
            requested_value = int(self.config.default_return_horizon)
        if requested_value <= 0:
            return self._recommended_horizon()
        return min(self._max_controller_horizon(), max(1, requested_value))

    def _observe_result(self, mode: str) -> StrictObserveResult:
        return StrictObserveResult(
            buffer_remaining=self._buffer_remaining(self._last_timestamp)
            if self._latest_observation is not None else 0,
            chunk_id=self._chunks[-1].chunk_id if self._chunks else 0,
            recommended_return_horizon=self._recommended_horizon(),
            latency_p95_ms=self._latency_p95(),
            latency_ema_ms=self._latency_ema_ms,
            stale_discarded=self._stale_discarded,
            underflow_count=self._underflow_count,
            hold_last_count=self._hold_last_count,
            prefetch_started=self._prefetch_started,
            inflight=self._inflight is not None,
            prefetch_failures=self._prefetch_failures,
            rtc_supported=self.rtc_supported,
            rtc_used=mode == "strict_rtc",
            message=(
                f"pi_rtc_delay_steps={self._last_rtc_delay_steps} "
                f"execute_horizon={self.config.rtc_execute_horizon} "
                f"schedule={self.config.rtc_prefix_attention_schedule}"
                if mode == "strict_rtc"
                else ""
            ),
        )
