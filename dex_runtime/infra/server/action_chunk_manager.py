"""WSL 侧 action chunk / action buffer 管理器。"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from threading import RLock
from time import perf_counter
from typing import Optional

import numpy as np

from dex_runtime.infra.contracts.observation_contract import Observation
from dex_runtime.infra.runners.base import RuntimeRunner


@dataclass(frozen=True)
class ActionChunkManagerConfig:
    default_return_horizon: int = 4
    usable_chunk_steps: int = 12
    prefetch_trigger_steps: int = 8
    blend_steps: int = 2
    max_stale_steps: int = 8
    fallback: str = "hold_last"
    latency_ema_alpha: float = 0.2
    prefetch_wait_timeout_s: float = 0.08
    async_prefetch_enabled: bool = True
    observation_history_steps: int = 2


@dataclass(frozen=True)
class ActResult:
    actions: np.ndarray
    chunk_id: int
    buffer_remaining: int
    source: str
    recommended_return_horizon: int
    message: str = ""


@dataclass(frozen=True)
class ObserveResult:
    buffer_remaining: int
    prefetch_started: bool
    inflight: bool
    chunk_id: int
    recommended_return_horizon: int
    message: str = ""


@dataclass(frozen=True)
class _BufferedAction:
    step: int
    action: np.ndarray
    chunk_id: int


@dataclass(frozen=True)
class _ChunkResult:
    start_step: int
    actions: np.ndarray
    latency_ms: float
    chunk_id: int


class ActionChunkManager:
    """把完整 action chunk 转成 WSL 侧维护的短 horizon 动作队列。"""

    def __init__(
        self,
        runner: RuntimeRunner,
        config: ActionChunkManagerConfig | None = None,
    ) -> None:
        self.runner = runner
        if config is None:
            backend = getattr(runner, "backend", None)
            required_history = int(
                getattr(
                    backend,
                    "required_observation_history_steps",
                    getattr(runner, "required_observation_history_steps", 2),
                )
            )
            config = ActionChunkManagerConfig(
                observation_history_steps=max(1, required_history)
            )
        self.config = config
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dex_runtime_act")
        self._lock = RLock()
        self._buffer: list[_BufferedAction] = []
        self._obs_history: list[Observation] = []
        self._latest_observation: Optional[Observation] = None
        self._inflight: Optional[Future[_ChunkResult]] = None
        self._next_chunk_id = 1
        self._last_action: Optional[np.ndarray] = None
        self._latency_ema_ms: Optional[float] = None
        self._last_message = ""

    def reset(self) -> None:
        with self._lock:
            if self._inflight is not None:
                self._inflight.cancel()
                if not self._inflight.cancelled():
                    try:
                        self._inflight.result()
                    except Exception:
                        pass
            self._buffer.clear()
            self._obs_history.clear()
            self._latest_observation = None
            self._inflight = None
            self._next_chunk_id = 1
            self._last_action = None
            self._latency_ema_ms = None
            self._last_message = ""

    def shutdown(self) -> None:
        self.reset()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def observe(self, observation: Observation, *, last_executed_step: Optional[int] = None) -> ObserveResult:
        with self._lock:
            self._record_observation_locked(observation)
            self._discard_stale_actions_locked(observation.step, last_executed_step)
            started = self._maybe_start_prefetch_locked()
            return ObserveResult(
                buffer_remaining=len(self._buffer),
                prefetch_started=started,
                inflight=self._inflight is not None,
                chunk_id=self._next_chunk_id - 1,
                recommended_return_horizon=self._recommended_return_horizon_locked(),
                message="prefetch started" if started else self._last_message or "observe updated",
            )

    def act(
        self,
        observation: Observation,
        *,
        return_horizon: Optional[int] = None,
        last_executed_step: Optional[int] = None,
    ) -> ActResult:
        requested = self._clamp_return_horizon(return_horizon)
        source = "buffer"
        message = ""

        with self._lock:
            self._consume_completed_prefetch_locked()
            self._record_observation_locked(observation)
            self._discard_stale_actions_locked(observation.step, last_executed_step)

        if self._needs_actions(requested):
            used_prefetch = self._wait_for_prefetch_if_needed(allow_block=self._has_no_action_seed())
            if used_prefetch:
                source = "prefetch"

        if self._needs_actions(requested) and not self._has_inflight():
            with self._lock:
                infer_observation = self._latest_infer_observation_locked()
            if infer_observation is None:
                infer_observation = _clone_observation(observation)
            chunk = self._infer_chunk(infer_observation, self._reserve_chunk_id())
            with self._lock:
                self._append_chunk_locked(chunk)
                source = "sync_infer"

        with self._lock:
            if len(self._buffer) < requested and self._inflight is not None:
                message = "prefetch is still running; using available buffer/fallback"

            actions, used_fallback = self._take_actions_locked(requested)
            if used_fallback:
                source = "fallback"
                message = message or "action buffer underflow; padded with hold_last"

            started = self._maybe_start_prefetch_locked()
            if started and not message:
                message = "prefetch started"

            return ActResult(
                actions=actions,
                chunk_id=self._next_chunk_id - 1,
                buffer_remaining=len(self._buffer),
                source=source,
                recommended_return_horizon=self._recommended_return_horizon_locked(),
                message=message or self._last_message,
            )

    def _needs_actions(self, requested: int) -> bool:
        with self._lock:
            return len(self._buffer) < requested

    def _has_inflight(self) -> bool:
        with self._lock:
            return self._inflight is not None

    def _has_no_action_seed(self) -> bool:
        with self._lock:
            return not self._buffer and self._last_action is None

    def _wait_for_prefetch_if_needed(self, *, allow_block: bool) -> bool:
        with self._lock:
            future = self._inflight
        if future is None:
            return False

        timeout = None if allow_block else self.config.prefetch_wait_timeout_s
        try:
            chunk = future.result(timeout=timeout)
        except TimeoutError:
            return False
        except Exception as exc:
            with self._lock:
                if self._inflight is future:
                    self._inflight = None
                self._last_message = f"prefetch failed: {exc}"
            return False

        with self._lock:
            if self._inflight is future:
                self._inflight = None
                self._append_chunk_locked(chunk)
                return True
        return False

    def _record_observation_locked(self, observation: Observation) -> None:
        obs = _clone_observation(observation)
        self._latest_observation = obs
        for index, existing in enumerate(self._obs_history):
            if int(existing.step) == int(obs.step):
                self._obs_history[index] = obs
                break
        else:
            self._obs_history.append(obs)
        self._obs_history.sort(key=lambda item: int(item.step))
        max_history = max(1, int(self.config.observation_history_steps))
        if len(self._obs_history) > max_history:
            del self._obs_history[: len(self._obs_history) - max_history]

    def _discard_stale_actions_locked(self, current_step: int, last_executed_step: Optional[int]) -> None:
        cutoff = int(current_step) - 1
        if last_executed_step is not None:
            cutoff = max(cutoff, int(last_executed_step))
        self._buffer = [item for item in self._buffer if item.step > cutoff]

    def _maybe_start_prefetch_locked(self) -> bool:
        self._consume_completed_prefetch_locked()
        if not self.config.async_prefetch_enabled:
            self._last_message = "prefetch disabled; inference deferred to /act"
            return False
        if self._inflight is not None:
            return False
        if self._latest_observation is None:
            return False
        if len(self._buffer) > self.config.prefetch_trigger_steps:
            return False
        obs = self._latest_infer_observation_locked()
        if obs is None:
            self._last_message = "prefetch skipped: latest observation has no current-step visual input"
            return False
        chunk_id = self._reserve_chunk_id_locked()
        self._inflight = self._executor.submit(self._infer_chunk, obs, chunk_id)
        return True

    def _latest_infer_observation_locked(self) -> Optional[Observation]:
        if self._latest_observation is None:
            return None
        obs = _clone_observation(self._latest_observation)
        if not _has_visual(obs):
            return None
        return _attach_observation_history(
            obs,
            self._obs_history,
            history_steps=max(1, int(self.config.observation_history_steps)),
        )

    def _consume_completed_prefetch_locked(self) -> bool:
        future = self._inflight
        if future is None or not future.done():
            return False
        self._inflight = None
        try:
            chunk = future.result()
        except Exception as exc:
            self._last_message = f"prefetch failed: {exc}"
            return False
        self._append_chunk_locked(chunk)
        return True

    def _reserve_chunk_id(self) -> int:
        with self._lock:
            return self._reserve_chunk_id_locked()

    def _reserve_chunk_id_locked(self) -> int:
        chunk_id = self._next_chunk_id
        self._next_chunk_id += 1
        return chunk_id

    def _infer_chunk(self, observation: Observation, chunk_id: int) -> _ChunkResult:
        start = perf_counter()
        result = self.runner.infer(observation)
        latency_ms = (perf_counter() - start) * 1000.0
        action = np.asarray(result.action, dtype=np.float32)
        if action.ndim != 2:
            raise ValueError(f"runner action must be 2D [horizon,dof], got {action.shape}")
        contract = result.action_contract
        if action.shape[1] != contract.dof:
            raise ValueError(f"runner action dof mismatch: expected {contract.dof}, got {action.shape[1]}")
        return _ChunkResult(
            start_step=int(observation.step),
            actions=action,
            latency_ms=latency_ms,
            chunk_id=chunk_id,
        )

    def _append_chunk_locked(self, chunk: _ChunkResult) -> None:
        usable = max(1, min(self.config.usable_chunk_steps, chunk.actions.shape[0]))
        incoming = [
            _BufferedAction(
                step=chunk.start_step + idx,
                action=np.asarray(chunk.actions[idx], dtype=np.float32).copy(),
                chunk_id=chunk.chunk_id,
            )
            for idx in range(usable)
        ]
        if self._latest_observation is not None:
            current_step = int(self._latest_observation.step)
            incoming = [item for item in incoming if item.step >= current_step]
        self._merge_actions_locked(incoming)
        self._update_latency_locked(chunk.latency_ms)

    def _merge_actions_locked(self, incoming: list[_BufferedAction]) -> None:
        if not incoming:
            return
        if not self._buffer:
            self._buffer = list(incoming)
            return

        by_step = {item.step: idx for idx, item in enumerate(self._buffer)}
        first_overlap_seen = False
        overlap_count = 0
        for item in incoming:
            idx = by_step.get(item.step)
            if idx is None:
                if item.step > self._buffer[-1].step:
                    by_step[item.step] = len(self._buffer)
                    self._buffer.append(item)
                continue

            first_overlap_seen = True
            if overlap_count < self.config.blend_steps:
                alpha = float(overlap_count + 1) / float(self.config.blend_steps + 1)
                old = self._buffer[idx]
                blended = (1.0 - alpha) * old.action + alpha * item.action
                self._buffer[idx] = _BufferedAction(
                    step=old.step,
                    action=blended.astype(np.float32, copy=False),
                    chunk_id=item.chunk_id,
                )
            else:
                self._buffer[idx] = item
            overlap_count += 1

        if not first_overlap_seen:
            self._buffer.sort(key=lambda action: action.step)

    def _take_actions_locked(self, requested: int) -> tuple[np.ndarray, bool]:
        taken: list[np.ndarray] = []
        while self._buffer and len(taken) < requested:
            item = self._buffer.pop(0)
            taken.append(item.action.copy())
            self._last_action = item.action.copy()

        used_fallback = False
        if len(taken) < requested:
            if self.config.fallback != "hold_last" or self._last_action is None:
                raise RuntimeError("action buffer underflow and no hold_last action is available")
            used_fallback = True
            while len(taken) < requested:
                taken.append(self._last_action.copy())

        return np.stack(taken, axis=0).astype(np.float32, copy=False), used_fallback

    def _update_latency_locked(self, latency_ms: float) -> None:
        alpha = min(max(float(self.config.latency_ema_alpha), 0.0), 1.0)
        if self._latency_ema_ms is None:
            self._latency_ema_ms = float(latency_ms)
        else:
            self._latency_ema_ms = alpha * float(latency_ms) + (1.0 - alpha) * self._latency_ema_ms

    def _recommended_return_horizon_locked(self) -> int:
        if self._latency_ema_ms is None:
            return self.config.default_return_horizon
        # 没有可靠的控制频率时，只给出保守建议：慢推理倾向于 8，否则保持 4。
        return 8 if self._latency_ema_ms > 250.0 else self.config.default_return_horizon

    def _clamp_return_horizon(self, value: Optional[int]) -> int:
        contract = self.runner.health().action_contract
        requested = int(value or self.config.default_return_horizon)
        return max(1, min(requested, int(contract.horizon)))


def _clone_observation(observation: Observation) -> Observation:
    return Observation(
        robot_id=observation.robot_id,
        platform_id=observation.platform_id,
        step=int(observation.step),
        proprio=np.asarray(observation.proprio, dtype=np.float32).copy(),
        image_rgb=None if observation.image_rgb is None else np.asarray(observation.image_rgb).copy(),
        visual_features=(
            None if observation.visual_features is None else np.asarray(observation.visual_features, dtype=np.float32).copy()
        ),
        vision_attention_mask=(
            None if observation.vision_attention_mask is None else np.asarray(observation.vision_attention_mask).copy()
        ),
        camera_valid_mask=(
            None if observation.camera_valid_mask is None else np.asarray(observation.camera_valid_mask).copy()
        ),
        proprio_history=(
            None if observation.proprio_history is None else np.asarray(observation.proprio_history, dtype=np.float32).copy()
        ),
        image_rgb_history=(
            None if observation.image_rgb_history is None else np.asarray(observation.image_rgb_history).copy()
        ),
        visual_features_history=(
            None
            if observation.visual_features_history is None
            else np.asarray(observation.visual_features_history, dtype=np.float32).copy()
        ),
        history_valid_mask=(
            None if observation.history_valid_mask is None else np.asarray(observation.history_valid_mask, dtype=bool).copy()
        ),
        history_steps=(
            None if observation.history_steps is None else np.asarray(observation.history_steps, dtype=np.int64).copy()
        ),
        timestamp=observation.timestamp,
        metadata=None if observation.metadata is None else dict(observation.metadata),
    )


def _has_visual(observation: Observation) -> bool:
    has_payload = observation.image_rgb is not None or observation.visual_features is not None
    if not has_payload:
        return False
    if observation.camera_valid_mask is None:
        return True
    return bool(np.asarray(observation.camera_valid_mask, dtype=bool).any())


def _attach_observation_history(
    observation: Observation,
    history: list[Observation],
    *,
    history_steps: int,
) -> Observation:
    """构造以当前 step 结尾的连续历史；缺失 step 不复用陈旧视觉。"""
    by_step = {int(item.step): item for item in history}
    expected_steps = list(range(int(observation.step) - history_steps + 1, int(observation.step) + 1))
    template_image = observation.image_rgb
    template_features = observation.visual_features
    proprio_rows = []
    image_rows = []
    feature_rows = []
    validity = []
    for step in expected_steps:
        item = by_step.get(step)
        valid = item is not None
        proprio_rows.append(
            np.asarray(item.proprio, dtype=np.float32).copy()
            if item is not None
            else np.zeros_like(observation.proprio, dtype=np.float32)
        )
        if template_image is not None:
            image_valid = item is not None and item.image_rgb is not None and _has_visual(item)
            image_rows.append(
                np.asarray(item.image_rgb).copy() if image_valid else np.zeros_like(template_image)
            )
            valid = valid and image_valid
        if template_features is not None:
            feature_valid = item is not None and item.visual_features is not None and _has_visual(item)
            feature_rows.append(
                np.asarray(item.visual_features, dtype=np.float32).copy()
                if feature_valid
                else np.zeros_like(template_features, dtype=np.float32)
            )
            valid = valid and feature_valid
        validity.append(valid)
    return Observation(
        robot_id=observation.robot_id,
        platform_id=observation.platform_id,
        step=observation.step,
        proprio=observation.proprio,
        image_rgb=observation.image_rgb,
        visual_features=observation.visual_features,
        vision_attention_mask=observation.vision_attention_mask,
        camera_valid_mask=observation.camera_valid_mask,
        proprio_history=np.stack(proprio_rows, axis=0),
        image_rgb_history=np.stack(image_rows, axis=0) if image_rows else None,
        visual_features_history=np.stack(feature_rows, axis=0) if feature_rows else None,
        history_valid_mask=np.asarray(validity, dtype=bool),
        history_steps=np.asarray(expected_steps, dtype=np.int64),
        timestamp=observation.timestamp,
        metadata=observation.metadata,
    )
