"""Execute the upstream DexJoCo OpenPI action-buffer protocol.

Inference runs in a worker; simulator access and action conversion stay on the
control thread. Buffer alignment and overlap blending use the vendored upstream
implementation directly. The upstream replan threshold uses a fixed horizon of
30, independently of the length returned by the policy server.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Queue, Empty
from typing import Callable
from time import perf_counter

import numpy as np

from .vendor import ensure_vendored_dexjoco

ensure_vendored_dexjoco()
from dexjoco_openpi_client.eval_dexjoco_openpi import (
    ActionChunk, receive_actions, _interp_single_arm_action, _interp_dual_arm_action,
)


class OfficialChunkExecutor:
    def __init__(self, infer: Callable, convert: Callable, *, dual_arm: bool,
                 replan_ratio: float = 0.8, overlap_mode: str = "blend", blend_window: int = 0) -> None:
        if not 0.0 < replan_ratio <= 1.0:
            raise ValueError("official_replan_ratio must be in (0, 1]")
        if overlap_mode not in {"blend", "replace"}:
            raise ValueError("overlap_mode must be blend or replace")
        if blend_window < 0:
            raise ValueError("blend_window must be non-negative")
        self.blend_window = int(blend_window)
        self.inference_ms = []
        self.conversion_ms = []
        self.overlap_mode = overlap_mode
        self.infer = infer
        self.convert = convert
        self.dual_arm = dual_arm
        self.replan_ratio = replan_ratio
        self.actions = deque()
        self._queue = Queue()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dexjoco_official")
        self._pending: Future | None = None
        self._start = 0
        self.requests = 0
        self.expired_actions = 0

    @property
    def needs_observation(self) -> bool:
        return self._pending is None and len(self.actions) < self.replan_ratio * 30

    def request(self, timestamp: int, **payload) -> None:
        if not self.needs_observation:
            raise RuntimeError("official inference is pending or the buffer is above threshold")
        self._start = timestamp
        self._pending = self._executor.submit(self._infer_timed, payload)
        self.requests += 1

    def _infer_timed(self, payload):
        start = perf_counter()
        result = self.infer(**payload)
        self.inference_ms.append((perf_counter()-start)*1000)
        return result

    def receive(self, timestamp: int) -> None:
        if self._pending is not None and self._pending.done():
            # Surface inference/conversion errors instead of silently holding forever.
            raw = np.asarray(self._pending.result())
            if raw.ndim != 2 or raw.shape[0] == 0:
                raise ValueError(f"expected nonempty action chunk [T,D], got {raw.shape}")
            convert_started = perf_counter()
            actions = np.stack([self.convert(row) for row in raw])
            self.conversion_ms.append((perf_counter()-convert_started)*1000)
            expected_dof = 44 if self.dual_arm else 22
            if actions.shape != (len(raw), expected_dof):
                raise ValueError(f"converted official actions must have {expected_dof} columns")
            self.expired_actions += min(len(actions), max(0, timestamp - self._start))
            self._queue.put(ActionChunk(action=actions, timestamp=self._start))
            self._pending = None
        if self.overlap_mode == "blend" and self.blend_window == 0:
            receive_actions(self._queue, self.actions, timestamp, self.dual_arm)
        else:
            self._receive_with_transition(timestamp)

    def _receive_with_transition(self, timestamp: int) -> None:
        # Same observation timestamps and late-prefix discard as upstream.
        # Blend the boundary window, then use the new plan directly.
        by_time = {item.timestamp: item for item in self.actions if item.timestamp >= timestamp}
        while True:
            try:
                chunk = self._queue.get_nowait()
            except Empty:
                break
            overlap_start = max(timestamp, chunk.timestamp)
            overlap_len = sum(t in by_time for t in range(overlap_start, chunk.timestamp+len(chunk.action)))
            window = min(self.blend_window, overlap_len) if self.overlap_mode == "blend" else 0
            for index in range(max(0, timestamp - chunk.timestamp), len(chunk.action)):
                target_time = chunk.timestamp + index
                old = by_time.get(target_time)
                offset = target_time-overlap_start
                action = chunk.action[index].copy()
                if old is not None and offset < window:
                    interpolate = _interp_dual_arm_action if self.dual_arm else _interp_single_arm_action
                    action = interpolate(old.action, action, (offset+1)/(window+1))
                by_time[target_time] = ActionChunk(action=action, timestamp=target_time)
        self.actions.clear()
        self.actions.extend(by_time[t] for t in sorted(by_time))

    def close(self) -> None:
        # Finish the episode's request before the next episode resets the model.
        self._executor.shutdown(wait=True, cancel_futures=True)
