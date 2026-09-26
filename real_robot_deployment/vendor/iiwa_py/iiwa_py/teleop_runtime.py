from __future__ import annotations

import threading
import time
from typing import Callable, Optional

import numpy as np


class FixedRateVectorPublisher:
    """Publish the latest finite vector at a fixed rate without blocking control."""

    def __init__(
        self,
        publish: Callable[[np.ndarray], None],
        rate_hz: float,
        name: str,
        transition_s: float = 0.0,
    ) -> None:
        self._publish = publish
        self._period = 1.0 / float(rate_hz)
        self._transition_s = max(0.0, float(transition_s))
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._target: Optional[np.ndarray] = None
        self._transition_start: Optional[np.ndarray] = None
        self._transition_started = 0.0
        self._published: Optional[np.ndarray] = None
        self._enabled = False
        self._last_duration_s = 0.0
        self._last_interval_s = float("nan")
        self._last_publish_time: Optional[float] = None
        self._error = ""
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def set_target(self, target: np.ndarray, enabled: bool = True) -> None:
        value = np.asarray(target, dtype=float).copy()
        if not np.all(np.isfinite(value)):
            raise ValueError("后台发布目标包含 NaN 或 Inf")
        with self._lock:
            if self._target is None or not np.allclose(
                value, self._target, atol=1e-12, rtol=0.0
            ):
                self._transition_start = (
                    self._published.copy() if self._published is not None else value.copy()
                )
                self._transition_started = time.monotonic()
            self._target = value
            self._enabled = bool(enabled)

    def pause(self) -> None:
        with self._lock:
            self._enabled = False

    def diagnostics(self) -> tuple[float, str]:
        with self._lock:
            return self._last_duration_s, self._error

    def publish_interval_s(self) -> float:
        with self._lock:
            return self._last_interval_s

    def _run(self) -> None:
        deadline = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                target = None if not self._enabled or self._target is None else self._target.copy()
                transition_start = (
                    None if self._transition_start is None else self._transition_start.copy()
                )
                transition_started = self._transition_started
            if target is not None:
                command = target
                if transition_start is not None and self._transition_s > 0.0:
                    alpha = min(
                        1.0,
                        max(0.0, (time.monotonic() - transition_started) / self._transition_s),
                    )
                    command = transition_start + alpha * (target - transition_start)
                started = time.monotonic()
                try:
                    self._publish(command)
                    error = ""
                except Exception as exc:
                    error = str(exc)
                duration = time.monotonic() - started
                with self._lock:
                    publish_time = time.monotonic()
                    if self._last_publish_time is not None:
                        self._last_interval_s = publish_time - self._last_publish_time
                    self._last_publish_time = publish_time
                    if not error:
                        self._published = command.copy()
                    self._last_duration_s = duration
                    self._error = error
            deadline += self._period
            delay = deadline - time.monotonic()
            if delay <= 0.0:
                deadline = time.monotonic()
                delay = 0.0
            self._wake.wait(delay)
            self._wake.clear()

    def close(self) -> None:
        self.pause()
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=2.0)


class JerkLimitedJointTracker:
    """Track changing joint targets with bounded velocity, acceleration, and jerk."""

    def __init__(self, q: np.ndarray) -> None:
        self.q = np.asarray(q, dtype=float).copy()
        self.velocity = np.zeros_like(self.q)
        self.acceleration = np.zeros_like(self.q)

    def reset(self, q: np.ndarray) -> None:
        self.q = np.asarray(q, dtype=float).copy()
        self.velocity.fill(0.0)
        self.acceleration.fill(0.0)

    def update(
        self,
        target: np.ndarray,
        dt: float,
        max_velocity: float,
        max_acceleration: float,
        max_jerk: float,
        response_rad_s: float = 4.0,
    ) -> tuple[np.ndarray, bool]:
        goal = np.asarray(target, dtype=float)
        step_time = max(1e-4, float(dt))
        error = goal - self.q
        # Critically damped position servo, then
        # enforce physical velocity/acceleration/jerk bounds.
        omega = max(0.1, float(response_rad_s))
        desired_acceleration = np.clip(
            omega * omega * error - 2.0 * omega * self.velocity,
            -abs(max_acceleration),
            abs(max_acceleration),
        )
        pushing_upper = (self.velocity >= abs(max_velocity)) & (desired_acceleration > 0.0)
        pushing_lower = (self.velocity <= -abs(max_velocity)) & (desired_acceleration < 0.0)
        desired_acceleration = np.where(pushing_upper | pushing_lower, 0.0, desired_acceleration)
        acceleration_step = np.clip(
            desired_acceleration - self.acceleration,
            -abs(max_jerk) * step_time,
            abs(max_jerk) * step_time,
        )
        self.acceleration = np.clip(
            self.acceleration + acceleration_step,
            -abs(max_acceleration),
            abs(max_acceleration),
        )
        self.velocity = np.clip(
            self.velocity + self.acceleration * step_time,
            -abs(max_velocity),
            abs(max_velocity),
        )
        next_q = self.q + self.velocity * step_time
        settled = (
            (np.abs(error) < 1e-6)
            & (np.abs(self.velocity) < 1e-3)
            & (np.abs(self.acceleration) < 0.02)
        )
        next_q = np.where(settled, goal, next_q)
        self.velocity = np.where(settled, 0.0, self.velocity)
        self.acceleration = np.where(settled, 0.0, self.acceleration)
        limited = not np.allclose(next_q, goal, atol=1e-12, rtol=0.0)
        self.q = next_q
        return self.q.copy(), limited
