"""Linux-only runtime performance patches for the shared DexJoCo environment."""

from __future__ import annotations

import types
import time
from typing import Any


_LATEST_CONTROLLER_INTERVALS: list[float] = []


def _raw_environment(env: Any) -> Any:
    raw = env
    seen: set[int] = set()
    while hasattr(raw, "env") and id(raw) not in seen:
        seen.add(id(raw))
        raw = raw.env
    return raw


def _patch_single_arm_camera_render(
    raw: Any,
    camera_mapping: dict[str, str],
    *,
    policy_hz: float,
    controller_hz: float,
) -> bool:
    """Render only the two camera frames consumed by the single-arm policy.

    The affected DexJoCo tasks expose four frames in the fixed order
    ``front, ego_left, ego_right, wrist``.  Their policy configs consume only
    ``front`` and ``wrist``.  Reusing the front frame for the two unused slots
    preserves the task observation schema without paying for two extra renders.
    """

    camera_ids = tuple(getattr(raw, "camera_id", ()))
    required = set(camera_mapping.values())
    if len(camera_ids) != 4 or not {"front", "wrist"}.issubset(required):
        return False
    if required - {"front", "wrist"}:
        return False
    viewer = getattr(raw, "_viewer", None)
    if viewer is None:
        return False
    front_id, _, _, wrist_id = camera_ids
    cached_frames: list[Any] | None = None
    cached_policy_step = -1

    def render_required(self):
        nonlocal cached_frames, cached_policy_step
        # _compute_observation runs before env_step is incremented. The image it
        # creates belongs to the next controller observation.
        next_controller_step = int(getattr(self, "env_step", 0)) + 1
        policy_step = int(next_controller_step * policy_hz // controller_hz)
        if cached_frames is not None and policy_step == cached_policy_step:
            return cached_frames
        front = viewer.render(render_mode="rgb_array", camera_id=front_id)
        wrist = viewer.render(render_mode="rgb_array", camera_id=wrist_id)
        # The middle slots are discarded by DexJoCoOpenPIEnv. Reusing an
        # existing immutable observation frame avoids allocations as well.
        cached_frames = [front, front, front, wrist]
        cached_policy_step = policy_step
        return cached_frames

    raw.render = types.MethodType(render_required, raw)
    return True


def _install_realtime_pacer_metrics(controller_hz: float) -> None:
    """Report measured wall-clock cadence from the shared controller pacer."""

    from dex_runtime.windows_local import run_eval as shared_run_eval

    original_pacer = shared_run_eval._ActionPacer
    if getattr(original_pacer, "_linux_realtime_metrics", False):
        return

    class LinuxRealtimeActionPacer:
        _linux_realtime_metrics = True

        def __init__(self, interval_ms: float) -> None:
            global _LATEST_CONTROLLER_INTERVALS
            self._pacer = original_pacer(interval_ms)
            self._target_interval_s = 1.0 / float(controller_hz)
            self._last_return: float | None = None
            self._intervals: list[float] = []
            self._calls = 0
            _LATEST_CONTROLLER_INTERVALS = self._intervals

        def wait(self) -> None:
            self._pacer.wait()
            now = time.perf_counter()
            self._calls += 1
            if self._last_return is not None:
                self._intervals.append(now - self._last_return)
            self._last_return = now
            if self._calls % 50 != 0 or not self._intervals:
                return
            window = self._intervals[-50:]
            ordered = sorted(window)
            p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
            mean_s = sum(window) / len(window)
            misses = sum(value > self._target_interval_s * 1.10 for value in window)
            print(
                "[linux-realtime] "
                f"ticks={self._calls} actual_hz={1.0 / mean_s:.2f} "
                f"mean_ms={mean_s * 1000.0:.2f} "
                f"p95_ms={ordered[p95_index] * 1000.0:.2f} "
                f"deadline_misses_10pct={misses}/{len(window)}",
                flush=True,
            )

    shared_run_eval._ActionPacer = LinuxRealtimeActionPacer

    original_fill_metrics = shared_run_eval._fill_strict_metrics

    def fill_strict_metrics(metrics, tick_count, result):
        original_fill_metrics(metrics, tick_count, result)
        intervals = list(_LATEST_CONTROLLER_INTERVALS)
        if not intervals:
            return
        ordered = sorted(intervals)
        p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
        mean_s = sum(intervals) / len(intervals)
        target_interval_s = 1.0 / float(controller_hz)
        metrics.update(
            {
                "actual_controller_hz": round(1.0 / mean_s, 3),
                "controller_mean_ms": round(mean_s * 1000.0, 3),
                "controller_p95_ms": round(ordered[p95_index] * 1000.0, 3),
                "controller_deadline_misses_10pct": sum(
                    value > target_interval_s * 1.10 for value in intervals
                ),
                "controller_measured_intervals": len(intervals),
            }
        )

    shared_run_eval._fill_strict_metrics = fill_strict_metrics


def install_linux_runtime_patches(controller_hz: float, policy_hz: float) -> None:
    """Patch environment construction while leaving Windows sources untouched."""

    from dexjoco_openpi_client.dexjoco_openpi_env import DexJoCoOpenPIEnv

    _install_realtime_pacer_metrics(float(controller_hz))

    if getattr(DexJoCoOpenPIEnv, "_linux_realtime_patch", False):
        return
    original_start = DexJoCoOpenPIEnv.start

    def start(self):
        original_start(self)
        raw = _raw_environment(self.env)
        # Task envs contain their own wall-clock sleep. The shared strict RTC
        # loop already owns the only valid controller deadline. Disable the
        # nested limiter; setting it to controller_hz would double-pace ticks.
        if hasattr(raw, "hz"):
            raw.hz = 1.0e9
        camera_patch = _patch_single_arm_camera_render(
            raw,
            self.camera_mapping,
            policy_hz=float(policy_hz),
            controller_hz=float(controller_hz),
        )
        print(
            "Linux realtime environment: "
            "inner_pacing=disabled "
            f"policy_camera_hz={float(policy_hz):g} "
            f"policy_camera_pruning={camera_patch}",
            flush=True,
        )

    DexJoCoOpenPIEnv.start = start
    DexJoCoOpenPIEnv._linux_realtime_patch = True
