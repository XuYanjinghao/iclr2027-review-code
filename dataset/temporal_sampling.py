"""Shared temporal sampling rules for v2 video/action demonstrations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np


VALID_TEMPORAL_SAMPLING_MODES = {
    "video_4fps_action_native",
    "video_action_target_fps",
    "aligned_4fps",
}


@dataclass(frozen=True)
class TemporalSamplingPlan:
    """Indices and derived metadata for one sampled episode."""

    video_indices: np.ndarray
    action_indices: np.ndarray
    source_fps: float
    duration_seconds: float
    max_duration_seconds: float
    max_action_frames: int
    action_fps: float
    is_long: bool
    mode: str


def normalize_temporal_sampling_config(config: Optional[Mapping]) -> dict:
    cfg = dict(config or {})
    enabled = bool(cfg.get("enabled", False))
    mode = str(cfg.get("mode", "video_4fps_action_native"))
    if mode not in VALID_TEMPORAL_SAMPLING_MODES:
        raise ValueError(
            f"Unsupported temporal sampling mode {mode!r}; "
            f"expected one of {sorted(VALID_TEMPORAL_SAMPLING_MODES)}"
        )
    video_fps = float(cfg.get("video_fps", 4.0))
    action_fps_raw = cfg.get("action_fps")
    action_fps = float(action_fps_raw) if action_fps_raw is not None else None
    max_video_frames = int(cfg.get("max_video_frames", 64))
    source_fps_fallback = float(cfg.get("source_fps_fallback", 30.0))
    window_action_frames = int(cfg.get("window_action_frames", 0))
    window_duration_seconds = float(cfg.get("window_duration_seconds", 0.0))
    random_window = bool(cfg.get("random_window", False))
    enumerate_windows = bool(cfg.get("enumerate_windows", False))
    window_stride = int(cfg.get("window_stride", 1))
    approved_window_allowlist = bool(cfg.get("approved_window_allowlist", False))
    causal_visual_context = bool(cfg.get("causal_visual_context", False))
    allow_action_upsampling = bool(cfg.get("allow_action_upsampling", False))
    if video_fps <= 0:
        raise ValueError("temporal_sampling.video_fps must be > 0")
    if action_fps is not None and action_fps <= 0:
        raise ValueError("temporal_sampling.action_fps must be > 0")
    if mode == "video_action_target_fps" and action_fps is None:
        raise ValueError(
            "temporal_sampling.action_fps is required when "
            "mode='video_action_target_fps'"
        )
    if max_video_frames <= 0:
        raise ValueError("temporal_sampling.max_video_frames must be > 0")
    if source_fps_fallback <= 0:
        raise ValueError("temporal_sampling.source_fps_fallback must be > 0")
    if window_action_frames < 0:
        raise ValueError("temporal_sampling.window_action_frames must be >= 0")
    if window_duration_seconds < 0:
        raise ValueError("temporal_sampling.window_duration_seconds must be >= 0")
    if window_stride <= 0:
        raise ValueError("temporal_sampling.window_stride must be > 0")
    if enumerate_windows and window_action_frames <= 0:
        raise ValueError(
            "temporal_sampling.window_action_frames must be > 0 when "
            "enumerate_windows=true"
        )
    normalized = {
        "enabled": enabled,
        "mode": mode,
        "video_fps": video_fps,
        "max_video_frames": max_video_frames,
        "source_fps_fallback": source_fps_fallback,
        "window_action_frames": window_action_frames,
        "window_duration_seconds": window_duration_seconds,
        "random_window": random_window,
        "enumerate_windows": enumerate_windows,
        "window_stride": window_stride,
    }
    # Keep disabled opt-in behavior implicit.  Besides making absence and
    # ``false`` equivalent, this preserves cache identities produced before
    # these Stage-2-only options were introduced.  Consumers already use
    # ``cfg.get(..., False)``, while enabled options still participate in the
    # normalized config and cache identity.
    if causal_visual_context:
        normalized["causal_visual_context"] = True
    if approved_window_allowlist:
        normalized["approved_window_allowlist"] = True
    if allow_action_upsampling:
        normalized["allow_action_upsampling"] = True
    if action_fps is not None:
        normalized["action_fps"] = action_fps
    return normalized


def build_causal_visual_context_indices(
    *,
    current_index: int,
    num_frames: int,
    video_fps: float,
    timestamps: Optional[Sequence[float] | np.ndarray] = None,
    metadata_fps: Optional[float] = None,
    fallback_fps: float = 30.0,
) -> np.ndarray:
    """Return exactly ``[I_prev, I_current]`` without looking past current."""
    current_index = int(current_index)
    num_frames = int(num_frames)
    if not 0 <= current_index < num_frames:
        raise ValueError(f"current_index={current_index} is outside [0,{num_frames})")
    if float(video_fps) <= 0:
        raise ValueError("video_fps must be positive")
    values = _valid_timestamps(timestamps, num_frames)
    if values is not None:
        target_time = float(values[current_index]) - 1.0 / float(video_fps)
        previous = int(np.searchsorted(values, target_time, side="right") - 1)
        previous = min(current_index, max(0, previous))
    else:
        source_fps = resolve_source_fps(
            num_frames=num_frames,
            timestamps=None,
            metadata_fps=metadata_fps,
            fallback_fps=fallback_fps,
        )
        previous = max(0, current_index - max(1, int(round(source_fps / float(video_fps)))))
    return np.asarray([previous, current_index], dtype=np.int64)


def _valid_timestamps(
    timestamps: Optional[Sequence[float] | np.ndarray],
    num_frames: int,
) -> Optional[np.ndarray]:
    if timestamps is None:
        return None
    values = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if values.size != int(num_frames) or values.size == 0 or not np.isfinite(values).all():
        return None
    if values.size > 1 and np.any(np.diff(values) <= 0):
        return None
    return values


def resolve_source_fps(
    *,
    num_frames: int,
    timestamps: Optional[Sequence[float] | np.ndarray] = None,
    metadata_fps: Optional[float] = None,
    fallback_fps: float = 30.0,
) -> float:
    """Resolve FPS using parquet timestamps, then metadata, then fallback."""
    values = _valid_timestamps(timestamps, num_frames)
    if values is not None and values.size > 1:
        deltas = np.diff(values)
        median_delta = float(np.median(deltas))
        if median_delta > 0:
            return 1.0 / median_delta
    if metadata_fps is not None and float(metadata_fps) > 0:
        return float(metadata_fps)
    if float(fallback_fps) <= 0:
        raise ValueError("fallback_fps must be > 0")
    return float(fallback_fps)


def _timeline_and_duration(
    *,
    num_frames: int,
    source_fps: float,
    timestamps: Optional[Sequence[float] | np.ndarray],
) -> tuple[np.ndarray, float]:
    values = _valid_timestamps(timestamps, num_frames)
    if values is None:
        values = np.arange(num_frames, dtype=np.float64) / float(source_fps)
        return values, float(num_frames) / float(source_fps)
    if num_frames == 1:
        return values, 1.0 / float(source_fps)
    median_delta = float(np.median(np.diff(values)))
    duration = float(values[-1] - values[0] + median_delta)
    return values, max(duration, median_delta)


def _nearest_indices(timeline: np.ndarray, sample_times: np.ndarray) -> np.ndarray:
    if timeline.size == 1:
        return np.zeros(1, dtype=np.int64)
    right = np.searchsorted(timeline, sample_times, side="left")
    right = np.clip(right, 0, timeline.size - 1)
    left = np.clip(right - 1, 0, timeline.size - 1)
    choose_left = np.abs(sample_times - timeline[left]) <= np.abs(timeline[right] - sample_times)
    indices = np.where(choose_left, left, right).astype(np.int64)
    # Stable uniqueness avoids decoding the same source frame more than once
    # when target FPS is higher than the source FPS.
    return np.asarray(list(dict.fromkeys(indices.tolist())), dtype=np.int64)


def _uniform_time_indices(timeline: np.ndarray, count: int) -> np.ndarray:
    count = min(max(int(count), 1), int(timeline.size))
    if count >= timeline.size:
        return np.arange(timeline.size, dtype=np.int64)
    sample_times = np.linspace(timeline[0], timeline[-1], num=count, dtype=np.float64)
    return _nearest_indices(timeline, sample_times)


def build_temporal_sampling_plan(
    *,
    num_frames: int,
    config: Mapping,
    timestamps: Optional[Sequence[float] | np.ndarray] = None,
    metadata_fps: Optional[float] = None,
) -> TemporalSamplingPlan:
    """Build video/action indices for one episode.

    ``video_4fps_action_native`` keeps all native-rate actions for short
    episodes. ``video_action_target_fps`` independently resamples actions to
    ``action_fps``. Long episodes are uniformly capped according to the same
    dynamic duration budget as the video. ``aligned_4fps`` uses the video
    indices for actions and validity masks as well.
    """
    cfg = normalize_temporal_sampling_config(config)
    if int(num_frames) <= 0:
        raise ValueError("num_frames must be > 0")

    source_fps = resolve_source_fps(
        num_frames=num_frames,
        timestamps=timestamps,
        metadata_fps=metadata_fps,
        fallback_fps=cfg["source_fps_fallback"],
    )
    timeline, duration = _timeline_and_duration(
        num_frames=num_frames,
        source_fps=source_fps,
        timestamps=timestamps,
    )
    max_duration = float(cfg["max_video_frames"]) / float(cfg["video_fps"])
    if cfg.get("causal_visual_context", False) and float(cfg.get("window_duration_seconds", 0.0)) > 0:
        # Actor history and future action horizon are independent in Stage-2:
        # two causal frames at 4 FPS do not imply a 0.5-second action target.
        max_duration = float(cfg["window_duration_seconds"])
    is_long = duration > max_duration + 1e-9

    if is_long:
        video_indices = _uniform_time_indices(timeline, cfg["max_video_frames"])
    else:
        video_count = min(
            int(cfg["max_video_frames"]),
            max(1, int(np.ceil(duration * float(cfg["video_fps"]) - 1e-9))),
        )
        sample_times = timeline[0] + np.arange(video_count, dtype=np.float64) / float(cfg["video_fps"])
        sample_times = np.minimum(sample_times, timeline[-1])
        video_indices = _nearest_indices(timeline, sample_times)

    configured_action_fps = cfg.get("action_fps")
    if cfg["mode"] == "aligned_4fps":
        effective_action_fps = min(float(cfg["video_fps"]), source_fps)
        max_action_frames = int(cfg["max_video_frames"])
        action_indices = video_indices.copy()
    elif cfg["mode"] == "video_action_target_fps":
        target_action_fps = float(configured_action_fps)
        allow_upsampling = bool(cfg.get("allow_action_upsampling", False))
        effective_action_fps = target_action_fps if allow_upsampling else min(target_action_fps, source_fps)
        max_action_frames = max(1, int(round(target_action_fps * max_duration)))
        if is_long:
            if allow_upsampling:
                action_times = np.linspace(
                    timeline[0],
                    min(timeline[-1], timeline[0] + max_duration),
                    num=max_action_frames,
                    endpoint=False,
                    dtype=np.float64,
                )
                right = np.searchsorted(timeline, action_times, side="left")
                right = np.clip(right, 0, timeline.size - 1)
                left = np.clip(right - 1, 0, timeline.size - 1)
                choose_left = np.abs(action_times - timeline[left]) <= np.abs(timeline[right] - action_times)
                action_indices = np.where(choose_left, left, right).astype(np.int64)
            else:
                action_indices = _uniform_time_indices(timeline, max_action_frames)
        else:
            action_count = max(1, int(np.ceil(duration * target_action_fps - 1e-9)))
            if not allow_upsampling:
                action_count = min(num_frames, action_count)
            action_times = timeline[0] + np.arange(action_count, dtype=np.float64) / target_action_fps
            action_times = np.minimum(action_times, timeline[-1])
            if allow_upsampling:
                right = np.searchsorted(timeline, action_times, side="left")
                right = np.clip(right, 0, timeline.size - 1)
                left = np.clip(right - 1, 0, timeline.size - 1)
                choose_left = np.abs(action_times - timeline[left]) <= np.abs(timeline[right] - action_times)
                action_indices = np.where(choose_left, left, right).astype(np.int64)
            else:
                action_indices = _nearest_indices(timeline, action_times)
    else:
        effective_action_fps = source_fps
        max_action_frames = max(1, int(round(source_fps * max_duration)))
        if is_long:
            action_indices = _uniform_time_indices(timeline, max_action_frames)
        else:
            action_indices = np.arange(num_frames, dtype=np.int64)

    return TemporalSamplingPlan(
        video_indices=video_indices,
        action_indices=action_indices,
        source_fps=float(source_fps),
        duration_seconds=float(duration),
        max_duration_seconds=float(max_duration),
        max_action_frames=int(max_action_frames),
        action_fps=float(effective_action_fps),
        is_long=bool(is_long),
        mode=str(cfg["mode"]),
    )


def estimate_temporal_sample_lengths(
    *,
    num_frames: int,
    config: Mapping,
    metadata_fps: Optional[float] = None,
) -> dict[str, float | int | bool]:
    """Cheap metadata-only length estimate used by the pack sampler."""
    plan = build_temporal_sampling_plan(
        num_frames=num_frames,
        config=config,
        timestamps=None,
        metadata_fps=metadata_fps,
    )
    return {
        "video_frames": int(plan.video_indices.size),
        "action_frames": int(plan.action_indices.size),
        "source_fps": float(plan.source_fps),
        "action_fps": float(plan.action_fps),
        "is_long": bool(plan.is_long),
    }
