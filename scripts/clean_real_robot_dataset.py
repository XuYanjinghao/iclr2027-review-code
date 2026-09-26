#!/usr/bin/env python3
"""Create non-destructive baseline and 1.5x review datasets.

The authoritative output is each variant's timeline.jsonl.  Preview MP4 files
are re-encoded for visual inspection; downstream conversion should always use
the timeline to retrieve exact source frames from the immutable raw videos.
"""

from __future__ import annotations

import argparse
import bisect
from collections import Counter
from dataclasses import dataclass
from itertools import product
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Iterable


ROLES = ("third_person", "right_hand_left_iiwa", "left_hand_right_iiwa")
TASK_RE = re.compile(r"^任务[123]-")
DEFAULT_FFMPEG = Path("/path/to/conda/envs/dex_env/bin/ffmpeg")
DEFAULT_FFPROBE = Path("/path/to/conda/envs/dex_env/bin/ffprobe")


@dataclass
class Frame:
    source_sample_index: int
    sample_time_ns: int
    server_time_ns: int
    camera_indices: dict[str, int]
    robot_valid: bool
    active: tuple[bool, bool]
    paused: tuple[bool, bool]
    modes: tuple[str, str]
    manual_hold: bool
    finger_zeroing: bool
    zeroing_hands: tuple[str, ...]
    rebind_sequence: int
    arm_max_speed: float
    arm_positions: tuple[float, ...]
    eef_positions: tuple[tuple[float, ...], ...]
    eef_quaternions: tuple[tuple[float, ...], ...]
    hand_positions: tuple[float, ...]
    reasons: set[str]
    segment_id: int = -1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("/path/to/workspace/realsense_robot_collector/dataset_three_cameras"),
    )
    parser.add_argument(
        "--control-root",
        type=Path,
        default=Path("/path/to/workspace/iiwa_py/recordings"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/path/to/workspace/Dex/outputs/real_robot_cleaned"),
    )
    parser.add_argument("--ffmpeg", type=Path, default=DEFAULT_FFMPEG)
    parser.add_argument("--ffprobe", type=Path, default=DEFAULT_FFPROBE)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--static-min-seconds", type=float, default=3.0)
    parser.add_argument("--static-edge-seconds", type=float, default=0.5)
    parser.add_argument("--arm-static-rad-s", type=float, default=5e-4)
    parser.add_argument("--hand-static-deg-s", type=float, default=0.05)
    parser.add_argument("--rebind-guard-seconds", type=float, default=0.25)
    parser.add_argument("--min-segment-seconds", type=float, default=0.5)
    parser.add_argument(
        "--prune-low-progress",
        action="store_true",
        help="Remove long state-return loops/holds using both arms and both hands",
    )
    parser.add_argument("--low-progress-min-seconds", type=float, default=3.0)
    parser.add_argument("--low-progress-max-eef-mm", type=float, default=15.0)
    parser.add_argument("--low-progress-max-eef-deg", type=float, default=5.0)
    parser.add_argument("--low-progress-max-arm-joint-deg", type=float, default=7.0)
    parser.add_argument("--low-progress-max-hand-joint-deg", type=float, default=5.0)
    parser.add_argument("--low-progress-max-cuts-per-segment", type=int, default=1)
    parser.add_argument("--transition-hold-min-seconds", type=float, default=1.0)
    parser.add_argument("--transition-hold-max-eef-mm", type=float, default=3.0)
    parser.add_argument("--transition-hold-max-eef-deg", type=float, default=1.0)
    parser.add_argument("--transition-hold-max-arm-joint-deg", type=float, default=1.5)
    parser.add_argument("--transition-hold-max-hand-joint-deg", type=float, default=2.0)
    parser.add_argument(
        "--prune-task3-drawer-recovery",
        action="store_true",
        help=(
            "For task 3, remove a long drawer-state return loop across control "
            "segments using the fixed third-person cabinet ROI"
        ),
    )
    parser.add_argument("--drawer-recovery-min-seconds", type=float, default=8.0)
    parser.add_argument("--drawer-recovery-max-seconds", type=float, default=30.0)
    parser.add_argument("--drawer-recovery-sample-stride", type=int, default=3)
    parser.add_argument("--drawer-recovery-max-visual-mad", type=float, default=8.0)
    parser.add_argument(
        "--drawer-recovery-roi",
        default="240,310,640,490",
        help="Third-person pixel ROI x0,y0,x1,y1 used for task-3 drawer matching",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("baseline", "speed_1p5x"),
        default=("baseline", "speed_1p5x"),
        help="Output variants to generate; use --variants speed_1p5x for compact review output",
    )
    parser.add_argument(
        "--discontinuity-policy",
        choices=("none", "large", "all"),
        default="none",
        help=(
            "Mark no cleaning splices, only physically large splices, or every "
            "cleaning splice as a hard training boundary"
        ),
    )
    parser.add_argument("--discontinuity-max-eef-mm", type=float, default=15.0)
    parser.add_argument("--discontinuity-max-eef-deg", type=float, default=5.0)
    parser.add_argument("--discontinuity-max-arm-joint-deg", type=float, default=7.0)
    parser.add_argument("--discontinuity-max-hand-joint-deg", type=float, default=5.0)
    parser.add_argument("--training-action-frames", type=int, default=30)
    parser.add_argument("--training-window-stride", type=int, default=30)
    parser.add_argument("--training-visual-history-frames", type=int, default=8)
    parser.add_argument("--crf", type=int, default=24)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--episode-regex", help="Only process matching episode names")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeline-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _json_lines(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _compact_camera(record: dict) -> dict:
    camera_timestamp_ms = record.get("color_timestamp_ms")
    domain = str(record.get("timestamp_domain"))
    receive_ns = record.get("client_frame_receive_time_ns")
    if isinstance(camera_timestamp_ms, (int, float)) and "global_time" in domain:
        sync_ns = round(camera_timestamp_ms * 1e6)
    else:
        sync_ns = receive_ns
    return {
        "video_frame_index": int(record.get("video_frame_index", 0)),
        "sync_time_ns": int(sync_ns),
    }


def _repair_sync_rows(episode: Path) -> list[dict]:
    timelines: dict[str, tuple[list[int], list[dict]]] = {}
    for role in ROLES[1:]:
        records = [_compact_camera(row) for row in _json_lines(episode / role / "metadata.jsonl")]
        records.sort(key=lambda row: row["sync_time_ns"])
        timelines[role] = ([row["sync_time_ns"] for row in records], records)

    rows: list[dict] = []
    for sample_index, master in enumerate(_json_lines(episode / "third_person" / "metadata.jsonl")):
        master_camera = _compact_camera(master)
        target = master_camera["sync_time_ns"]
        camera_frames = {"third_person": master_camera}
        for role in ROLES[1:]:
            times, records = timelines[role]
            index = bisect.bisect_left(times, target)
            candidates = []
            if index < len(records):
                candidates.append(records[index])
            if index:
                candidates.append(records[index - 1])
            if not candidates:
                raise RuntimeError(f"empty camera timeline: {episode / role}")
            camera_frames[role] = min(candidates, key=lambda row: abs(row["sync_time_ns"] - target))
        rows.append(
            {
                "sample_index": sample_index,
                "sample_time_ns": target,
                "camera_frames": camera_frames,
                "robot_valid": bool(master.get("robot_valid")),
                "robot_state": master.get("robot_state"),
            }
        )
    return rows


def load_sync_rows(episode: Path) -> tuple[list[dict], bool]:
    sync_path = episode / "synchronized_robot_state.txt"
    if sync_path.exists():
        return list(_json_lines(sync_path)), False
    return _repair_sync_rows(episode), True


def _float_tuple(values: object, expected: int) -> tuple[float, ...]:
    if not isinstance(values, list) or len(values) != expected:
        return ()
    try:
        return tuple(float(value) for value in values)
    except (TypeError, ValueError):
        return ()


def make_frames(rows: list[dict]) -> list[Frame]:
    frames: list[Frame] = []
    for row in rows:
        reasons: set[str] = set()
        robot_state = row.get("robot_state") or {}
        teleop = robot_state.get("teleop") or {}
        robots = robot_state.get("robots") or {}
        hands = teleop.get("hands") or {}
        left_hand = hands.get("left") or {}
        right_hand = hands.get("right") or {}

        if not robot_state or not teleop:
            reasons.add("missing_robot_or_teleop")
        manual_hold = bool(teleop.get("manual_hold"))
        finger_zeroing = bool(teleop.get("finger_zeroing"))
        zeroing_hands = tuple(str(x) for x in (teleop.get("zeroing_hands") or []))
        active = (bool(left_hand.get("active")), bool(right_hand.get("active")))
        paused = (bool(left_hand.get("paused")), bool(right_hand.get("paused")))
        modes = (str(left_hand.get("control_mode", "unknown")), str(right_hand.get("control_mode", "unknown")))

        if manual_hold:
            reasons.add("manual_hold")
        # Finger zeroing can be a task-relevant physical motion (for example,
        # opening the hand to release an object).  Keep it in the visual
        # timeline and use its transitions only as segment boundaries.  The
        # event remains explicitly recorded for downstream policy decisions.
        if not any(active):
            reasons.add("not_active")
        if all(paused):
            reasons.add("both_paused")

        rebind = teleop.get("rebind") or {}
        try:
            rebind_sequence = int(rebind.get("sequence", 0))
        except (TypeError, ValueError):
            rebind_sequence = 0

        arm_speeds: list[float] = []
        arm_positions: list[float] = []
        eef_positions: list[tuple[float, ...]] = []
        eef_quaternions: list[tuple[float, ...]] = []
        hand_positions: list[float] = []
        for side in ("left", "right"):
            robot = robots.get(side) or {}
            iiwa = robot.get("iiwa") or {}
            eef = robot.get("eef") or {}
            dex = robot.get("dexhand") or {}
            velocities = _float_tuple(iiwa.get("joint_velocity_rad_s"), 7)
            if velocities:
                arm_speeds.extend(abs(value) for value in velocities)
            arm_positions.extend(_float_tuple(iiwa.get("joint_position_rad"), 7))
            eef_positions.append(_float_tuple(eef.get("position_m"), 3))
            eef_quaternions.append(_float_tuple(eef.get("quaternion_xyzw"), 4))
            hand_positions.extend(_float_tuple(dex.get("joint_position_deg"), 12))

        camera_indices: dict[str, int] = {}
        for role in ROLES:
            camera = (row.get("camera_frames") or {}).get(role) or {}
            value = camera.get("video_frame_index")
            if not isinstance(value, int):
                reasons.add("missing_camera_index")
                value = 0
            camera_indices[role] = value

        server_ns = robot_state.get("server_recv_time_ns")
        if not isinstance(server_ns, int):
            reasons.add("missing_server_time")
            server_ns = 0
        frames.append(
            Frame(
                source_sample_index=int(row.get("sample_index", len(frames))),
                sample_time_ns=int(row.get("sample_time_ns", 0)),
                server_time_ns=server_ns,
                camera_indices=camera_indices,
                robot_valid=bool(row.get("robot_valid")),
                active=active,
                paused=paused,
                modes=modes,
                manual_hold=manual_hold,
                finger_zeroing=finger_zeroing,
                zeroing_hands=zeroing_hands,
                rebind_sequence=rebind_sequence,
                arm_max_speed=max(arm_speeds, default=math.inf),
                arm_positions=tuple(arm_positions),
                eef_positions=tuple(eef_positions),
                eef_quaternions=tuple(eef_quaternions),
                hand_positions=tuple(hand_positions),
                reasons=reasons,
            )
        )
    return frames


def apply_rebind_guard(frames: list[Frame], fps: int, seconds: float) -> None:
    radius = max(0, round(fps * seconds))
    previous = frames[0].rebind_sequence if frames else 0
    for index, frame in enumerate(frames):
        if frame.rebind_sequence != previous:
            for guarded in frames[max(0, index - radius) : min(len(frames), index + radius + 1)]:
                guarded.reasons.add("rebind_guard")
        previous = frame.rebind_sequence


def apply_long_static_filter(
    frames: list[Frame],
    fps: int,
    min_seconds: float,
    edge_seconds: float,
    arm_threshold: float,
    hand_threshold: float,
) -> None:
    minimum = max(1, round(min_seconds * fps))
    edge = max(0, round(edge_seconds * fps))
    stationary = [False] * len(frames)
    for index, frame in enumerate(frames):
        if frame.reasons or index == 0 or len(frame.hand_positions) != 24:
            continue
        previous = frames[index - 1]
        dt = (frame.server_time_ns - previous.server_time_ns) / 1e9
        if dt <= 0 or dt > 0.2 or len(previous.hand_positions) != 24:
            continue
        hand_speed = max(
            (abs(a - b) / dt for a, b in zip(frame.hand_positions, previous.hand_positions)),
            default=math.inf,
        )
        stationary[index] = frame.arm_max_speed < arm_threshold and hand_speed < hand_threshold

    start = 0
    while start < len(frames):
        if not stationary[start]:
            start += 1
            continue
        signature = (frames[start].active, frames[start].paused, frames[start].modes)
        end = start + 1
        while end < len(frames) and stationary[end]:
            current_signature = (frames[end].active, frames[end].paused, frames[end].modes)
            if current_signature != signature:
                break
            end += 1
        if end - start >= minimum:
            for frame in frames[start + edge : max(start + edge, end - edge)]:
                frame.reasons.add("long_static")
        start = end


def assign_segments(frames: list[Frame], fps: int, min_seconds: float) -> list[list[Frame]]:
    provisional: list[list[Frame]] = []
    current: list[Frame] = []
    previous: Frame | None = None
    for frame in frames:
        boundary = False
        if previous is not None:
            boundary = (
                frame.source_sample_index != previous.source_sample_index + 1
                or frame.server_time_ns - previous.server_time_ns > 200_000_000
                or frame.active != previous.active
                or frame.paused != previous.paused
                or frame.modes != previous.modes
                or frame.finger_zeroing != previous.finger_zeroing
                or frame.zeroing_hands != previous.zeroing_hands
                or frame.rebind_sequence != previous.rebind_sequence
            )
        if frame.reasons:
            if current:
                provisional.append(current)
                current = []
        else:
            if boundary and current:
                provisional.append(current)
                current = []
            current.append(frame)
        previous = frame
    if current:
        provisional.append(current)

    # Do not discard valid short fragments.  Mode/event transitions often
    # create sub-second segments containing the beginning or end of a release,
    # grasp, or contact action.  Window-length filtering belongs in the later
    # training conversion stage, where neighbouring context is available.
    _ = fps, min_seconds  # retained for CLI/backward compatibility
    segments = provisional
    for segment_id, segment in enumerate(segments):
        for frame in segment:
            frame.segment_id = segment_id
    return segments


def _quaternion_angle_degrees(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if len(a) != 4 or len(b) != 4:
        return math.inf
    norm_a = math.sqrt(sum(value * value for value in a))
    norm_b = math.sqrt(sum(value * value for value in b))
    if norm_a == 0 or norm_b == 0:
        return math.inf
    dot = abs(sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b))
    return math.degrees(2.0 * math.acos(min(1.0, max(-1.0, dot))))


def _low_progress_metrics(before: Frame, after: Frame) -> list[dict[str, float]] | None:
    if (
        len(before.arm_positions) != 14
        or len(after.arm_positions) != 14
        or len(before.hand_positions) != 24
        or len(after.hand_positions) != 24
        or len(before.eef_positions) != 2
        or len(after.eef_positions) != 2
        or len(before.eef_quaternions) != 2
        or len(after.eef_quaternions) != 2
    ):
        return None
    metrics = []
    for side_index in range(2):
        position_before = before.eef_positions[side_index]
        position_after = after.eef_positions[side_index]
        if len(position_before) != 3 or len(position_after) != 3:
            return None
        arm_slice = slice(side_index * 7, (side_index + 1) * 7)
        hand_slice = slice(side_index * 12, (side_index + 1) * 12)
        metrics.append(
            {
                "eef_translation_mm": math.dist(position_before, position_after) * 1000.0,
                "eef_rotation_deg": _quaternion_angle_degrees(
                    before.eef_quaternions[side_index], after.eef_quaternions[side_index]
                ),
                "arm_joint_max_deg": math.degrees(
                    max(
                        abs(x - y)
                        for x, y in zip(before.arm_positions[arm_slice], after.arm_positions[arm_slice])
                    )
                ),
                "hand_joint_max_deg": max(
                    abs(x - y)
                    for x, y in zip(before.hand_positions[hand_slice], after.hand_positions[hand_slice])
                ),
            }
        )
    return metrics


def _low_progress_pair_matches(before: Frame, after: Frame, args: argparse.Namespace) -> tuple[bool, list[dict[str, float]] | None]:
    if (
        before.active != after.active
        or before.paused != after.paused
        or before.modes != after.modes
        or before.finger_zeroing != after.finger_zeroing
        or before.zeroing_hands != after.zeroing_hands
        or before.rebind_sequence != after.rebind_sequence
    ):
        return False, None
    metrics = _low_progress_metrics(before, after)
    if metrics is None:
        return False, None
    matches = all(
        metric["eef_translation_mm"] <= args.low_progress_max_eef_mm
        and metric["eef_rotation_deg"] <= args.low_progress_max_eef_deg
        and metric["arm_joint_max_deg"] <= args.low_progress_max_arm_joint_deg
        and metric["hand_joint_max_deg"] <= args.low_progress_max_hand_joint_deg
        for metric in metrics
    )
    return matches, metrics


def _transition_hold_pair_matches(
    before: Frame, after: Frame, args: argparse.Namespace
) -> tuple[bool, list[dict[str, float]] | None]:
    if (
        before.active != after.active
        or before.paused != after.paused
        or before.modes != after.modes
        or before.finger_zeroing
        or after.finger_zeroing
        or before.zeroing_hands
        or after.zeroing_hands
    ):
        return False, None
    metrics = _low_progress_metrics(before, after)
    if metrics is None:
        return False, None
    matches = all(
        metric["eef_translation_mm"] <= args.transition_hold_max_eef_mm
        and metric["eef_rotation_deg"] <= args.transition_hold_max_eef_deg
        and metric["arm_joint_max_deg"] <= args.transition_hold_max_arm_joint_deg
        and metric["hand_joint_max_deg"] <= args.transition_hold_max_hand_joint_deg
        for metric in metrics
    )
    return matches, metrics


def _eef_path_metrics(frames: list[Frame]) -> list[dict[str, float]]:
    result = []
    for side_index in range(2):
        positions = [frame.eef_positions[side_index] for frame in frames]
        path_m = sum(math.dist(a, b) for a, b in zip(positions, positions[1:]))
        result.append(
            {
                "path_length_m": path_m,
                "net_displacement_mm": math.dist(positions[0], positions[-1]) * 1000.0,
            }
        )
    return result


def apply_transition_hold_pruning(
    segments: list[list[Frame]], args: argparse.Namespace, fps: int
) -> list[dict]:
    minimum_removed = max(1, round(args.transition_hold_min_seconds * fps))
    audits: list[dict] = []

    def record_cut(
        frames: list[Frame], start: int, end: int, segment_id: int, boundary_side: str
    ) -> None:
        removed_frames = frames[start + 1 : end]
        if len(removed_frames) < minimum_removed:
            return
        matches, metrics = _transition_hold_pair_matches(frames[start], frames[end], args)
        if not matches or metrics is None:
            return
        paths = _eef_path_metrics(frames[start : end + 1])
        for frame in removed_frames:
            frame.reasons.add("mode_transition_hold")
        audits.append(
            {
                "kind": "mode_transition_hold",
                "boundary_side": boundary_side,
                "original_segment_id": segment_id,
                "before_source_sample_index": frames[start].source_sample_index,
                "after_source_sample_index": frames[end].source_sample_index,
                "removed_source_sample_start": removed_frames[0].source_sample_index,
                "removed_source_sample_end": removed_frames[-1].source_sample_index,
                "removed_frames": len(removed_frames),
                "removed_duration_seconds": len(removed_frames) / fps,
                "endpoint_metrics": {"left": metrics[0], "right": metrics[1]},
                "interval_motion": {"left": paths[0], "right": paths[1]},
                "visual_object_state_checked": False,
            }
        )

    for boundary_index in range(len(segments) - 1):
        left = segments[boundary_index]
        right = segments[boundary_index + 1]
        before = left[-1]
        after = right[0]
        if before.modes == after.modes and before.rebind_sequence == after.rebind_sequence:
            continue

        stable_start = len(left) - 1
        while stable_start > 0:
            matches, _ = _transition_hold_pair_matches(left[stable_start - 1], before, args)
            if not matches:
                break
            stable_start -= 1
        record_cut(left, stable_start, len(left) - 1, boundary_index, "before")

        stable_end = 0
        while stable_end + 1 < len(right):
            matches, _ = _transition_hold_pair_matches(after, right[stable_end + 1], args)
            if not matches:
                break
            stable_end += 1
        record_cut(right, 0, stable_end, boundary_index + 1, "after")

    audits.sort(key=lambda item: item["before_source_sample_index"])
    return audits


def _find_longest_low_progress_return(
    frames: list[Frame], args: argparse.Namespace, fps: int
) -> tuple[int, int, list[dict[str, float]]] | None:
    minimum_removed = max(1, round(args.low_progress_min_seconds * fps))
    if len(frames) < minimum_removed + 2:
        return None
    if any(len(frame.eef_positions) != 2 or any(len(position) != 3 for position in frame.eef_positions) for frame in frames):
        return None

    # Hash the arm with the larger positional range.  Endpoint candidates in
    # neighbouring cells are then checked against the complete bimanual state.
    spreads = []
    for side_index in range(2):
        coordinates = list(zip(*(frame.eef_positions[side_index] for frame in frames)))
        spreads.append(sum(max(axis) - min(axis) for axis in coordinates))
    hash_side = max(range(2), key=lambda index: spreads[index])
    cell_size = max(args.low_progress_max_eef_mm / 1000.0, 1e-6)
    offsets = tuple(product((-1, 0, 1), repeat=3))
    buckets: dict[tuple[int, int, int], list[int]] = {}
    best: tuple[int, int, list[dict[str, float]]] | None = None

    for end, frame in enumerate(frames):
        position = frame.eef_positions[hash_side]
        key = tuple(math.floor(value / cell_size) for value in position)
        for offset in offsets:
            neighbour = tuple(value + delta for value, delta in zip(key, offset))
            for start in buckets.get(neighbour, ()):
                removed = end - start - 1
                if removed < minimum_removed:
                    continue
                if best is not None and removed <= best[1] - best[0] - 1:
                    break
                matches, metrics = _low_progress_pair_matches(frames[start], frame, args)
                if matches and metrics is not None:
                    best = (start, end, metrics)
                    break
        buckets.setdefault(key, []).append(end)
    return best


def apply_low_progress_pruning(
    segments: list[list[Frame]], args: argparse.Namespace, fps: int
) -> list[dict]:
    audits: list[dict] = []

    def prune_chunk(chunk: list[Frame], original_segment_id: int, cuts_left: list[int]) -> None:
        if cuts_left[0] <= 0:
            return
        candidate = _find_longest_low_progress_return(chunk, args, fps)
        if candidate is None:
            return
        start, end, metrics = candidate
        removed_frames = chunk[start + 1 : end]
        if not removed_frames:
            return
        paths = _eef_path_metrics(chunk[start : end + 1])
        for frame in removed_frames:
            frame.reasons.add("low_progress_return")
        audits.append(
            {
                "kind": "state_return_loop",
                "original_segment_id": original_segment_id,
                "before_source_sample_index": chunk[start].source_sample_index,
                "after_source_sample_index": chunk[end].source_sample_index,
                "removed_source_sample_start": removed_frames[0].source_sample_index,
                "removed_source_sample_end": removed_frames[-1].source_sample_index,
                "removed_frames": len(removed_frames),
                "removed_duration_seconds": len(removed_frames) / fps,
                "endpoint_metrics": {"left": metrics[0], "right": metrics[1]},
                "interval_motion": {"left": paths[0], "right": paths[1]},
                "visual_object_state_checked": False,
            }
        )
        cuts_left[0] -= 1
        prune_chunk(chunk[: start + 1], original_segment_id, cuts_left)
        prune_chunk(chunk[end:], original_segment_id, cuts_left)

    for original_segment_id, segment in enumerate(segments):
        prune_chunk(segment, original_segment_id, [args.low_progress_max_cuts_per_segment])
    audits.sort(key=lambda item: item["before_source_sample_index"])
    return audits


def _parse_pixel_roi(value: str) -> tuple[int, int, int, int]:
    try:
        roi = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise ValueError(f"invalid pixel ROI {value!r}; expected x0,y0,x1,y1") from exc
    if len(roi) != 4 or roi[0] < 0 or roi[1] < 0 or roi[2] <= roi[0] or roi[3] <= roi[1]:
        raise ValueError(f"invalid pixel ROI {value!r}; expected x0,y0,x1,y1")
    return roi


def _choose_drawer_recovery_candidate(candidates: list[dict]) -> dict | None:
    """Prefer continuity among candidates that retain at least 90% of the longest cut."""
    if not candidates:
        return None
    longest = max(candidate["removed_frames"] for candidate in candidates)
    eligible = [
        candidate
        for candidate in candidates
        if candidate["removed_frames"] >= 0.9 * longest
    ]
    return min(
        eligible,
        key=lambda candidate: (
            candidate["continuity_score"],
            -candidate["removed_frames"],
            candidate["start_index"],
        ),
    )


def _drawer_visual_features(
    video_path: Path,
    sampled_frames: list[Frame],
    roi: tuple[int, int, int, int],
) -> dict[int, object]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "--prune-task3-drawer-recovery requires OpenCV (cv2)"
        ) from exc

    wanted: dict[int, list[int]] = {}
    for frame in sampled_frames:
        wanted.setdefault(frame.camera_indices["third_person"], []).append(
            frame.source_sample_index
        )
    if not wanted:
        return {}

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open third-person video for visual pruning: {video_path}")
    features: dict[int, object] = {}
    maximum_index = max(wanted)
    video_index = 0
    x0, y0, x1, y1 = roi
    try:
        while video_index <= maximum_index:
            ok, image = capture.read()
            if not ok:
                break
            if video_index in wanted:
                height, width = image.shape[:2]
                if x1 > width or y1 > height:
                    raise RuntimeError(
                        f"drawer ROI {roi} exceeds {width}x{height} video: {video_path}"
                    )
                crop = image[y0:y1, x0:x1]
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (100, 45), interpolation=cv2.INTER_AREA)
                gray = cv2.GaussianBlur(gray, (5, 5), 0)
                for source_index in wanted[video_index]:
                    features[source_index] = gray
            video_index += 1
    finally:
        capture.release()
    return features


def apply_task3_drawer_recovery_pruning(
    segments: list[list[Frame]],
    args: argparse.Namespace,
    episode: Path,
) -> list[dict]:
    """Remove one long task-3 recovery excursion using vision plus robot continuity.

    Task 3 has a fixed camera and cabinet.  The manipulating arm may leave a
    nearly closed drawer and later return while the supporting arm barely
    moves.  Unlike the generic state loop, this check may cross rebind/mode
    segment boundaries, so it also requires a visually similar cabinet ROI.
    """
    if not episode.name.startswith("任务3-"):
        return []
    frames = [frame for segment in segments for frame in segment]
    stride = max(1, args.drawer_recovery_sample_stride)
    if len(frames) < args.drawer_recovery_min_seconds * args.fps + 2:
        return []
    sampled = [(index, frame) for index, frame in enumerate(frames) if index % stride == 0]
    if sampled[-1][0] != len(frames) - 1:
        sampled.append((len(frames) - 1, frames[-1]))

    roi = _parse_pixel_roi(args.drawer_recovery_roi)
    features = _drawer_visual_features(
        episode / "third_person" / "camera.mp4",
        [frame for _, frame in sampled],
        roi,
    )
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "--prune-task3-drawer-recovery requires OpenCV and NumPy"
        ) from exc

    cumulative_paths = [[0.0] for _ in range(2)]
    for before, after in zip(frames, frames[1:]):
        for side_index in range(2):
            cumulative_paths[side_index].append(
                cumulative_paths[side_index][-1]
                + math.dist(before.eef_positions[side_index], after.eef_positions[side_index])
            )

    minimum_removed = round(args.drawer_recovery_min_seconds * args.fps)
    maximum_removed = round(args.drawer_recovery_max_seconds * args.fps)
    candidates: list[dict] = []
    for sample_index, (start, before) in enumerate(sampled):
        before_feature = features.get(before.source_sample_index)
        if before_feature is None:
            continue
        for end, after in sampled[sample_index + 1 :]:
            removed_count = end - start - 1
            if removed_count < minimum_removed:
                continue
            if removed_count > maximum_removed:
                break
            if (
                before.segment_id == after.segment_id
                or before.active != after.active
                or before.paused != after.paused
                or before.modes != after.modes
                or before.modes != ("arm", "arm")
                or before.finger_zeroing
                or after.finger_zeroing
                or before.zeroing_hands
                or after.zeroing_hands
            ):
                continue
            metrics = _low_progress_metrics(before, after)
            if metrics is None:
                continue

            active_side = None
            for candidate_active_side in range(2):
                active = metrics[candidate_active_side]
                support = metrics[1 - candidate_active_side]
                if (
                    active["eef_translation_mm"] <= 45.0
                    and active["eef_rotation_deg"] <= 22.0
                    and active["arm_joint_max_deg"] <= 28.0
                    and active["hand_joint_max_deg"] <= 6.0
                    and support["eef_translation_mm"] <= 5.0
                    and support["eef_rotation_deg"] <= 3.0
                    and support["arm_joint_max_deg"] <= 3.0
                    and support["hand_joint_max_deg"] <= 8.0
                ):
                    active_side = candidate_active_side
                    break
            if active_side is None:
                continue

            active_path = cumulative_paths[active_side][end] - cumulative_paths[active_side][start]
            support_path = cumulative_paths[1 - active_side][end] - cumulative_paths[1 - active_side][start]
            if active_path < 0.30 or support_path > 0.05:
                continue
            after_feature = features.get(after.source_sample_index)
            if after_feature is None:
                continue
            visual_mad = float(np.mean(cv2.absdiff(before_feature, after_feature)))
            if visual_mad > args.drawer_recovery_max_visual_mad:
                continue

            active = metrics[active_side]
            support = metrics[1 - active_side]
            continuity_score = (
                visual_mad
                + active["eef_translation_mm"] / 15.0
                + active["eef_rotation_deg"] / 10.0
                + active["arm_joint_max_deg"] / 12.0
                + support["hand_joint_max_deg"] / 8.0
            )
            candidates.append(
                {
                    "start_index": start,
                    "end_index": end,
                    "removed_frames": removed_count,
                    "continuity_score": continuity_score,
                    "visual_mad": visual_mad,
                    "active_side": active_side,
                    "active_path_m": active_path,
                    "support_path_m": support_path,
                    "endpoint_metrics": metrics,
                }
            )

    selected = _choose_drawer_recovery_candidate(candidates)
    if selected is None:
        return []
    start = selected["start_index"]
    end = selected["end_index"]
    removed_frames = frames[start + 1 : end]
    for frame in removed_frames:
        frame.reasons.add("task3_drawer_recovery")
    metrics = selected["endpoint_metrics"]
    return [
        {
            "kind": "task3_drawer_recovery",
            "before_original_segment_id": frames[start].segment_id,
            "after_original_segment_id": frames[end].segment_id,
            "before_source_sample_index": frames[start].source_sample_index,
            "after_source_sample_index": frames[end].source_sample_index,
            "removed_source_sample_start": removed_frames[0].source_sample_index,
            "removed_source_sample_end": removed_frames[-1].source_sample_index,
            "removed_frames": len(removed_frames),
            "removed_duration_seconds": len(removed_frames) / args.fps,
            "active_side": "left" if selected["active_side"] == 0 else "right",
            "endpoint_metrics": {"left": metrics[0], "right": metrics[1]},
            "interval_motion": {
                "left": {
                    "path_length_m": cumulative_paths[0][end] - cumulative_paths[0][start],
                    "net_displacement_mm": metrics[0]["eef_translation_mm"],
                },
                "right": {
                    "path_length_m": cumulative_paths[1][end] - cumulative_paths[1][start],
                    "net_displacement_mm": metrics[1]["eef_translation_mm"],
                },
            },
            "visual_object_state_checked": True,
            "visual_check": {
                "method": "grayscale_blurred_mean_absolute_difference",
                "third_person_roi_xyxy": list(roi),
                "mean_absolute_difference": selected["visual_mad"],
                "threshold": args.drawer_recovery_max_visual_mad,
                "candidate_count": len(candidates),
                "selection_policy": "lowest continuity score among cuts at least 90% as long as the longest candidate",
            },
        }
    ]


def _tail_line(path: Path) -> str:
    with path.open("rb") as handle:
        handle.seek(0, 2)
        position = handle.tell() - 1
        buffer = b""
        while position >= 0:
            handle.seek(position)
            char = handle.read(1)
            if char == b"\n" and buffer:
                break
            if char not in (b"\r", b"\n"):
                buffer = char + buffer
            position -= 1
    return buffer.decode("utf-8")


def control_intervals(root: Path) -> list[tuple[Path, float, float]]:
    intervals = []
    for path in sorted(root.glob("dual_glove_real_*.csv")):
        try:
            with path.open(encoding="utf-8") as handle:
                next(handle)
                first = next(handle)
            start = float(first.split(",", 1)[0])
            end = float(_tail_line(path).split(",", 1)[0])
            intervals.append((path, start, end))
        except (OSError, StopIteration, ValueError):
            continue
    return intervals


def match_control(frames: list[Frame], intervals: list[tuple[Path, float, float]]) -> tuple[Path, float]:
    start = frames[0].server_time_ns / 1e9
    end = frames[-1].server_time_ns / 1e9
    candidates = []
    for path, control_start, control_end in intervals:
        overlap = max(0.0, min(end, control_end) - max(start, control_start))
        candidates.append((overlap, path))
    overlap, path = max(candidates, key=lambda item: item[0])
    return path, overlap


def compact_ranges(values: list[int]) -> list[tuple[int, int]]:
    unique = sorted(set(values))
    if not unique:
        return []
    ranges = []
    start = previous = unique[0]
    for value in unique[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append((start, previous))
        start = previous = value
    ranges.append((start, previous))
    return ranges


def encode_baseline(
    ffmpeg: Path,
    source: Path,
    output: Path,
    frames: list[Frame],
    role: str,
    fps: int,
    crf: int,
    preset: str,
    threads: int,
) -> None:
    selected_indices = [frame.camera_indices[role] for frame in frames]
    ranges = compact_ranges(selected_indices)
    unique_count = len(set(selected_indices))
    target_count = len(frames)
    expression = "+".join(
        f"between(n\\,{start}\\,{end})" if start != end else f"eq(n\\,{start})"
        for start, end in ranges
    )
    if not expression:
        raise RuntimeError(f"no frames selected for {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
        "-vf", (
            f"select='{expression}',"
            f"setpts=N*{target_count}/({unique_count}*{fps}*TB),"
            f"fps={fps},tpad=stop_mode=clone:stop_duration=1,"
            f"trim=end_frame={target_count},setpts=N/({fps}*TB)"
        ),
        "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-threads", str(threads), "-movflags", "+faststart", str(output),
    ]
    subprocess.run(command, check=True)


def encode_speed(
    ffmpeg: Path,
    source: Path,
    output: Path,
    fps: int,
    crf: int,
    preset: str,
    threads: int,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
        "-vf", f"select='not(eq(mod(n\\,3)\\,2))',setpts=N/({fps}*TB)",
        "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-threads", str(threads), "-movflags", "+faststart", str(output),
    ]
    subprocess.run(command, check=True)


def write_timeline(
    path: Path,
    frames: list[Frame],
    fps: int,
    variant: str,
    continuity: list[dict] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for output_index, frame in enumerate(frames):
            record = {
                "output_frame_index": output_index,
                "output_time_s": output_index / fps,
                "variant": variant,
                "segment_id": frame.segment_id,
                "source_sample_index": frame.source_sample_index,
                "source_sample_time_ns": frame.sample_time_ns,
                "server_time_ns": frame.server_time_ns,
                "source_video_frame_indices": frame.camera_indices,
                "robot_valid": frame.robot_valid,
                "active": {"left": frame.active[0], "right": frame.active[1]},
                "paused": {"left": frame.paused[0], "right": frame.paused[1]},
                "control_mode": {"left": frame.modes[0], "right": frame.modes[1]},
                "finger_zeroing": frame.finger_zeroing,
                "zeroing_hands": list(frame.zeroing_hands),
                "rebind_sequence": frame.rebind_sequence,
            }
            if continuity is not None:
                record.update(continuity[output_index])
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_continuity_annotations(
    output_frames: list[Frame],
    baseline_frames: list[Frame],
    source_frames: list[Frame],
    args: argparse.Namespace,
) -> tuple[list[dict], list[dict]]:
    """Describe cleaning splices and assign hard-boundary continuity IDs.

    A frame skipped only by the 1.5x cadence is still present in
    ``baseline_frames`` and is therefore not a cleaning splice.  This keeps
    speed resampling separate from semantic deletion.
    """
    baseline_sources = {frame.source_sample_index for frame in baseline_frames}
    source_by_index = {frame.source_sample_index: frame for frame in source_frames}
    annotations: list[dict] = []
    boundaries: list[dict] = []
    continuity_id = 0
    for output_index, frame in enumerate(output_frames):
        annotation = {
            "continuity_id": continuity_id,
            "splice_before": False,
            "discontinuity_before": False,
        }
        if output_index:
            before = output_frames[output_index - 1]
            low = before.source_sample_index + 1
            high = frame.source_sample_index
            omitted = [index for index in range(low, high) if index not in baseline_sources]
            is_splice = high <= low - 1 or bool(omitted)
            if is_splice:
                metrics = _low_progress_metrics(before, frame)
                large = metrics is None or any(
                    metric["eef_translation_mm"] > args.discontinuity_max_eef_mm
                    or metric["eef_rotation_deg"] > args.discontinuity_max_eef_deg
                    or metric["arm_joint_max_deg"] > args.discontinuity_max_arm_joint_deg
                    or metric["hand_joint_max_deg"] > args.discontinuity_max_hand_joint_deg
                    for metric in metrics
                )
                marked = args.discontinuity_policy == "all" or (
                    args.discontinuity_policy == "large" and large
                )
                reasons = sorted(
                    {
                        reason
                        for index in omitted
                        for reason in source_by_index.get(index, before).reasons
                    }
                )
                boundary = {
                    "output_frame_index": output_index,
                    "before_source_sample_index": before.source_sample_index,
                    "after_source_sample_index": frame.source_sample_index,
                    "omitted_source_frames": len(omitted),
                    "reasons": reasons,
                    "endpoint_metrics": (
                        {"left": metrics[0], "right": metrics[1]} if metrics is not None else None
                    ),
                    "exceeds_large_jump_threshold": large,
                    "marked_discontinuity": marked,
                }
                boundaries.append(boundary)
                annotation.update(
                    {
                        "splice_before": True,
                        "splice_omitted_source_frames": len(omitted),
                        "splice_reasons": reasons,
                        "discontinuity_before": marked,
                    }
                )
                if marked:
                    continuity_id += 1
                    annotation["continuity_id"] = continuity_id
        annotations.append(annotation)
    return annotations, boundaries


def enumerate_training_windows(
    annotations: list[dict], action_frames: int, stride: int, visual_history_frames: int
) -> tuple[list[dict], dict]:
    """Return fixed windows whose actions and causal images stay continuous."""
    if action_frames <= 0 or stride <= 0 or visual_history_frames < 0:
        raise ValueError("training window sizes must be positive (visual history may be zero)")
    continuity_ids = [int(row["continuity_id"]) for row in annotations]
    windows: list[dict] = []
    invalid_action = 0
    invalid_visual_only = 0
    total = 0
    for start in range(0, len(annotations) - action_frames + 1, stride):
        total += 1
        end = start + action_frames - 1
        if continuity_ids[start] != continuity_ids[end]:
            invalid_action += 1
            continue
        previous_visual = max(0, start - visual_history_frames)
        if continuity_ids[previous_visual] != continuity_ids[start]:
            invalid_visual_only += 1
            continue
        windows.append(
            {
                "window_index": len(windows),
                "action_start_frame": start,
                "action_end_frame_inclusive": end,
                "visual_frame_indices": [previous_visual, start],
                "continuity_id": continuity_ids[start],
            }
        )
    return windows, {
        "total_candidate_windows": total,
        "valid_windows": len(windows),
        "invalid_action_crossing": invalid_action,
        "invalid_visual_history_crossing": invalid_visual_only,
        "action_frames": action_frames,
        "stride": stride,
        "visual_history_frames": visual_history_frames,
    }


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def probe_video(ffprobe: Path, path: Path) -> dict:
    command = [
        str(ffprobe), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration",
        "-of", "json", str(path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)["streams"][0]


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def process_episode(args: argparse.Namespace, episode: Path, intervals: list[tuple[Path, float, float]]) -> dict:
    selected_variants = set(args.variants)
    baseline_dir = args.output_root / "baseline" / episode.name
    speed_dir = args.output_root / "speed_1p5x" / episode.name
    baseline_done = baseline_dir / "_COMPLETE.json"
    speed_done = speed_dir / "_COMPLETE.json"
    selected_done = []
    if "baseline" in selected_variants:
        selected_done.append(baseline_done)
    if "speed_1p5x" in selected_variants:
        selected_done.append(speed_done)
    if selected_done and all(path.exists() for path in selected_done) and not args.force:
        return json.loads(selected_done[0].read_text(encoding="utf-8"))

    rows, repaired = load_sync_rows(episode)
    frames = make_frames(rows)
    if not frames:
        raise RuntimeError(f"no synchronized frames: {episode}")
    apply_rebind_guard(frames, args.fps, args.rebind_guard_seconds)
    apply_long_static_filter(
        frames, args.fps, args.static_min_seconds, args.static_edge_seconds,
        args.arm_static_rad_s, args.hand_static_deg_s,
    )
    segments = assign_segments(frames, args.fps, args.min_segment_seconds)
    low_progress_audit: list[dict] = []
    if args.prune_low_progress:
        low_progress_audit.extend(apply_transition_hold_pruning(segments, args, args.fps))
        segments = assign_segments(frames, args.fps, args.min_segment_seconds)
        low_progress_audit.extend(apply_low_progress_pruning(segments, args, args.fps))
        low_progress_audit.sort(key=lambda item: item["before_source_sample_index"])
        segments = assign_segments(frames, args.fps, args.min_segment_seconds)
    if args.prune_task3_drawer_recovery:
        low_progress_audit.extend(
            apply_task3_drawer_recovery_pruning(segments, args, episode)
        )
        low_progress_audit.sort(key=lambda item: item["before_source_sample_index"])
        segments = assign_segments(frames, args.fps, args.min_segment_seconds)
    baseline_frames = [frame for segment in segments for frame in segment]
    if not baseline_frames:
        raise RuntimeError(f"cleaning removed every frame: {episode}")
    speed_frames = [frame for index, frame in enumerate(baseline_frames) if index % 3 != 2]
    variant_frames = {"baseline": baseline_frames, "speed_1p5x": speed_frames}
    continuity_by_variant: dict[str, list[dict]] = {}
    boundaries_by_variant: dict[str, list[dict]] = {}
    training_windows_by_variant: dict[str, list[dict]] = {}
    training_stats_by_variant: dict[str, dict] = {}
    for variant in selected_variants:
        continuity, boundaries = build_continuity_annotations(
            variant_frames[variant], baseline_frames, frames, args
        )
        windows, stats = enumerate_training_windows(
            continuity,
            args.training_action_frames,
            args.training_window_stride,
            args.training_visual_history_frames,
        )
        continuity_by_variant[variant] = continuity
        boundaries_by_variant[variant] = boundaries
        training_windows_by_variant[variant] = windows
        training_stats_by_variant[variant] = stats

    control_path, control_overlap = match_control(frames, intervals)
    removal_counts = Counter(reason for frame in frames for reason in frame.reasons)
    shared = {
        "source_episode": str(episode),
        "source_sync_repaired_in_memory": repaired,
        "matched_control_csv": str(control_path),
        "control_overlap_seconds": control_overlap,
        "source_frames": len(frames),
        "baseline_frames": len(baseline_frames),
        "speed_1p5x_frames": len(speed_frames),
        "source_duration_seconds": len(frames) / args.fps,
        "baseline_duration_seconds": len(baseline_frames) / args.fps,
        "speed_1p5x_duration_seconds": len(speed_frames) / args.fps,
        "segments": len(segments),
        "low_progress_cuts": len(low_progress_audit),
        "low_progress_removed_frames": sum(item["removed_frames"] for item in low_progress_audit),
        "removal_reason_frame_counts": dict(sorted(removal_counts.items())),
        "rules": {
            "fps": args.fps,
            "static_min_seconds": args.static_min_seconds,
            "static_edge_seconds": args.static_edge_seconds,
            "arm_static_rad_s": args.arm_static_rad_s,
            "hand_static_deg_s": args.hand_static_deg_s,
            "rebind_guard_seconds": args.rebind_guard_seconds,
            "min_segment_seconds": args.min_segment_seconds,
            "finger_zeroing_policy": "preserve frames; split segments at event transitions",
            "short_fragment_policy": "preserve all otherwise-valid frames",
            "prune_low_progress": args.prune_low_progress,
            "low_progress_min_seconds": args.low_progress_min_seconds,
            "low_progress_max_eef_mm": args.low_progress_max_eef_mm,
            "low_progress_max_eef_deg": args.low_progress_max_eef_deg,
            "low_progress_max_arm_joint_deg": args.low_progress_max_arm_joint_deg,
            "low_progress_max_hand_joint_deg": args.low_progress_max_hand_joint_deg,
            "low_progress_max_cuts_per_segment": args.low_progress_max_cuts_per_segment,
            "transition_hold_min_seconds": args.transition_hold_min_seconds,
            "transition_hold_max_eef_mm": args.transition_hold_max_eef_mm,
            "transition_hold_max_eef_deg": args.transition_hold_max_eef_deg,
            "transition_hold_max_arm_joint_deg": args.transition_hold_max_arm_joint_deg,
            "transition_hold_max_hand_joint_deg": args.transition_hold_max_hand_joint_deg,
            "prune_task3_drawer_recovery": args.prune_task3_drawer_recovery,
            "drawer_recovery_min_seconds": args.drawer_recovery_min_seconds,
            "drawer_recovery_max_seconds": args.drawer_recovery_max_seconds,
            "drawer_recovery_sample_stride": args.drawer_recovery_sample_stride,
            "drawer_recovery_max_visual_mad": args.drawer_recovery_max_visual_mad,
            "drawer_recovery_roi": args.drawer_recovery_roi,
            "low_progress_visual_policy": (
                "task3 drawer recovery uses a fixed-ROI visual heuristic; all other "
                "low-progress candidates use robot state only"
            ),
            "speed_rule": "keep baseline frames whose zero-based index modulo 3 is 0 or 1",
            "discontinuity_policy": args.discontinuity_policy,
            "discontinuity_thresholds": {
                "eef_translation_mm": args.discontinuity_max_eef_mm,
                "eef_rotation_deg": args.discontinuity_max_eef_deg,
                "arm_joint_max_deg": args.discontinuity_max_arm_joint_deg,
                "hand_joint_max_deg": args.discontinuity_max_hand_joint_deg,
            },
            "training_window": {
                "action_frames": args.training_action_frames,
                "stride": args.training_window_stride,
                "visual_history_frames": args.training_visual_history_frames,
                "policy": "reject if either action frames or causal visual history cross continuity_id",
            },
        },
        "training_windows": training_stats_by_variant,
        "raw_data_modified": False,
    }
    if "baseline" in selected_variants:
        write_timeline(
            baseline_dir / "timeline.jsonl", baseline_frames, args.fps, "baseline",
            continuity_by_variant["baseline"],
        )
        write_jsonl(
            baseline_dir / "training_windows.jsonl", training_windows_by_variant["baseline"]
        )
        _write_json(
            baseline_dir / "continuity_boundaries.json",
            {"boundaries": boundaries_by_variant["baseline"], **training_stats_by_variant["baseline"]},
        )
        _write_json(baseline_dir / "manifest.json", {**shared, "variant": "baseline"})
    if "speed_1p5x" in selected_variants:
        write_timeline(
            speed_dir / "timeline.jsonl", speed_frames, args.fps, "speed_1p5x",
            continuity_by_variant["speed_1p5x"],
        )
        write_jsonl(
            speed_dir / "training_windows.jsonl", training_windows_by_variant["speed_1p5x"]
        )
        _write_json(
            speed_dir / "continuity_boundaries.json",
            {"boundaries": boundaries_by_variant["speed_1p5x"], **training_stats_by_variant["speed_1p5x"]},
        )
        _write_json(speed_dir / "manifest.json", {**shared, "variant": "speed_1p5x"})
    if args.prune_low_progress or args.prune_task3_drawer_recovery:
        audit = {
            "enabled": True,
            "source_episode": str(episode),
            "cuts": low_progress_audit,
            "warning": (
                "Task-3 drawer recovery cuts include a fixed-ROI visual similarity "
                "check, but it is still a heuristic; visually review every proposed splice."
            ),
        }
        if "baseline" in selected_variants:
            _write_json(baseline_dir / "low_progress_audit.json", audit)
        if "speed_1p5x" in selected_variants:
            _write_json(speed_dir / "low_progress_audit.json", audit)

    video_probe: dict[str, dict[str, dict]] = {variant: {} for variant in selected_variants}
    if not args.timeline_only:
        temporary_baseline = None
        try:
            if "speed_1p5x" in selected_variants and "baseline" not in selected_variants:
                temporary_baseline = tempfile.TemporaryDirectory(
                    prefix=".speed_source_", dir=args.output_root
                )
            for role in ROLES:
                source = episode / role / "camera.mp4"
                baseline_video = (
                    baseline_dir / f"{role}.mp4"
                    if "baseline" in selected_variants
                    else Path(temporary_baseline.name) / f"{role}.mp4"
                )
                encode_baseline(
                    args.ffmpeg, source, baseline_video, baseline_frames, role, args.fps,
                    args.crf, args.preset, args.threads,
                )
                if "baseline" in selected_variants:
                    video_probe["baseline"][role] = probe_video(args.ffprobe, baseline_video)
                if "speed_1p5x" in selected_variants:
                    speed_video = speed_dir / f"{role}.mp4"
                    encode_speed(
                        args.ffmpeg, baseline_video, speed_video, args.fps,
                        args.crf, args.preset, args.threads,
                    )
                    video_probe["speed_1p5x"][role] = probe_video(args.ffprobe, speed_video)
        finally:
            if temporary_baseline is not None:
                temporary_baseline.cleanup()

    complete = {**shared, "selected_variants": sorted(selected_variants), "video_probe": video_probe}
    if "baseline" in selected_variants:
        _write_json(baseline_done, complete)
    if "speed_1p5x" in selected_variants:
        _write_json(speed_done, complete)
    return complete


def main() -> int:
    args = parse_args()
    for executable in (args.ffmpeg, args.ffprobe):
        if not args.timeline_only and not executable.is_file():
            raise SystemExit(f"missing executable: {executable}")
    episodes = sorted(
        path for path in args.input_root.iterdir()
        if path.is_dir() and TASK_RE.match(path.name)
    )
    if args.episode_regex:
        pattern = re.compile(args.episode_regex)
        episodes = [path for path in episodes if pattern.search(path.name)]
    if args.limit is not None:
        episodes = episodes[: args.limit]
    if not episodes:
        raise SystemExit("no episodes selected")

    args.output_root.mkdir(parents=True, exist_ok=True)
    intervals = control_intervals(args.control_root)
    if not intervals:
        raise SystemExit(f"no control intervals under {args.control_root}")
    _write_json(
        args.output_root / "RUN_CONFIG.json",
        {**vars(args), "input_root": str(args.input_root), "control_root": str(args.control_root),
         "output_root": str(args.output_root), "ffmpeg": str(args.ffmpeg), "ffprobe": str(args.ffprobe),
         "selected_episodes": len(episodes), "control_candidates": len(intervals)},
    )

    results = []
    failures = []
    for index, episode in enumerate(episodes, 1):
        print(f"[{index}/{len(episodes)}] {episode.name}", flush=True)
        try:
            results.append(process_episode(args, episode, intervals))
        except Exception as exc:  # keep batch progress and report exact episode
            failures.append({"episode": episode.name, "error": repr(exc)})
            print(f"ERROR {episode.name}: {exc}", file=sys.stderr, flush=True)
    summary = {
        "selected_variants": list(args.variants),
        "episodes_selected": len(episodes),
        "episodes_complete": len(results),
        "episodes_failed": len(failures),
        "failures": failures,
        "source_frames": sum(result["source_frames"] for result in results),
        "baseline_frames": sum(result["baseline_frames"] for result in results),
        "speed_1p5x_frames": sum(result["speed_1p5x_frames"] for result in results),
        "source_duration_hours": sum(result["source_duration_seconds"] for result in results) / 3600,
        "baseline_duration_hours": sum(result["baseline_duration_seconds"] for result in results) / 3600,
        "speed_1p5x_duration_hours": sum(result["speed_1p5x_duration_seconds"] for result in results) / 3600,
        "low_progress_cuts": sum(result["low_progress_cuts"] for result in results),
        "low_progress_removed_frames": sum(result["low_progress_removed_frames"] for result in results),
        "training_windows": {
            variant: {
                key: sum(result["training_windows"][variant][key] for result in results)
                for key in (
                    "total_candidate_windows", "valid_windows", "invalid_action_crossing",
                    "invalid_visual_history_crossing",
                )
            }
            for variant in args.variants
        },
        "raw_data_modified": False,
    }
    _write_json(args.output_root / "SUMMARY.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
