from __future__ import annotations

import json
from types import SimpleNamespace

from scripts.clean_real_robot_dataset import (
    Frame,
    _choose_drawer_recovery_candidate,
    apply_low_progress_pruning,
    apply_transition_hold_pruning,
    assign_segments,
    build_continuity_annotations,
    enumerate_training_windows,
    make_frames,
    write_timeline,
)


def _row(sample_index: int, *, finger_zeroing: bool) -> dict:
    return {
        "sample_index": sample_index,
        "sample_time_ns": sample_index * 33_333_333,
        "robot_valid": True,
        "camera_frames": {
            role: {"video_frame_index": sample_index}
            for role in ("third_person", "right_hand_left_iiwa", "left_hand_right_iiwa")
        },
        "robot_state": {
            "server_recv_time_ns": sample_index * 33_333_333,
            "teleop": {
                "manual_hold": False,
                "finger_zeroing": finger_zeroing,
                "zeroing_hands": ["left"] if finger_zeroing else [],
                "hands": {
                    "left": {"active": True, "paused": False, "control_mode": "finger"},
                    "right": {"active": True, "paused": False, "control_mode": "arm"},
                },
                "rebind": {"sequence": 1},
            },
            "robots": {
                side: {
                    "iiwa": {"joint_velocity_rad_s": [0.0] * 7},
                    "dexhand": {"joint_position_deg": [float(sample_index)] * 12},
                }
                for side in ("left", "right")
            },
        },
    }


def test_finger_zeroing_motion_and_short_fragments_are_preserved(tmp_path) -> None:
    frames = make_frames(
        [
            _row(0, finger_zeroing=False),
            _row(1, finger_zeroing=True),
            _row(2, finger_zeroing=True),
            _row(3, finger_zeroing=False),
        ]
    )

    assert all("finger_zeroing" not in frame.reasons for frame in frames)

    segments = assign_segments(frames, fps=30, min_seconds=0.5)

    assert [[frame.source_sample_index for frame in segment] for segment in segments] == [
        [0],
        [1, 2],
        [3],
    ]
    assert all("short_fragment" not in frame.reasons for frame in frames)

    timeline = tmp_path / "timeline.jsonl"
    write_timeline(timeline, frames, fps=30, variant="baseline")
    rows = [json.loads(line) for line in timeline.read_text(encoding="utf-8").splitlines()]
    assert [row["finger_zeroing"] for row in rows] == [False, True, True, False]
    assert rows[1]["zeroing_hands"] == ["left"]


def _frame(
    index: int,
    left_x: float,
    right_x: float = 0.0,
    *,
    modes: tuple[str, str] = ("arm", "arm"),
    rebind_sequence: int = 1,
) -> Frame:
    return Frame(
        source_sample_index=index,
        sample_time_ns=index * 33_333_333,
        server_time_ns=index * 33_333_333,
        camera_indices={
            "third_person": index,
            "right_hand_left_iiwa": index,
            "left_hand_right_iiwa": index,
        },
        robot_valid=True,
        active=(True, True),
        paused=(False, False),
        modes=modes,
        manual_hold=False,
        finger_zeroing=False,
        zeroing_hands=(),
        rebind_sequence=rebind_sequence,
        arm_max_speed=0.1,
        arm_positions=(0.0,) * 14,
        eef_positions=((left_x, 0.0, 0.0), (right_x, 0.0, 0.0)),
        eef_quaternions=((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)),
        hand_positions=(0.0,) * 24,
        reasons=set(),
        segment_id=0,
    )


def _pruning_args() -> SimpleNamespace:
    return SimpleNamespace(
        low_progress_min_seconds=3.0,
        low_progress_max_eef_mm=15.0,
        low_progress_max_eef_deg=5.0,
        low_progress_max_arm_joint_deg=7.0,
        low_progress_max_hand_joint_deg=5.0,
        low_progress_max_cuts_per_segment=1,
        transition_hold_min_seconds=1.0,
        transition_hold_max_eef_mm=3.0,
        transition_hold_max_eef_deg=1.0,
        transition_hold_max_arm_joint_deg=1.5,
        transition_hold_max_hand_joint_deg=2.0,
    )


def test_low_progress_pruning_requires_both_arms_to_return() -> None:
    returning = [
        _frame(index, left_x=0.1 * (1.0 - abs(index - 60) / 60.0))
        for index in range(121)
    ]
    audits = apply_low_progress_pruning([returning], _pruning_args(), fps=30)

    assert len(audits) == 1
    assert audits[0]["before_source_sample_index"] == 0
    assert audits[0]["after_source_sample_index"] == 120
    assert all("low_progress_return" in frame.reasons for frame in returning[1:120])

    right_does_not_return = [
        _frame(
            index,
            left_x=0.1 * (1.0 - abs(index - 60) / 60.0),
            right_x=0.1 * index / 120.0,
        )
        for index in range(121)
    ]
    audits = apply_low_progress_pruning([right_does_not_return], _pruning_args(), fps=30)

    assert audits == []
    assert all("low_progress_return" not in frame.reasons for frame in right_does_not_return)


def test_transition_hold_pruning_trims_static_tail_before_mode_change() -> None:
    before = [
        _frame(index, left_x=0.0, modes=("finger", "arm"), rebind_sequence=1)
        for index in range(61)
    ]
    after = [
        _frame(index + 61, left_x=0.0, modes=("arm", "arm"), rebind_sequence=2)
        for index in range(2)
    ]

    audits = apply_transition_hold_pruning([before, after], _pruning_args(), fps=30)

    assert len(audits) == 1
    assert audits[0]["kind"] == "mode_transition_hold"
    assert audits[0]["boundary_side"] == "before"
    assert audits[0]["removed_frames"] == 59
    assert "mode_transition_hold" not in before[0].reasons
    assert all("mode_transition_hold" in frame.reasons for frame in before[1:60])
    assert "mode_transition_hold" not in before[60].reasons


def test_drawer_candidate_balances_long_cut_and_endpoint_continuity() -> None:
    candidates = [
        {"removed_frames": 1000, "continuity_score": 8.0, "start_index": 10},
        {"removed_frames": 920, "continuity_score": 3.0, "start_index": 20},
        {"removed_frames": 890, "continuity_score": 1.0, "start_index": 30},
    ]

    selected = _choose_drawer_recovery_candidate(candidates)

    assert selected is candidates[1]


def test_large_cleaning_splice_marks_continuity_and_filters_windows() -> None:
    source = [_frame(index, left_x=0.0) for index in range(70)]
    for frame in source[20:40]:
        frame.reasons.add("deleted_test_range")
    baseline = source[:20] + source[40:]
    baseline[20].eef_positions = ((0.020, 0.0, 0.0), (0.0, 0.0, 0.0))
    args = SimpleNamespace(
        discontinuity_policy="large",
        discontinuity_max_eef_mm=15.0,
        discontinuity_max_eef_deg=5.0,
        discontinuity_max_arm_joint_deg=7.0,
        discontinuity_max_hand_joint_deg=5.0,
    )

    annotations, boundaries = build_continuity_annotations(baseline, baseline, source, args)

    assert len(boundaries) == 1
    assert boundaries[0]["marked_discontinuity"] is True
    assert annotations[20]["discontinuity_before"] is True
    assert annotations[19]["continuity_id"] == 0
    assert annotations[20]["continuity_id"] == 1

    windows, stats = enumerate_training_windows(
        annotations, action_frames=10, stride=10, visual_history_frames=8
    )
    assert stats == {
        "total_candidate_windows": 5,
        "valid_windows": 4,
        "invalid_action_crossing": 0,
        "invalid_visual_history_crossing": 1,
        "action_frames": 10,
        "stride": 10,
        "visual_history_frames": 8,
    }
    assert [row["action_start_frame"] for row in windows] == [0, 10, 30, 40]


def test_speed_cadence_skip_is_not_a_cleaning_splice() -> None:
    source = [_frame(index, left_x=0.0) for index in range(6)]
    speed = [frame for index, frame in enumerate(source) if index % 3 != 2]
    args = SimpleNamespace(
        discontinuity_policy="large",
        discontinuity_max_eef_mm=15.0,
        discontinuity_max_eef_deg=5.0,
        discontinuity_max_arm_joint_deg=7.0,
        discontinuity_max_hand_joint_deg=5.0,
    )

    annotations, boundaries = build_continuity_annotations(speed, source, source, args)

    assert boundaries == []
    assert all(not row["splice_before"] for row in annotations)
