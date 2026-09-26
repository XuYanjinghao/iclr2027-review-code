import json
from pathlib import Path

from scripts.convert_egoverse_hybrid_actions import (
    _converter_kwargs,
    _task_complete,
    build_tasks,
)


def _row(source_id: str, task: str, frames: int = 30) -> dict[str, str]:
    return {"episode_hash": source_id, "task": task, "num_frames": str(frames)}


def test_build_tasks_keeps_full_manifest_indices(tmp_path: Path) -> None:
    rows = [_row("a", "same task"), _row("b", "same task"), _row("c", "same task")]
    for source_id in ("a", "c"):
        root = tmp_path / source_id
        (root / "zarr").mkdir(parents=True)
        (root / "zarr" / "zarr.json").touch()
        (root / "video.mp4").touch()

    tasks = build_tasks(rows, {"a", "c"}, tmp_path)
    episodes = tasks["same_task"]
    assert [item["source_id"] for item in episodes] == ["a", "c"]
    assert [item["_output_episode_index"] for item in episodes] == [0, 2]


def test_task_complete_checks_exact_source_ids(tmp_path: Path) -> None:
    task = tmp_path / "task"
    meta = task / "meta"
    meta.mkdir(parents=True)
    (meta / "_SUCCESS.json").write_text(json.dumps({
        "expected_episodes": 2,
        "data_schema": "d324_state_action_camera_v4",
        "representation": "canonical_hand_d324_v1",
    }))
    (meta / "episodes.jsonl").write_text(
        json.dumps({"source_id": "a"}) + "\n" + json.dumps({"source_id": "b"}) + "\n"
    )
    assert _task_complete(task, [{"source_id": "a"}, {"source_id": "b"}])
    assert not _task_complete(task, [{"source_id": "a"}, {"source_id": "c"}])


def test_hybrid_action_conversion_preserves_then_replaces_legacy_actions(tmp_path: Path) -> None:
    assert _converter_kwargs(tmp_path / "input", tmp_path / "output")[
        "archive_legacy_actions"
    ] is True
