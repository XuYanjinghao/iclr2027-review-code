from pathlib import Path

from concurrent.futures import ThreadPoolExecutor

from scripts.convert_egoverse_hybrid_videos import (
    VideoJob,
    _bounded_results,
    _jobs,
    _resize_crop,
    _safe_task_ids,
    _video_filter_graph,
)


def _row(source_id: str, task: str, frames: int = 30) -> dict[str, str]:
    return {
        "episode_hash": source_id,
        "task": task,
        "num_frames": str(frames),
    }


def test_resize_crop_matches_short_side_center_crop() -> None:
    assert _resize_crop(640, 480, 384) == {
        "resized_width": 512,
        "resized_height": 384,
        "crop_left": 64,
        "crop_top": 0,
    }
    assert _resize_crop(640, 360, 384) == {
        "resized_width": 683,
        "resized_height": 384,
        "crop_left": 149,
        "crop_top": 0,
    }


def test_video_filter_retimestamps_every_frame_without_fps_resampling() -> None:
    assert _video_filter_graph(640, 360, 384, 30.0) == (
        "scale=683:384:flags=lanczos,crop=384:384:149:0,"
        "setpts=N/(30*TB),fps=30"
    )


def test_safe_task_ids_do_not_merge_slug_collisions() -> None:
    task_ids = _safe_task_ids(["pick/place", "pick place", "plain_task"])
    assert task_ids["plain_task"] == "plain_task"
    assert task_ids["pick/place"].startswith("pick_place__")
    assert task_ids["pick place"].startswith("pick_place__")
    assert task_ids["pick/place"] != task_ids["pick place"]


def test_jobs_keep_full_manifest_episode_indices(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "output"
    rows = [
        _row("source-a", "same task"),
        _row("source-b", "same task"),
        _row("source-c", "same task"),
    ]
    for source_id in ("source-a", "source-c"):
        episode_root = input_root / source_id
        episode_root.mkdir(parents=True)
        (episode_root / "video.mp4").touch()

    jobs, missing = _jobs(
        rows,
        {"source-a", "source-c"},
        input_root,
        output_root,
    )

    assert missing == 0
    assert [job.source_id for job in jobs] == ["source-a", "source-c"]
    assert [job.episode_index for job in jobs] == [0, 2]
    assert jobs[1].relative_video == Path(
        "same_task/videos/chunk-000/observation.images.first_person/file-000002.mp4"
    )
    assert jobs[1].destination == output_root / jobs[1].relative_video


def test_bounded_results_reports_one_failure_and_continues(tmp_path: Path) -> None:
    def job(source_id: str) -> VideoJob:
        return VideoJob(
            source_id=source_id,
            source_task="task",
            task_id="task",
            episode_index=0,
            manifest_num_frames=1,
            source_video=tmp_path / source_id / "video.mp4",
            source_zarr=tmp_path / source_id / "zarr",
            relative_video=Path("task/video.mp4"),
            destination=tmp_path / "output" / source_id / "video.mp4",
        )

    jobs = [job("good-a"), job("bad"), job("good-b")]

    def worker(item: VideoJob) -> dict[str, str]:
        if item.source_id == "bad":
            raise ValueError("broken source")
        return {"source_id": item.source_id}

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            _bounded_results(executor, iter(jobs), worker, max_pending=2)
        )

    by_source = {item.source_id: (record, error) for item, record, error in results}
    assert by_source["good-a"] == ({"source_id": "good-a"}, None)
    assert by_source["good-b"] == ({"source_id": "good-b"}, None)
    assert by_source["bad"][0] is None
    assert isinstance(by_source["bad"][1], ValueError)
