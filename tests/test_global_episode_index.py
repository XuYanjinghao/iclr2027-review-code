from __future__ import annotations

import json
from pathlib import Path

from dataset.global_episode_index import (
    INDEX_DIRNAME,
    MMapEpisodeSequence,
    load_or_build_global_episode_index,
)


def _write_task(root: Path, task_id: str, episodes: list[dict]) -> None:
    task = root / task_id
    (task / "meta").mkdir(parents=True, exist_ok=True)
    (task / "data").mkdir(exist_ok=True)
    (task / "meta" / "info.json").write_text(
        json.dumps({"num_episodes": len(episodes), "fps": 30}), encoding="utf-8"
    )
    (task / "episode_index_cache.json").write_text(
        json.dumps({"version": "1.6-virtual-video", "episodes": episodes}),
        encoding="utf-8",
    )


def test_global_episode_index_roundtrip_and_split_views(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    shared_parquet = str(root / "task_a" / "data" / "chunk.parquet")
    _write_task(
        root,
        "task_a",
        [
            {
                "episode_index": 1,
                "num_frames": 30,
                "parquet_file": shared_parquet,
                "video_file": "video.mp4",
                "video_start_frame": 12,
                "video_end_frame": 42,
                "episode_metadata": {"split": "train"},
            },
            {
                "episode_index": 2,
                "num_frames": 60,
                "parquet_file": shared_parquet,
                "episode_metadata": {"split": "val"},
            },
        ],
    )
    _write_task(
        root,
        "task_b",
        [{"episode_index": 9, "num_frames": 45, "parquet_file": "other.parquet"}],
    )

    owner = load_or_build_global_episode_index(root, ["task_a", "task_b"])
    task_a = owner.task("task_a")
    assert isinstance(task_a, MMapEpisodeSequence)
    assert len(task_a) == 2
    assert task_a[0]["video_start_frame"] == 12
    assert task_a[0]["episode_metadata"]["split"] == "train"
    assert task_a[1]["parquet_file"] == shared_parquet
    assert task_a.select_split("train").episode_index_array.tolist() == [1]
    assert task_a.select_split("val").episode_index_array.tolist() == [2]
    assert (root / INDEX_DIRNAME).is_dir()


def test_global_episode_index_rebuilds_after_source_signature_change(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    first = [{"episode_index": 1, "num_frames": 30, "parquet_file": "one.parquet"}]
    _write_task(root, "task_a", first)
    owner = load_or_build_global_episode_index(root, ["task_a"])
    old_signature = owner.manifest["source_signature"]

    first.append({"episode_index": 2, "num_frames": 31, "parquet_file": "two.parquet"})
    _write_task(root, "task_a", first)
    rebuilt = load_or_build_global_episode_index(root, ["task_a"])
    assert rebuilt.manifest["source_signature"] != old_signature
    assert rebuilt.task("task_a").episode_index_array.tolist() == [1, 2]


def test_global_episode_index_relocates_absolute_paths_from_another_host(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    stale = "/old/host/dataset/task_a/data/chunk.parquet"
    _write_task(
        root,
        "task_a",
        [{"episode_index": 1, "num_frames": 30, "parquet_file": stale, "task_id": "task_a"}],
    )
    owner = load_or_build_global_episode_index(root, ["task_a"])
    assert owner.task("task_a")[0]["parquet_file"] == str(
        root.resolve() / "task_a" / "data" / "chunk.parquet"
    )
