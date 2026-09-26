from __future__ import annotations

import json
from pathlib import Path

from scripts.v3_pipeline_marker import STAGE_CODE, _fingerprint


def _write_config(path: Path, dataset_root: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "data:",
                "  dataset_paths:",
                "    - name: tiny",
                f"      path: {dataset_root}",
                "      statistics_path: stats.json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_cache_marker_tracks_temporal_sampling_implementation() -> None:
    assert "dataset/temporal_sampling.py" in STAGE_CODE["cache"]


def test_pipeline_marker_changes_when_task_index_changes(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    task = dataset_root / "task_demo"
    (task / "meta").mkdir(parents=True)
    (task / "meta" / "info.json").write_text("{}", encoding="utf-8")
    cache = task / "episode_index_cache.json"
    cache.write_text('{"episodes":[]}', encoding="utf-8")
    (dataset_root / "dataset_meta.json").write_text(
        json.dumps({"task_list": [{"task_id": "task_demo"}]}), encoding="utf-8"
    )
    config = tmp_path / "config.yaml"
    _write_config(config, dataset_root)

    before, _ = _fingerprint("smoke", config, None)
    cache.write_text('{"episodes":[{"episode_index":1}]}', encoding="utf-8")
    after, _ = _fingerprint("smoke", config, None)
    assert after != before


def test_dry_run_marker_ignores_dataset_metadata_only_changes(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    dataset_root.mkdir()
    config = tmp_path / "config.yaml"
    _write_config(config, dataset_root)

    before, _ = _fingerprint("dry-run", config, None)
    (dataset_root / "dataset_meta.json").write_text("{}", encoding="utf-8")
    after, _ = _fingerprint("dry-run", config, None)
    assert after == before
