import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.precompute_vjepa_video_features import (
    discover_video_records,
    sample_frame_indices,
)


def test_sample_frame_indices_matches_bounded_training_sampler():
    indices = sample_frame_indices(
        num_frames=300,
        source_fps=30.0,
        target_fps=2.0,
        max_video_frames=64,
    )
    assert indices.tolist() == list(range(0, 300, 15))


def test_sample_frame_indices_uniformly_caps_long_video():
    indices = sample_frame_indices(
        num_frames=3000,
        source_fps=30.0,
        target_fps=2.0,
        max_video_frames=64,
    )
    assert len(indices) == 64
    assert indices[0] == 0
    assert indices[-1] == 2999
    assert np.all(np.diff(indices) > 0)


def test_sample_frame_indices_can_keep_full_duration():
    indices = sample_frame_indices(
        num_frames=300,
        source_fps=30.0,
        target_fps=4.0,
        max_video_frames=None,
    )
    assert len(indices) == 40
    assert indices[0] == 0
    assert indices[-1] < 300


def test_discover_video_records_deduplicates_manifest(tmp_path):
    root = tmp_path / "converted"
    video = (
        root
        / "task_a"
        / "videos"
        / "chunk-000"
        / "observation.images.first_person"
        / "file-000003.mp4"
    )
    video.parent.mkdir(parents=True)
    video.write_bytes(b"video")
    manifest = root / "video_only_conversion_manifest.jsonl"
    records = [
        {
            "status": "converted",
            "source_id": "old",
            "task_id": "task_a",
            "episode_index": 3,
            "num_frames": 10,
            "video_file": str(video.relative_to(root)),
        },
        {
            "status": "skipped",
            "source_id": "latest",
            "task_id": "task_a",
            "episode_index": 3,
            "num_frames": 12,
            "video_file": str(video.relative_to(root)),
        },
    ]
    manifest.write_text(
        "".join(json.dumps(item) + "\n" for item in records),
        encoding="utf-8",
    )

    discovered = discover_video_records(
        {"name": "demo", "root": str(root), "manifest": manifest.name}
    )

    assert len(discovered) == 1
    assert discovered[0].source_id == "latest"
    assert discovered[0].declared_frames == 12
