import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_egoverse_semantic_segments import select_segments
from scripts.precompute_vjepa_video_features import discover_video_records


def test_select_segments_drops_over_20_seconds_without_subdivision():
    selected, stats = select_segments(
        [
            {"text": "short step", "start_idx": 30, "end_idx": 630},
            {"text": "long step", "start_idx": 630, "end_idx": 1261},
        ],
        total_frames=1500,
        fps=30.0,
        max_seconds=20.0,
        fallback_text="task",
    )

    assert [(item.start_frame, item.end_frame) for item in selected] == [(30, 630)]
    assert stats["kept_annotated"] == 1
    assert stats["dropped_over_limit"] == 1


def test_select_segments_uses_short_whole_video_only_when_annotations_missing():
    short, short_stats = select_segments(
        [],
        total_frames=599,
        fps=30.0,
        max_seconds=20.0,
        fallback_text="fallback",
    )
    long, long_stats = select_segments(
        [],
        total_frames=601,
        fps=30.0,
        max_seconds=20.0,
        fallback_text="fallback",
    )

    assert len(short) == 1
    assert short[0].annotation_fallback is True
    assert short_stats["kept_fallback"] == 1
    assert long == []
    assert long_stats["dropped_missing_annotation_over_limit"] == 1


def test_discovery_keeps_multiple_virtual_segments_from_same_video(tmp_path):
    source_video = tmp_path / "source.mp4"
    source_video.write_bytes(b"video")
    root = tmp_path / "virtual"
    root.mkdir()
    manifest = root / "semantic_segments_manifest.jsonl"
    rows = [
        {
            "segment_id": "source__s000",
            "source_id": "source",
            "task_id": "task",
            "episode_index": 0,
            "video_file": str(source_video),
            "start_frame": 0,
            "end_frame": 300,
            "num_frames": 300,
            "segment_text": "first",
        },
        {
            "segment_id": "source__s001",
            "source_id": "source",
            "task_id": "task",
            "episode_index": 1,
            "video_file": str(source_video),
            "start_frame": 300,
            "end_frame": 600,
            "num_frames": 300,
            "segment_text": "second",
        },
    ]
    manifest.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    records = discover_video_records(
        {"name": "semantic", "root": str(root), "manifest": manifest.name}
    )

    assert len(records) == 2
    assert [record.segment_id for record in records] == [
        "source__s000",
        "source__s001",
    ]
    assert records[1].start_frame == 300
    assert records[1].end_frame == 600
