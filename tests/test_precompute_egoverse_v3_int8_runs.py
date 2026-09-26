import json

import torch

from scripts.precompute_egoverse_v3_int8_runs import (
    VideoRecord,
    RunWriter,
    WindowCatalogDataset,
    quantize_per_token,
    sampled_window_indices,
    load_video_records,
    window_starts,
)


TEMPORAL = {
    "enabled": True,
    "mode": "video_action_target_fps",
    "video_fps": 4.0,
    "action_fps": 30.0,
    "max_video_frames": 4,
    "window_action_frames": 30,
    "window_duration_seconds": 1.0,
    "enumerate_windows": True,
    "window_stride": 30,
    "source_fps_fallback": 30.0,
}


def test_v3_window_geometry_matches_training_sampler():
    assert list(window_starts(91, window_frames=30, stride=30)) == [0, 30, 60]
    assert sampled_window_indices(
        30, window_frames=30, fps=30.0, temporal_sampling=TEMPORAL
    ).tolist() == [30, 37, 45, 52]


def test_quantization_matches_per_token_symmetric_contract():
    source = torch.tensor(
        [[[[[-127.0, -1.0, 0.0, 1.0, 127.0]]]]], dtype=torch.float16
    )
    q, scale = quantize_per_token(source)
    assert q.dtype == torch.int8
    assert scale.dtype == torch.float16
    assert q.tolist() == [[[[[-127, -1, 0, 1, 127]]]]]
    assert scale.shape == (1, 1, 1, 1, 1)
    torch.testing.assert_close(q.half() * scale, source)


def test_skipped_complete_video_is_cacheable(tmp_path):
    video = tmp_path / "task/videos/chunk-000/camera/file-000000.mp4"
    video.parent.mkdir(parents=True)
    video.touch()
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "status": "skipped",
                "task_id": "task",
                "episode_index": 0,
                "source_id": "source",
                "video_file": str(video.relative_to(tmp_path)),
                "num_frames": 30,
                "fps": 30.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    records = load_video_records(manifest, tmp_path)
    assert len(records) == 1
    assert records[0].source_id == "source"


def test_window_catalog_maps_global_rows_without_materializing_windows(tmp_path):
    records = [
        VideoRecord(0, "a", 0, "a0", "a.mp4", tmp_path / "a.mp4", 61, 30.0),
        VideoRecord(1, "b", 0, "b0", "b.mp4", tmp_path / "b.mp4", 30, 30.0),
    ]
    catalog = WindowCatalogDataset(records, window_frames=30, stride=30)
    assert len(catalog) == 3
    assert (catalog[0][0], catalog[0][2]) == (0, 0)
    assert (catalog[1][0], catalog[1][2]) == (0, 30)
    assert (catalog[2][0], catalog[2][2]) == (1, 0)


def test_run_writer_stages_then_publishes_atomically(tmp_path):
    output = tmp_path / "output"
    staging = tmp_path / "staging"
    contract = {"cache_identity": "test"}
    writer = RunWriter(
        output,
        records_per_run=1,
        contract=contract,
        min_free_bytes=0,
        staging_root=staging,
        max_staged_runs=2,
    )
    q = torch.zeros((1, 1, 2, 576, 1024), dtype=torch.int8)
    scale = torch.ones((1, 1, 2, 576, 1), dtype=torch.float16)
    row = {
        "manifest_record_index": 0,
        "task_id": "task",
        "episode_index": 0,
        "source_id": "source",
        "video_file": "video.mp4",
        "window_start": 0,
        "window_end": 30,
        "frame_0": 0,
        "frame_1": 7,
        "frame_2": 15,
        "frame_3": 22,
        "next_record_index": 1,
        "next_window_start": 0,
    }
    writer.add_batch(q, scale, [row])
    writer.close()
    assert (output / "commits/run-000000.json").is_file()
    assert (output / "runs/run-000000.safetensors").is_file()
    assert not (staging / "ready/run-000000.json").exists()
