import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from dataset.converter.egodex_converter import (
    EgoDexConverter,
    _RunningStats,
)
from dataset.converter.canonical_hand_d324 import (
    REPRESENTATION_NAME,
    CanonicalSkeleton,
)
from dataset.converter.egodex_geometry import (
    SCHEMA_NAME,
    image_resize_crop_parameters,
    probe_video,
)


def test_preflight_reuses_verified_part_cache(tmp_path: Path, capsys):
    source_root = tmp_path / "source"
    task_dir = source_root / "extracted" / "part1" / "task"
    task_dir.mkdir(parents=True)
    (task_dir / "episode.hdf5").write_bytes(b"\x89HDF\r\n\x1a\npayload")
    (task_dir / "episode.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom")

    converter = EgoDexConverter.__new__(EgoDexConverter)
    converter.input_path = source_root
    converter.output_path = tmp_path / "output"
    converter.output_path.mkdir()
    converter.require_all_parts = False
    converter.skip_videos = True
    converter.min_free_gb = 0

    converter._preflight()
    cache_path = converter.output_path / ".egodex_preflight_cache.json"
    assert cache_path.is_file()
    assert json.loads(cache_path.read_text())["parts"]["part1"]["verified"]

    capsys.readouterr()
    converter._preflight()
    output = capsys.readouterr().out
    assert "part1: cached pairing/signatures OK" in output


def _fake_canonical_results(length: int) -> dict:
    skeleton = CanonicalSkeleton(
        mcp_offsets=np.zeros((5, 3), dtype=np.float32),
        phalanx_lengths=np.zeros((5, 3), dtype=np.float32),
    )
    return {
        "hand_valid": np.ones((length, 2), dtype=bool),
        "fk_rmse": np.zeros((length, 2), dtype=np.float32),
        "rotation_jump_degrees": np.zeros((length, 2), dtype=np.float32),
        "skeletons": [skeleton, skeleton],
    }


@pytest.mark.parametrize("max_frames", [None, 2])
def test_convert_episode_keeps_absolute_state_and_next_frame_action(
    tmp_path: Path,
    max_frames: int | None,
):
    source_root = tmp_path / "source"
    source_root.mkdir()
    hdf5_path = source_root / "episode.hdf5"
    video_path = source_root / "episode.mp4"
    hdf5_path.write_bytes(b"hdf5")
    video_path.write_bytes(b"video")
    length = 4
    state = np.arange(length * 324, dtype=np.float32).reshape(length, 324)
    camera = np.repeat(np.eye(4, dtype=np.float32)[None], length, axis=0)
    wrists = np.repeat(np.eye(4, dtype=np.float32)[None, None], length * 2, axis=0)
    wrists = wrists.reshape(length, 2, 4, 4)
    raw = {
        "camera_pose_world": camera,
        "wrist_pose_world": wrists,
        "joints_world": np.zeros((length, 2, 21, 3), dtype=np.float32),
        "confidence": np.ones((length, 2, 21), dtype=np.float32),
        "intrinsic": np.eye(3, dtype=np.float32),
        "timestamps": np.arange(length, dtype=np.float64) / 30.0,
        "attrs": {"session_name": "session-a", "llm_description": "do task"},
        "confidence_source": "missing",
    }

    converter = EgoDexConverter.__new__(EgoDexConverter)
    converter.input_path = source_root
    converter.fps = 30
    converter.target_image_size = 384
    converter.validation_percent = 1
    converter.split_seed = 42
    converter.max_canonical_fk_rmse_m = 0.02
    converter.max_rotation_jump_degrees = 90.0
    converter.video_crf = 18
    converter.video_preset = "medium"
    converter.video_gop = 30
    converter.checksum_sources = False
    converter.max_frames_per_episode = max_frames
    converter.load_episode_data = types.MethodType(lambda self, _: raw, converter)
    def fake_align(self, _path, frames):
        assert frames == length
        return (
            {
                "width": 1920,
                "height": 1080,
                "fps": 30.0,
                "num_frames": frames,
                "codec_name": "h264",
            },
            frames,
            [],
        )
    converter._align_video_length = types.MethodType(fake_align, converter)

    def fake_convert(self, loaded):
        fitted_state = state[: len(loaded["timestamps"])]
        loaded["canonical_results"] = _fake_canonical_results(len(fitted_state))
        return fitted_state.copy()

    converter.convert_to_canonical_d324 = types.MethodType(fake_convert, converter)
    converted = converter.convert_episode(
        {
            "episode_id": "episode",
            "source_id": "episode",
            "part": "part1",
            "hdf5_path": str(hdf5_path),
            "video_path": str(video_path),
        },
        "task",
    )

    expected_length = length if max_frames is None else max_frames
    expected_state = state[:expected_length]
    np.testing.assert_array_equal(converted["observation.state"], expected_state)
    np.testing.assert_array_equal(converted["action"][:-1], expected_state[1:])
    np.testing.assert_array_equal(converted["action"][-1], expected_state[-1])
    assert np.all(converted["action_valid_mask"][-1] == 0)
    np.testing.assert_array_equal(
        converted["action_target_frame_index"],
        np.minimum(
            np.arange(expected_length, dtype=np.int64) + 1,
            expected_length - 1,
        ),
    )
    np.testing.assert_allclose(
        converted["action_target_timestamp"],
        np.minimum(
            np.arange(expected_length, dtype=np.int64) + 1,
            expected_length - 1,
        ).astype(np.float32) / 30.0,
    )


def _write_committed_episode(task_path: Path) -> tuple[_RunningStats, _RunningStats]:
    converter = EgoDexConverter.__new__(EgoDexConverter)
    length = 2
    converted = {
        "num_frames": length,
        "timestamp": np.arange(length, dtype=np.float32) / 30,
        "observation.state": np.zeros((length, 324), dtype=np.float32),
        "observation.state_valid_mask": np.ones((length, 324), dtype=np.float32),
        "valid_mask": np.ones((length, 324), dtype=np.float32),
        "action": np.ones((length, 324), dtype=np.float32),
        "action_valid_mask": np.ones((length, 324), dtype=np.float32),
        "camera_pose_world": np.repeat(np.eye(4, dtype=np.float32)[None], length, axis=0),
        "wrist_pose_world": np.repeat(
            np.eye(4, dtype=np.float32)[None, None], length * 2, axis=0
        ).reshape(length, 2, 4, 4),
        "hand_joints_world": np.zeros((length, 126), dtype=np.float32),
        "hand_joint_confidence": np.ones((length, 42), dtype=np.float32),
        "canonical_fk_rmse": np.zeros((length, 2), dtype=np.float32),
        "quality_flags": np.zeros(length, dtype=np.int32),
        "action_target_frame_index": np.asarray([1, 1], dtype=np.int64),
        "action_target_timestamp": np.asarray([1, 1], dtype=np.float32) / 30,
    }
    shard_dir = task_path / "data" / "chunk-000"
    shard_dir.mkdir(parents=True)
    pq.write_table(
        converter._episode_table(converted, 0),
        shard_dir / "file-000.parquet",
    )
    video_dir = (
        task_path
        / "videos"
        / "chunk-000"
        / "observation.images.first_person"
    )
    video_dir.mkdir(parents=True)
    (video_dir / "file-000000.mp4").write_bytes(b"encoded")
    meta_dir = task_path / "meta"
    meta_dir.mkdir(parents=True)
    record = {
        "episode_index": 0,
        "episode_id": "episode",
        "source_id": "part1/task/episode",
        "num_frames": length,
        "task_id": "task",
        "parquet_shard": "file-000.parquet",
        "video_file": "file-000000.mp4",
        "episode_metadata": {"representation": REPRESENTATION_NAME},
    }
    (meta_dir / "episodes.jsonl").write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )
    state_stats = _RunningStats()
    action_stats = _RunningStats()
    state_stats.update(converted["observation.state"])
    action_stats.update(converted["action"])
    (meta_dir / "_PROGRESS.json").write_text(
        json.dumps(
            {
                "data_schema": SCHEMA_NAME,
                "representation": REPRESENTATION_NAME,
                "state_stats": state_stats.progress(),
                "action_stats": action_stats.progress(),
            }
        ),
        encoding="utf-8",
    )
    return state_stats, action_stats


def test_resume_removes_uncommitted_parquet_and_invalidates_missing_video(tmp_path: Path):
    task_path = tmp_path / "output" / "task"
    _write_committed_episode(task_path)
    orphan = task_path / "data" / "chunk-000" / "file-001.parquet"
    shutil.copyfile(
        task_path / "data" / "chunk-000" / "file-000.parquet",
        orphan,
    )
    source_hdf5 = tmp_path / "episode.hdf5"
    source_video = tmp_path / "episode.mp4"
    source_hdf5.write_bytes(b"hdf5")
    source_video.write_bytes(b"video")
    current = [
        {
            "source_id": "part1/task/episode",
            "hdf5_path": str(source_hdf5),
            "video_path": str(source_video),
        }
    ]
    converter = EgoDexConverter.__new__(EgoDexConverter)
    converter.checksum_sources = False
    converter.skip_videos = False

    completed, records, state_stats, action_stats, next_episode, next_shard = (
        converter._load_task_progress(task_path, current)
    )
    assert completed == {"part1/task/episode"}
    assert len(records) == 1
    assert not orphan.exists()
    assert state_stats.count == action_stats.count == 2
    assert next_episode == 1
    assert next_shard == 1

    (
        task_path
        / "videos"
        / "chunk-000"
        / "observation.images.first_person"
        / "file-000000.mp4"
    ).unlink()
    completed, records, state_stats, action_stats, next_episode, next_shard = (
        converter._load_task_progress(task_path, current)
    )
    assert not completed
    assert not records
    assert state_stats.count == action_stats.count == 0
    assert next_episode == 0
    assert next_shard == 0
    assert not (task_path / "data" / "chunk-000" / "file-000.parquet").exists()


def test_resume_rejects_legacy_representation_without_deleting_it(tmp_path: Path):
    task_path = tmp_path / "output" / "task"
    _write_committed_episode(task_path)
    episodes_path = task_path / "meta" / "episodes.jsonl"
    record = json.loads(episodes_path.read_text(encoding="utf-8"))
    record["episode_metadata"]["representation"] = "legacy_mano_d324"
    episodes_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    shard_path = task_path / "data" / "chunk-000" / "file-000.parquet"

    converter = EgoDexConverter.__new__(EgoDexConverter)
    converter.checksum_sources = False
    converter.skip_videos = False
    with pytest.raises(RuntimeError, match="legacy or mixed"):
        converter._load_task_progress(task_path, [])
    assert shard_path.is_file()


def test_action_only_resume_never_deletes_reused_video(tmp_path: Path):
    task_path = tmp_path / "output" / "task"
    _write_committed_episode(task_path)
    shard_path = task_path / "data" / "chunk-000" / "file-000.parquet"
    shard_path.write_bytes(b"damaged-action-shard")
    video_path = (
        task_path
        / "videos"
        / "chunk-000"
        / "observation.images.first_person"
        / "file-000000.mp4"
    )
    source_hdf5 = tmp_path / "episode.hdf5"
    source_video = tmp_path / "episode.mp4"
    source_hdf5.write_bytes(b"hdf5")
    source_video.write_bytes(b"video")
    current = [
        {
            "source_id": "part1/task/episode",
            "hdf5_path": str(source_hdf5),
            "video_path": str(source_video),
        }
    ]
    converter = EgoDexConverter.__new__(EgoDexConverter)
    converter.checksum_sources = False
    converter.skip_videos = False
    converter.convert_videos = False

    completed, records, *_ = converter._load_task_progress(task_path, current)
    assert not completed
    assert not records
    assert not shard_path.exists()
    assert video_path.read_bytes() == b"encoded"


def test_existing_root_contract_rejects_camera_v3(tmp_path: Path):
    output_path = tmp_path / "output"
    output_path.mkdir()
    (output_path / "dataset_meta.json").write_text(
        json.dumps(
            {
                "data_schema": "d324_state_action_camera_v3",
                "representation": "mano_d324",
            }
        ),
        encoding="utf-8",
    )
    converter = EgoDexConverter.__new__(EgoDexConverter)
    converter.output_path = output_path
    with pytest.raises(RuntimeError, match="legacy MANO v3"):
        converter._ensure_output_contract()


def test_action_only_attaches_stable_video_manifest_index(tmp_path: Path):
    output_path = tmp_path / "output"
    video_relative = Path(
        "task/videos/chunk-000/observation.images.first_person/file-000007.mp4"
    )
    video_path = output_path / video_relative
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(b"existing-h264")
    (output_path / "video_only_conversion_manifest.jsonl").write_text(
        json.dumps(
            {
                "status": "converted",
                "source_id": "part1/task/episode",
                "task_id": "task",
                "episode_index": 7,
                "num_frames": 12,
                "video_file": str(video_relative),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    converter = EgoDexConverter.__new__(EgoDexConverter)
    converter.output_path = output_path
    converter.video_manifest_name = "video_only_conversion_manifest.jsonl"
    episode = {"source_id": "part1/task/episode"}
    converter._attach_existing_video_records({"task": [episode]})
    assert episode["_output_episode_index"] == 7
    assert episode["_existing_video_num_frames"] == 12
    assert episode["_existing_video_file"] == str(video_relative)


def test_normalize_transposed_camera_intrinsic():
    transposed = np.asarray(
        [
            [736.6, 0.0, 0.0],
            [0.0, 736.6, 0.0],
            [960.0, 540.0, 1.0],
        ],
        dtype=np.float32,
    )
    intrinsic, note = EgoDexConverter._normalize_camera_intrinsic(transposed)
    np.testing.assert_allclose(intrinsic[:2, 2], [960.0, 540.0])
    assert note == "camera_intrinsic_transposed_source_corrected"


def test_legacy_action_archive_preserves_video_tree(tmp_path: Path):
    output_path = tmp_path / "output"
    task_path = output_path / "task"
    video_path = (
        task_path
        / "videos"
        / "chunk-000"
        / "observation.images.first_person"
        / "file-000000.mp4"
    )
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(b"existing-video")
    data_path = task_path / "data" / "chunk-000"
    data_path.mkdir(parents=True)
    (data_path / "file-000.parquet").write_bytes(b"legacy-action")
    meta_path = task_path / "meta"
    meta_path.mkdir()
    (meta_path / "info.json").write_text(
        json.dumps({"data_schema": "d324_state_action_camera_v3"}),
        encoding="utf-8",
    )
    converter = EgoDexConverter.__new__(EgoDexConverter)
    converter.output_path = output_path
    converter.archive_legacy_actions = True
    converter._archive_incompatible_task_actions(task_path)
    assert video_path.read_bytes() == b"existing-video"
    assert not (task_path / "data").exists()
    assert not (task_path / "meta").exists()
    assert (
        output_path
        / "_legacy_mano_v3"
        / "task"
        / "data"
        / "chunk-000"
        / "file-000.parquet"
    ).is_file()


def test_legacy_action_archive_allows_canonical_retry_after_failure(tmp_path: Path):
    output_path = tmp_path / "output"
    task_path = output_path / "task"
    archive = output_path / "_legacy_mano_v3" / "task"
    (archive / "data").mkdir(parents=True)
    (archive / "meta").mkdir()
    # _convert_task creates these before an episode-level failure.  A retry
    # must reuse them instead of attempting to archive them again.
    (task_path / "data" / "chunk-000").mkdir(parents=True)
    (task_path / "meta").mkdir()

    converter = EgoDexConverter.__new__(EgoDexConverter)
    converter.output_path = output_path
    converter.archive_legacy_actions = True
    converter._archive_incompatible_task_actions(task_path)

    assert (archive / "data").is_dir()
    assert (task_path / "data" / "chunk-000").is_dir()


@pytest.mark.parametrize("width,height", [(640, 360), (360, 640)])
def test_ffmpeg_streaming_output_is_384_square_h264(
    tmp_path: Path,
    width: int,
    height: int,
):
    ffmpeg = shutil.which("ffmpeg") or str(Path(sys.executable).with_name("ffmpeg"))
    ffprobe = shutil.which("ffprobe") or str(Path(sys.executable).with_name("ffprobe"))
    if not Path(ffmpeg).is_file() or not Path(ffprobe).is_file():
        pytest.skip("ffmpeg/ffprobe unavailable")
    source = tmp_path / f"source-{width}x{height}.mp4"
    destination = tmp_path / f"encoded-{width}x{height}.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s={width}x{height}:r=30:d=0.2",
            "-frames:v",
            "6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
    )
    converter = EgoDexConverter.__new__(EgoDexConverter)
    converter.skip_videos = False
    converter.ffmpeg_binary = ffmpeg
    converter.ffprobe_binary = ffprobe
    converter.target_image_size = 384
    converter.video_crf = 18
    converter.video_preset = "medium"
    converter.video_gop = 30
    converter._encode_video(
        source,
        destination,
        6,
        image_resize_crop_parameters(width, height, 384),
    )
    encoded = probe_video(destination, ffprobe)
    assert encoded["codec_name"] == "h264"
    assert encoded["width"] == encoded["height"] == 384
    assert encoded["num_frames"] == 6
