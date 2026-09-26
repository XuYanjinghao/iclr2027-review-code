import csv
import json
import sys
import types
from pathlib import Path

import numpy as np

from dataset.converter.canonical_hand_d324 import CanonicalSkeleton
from dataset.converter.egoverse_converter import (
    EgoVerseConverter,
    _parse_manifest_value,
    _pose_wxyz_to_matrix,
    _safe_task_ids,
    _unwrap_zarr_bytes,
)

def _canonical_results(length: int) -> dict:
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


def test_unwrap_zarr_v3_nested_vlen_bytes():
    payload = b"\xff\xd8jpeg\xff\xd9"
    nested = np.asarray(np.asarray(np.asarray(payload), dtype=object), dtype=object)
    assert _unwrap_zarr_bytes(nested) == payload


def test_pose_wxyz_to_matrix_uses_world_from_local_convention():
    poses = np.asarray(
        [
            [1, 2, 3, 1, 0, 0, 0],
            [0, 0, 0, np.sqrt(0.5), 0, 0, np.sqrt(0.5)],
        ],
        dtype=np.float32,
    )
    matrices = _pose_wxyz_to_matrix(poses)
    np.testing.assert_allclose(matrices[0, :3, :3], np.eye(3), atol=1e-6)
    np.testing.assert_allclose(matrices[0, 3], [0, 0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(matrices[0, :3, 3], [1, 2, 3], atol=1e-6)
    np.testing.assert_allclose(
        matrices[1, :3, :3],
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        atol=1e-6,
    )


def test_safe_task_ids_do_not_merge_slug_collisions():
    mapping = _safe_task_ids(["fold clothes", "fold/clothes", "pick_place"])
    assert mapping["pick_place"] == "pick_place"
    assert mapping["fold clothes"] != mapping["fold/clothes"]
    assert mapping["fold clothes"].startswith("fold_clothes__")


def test_parse_manifest_value_decodes_json_cells_only():
    assert _parse_manifest_value('["cup", "plate"]') == ["cup", "plate"]
    assert _parse_manifest_value("fold clothes") == "fold clothes"
    assert _parse_manifest_value("{not-json") == "{not-json"


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["episode_hash", "task", "task_description", "operator"],
        )
        writer.writeheader()
        writer.writerows(rows)


def test_identify_tasks_uses_manifest_task_instead_of_zarr_placeholder(tmp_path: Path):
    rows = [
        {
            "episode_hash": "episode-a",
            "task": "fold_clothes",
            "task_description": "fold a shirt",
            "operator": "private-id",
        },
        {
            "episode_hash": "episode-b",
            "task": "fold_clothes",
            "task_description": "fold pants",
            "operator": "private-id",
        },
    ]
    _write_manifest(tmp_path / "task_stratified_manifest.csv", rows)
    for row in rows:
        episode = tmp_path / row["episode_hash"]
        (episode / "images.front_1").mkdir(parents=True)
        (episode / "zarr.json").write_text("{}", encoding="utf-8")
        (episode / "images.front_1" / "zarr.json").write_text(
            "{}", encoding="utf-8"
        )

    converter = EgoVerseConverter.__new__(EgoVerseConverter)
    converter.input_path = tmp_path
    converter.manifest_name = "task_stratified_manifest.csv"
    converter.max_episodes_per_task = None
    tasks = converter.identify_tasks()

    assert list(tasks) == ["fold_clothes"]
    assert [item["source_id"] for item in tasks["fold_clothes"]] == [
        "episode-a",
        "episode-b",
    ]
    assert "operator" not in tasks["fold_clothes"][0]["manifest_metadata"]


def test_load_episode_data_reads_world_geometry_and_missing_hand_mask(
    monkeypatch,
    tmp_path: Path,
):
    length = 2
    head = np.asarray(
        [[1, 2, 3, 1, 0, 0, 0], [1, 2, 3, 1, 0, 0, 0]],
        dtype=np.float32,
    )
    left = np.zeros((length, 21, 3), dtype=np.float32)
    left[..., 2] = 1.0
    left += np.asarray([1, 2, 3], dtype=np.float32)
    right = left.copy()
    right[1] = 0
    wrist = np.asarray(
        [[1, 2, 4, 1, 0, 0, 0], [1, 2, 4, 1, 0, 0, 0]],
        dtype=np.float32,
    )

    class FakeGroup(dict):
        attrs = {
            "total_frames": length,
            "fps": 27,
            "intrinsics": {"front_1": np.eye(3, 4).tolist()},
            "features": {
                "images.front_1": {"shape": [360, 640, 3]},
            },
        }

    group = FakeGroup(
        {
            "images.front_1": np.asarray([b"a", b"b"], dtype=object),
            "left.obs_keypoints": left.reshape(length, 63),
            "left.obs_wrist_pose": wrist,
            "right.obs_wrist_pose": wrist,
            "obs_head_pose": head,
        }
    )
    monkeypatch.setitem(
        sys.modules,
        "zarr",
        types.SimpleNamespace(open_group=lambda *_args, **_kwargs: group),
    )
    converter = EgoVerseConverter.__new__(EgoVerseConverter)
    converter.fps = 30
    raw = converter.load_episode_data(
        {"episode_path": str(tmp_path / "episode")}
    )

    camera_points = converter._world_points_to_camera(
        raw["joints_world"][:, 0], raw["camera_pose_world"]
    )
    np.testing.assert_allclose(camera_points[..., 2], 1.0, atol=1e-6)
    assert np.all(raw["confidence"][:, 0] == 1)
    assert np.all(raw["confidence"][:, 1] == 0)
    assert np.all(raw["joints_world"][:, 1] == 0)
    assert raw["missing_hands"] == ["right"]
    assert raw["intrinsic"].shape == (3, 3)
    assert raw["source_fps"] == 27.0
    np.testing.assert_allclose(raw["timestamps"], np.arange(length) / 30.0)


def test_load_episode_data_rejects_invalid_head_pose(monkeypatch, tmp_path: Path):
    length = 1

    class FakeGroup(dict):
        attrs = {
            "total_frames": length,
            "fps": 30,
            "intrinsics": {"front_1": np.eye(3, 4).tolist()},
            "features": {"images.front_1": {"shape": [360, 640, 3]}},
        }

    group = FakeGroup(
        {
            "images.front_1": np.asarray([b"a"], dtype=object),
            "left.obs_keypoints": np.ones((length, 63), dtype=np.float32),
            "right.obs_keypoints": np.ones((length, 63), dtype=np.float32),
            "left.obs_wrist_pose": np.zeros((length, 7), dtype=np.float32),
            "right.obs_wrist_pose": np.zeros((length, 7), dtype=np.float32),
            "obs_head_pose": np.zeros((length, 7), dtype=np.float32),
        }
    )
    monkeypatch.setitem(
        sys.modules,
        "zarr",
        types.SimpleNamespace(open_group=lambda *_args, **_kwargs: group),
    )
    converter = EgoVerseConverter.__new__(EgoVerseConverter)
    converter.fps = 30

    with np.testing.assert_raises_regex(ValueError, "invalid obs_head_pose"):
        converter.load_episode_data({"episode_path": str(tmp_path / "episode")})


def test_convert_episode_keeps_camera_v4_next_state_semantics(tmp_path: Path):
    episode_path = tmp_path / "episode"
    image_path = episode_path / "images.front_1"
    image_path.mkdir(parents=True)
    root_metadata = episode_path / "zarr.json"
    image_metadata = image_path / "zarr.json"
    root_metadata.write_text("{}", encoding="utf-8")
    image_metadata.write_text("{}", encoding="utf-8")
    length = 3
    state = np.arange(length * 324, dtype=np.float32).reshape(length, 324)
    identities = np.repeat(np.eye(4, dtype=np.float32)[None], length, axis=0)
    raw = {
        "camera_pose_world": identities.copy(),
        "wrist_pose_world": np.repeat(
            identities[:, None], 2, axis=1
        ),
        "joints_world": np.zeros((length, 2, 21, 3), dtype=np.float32),
        "confidence": np.ones((length, 2, 21), dtype=np.float32),
        "intrinsic": np.eye(3, dtype=np.float32),
        "timestamps": np.arange(length, dtype=np.float64) / 30,
        "attrs": {
            "embodiment": "human_bimanual",
            "task_description": "do task",
        },
        "annotations": [{"text": "do task", "start_idx": 0, "end_idx": 2}],
        "image_height": 360,
        "image_width": 640,
        "source_fps": 30.0,
        "confidence_source": "finite_nonzero_keypoints",
    }
    converter = EgoVerseConverter.__new__(EgoVerseConverter)
    converter.input_path = tmp_path
    converter.max_frames_per_episode = None
    converter.target_image_size = 384
    converter.max_canonical_fk_rmse_m = 0.02
    converter.max_rotation_jump_degrees = 90.0
    converter.validation_percent = 1
    converter.split_seed = 42
    converter.video_crf = 18
    converter.video_preset = "medium"
    converter.video_gop = 30
    converter.checksum_sources = False
    converter.load_episode_data = types.MethodType(
        lambda self, _episode: raw, converter
    )

    def fake_convert(self, loaded):
        loaded["canonical_results"] = _canonical_results(len(state))
        return state.copy()

    converter.convert_to_canonical_d324 = types.MethodType(fake_convert, converter)
    converted = converter.convert_episode(
        {
            "episode_id": "episode",
            "source_id": "episode",
            "source_task": "task",
            "episode_path": str(episode_path),
            "hdf5_path": str(root_metadata),
            "video_path": str(image_metadata),
            "manifest_metadata": {
                "task": "task",
                "task_description": "do task",
            },
        },
        "task",
    )

    np.testing.assert_array_equal(converted["observation.state"], state)
    np.testing.assert_array_equal(converted["action"][:-1], state[1:])
    np.testing.assert_array_equal(converted["action"][-1], state[-1])
    assert np.all(converted["action_valid_mask"][-1] == 0)
    assert converted["episode_metadata"]["source_dataset"] == "EgoVerse"
    assert converted["episode_metadata"]["annotations"][0]["text"] == "do task"
