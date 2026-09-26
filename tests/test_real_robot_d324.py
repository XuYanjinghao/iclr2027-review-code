import json

import numpy as np
import pytest

from dataset.converter.real_robot_d324 import dex12_deg_to_q20, load_calibration


def test_dex12_mapping_repeats_distal_and_spread():
    q = dex12_deg_to_q20(np.arange(12, dtype=float))
    degrees = np.rad2deg(q)
    assert degrees.tolist() == pytest.approx([0, 1, 2, 2, 3, 4, 5, 5, 0, 6, 7, 7, 3, 8, 9, 9, 3, 10, 11, 11])


def test_camera_gate_rejects_missing_extrinsic(tmp_path):
    scene = tmp_path / "scene.xml"
    scene.write_text("scene")
    import hashlib
    payload = {
        "scene_model": {"path": str(scene), "sha256": hashlib.sha256(b"scene").hexdigest()},
        "third_person_camera_from_world": {"status": "missing_physical_extrinsic", "rotation_3x3": None, "translation_m": None},
    }
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="extrinsic"):
        load_calibration(path, require_camera=True)


def test_loader_uses_temporal_window_allowlist(tmp_path):
    from dataset.lerobot_dataset import LeRobotDataset

    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "training_windows.jsonl").write_text(
        json.dumps({
            "episode_index": 7,
            "action_start_frame": 30,
            "action_end_frame_inclusive": 59,
            "continuity_id": 3,
        }) + "\n"
    )
    dataset = LeRobotDataset.__new__(LeRobotDataset)
    dataset.temporal_sampling = {
        "enabled": True,
        "enumerate_windows": True,
        "window_action_frames": 30,
        "window_stride": 1,
        "window_duration_seconds": 0.0,
    }
    dataset.meta_info = {"temporal_window_allowlist": "meta/training_windows.jsonl"}
    dataset.dataset_path = tmp_path
    dataset.verbose = False
    dataset.lazy_temporal_windows = True
    windows = dataset._expand_temporal_windows([{"episode_index": 7, "num_frames": 100}])
    assert windows == [{
        "episode_index": 7,
        "num_frames": 100,
        "window_start": 30,
        "window_end": 60,
        "continuity_id": 3,
    }]
