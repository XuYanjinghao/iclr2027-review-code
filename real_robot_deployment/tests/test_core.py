from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from real_robot_deploy.d324 import split_d324
from scripts.dataset_model_replay import _metrics


def test_camera_preprocessing_contract() -> None:
    pytest.importorskip("cv2")
    from real_robot_deploy.cameras import resize_short_edge_center_crop

    for shape in ((540, 960, 3), (480, 640, 3), (384, 384, 3)):
        result = resize_short_edge_center_crop(np.zeros(shape, dtype=np.uint8))
        assert result.shape == (384, 384, 3)
        assert result.dtype == np.uint8


def test_d324_split_contract() -> None:
    left, right = split_d324(np.arange(324, dtype=np.float32))
    assert left.shape == right.shape == (162,)
    assert left[-1] == 161
    assert right[0] == 162


def test_dataset_rollout_metrics_detect_stitch_jump() -> None:
    target = np.zeros((4, 324), dtype=np.float32)
    prediction = target.copy()
    prediction[2, 96] = 0.01
    metrics = _metrics(prediction, target, [2])
    assert metrics["frames"] == 4
    assert metrics["max_stitch_boundary_wrist_jump_l2_m"] == pytest.approx(0.01)
    assert metrics["wrist_position_rmse_m"] > 0.0


def test_mujoco_hand_attachment_matches_dataset_pairing() -> None:
    pytest.importorskip("mujoco")
    from real_robot_deploy.config import load_config
    from real_robot_deploy.d324 import load_codec

    codec = load_codec(load_config(ROOT / "configs/deployment.yaml"))

    def ancestors(body_name: str) -> set[str]:
        body = codec.model.body(body_name)
        names = set()
        while body.id != 0:
            names.add(body.name)
            body = codec.model.body(int(body.parentid[0]))
        return names

    assert "base" in ancestors("left_hand_base")
    assert "left_base" in ancestors("right_hand_base")
    np.testing.assert_allclose(codec._mount["left"][1], [-0.08, 0, 0], atol=1e-7)
    np.testing.assert_allclose(codec._mount["right"][1], [-0.08, 0, 0], atol=1e-7)
