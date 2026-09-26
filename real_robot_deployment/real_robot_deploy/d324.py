from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import PACKAGE_ROOT, resolve_path
from .runtime import activate_runtime_source


def load_codec(config: dict[str, Any]):
    activate_runtime_source(config)
    from dataset.converter.real_robot_d324 import RealRobotD324FK

    path = resolve_path(config, config["robot"]["calibration_path"])
    calibration = json.loads(path.read_text(encoding="utf-8"))
    scene = Path(calibration["scene_model"]["path"])
    if not scene.is_absolute():
        scene = (PACKAGE_ROOT / scene).resolve()
    if not scene.is_file():
        raise FileNotFoundError(f"MuJoCo scene not found: {scene}")
    digest = hashlib.sha256(scene.read_bytes()).hexdigest()
    expected = str(calibration["scene_model"]["sha256"])
    if digest != expected:
        raise ValueError(f"scene SHA256 mismatch: expected={expected}, actual={digest}")
    for relative, expected_include in calibration["scene_model"].get("included_xml_sha256", {}).items():
        included = (PACKAGE_ROOT / relative).resolve()
        if not included.is_file() or not included.is_relative_to(PACKAGE_ROOT):
            raise ValueError(f"MuJoCo include missing or outside package: {relative}")
        actual_include = hashlib.sha256(included.read_bytes()).hexdigest()
        if actual_include != expected_include:
            raise ValueError(f"MuJoCo include SHA256 mismatch: {relative}")
    calibration["scene_model"]["path"] = str(scene)
    return RealRobotD324FK(calibration)


def split_d324(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.shape != (324,):
        raise ValueError(f"expected D324, got {array.shape}")
    return array[:162], array[162:]
