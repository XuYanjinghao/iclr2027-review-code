from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np


CAMERA_ORDER = ("first_person", "wrist_left", "wrist_right")


def resize_short_edge_center_crop(rgb: np.ndarray, size: int = 384) -> np.ndarray:
    image = np.asarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected RGB [H,W,3], got {image.shape}")
    height, width = image.shape[:2]
    scale = float(size) / min(height, width)
    new_width = max(size, int(round(width * scale)))
    new_height = max(size, int(round(height * scale)))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    left = (new_width - size) // 2
    top = (new_height - size) // 2
    return np.ascontiguousarray(resized[top:top + size, left:left + size])


class RealSenseRig:
    def __init__(self, camera_config: dict[str, Any]) -> None:
        self.camera_config = camera_config
        self._rs = None
        self._pipelines: dict[str, Any] = {}

    def open(self) -> None:
        import pyrealsense2 as rs

        self._rs = rs
        for name in CAMERA_ORDER:
            values = self.camera_config[name]
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_device(str(values["serial"]))
            config.enable_stream(
                rs.stream.color,
                int(values["width"]),
                int(values["height"]),
                rs.format.bgr8,
                int(values.get("fps", 30)),
            )
            pipeline.start(config)
            self._pipelines[name] = pipeline
        warmup = int(self.camera_config.get("warmup_frames", 30))
        for _ in range(warmup):
            for pipeline in self._pipelines.values():
                pipeline.wait_for_frames(5000)

    def capture(self) -> tuple[list[np.ndarray], dict[str, float]]:
        if not self._pipelines:
            raise RuntimeError("RealSenseRig is not open")
        images: list[np.ndarray] = []
        stamps: dict[str, float] = {}
        started = time.monotonic()
        for name in CAMERA_ORDER:
            frames = self._pipelines[name].wait_for_frames(2000)
            color = frames.get_color_frame()
            if not color:
                raise RuntimeError(f"missing color frame from {name}")
            bgr = np.asanyarray(color.get_data())
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            images.append(resize_short_edge_center_crop(rgb, 384))
            stamps[name] = time.monotonic()
        stamps["capture_duration_s"] = time.monotonic() - started
        stamps["max_skew_s"] = max(stamps[name] for name in CAMERA_ORDER) - min(
            stamps[name] for name in CAMERA_ORDER
        )
        return images, stamps

    def close(self) -> None:
        for pipeline in self._pipelines.values():
            try:
                pipeline.stop()
            except Exception:
                pass
        self._pipelines.clear()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()

