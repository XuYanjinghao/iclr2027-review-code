"""Image transport helpers for HTTP debug mode."""

from __future__ import annotations

import base64
import io
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


def decode_image_b64(image_b64: Optional[str], size: Tuple[int, int] = (224, 224)) -> Optional[np.ndarray]:
    if not image_b64:
        return None
    img_bytes = base64.b64decode(image_b64)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    if size is not None:
        img = img.resize(size)
    return np.asarray(img, dtype=np.uint8)


def decode_images_b64(images_b64: Optional[List[str]], size: Tuple[int, int] = (224, 224)) -> Optional[np.ndarray]:
    if not images_b64:
        return None
    frames = [decode_image_b64(value, size=size) for value in images_b64]
    return np.stack(frames, axis=0).astype(np.uint8, copy=False)


def encode_image_to_b64(rgb_array: np.ndarray, quality: int = 85) -> str:
    img = Image.fromarray(np.asarray(rgb_array, dtype=np.uint8), mode="RGB")
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=int(quality))
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
