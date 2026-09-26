"""Image encoding utilities for the DexJoCo WSL bridge."""

from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
from PIL import Image


def encode_rgb_to_jpeg_b64(rgb: np.ndarray, quality: int = 90) -> str:
    """Encode an RGB uint8 image as a base64 JPEG string."""

    if not 1 <= int(quality) <= 100:
        raise ValueError(f"quality must be in [1, 100], got {quality}")
    image = Image.fromarray(_as_rgb_uint8(rgb))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=int(quality))
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _as_rgb_uint8(rgb: np.ndarray) -> np.ndarray:
    array = np.asarray(rgb)
    if array.dtype != np.uint8:
        raise ValueError(f"rgb must have dtype uint8, got {array.dtype}")
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"rgb must have shape [H, W, 3], got {array.shape}")
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError(f"rgb height and width must be positive, got {array.shape}")
    return np.ascontiguousarray(array)
