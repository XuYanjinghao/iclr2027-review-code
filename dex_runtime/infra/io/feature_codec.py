"""视觉特征的 HTTP 传输辅助函数。"""

from __future__ import annotations

import base64
import io
from typing import Optional

import numpy as np


def decode_npy_b64(features_b64: Optional[str]) -> Optional[np.ndarray]:
    """解码 base64 包裹的 `.npy` 数组。"""

    if not features_b64:
        return None
    raw = base64.b64decode(features_b64)
    with io.BytesIO(raw) as buffer:
        return np.load(buffer, allow_pickle=False)


def encode_npy_to_b64(array: np.ndarray) -> str:
    """把 numpy 数组编码成 base64 `.npy`，便于 Windows 客户端发送。"""

    with io.BytesIO() as buffer:
        np.save(buffer, np.asarray(array), allow_pickle=False)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
