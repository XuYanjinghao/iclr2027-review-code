"""Transport-side proprioception decoding helpers."""

from __future__ import annotations

from typing import Optional

import numpy as np


def as_float32_vector(values: list[float] | np.ndarray, *, target_dim: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if target_dim is None:
        return arr
    if arr.size < target_dim:
        arr = np.pad(arr, (0, target_dim - arr.size))
    elif arr.size > target_dim:
        arr = arr[:target_dim]
    return arr.astype(np.float32, copy=False)
