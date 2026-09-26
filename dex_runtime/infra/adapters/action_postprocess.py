"""Server-side action postprocessing hooks.

The default bridge returns model-space actions unchanged. Platform-specific
limit, smoothing, IK, and safety filtering should live in the Isaac or robot
client unless a deployment explicitly moves that responsibility server-side.
"""

from __future__ import annotations

import numpy as np


def passthrough_action(action: np.ndarray) -> np.ndarray:
    return np.asarray(action, dtype=np.float32)

