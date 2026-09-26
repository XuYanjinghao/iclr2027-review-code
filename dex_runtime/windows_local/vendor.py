"""Import helpers for vendored DexJoCo runtime packages."""

from __future__ import annotations

import sys
from pathlib import Path


def vendored_sim_root() -> Path:
    return Path(__file__).resolve().parents[1] / "third_party" / "dexjoco_sim"


def ensure_vendored_dexjoco() -> Path:
    root = vendored_sim_root()
    if not (root / "dexjoco").is_dir():
        raise FileNotFoundError(f"vendored DexJoCo package not found: {root}")
    root_str = str(root)
    if sys.path[:1] != [root_str]:
        try:
            sys.path.remove(root_str)
        except ValueError:
            pass
        sys.path.insert(0, root_str)
    return root
