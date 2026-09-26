from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from .config import PACKAGE_ROOT, resolve_path


def activate_runtime_source(config: dict[str, Any]) -> Path:
    """Put the bundled Dex source tree first on sys.path."""
    configured = config.get("model", {}).get("runtime_source_root", "runtime_src")
    root = resolve_path(config, configured)
    if not (root / "infer" / "policy" / "v3_stage2.py").is_file():
        raise FileNotFoundError(
            f"missing bundled Stage2 runtime at {root}; run scripts/build_transfer_bundle.py"
        )
    value = str(root)
    if value not in sys.path:
        sys.path.insert(0, value)
    return root


def activate_vendor() -> Path:
    root = PACKAGE_ROOT / "vendor" / "iiwa_py"
    value = str(root)
    if value not in sys.path:
        sys.path.insert(0, value)
    return root
