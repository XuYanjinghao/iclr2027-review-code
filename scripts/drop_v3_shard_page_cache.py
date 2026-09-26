#!/usr/bin/env python3
"""Evict clean pages belonging to one V3 shard archive.

This is a targeted recovery tool for shared training cgroups.  Unlike the
global ``drop_caches`` sysctl, it does not evict unrelated files and does not
modify shard contents.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _manifest_paths(root: Path) -> list[Path]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    layout = str(manifest.get("storage_layout", "self_contained_v1"))
    paths: list[Path] = []
    if layout == "self_contained_v1":
        for item in manifest["shards"]:
            relative = item.get("path", item.get("data_path"))
            if relative is None:
                raise ValueError("Shard manifest entry has neither path nor data_path")
            paths.append(root / str(relative))
    elif layout == "factorized_visual_action_v1":
        visual_root = root / str(manifest.get("visual_root", "."))
        action_root = root / str(manifest.get("action_root", "."))
        for item in manifest["shards"]:
            paths.append(visual_root / str(item["visual_path"]))
            paths.append(action_root / str(item["action_path"]))
    else:
        raise ValueError(f"Unsupported V3 shard storage layout: {layout!r}")
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing shard file: {missing[0]}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Drop clean page-cache pages for a V3 shard archive only."
    )
    parser.add_argument("root", type=Path, help="Directory containing manifest.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    paths = _manifest_paths(root)
    total_bytes = sum(path.stat().st_size for path in paths)
    if args.dry_run:
        print(f"archive={root} files={len(paths)} bytes={total_bytes} dry_run=true")
        return
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        raise RuntimeError("This platform does not provide POSIX_FADV_DONTNEED")
    for path in paths:
        descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)
    print(f"archive={root} files={len(paths)} bytes_advised={total_bytes}")


if __name__ == "__main__":
    main()
