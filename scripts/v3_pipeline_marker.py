#!/usr/bin/env python3
"""Content-addressed completion markers for expensive V3 pipeline preflights."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
MARKER_VERSION = "v3-pipeline-marker-v1"
STAGE_CODE = {
    "cache": (
        "scripts/precompute_vjepa_features.py",
        "dataset/global_episode_index.py",
        "dataset/lerobot_dataset.py",
        "dataset/task_lerobot_dataset.py",
        "dataset/temporal_sampling.py",
        "dataset/vjepa_feature_cache.py",
    ),
    "smoke": (
        "scripts/preflight_v3_data.py",
        "train/train.py",
        "dataset/global_episode_index.py",
        "dataset/lerobot_dataset.py",
        "dataset/task_lerobot_dataset.py",
    ),
    "dry-run": (
        "train/train.py",
        "models/v3/runner.py",
        "models/v3/encoder.py",
        "models/v3/action.py",
        "models/v3/ibot.py",
        "models/v3/alignment.py",
    ),
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _load_config(path: Path, seen: set[Path] | None = None) -> tuple[dict[str, Any], list[Path]]:
    path = path.resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ValueError(f"cyclic config inheritance: {path}")
    seen.add(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = payload.pop("extends", None)
    files = [path]
    if parent:
        parent_path = Path(str(parent))
        if not parent_path.suffix:
            parent_path = parent_path.with_suffix(".yaml")
        if not parent_path.is_absolute():
            parent_path = path.parent / parent_path
        base, parent_files = _load_config(parent_path, seen)
        payload = _deep_merge(base, payload)
        files = parent_files + files
    return payload, files


def _hash_file(digest: "hashlib._Hash", path: Path) -> None:
    digest.update(str(path.resolve()).encode("utf-8"))
    digest.update(b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)


def _signature(path: Path) -> list[int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return [int(stat.st_size), int(stat.st_mtime_ns)]


def _dataset_task_ids(root: Path) -> list[str]:
    metadata_path = root / "dataset_meta.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        tasks = metadata.get("task_list") or []
        if tasks:
            return [str(item["task_id"] if isinstance(item, dict) else item) for item in tasks]
    except (OSError, ValueError, KeyError):
        pass
    try:
        return sorted(
            entry.name
            for entry in os.scandir(root)
            if entry.is_dir() and (
                entry.name.startswith("task_")
                or (Path(entry.path) / "meta" / "info.json").is_file()
            )
        )
    except OSError:
        return []


def _dataset_fingerprint(config: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for raw in dict(config.get("data", {})).get("dataset_paths", []):
        entry = dict(raw) if isinstance(raw, dict) else {"path": raw}
        if not bool(entry.get("enabled", True)):
            continue
        root = Path(str(entry.get("path", ""))).expanduser()
        if not root.is_absolute():
            root = (REPO_ROOT / root).resolve()
        tasks = _dataset_task_ids(root)
        digest = hashlib.sha256()
        for task_id in tasks:
            task = root / task_id
            signature = [
                task_id,
                _signature(task / "episode_index_cache.json"),
                _signature(task / "meta" / "info.json"),
            ]
            digest.update(json.dumps(signature, separators=(",", ":")).encode("utf-8"))
        result.append(
            {
                "root": str(root),
                "dataset_meta": _signature(root / "dataset_meta.json"),
                "task_count": len(tasks),
                "task_sources_sha256": digest.hexdigest(),
            }
        )
    return result


def _normalizer_fingerprint(config: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for raw in dict(config.get("data", {})).get("dataset_paths", []):
        entry = dict(raw) if isinstance(raw, dict) else {}
        value = entry.get("statistics_path")
        if not value:
            continue
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = (REPO_ROOT / path).resolve()
        result.append({"path": str(path), "signature": _signature(path)})
    return result


def _fingerprint(
    stage: str,
    config_path: Path,
    precompute_path: Path | None,
) -> tuple[str, dict[str, Any]]:
    config, config_files = _load_config(config_path)
    digest = hashlib.sha256()
    digest.update(MARKER_VERSION.encode("ascii"))
    digest.update(stage.encode("ascii"))
    for path in config_files:
        _hash_file(digest, path)
    precompute_files: list[Path] = []
    if precompute_path is not None:
        _, precompute_files = _load_config(precompute_path)
        for path in precompute_files:
            _hash_file(digest, path)
    for relative in STAGE_CODE[stage]:
        path = REPO_ROOT / relative
        if path.is_file():
            _hash_file(digest, path)
    datasets = _dataset_fingerprint(config) if stage in {"cache", "smoke"} else []
    normalizers = _normalizer_fingerprint(config) if stage in {"cache", "smoke"} else []
    digest.update(json.dumps(datasets, sort_keys=True, separators=(",", ":")).encode())
    digest.update(json.dumps(normalizers, sort_keys=True, separators=(",", ":")).encode())
    details = {
        "version": MARKER_VERSION,
        "stage": stage,
        "config": str(config_path.resolve()),
        "config_files": [str(path) for path in config_files],
        "precompute_files": [str(path) for path in precompute_files],
        "datasets": datasets,
        "normalizers": normalizers,
        "fingerprint": digest.hexdigest(),
    }
    return digest.hexdigest(), details


def _marker_path(marker_dir: Path, stage: str, config_path: Path) -> Path:
    key = hashlib.sha256(str(config_path.resolve()).encode("utf-8")).hexdigest()[:16]
    return marker_dir / f"{config_path.stem}-{key}-{stage}.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "write"])
    parser.add_argument("--stage", required=True, choices=sorted(STAGE_CODE))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--precompute-config", type=Path)
    parser.add_argument("--marker-dir", type=Path, default=REPO_ROOT / "runtime/v3_pipeline_markers")
    args = parser.parse_args()
    fingerprint, details = _fingerprint(args.stage, args.config, args.precompute_config)
    marker_path = _marker_path(args.marker_dir, args.stage, args.config)
    if args.command == "check":
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"[v3-marker] MISS stage={args.stage}: no valid marker")
            return 3
        if marker.get("fingerprint") != fingerprint:
            print(f"[v3-marker] MISS stage={args.stage}: inputs changed")
            return 3
        print(f"[v3-marker] HIT stage={args.stage}: {fingerprint[:12]}")
        return 0

    marker_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{marker_path.name}.", dir=marker_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(details, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
        os.replace(temporary_name, marker_path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
    print(f"[v3-marker] WRITE stage={args.stage}: {fingerprint[:12]} -> {marker_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
