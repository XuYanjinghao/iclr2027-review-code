"""Lightweight recursive YAML config inheritance shared by training tools."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


def deep_merge_config(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings; scalars and lists are replaced by the override."""
    merged = dict(base)
    for key, value in override.items():
        if key == "extends":
            continue
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_config_recursive(path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if path in stack:
        chain = " -> ".join(str(item) for item in (*stack, path))
        raise ValueError(f"Config extends cycle detected: {chain}")
    if not path.is_file():
        raise FileNotFoundError(f"Config file does not exist: {path}")

    with path.open("r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")

    extends = cfg.get("extends")
    if not extends:
        return cfg
    if not isinstance(extends, (str, list, tuple)):
        raise TypeError(f"Config extends must be a path or list of paths: {path}")

    base_paths = extends if isinstance(extends, (list, tuple)) else [extends]
    merged: dict[str, Any] = {}
    for base_path_value in base_paths:
        if not isinstance(base_path_value, (str, Path)):
            raise TypeError(f"Config extends entries must be paths: {path}")
        base_path = Path(base_path_value).expanduser()
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        merged = deep_merge_config(
            merged,
            _load_config_recursive(base_path, (*stack, path)),
        )
    return deep_merge_config(merged, cfg)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a fully resolved config, following relative ``extends`` recursively."""
    return _load_config_recursive(Path(path), ())
