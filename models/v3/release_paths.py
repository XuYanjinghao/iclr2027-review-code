"""Resolve portable weight-bundle paths without weakening checkpoint validation."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path


def find_release_root(path):
    path = Path(path).expanduser().resolve()
    for parent in (path.parent, *path.parents):
        manifest = parent / "manifest.json"
        if not manifest.is_file():
            continue
        try:
            if json.loads(manifest.read_text()).get("format") == "arpg_anonymous_weight_release_v1":
                return parent
        except (OSError, ValueError, AttributeError):
            continue
    return None


def resolve_metadata(value, root):
    if root is None:
        return value
    if isinstance(value, dict):
        return {resolve_metadata(k, root): resolve_metadata(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_metadata(v, root) for v in value]
    if isinstance(value, tuple):
        return tuple(resolve_metadata(v, root) for v in value)
    if isinstance(value, str) and value.startswith(("assets/", "main_encoder/")):
        path = (root / value).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Release asset path escapes its bundle")
        return str(path)
    return value


def resolve_config(config, source_path):
    root = find_release_root(source_path)
    if root is None:
        return config
    cfg = resolve_metadata(deepcopy(config), root)
    visual = cfg["model"]["actor_visual"]
    if os.environ.get("ARPG_RELEASE_FEATURES_ONLY") == "1":
        visual["feature_source"] = "precomputed"
        return cfg
    repo = Path(os.environ.get("ARPG_VJEPA_REPO", str(root / "third_party/vjepa2"))).expanduser().resolve()
    weights = os.environ.get("ARPG_VJEPA_WEIGHTS")
    if not repo.is_dir() or not weights or not Path(weights).expanduser().is_file():
        raise FileNotFoundError(
            "RGB inference requires ARPG_VJEPA_WEIGHTS pointing to the V-JEPA2.1 ViT-L16 384 weights. "
            "The weight bundle includes matching source; ARPG_VJEPA_REPO can override it. "
            "ARPG_RELEASE_FEATURES_ONLY=1 is only for precomputed visual features."
        )
    visual.update(feature_source="raw_video", repo_path=str(repo), weights_path=str(Path(weights).expanduser().resolve()))
    return cfg


def prepare_checkpoint(payload, source_path):
    root = find_release_root(source_path)
    if root is None:
        return payload
    out = dict(payload)
    out["config"] = resolve_config(out["config"], source_path)
    for name in ("action_normalizer", "latent_statistics"):
        if name in out:
            out[name] = resolve_metadata(out[name], root)
    return out
