#!/usr/bin/env python
"""Patch existing V-JEPA feature cache metadata without recomputing features."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.vjepa_feature_cache import stable_json_hash
from scripts.precompute_vjepa_features import build_manifest_record


def _load_manifest_splits(manifest_path: Path) -> dict[str, str]:
    if not manifest_path.exists():
        return {}
    splits: dict[str, str] = {}
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            cache_path = record.get("cache_path")
            if cache_path:
                splits[str(Path(cache_path).expanduser().resolve())] = str(record.get("split", ""))
    return splits


def _compact_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().cpu().clone().contiguous()


def _trim_to_camera_count(
    features: torch.Tensor,
    camera_valid: torch.Tensor,
    *,
    max_cameras: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    camera_valid = torch.as_tensor(camera_valid, dtype=torch.bool).reshape(-1)
    if features.dim() != 4:
        raise ValueError(f"features must be [V,T,P,D], got {tuple(features.shape)}")
    if int(camera_valid.numel()) != int(features.shape[0]):
        raise ValueError(
            "camera_valid_mask length must match features camera dimension, "
            f"got {camera_valid.numel()} vs {features.shape[0]}"
        )
    if features.shape[0] <= max_cameras:
        return features, camera_valid
    tail_valid = camera_valid[max_cameras:]
    if bool(tail_valid.any()):
        raise ValueError(
            "cannot trim valid camera slots beyond target camera count: "
            f"features V={features.shape[0]}, target={max_cameras}, valid={camera_valid.tolist()}"
        )
    return features[:max_cameras], camera_valid[:max_cameras]


def _patch_payload_metadata(
    payload: Mapping[str, Any],
    *,
    camera_names: list[str],
) -> tuple[dict[str, Any], bool]:
    if "features" not in payload:
        raise ValueError("cache payload missing 'features'")
    features = payload["features"]
    if not isinstance(features, torch.Tensor):
        raise ValueError("cache payload 'features' must be a tensor")

    old_camera_valid = payload.get("camera_valid_mask")
    if old_camera_valid is None:
        old_camera_valid = torch.ones(features.shape[0], dtype=torch.bool)
    features, camera_valid = _trim_to_camera_count(
        features,
        old_camera_valid,
        max_cameras=len(camera_names),
    )
    features = _compact_cpu_tensor(features)
    camera_valid = _compact_cpu_tensor(camera_valid)

    metadata = dict(payload.get("metadata", {}))
    before = {
        "camera_names": metadata.get("camera_names"),
        "camera_storage": metadata.get("camera_storage"),
        "metadata_hash": metadata.get("metadata_hash"),
        "feature_shape": metadata.get("feature_shape"),
    }
    metadata["camera_names"] = list(camera_names)
    metadata["feature_shape"] = [int(dim) for dim in features.shape]
    metadata["feature_dtype"] = str(features.dtype).replace("torch.", "")
    metadata["camera_storage"] = {
        "mode": "right_trim_invalid_tail",
        "configured_camera_count": int(len(camera_names)),
        "stored_camera_count": int(features.shape[0]),
        "trimmed_trailing_slots": max(0, int(len(camera_names)) - int(features.shape[0])),
    }
    metadata["metadata_hash"] = stable_json_hash(
        {key: value for key, value in metadata.items() if key != "metadata_hash"}
    )

    updated = dict(payload)
    updated["features"] = features
    updated["camera_valid_mask"] = camera_valid
    updated["metadata"] = metadata
    after = {
        "camera_names": metadata.get("camera_names"),
        "camera_storage": metadata.get("camera_storage"),
        "metadata_hash": metadata.get("metadata_hash"),
        "feature_shape": metadata.get("feature_shape"),
    }
    return updated, before != after


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(dict(payload), tmp_path)
    os.replace(tmp_path, path)


def patch_cache(
    cache_dir: Path,
    *,
    feature_format: str,
    camera_names: list[str],
    dry_run: bool,
) -> None:
    feature_dir = cache_dir / feature_format
    paths = sorted(feature_dir.glob("*/episode_*.pt"))
    manifest_path = cache_dir / "manifest.jsonl"
    splits = _load_manifest_splits(manifest_path)
    manifest_records: list[dict[str, Any]] = []

    scanned = 0
    changed = 0
    for path in paths:
        payload = torch.load(path, map_location="cpu")
        patched, did_change = _patch_payload_metadata(payload, camera_names=camera_names)
        metadata = dict(patched["metadata"])
        split = splits.get(str(path.resolve()), "")
        manifest_records.append(
            build_manifest_record(
                split=split,
                cache_path=path.resolve(),
                metadata=metadata,
                feature_format=feature_format,
            )
        )
        scanned += 1
        changed += int(did_change)
        if not dry_run and did_change:
            _atomic_torch_save(patched, path)

    if not dry_run:
        tmp_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
        with tmp_manifest.open("w", encoding="utf-8") as f:
            for record in manifest_records:
                f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(tmp_manifest, manifest_path)

    print(
        "patched V-JEPA cache metadata: "
        f"cache_dir={cache_dir}, format={feature_format}, files={scanned}, "
        f"changed={changed}, dry_run={dry_run}, camera_names={camera_names}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, help="V-JEPA cache directory containing pooled/ and manifest.jsonl")
    parser.add_argument("--format", default="pooled", choices=["pooled", "unpooled"])
    parser.add_argument(
        "--camera-names",
        nargs="+",
        default=["first_person", "wrist_left", "wrist_right"],
        help="Target camera_names metadata.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    patch_cache(
        Path(args.cache_dir).expanduser().resolve(),
        feature_format=str(args.format),
        camera_names=[str(name) for name in args.camera_names],
        dry_run=bool(args.dry_run),
    )


if __name__ == "__main__":
    main()
