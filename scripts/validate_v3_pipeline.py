#!/usr/bin/env python
"""Fail-fast validation for the V3 one-click training pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.temporal_sampling import normalize_temporal_sampling_config  # noqa: E402
from scripts.precompute_vjepa_features import _load_precompute_config  # noqa: E402
from train.common.config import load_config, validate_experiment_config  # noqa: E402


def _normalize_dtype(value: Any) -> str:
    normalized = str(value).strip().lower().replace("torch.", "")
    aliases = {"fp16": "float16", "half": "float16", "bf16": "bfloat16"}
    return aliases.get(normalized, normalized)


def _require_equal(name: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ValueError(f"V3 pipeline contract mismatch: {name}={actual!r}, expected {expected!r}")


def validate_pipeline(train_cfg: Mapping[str, Any], precompute_cfg: Mapping[str, Any]) -> str:
    validate_experiment_config(train_cfg)
    experiment = dict(train_cfg.get("experiment", {}))
    _require_equal("experiment.method", experiment.get("method"), "v3_action_representation")
    _require_equal("experiment.stage", experiment.get("stage"), "v3_stage1_pretrain")

    common = dict(train_cfg.get("common", {}))
    data = dict(train_cfg.get("data", {}))
    encoder = dict(dict(train_cfg.get("model", {})).get("v3_encoder", {}))
    visual = dict(encoder.get("visual", {}))
    action = dict(encoder.get("action", {}))
    identity = dict(visual.get("v3_cache_identity", {}))
    temporal = normalize_temporal_sampling_config(data.get("temporal_sampling"))
    source = str(visual.get("feature_source", "raw_video"))

    _require_equal("common.image_size", int(common.get("image_size", 0)), 384)
    _require_equal("visual.image_size", int(visual.get("image_size", 0)), 384)
    _require_equal("visual.patch_size", int(visual.get("patch_size", 0)), 16)
    _require_equal("visual.tubelet_size", int(visual.get("tubelet_size", 0)), 2)
    _require_equal("visual.output_dim", int(visual.get("output_dim", 0)), 1024)
    _require_equal(
        "visual.layer_aggregation.enabled",
        bool(dict(visual.get("layer_aggregation", {})).get("enabled", False)),
        False,
    )
    _require_equal("action.frame_rate", int(action.get("frame_rate", 0)), 30)
    _require_equal("action.output_layer", str(action.get("output_layer", "final")).lower(), "final")
    action_aggregation = dict(action.get("layer_aggregation", {}))
    _require_equal("action.layer_aggregation.enabled", bool(action_aggregation.get("enabled", False)), True)
    action_last_k = int(action_aggregation.get("last_k", 0))
    if not 1 <= action_last_k <= int(action.get("depth", 0)):
        raise ValueError("action.layer_aggregation.last_k must be in [1, action.depth]")
    _require_equal("action.layer_aggregation.mode", str(action_aggregation.get("mode", "")).lower(), "sum")
    _require_equal("data.camera_names", list(data.get("camera_names", [])), ["first_person"])

    loss_weights = dict(dict(train_cfg.get("training", {})).get("loss_weights", {}))
    if float(loss_weights.get("siglip", 1.0)) == 0.0:
        _require_equal("data.load_visual", bool(data.get("load_visual", True)), False)
        return "action_only"

    if source == "raw_video":
        if bool(dict(data.get("visual_feature_cache", {})).get("enabled", False)):
            raise ValueError("raw-video V3 training must not enable visual_feature_cache")
        return source
    if source not in {"precomputed", "dense_cache"}:
        raise ValueError(f"Unsupported V3 visual feature_source: {source!r}")

    cache = dict(data.get("visual_feature_cache", {}))
    if not bool(cache.get("enabled", False)):
        raise ValueError("cached V3 training requires data.visual_feature_cache.enabled=true")
    _require_equal("visual_feature_cache.format", str(cache.get("format", "")).lower(), "dense")
    _require_equal("visual_feature_cache.strict_metadata", bool(cache.get("strict_metadata", False)), True)
    _require_equal("precompute.feature_formats", list(precompute_cfg.get("feature_formats", [])), ["dense"])

    expected_identity = {
        "representation_version": "dexterous_mapping_v3_dense_visual_final_layer_v1",
        "video_fps": float(temporal["video_fps"]),
        "window_frames": int(temporal["max_video_frames"]),
        "tubelet_size": int(visual["tubelet_size"]),
        "spatial_grid": int(visual["image_size"]) // int(visual["patch_size"]),
        "output_dim": int(visual["output_dim"]),
        "dtype": _normalize_dtype(precompute_cfg.get("dtype", "float16")),
        "camera": "first_person",
    }
    for key, expected in expected_identity.items():
        actual = identity.get(key)
        if key == "video_fps" and actual is not None:
            actual = float(actual)
        elif key in {"window_frames", "tubelet_size", "spatial_grid", "output_dim"} and actual is not None:
            actual = int(actual)
        elif key == "dtype" and actual is not None:
            actual = _normalize_dtype(actual)
        _require_equal(f"visual.v3_cache_identity.{key}", actual, expected)
    return source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate V3 training/cache pipeline contracts")
    parser.add_argument("--config", required=True)
    parser.add_argument("--precompute-config", required=True)
    parser.add_argument("--print-feature-source", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_cfg = load_config(args.config)
    precompute_cfg = _load_precompute_config(Path(args.precompute_config))
    source = validate_pipeline(train_cfg, precompute_cfg)
    if args.print_feature_source:
        print(source)
    else:
        print(f"[v3-pipeline] PASS: feature_source={source}")


if __name__ == "__main__":
    main()
