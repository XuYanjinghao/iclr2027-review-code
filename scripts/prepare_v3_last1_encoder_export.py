#!/usr/bin/env python3
"""Derive a K=1 encoder export from an existing frozen V3 action tower."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from collections.abc import Mapping

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.v3.action import D324_ANATOMICAL_GROUPS, V3ActionEncoder
from models.v3.latent_codec import V3LatentContract
from train.common.config_loader import load_config


def _encoder_state(checkpoint: Mapping) -> dict[str, torch.Tensor]:
    direct = checkpoint.get("action_encoder_state_dict")
    if isinstance(direct, Mapping) and direct:
        return dict(direct)
    full = checkpoint.get("model_state_dict", {})
    if not isinstance(full, Mapping):
        return {}
    prefix = "encoder.action_student."
    return {
        key[len(prefix):]: value
        for key, value in full.items()
        if str(key).startswith(prefix)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="K=1 V3 Stage-2 config")
    parser.add_argument("--source-codec", required=True, help="Existing codec providing tower weights")
    parser.add_argument("--output", required=True, help="K=1 encoder-only export path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    codec_cfg = dict(dict(cfg.get("model", {})).get("latent_codec", {}))
    contract = V3LatentContract.from_mapping(codec_cfg)
    if contract.last_k != 1:
        raise ValueError(f"K=1 bootstrap requires last_k=1, got {contract.last_k}")

    source_path = Path(args.source_codec).expanduser()
    if not source_path.is_file():
        raise FileNotFoundError(f"Source V3 codec does not exist: {source_path}")
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    if not isinstance(source, Mapping):
        raise ValueError(f"Invalid source V3 codec: {source_path}")
    state = _encoder_state(source)
    if not state:
        raise ValueError(f"Source codec contains no action encoder state: {source_path}")

    encoder_cfg = dict(codec_cfg.get("action_encoder", {}))
    encoder_cfg.update({
        "depth": contract.encoder_depth,
        "embed_dim": contract.latent_dim,
        "horizon": contract.token_count,
        "layer_aggregation": {
            "enabled": True,
            "last_k": 1,
            "mode": "sum",
            "normalize_each_layer": True,
            "scale": "mean",
        },
    })
    encoder = V3ActionEncoder(encoder_cfg)
    encoder.load_state_dict(state, strict=True)

    payload = {
        "checkpoint_format": "dex_v3_action_encoder",
        "checkpoint_version": 2,
        "representation_version": contract.representation_version,
        "shape_contract": {
            "input": [contract.token_count, int(encoder.action_dim)],
            "latent": [contract.token_count, contract.latent_dim],
        },
        "latent_definition": encoder.latent_definition,
        "d324_schema": source.get("d324_schema") or {
            "semantic": "absolute_d324",
            "group_order": [name for name, _ in D324_ANATOMICAL_GROUPS],
            "groups": [
                {"name": name, "indices": list(indices), "dimension": len(indices)}
                for name, indices in D324_ANATOMICAL_GROUPS
            ],
        },
        "action_encoder_state_dict": state,
        "action_normalizer": dict(source.get("action_normalizer", {})),
        "bootstrap_source_codec": str(source_path.resolve()),
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"saved K=1 encoder export: {output}")


if __name__ == "__main__":
    main()
