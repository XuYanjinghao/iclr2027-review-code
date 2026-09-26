#!/usr/bin/env python
"""Materialize the cache-producer config for a standalone latent DP run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from dataset.latent_dp_cache_config import resolve_latent_dp_precompute_config  # noqa: E402
from train.common.config_loader import load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--output-dir",
        default="outputs/dexjoco_dp_t_native44_latent_noise/cache_pipeline",
    )
    args = parser.parse_args()
    training_cfg = load_config(args.config)
    producer, namespace = resolve_latent_dp_precompute_config(
        training_cfg,
        project_root=PROJECT_ROOT,
    )
    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"resolved_{namespace}.yaml"
    producer.setdefault("runtime", {})["config_path"] = str(output_path.resolve())
    output_path.write_text(
        yaml.safe_dump(producer, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    metadata_path = output_dir / f"resolved_{namespace}.json"
    metadata_path.write_text(
        json.dumps(
            {
                "namespace": namespace,
                "source_training_config": str(Path(args.config).expanduser().resolve()),
                "resolved_config": str(output_path.resolve()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(output_path.resolve())


if __name__ == "__main__":
    main()
