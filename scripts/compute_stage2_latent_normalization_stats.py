#!/usr/bin/env python3
"""Compute RAE-style position-wise statistics from Stage-1 window caches."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import torch


STATISTICS_FORMAT = "dex_v2_rae_latent_stats_v1"


def _manifest_cache_paths(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if str(record.get("role")) != "window":
                continue
            cache_path = Path(record["cache_path"]).expanduser().resolve()
            if cache_path.is_file():
                yield cache_path


def compute_statistics(
    cache_paths: Iterable[Path],
    *,
    max_samples: int | None = None,
    expected_stage1_fingerprint: str | None = None,
    expected_visual_fingerprint: str | None = None,
) -> dict[str, Any]:
    total: torch.Tensor | None = None
    total_sq: torch.Tensor | None = None
    latent_shape: tuple[int, int] | None = None
    sample_count = 0
    stage1_fingerprints: set[str] = set()
    visual_fingerprints: set[str] = set()
    skipped_mismatch_count = 0

    for cache_path in cache_paths:
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        metadata = dict(payload.get("metadata", {}))
        stage1_fingerprint = str(metadata.get("stage1_checkpoint_fingerprint", ""))
        visual_fingerprint = str(metadata.get("visual_encoder_fingerprint", ""))
        if expected_stage1_fingerprint and stage1_fingerprint != expected_stage1_fingerprint:
            skipped_mismatch_count += 1
            continue
        if expected_visual_fingerprint and visual_fingerprint != expected_visual_fingerprint:
            skipped_mismatch_count += 1
            continue
        if metadata.get("stage1_checkpoint_fingerprint"):
            stage1_fingerprints.add(stage1_fingerprint)
        if metadata.get("visual_encoder_fingerprint"):
            visual_fingerprints.add(visual_fingerprint)
        latent = payload["target_fused_tokens"].to(dtype=torch.float64)
        if latent.ndim != 2:
            raise ValueError(
                f"target_fused_tokens must be [tokens, dim], got {tuple(latent.shape)}"
            )
        current_shape = (int(latent.shape[0]), int(latent.shape[1]))
        if latent_shape is None:
            latent_shape = current_shape
            total = torch.zeros(latent_shape, dtype=torch.float64)
            total_sq = torch.zeros_like(total)
        elif current_shape != latent_shape:
            raise ValueError(
                f"inconsistent target latent shape: {current_shape} != {latent_shape}"
            )
        total += latent
        total_sq += latent.square()
        sample_count += 1
        if max_samples is not None and sample_count >= max_samples:
            break

    if sample_count == 0 or total is None or total_sq is None or latent_shape is None:
        raise RuntimeError("no Stage-1 window latents were found in the supplied manifests")
    if len(stage1_fingerprints) > 1 or len(visual_fingerprints) > 1:
        raise ValueError(
            "normalization inputs mix incompatible encoder caches: "
            f"stage1={sorted(stage1_fingerprints)}, visual={sorted(visual_fingerprints)}"
        )

    mean = total / sample_count
    variance = (total_sq / sample_count - mean.square()).clamp_min(0.0)
    return {
        "format": STATISTICS_FORMAT,
        "normalization": "rae_positionwise_standard",
        "latent_shape": list(latent_shape),
        "sample_count": sample_count,
        "skipped_mismatch_count": skipped_mismatch_count,
        "stage1_checkpoint_fingerprint": next(iter(stage1_fingerprints), None),
        "visual_encoder_fingerprint": next(iter(visual_fingerprints), None),
        "mean": mean.float(),
        "var": variance.float(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        action="append",
        help="Stage-1 train manifest.jsonl; repeat to combine dataset roots",
    )
    parser.add_argument(
        "--cache-dir",
        action="append",
        help="Directory containing window .pt files; repeat to combine roots",
    )
    parser.add_argument("--output", required=True, help="Output .pt statistics path")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--expected-stage1-fingerprint", default=None)
    parser.add_argument("--expected-visual-fingerprint", default=None)
    args = parser.parse_args()

    manifests = [Path(value).expanduser().resolve() for value in (args.manifest or [])]
    cache_dirs = [Path(value).expanduser().resolve() for value in (args.cache_dir or [])]
    if not manifests and not cache_dirs:
        parser.error("at least one --manifest or --cache-dir is required")
    missing = [str(path) for path in manifests if not path.is_file()]
    missing.extend(str(path) for path in cache_dirs if not path.is_dir())
    if missing:
        raise FileNotFoundError(f"latent manifests do not exist: {missing}")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")

    cache_paths = []
    for manifest in manifests:
        cache_paths.extend(_manifest_cache_paths(manifest))
    for cache_dir in cache_dirs:
        cache_paths.extend(sorted(cache_dir.rglob("*.pt")))
    statistics = compute_statistics(
        cache_paths,
        max_samples=args.max_samples,
        expected_stage1_fingerprint=args.expected_stage1_fingerprint,
        expected_visual_fingerprint=args.expected_visual_fingerprint,
    )
    statistics["manifest_paths"] = [str(path) for path in manifests]
    statistics["manifest_sha256"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in manifests
    }
    statistics["cache_dirs"] = [str(path) for path in cache_dirs]
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(statistics, output)
    print(
        f"saved {statistics['normalization']} statistics to {output}: "
        f"samples={statistics['sample_count']}, shape={tuple(statistics['latent_shape'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
