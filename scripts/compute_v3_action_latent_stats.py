#!/usr/bin/env python3
"""Compute post-decoder per-channel V3 action-latent statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.v3.action import V3ActionEncoder
from models.v3.latent_codec import (
    V3LatentContract,
    file_sha256,
    load_latent_statistics,
    state_dict_sha256,
    validate_latent_contract,
)
from models.v3.stage2_runner import _configured_action_normalizer_paths
from train.common.config_loader import load_config
from train.train import _build_v2_stage1_real_loader


class ChannelMoments:
    def __init__(self, dim: int):
        self.count = 0
        self.sum = torch.zeros(dim, dtype=torch.float64)
        self.sum_sq = torch.zeros(dim, dtype=torch.float64)

    def update(self, values: torch.Tensor) -> None:
        flat = values.detach().to(device="cpu", dtype=torch.float64).reshape(-1, values.shape[-1])
        self.count += int(flat.shape[0])
        self.sum += flat.sum(dim=0)
        self.sum_sq += flat.square().sum(dim=0)

    def finalize(self, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        if self.count <= 0:
            raise ValueError("No valid V3 latent tokens were observed")
        mean = self.sum / self.count
        variance = (self.sum_sq / self.count - mean.square()).clamp_min(0.0)
        return mean.float(), torch.sqrt(variance + float(eps)).float()


def _encoder_state(checkpoint: dict) -> dict[str, torch.Tensor]:
    direct = checkpoint.get("action_encoder_state_dict")
    if isinstance(direct, dict) and direct:
        return direct
    full = checkpoint.get("model_state_dict", {})
    prefix = "encoder.action_student."
    return {key[len(prefix):]: value for key, value in full.items() if key.startswith(prefix)}


def versioned_statistics_path(
    output: str | Path,
    *,
    encoder_state_sha256: str,
    action_normalizer_sha256: dict[str, str],
) -> Path:
    """Place each statistics identity under its encoder's own directory."""

    output_path = Path(output).expanduser()
    normalizer_digest = hashlib.sha256(
        json.dumps(
            action_normalizer_sha256,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return (
        output_path.parent
        / "by_encoder"
        / encoder_state_sha256
        / f"{output_path.stem}__normalizers-{normalizer_digest[:16]}{output_path.suffix}"
    )


def _archive_existing(path: Path) -> Path | None:
    if not path.is_file():
        return None
    digest = file_sha256(path)
    archive = path.parent / "archive" / f"{path.stem}__sha256-{digest}{path.suffix}"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        shutil.copy2(path, archive)
        print(f"[latent-stats] preserved existing file: {archive}")
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train/v3_stage2_latent_flow_repa.yaml")
    parser.add_argument("--encoder-checkpoint", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--versioned-output",
        action="store_true",
        help="Store statistics below by_encoder/<encoder-state-sha256>/.",
    )
    parser.add_argument(
        "--print-output-path",
        action="store_true",
        help="Print the resolved output path and exit without reading dataset samples.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    codec_cfg = dict(dict(cfg.get("model", {})).get("latent_codec", {}))
    contract = V3LatentContract.from_mapping(codec_cfg)
    checkpoint_path = Path(args.encoder_checkpoint or codec_cfg["encoder_checkpoint"]).expanduser()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid V3 encoder checkpoint: {checkpoint_path}")
    validate_latent_contract(contract, checkpoint, source=str(checkpoint_path))

    encoder_cfg = dict(codec_cfg.get("action_encoder", {}))
    encoder_cfg["layer_aggregation"] = {
        "enabled": True,
        "last_k": contract.last_k,
        "mode": "sum",
        "normalize_each_layer": True,
        "scale": "mean",
    }
    encoder = V3ActionEncoder(encoder_cfg)
    state = _encoder_state(checkpoint)
    if not state:
        raise ValueError(f"Checkpoint contains no V3 action encoder: {checkpoint_path}")
    normalizer_hashes = {
        str(path): file_sha256(path) for path in _configured_action_normalizer_paths(cfg)
    }
    output = Path(args.output or codec_cfg["statistics_path"]).expanduser()
    if args.versioned_output:
        output = versioned_statistics_path(
            output,
            encoder_state_sha256=state_dict_sha256(state),
            action_normalizer_sha256=normalizer_hashes,
        )
    if args.print_output_path:
        print(output)
        return
    if args.check_only:
        stats_path = output
        try:
            _, _, metadata = load_latent_statistics(stats_path, contract)
        except (FileNotFoundError, TypeError, ValueError) as exc:
            print(f"[latent-stats] stale or invalid: {exc}")
            raise SystemExit(3) from exc
        expected_encoder_sha = str(metadata.get("encoder_state_sha256", ""))
        actual_encoder_sha = state_dict_sha256(state)
        expected_normalizer_hashes = dict(metadata.get("action_normalizer_sha256", {}))
        actual_normalizer_hashes = normalizer_hashes
        if expected_encoder_sha != actual_encoder_sha:
            print(
                "[latent-stats] stale encoder state: "
                f"stats={expected_encoder_sha!r} actual={actual_encoder_sha!r}"
            )
            raise SystemExit(3)
        if expected_normalizer_hashes != actual_normalizer_hashes:
            print("[latent-stats] stale action-normalizer fingerprints")
            raise SystemExit(3)
        print(f"[latent-stats] current: {stats_path}")
        return

    encoder.load_state_dict(state, strict=True)
    encoder.to(args.device).eval().requires_grad_(False)

    loader_cfg = dict(cfg)
    loader_cfg["data"] = {
        **dict(cfg.get("data", {})),
        "load_visual": False,
        "stats_action_only": True,
        "stage2_visual_shards": {
            **dict(dict(cfg.get("data", {})).get("stage2_visual_shards", {})),
            "enabled": False,
        },
        "train_loader_batch_size": args.batch_size,
    }
    loader_cfg["training"] = {**dict(cfg.get("training", {})), "batch_size": args.batch_size}
    loader = _build_v2_stage1_real_loader(
        loader_cfg,
        SimpleNamespace(dataloader_num_workers=args.num_workers),
        split="train",
        shuffle=False,
    )
    moments = ChannelMoments(contract.latent_dim)
    sample_count = 0
    with torch.no_grad():
        for batch in loader:
            action = batch["demo_action"].to(args.device, non_blocking=True)
            valid = batch["valid_mask"].to(args.device, non_blocking=True)
            latent = encoder(action, valid)
            token_valid = valid.bool().any(dim=-1)
            moments.update(latent[token_valid])
            sample_count += int(action.shape[0])
            if args.max_samples > 0 and sample_count >= args.max_samples:
                break
    mean, std = moments.finalize(args.eps)

    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_format": "dex_v3_action_latent_statistics",
        "checkpoint_version": 1,
        "latent_contract": contract.to_dict(),
        "mean": mean,
        "std": std,
        "sample_count": sample_count,
        "token_sample_count": moments.count,
        "encoder_checkpoint_identity": str(checkpoint_path.resolve()),
        "encoder_checkpoint_sha256": file_sha256(checkpoint_path),
        "encoder_state_sha256": state_dict_sha256(state),
        "action_normalizer_sha256": normalizer_hashes,
        "action_normalizer": dict(checkpoint.get("action_normalizer", {})),
        "dataset_paths": list(dict(cfg.get("data", {})).get("dataset_paths", [])),
        "eps": float(args.eps),
    }
    temporary = output.with_name(f".{output.name}.tmp")
    if temporary.exists():
        temporary.unlink()
    torch.save(payload, temporary)
    _archive_existing(output)
    temporary.replace(output)
    print(f"saved V3 latent stats: {output} samples={sample_count} tokens={moments.count}")


if __name__ == "__main__":
    main()
