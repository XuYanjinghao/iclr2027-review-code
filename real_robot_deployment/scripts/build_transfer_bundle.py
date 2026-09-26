#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DEFAULT = ROOT.parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_file(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def resolve(source_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (source_root / path).resolve()


def load_flattened_config(source_root: Path, config_path: Path) -> dict:
    """Load ``extends`` before making the config portable.

    A copied leaf YAML cannot resolve its training-server-only parent config.
    Keep this import local so ``--help`` also works outside the source tree.
    """
    source_value = str(source_root)
    if source_value not in sys.path:
        sys.path.insert(0, source_value)
    from train.common.config_loader import load_config

    loaded = load_config(config_path)
    if not isinstance(loaded, dict):
        raise ValueError(f"Stage2 config is not a mapping: {config_path}")
    flattened = deepcopy(loaded)
    flattened.pop("extends", None)
    return flattened


def main() -> None:
    parser = argparse.ArgumentParser(description="Make this directory self-contained for the control PC")
    parser.add_argument("--source-root", default=str(SOURCE_DEFAULT))
    parser.add_argument("--stage2-config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--latent-stats", required=True)
    parser.add_argument("--vjepa-repo", required=True)
    parser.add_argument("--vjepa-weights", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    source_root = Path(args.source_root).resolve()
    runtime_destination = ROOT / "runtime_src"
    if runtime_destination.exists():
        if not args.force:
            raise RuntimeError(f"{runtime_destination} already exists; pass --force to rebuild")
        shutil.rmtree(runtime_destination)
    runtime_destination.mkdir()
    for name in ("infer", "models", "dataset", "train"):
        source = source_root / name
        if source.exists():
            shutil.copytree(
                source, runtime_destination / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
    # infer.policy.v3_stage2 imports two shared helpers from v2_stage2; that
    # module transitively imports this lightweight adapter.  Copy only the
    # import-compatible files, not the 170 MiB DexJoCo simulator/assets tree.
    for relative in (
        Path("dex_runtime/__init__.py"),
        Path("dex_runtime/windows_local/__init__.py"),
        Path("dex_runtime/windows_local/d324_adapter.py"),
    ):
        source = source_root / relative
        if source.is_file():
            copy_file(source, runtime_destination / relative)

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    source_config_path = resolve(source_root, args.stage2_config)
    stage2 = load_flattened_config(source_root, source_config_path)

    visual = stage2.setdefault("model", {}).setdefault("actor_visual", {})
    vjepa_repo_destination = artifacts / "vjepa2"
    if vjepa_repo_destination.exists():
        shutil.rmtree(vjepa_repo_destination)
    shutil.copytree(Path(args.vjepa_repo).resolve(), vjepa_repo_destination, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    vjepa_weights_destination = artifacts / "vjepa2_weights.pth"
    copy_file(Path(args.vjepa_weights).resolve(), vjepa_weights_destination)
    # The V-JEPA loader interprets these paths from the deployment process cwd,
    # which LocalStage2Policy pins to the portable deployment root.
    visual["repo_path"] = "artifacts/vjepa2"
    visual["weights_path"] = "artifacts/vjepa2_weights.pth"
    visual["feature_source"] = "raw_video"
    stage2.setdefault("simulation", {}).setdefault("deployment", {})[
        "inference_only"
    ] = True
    stage2.setdefault("data", {}).setdefault("stage2_visual_shards", {})[
        "enabled"
    ] = False

    copied_stats: dict[str, dict[str, str]] = {}
    entries = stage2.get("data", {}).get("dataset_paths", [])
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        for key in ("statistics_path", "state_statistics_path"):
            value = entry.get(key)
            if not value:
                continue
            source = resolve(source_root, str(value))
            destination = artifacts / f"dataset_{index}_{key}{source.suffix}"
            copy_file(source, destination)
            entry[key] = f"../artifacts/{destination.name}"
            copied_stats[f"{index}.{key}"] = {
                "path": f"artifacts/{destination.name}",
                "sha256": sha256(destination),
            }
    if entries:
        data_cfg = stage2.setdefault("data", {})
        if entries[0].get("statistics_path"):
            data_cfg["statistics_path"] = entries[0]["statistics_path"]
        if entries[0].get("state_statistics_path"):
            data_cfg["state_statistics_path"] = entries[0]["state_statistics_path"]

    latent_source = Path(args.latent_stats).resolve()
    latent_destination = artifacts / "latent_statistics.pt"
    copy_file(latent_source, latent_destination)
    stage2.setdefault("model", {}).setdefault("latent_codec", {})["statistics_path"] = "../artifacts/latent_statistics.pt"
    deploy_config_path = artifacts / "stage2_config.yaml"
    deploy_config_path.write_text(yaml.safe_dump(stage2, sort_keys=False), encoding="utf-8")

    # V3 takes architecture/data from the checkpoint and only deployment visual I/O
    # from the runtime YAML. Rewrite only path-bearing checkpoint config fields.
    checkpoint_source = Path(args.checkpoint).resolve()
    payload = torch.load(checkpoint_source, map_location="cpu", weights_only=False)
    if payload.get("stage") != "v3_stage2_latent_flow":
        raise ValueError(f"not a V3 Stage2 checkpoint: {payload.get('stage')!r}")
    checkpoint_config = deepcopy(payload.get("config"))
    if not isinstance(checkpoint_config, dict):
        raise ValueError("checkpoint has no embedded config")
    checkpoint_config["data"] = stage2["data"]
    checkpoint_config.setdefault("model", {})["actor_visual"] = visual
    checkpoint_config["model"].setdefault("latent_codec", {})["statistics_path"] = "../artifacts/latent_statistics.pt"
    checkpoint_config.setdefault("simulation", {}).setdefault("deployment", {})[
        "inference_only"
    ] = True
    payload["config"] = checkpoint_config
    checkpoint_destination = artifacts / "stage2_checkpoint.pth"
    torch.save(payload, checkpoint_destination)

    deployment_path = ROOT / "configs/deployment.yaml"
    deployment = yaml.safe_load(deployment_path.read_text(encoding="utf-8"))
    deployment["model"].update({
        "runtime_source_root": "runtime_src",
        "config_path": "artifacts/stage2_config.yaml",
        "checkpoint_path": "artifacts/stage2_checkpoint.pth",
        "latent_stats_path": "artifacts/latent_statistics.pt",
    })
    if entries and entries[0].get("statistics_path"):
        deployment["model"]["action_stats_path"] = str(entries[0]["statistics_path"]).removeprefix("../")
    deployment_path.write_text(yaml.safe_dump(deployment, sort_keys=False), encoding="utf-8")

    manifest = {
        "source_checkpoint": str(checkpoint_source),
        "source_checkpoint_sha256": sha256(checkpoint_source),
        "deployed_checkpoint_sha256": sha256(checkpoint_destination),
        "vjepa_weights_sha256": sha256(vjepa_weights_destination),
        "latent_stats_sha256": sha256(latent_destination),
        "stage2_config_sha256": sha256(deploy_config_path),
        "copied_stats": copied_stats,
    }
    (artifacts / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"bundle ready: {ROOT}")


if __name__ == "__main__":
    main()
