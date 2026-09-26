#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from real_robot_deploy.config import load_config, resolve_path


def check_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label}: {path}")
    print(f"[ok] {label}: {path}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest(root: Path) -> None:
    manifest_path = root / "artifacts/manifest.json"
    check_file(manifest_path, "artifact manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks = {
        "deployed_checkpoint_sha256": root / "artifacts/stage2_checkpoint.pth",
        "vjepa_weights_sha256": root / "artifacts/vjepa2_weights.pth",
        "latent_stats_sha256": root / "artifacts/latent_statistics.pt",
        "stage2_config_sha256": root / "artifacts/stage2_config.yaml",
    }
    for key, path in checks.items():
        check_file(path, key)
        expected = str(manifest.get(key, ""))
        actual = file_sha256(path)
        if not expected or actual != expected:
            raise RuntimeError(
                f"artifact hash mismatch for {path}: expected={expected!r}, actual={actual!r}"
            )
        print(f"[ok] {key}: {actual}")
    copied_stats = manifest.get("copied_stats", {})
    if not isinstance(copied_stats, dict) or not copied_stats:
        raise RuntimeError("artifact manifest has no copied normalizer hashes")
    for label, record in copied_stats.items():
        if not isinstance(record, dict) or not record.get("path") or not record.get("sha256"):
            raise RuntimeError(f"invalid copied_stats manifest entry: {label}={record!r}")
        path = root / str(record["path"])
        check_file(path, f"copied_stats.{label}")
        actual = file_sha256(path)
        expected = str(record["sha256"])
        if actual != expected:
            raise RuntimeError(
                f"normalizer hash mismatch for {path}: expected={expected}, actual={actual}"
            )
        print(f"[ok] copied_stats.{label}.sha256: {actual}")


def main() -> None:
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description="Offline single-PC deployment checks")
    parser.add_argument("--config", default=str(ROOT / "configs/deployment.yaml"))
    parser.add_argument("--load-model", action="store_true")
    parser.add_argument("--check-cameras", action="store_true")
    parser.add_argument("--skip-manifest", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if not args.skip_manifest:
        verify_manifest(ROOT)
    model = config["model"]
    for key in ("config_path", "checkpoint_path", "latent_stats_path"):
        check_file(resolve_path(config, model[key]), f"model.{key}")
    runtime = resolve_path(config, model["runtime_source_root"])
    check_file(runtime / "infer/policy/v3_stage2.py", "bundled inference source")
    calibration_path = resolve_path(config, config["robot"]["calibration_path"])
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    scene = resolve_path(config, calibration["scene_model"]["path"])
    check_file(scene, "MuJoCo scene")
    digest = hashlib.sha256(scene.read_bytes()).hexdigest()
    if digest != calibration["scene_model"]["sha256"]:
        raise RuntimeError(f"scene hash mismatch: {digest}")
    print("[ok] MuJoCo scene SHA256")
    for relative, expected in calibration["scene_model"].get("included_xml_sha256", {}).items():
        included = resolve_path(config, relative)
        if not included.is_relative_to(ROOT):
            raise RuntimeError(f"MuJoCo include outside package: {relative}")
        check_file(included, f"MuJoCo include {relative}")
        actual = hashlib.sha256(included.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"MuJoCo include hash mismatch: {relative}")
        print(f"[ok] MuJoCo include SHA256: {relative}")

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; this deployment is not ready for local inference")
    print(f"[ok] CUDA: {torch.cuda.get_device_name(0)}")
    if args.load_model:
        from real_robot_deploy.local_policy import LocalStage2Policy
        policy = LocalStage2Policy(config)
        print(f"[ok] model loaded: {policy.backend.health()}")
    if args.check_cameras:
        from real_robot_deploy.cameras import RealSenseRig
        with RealSenseRig(config["cameras"]) as cameras:
            images, diagnostics = cameras.capture()
        print(f"[ok] cameras: {[image.shape for image in images]} {diagnostics}")
    print("PREFLIGHT PASSED")


if __name__ == "__main__":
    main()
