"""Fail-closed preflight and preparation for reproducible DexJoCo batch evaluation."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch
import yaml

from dataset.action_preprocessing import (
    load_action_normalizer_stats,
    require_action_normalizer_stats,
    require_matching_action_normalizer_metadata,
)
from dex_runtime.linux_loacl.run_batch_eval import (
    REPO_ROOT,
    _normalize_task_names,
    _resolve_checkpoint_path,
    _resolve_path,
    _task_filters_from_training_config,
)
from infer.policy.v3_stage2 import (
    _normalizer_metadata_for_dataset,
    _read_v3_checkpoint,
    _runtime_model_config,
)
from models.v3.latent_codec import (
    V3LatentContract,
    file_sha256,
    load_latent_statistics,
    state_dict_sha256,
    validate_latent_contract,
)
from models.v3.stage2_runner import (
    _checkpoint_embedded_codec,
    _configured_action_normalizer_paths,
    _load_checkpoint,
    _prefixed_state,
    _verify_checkpoint_action_normalizers,
)
from train.common.config import validate_experiment_config
from train.common.config_loader import load_config
from scripts.compute_v3_action_latent_stats import versioned_statistics_path


class PreflightError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_config_hash(config: Mapping[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _normalizer_paths(config: Mapping[str, Any]) -> list[tuple[str, str, Path]]:
    data = dict(config.get("data", {}))
    entries = [entry for entry in data.get("dataset_paths", []) if isinstance(entry, Mapping)]
    result: list[tuple[str, str, Path]] = []
    for entry in entries:
        name = str(entry.get("name", ""))
        for role, key in (("action_normalizer", "statistics_path"), ("state_normalizer", "state_statistics_path")):
            value = entry.get(key, data.get(key))
            if not name or not value:
                raise PreflightError(f"dataset entry is missing name/{key}: {entry}")
            result.append((name, role, _resolve_path(str(value), key, must_exist=False)))
    return result


def _collect_assets(
    effective: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> tuple[dict[Path, set[str]], list[tuple[str, str, Path]]]:
    assets: dict[Path, set[str]] = defaultdict(set)
    normalizers = _normalizer_paths(effective)
    for dataset_name, role, path in normalizers:
        assets[path].add(f"{role}:{dataset_name}")

    model = dict(effective.get("model", {}))
    target = str(model.get("diffusion_target", "action_latent")).lower()
    if target != "decoder_action":
        codec = dict(model.get("latent_codec", {}))
        if bool(codec.get("use_checkpoint_embedded_codec", False)):
            codec = {}
        if codec:
            for role, key in (
                ("codec_encoder", "encoder_checkpoint"),
                ("codec_decoder", "decoder_checkpoint"),
                ("latent_statistics", "statistics_path"),
            ):
                value = codec.get(key)
                if not value:
                    raise PreflightError(
                        f"effective config is missing model.latent_codec.{key}"
                    )
                assets[_resolve_path(str(value), key, must_exist=False)].add(role)

    visual = dict(dict(runtime.get("model", {})).get("actor_visual", {}))
    if str(visual.get("feature_source", "")).lower() != "raw_video":
        raise PreflightError("verified online evaluation requires actor_visual.feature_source=raw_video")
    weights = visual.get("weights_path")
    if not weights:
        raise PreflightError("raw-video policy config is missing actor_visual.weights_path")
    assets[_resolve_path(str(weights), "actor_visual.weights_path", must_exist=False)].add(
        "visual_encoder_weights"
    )
    return assets, normalizers


def _required_assets(config: Mapping[str, Any]) -> dict[Path, str]:
    raw = config.get("required_asset_sha256")
    if not isinstance(raw, Mapping) or not raw:
        raise PreflightError("required_asset_sha256 must explicitly pin every effective external asset")
    result: dict[Path, str] = {}
    for value, digest in raw.items():
        path = _resolve_path(str(value), "required_asset_sha256", must_exist=False)
        expected = str(digest).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise PreflightError(f"invalid SHA256 for {path}: {digest!r}")
        result[path] = expected
    return result


def _gpu_cpu_affinity(gpu_id: int) -> str | None:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "topo", "-m"], text=True, stderr=subprocess.STDOUT
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    pattern = re.compile(r"(\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*)\s+\d+\s+N/A\s*$")
    for line in output.splitlines():
        if not line.startswith(f"GPU{gpu_id}"):
            continue
        match = pattern.search(line)
        return match.group(1) if match else None
    return None


def _parse_cpu_affinity(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start > end:
                raise ValueError(f"invalid descending CPU range: {part!r}")
            cpus.update(range(start, end + 1))
        else:
            cpus.add(int(part))
    return cpus


def _validate_protocol(
    batch: Mapping[str, Any],
    checkpoint_config: Mapping[str, Any],
    runtime: Mapping[str, Any],
    checkpoint: Path,
) -> None:
    simulation = dict(runtime.get("simulation", {}))
    expected_simulation = {
        "runner_mode": "v3_stage2",
        "visual_mode": "rgb",
        "proprio_space": "mano_d324",
        "action_space": "mano_d324",
    }
    mismatches = {
        key: (expected, simulation.get(key))
        for key, expected in expected_simulation.items()
        if simulation.get(key) != expected
    }
    if mismatches:
        raise PreflightError(f"unsafe policy simulation profile: {mismatches}")

    for key, expected in (
        ("device", "cuda"),
        ("mujoco_gl", "egl"),
        ("execution_mode", "strict_rtc"),
    ):
        if str(batch.get(key, "")).lower() != expected:
            raise PreflightError(f"{key} must be {expected!r}, got {batch.get(key)!r}")
    for key in ("use_amp",):
        if not bool(batch.get(key, False)):
            raise PreflightError(f"{key} must be true for verified evaluation")
    for key in (
        "zero_proprio",
        "trust_legacy_checkpoint_normalizer",
        "allow_mismatched_checkpoint_normalizer",
    ):
        if bool(batch.get(key, False)):
            raise PreflightError(f"{key} must be false for verified evaluation")

    data = dict(checkpoint_config.get("data", {}))
    temporal = dict(data.get("temporal_sampling", {}))
    trained_action_hz = float(temporal.get("action_fps", 0))
    controller_hz = float(batch.get("controller_hz", 0))
    policy_hz = float(batch.get("policy_hz", 0))
    if trained_action_hz <= 0 or controller_hz != trained_action_hz or policy_hz != trained_action_hz:
        raise PreflightError(
            "controller_hz and policy_hz must equal checkpoint action_fps: "
            f"controller={controller_hz}, policy={policy_hz}, checkpoint={trained_action_hz}"
        )

    trained_tasks = _task_filters_from_training_config(checkpoint_config)
    configured_tasks = _normalize_task_names(batch.get("tasks"))
    if not configured_tasks:
        raise PreflightError("verified evaluation requires an explicit tasks list")
    if configured_tasks != trained_tasks:
        raise PreflightError(
            f"task list does not exactly match checkpoint training tasks: "
            f"batch={configured_tasks}, checkpoint={trained_tasks}"
        )

    demo_path = _resolve_path(str(batch.get("demo_path", "")), "demo_path")
    dataset_paths = {
        _resolve_path(str(entry["path"]), "checkpoint dataset path")
        for entry in data.get("dataset_paths", [])
        if isinstance(entry, Mapping) and entry.get("path")
    }
    if dataset_paths != {demo_path}:
        raise PreflightError(
            f"demo_path does not exactly match checkpoint dataset path: "
            f"batch={demo_path}, checkpoint={sorted(map(str, dataset_paths))}"
        )

    gpu_ids = [int(value) for value in batch.get("gpu_ids", [])]
    if not gpu_ids:
        raise PreflightError("verified evaluation requires explicit gpu_ids")
    affinity = str(batch.get("cpu_affinity", "")).strip()
    if len(gpu_ids) == 1:
        expected_affinity = _gpu_cpu_affinity(gpu_ids[0])
        if expected_affinity:
            try:
                configured_cpus = _parse_cpu_affinity(affinity)
                numa_cpus = _parse_cpu_affinity(expected_affinity)
            except ValueError as exc:
                raise PreflightError(f"invalid cpu_affinity {affinity!r}: {exc}") from exc
            if not configured_cpus or not configured_cpus.issubset(numa_cpus):
                raise PreflightError(
                    f"cpu_affinity must be a non-empty subset of GPU {gpu_ids[0]} "
                    f"NUMA CPUs: configured={affinity!r}, NUMA CPUs={expected_affinity!r}"
                )


def _write_checkpoint_config(config: Mapping[str, Any], checkpoint: Path) -> Path:
    root = REPO_ROOT / "runtime" / "verified_eval"
    root.mkdir(parents=True, exist_ok=True)
    digest = _canonical_config_hash(config)[:16]
    path = root / f"{checkpoint.parent.name}_{checkpoint.stem}_{digest}.yaml"
    path.write_text(yaml.safe_dump(dict(config), sort_keys=False), encoding="utf-8")
    return path


def _run(command: list[str]) -> None:
    print("command:", " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def _prepare_missing(
    checkpoint_config: Mapping[str, Any],
    checkpoint_path: Path,
    assets: Mapping[Path, set[str]],
    normalizers: list[tuple[str, str, Path]],
    required: Mapping[Path, str],
) -> None:
    missing_normalizers = [path for _, _, path in normalizers if not path.is_file()]
    config_path = _write_checkpoint_config(checkpoint_config, checkpoint_path)
    if missing_normalizers:
        for path in missing_normalizers:
            if path not in required:
                raise PreflightError(f"cannot safely regenerate unpinned normalizer: {path}")
        _run(
            [
                sys.executable,
                "-u",
                "scripts/prepare_v2_normalizers.py",
                "--config",
                str(config_path),
                "--mode",
                "auto",
                "--split",
                "all",
            ]
        )


def _verify_normalizers(
    checkpoint: Mapping[str, Any],
    normalizers: list[tuple[str, str, Path]],
) -> None:
    for dataset_name, role, path in normalizers:
        stats = load_action_normalizer_stats(path)
        require_action_normalizer_stats(stats, representation="absolute_d324", stats_path=path)
        if role == "action_normalizer":
            metadata = _normalizer_metadata_for_dataset(
                checkpoint.get("action_normalizer"), dataset_name
            )

            require_matching_action_normalizer_metadata(
                stats,
                metadata,
                context=f"verified evaluation dataset={dataset_name}",
            )
def _verify_latent_binding(
    effective: Mapping[str, Any],
    checkpoint: Mapping[str, Any] | None = None,
) -> bool:
    """Verify codec provenance; return True when checkpoint-embedded codec is used."""

    model = dict(effective.get("model", {}))
    if str(model.get("diffusion_target", "action_latent")).lower() == "decoder_action":
        return False
    codec = dict(model.get("latent_codec", {}))
    contract = V3LatentContract.from_mapping(codec)
    encoder_value = codec["encoder_checkpoint"]
    decoder_value = codec["decoder_checkpoint"]
    encoder_path = Path(encoder_value).expanduser()
    decoder_path = Path(decoder_value).expanduser()
    missing_paths = [
        path for path in (encoder_path, decoder_path) if not path.is_file()
    ]
    if missing_paths:
        if checkpoint is None:
            _load_checkpoint(missing_paths[0])
        assert checkpoint is not None
        _checkpoint_embedded_codec(checkpoint, effective, contract)
        return True

    encoder_path, encoder_checkpoint = _load_checkpoint(encoder_value)
    decoder_path, decoder_checkpoint = _load_checkpoint(decoder_value)
    validate_latent_contract(contract, encoder_checkpoint, source=str(encoder_path))
    validate_latent_contract(contract, decoder_checkpoint, source=str(decoder_path))
    _verify_checkpoint_action_normalizers(
        effective, encoder_checkpoint, context="verified V3 encoder checkpoint"
    )
    if decoder_path.resolve() != encoder_path.resolve():
        _verify_checkpoint_action_normalizers(
            effective, decoder_checkpoint, context="verified V3 decoder checkpoint"
        )

    encoder_state = encoder_checkpoint.get("action_encoder_state_dict")
    if not isinstance(encoder_state, Mapping):
        encoder_state = _prefixed_state(
            encoder_checkpoint, "encoder.action_student.", "action_student."
        )
    paired_state = decoder_checkpoint.get("action_encoder_state_dict")
    if not isinstance(paired_state, Mapping):
        paired_state = _prefixed_state(
            decoder_checkpoint, "encoder.action_student.", "action_student."
        )
    if not encoder_state or not paired_state:
        raise PreflightError("codec checkpoints do not contain paired action encoder states")
    encoder_sha = state_dict_sha256(encoder_state)
    paired_sha = state_dict_sha256(paired_state)
    if encoder_sha != paired_sha:
        raise PreflightError(
            f"codec encoder/decoder pairing mismatch: encoder={encoder_sha}, decoder={paired_sha}"
        )

    _, _, metadata = load_latent_statistics(codec["statistics_path"], contract)
    expected_encoder_sha = str(metadata.get("encoder_state_sha256", ""))
    if expected_encoder_sha != encoder_sha:
        raise PreflightError(
            "latent statistics use a different encoder state: "
            f"stats={expected_encoder_sha!r}, codec={encoder_sha!r}"
        )
    normalizer_paths = _configured_action_normalizer_paths(effective)
    expected_normalizers = dict(metadata.get("action_normalizer_sha256", {}))
    actual_normalizers = {str(path): file_sha256(path) for path in normalizer_paths}
    if expected_normalizers != actual_normalizers:
        raise PreflightError(
            "latent statistics action-normalizer binding mismatch: "
            f"stats={expected_normalizers}, effective={actual_normalizers}"
        )
    return False


def _ensure_latent_statistics(
    checkpoint: Mapping[str, Any],
    checkpoint_config: Mapping[str, Any],
    effective: Mapping[str, Any],
    checkpoint_path: Path,
    required: dict[Path, str],
    superseded_pins: set[Path],
    *,
    prepare_missing: bool,
) -> tuple[dict[str, Any], dict[str, Any], Path | None]:
    model = dict(effective.get("model", {}))
    codec = dict(model.get("latent_codec", {}))
    original_path = _resolve_path(
        str(codec["statistics_path"]), "statistics_path", must_exist=False
    )
    try:
        use_embedded_codec = _verify_latent_binding(effective, checkpoint)
        if use_embedded_codec:
            derived_checkpoint_config = deepcopy(dict(checkpoint_config))
            derived_effective = deepcopy(dict(effective))
            for derived in (derived_checkpoint_config, derived_effective):
                derived.setdefault("model", {}).setdefault("latent_codec", {})[
                    "use_checkpoint_embedded_codec"
                ] = True
            for key in ("encoder_checkpoint", "decoder_checkpoint", "statistics_path"):
                value = codec.get(key)
                if value:
                    superseded_pins.add(
                        _resolve_path(str(value), key, must_exist=False)
                    )
            print(
                "[verified-eval] external Stage-1 codec missing; verified complete "
                "checkpoint-embedded codec, latent stats, contract, and normalizer",
                flush=True,
            )
            return derived_checkpoint_config, derived_effective, None
        return deepcopy(dict(checkpoint_config)), deepcopy(dict(effective)), None
    except (FileNotFoundError, ValueError, PreflightError) as exc:
        message = str(exc)
        if "latent statistics" not in message and str(original_path) not in message:
            raise
        if not prepare_missing:
            raise PreflightError(message) from exc
        print(f"[verified-eval] latent statistics require regeneration: {message}", flush=True)

    encoder_path, encoder_checkpoint = _load_checkpoint(codec["encoder_checkpoint"])
    encoder_state = encoder_checkpoint.get("action_encoder_state_dict")
    if not isinstance(encoder_state, Mapping):
        encoder_state = _prefixed_state(
            encoder_checkpoint, "encoder.action_student.", "action_student."
        )
    if not encoder_state:
        raise PreflightError(f"codec has no action encoder state: {encoder_path}")
    normalizer_hashes = {
        str(path): file_sha256(path)
        for path in _configured_action_normalizer_paths(effective)
    }
    versioned_path = versioned_statistics_path(
        original_path,
        encoder_state_sha256=state_dict_sha256(encoder_state),
        action_normalizer_sha256=normalizer_hashes,
    ).resolve()

    derived_checkpoint_config = deepcopy(dict(checkpoint_config))
    derived_checkpoint_config.setdefault("model", {}).setdefault("latent_codec", {})[
        "statistics_path"
    ] = str(versioned_path)
    derived_config_path = _write_checkpoint_config(derived_checkpoint_config, checkpoint_path)
    check_command = [
        sys.executable,
        "-u",
        "scripts/compute_v3_action_latent_stats.py",
        "--config",
        str(derived_config_path),
        "--output",
        str(versioned_path),
        "--check-only",
    ]
    check = subprocess.run(check_command, cwd=REPO_ROOT, check=False)
    if check.returncode == 3:
        _run(
            [
                sys.executable,
                "-u",
                "scripts/compute_v3_action_latent_stats.py",
                "--config",
                str(derived_config_path),
                "--output",
                str(versioned_path),
                "--device",
                "cuda",
            ]
        )
    elif check.returncode != 0:
        raise PreflightError(
            f"latent statistics check failed unexpectedly with exit={check.returncode}"
        )

    derived_effective = deepcopy(dict(effective))
    derived_effective.setdefault("model", {}).setdefault("latent_codec", {})[
        "statistics_path"
    ] = str(versioned_path)
    _verify_latent_binding(derived_effective)
    bound_stats = checkpoint.get("latent_statistics")
    if isinstance(bound_stats, Mapping) and bound_stats.get("file_sha256"):
        expected_file_sha = str(bound_stats["file_sha256"])
        actual_file_sha = _sha256(versioned_path)
        if actual_file_sha != expected_file_sha:
            raise PreflightError(
                "regenerated latent statistics do not match the statistics used for "
                f"training: expected={expected_file_sha}, actual={actual_file_sha}"
            )
    superseded_pins.add(original_path)
    required[versioned_path] = _sha256(versioned_path)
    print(
        f"[verified-eval] selected encoder-specific latent statistics: {versioned_path}",
        flush=True,
    )
    return derived_checkpoint_config, derived_effective, versioned_path


def _probe_model(
    policy_config: Path,
    checkpoint: Path,
    device: str,
    latent_stats_path: Path | None = None,
) -> None:
    from infer.policy import create_policy_backend
    from infer.policy.base import PolicyBackendConfig

    print(f"[verified-eval] loading model probe on {device}: {checkpoint}", flush=True)
    probe_device = torch.device(device)
    if probe_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(probe_device)
    backend = create_policy_backend(
        PolicyBackendConfig(
            mode="v3_stage2",
            device=device,
            config_path=str(policy_config),
            checkpoint_path=str(checkpoint),
            latent_stats_path=(str(latent_stats_path) if latent_stats_path else None),
            use_amp=True,
            allow_missing_action_normalizer_metadata=False,
            allow_mismatched_action_normalizer_metadata=False,
        )
    )
    health = backend.health()
    if health.mode != "v3_stage2" or health.action_dim != 324 or not health.rtc_supported:
        raise PreflightError(f"unexpected model health contract: {health}")
    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[verified-eval] model probe passed: {health}", flush=True)


def verify(
    batch: dict[str, Any],
    *,
    prepare_missing: bool,
    probe_model: bool,
) -> dict[str, Any]:
    checkpoints = batch.get("checkpoint_path")
    values = [checkpoints] if isinstance(checkpoints, str) else list(checkpoints or [])
    if not values:
        raise PreflightError("checkpoint_path is empty")

    policy_config = _resolve_path(str(batch.get("policy_config", "")), "policy_config")
    runtime = load_config(policy_config)
    required = _required_assets(batch)
    gpu_ids = [int(value) for value in batch.get("gpu_ids", [])]
    verified_models: list[dict[str, Any]] = []
    latent_stats_paths: dict[str, str] = {}
    superseded_pins: set[Path] = set()
    effective_union: dict[Path, set[str]] = defaultdict(set)

    for index, value in enumerate(values):
        checkpoint_path = _resolve_checkpoint_path(str(value))
        checkpoint = _read_v3_checkpoint(checkpoint_path)
        checkpoint_config = checkpoint.get("config")
        if not isinstance(checkpoint_config, Mapping):
            raise PreflightError(f"checkpoint has no embedded training config: {checkpoint_path}")
        validate_experiment_config(checkpoint_config)
        _validate_protocol(batch, checkpoint_config, runtime, checkpoint_path)
        effective = _runtime_model_config(runtime, checkpoint_config)
        assets, normalizers = _collect_assets(effective, runtime)
        if prepare_missing:
            _prepare_missing(
                checkpoint_config,
                checkpoint_path,
                assets,
                normalizers,
                required,
            )
        _verify_normalizers(checkpoint, normalizers)
        derived_config, effective, latent_stats_path = _ensure_latent_statistics(
            checkpoint,
            checkpoint_config,
            effective,
            checkpoint_path,
            required,
            superseded_pins,
            prepare_missing=prepare_missing,
        )
        assets, normalizers = _collect_assets(effective, runtime)
        for path, roles in assets.items():
            effective_union[path].update(roles)
        if latent_stats_path is not None:
            latent_stats_paths[str(checkpoint_path)] = str(latent_stats_path)

        if probe_model:
            gpu = gpu_ids[index % len(gpu_ids)]
            _probe_model(
                policy_config,
                checkpoint_path,
                f"cuda:{gpu}",
                latent_stats_path,
            )

        checkpoint_digest = _sha256(checkpoint_path)
        verified_models.append(
            {
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_digest,
                "embedded_config_sha256": _canonical_config_hash(checkpoint_config),
                "effective_config_sha256": _canonical_config_hash(derived_config),
                "latent_stats_path": (
                    str(latent_stats_path) if latent_stats_path is not None else None
                ),
            }
        )

    actual_paths = set(effective_union)
    required_paths = set(required)
    missing_pins = actual_paths - required_paths
    unused_pins = required_paths - actual_paths - superseded_pins
    if missing_pins or unused_pins:
        raise PreflightError(
            "required_asset_sha256 must exactly match effective assets; "
            f"missing_pins={sorted(map(str, missing_pins))}, "
            f"unused_pins={sorted(map(str, unused_pins))}"
        )

    verified_assets: dict[str, dict[str, Any]] = {}
    for path in sorted(actual_paths):
        if not path.is_file():
            raise PreflightError(f"effective asset does not exist: {path}")
        actual = _sha256(path)
        expected = required[path]
        if actual != expected:
            raise PreflightError(
                f"effective asset SHA256 mismatch: {path}; expected={expected}, actual={actual}"
            )
        verified_assets[str(path)] = {
            "roles": sorted(effective_union[path]),
            "sha256": actual,
        }
        print(f"[verified-eval] verified {','.join(sorted(effective_union[path]))}: {path}")

    resolved = dict(batch)
    locked_assets = {str(path): data["sha256"] for path, data in verified_assets.items()}
    for model in verified_models:
        locked_assets[model["checkpoint"]] = model["checkpoint_sha256"]
    resolved["checkpoint_path"] = [model["checkpoint"] for model in verified_models]
    resolved["policy_config"] = str(policy_config)
    if latent_stats_paths:
        resolved["latent_stats_paths"] = latent_stats_paths
    resolved["required_asset_sha256"] = locked_assets
    resolved["verified_preflight"] = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "models": verified_models,
        "effective_assets": verified_assets,
    }
    return resolved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--prepare-missing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--probe-model", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    batch = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    if not isinstance(batch, dict):
        raise PreflightError(f"batch config must be a mapping: {args.config}")
    resolved = verify(
        batch,
        prepare_missing=bool(args.prepare_missing),
        probe_model=bool(args.probe_model),
    )
    output = args.output_config.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    print(f"[verified-eval] VERIFIED config written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
