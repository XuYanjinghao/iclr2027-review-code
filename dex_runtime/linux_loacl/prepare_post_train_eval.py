#!/usr/bin/env python3
"""Build a checkpoint-specific verified evaluation config after Stage-2 training."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch
import yaml

from dex_runtime.linux_loacl.run_batch_eval import _task_filters_from_training_config
from dex_runtime.linux_loacl.verified_batch_eval import (
    _collect_assets,
    _gpu_cpu_affinity,
    _sha256,
)
from infer.policy.v3_stage2 import _runtime_model_config
from train.common.config import validate_experiment_config
from train.common.config_loader import load_config


REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def select_policy_config(checkpoint_config: Mapping[str, Any]) -> Path:
    """Select only the deployment profile; checkpoint architecture stays authoritative."""

    experiment = dict(checkpoint_config.get("experiment", {}))
    if experiment.get("stage") != "v3_stage2_latent_flow":
        raise ValueError(
            "automatic post-train evaluation currently supports v3_stage2_latent_flow"
        )
    model = dict(checkpoint_config.get("model", {}))
    target = str(model.get("diffusion_target", "action_latent")).lower()
    tasks = _task_filters_from_training_config(checkpoint_config)
    if target in {"decoder_action", "raw_action"}:
        relative = (
            "infer/configs/"
            "v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached_"
            "raw_action_target_raw_video.yaml"
        )
    elif target == "action_latent" and tasks == ("pick_bucket",):
        weights = dict(dict(checkpoint_config.get("training", {})).get("loss_weights", {}))
        has_decoded_loss = float(weights.get("decode", 0.0)) > 0.0 or float(
            weights.get("smooth", 0.0)
        ) > 0.0
        relative = (
            "infer/configs/v3_stage2_latent_flow_repa_cached_pick_bucket_"
            + ("decode_loss_raw_video.yaml" if has_decoded_loss else "raw_video.yaml")
        )
    elif target == "action_latent":
        relative = (
            "infer/configs/"
            "v3_stage2_latent_flow_repa_randobj_decode_loss_raw_video.yaml"
        )
    else:
        raise ValueError(
            f"no automatic verified-eval policy profile for diffusion_target={target!r}; "
            "pass --policy-config explicitly"
        )
    path = _resolve(relative)
    if not path.is_file():
        raise FileNotFoundError(f"selected policy config does not exist: {path}")
    return path


def _parse_gpu_ids(value: str) -> list[int]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("--gpu-ids must contain at least one physical GPU index")
    gpu_ids = [int(item) for item in values]
    if any(item < 0 for item in gpu_ids) or len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError("--gpu-ids must contain unique non-negative indices")
    return gpu_ids


def build_config(
    *,
    checkpoint_path: Path,
    template_path: Path,
    policy_config_path: Path | None,
    gpu_ids: list[int],
    expected_step: int,
    batch_name: str | None,
    max_parallel_evaluations: int | None,
) -> dict[str, Any]:
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False, mmap=True
    )
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"invalid checkpoint payload: {checkpoint_path}")
    actual_step = int(checkpoint.get("global_step", -1))
    if actual_step != expected_step:
        raise ValueError(
            f"post-train evaluation requires global_step={expected_step}, got {actual_step}"
        )
    checkpoint_config = checkpoint.get("config")
    if not isinstance(checkpoint_config, Mapping):
        raise ValueError("checkpoint has no embedded training config")
    validate_experiment_config(checkpoint_config)

    policy_was_explicit = policy_config_path is not None
    policy_config_path = policy_config_path or select_policy_config(checkpoint_config)
    runtime_config = load_config(policy_config_path)
    effective = _runtime_model_config(runtime_config, checkpoint_config)
    assets, _ = _collect_assets(effective, runtime_config)
    missing = [path for path in assets if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "cannot lock missing evaluation assets: " + ", ".join(map(str, missing))
        )

    template = yaml.safe_load(template_path.read_text(encoding="utf-8-sig"))
    if not isinstance(template, dict):
        raise ValueError(f"evaluation template must be a mapping: {template_path}")
    tasks = list(_task_filters_from_training_config(checkpoint_config))
    if not tasks:
        raise ValueError("checkpoint embedded config has no explicit task_filter")

    result = dict(template)
    result["checkpoint_path"] = [str(checkpoint_path)]
    result["max_parallel_checkpoints"] = 1
    result["gpu_ids"] = list(gpu_ids)
    result["evaluation_gpu_ids"] = list(gpu_ids)
    result["policy_config"] = str(policy_config_path)
    result["tasks"] = tasks
    result["required_asset_sha256"] = {
        str(path): _sha256(path) for path in sorted(assets)
    }
    if batch_name:
        result["batch_name"] = batch_name
    if max_parallel_evaluations is None:
        result["max_parallel_evaluations"] = min(
            int(result.get("max_parallel_evaluations", 1)), 6 * len(gpu_ids)
        )
    else:
        if max_parallel_evaluations <= 0:
            raise ValueError("--max-parallel-evaluations must be positive")
        result["max_parallel_evaluations"] = max_parallel_evaluations

    existing_affinity = result.get("evaluation_cpu_affinity", {}) or {}
    normalized_affinity = {int(key): str(value) for key, value in existing_affinity.items()}
    selected_affinity: dict[int, str] = {}
    for gpu_id in gpu_ids:
        affinity = normalized_affinity.get(gpu_id) or _gpu_cpu_affinity(gpu_id)
        if affinity:
            selected_affinity[gpu_id] = affinity
    result["evaluation_cpu_affinity"] = selected_affinity
    if len(gpu_ids) == 1 and gpu_ids[0] in selected_affinity:
        result["cpu_affinity"] = selected_affinity[gpu_ids[0]]

    result["post_train_eval"] = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_global_step": actual_step,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "template": str(template_path),
        "policy_config_selection": "explicit" if policy_was_explicit else "automatic",
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy-config", type=Path)
    parser.add_argument("--gpu-ids", required=True, help="Physical GPU IDs, comma-separated")
    parser.add_argument("--expected-step", type=int, default=120000)
    parser.add_argument("--batch-name")
    parser.add_argument("--max-parallel-evaluations", type=int)
    args = parser.parse_args()

    checkpoint = _resolve(args.checkpoint)
    template = _resolve(args.template)
    policy = _resolve(args.policy_config) if args.policy_config else None
    for label, path in (("checkpoint", checkpoint), ("template", template)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    if policy is not None and not policy.is_file():
        raise FileNotFoundError(f"policy config does not exist: {policy}")
    output = _resolve(args.output)
    result = build_config(
        checkpoint_path=checkpoint,
        template_path=template,
        policy_config_path=policy,
        gpu_ids=_parse_gpu_ids(args.gpu_ids),
        expected_step=args.expected_step,
        batch_name=args.batch_name,
        max_parallel_evaluations=args.max_parallel_evaluations,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(yaml.safe_dump(result, sort_keys=False), encoding="utf-8")
    temporary.replace(output)
    print(f"[post-train-eval] checkpoint-specific config: {output}")
    print(f"[post-train-eval] policy config: {result['policy_config']}")
    print(f"[post-train-eval] GPU IDs: {result['evaluation_gpu_ids']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

