"""Linux-native batch launcher equivalent to the Windows PowerShell workflow."""

from __future__ import annotations

from dex_runtime.egl_device import egl_device_id

import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("batch_eval_config.yaml")
KNOWN_RAND_OBJ_TASKS = (
    "click_mouse",
    "fold_glasses",
    "hammer_nail",
    "pick_bucket",
    "pinch_tongs",
    "water_plant",
)
ALLOWED_CONFIG_SETS = {"rand_obj", "rand_full", "multi_task", "ipad_reasoning"}
ALLOWED_TEST_MODES = {"standard", "formal", "formal_seed0"}
FORMAL_EVALUATION_SEEDS = (0, 1, 2)
FORMAL_EPISODES_PER_SEED = 50


@dataclass(frozen=True)
class EvaluationPlan:
    checkpoint: Path
    run_name: str
    policy_config: Path
    task_names: tuple[str, ...]
    task_configs: tuple[Path, ...]
    batch_name: str
    batch_dir: Path
    latent_stats_path: Path | None = None


def _resolve_path(value: str, field: str, *, must_exist: bool = True) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    if must_exist and not path.exists():
        raise ValueError(f"{field} does not exist: {path}")
    return path


def _required(config: dict[str, Any], key: str) -> Any:
    value = config.get(key)
    if value is None or value == "" or value == []:
        raise ValueError(f"Required config field is missing or empty: {key}")
    return value


def _resolve_checkpoint_path(value: str) -> Path:
    """Resolve a checkpoint file or the highest-step checkpoint under a directory."""

    path = _resolve_path(value, "checkpoint_path")
    if path.is_file():
        return path
    if not path.is_dir():
        raise ValueError(f"checkpoint_path must be a file or directory: {path}")
    candidates = [candidate for candidate in path.rglob("*.pth") if candidate.is_file()]
    if not candidates:
        raise ValueError(f"checkpoint_path directory contains no .pth files: {path}")

    def rank(candidate: Path) -> tuple[int, int, str]:
        match = re.search(r"(?:^|_)step_(\d+)(?:\D|$)", candidate.stem)
        step = int(match.group(1)) if match else -1
        return step, candidate.stat().st_mtime_ns, candidate.as_posix()

    selected = max(candidates, key=rank)
    print(f"Resolved checkpoint directory {path} -> {selected}", flush=True)
    return selected


def _automatic_tasks(run_name: str) -> tuple[str, ...]:
    matches = tuple(
        task
        for task in KNOWN_RAND_OBJ_TASKS
        if f"_randobj_{task}" in run_name.lower()
    )
    if len(matches) > 1:
        raise ValueError(
            f"Checkpoint directory matches multiple tasks: {', '.join(matches)}"
        )
    return matches or KNOWN_RAND_OBJ_TASKS


def _normalize_task_names(value: Any) -> tuple[str, ...]:
    """Normalize an explicit task list; empty/auto means checkpoint inference."""

    if value is None or value == "" or value == []:
        return ()
    if isinstance(value, str):
        stripped = value.strip()
        return () if not stripped or stripped.lower() == "auto" else (stripped,)
    if not isinstance(value, (list, tuple)):
        raise ValueError("tasks must be 'auto', a task name, or a list of task names")
    names = tuple(
        str(task).strip()
        for task in value
        if str(task).strip() and str(task).strip().lower() != "auto"
    )
    if len(names) != len(value):
        raise ValueError("tasks cannot mix 'auto' or empty values with task names")
    return names


def _task_filters_from_training_config(config: Mapping[str, Any]) -> tuple[str, ...]:
    """Extract the task filters persisted in a training checkpoint config."""

    filters: list[Any] = []
    for section_name in ("data", "dataset"):
        section = config.get(section_name)
        if not isinstance(section, Mapping):
            continue
        filters.append(section.get("task_filter"))
        for group in list(section.get("dataset_groups", []) or []):
            if not isinstance(group, Mapping):
                continue
            filters.append(group.get("task_filter"))
            for entry in list(group.get("dataset_paths", group.get("paths", [])) or []):
                if isinstance(entry, Mapping):
                    filters.append(entry.get("task_filter"))
        for entry in list(section.get("dataset_paths", []) or []):
            if isinstance(entry, Mapping):
                filters.append(entry.get("task_filter"))

    task_names: list[str] = []
    for value in filters:
        if isinstance(value, str):
            values = [value]
        elif isinstance(value, (list, tuple)):
            values = value
        else:
            continue
        for task in values:
            name = str(task).strip()
            if name and name.lower() != "auto" and name not in task_names:
                task_names.append(name)
    return tuple(task_names)


def _checkpoint_tasks(
    checkpoint_path: Path,
    run_name: str,
    *,
    allow_name_fallback: bool = True,
) -> tuple[str, ...]:
    """Read training tasks without materializing checkpoint tensors in memory."""

    try:
        import torch

        checkpoint = torch.load(
            checkpoint_path,
            map_location="meta",
            weights_only=True,
        )
        training_config = (
            checkpoint.get("config") if isinstance(checkpoint, Mapping) else None
        )
        if isinstance(training_config, Mapping):
            task_names = _task_filters_from_training_config(training_config)
            if task_names:
                print(
                    f"Auto-detected checkpoint tasks for {checkpoint_path.name}: "
                    f"{', '.join(task_names)}",
                    flush=True,
                )
                return task_names
        failure_reason = "checkpoint has no saved task_filter"
    except Exception as exc:
        failure_reason = f"could not read checkpoint task metadata ({exc})"
    if not allow_name_fallback:
        raise ValueError(
            f"Formal evaluation requires checkpoint training task metadata, but "
            f"{failure_reason}. Set tasks explicitly only after verifying the "
            "checkpoint's training configuration."
        )
    print(
        f"WARNING: {failure_reason}; inferring tasks from run name: {run_name}",
        flush=True,
    )
    return _automatic_tasks(run_name)


def _automatic_policy_config(run_name: str, checkpoint_path: Path | None = None) -> str:
    lowered = run_name.lower()
    if "v3_stage2_latent_flow_repa_randobj_decode_loss" in lowered:
        return (
            "infer/configs/"
            "v3_stage2_latent_flow_repa_randobj_decode_loss_raw_video.yaml"
        )
    if "v3_stage2_latent_flow_repa_cached_pick_bucket_decode_loss" in lowered:
        return (
            "infer/configs/"
            "v3_stage2_latent_flow_repa_cached_pick_bucket_decode_loss_raw_video.yaml"
        )
    if "v3_stage2_latent_flow_repa_cached_pick_bucket" in lowered:
        return (
            "infer/configs/"
            "v3_stage2_latent_flow_repa_cached_pick_bucket_raw_video.yaml"
        )
    if "dexjoco_dp_native44_observation_latent_v2_repa" in lowered:
        return "infer/configs/dexjoco_dp_native44_observation_latent_v2_repa_raw_video.yaml"
    if "dexjoco_dp_t_native44_intent_actor" in lowered:
        return (
            "infer/configs/"
            "dexjoco_dp_t_native44_intent_actor_raw_video.yaml"
        )
    if "dexjoco_dp_t_native44_latent_noise" in lowered:
        # The standalone latent trainer uses the same run-name prefix as the
        # older v2 variant. Select the native route only when the checkpoint
        # explicitly declares its standalone format; keep name-only callers
        # compatible with the historical v2 profile.
        if checkpoint_path is not None:
            try:
                checkpoint = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=False
                )
                if isinstance(checkpoint, Mapping) and checkpoint.get("format") == "dexjoco_dp_t_native44_latent_v1":
                    return (
                        "infer/configs/"
                        "dexjoco_dp_t_native44_latent_noise_native_raw_video.yaml"
                    )
            except Exception as exc:
                print(f"WARNING: Could not inspect checkpoint format ({exc}); using v2 profile")
        return (
            "infer/configs/"
            "dexjoco_dp_t_native44_latent_noise_raw_video.yaml"
        )
    if "dexjoco_dp_t_native44" in lowered:
        return "infer/configs/dexjoco_dp_t_native44.yaml"
    if "dexjoco_dp_t" in lowered:
        return "infer/configs/dexjoco_dp_t_d324.yaml"
    if "fixed_intent_branch" in lowered:
        return (
            "infer/configs/"
            "v2_stage2_encoded_state_latent_space_REPA_h50_fixed_intent_branch_raw_video.yaml"
        )
    if "v2_stage2_encoded_state_latent_space_repa_multirate_h40" in lowered:
        return (
            "infer/configs/"
            "v2_stage2_encoded_state_latent_space_REPA_multirate_h40_raw_video.yaml"
        )
    if "v2_stage2_encoded_state_latent_space_repa_h50" in lowered:
        return (
            "infer/configs/"
            "v2_stage2_encoded_state_latent_space_REPA_h50_raw_video.yaml"
        )
    raise ValueError(
        f"Cannot select policy_config from checkpoint directory '{run_name}'. "
        "Set policy_config explicitly."
    )


def _validate_config(config: dict[str, Any]) -> None:
    test_mode = str(config.get("test_mode", "standard"))
    if test_mode not in ALLOWED_TEST_MODES:
        raise ValueError(
            f"test_mode must be one of: {', '.join(sorted(ALLOWED_TEST_MODES))}"
        )
    episodes_per_seed = _episodes_per_seed(config)
    if episodes_per_seed <= 0:
        raise ValueError("runs_per_seed/runs_per_task must be greater than zero")
    seeds = _evaluation_seeds(config)
    if len(seeds) != len(set(seeds)):
        raise ValueError("seeds contains duplicate values")
    if test_mode in {"formal", "formal_seed0"}:
        expected_seeds = (0,) if test_mode == "formal_seed0" else FORMAL_EVALUATION_SEEDS
        if seeds != expected_seeds:
            raise ValueError(f"{test_mode} test mode requires exactly seeds: {list(expected_seeds)}")
        if episodes_per_seed != FORMAL_EPISODES_PER_SEED:
            raise ValueError("formal test mode requires exactly runs_per_seed: 50")
    if int(config.get("return_horizon", 0)) < 0:
        raise ValueError("return_horizon cannot be negative")
    execution_mode = str(config.get("execution_mode", "strict_scheduler"))
    if execution_mode not in {"auto", "legacy", "strict_scheduler", "strict_rtc", "official_dp", "dexjoco_official"}:
        raise ValueError(
            "execution_mode must be auto, legacy, strict_scheduler, strict_rtc, official_dp, or dexjoco_official"
        )
    if not 0.0 < float(config.get("official_replan_ratio", 0.8)) <= 1.0:
        raise ValueError("official_replan_ratio must be in (0, 1]")
    controller_hz = float(config.get("controller_hz", 50))
    policy_hz = float(config.get("policy_hz", 20))
    if policy_hz <= 0 or controller_hz < policy_hz:
        raise ValueError("controller_hz must be >= policy_hz > 0")
    if (
        execution_mode == "strict_rtc"
        and str(config.get("rtc_strategy", "pi_vjp")) != "pi_vjp"
    ):
        raise ValueError("strict_rtc requires rtc_strategy=pi_vjp")
    if int(config.get("rtc_execute_horizon", 12)) <= 0:
        raise ValueError("rtc_execute_horizon must be positive")
    if int(config.get("max_rtc_delay_steps", 12)) < 0:
        raise ValueError("max_rtc_delay_steps cannot be negative")
    if str(config.get("rtc_prefix_attention_schedule", "exp")) not in {
        "exp",
        "linear",
        "ones",
        "zeros",
    }:
        raise ValueError(
            "rtc_prefix_attention_schedule must be exp, linear, ones, or zeros"
        )
    if float(config.get("rtc_max_guidance_weight", 5.0)) <= 0:
        raise ValueError("rtc_max_guidance_weight must be positive")
    if float(config.get("latency_safety_margin_ms", 40)) < 0:
        raise ValueError("latency_safety_margin_ms cannot be negative")
    if not 0.0 < float(config.get("official_dp_replan_ratio", 0.5)) <= 1.0:
        raise ValueError("official_dp_replan_ratio must be in (0, 1]")
    if float(config.get("action_interval_ms", 0)) < 0:
        raise ValueError("action_interval_ms cannot be negative")
    if int(config.get("action_interpolation_steps", 1)) < 1:
        raise ValueError("action_interpolation_steps must be at least one")
    if int(config.get("max_steps_per_episode", 0)) < 0:
        raise ValueError("max_steps_per_episode cannot be negative")
    if int(config.get("max_parallel_checkpoints", 0)) < 0:
        raise ValueError("max_parallel_checkpoints cannot be negative")
    if int(config.get("max_parallel_evaluations", 1)) <= 0:
        raise ValueError("max_parallel_evaluations must be greater than zero")
    if int(config.get("max_parallel_evaluations_per_gpu", 0)) < 0:
        raise ValueError("max_parallel_evaluations_per_gpu cannot be negative")
    gpu_ids = config.get("gpu_ids", [])
    if gpu_ids not in (None, []):
        if not isinstance(gpu_ids, (list, tuple)) or not gpu_ids:
            raise ValueError("gpu_ids must be a non-empty list of CUDA device indices")
        try:
            normalized_gpu_ids = [int(gpu_id) for gpu_id in gpu_ids]
        except (TypeError, ValueError) as exc:
            raise ValueError("gpu_ids must contain only integer CUDA device indices") from exc
        if any(gpu_id < 0 for gpu_id in normalized_gpu_ids):
            raise ValueError("gpu_ids cannot contain negative device indices")
        if len(normalized_gpu_ids) != len(set(normalized_gpu_ids)):
            raise ValueError("gpu_ids contains duplicate device indices")
    evaluation_gpu_ids = config.get("evaluation_gpu_ids", [])
    if evaluation_gpu_ids not in (None, []):
        if not isinstance(evaluation_gpu_ids, (list, tuple)):
            raise ValueError("evaluation_gpu_ids must be a list of CUDA device indices")
        normalized_evaluation_gpu_ids = [int(gpu_id) for gpu_id in evaluation_gpu_ids]
        if any(gpu_id < 0 for gpu_id in normalized_evaluation_gpu_ids):
            raise ValueError("evaluation_gpu_ids cannot contain negative device indices")
        if len(normalized_evaluation_gpu_ids) != len(set(normalized_evaluation_gpu_ids)):
            raise ValueError("evaluation_gpu_ids contains duplicate device indices")
    evaluation_cpu_affinity = config.get("evaluation_cpu_affinity", {}) or {}
    if not isinstance(evaluation_cpu_affinity, dict):
        raise ValueError("evaluation_cpu_affinity must map GPU IDs to Linux CPU lists")
    for gpu_id, cpu_list in evaluation_cpu_affinity.items():
        if not str(gpu_id).isdigit() or not re.fullmatch(r"[0-9,-]+", str(cpu_list)):
            raise ValueError("evaluation_cpu_affinity must map GPU IDs to Linux CPU lists")
    cpu_affinity = str(config.get("cpu_affinity", "")).strip()
    if cpu_affinity and not re.fullmatch(r"[0-9,-]+", cpu_affinity):
        raise ValueError("cpu_affinity must be a Linux CPU-list such as 0-63,128-191")
    config_set = str(config.get("config_set", "rand_obj"))
    if config_set not in ALLOWED_CONFIG_SETS:
        raise ValueError(
            f"config_set must be one of: {', '.join(sorted(ALLOWED_CONFIG_SETS))}"
        )
    if str(config.get("device", "auto")) not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    batch_name = str(config.get("batch_name", ""))
    if batch_name and not re.fullmatch(r"[A-Za-z0-9_.-]+", batch_name):
        raise ValueError(
            "batch_name may contain only letters, digits, underscore, dot, and hyphen"
        )
    _validate_required_asset_sha256(config)


def _validate_required_asset_sha256(config: Mapping[str, Any]) -> None:
    """Cryptographically pin formal-evaluation assets before outputs are created."""

    configured = config.get("required_asset_sha256", {})
    if configured in (None, {}):
        return
    if not isinstance(configured, Mapping):
        raise ValueError("required_asset_sha256 must map file paths to SHA256 values")
    for path_value, expected_value in configured.items():
        path = _resolve_path(str(path_value), "required evaluation asset")
        expected = str(expected_value).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"Invalid SHA256 for required evaluation asset: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError(
                "Required evaluation asset SHA256 mismatch: "
                f"{path}; expected={expected}, actual={actual}"
            )
        print(f"Verified evaluation asset SHA256: {path}", flush=True)


def _evaluation_seeds(config: Mapping[str, Any]) -> tuple[int, ...]:
    """Return independent evaluator seeds, preserving legacy single-seed configs."""

    if "seeds" not in config:
        if str(config.get("test_mode", "standard")) == "formal":
            return FORMAL_EVALUATION_SEEDS
        return (int(config.get("seed", 0)),)
    value = config["seeds"]
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("seeds must be a non-empty list of integers")
    try:
        return tuple(int(seed) for seed in value)
    except (TypeError, ValueError) as exc:
        raise ValueError("seeds must be a non-empty list of integers") from exc


def _episodes_per_seed(config: Mapping[str, Any]) -> int:
    """Read the new per-seed budget or the legacy per-task budget."""

    if "runs_per_seed" in config:
        return int(config["runs_per_seed"])
    return int(_required(dict(config), "runs_per_task"))


def _resolve_device(configured: str) -> str:
    if configured != "auto":
        return configured
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _require_cuda(device: str, execution_mode: str) -> None:
    """Fail before creating batch outputs if a real-time RTC run lost CUDA."""

    if execution_mode != "strict_rtc":
        return
    if device != "cuda":
        raise RuntimeError(
            "strict_rtc Linux evaluation requires device=cuda; CPU cannot meet "
            "the real-time target"
        )
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("strict_rtc requires a CUDA-enabled PyTorch install") from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check that /dev/nvidia* is visible and run "
            "through run_linux_local.sh or an activated conda environment."
        )


def build_plans(config: dict[str, Any]) -> list[EvaluationPlan]:
    _validate_config(config)
    checkpoint_values = _required(config, "checkpoint_path")
    if isinstance(checkpoint_values, str):
        checkpoint_values = [checkpoint_values]
    if len(checkpoint_values) != len(set(checkpoint_values)):
        raise ValueError("checkpoint_path contains duplicate paths")

    _resolve_path(str(_required(config, "demo_path")), "demo_path")
    config_set = str(config.get("config_set", "rand_obj"))
    config_root = (
        REPO_ROOT
        / "dex_runtime"
        / "third_party"
        / "dexjoco_sim"
        / "configs"
        / config_set
    )
    configured_tasks = _normalize_task_names(config.get("tasks", "auto"))
    if len(configured_tasks) != len(set(configured_tasks)):
        raise ValueError("tasks contains duplicate task names")

    output_root = _resolve_path(
        str(config.get("output_root", "outputs/simulation_batch_linux")),
        "output_root",
        must_exist=False,
    )
    configured_policy = str(config.get("policy_config", "auto"))
    configured_batch = str(config.get("batch_name", ""))
    used_names: set[str] = set()
    plans: list[EvaluationPlan] = []

    for checkpoint_value in checkpoint_values:
        checkpoint = _resolve_checkpoint_path(str(checkpoint_value))
        if any(plan.checkpoint == checkpoint for plan in plans):
            raise ValueError(
                "checkpoint_path entries resolve to the same checkpoint: "
                f"{checkpoint}"
            )
        run_name = checkpoint.parent.name
        task_names = configured_tasks or _checkpoint_tasks(
            checkpoint,
            run_name,
            allow_name_fallback=str(config.get("test_mode", "standard")) not in {"formal", "formal_seed0"},
        )
        task_configs: list[Path] = []
        for task_name in task_names:
            if not re.fullmatch(r"[A-Za-z0-9_+-]+", task_name):
                raise ValueError(f"Invalid task name: {task_name}")
            task_configs.append(
                _resolve_path(str(config_root / f"{task_name}.yaml"), "task config")
            )

        policy_value = configured_policy
        if not policy_value or policy_value == "auto":
            policy_value = _automatic_policy_config(run_name, checkpoint)
        policy_config = _resolve_path(policy_value, "policy_config")
        latent_stats_path = None
        latent_stats_paths = config.get("latent_stats_paths", {})
        if latent_stats_paths:
            if not isinstance(latent_stats_paths, Mapping):
                raise ValueError("latent_stats_paths must map checkpoint paths to statistics paths")
            latent_value = latent_stats_paths.get(str(checkpoint))
            if latent_value is None:
                latent_value = latent_stats_paths.get(str(checkpoint_value))
            if latent_value is not None:
                latent_stats_path = _resolve_path(str(latent_value), "latent_stats_paths")

        if not configured_batch:
            batch_name = f"{run_name}_{checkpoint.stem}"
        elif len(checkpoint_values) > 1:
            batch_name = f"{configured_batch}_{run_name}"
        else:
            batch_name = configured_batch
        if batch_name in used_names:
            batch_name = f"{batch_name}_{checkpoint.stem}"
        if batch_name in used_names:
            raise ValueError(
                f"Multiple checkpoints resolve to the same output name: {batch_name}"
            )
        used_names.add(batch_name)
        plans.append(
            EvaluationPlan(
                checkpoint=checkpoint,
                run_name=run_name,
                policy_config=policy_config,
                latent_stats_path=latent_stats_path,
                task_names=task_names,
                task_configs=tuple(task_configs),
                batch_name=batch_name,
                batch_dir=output_root / batch_name,
            )
        )
    return plans


def _evaluation_command(
    config: dict[str, Any],
    plan: EvaluationPlan,
    task_config: Path,
    task_output: Path,
    device: str,
    seed: int | None = None,
    cpu_affinity: str | None = None,
) -> list[str]:
    policy_hz = _policy_hz_for_plan(config, plan)
    command = [
        sys.executable,
        "-u",
        "-m",
        "dex_runtime.linux_loacl.run_eval",
        "--config",
        str(task_config),
        "--backend",
        "local",
        "--mode",
        "act-infer",
        "--checkpoint-path",
        str(plan.checkpoint),
        "--policy-config",
        str(plan.policy_config),
        "--demo-path",
        str(_resolve_path(str(config["demo_path"]), "demo_path")),
        "--episodes",
        str(_episodes_per_seed(config)),
        "--seed",
        str(int(config.get("seed", 0)) if seed is None else seed),
        "--render-mode",
        "rgb_array",
        "--return-horizon",
        str(int(config.get("return_horizon", 0))),
        "--execution-mode",
        str(config.get("execution_mode", "strict_scheduler")),
        "--controller-hz",
        str(float(config.get("controller_hz", 50))),
        "--policy-hz",
        str(policy_hz),
        "--latency-safety-margin-ms",
        str(float(config.get("latency_safety_margin_ms", 40))),
        "--rtc-execute-horizon",
        str(int(config.get("rtc_execute_horizon", 12))),
        "--max-rtc-delay-steps",
        str(int(config.get("max_rtc_delay_steps", 12))),
        "--rtc-prefix-attention-schedule",
        str(config.get("rtc_prefix_attention_schedule", "exp")),
        "--rtc-max-guidance-weight",
        str(float(config.get("rtc_max_guidance_weight", 5.0))),
        "--official-overlap-mode",
        str(config.get("official_overlap_mode", "blend")),
        "--official-blend-window",
        str(int(config.get("official_blend_window", 0))),
        "--official-replan-ratio",
        str(float(config.get("official_replan_ratio", 0.8))),
        "--official-dp-replan-ratio",
        str(float(config.get("official_dp_replan_ratio", 0.5))),
        "--action-interval-ms",
        str(float(config.get("action_interval_ms", 0))),
        "--action-interpolation-steps",
        str(int(config.get("action_interpolation_steps", 1))),
        "--max-steps-per-episode",
        str(int(config.get("max_steps_per_episode", 0))),
        "--device",
        device,
        "--platform-id",
        "dexjoco_linux",
        "--output",
        str(task_output),
    ]
    if plan.latent_stats_path is not None:
        command += ["--latent-stats-path", str(plan.latent_stats_path)]
    stats_path = str(config.get("stats_path", ""))
    # An empty override selects the checkpoint-bound normalizer, not a CLI default.
    command += ["--stats-path", str(_resolve_path(stats_path, "stats_path")) if stats_path else ""]
    boolean_flags = {
        "official_fast_observations": "--official-fast-observations",
        "resume": "--resume",
        "randomize_dynamics": "--randomize-dynamics",
        "zero_proprio": "--zero-proprio",
        "trust_legacy_checkpoint_normalizer": (
            "--trust-legacy-checkpoint-normalizer"
        ),
        "allow_mismatched_checkpoint_normalizer": (
            "--allow-mismatched-checkpoint-normalizer"
        ),
    }
    for key, flag in boolean_flags.items():
        if bool(config.get(key, False)):
            command.append(flag)
    if str(config.get("config_set", "rand_obj")) == "rand_full":
        command.append("--rand-full")
    if not bool(config.get("record_video", True)):
        command.append("--no-video")
    if not bool(config.get("use_amp", True)):
        command.append("--no-amp")
    selected_cpu_affinity = str(
        config.get("cpu_affinity", "") if cpu_affinity is None else cpu_affinity
    ).strip()
    if selected_cpu_affinity:
        command = ["taskset", "-c", selected_cpu_affinity, *command]
    return command


def _policy_hz_for_plan(config: Mapping[str, Any], plan: EvaluationPlan) -> float:
    policy_hz = float(config.get("policy_hz", 20))
    if str(config.get("execution_mode", "strict_scheduler")) != "strict_rtc":
        return policy_hz

    from train.common.config_loader import load_config

    policy_cfg = load_config(plan.policy_config)
    simulation_cfg = policy_cfg.get("simulation", {})
    if isinstance(simulation_cfg, Mapping) and "rtc_policy_hz" in simulation_cfg:
        policy_hz = float(simulation_cfg["rtc_policy_hz"])
    controller_hz = float(config.get("controller_hz", 50))
    if policy_hz <= 0 or policy_hz > controller_hz:
        raise ValueError(
            "policy profile simulation.rtc_policy_hz must satisfy "
            f"0 < rtc_policy_hz <= controller_hz; got {policy_hz} and {controller_hz}"
        )
    return policy_hz


def _read_task_result(task_name: str, output: Path, exit_code: int) -> dict[str, Any]:
    results_path = output / "episode_results.json"
    results: list[dict[str, Any]] = []
    if results_path.is_file():
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        results = sorted(payload.get("results", []), key=lambda row: row["episode"])

    successes = sum(bool(row.get("success")) for row in results)
    runs = len(results)
    if exit_code == 0 and runs:
        status = "completed"
    elif runs:
        status = "failed_partial"
    else:
        status = "failed"
    scheduling = [row["scheduling"] for row in results if row.get("scheduling")]

    def total(key: str) -> int:
        return sum(int(row.get(key, 0)) for row in scheduling)

    def average(key: str) -> float | None:
        values = [float(row[key]) for row in scheduling if row.get(key) is not None]
        return round(sum(values) / len(values), 3) if values else None

    return {
        "Task": task_name,
        "EpisodeResults": "、".join(
            "成功" if row.get("success") else "失败" for row in results
        )
        or "未记录",
        "Successes": successes if runs else None,
        "Runs": runs if runs else None,
        "SuccessRatePercent": round(100 * successes / runs, 2) if runs else None,
        "SeedSuccessRateMeanPercent": None,
        "SeedSuccessRateStdPercent": None,
        "LatencyP95Ms": average("latency_p95_ms"),
        "LatencyEmaMs": average("latency_ema_ms"),
        "ActualControllerHz": average("actual_controller_hz"),
        "ControllerP95Ms": average("controller_p95_ms"),
        "ControllerDeadlineMisses10Pct": total(
            "controller_deadline_misses_10pct"
        ),
        "StaleDiscarded": total("stale_discarded"),
        "UnderflowCount": total("underflow_count"),
        "HoldLastCount": total("hold_last_count"),
        "PrefetchFailures": total("prefetch_failures"),
        "ExitCode": exit_code,
        "Status": status,
    }


def _aggregate_seed_rows(
    model: str,
    execution_mode: str,
    task_name: str,
    seed_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create a task-level total while retaining individual seed rows."""

    runs = sum(int(row["Runs"] or 0) for row in seed_rows)
    successes = sum(int(row["Successes"] or 0) for row in seed_rows)
    seed_rates = [
        float(row["SuccessRatePercent"])
        for row in seed_rows
        if row["SuccessRatePercent"] is not None
    ]
    statuses = {str(row["Status"]) for row in seed_rows}
    status = "completed" if statuses == {"completed"} else "failed_partial"
    if not runs:
        status = "failed"
    return {
        "Model": model,
        "ExecutionMode": execution_mode,
        "Task": task_name,
        "Seed": "all",
        "EpisodeResults": "三随机种子汇总",
        "Successes": successes if runs else None,
        "Runs": runs if runs else None,
        "SuccessRatePercent": round(100 * successes / runs, 2) if runs else None,
        "SeedSuccessRateMeanPercent": (
            round(statistics.fmean(seed_rates), 2) if seed_rates else None
        ),
        "SeedSuccessRateStdPercent": (
            round(statistics.pstdev(seed_rates), 2) if seed_rates else None
        ),
        "LatencyP95Ms": None,
        "LatencyEmaMs": None,
        "ActualControllerHz": None,
        "ControllerP95Ms": None,
        "ControllerDeadlineMisses10Pct": sum(
            int(row["ControllerDeadlineMisses10Pct"] or 0) for row in seed_rows
        ),
        "StaleDiscarded": sum(int(row["StaleDiscarded"] or 0) for row in seed_rows),
        "UnderflowCount": sum(int(row["UnderflowCount"] or 0) for row in seed_rows),
        "HoldLastCount": sum(int(row["HoldLastCount"] or 0) for row in seed_rows),
        "PrefetchFailures": sum(int(row["PrefetchFailures"] or 0) for row in seed_rows),
        "ExitCode": max(int(row["ExitCode"]) for row in seed_rows),
        "Status": status,
    }


def _write_summary(
    rows: list[dict[str, Any]], csv_path: Path, markdown_path: Path
) -> None:
    if not rows:
        return
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    headers = list(rows[0])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| "
        + " | ".join("-" if row[key] is None else str(row[key]) for key in headers)
        + " |"
        for row in rows
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _allocate_output_dirs(
    plans: list[EvaluationPlan], session_id: str, *, resume: bool = False
) -> list[EvaluationPlan]:
    """Resolve all output directories before checkpoint workers start."""

    allocated: list[EvaluationPlan] = []
    used_batch_dirs: set[Path] = set()
    for plan in plans:
        # Never overwrite a previous batch. Re-running the same config gets a
        # timestamped directory so the old results remain available for audit.
        if plan.batch_dir.exists() and not resume:
            candidate = plan.batch_dir.with_name(
                f"{plan.batch_dir.name}_{session_id}"
            )
            suffix = 2
            while candidate.exists() or candidate in used_batch_dirs:
                candidate = plan.batch_dir.with_name(
                    f"{plan.batch_dir.name}_{session_id}_{suffix}"
                )
                suffix += 1
            print(
                f"WARNING: Batch output directory already exists; "
                f"preserving it and using: {candidate}",
                flush=True,
            )
            plan = dataclass_replace(plan, batch_dir=candidate)
        used_batch_dirs.add(plan.batch_dir)
        allocated.append(plan)
    return allocated


def _aggregate_summary_dir(
    plans: list[EvaluationPlan], output_root: Path, session_id: str
) -> Path:
    """Keep aggregate reports with this run instead of cluttering output_root."""

    if len(plans) == 1:
        return plans[0].batch_dir
    return output_root / f"batch_eval_{session_id}"


def _run_checkpoint_plan(
    config: dict[str, Any],
    plan: EvaluationPlan,
    *,
    model_index: int,
    model_count: int,
    device: str,
    gl_backend: str,
    environment: dict[str, str],
    gpu_id: int | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Run every task for one checkpoint inside its isolated output directory."""

    log_dir = plan.batch_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=bool(config.get("resume", False)))
    resolved_config = dict(
        config,
        checkpoint_path=str(plan.checkpoint),
        policy_config=str(plan.policy_config),
        tasks=list(plan.task_names),
        batch_name=plan.batch_dir.name,
        device=device,
        mujoco_gl=gl_backend,
    )
    (plan.batch_dir / "batch_config.resolved.json").write_text(
        json.dumps(resolved_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    console_prefix = f"[model {model_index}/{model_count} {plan.batch_name}] "
    print(
        f"{console_prefix}DexJoCo Linux batch evaluation: {plan.run_name}",
        flush=True,
    )
    plan_environment = environment.copy()
    if gpu_id is not None:
        plan_environment["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        plan_environment["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_id(gpu_id,plan_environment))
    gpu_label = "auto" if gpu_id is None else str(gpu_id)
    print(
        f"{console_prefix}device={device} physical_gpu={gpu_label} MUJOCO_GL={gl_backend} "
        f"tasks={', '.join(plan.task_names)}",
        flush=True,
    )

    seeds = _evaluation_seeds(config)
    formal_mode = str(config.get("test_mode", "standard")) in {"formal", "formal_seed0"}
    jobs = [
        (task_index, task_name, task_config, seed_index, seed)
        for task_index, (task_name, task_config) in enumerate(
            zip(plan.task_names, plan.task_configs), 1
        )
        for seed_index, seed in enumerate(seeds, 1)
    ]
    evaluation_workers = min(
        len(jobs), int(config.get("max_parallel_evaluations", 1))
    )
    print(
        f"{console_prefix}Evaluation workers: {evaluation_workers} "
        f"for {len(jobs)} task/seed run(s)",
        flush=True,
    )
    task_gpu_ids = tuple(int(value) for value in (config.get("evaluation_gpu_ids", []) or []))
    per_gpu_limit = int(config.get("max_parallel_evaluations_per_gpu", 0))
    gpu_semaphores = {
        task_gpu_id: threading.BoundedSemaphore(per_gpu_limit)
        for task_gpu_id in task_gpu_ids
        if per_gpu_limit > 0
    }
    affinity_by_gpu = {
        int(key): str(value)
        for key, value in dict(config.get("evaluation_cpu_affinity", {}) or {}).items()
    }

    def execute_job(
        task_index: int,
        task_name: str,
        task_config: Path,
        seed_index: int,
        seed: int,
    ) -> tuple[tuple[int, int], dict[str, Any]]:
        task_root = plan.batch_dir / task_name
        task_output = (
            task_root / f"seed_{seed}"
            if formal_mode or len(seeds) > 1
            else task_root
        )
        task_log = log_dir / (
            f"{task_name}_seed_{seed}.log"
            if formal_mode or len(seeds) > 1
            else f"{task_name}.log"
        )
        if config.get("resume", False):
            result_path = task_output / "episode_results.json"
            if result_path.is_file():
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                results = payload.get("results", [])
                expected_runs = _episodes_per_seed(config)
                if (int(payload.get("episodes_requested", -1)) == expected_runs
                        and len(results) == expected_runs
                        and sorted(int(row["episode"]) for row in results) == list(range(1, expected_runs + 1))):
                    task_result = _read_task_result(task_name, task_output, 0)
                    row = {"Model": plan.batch_name,
                           "ExecutionMode": config.get("execution_mode", "strict_scheduler"),
                           "Task": task_result.pop("Task"), "Seed": seed, **task_result}
                    print(f"{console_prefix}Reusing completed {task_name}:seed{seed} ({expected_runs} episodes)", flush=True)
                    return (task_index, seed_index), row
        job_number = (task_index - 1) * len(seeds) + (seed_index - 1)
        task_gpu_id = (
            task_gpu_ids[job_number % len(task_gpu_ids)] if task_gpu_ids else gpu_id
        )
        task_cpu_affinity = affinity_by_gpu.get(task_gpu_id)
        command = _evaluation_command(
            config, plan, task_config, task_output, device, seed=seed,
            cpu_affinity=task_cpu_affinity,
        )
        job_prefix = (
            f"{console_prefix}[task {task_index}/{len(plan.task_names)} "
            f"seed {seed_index}/{len(seeds)} {task_name}:{seed}] "
        )
        job_environment = plan_environment.copy()
        if task_gpu_id is not None:
            job_environment["CUDA_VISIBLE_DEVICES"] = str(task_gpu_id)
            job_environment["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_id(task_gpu_id,job_environment))
        gpu_semaphore = gpu_semaphores.get(task_gpu_id)
        if gpu_semaphore is not None:
            gpu_semaphore.acquire()
        try:
            print(
                f"{job_prefix}Starting physical_gpu={task_gpu_id if task_gpu_id is not None else 'auto'} "
                f"cpu_affinity={task_cpu_affinity or config.get('cpu_affinity', 'auto')}",
                flush=True,
            )
            with task_log.open("a" if config.get("resume", False) else "w", encoding="utf-8") as log_handle:
                process = subprocess.Popen(
                    command,
                    cwd=REPO_ROOT,
                    env=job_environment,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert process.stdout is not None
                for line in process.stdout:
                    print(f"{job_prefix}{line}", end="", flush=True)
                    log_handle.write(line)
                    log_handle.flush()
                exit_code = process.wait()
        finally:
            if gpu_semaphore is not None:
                gpu_semaphore.release()

        task_result = _read_task_result(task_name, task_output, exit_code)
        row = {
            "Model": plan.batch_name,
            "ExecutionMode": config.get("execution_mode", "strict_scheduler"),
            "Task": task_result.pop("Task"),
            "Seed": seed,
            **task_result,
        }
        print(
            f"{job_prefix}Finished status={row['Status']} exit_code={exit_code}",
            flush=True,
        )
        return (task_index, seed_index), row

    completed: dict[tuple[int, int], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=evaluation_workers) as executor:
        futures = {
            executor.submit(execute_job, *job): (job[0], job[3]) for job in jobs
        }
        for future in as_completed(futures):
            key, row = future.result()
            completed[key] = row
            partial_rows = [completed[index] for index in sorted(completed)]
            _write_summary(
                partial_rows,
                plan.batch_dir / "success_rates.csv",
                plan.batch_dir / "success_rates.md",
            )

    rows: list[dict[str, Any]] = []
    failed_count = 0
    for task_index, task_name in enumerate(plan.task_names, 1):
        seed_rows = [completed[(task_index, seed_index)] for seed_index in range(1, len(seeds) + 1)]
        rows.extend(seed_rows)
        failed_count += sum(row["Status"] != "completed" for row in seed_rows)
        if formal_mode:
            rows.append(
                _aggregate_seed_rows(
                    plan.batch_name,
                    str(config.get("execution_mode", "strict_scheduler")),
                    task_name,
                    seed_rows,
                )
            )
    _write_summary(
        rows,
        plan.batch_dir / "success_rates.csv",
        plan.batch_dir / "success_rates.md",
    )
    return rows, failed_count


def run(config: dict[str, Any], plans: list[EvaluationPlan]) -> int:
    device = _resolve_device(str(config.get("device", "auto")))
    _require_cuda(device, str(config.get("execution_mode", "strict_scheduler")))
    gl_backend = str(config.get("mujoco_gl", "egl"))
    if gl_backend == "osmesa":
        raise ValueError(
            "Formal Linux evaluation refuses MUJOCO_GL=osmesa because it is a "
            "CPU software renderer. Use NVIDIA EGL."
        )
    environment = os.environ.copy()
    environment["MUJOCO_GL"] = gl_backend
    if gl_backend == "egl":
        environment["PYOPENGL_PLATFORM"] = "egl"
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"

    output_root = plans[0].batch_dir.parent
    output_root.mkdir(parents=True, exist_ok=True)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    plans = _allocate_output_dirs(plans, session_id, resume=bool(config.get("resume", False)))

    configured_workers = int(config.get("max_parallel_checkpoints", 0))
    worker_count = min(len(plans), configured_workers or len(plans))
    configured_gpu_ids = config.get("gpu_ids", []) or []
    gpu_ids = tuple(int(gpu_id) for gpu_id in configured_gpu_ids)
    print(
        f"Checkpoint workers: {worker_count} for {len(plans)} checkpoint(s)",
        flush=True,
    )

    results: list[tuple[list[dict[str, Any]], int] | None] = [None] * len(plans)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(
                _run_checkpoint_plan,
                config,
                plan,
                model_index=index + 1,
                model_count=len(plans),
                device=device,
                gl_backend=gl_backend,
                environment=environment,
                gpu_id=(gpu_ids[index % len(gpu_ids)] if gpu_ids else None),
            ): index
            for index, plan in enumerate(plans)
        }
        for future in as_completed(futures):
            results[futures[future]] = future.result()

    completed_results = [result for result in results if result is not None]
    all_rows = [row for rows, _ in completed_results for row in rows]
    failed_count = sum(count for _, count in completed_results)
    summary_dir = _aggregate_summary_dir(plans, output_root, session_id)
    summary_dir.mkdir(parents=True, exist_ok=True)
    _write_summary(
        all_rows,
        summary_dir / f"batch_eval_summary_{session_id}.csv",
        summary_dir / f"batch_eval_summary_{session_id}.md",
    )
    return 1 if failed_count else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--checkpoint-path",
        action="append",
        help="Override checkpoint_path from YAML; may be passed more than once.",
    )
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError(f"Batch config must be a mapping: {config_path}")
    if args.checkpoint_path:
        config["checkpoint_path"] = args.checkpoint_path
    plans = build_plans(config)

    if args.validate_only:
        device = _resolve_device(str(config.get("device", "auto")))
        print("Batch evaluation plan validated.")
        print(f"Python: {sys.executable}")
        print(f"Device: {device}")
        gl_backend = str(config.get("mujoco_gl", "egl"))
        if gl_backend == "osmesa":
            raise ValueError(
                "Formal Linux evaluation refuses MUJOCO_GL=osmesa because it "
                "cannot meet the controller cadence."
            )
        print(f"MUJOCO_GL: {gl_backend}")
        print(f"Test mode: {config.get('test_mode', 'standard')}")
        print(f"Seeds: {', '.join(map(str, _evaluation_seeds(config)))}")
        print(f"Episodes per seed: {_episodes_per_seed(config)}")
        for plan in plans:
            print(f"Model: {plan.run_name}")
            print(f"  Checkpoint: {plan.checkpoint}")
            print(f"  Policy config: {plan.policy_config}")
            print(f"  Tasks: {', '.join(plan.task_names)}")
            print(f"  Output: {plan.batch_dir}")
            if plan.batch_dir.exists():
                print(
                    "  WARNING: output exists; formal execution will preserve it "
                    "and append a timestamp for execution."
                )
        return 0
    return run(config, plans)


if __name__ == "__main__":
    raise SystemExit(main())
