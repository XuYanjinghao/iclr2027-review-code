#!/usr/bin/env python
# coding=utf-8
"""
Training preflight checks for Stage-1 / Stage-2.

Goals:
1. Catch config/path/checkpoint mismatches before long training starts.
2. Run lightweight dataset + collator smoke tests.
3. Run lightweight model forward smoke tests with dummy vision features.

This script intentionally avoids full DINO forward passes to keep it fast.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.common.config_loader import load_config


@dataclass
class CheckResult:
    level: str
    title: str
    detail: str


class Reporter:
    def __init__(self) -> None:
        self.results: list[CheckResult] = []

    def pass_(self, title: str, detail: str) -> None:
        self.results.append(CheckResult("PASS", title, detail))
        print(f"[PASS] {title}: {detail}")

    def warn(self, title: str, detail: str) -> None:
        self.results.append(CheckResult("WARN", title, detail))
        print(f"[WARN] {title}: {detail}")

    def fail(self, title: str, detail: str) -> None:
        self.results.append(CheckResult("FAIL", title, detail))
        print(f"[FAIL] {title}: {detail}")

    @property
    def num_fail(self) -> int:
        return sum(1 for item in self.results if item.level == "FAIL")

    @property
    def num_warn(self) -> int:
        return sum(1 for item in self.results if item.level == "WARN")

    def summary(self) -> None:
        total = len(self.results)
        print("\n" + "=" * 80)
        print("Preflight Summary")
        print("=" * 80)
        print(
            f"total={total}  pass={total - self.num_fail - self.num_warn}  "
            f"warn={self.num_warn}  fail={self.num_fail}"
        )
        print("=" * 80)


def resolve_project_path(path_like: Optional[str]) -> Optional[Path]:
    if path_like is None or str(path_like).strip() == "":
        return None
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def resolve_dataset_paths(config: dict[str, Any]) -> list[Path]:
    dataset_paths = config.get("dataset", {}).get("dataset_paths", [])
    return [resolve_project_path(path) for path in dataset_paths]


def load_stats_dict(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    stats: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, str):
            stats[key] = value
        elif np.isscalar(value) and not isinstance(value, bool):
            stats[key] = np.asarray(value)
        else:
            stats[key] = np.asarray(value, dtype=np.float32)
    return stats


def validate_stats_file(stats_path: Path, reporter: Reporter, title_prefix: str) -> Optional[dict[str, Any]]:
    if not stats_path.exists():
        reporter.fail(f"{title_prefix} stats file", f"missing: {stats_path}")
        return None

    try:
        stats = load_stats_dict(stats_path)
    except Exception as exc:
        reporter.fail(f"{title_prefix} stats file", f"failed to parse {stats_path}: {exc}")
        return None

    if "action_q01" in stats and "action_q99" in stats:
        reporter.pass_(
            f"{title_prefix} stats file",
            f"loaded {stats_path.name}, quantile dim={int(np.asarray(stats['action_q01']).shape[-1])}",
        )
        return stats

    if "action_mean" not in stats or "action_std" not in stats:
        reporter.fail(
            f"{title_prefix} stats keys",
            f"{stats_path} missing action_q01/action_q99 (or legacy action_mean/action_std)",
        )
        return None

    reporter.pass_(
        f"{title_prefix} stats file",
        f"loaded legacy {stats_path.name}, action_dim={int(np.asarray(stats['action_mean']).shape[-1])}",
    )
    return stats


def infer_patch_count(image_size: int) -> int:
    return (int(image_size) // 16) ** 2


def build_dummy_intent_vision_features(
    batch_size: int,
    t_sparse: int,
    vision_dim: int,
    vision_token_mode: str,
    image_size: int,
    device: torch.device,
) -> torch.Tensor:
    if vision_token_mode == "cls":
        return torch.randn(batch_size, t_sparse, vision_dim, device=device)
    num_patches = infer_patch_count(image_size)
    return torch.randn(batch_size, t_sparse, num_patches, vision_dim, device=device)


def build_dummy_actor_vision_features(
    batch_size: int,
    vision_dim: int,
    num_patches: int,
    device: torch.device,
) -> torch.Tensor:
    return torch.randn(batch_size, num_patches, vision_dim, device=device)


def check_left_padding(mask: torch.Tensor, lengths: list[int], title: str, reporter: Reporter) -> None:
    if mask.dim() != 2:
        reporter.fail(title, f"expected 2D attention mask, got shape={tuple(mask.shape)}")
        return

    batch_size, max_len = mask.shape
    if batch_size != len(lengths):
        reporter.fail(title, f"length mismatch: batch={batch_size}, lengths={len(lengths)}")
        return

    for row_idx, seq_len in enumerate(lengths):
        expected = torch.zeros(max_len, dtype=torch.bool)
        expected[-seq_len:] = True
        if not torch.equal(mask[row_idx].cpu(), expected):
            reporter.fail(
                title,
                (
                    f"row={row_idx} violates left-padding convention: "
                    f"got={mask[row_idx].cpu().tolist()}, expected={expected.tolist()}"
                ),
            )
            return

    reporter.pass_(title, f"all {batch_size} rows use left-padding / right-aligned real tokens")


def compare_intent_branch_structures(
    stage1_cfg: dict[str, Any],
    stage2_cfg: dict[str, Any],
    reporter: Reporter,
) -> tuple[Optional[torch.nn.Module], Optional[torch.nn.Module]]:
    from models.dexterous_mapping_runner import DexterousMappingRunner

    try:
        model_stage1 = DexterousMappingRunner(
            action_dim=stage1_cfg["common"]["action_dim"],
            pred_horizon=stage1_cfg["common"]["pred_horizon"],
            config=stage1_cfg["model"],
            vision_dim=stage1_cfg["model"]["vision_dim"],
            intent_cond_len=stage1_cfg["model"]["intent_cond_len"],
            vision_cond_len=stage1_cfg["model"]["vision_cond_len"],
            proprio_dim=stage1_cfg["model"]["proprio_dim"],
            dtype=torch.float32,
        )
        model_stage2 = DexterousMappingRunner(
            action_dim=stage2_cfg["common"]["action_dim"],
            pred_horizon=stage2_cfg["common"]["pred_horizon"],
            config=stage2_cfg["model"],
            vision_dim=stage2_cfg["model"]["vision_dim"],
            intent_cond_len=stage2_cfg["model"]["intent_cond_len"],
            vision_cond_len=stage2_cfg["model"]["vision_cond_len"],
            proprio_dim=stage2_cfg["model"]["proprio_dim"],
            dtype=torch.float32,
        )
    except Exception as exc:
        reporter.fail("intent_branch structure compare", f"failed to instantiate models: {exc}")
        return None, None

    s1_state = model_stage1.intent_branch.state_dict()
    s2_state = model_stage2.intent_branch.state_dict()

    only_in_s1 = sorted(set(s1_state) - set(s2_state))
    only_in_s2 = sorted(set(s2_state) - set(s1_state))
    shape_mismatch = []
    for key in sorted(set(s1_state).intersection(s2_state)):
        if tuple(s1_state[key].shape) != tuple(s2_state[key].shape):
            shape_mismatch.append((key, tuple(s1_state[key].shape), tuple(s2_state[key].shape)))

    if only_in_s1 or only_in_s2 or shape_mismatch:
        parts = []
        if only_in_s1:
            parts.append(f"only_in_stage1={only_in_s1[:5]}")
        if only_in_s2:
            parts.append(f"only_in_stage2={only_in_s2[:5]}")
        if shape_mismatch:
            first = shape_mismatch[0]
            parts.append(f"shape_mismatch={first[0]}: {first[1]} vs {first[2]}")
        reporter.fail("intent_branch structure compare", "; ".join(parts))
    else:
        reporter.pass_("intent_branch structure compare", "Stage-1 / Stage-2 intent_branch state_dict shapes match")

    return model_stage1, model_stage2


def extract_stage1_intent_state(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    state_dict = checkpoint["model_state_dict"]
    has_dit = any(key.startswith("diffusion_policy.") for key in state_dict.keys())
    if has_dit:
        intent_branch_state = {k: v for k, v in state_dict.items() if k.startswith("intent_branch.")}
    else:
        intent_branch_state = state_dict

    normalized_state = {}
    for key, value in intent_branch_state.items():
        if key.startswith("intent_branch."):
            normalized_state[key[len("intent_branch."):]] = value
        else:
            normalized_state[key] = value
    return normalized_state


def check_stage1_checkpoint_compatibility(
    stage1_checkpoint: Path,
    stage2_model: torch.nn.Module,
    reporter: Reporter,
) -> None:
    if not stage1_checkpoint.exists():
        reporter.fail("Stage-1 checkpoint path", f"missing: {stage1_checkpoint}")
        return

    try:
        checkpoint = torch.load(stage1_checkpoint, map_location="cpu")
    except Exception as exc:
        reporter.fail("Stage-1 checkpoint load", f"failed to load {stage1_checkpoint}: {exc}")
        return

    try:
        normalized_state = extract_stage1_intent_state(checkpoint)
        missing_keys, unexpected_keys = stage2_model.intent_branch.load_state_dict(normalized_state, strict=True)
        if missing_keys or unexpected_keys:
            reporter.fail(
                "Stage-1 -> Stage-2 checkpoint compatibility",
                f"missing_keys={missing_keys}, unexpected_keys={unexpected_keys}",
            )
            return
    except Exception as exc:
        reporter.fail("Stage-1 -> Stage-2 checkpoint compatibility", str(exc))
        return

    reporter.pass_(
        "Stage-1 -> Stage-2 checkpoint compatibility",
        f"{stage1_checkpoint.name} loads into Stage-2 intent_branch with strict=True",
    )


def preflight_stage1(
    stage1_cfg: dict[str, Any],
    reporter: Reporter,
    run_batch_smoke: bool,
    run_model_smoke: bool,
) -> None:
    print("\n" + "=" * 80)
    print("Stage-1 Preflight")
    print("=" * 80)

    dinov3_weights = resolve_project_path(stage1_cfg.get("dinov3_weights"))
    if dinov3_weights and dinov3_weights.exists():
        reporter.pass_("Stage-1 DINO weights", str(dinov3_weights))
    else:
        reporter.fail("Stage-1 DINO weights", f"missing: {dinov3_weights}")

    dataset_paths = resolve_dataset_paths(stage1_cfg)
    existing_paths = [path for path in dataset_paths if path.exists()]
    missing_paths = [path for path in dataset_paths if not path.exists()]
    if existing_paths:
        reporter.pass_("Stage-1 dataset paths", f"existing={len(existing_paths)}")
    if missing_paths:
        reporter.fail("Stage-1 dataset paths", f"missing={missing_paths}")

    stats_path = resolve_project_path(stage1_cfg.get("dataset", {}).get("statistics_path"))
    preprocess_stats = None
    if stats_path is not None:
        preprocess_stats = validate_stats_file(stats_path, reporter, "Stage-1")
    else:
        reporter.warn("Stage-1 stats file", "dataset.statistics_path is not configured; dataset smoke will auto-fit")

    resume_path = stage1_cfg.get("training", {}).get("resume")
    if resume_path:
        resolved_resume = resolve_project_path(resume_path)
        if resolved_resume.exists():
            reporter.pass_("Stage-1 resume checkpoint", str(resolved_resume))
        else:
            reporter.warn("Stage-1 resume checkpoint", f"configured but missing: {resolved_resume}")
    else:
        reporter.pass_("Stage-1 resume checkpoint", "not configured")

    if not run_batch_smoke and not run_model_smoke:
        return

    try:
        from dataset.task_lerobot_dataset import MultiTaskLeRobotDataset
        from dataset.lerobot_dataset import DataCollatorForHumanDemo
    except Exception as exc:
        reporter.fail("Stage-1 imports", f"failed to import dataset/collator: {exc}")
        return

    dataset = None
    batch = None
    stage1_model = None
    try:
        dataset = MultiTaskLeRobotDataset(
            dataset_paths=[str(path) for path in existing_paths],
            sparse_sample_rate=stage1_cfg["dataset"]["sparse_sample_rate"],
            image_size=stage1_cfg["common"]["image_size"],
            split="train",
            val_ratio=stage1_cfg["dataset"]["val_ratio"],
            stage="stage1",
            augment=False,
            video_cache_size=int(stage1_cfg["dataset"].get("video_cache_size", 64)),
            parquet_cache_size=int(stage1_cfg["dataset"].get("parquet_cache_size", stage1_cfg["dataset"].get("parquet_cache _size", 20))),
            preprocess_stats=preprocess_stats,
            statistics_path=None,
            auto_fit_normalizer=preprocess_stats is None,
            normalizer_max_samples=int(stage1_cfg["dataset"].get("normalizer_max_samples", 200_000)),
        )
        if len(dataset) <= 0:
            reporter.fail("Stage-1 dataset smoke", "dataset length is 0")
            return

        reporter.pass_("Stage-1 dataset smoke", f"dataset length={len(dataset)}")
        collator = DataCollatorForHumanDemo()
        sample_count = min(2, len(dataset))
        samples = [dataset[idx] for idx in range(sample_count)]
        batch = collator(samples)

        action_lengths = [int(sample["demo_action"].shape[0]) for sample in samples]
        vision_lengths = [int(sample["demo_vision_features"].shape[0]) for sample in samples]
        check_left_padding(batch["attention_mask"], action_lengths, "Stage-1 action padding", reporter)
        check_left_padding(batch["vision_attention_mask"], vision_lengths, "Stage-1 vision padding", reporter)

        if run_model_smoke:
            from models.dexterous_mapping_runner import DexterousMappingRunner

            stage1_model = DexterousMappingRunner(
                action_dim=stage1_cfg["common"]["action_dim"],
                pred_horizon=stage1_cfg["common"]["pred_horizon"],
                config=stage1_cfg["model"],
                vision_dim=stage1_cfg["model"]["vision_dim"],
                intent_cond_len=stage1_cfg["model"]["intent_cond_len"],
                vision_cond_len=stage1_cfg["model"]["vision_cond_len"],
                proprio_dim=stage1_cfg["model"]["proprio_dim"],
                dtype=torch.float32,
            )
            stage1_model.setup_stage1_training()
            dummy_vision = build_dummy_intent_vision_features(
                batch_size=batch["demo_action"].shape[0],
                t_sparse=batch["demo_vision_features"].shape[1],
                vision_dim=stage1_cfg["model"]["vision_dim"],
                vision_token_mode=stage1_model.intent_branch.vision_token_mode,
                image_size=stage1_cfg["common"]["image_size"],
                device=torch.device("cpu"),
            )
            combined_mask = batch["valid_mask"].float() * batch["attention_mask"].unsqueeze(-1).float()
            loss_dict = stage1_model.compute_loss_stage1(
                dummy_vision,
                batch["demo_action"].float(),
                combined_mask,
                mask_ratio=float(stage1_cfg["training"]["mask_ratio"]),
                vision_attention_mask=batch["vision_attention_mask"],
            )
            loss = loss_dict["loss"]
            if torch.isfinite(loss):
                reporter.pass_("Stage-1 model smoke", f"finite loss={float(loss):.6f}")
            else:
                reporter.fail("Stage-1 model smoke", f"non-finite loss={loss}")
    except Exception as exc:
        reporter.fail(
            "Stage-1 smoke",
            f"{exc}\n{traceback.format_exc(limit=2)}",
        )
    finally:
        del batch
        del dataset
        del stage1_model


def preflight_stage2(
    stage2_cfg: dict[str, Any],
    reporter: Reporter,
    run_batch_smoke: bool,
    run_model_smoke: bool,
    stage1_cfg: Optional[dict[str, Any]] = None,
) -> None:
    from dataset.action_preprocessing import (
        require_action_normalizer_stats,
        resolve_action_normalizer_representation,
    )
    from dataset.stage2_target_representation import resolve_future_wrist_target_mode

    print("\n" + "=" * 80)
    print("Stage-2 Preflight")
    print("=" * 80)

    dinov3_weights = resolve_project_path(stage2_cfg.get("dinov3_weights"))
    if dinov3_weights and dinov3_weights.exists():
        reporter.pass_("Stage-2 DINO weights", str(dinov3_weights))
    else:
        reporter.fail("Stage-2 DINO weights", f"missing: {dinov3_weights}")

    dataset_paths = resolve_dataset_paths(stage2_cfg)
    existing_paths = [path for path in dataset_paths if path.exists()]
    missing_paths = [path for path in dataset_paths if not path.exists()]
    if existing_paths:
        reporter.pass_("Stage-2 dataset paths", f"existing={len(existing_paths)}")
    if missing_paths:
        reporter.fail("Stage-2 dataset paths", f"missing={missing_paths}")

    statistics_path = resolve_project_path(stage2_cfg.get("dataset", {}).get("statistics_path"))
    state_statistics_path = resolve_project_path(
        stage2_cfg.get("dataset", {}).get("state_statistics_path")
    )
    intent_action_statistics_path = resolve_project_path(
        stage2_cfg.get("dataset", {}).get("intent_action_statistics_path")
    )
    preprocess_stats = None
    if statistics_path is not None:
        preprocess_stats = validate_stats_file(statistics_path, reporter, "Stage-2")
    else:
        reporter.warn("Stage-2 stats file", "dataset.statistics_path is not configured")
    intent_action_preprocess_stats = None
    if intent_action_statistics_path is not None:
        intent_action_preprocess_stats = validate_stats_file(
            intent_action_statistics_path,
            reporter,
            "Stage-2 intent action",
        )

    try:
        wrist_target_mode = resolve_future_wrist_target_mode(stage2_cfg)
        reporter.pass_("Stage-2 wrist target mode", wrist_target_mode)
    except Exception as exc:
        reporter.fail("Stage-2 wrist target mode", str(exc))
        wrist_target_mode = "absolute"

    try:
        normalizer_representation = resolve_action_normalizer_representation(stage2_cfg.get("dataset", {}))
        reporter.pass_("Stage-2 action normalizer representation", normalizer_representation)
        if preprocess_stats is not None:
            require_action_normalizer_stats(
                preprocess_stats,
                representation=normalizer_representation,
                stats_path=statistics_path,
            )
            reporter.pass_("Stage-2 stats representation", normalizer_representation)
        if normalizer_representation == "camera_delta_d324_v1":
            if intent_action_preprocess_stats is None:
                reporter.fail(
                    "Stage-2 intent action stats",
                    (
                        "camera_delta_d324_v1 requires "
                        "dataset.intent_action_statistics_path with absolute D324 stats"
                    ),
                )
            else:
                require_action_normalizer_stats(
                    intent_action_preprocess_stats,
                    representation="absolute_d324",
                    stats_path=intent_action_statistics_path,
                )
                reporter.pass_(
                    "Stage-2 intent action stats representation",
                    "absolute_d324",
                )
    except Exception as exc:
        reporter.fail("Stage-2 action normalizer representation", str(exc))
        normalizer_representation = "absolute_d324"

    if preprocess_stats is not None and "action_q01" in preprocess_stats and "action_q99" in preprocess_stats:
        reporter.pass_("Stage-2 action normalizer", "quantile q01/q99 stats available")
    elif preprocess_stats is not None:
        has_actor_stats = (
            "actor_proprio_mean" in preprocess_stats
            and "actor_proprio_std" in preprocess_stats
        )
        has_target_stats = (
            "target_action_mean" in preprocess_stats
            and "target_action_std" in preprocess_stats
        )
        stats_declared_mode = str(preprocess_stats.get("future_wrist_target_mode", "absolute"))

        if has_actor_stats:
            reporter.pass_("Stage-2 actor proprio stats", "actor_proprio_mean/std available")
        else:
            reporter.warn(
                "Stage-2 actor proprio stats",
                "missing actor_proprio_mean/std; actor_proprio will fall back to action_mean/std",
            )

        if wrist_target_mode == "residual_to_actor":
            if has_target_stats and stats_declared_mode == "residual_to_actor":
                reporter.pass_("Stage-2 target stats", "target_action_mean/std match residual_to_actor")
            elif has_target_stats:
                reporter.warn(
                    "Stage-2 target stats",
                    (
                        "target_action_mean/std exist but future_wrist_target_mode in stats does not match "
                        f"(stats={stats_declared_mode!r}, config={wrist_target_mode!r}); "
                        "dataset will fall back to action_mean/std-derived target stats"
                    ),
                )
            else:
                reporter.warn(
                    "Stage-2 target stats",
                    (
                        "residual_to_actor is enabled but stats file lacks target_action_mean/std; "
                        "dataset will fall back to action_mean/std-derived target stats."
                    ),
                )

    task_split_root = resolve_project_path(stage2_cfg.get("dataset", {}).get("task_split_file"))
    if task_split_root is not None:
        if task_split_root.exists():
            missing_split_files = []
            if task_split_root.is_dir():
                for dataset_path in existing_paths:
                    split_file = task_split_root / f"{dataset_path.name}_task_split.json"
                    if not split_file.exists():
                        missing_split_files.append(split_file)
            if missing_split_files:
                reporter.fail("Stage-2 task split files", f"missing={missing_split_files}")
            else:
                reporter.pass_("Stage-2 task split files", str(task_split_root))
        else:
            reporter.fail("Stage-2 task split files", f"missing: {task_split_root}")
    else:
        reporter.warn("Stage-2 task split files", "dataset.task_split_file is not configured")

    resume_path = resolve_project_path(stage2_cfg.get("resume_checkpoint"))
    if resume_path is None:
        reporter.pass_("Stage-2 resume checkpoint", "not configured")
    elif resume_path.exists():
        reporter.warn("Stage-2 resume checkpoint", f"configured and exists: {resume_path}")
    else:
        reporter.warn("Stage-2 resume checkpoint", f"configured but missing: {resume_path}")

    stage1_checkpoint = resolve_project_path(stage2_cfg.get("stage1_checkpoint"))
    if resume_path is not None and resume_path.exists():
        reporter.warn(
            "Stage-2 stage1 checkpoint precedence",
            "resume_checkpoint exists, so training will resume from Stage-2 instead of reloading Stage-1",
        )
    if stage1_checkpoint is not None and stage1_checkpoint.exists():
        reporter.pass_("Stage-2 stage1 checkpoint path", str(stage1_checkpoint))
    else:
        reporter.fail("Stage-2 stage1 checkpoint path", f"missing: {stage1_checkpoint}")

    stage2_model = None
    if stage1_cfg is not None:
        _, stage2_model = compare_intent_branch_structures(stage1_cfg, stage2_cfg, reporter)
        if stage2_model is not None and stage1_checkpoint is not None and stage1_checkpoint.exists():
            check_stage1_checkpoint_compatibility(stage1_checkpoint, stage2_model, reporter)

    if not run_batch_smoke and not run_model_smoke:
        return

    try:
        from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset, DataCollatorForStage2
    except Exception as exc:
        reporter.fail("Stage-2 imports", f"failed to import dataset/collator: {exc}")
        return

    dataset = None
    batch = None
    try:
        dataset = Stage2CrossCombinationDataset(
            dataset_paths=[str(path) for path in existing_paths],
            n_obs_steps=int(stage2_cfg["dataset"].get("n_obs_steps", 64)),
            pred_horizon=int(stage2_cfg["common"]["pred_horizon"]),
            context_frames=int(stage2_cfg["dataset"].get("context_frames", 30)),
            sparse_sample_rate=int(stage2_cfg["dataset"]["sparse_sample_rate"]),
            image_size=int(stage2_cfg["common"]["image_size"]),
            split="train",
            preload_to_memory=False,
            augment=False,
            use_full_episode=bool(stage2_cfg["dataset"].get("use_full_episode", True)),
            split_by_task=bool(stage2_cfg["dataset"].get("split_by_task", False)),
            task_split_file=str(task_split_root) if task_split_root is not None else None,
            statistics_path=str(statistics_path) if statistics_path is not None else None,
            state_statistics_path=(
                str(state_statistics_path) if state_statistics_path is not None else None
            ),
            intent_action_statistics_path=(
                str(intent_action_statistics_path)
                if intent_action_statistics_path is not None
                else None
            ),
            actor_stride=int(stage2_cfg["dataset"].get("actor_stride", 0)),
            allow_self_combination=bool(stage2_cfg["dataset"].get("allow_self_combination", False)),
            future_wrist_target_mode=wrist_target_mode,
            action_normalizer_representation=normalizer_representation,
            normalizer_max_samples=int(stage2_cfg["dataset"].get("normalizer_max_samples", 200_000)),
            required_data_schema=stage2_cfg["dataset"].get("required_data_schema"),
        )
        if len(dataset) <= 0:
            reporter.fail("Stage-2 dataset smoke", "dataset length is 0")
            return

        reporter.pass_("Stage-2 dataset smoke", f"combination length={len(dataset)}")
        collator = DataCollatorForStage2()
        sample_count = min(2, len(dataset))
        samples = [dataset[idx] for idx in range(sample_count)]
        batch = collator(samples)

        action_lengths = [int(sample["intent_action"].shape[0]) for sample in samples]
        vision_lengths = [int(sample["intent_vision_features"].shape[0]) for sample in samples]
        check_left_padding(batch["intent_action_attention_mask"], action_lengths, "Stage-2 intent action padding", reporter)
        check_left_padding(batch["intent_vision_attention_mask"], vision_lengths, "Stage-2 intent vision padding", reporter)

        for sample_idx, sample in enumerate(samples):
            invalid_energy = (
                sample["action_gt"].float()
                * (1.0 - sample["action_gt_valid_mask"].float())
            ).abs().sum().item()
            if invalid_energy > 1e-5:
                reporter.fail(
                    "Stage-2 invalid GT masking",
                    f"sample={sample_idx} has non-zero action_gt on invalid positions: sum={invalid_energy:.6f}",
                )
                break
        else:
            reporter.pass_("Stage-2 invalid GT masking", "all sampled action_gt tensors are zero on invalid positions")

        if run_model_smoke:
            from models.dexterous_mapping_runner import DexterousMappingRunner

            if stage2_model is None:
                stage2_model = DexterousMappingRunner(
                    action_dim=stage2_cfg["common"]["action_dim"],
                    pred_horizon=stage2_cfg["common"]["pred_horizon"],
                    config=stage2_cfg["model"],
                    vision_dim=stage2_cfg["model"]["vision_dim"],
                    intent_cond_len=stage2_cfg["model"]["intent_cond_len"],
                    vision_cond_len=stage2_cfg["model"]["vision_cond_len"],
                    proprio_dim=stage2_cfg["model"]["proprio_dim"],
                    dtype=torch.float32,
                )

            stage2_model.setup_stage2_training()
            dummy_intent_vision = build_dummy_intent_vision_features(
                batch_size=batch["intent_action"].shape[0],
                t_sparse=batch["intent_vision_features"].shape[1],
                vision_dim=stage2_cfg["model"]["vision_dim"],
                vision_token_mode=stage2_model.intent_branch.vision_token_mode,
                image_size=stage2_cfg["common"]["image_size"],
                device=torch.device("cpu"),
            )
            num_patches = int(stage2_cfg["model"].get("actor_condition", {}).get("num_patches", infer_patch_count(stage2_cfg["common"]["image_size"])))
            dummy_actor_vision = build_dummy_actor_vision_features(
                batch_size=batch["actor_proprio"].shape[0],
                vision_dim=stage2_cfg["model"]["vision_dim"],
                num_patches=num_patches,
                device=torch.device("cpu"),
            )
            loss = stage2_model.compute_loss_stage2(
                intent_vision_features=dummy_intent_vision,
                intent_action=batch["intent_action"].float(),
                actor_vision_features=dummy_actor_vision,
                actor_proprio=batch["actor_proprio"].float(),
                action_gt=batch["action_gt"].float(),
                intent_valid_mask=batch["intent_valid_mask"].float(),
                intent_attention_mask=batch["intent_action_attention_mask"],
                intent_vision_attention_mask=batch["intent_vision_attention_mask"],
                action_gt_valid_mask=batch["action_gt_valid_mask"].float(),
                t_sampling=str(stage2_cfg["training"].get("t_sampling", "uniform")),
                t_logit_mean=float(stage2_cfg["training"].get("t_logit_mean", 0.0)),
                t_logit_std=float(stage2_cfg["training"].get("t_logit_std", 1.0)),
            )
            if torch.isfinite(loss):
                reporter.pass_("Stage-2 model smoke", f"finite loss={float(loss):.6f}")
            else:
                reporter.fail("Stage-2 model smoke", f"non-finite loss={loss}")
    except Exception as exc:
        reporter.fail(
            "Stage-2 smoke",
            f"{exc}\n{traceback.format_exc(limit=2)}",
        )
    finally:
        del batch
        del dataset
        del stage2_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run lightweight preflight checks before long training.")
    parser.add_argument(
        "--stage",
        choices=["stage1", "stage2", "both"],
        default="both",
        help="Which stage to check.",
    )
    parser.add_argument(
        "--stage1_config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "train" / "stage1_lerobot_config.yaml",
        help="Stage-1 config path.",
    )
    parser.add_argument(
        "--stage2_config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "train" / "stage2_vitra_config.yaml",
        help="Stage-2 config path.",
    )
    parser.add_argument(
        "--skip_batch_smoke",
        action="store_true",
        help="Skip dataset + collator smoke test.",
    )
    parser.add_argument(
        "--skip_model_smoke",
        action="store_true",
        help="Skip dummy-feature model forward smoke test.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reporter = Reporter()

    stage1_cfg = None
    stage2_cfg = None

    if args.stage in {"stage1", "both"}:
        if not args.stage1_config.exists():
            reporter.fail("Stage-1 config path", f"missing: {args.stage1_config}")
        else:
            reporter.pass_("Stage-1 config path", str(args.stage1_config))
            stage1_cfg = load_config(args.stage1_config)

    if args.stage in {"stage2", "both"}:
        if not args.stage2_config.exists():
            reporter.fail("Stage-2 config path", f"missing: {args.stage2_config}")
        else:
            reporter.pass_("Stage-2 config path", str(args.stage2_config))
            stage2_cfg = load_config(args.stage2_config)

    if stage1_cfg is not None:
        preflight_stage1(
            stage1_cfg=stage1_cfg,
            reporter=reporter,
            run_batch_smoke=not args.skip_batch_smoke,
            run_model_smoke=not args.skip_model_smoke,
        )

    if stage2_cfg is not None:
        preflight_stage2(
            stage2_cfg=stage2_cfg,
            reporter=reporter,
            run_batch_smoke=not args.skip_batch_smoke,
            run_model_smoke=not args.skip_model_smoke,
            stage1_cfg=stage1_cfg,
        )

    reporter.summary()
    return 1 if reporter.num_fail > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
