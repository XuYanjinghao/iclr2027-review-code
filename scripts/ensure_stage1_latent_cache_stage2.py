#!/usr/bin/env python
"""检查 v2 Stage-2 训练所需的离线 Stage-1 latent cache 是否已经存在。"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.stage1_latent_cache import (  # noqa: E402
    normalize_stage1_latent_cache_config,
    stage1_latent_cache_path,
    stage1_latent_cache_role_dir,
    stage1_latent_manifest_path,
    with_stage1_latent_cache_namespace,
)
from dataset.action_preprocessing import (  # noqa: E402
    expected_action_normalizer_identity,
    resolve_action_normalizer_representation,
)
from dataset.vjepa_feature_cache import (  # noqa: E402
    checkpoint_file_identity,
    stable_json_hash,
)
from train.common.config import load_config, validate_experiment_config  # noqa: E402


def _dataset_path_from_config_entry(path_cfg: Any) -> str | None:
    if isinstance(path_cfg, dict):
        path = path_cfg.get("path", path_cfg.get("dataset_path", path_cfg.get("root")))
    else:
        path = path_cfg
    if path in (None, ""):
        return None
    return str(path)


def _resolve_dataset_groups(data_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for index, group in enumerate(data_cfg.get("dataset_groups", []) or []):
        group_cfg = dict(group or {})
        paths = list(group_cfg.get("dataset_paths", group_cfg.get("paths", [])) or [])
        group_name = str(group_cfg.get("name", group_cfg.get("group_name", f"dataset_group_{index}")))
        source_type = str(group_cfg.get("source_type", group_cfg.get("type", "dataset")))
        robot_id = str(group_cfg.get("robot_id", group_cfg.get("robot", group_name)))
        for path_cfg in paths:
            path = _dataset_path_from_config_entry(path_cfg)
            if path is None:
                continue
            entries.append(
                {
                    "path": path,
                    "name": group_name,
                    "source_type": source_type,
                    "robot_id": robot_id,
                }
            )
    if entries:
        return entries
    legacy_entries: list[dict[str, Any]] = []
    for path_cfg in data_cfg.get("dataset_paths", []) or []:
        path = _dataset_path_from_config_entry(path_cfg)
        if path is None:
            continue
        legacy_entries.append(
            {
                "path": path,
                "name": Path(path).name,
                "source_type": "human",
                "robot_id": "human",
            }
        )
    return legacy_entries


def _resolve_project_path(path_like: str | Path) -> Path:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def _cache_file_has_content(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _load_cache_payload(path: Path) -> dict[str, Any] | None:
    if not _cache_file_has_content(path):
        return None
    try:
        try:
            payload = torch.load(
                path,
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
        except (TypeError, RuntimeError):
            payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _cache_metadata_matches(
    payload: dict[str, Any],
    expected_metadata: dict[str, Any] | None,
) -> bool:
    if not expected_metadata:
        return True
    metadata = dict(payload.get("metadata", {}))
    legacy_empty_visual_fingerprint = stable_json_hash({})
    for key, expected in expected_metadata.items():
        if expected in (None, ""):
            continue
        actual = metadata.get(key, "")
        if str(actual) == str(expected):
            continue
        if (
            key == "visual_encoder_fingerprint"
            and str(actual) == legacy_empty_visual_fingerprint
        ):
            # Early namespaced caches were generated before the precompute
            # dataset received enriched visual metadata.  The enclosing
            # namespace already fingerprints the visual encoder checkpoint,
            # so accepting this legacy marker cannot cross encoder variants.
            continue
        return False
    return True


def _intent_cache_matches_config(
    path: Path,
    expected_metadata: dict[str, Any] | None = None,
) -> bool:
    payload = _load_cache_payload(path)
    if payload is None:
        return False
    return _cache_metadata_matches(payload, expected_metadata)


def _window_cache_matches_config(
    path: Path,
    cache_cfg: dict[str, Any],
    expected_metadata: dict[str, Any] | None = None,
) -> bool:
    payload = _load_cache_payload(path)
    if payload is None:
        return False
    required_version = int(cache_cfg.get("required_window_cache_version", 0))
    if required_version <= 0:
        return _cache_metadata_matches(payload, expected_metadata)
    if int(payload.get("cache_version", -1)) != required_version:
        return False
    expected_signature = str(cache_cfg.get("window_semantics_signature", ""))
    actual_signature = str(
        dict(payload.get("metadata", {})).get("window_semantics_signature", "")
    )
    return (
        actual_signature == expected_signature
        and _cache_metadata_matches(payload, expected_metadata)
    )


def _expected_cache_normalizer_metadata(
    dataset: Any,
    *,
    role: str,
    stage1_checkpoint_fingerprint: str | None = None,
    episode: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    action_stats = getattr(dataset, "preprocess_stats", None)
    state_stats = getattr(dataset, "state_preprocess_stats", None)
    if episode is not None:
        if role == "intent":
            role_dataset = episode.get("intent_lerobot_ds", episode.get("lerobot_ds"))
            if role_dataset is not None:
                action_stats = getattr(role_dataset, "preprocess_stats", action_stats)
        elif role == "window":
            target_dataset = episode.get("target_lerobot_ds", episode.get("lerobot_ds"))
            actor_dataset = episode.get("actor_lerobot_ds", episode.get("lerobot_ds"))
            if target_dataset is not None:
                action_stats = getattr(target_dataset, "preprocess_stats", action_stats)
            if actor_dataset is not None:
                state_stats = getattr(
                    actor_dataset, "state_preprocess_stats", state_stats
                )
            action_stats = getattr(dataset, "stage1_cache_action_stats", action_stats)
    representation = str(getattr(dataset, "action_normalizer_representation", "absolute_d324"))
    if role == "intent" and representation == "camera_delta_d324_v1":
        action_stats = getattr(dataset, "intent_action_preprocess_stats", None)
        representation = "absolute_d324"
    expected_action = expected_action_normalizer_identity(representation)
    expected = {
        "data_schema": getattr(dataset, "required_data_schema", None),
        "action_statistics_version": expected_action["statistics_version"],
        "action_representation": expected_action["representation"],
        "action_statistics_sha256": (
            None if action_stats is None else action_stats.get("statistics_sha256")
        ),
        "action_semantic_field": "action",
        "visual_encoder_fingerprint": stable_json_hash(
            dict(
                getattr(dataset, "visual_feature_cache", {}).get(
                    "visual_encoder", {}
                )
                or {}
            )
        ),
        "stage1_checkpoint_fingerprint": stage1_checkpoint_fingerprint,
    }
    if role == "window":
        expected.update(
            {
                "state_statistics_sha256": (
                    None if state_stats is None else state_stats.get("statistics_sha256")
                ),
                "state_semantic_field": "state",
            }
        )
    return expected


def _configured_stage1_checkpoint_fingerprint(cfg: Mapping[str, Any]) -> str:
    training_cfg = dict(cfg.get("training", {}) or {})
    stage2_cfg = dict(training_cfg.get("stage2", {}) or {})
    checkpoint_path = stage2_cfg.get("stage1_checkpoint") or training_cfg.get(
        "stage1_checkpoint"
    )
    if checkpoint_path in (None, ""):
        return ""
    return stable_json_hash(
        checkpoint_file_identity(checkpoint_path, project_root=PROJECT_ROOT)
    )


def _iter_required_roles(cache_cfg: dict[str, Any]) -> list[str]:
    roles: list[str] = []
    if bool(cache_cfg.get("use_intent", True)):
        roles.append("intent")
    if bool(cache_cfg.get("use_windows", True)):
        roles.append("windows")
    return roles


def _manifest_has_role(manifest_path: Path, role: str) -> bool:
    if not (manifest_path.is_file() and manifest_path.stat().st_size > 0):
        return False
    normalized_role = "window" if role == "windows" else role
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if f'"role": "{normalized_role}"' in line or f'"role":"{normalized_role}"' in line:
                return True
    return False


def _quick_cache_manifest_candidates(
    *,
    cache_dir: Path,
    cache_layout: str,
    split: str,
    dataset_path: Path,
) -> list[Path]:
    candidates = [
        stage1_latent_manifest_path(
            cache_dir,
            split=split,
            cache_layout=cache_layout,
            source_dataset_path=dataset_path,
        )
    ]
    if cache_layout == "dataset_root" and not cache_dir.is_absolute():
        # quick 检查拿到的是配置里的 dataset root；预计算/训练拿到的是其下的任务目录。
        # dataset_root 布局实际落在 <dataset_root>/<cache_dir>/<split>/manifest.jsonl。
        candidates.append(dataset_path / cache_dir / str(split) / "manifest.jsonl")
    return list(dict.fromkeys(candidates))


def _has_any_cache_for_role(
    *,
    cache_dir: Path,
    cache_layout: str,
    split: str,
    role: str,
    dataset_path: Path,
    cache_cfg: dict[str, Any] | None = None,
) -> bool:
    manifest_paths = _quick_cache_manifest_candidates(
        cache_dir=cache_dir,
        cache_layout=cache_layout,
        split=split,
        dataset_path=dataset_path,
    )
    expected_cfg = dict(cache_cfg or {})
    if role == "windows" and int(expected_cfg.get("required_window_cache_version", 0)) > 0:
        for manifest_path in manifest_paths:
            role_dir = manifest_path.parent / "windows"
            if role_dir.exists() and any(
                _window_cache_matches_config(path, expected_cfg)
                for path in role_dir.rglob("*.pt")
            ):
                return True
        return False

    for manifest_path in manifest_paths:
        if _manifest_has_role(manifest_path, role):
            return True

    role_name = "windows" if role == "windows" else "intent"
    for manifest_path in manifest_paths:
        role_dir = manifest_path.parent / role_name
        if role_dir.exists() and any(_cache_file_has_content(path) for path in role_dir.rglob("*.pt")):
            return True
    return False


def _build_dataset_for_split(cfg: dict[str, Any], *, split: str):
    from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset
    from dataset.temporal_sampling import normalize_temporal_sampling_config
    from train.train import _resolve_dataset_groups as train_resolve_dataset_groups
    from train.train import _resolve_dataset_sources, _resolve_paths, _v2_visual_feature_cache_cfg

    common_cfg = dict(cfg.get("common", {}))
    data_cfg = dict(cfg.get("data", {}))
    model_cfg = dict(cfg.get("model", {}))
    visual_cfg = dict(dict(model_cfg.get("intent_encoder", {})).get("visual_encoder", {}))
    mixing_cfg = dict(data_cfg.get("mixing", {}))
    dataset_sources = train_resolve_dataset_groups(data_cfg) or _resolve_dataset_sources(data_cfg)
    legacy_paths = _resolve_paths(list(data_cfg.get("dataset_paths", [])))
    dataset_variant = str(data_cfg.get("dataset_variant", "stage2_cross"))
    native_observation_latent = dataset_variant == "dexjoco_native_observation_latent_target"
    dataset_cls = Stage2CrossCombinationDataset
    if native_observation_latent:
        from dataset.dexjoco_native_dp_dataset import DexJoCoNativeObservationLatentTargetDataset

        dataset_cls = DexJoCoNativeObservationLatentTargetDataset
    dataset = dataset_cls(
        dataset_paths=legacy_paths,
        dataset_sources=dataset_sources,
        min_episode_frames=2,
        pred_horizon=int(common_cfg.get("pred_horizon", 50)),
        context_frames=int(data_cfg.get("context_frames", 30)),
        sparse_sample_rate=int(data_cfg.get("sparse_sample_rate", 1)),
        image_size=int(common_cfg.get("image_size", 224)),
        split=split,
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        task_filter=data_cfg.get("task_filter"),
        preload_to_memory=False,
        augment=False,
        augmentation_config={},
        split_by_task=bool(data_cfg.get("split_by_task", False)),
        task_split_file=data_cfg.get("task_split_file"),
        statistics_path=(
            data_cfg.get("source_d324_action_statistics_path")
            if native_observation_latent
            else data_cfg.get("statistics_path")
        ),
        state_statistics_path=data_cfg.get("state_statistics_path"),
        intent_action_statistics_path=data_cfg.get("intent_action_statistics_path"),
        shuffle_combinations=False,
        actor_stride=int(data_cfg.get("actor_stride", 0)),
        allow_self_combination=bool(data_cfg.get("allow_self_combination", False)),
        future_wrist_target_mode=str(data_cfg.get("future_wrist_target_mode", "absolute")),
        action_normalizer_representation=(
            "absolute_d324"
            if native_observation_latent
            else resolve_action_normalizer_representation(data_cfg)
        ),
        normalizer_max_samples=int(data_cfg.get("normalizer_max_samples", 200_000)),
        stage2_sampling_ratio=dict(mixing_cfg.get("stage2_sampling_ratio", {})),
        pair_mode=str(mixing_cfg.get("pair_mode", data_cfg.get("pair_mode", "source_ratio"))),
        actor_history_frames=int(data_cfg.get("actor_history_frames", 2)),
        actor_visual_precompute=str(data_cfg.get("actor_visual_precompute", "cached_vjepa")),
        target_visual_frames=int(data_cfg.get("target_visual_frames", 4)),
        target_visual_selection=str(data_cfg.get("target_visual_selection", "action_frame_linspace")),
        task_match_key=str(data_cfg.get("task_match_key", "raw_task_id")),
        temporal_sampling=normalize_temporal_sampling_config(data_cfg.get("temporal_sampling")),
        role_temporal_sampling=dict(data_cfg.get("role_temporal_sampling", {})),
        camera_names=list(data_cfg.get("camera_names", ["first_person"])),
        visual_feature_cache=_v2_visual_feature_cache_cfg(data_cfg, visual_cfg),
        role_visual_feature_cache=dict(data_cfg.get("role_visual_feature_cache", {})),
        task_normalizer=dict(data_cfg.get("task_normalizer", {})),
        stage1_latent_cache={"enabled": False},
        required_data_schema=data_cfg.get("required_data_schema"),
        compact_combinations=True,
        video_cache_size=0,
        parquet_cache_size=int(data_cfg.get("parquet_cache_size", 8)),
        episode_cache_size=0,
        video_decode_threads=int(data_cfg.get("video_decode_threads", 1)),
    )
    if native_observation_latent:
        dataset.prepare_native_action_targets(
            action_statistics_path=data_cfg["statistics_path"],
            allegro_model_path=data_cfg.get("allegro_model_path"),
            native_cache_dir=data_cfg.get("native_observation_state_cache_dir"),
            replay_cache_dir=data_cfg.get("native_observation_replay_cache_dir"),
        )
    return dataset


def _quick_check(cfg: dict[str, Any], *, splits: Iterable[str]) -> tuple[bool, list[str]]:
    data_cfg = dict(cfg.get("data", {}))
    cache_cfg = normalize_stage1_latent_cache_config(
        with_stage1_latent_cache_namespace(
            data_cfg.get("stage1_latent_cache", {}),
            cfg,
            project_root=PROJECT_ROOT,
        ),
        project_root=PROJECT_ROOT,
    )
    roles = _iter_required_roles(cache_cfg)
    cache_dir = Path(cache_cfg["cache_dir"])
    cache_layout = str(cache_cfg["cache_layout"])
    messages: list[str] = []
    complete = True

    for split in splits:
        for source in _resolve_dataset_groups(data_cfg):
            dataset_path = _resolve_project_path(source["path"])
            for role in roles:
                if _has_any_cache_for_role(
                    cache_dir=cache_dir,
                    cache_layout=cache_layout,
                    split=split,
                    role=role,
                    dataset_path=dataset_path,
                    cache_cfg=cache_cfg,
                ):
                    messages.append(f"[{split}] {dataset_path.name} {role}: 已发现缓存")
                else:
                    complete = False
                    messages.append(f"[{split}] {dataset_path.name} {role}: 未发现缓存")
    return complete, messages


def _validate_configured_dataset_paths(cfg: dict[str, Any]) -> tuple[bool, list[str]]:
    data_cfg = dict(cfg.get("data", {}))
    sources = _resolve_dataset_groups(data_cfg)
    if not sources:
        return False, ["配置中没有 data.dataset_groups 或 data.dataset_paths，无法检查 Stage-1 latent cache。"]

    messages: list[str] = []
    ok = True
    for source in sources:
        dataset_path = _resolve_project_path(source["path"])
        if dataset_path.exists():
            messages.append(f"数据集路径存在: {dataset_path}")
        else:
            ok = False
            messages.append(f"数据集路径不存在: {dataset_path}")
    return ok, messages


def _full_check(
    cfg: dict[str, Any],
    *,
    splits: Iterable[str],
    max_missing_report: int,
    workers: int = 1,
    show_progress: bool = True,
) -> tuple[bool, list[str], bool]:
    data_cfg = dict(cfg.get("data", {}))
    cache_cfg = normalize_stage1_latent_cache_config(
        with_stage1_latent_cache_namespace(
            data_cfg.get("stage1_latent_cache", {}),
            cfg,
            project_root=PROJECT_ROOT,
        ),
        project_root=PROJECT_ROOT,
    )
    roles = _iter_required_roles(cache_cfg)
    cache_dir = Path(cache_cfg["cache_dir"])
    cache_layout = str(cache_cfg["cache_layout"])
    messages: list[str] = []
    complete = True
    has_incompatible = False
    stage1_checkpoint_fingerprint = _configured_stage1_checkpoint_fingerprint(cfg)

    workers = max(1, int(workers))

    for split in splits:
        dataset = _build_dataset_for_split(cfg, split=split)
        if len(dataset.episodes) == 0 or len(dataset) == 0:
            messages.append(f"[{split}] 没有可训练组合，跳过缓存检查")
            continue

        missing_examples: list[str] = []
        incompatible_examples: list[str] = []
        checked = Counter()
        missing = Counter()
        incompatible = Counter()
        actor_starts = (
            [dataset._actor_start_indices(ep_idx) for ep_idx in range(len(dataset.episodes))]
            if "windows" in roles
            else [[] for _ in dataset.episodes]
        )
        total = (
            len(dataset.episodes) if "intent" in roles else 0
        ) + sum(len(starts) for starts in actor_starts)
        with (
            ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp.get_context("fork"),
            )
            if workers > 1
            else _NullExecutor()
        ) as executor, tqdm(
            total=total,
            desc=f"stage1-cache:{split}",
            unit="file",
            dynamic_ncols=True,
            disable=not show_progress,
        ) as progress:
            for ep_idx in range(len(dataset.episodes)):
                episode = dataset.episodes[ep_idx]
                source_info = dataset._stage1_latent_source_info(ep_idx)
                if "intent" in roles:
                    intent_expected = _expected_cache_normalizer_metadata(
                        dataset,
                        role="intent",
                        stage1_checkpoint_fingerprint=stage1_checkpoint_fingerprint,
                        episode=episode,
                    )
                    path = stage1_latent_cache_path(
                        cache_dir,
                        split=split,
                        role="intent",
                        cache_layout=cache_layout,
                        global_ep_idx=ep_idx,
                        source_dataset_path=source_info["source_dataset_path"],
                        source_episode_index=source_info["source_episode_index"],
                    )
                    checked["intent"] += 1
                    if not _cache_file_has_content(path):
                        missing["intent"] += 1
                        if len(missing_examples) < max_missing_report:
                            missing_examples.append(str(path))
                    elif not _intent_cache_matches_config(path, intent_expected):
                        incompatible["intent"] += 1
                        if len(incompatible_examples) < max_missing_report:
                            incompatible_examples.append(str(path))
                    progress.update(1)

                if "windows" not in roles:
                    continue

                window_expected = _expected_cache_normalizer_metadata(
                    dataset,
                    role="window",
                    stage1_checkpoint_fingerprint=stage1_checkpoint_fingerprint,
                    episode=episode,
                )
                matcher = partial(
                    _window_cache_matches_config,
                    cache_cfg=cache_cfg,
                    expected_metadata=window_expected,
                )
                starts = actor_starts[ep_idx]
                if starts == [None]:
                    episode_file_idx = (
                        ep_idx
                        if cache_layout == "global"
                        else int(source_info["source_episode_index"])
                    )
                    window_dir = stage1_latent_cache_role_dir(
                        cache_dir,
                        split=split,
                        role="window",
                        cache_layout=cache_layout,
                        source_dataset_path=source_info["source_dataset_path"],
                    )
                    candidates = sorted(window_dir.glob(f"episode_{episode_file_idx:08d}_start_*.pt"))
                    checked["windows"] += 1
                    if not candidates:
                        missing["windows"] += 1
                        if len(missing_examples) < max_missing_report:
                            missing_examples.append(
                                str(
                                    stage1_latent_cache_path(
                                        cache_dir,
                                        split=split,
                                        role="window",
                                        cache_layout=cache_layout,
                                        global_ep_idx=ep_idx,
                                        source_dataset_path=source_info["source_dataset_path"],
                                        source_episode_index=source_info["source_episode_index"],
                                        start_idx=0,
                                    )
                                )
                            )
                    elif not any(executor.map(matcher, candidates, chunksize=16)):
                        incompatible["windows"] += 1
                        if len(incompatible_examples) < max_missing_report:
                            incompatible_examples.append(str(candidates[0]))
                    progress.update(1)
                    continue

                paths = [
                    stage1_latent_cache_path(
                        cache_dir,
                        split=split,
                        role="window",
                        cache_layout=cache_layout,
                        global_ep_idx=ep_idx,
                        source_dataset_path=source_info["source_dataset_path"],
                        source_episode_index=source_info["source_episode_index"],
                        start_idx=int(start_idx),
                    )
                    for start_idx in starts
                ]
                for path, matches in zip(
                    paths,
                    executor.map(matcher, paths, chunksize=16),
                ):
                    checked["windows"] += 1
                    if not _cache_file_has_content(path):
                        missing["windows"] += 1
                        if len(missing_examples) < max_missing_report:
                            missing_examples.append(str(path))
                    elif not matches:
                        incompatible["windows"] += 1
                        if len(incompatible_examples) < max_missing_report:
                            incompatible_examples.append(str(path))
                    progress.update(1)

                progress.set_postfix(
                    missing=sum(missing.values()),
                    incompatible=sum(incompatible.values()),
                    workers=workers,
                    refresh=False,
                )

        if missing:
            complete = False
            messages.append(
                f"[{split}] 缓存不完整: checked={dict(checked)}, missing={dict(missing)}"
            )
            messages.extend(f"  缺失示例: {path}" for path in missing_examples)
        if incompatible:
            complete = False
            has_incompatible = True
            messages.append(
                f"[{split}] 缓存不兼容: checked={dict(checked)}, "
                f"incompatible={dict(incompatible)}"
            )
            messages.extend(f"  不兼容示例: {path}" for path in incompatible_examples)
        if not missing and not incompatible:
            messages.append(f"[{split}] 缓存完整: checked={dict(checked)}")
    return complete, messages, has_incompatible


class _NullExecutor:
    """Small synchronous executor matching the subset used by the checker."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        return None

    @staticmethod
    def map(function, iterable, *, chunksize: int = 1):
        return map(function, iterable)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查 v2 Stage-2 离线 Stage-1 latent cache")
    parser.add_argument("--config", default="configs/train/v2_stage2_latent_policy.yaml", help="Stage-2 配置文件")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"], help="检查的数据划分")
    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="quick",
        help="quick 只确认每个数据集/split/role 已有缓存；full 会逐 episode/window 检查完整性",
    )
    parser.add_argument("--max_missing_report", type=int, default=10, help="full 模式最多打印多少条缺失样例")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, max(1, os.cpu_count() or 1)),
        help="full 模式并发校验 window cache 的进程数；默认最多 8",
    )
    parser.add_argument("--no-progress", action="store_true", help="关闭 full 模式进度条")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    validate_experiment_config(cfg)
    if cfg.get("experiment", {}).get("stage") != "stage2_latent_policy":
        raise ValueError("本脚本只支持 v2 stage2_latent_policy 配置。")

    cache_cfg = dict(cfg.get("data", {}).get("stage1_latent_cache", {}))
    if not bool(cache_cfg.get("enabled", False)):
        print("[stage1-latent-cache] data.stage1_latent_cache.enabled=false，跳过检查。")
        return 0

    paths_ok, path_messages = _validate_configured_dataset_paths(cfg)
    for message in path_messages:
        print(message)
    if not paths_ok:
        print("[stage1-latent-cache] 数据集路径不可用，无法自动检查或预计算缓存。")
        return 1

    if args.mode == "full":
        complete, messages, has_incompatible = _full_check(
            cfg,
            splits=args.splits,
            max_missing_report=max(0, int(args.max_missing_report)),
            workers=max(1, int(args.workers)),
            show_progress=not bool(args.no_progress),
        )
    else:
        complete, messages = _quick_check(cfg, splits=args.splits)
        has_incompatible = False

    for message in messages:
        print(message)
    if complete:
        print("[stage1-latent-cache] 检查通过：当前配置所需缓存已存在。")
        return 0
    if has_incompatible:
        print("[stage1-latent-cache] 检查发现不兼容缓存，需要覆盖重建。")
        return 3
    print("[stage1-latent-cache] 检查发现缺失缓存，需要先运行预计算。")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
