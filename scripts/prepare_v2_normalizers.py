#!/usr/bin/env python
"""Prepare config-aligned absolute-D324 action/state normalizers for v2 training."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.action_preprocessing import (  # noqa: E402
    action_normalizer_fingerprint,
    load_action_normalizer_stats,
    normalizer_quantiles,
    require_action_normalizer_stats,
    save_action_normalizer_stats,
)
from dataset.lerobot_dataset import LeRobotDataset  # noqa: E402
from scripts.compute_action_normalizer_stats import (  # noqa: E402
    _discover_task_dirs,
    _iter_raw_blocks,
    fit_absolute_quantile_action_normalizer,
)
from train.common.config import load_config, validate_experiment_config  # noqa: E402


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _normalizer_targets(cfg: Mapping[str, Any]) -> dict[str, Path]:
    data_cfg = dict(cfg.get("data", {}))
    targets: dict[str, Path] = {}
    if data_cfg.get("statistics_path"):
        targets["action"] = _resolve_path(data_cfg["statistics_path"])
    if data_cfg.get("state_statistics_path"):
        targets["state"] = _resolve_path(data_cfg["state_statistics_path"])
    return targets


def _iter_dataset_entries(data_cfg: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    inherited_keys = ("task_filter", "source_kind_filter", "required_data_schema")
    global_defaults = {
        key: data_cfg[key]
        for key in inherited_keys
        if key in data_cfg
    }

    def entries(paths: Sequence[Any], inherited: Mapping[str, Any]):
        for entry in paths:
            normalized = dict(inherited)
            if isinstance(entry, Mapping):
                raw_entry = dict(entry)
                if not bool(raw_entry.get("enabled", True)):
                    continue
                normalized.update(raw_entry)
                path = normalized.get(
                    "path", normalized.get("dataset_path", normalized.get("root"))
                )
            else:
                path = entry
                normalized["path"] = path
            if path not in (None, ""):
                normalized["path"] = path
                normalized.setdefault("name", Path(path).name)
                yield normalized

    yield from entries(
        list(data_cfg.get("dataset_paths", []) or []),
        global_defaults,
    )
    for group in list(data_cfg.get("dataset_groups", []) or []):
        if isinstance(group, (str, Path)):
            yield from entries([group], global_defaults)
            continue
        group_cfg = dict(group or {})
        group_defaults = dict(global_defaults)
        group_defaults.update(
            {
                key: group_cfg[key]
                for key in inherited_keys
                if key in group_cfg
            }
        )
        yield from entries(
            list(group_cfg.get("dataset_paths", group_cfg.get("paths", [])) or []),
            group_defaults,
        )
    for source_cfg in dict(data_cfg.get("dataset_sources", {}) or {}).values():
        source = dict(source_cfg or {})
        source_defaults = dict(global_defaults)
        source_defaults.update(
            {
                key: source[key]
                for key in inherited_keys
                if key in source
            }
        )
        yield from entries(
            list(source.get("dataset_paths", source.get("paths", [])) or []),
            source_defaults,
        )


def _selected_task_dirs_for_entries(entries: Iterable[Mapping[str, Any]]) -> list[Path]:
    selected: list[Path] = []
    missing_roots: list[Path] = []
    for entry in entries:
        path_value = entry["path"]
        task_filter = entry.get("task_filter")
        root = _resolve_path(path_value)
        if not root.exists():
            missing_roots.append(root)
            continue
        filter_set = None if task_filter is None else {str(item) for item in task_filter}
        for task_dir in _discover_task_dirs([root], filter_set):
            resolved = task_dir.resolve()
            if resolved not in selected:
                selected.append(resolved)
    if missing_roots:
        joined = "\n  - ".join(str(path) for path in missing_roots)
        raise FileNotFoundError(f"配置中的数据集路径不存在:\n  - {joined}")
    if not selected:
        raise RuntimeError("当前配置和 task_filter 没有选中任何有效 LeRobot task 目录。")
    return selected


def _selected_task_dirs(cfg: Mapping[str, Any]) -> list[Path]:
    return _selected_task_dirs_for_entries(
        _iter_dataset_entries(dict(cfg.get("data", {})))
    )


def _warm_episode_index_caches(
    task_dirs: Sequence[Path],
    *,
    split: str,
    val_ratio: float,
    workers: int,
) -> None:
    """Build/migrate independent task indexes concurrently before stats fitting."""
    workers = min(max(1, int(workers)), len(task_dirs)) if task_dirs else 1
    if workers <= 1:
        return

    def warm(task_dir: Path) -> str | None:
        try:
            LeRobotDataset(
                dataset_path=str(task_dir),
                n_obs_steps=64,
                sparse_sample_rate=30,
                image_size=224,
                split="train" if split == "all" else split,
                val_ratio=val_ratio,
                augment=False,
                stage="stage1",
                verbose=False,
                require_preprocess_stats=False,
                auto_fit_normalizer=False,
                disable_episode_split=(split == "all"),
            )
        except Exception as exc:
            return f"{task_dir}: {exc}"
        return None

    print(f"[normalizer] 并行准备 episode 索引: tasks={len(task_dirs)}, workers={workers}")
    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="normalizer-index",
    ) as executor:
        failures = [failure for failure in executor.map(warm, task_dirs) if failure]
    if failures:
        print(f"[normalizer] episode 索引预热失败 {len(failures)} 项；统计阶段将再次尝试并按原策略跳过")
        for failure in failures[:5]:
            print(f"  [warn] {failure}")


def _normalizer_jobs(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return independent normalizer jobs, preferring per-dataset targets.

    A config must use one unambiguous mode: every enabled source has its own
    ``statistics_path``, or one legacy global ``data.statistics_path`` is used.
    """
    data_cfg = dict(cfg.get("data", {}))
    entries = list(_iter_dataset_entries(data_cfg))
    task_cfg = dict(data_cfg.get("task_normalizer", {}))
    if bool(task_cfg.get("enabled", False)):
        action_filename = str(
            task_cfg.get("action_filename", "action_normalizer_absolute_d324_v1.json")
        )
        state_filename = str(
            task_cfg.get("state_filename", "state_normalizer_absolute_d324_v1.json")
        )
        jobs: list[dict[str, Any]] = []
        for entry in entries:
            task_dirs = _selected_task_dirs_for_entries([entry])
            for task_dir in task_dirs:
                task_name = f"{entry['name']}/{task_dir.name}"
                jobs.extend(
                    [
                        {
                            "name": task_name,
                            "field": "action",
                            "output_path": task_dir / "meta" / action_filename,
                            "entries": [entry],
                            "task_dirs": [task_dir],
                        },
                        {
                            "name": task_name,
                            "field": "state",
                            "output_path": task_dir / "meta" / state_filename,
                            "entries": [entry],
                            "task_dirs": [task_dir],
                        },
                    ]
                )
        unique_jobs: dict[Path, dict[str, Any]] = {}
        for job in jobs:
            output_path = Path(job["output_path"]).resolve()
            unique_jobs.setdefault(output_path, job)
        return list(unique_jobs.values())
    per_dataset = [entry for entry in entries if entry.get("statistics_path")]
    if per_dataset:
        missing = [str(entry["name"]) for entry in entries if not entry.get("statistics_path")]
        if missing:
            raise ValueError(
                "启用逐数据集 action normalizer 后，每个数据集都必须配置 statistics_path；"
                "缺少: " + ", ".join(missing)
            )
        names = [str(entry["name"]) for entry in entries]
        if len(names) != len(set(names)):
            raise ValueError("逐数据集 normalizer 要求 dataset_paths 中的 name 唯一。")
        jobs: list[dict[str, Any]] = []
        for entry in entries:
            jobs.append(
                {
                    "name": str(entry["name"]),
                    "field": "action",
                    "output_path": _resolve_path(entry["statistics_path"]),
                    "entries": [entry],
                }
            )
            if entry.get("state_statistics_path"):
                jobs.append(
                    {
                        "name": str(entry["name"]),
                        "field": "state",
                        "output_path": _resolve_path(entry["state_statistics_path"]),
                        "entries": [entry],
                    }
                )
        return jobs

    return [
        {
            "name": "global",
            "field": field,
            "output_path": path,
            "entries": entries,
        }
        for field, path in _normalizer_targets(cfg).items()
    ]


def _source_identity(task_dirs: Sequence[Path]) -> dict[str, Any]:
    schemas: set[str] = set()
    representations: set[str] = set()
    for task_dir in task_dirs:
        info_path = task_dir / "meta" / "info.json"
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"无法读取 normalizer 数据语义 metadata: {info_path}") from exc
        if info.get("data_schema"):
            schemas.add(str(info["data_schema"]))
        if info.get("representation"):
            representations.add(str(info["representation"]))
    if not schemas:
        raise ValueError("选中的任务缺少 data_schema，不能生成可校验的 normalizer。")
    if not representations:
        raise ValueError("选中的任务缺少 representation，不能生成可校验的 normalizer。")
    return {
        "data_schema": next(iter(schemas)) if len(schemas) == 1 else "mixed",
        "source_representation": (
            next(iter(representations)) if len(representations) == 1 else "mixed"
        ),
        "source_data_schemas": sorted(schemas),
        "source_representations": sorted(representations),
    }


def _is_valid(
    path: Path,
    *,
    field: str,
    required_data_schema: str | None = None,
    required_task_filter: Sequence[str] | None = None,
    required_source_kind_filter: Sequence[str] | None = None,
) -> tuple[bool, str]:
    if not path.is_file():
        return False, "文件不存在"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            return False, "JSON root 必须为 mapping"
        declared_fingerprint = raw.get("statistics_sha256")
        computed_fingerprint = action_normalizer_fingerprint(raw)
        if not declared_fingerprint:
            return False, "缺少 statistics_sha256"
        if str(declared_fingerprint) != computed_fingerprint:
            return False, "statistics_sha256 与 quantile/metadata 内容不匹配"
        stats = load_action_normalizer_stats(path)
        require_action_normalizer_stats(
            stats,
            representation="absolute_d324",
            stats_path=path,
        )
        if int(stats.get("action_dim", 0)) != 324:
            return False, f"action_dim={stats.get('action_dim')!r}，期望 324"
        if str(stats.get("normalization", "")) != "quantile":
            return False, f"normalization={stats.get('normalization')!r}，期望 'quantile'"
        q01, q99 = normalizer_quantiles(stats)
        if q01.shape != (324,) or q99.shape != (324,):
            return False, f"quantile shape={q01.shape}/{q99.shape}，期望 (324,)"
        if not np.isfinite(q01).all() or not np.isfinite(q99).all():
            return False, "quantile 数组含 NaN/Inf"
        actual_field = stats.get("semantic_field")
        if actual_field != field:
            return False, f"semantic_field={actual_field!r}，期望 {field!r}"
        if required_data_schema and stats.get("data_schema") != required_data_schema:
            return False, (
                f"data_schema={stats.get('data_schema')!r}，"
                f"期望 {required_data_schema!r}"
            )
        if required_task_filter is not None:
            expected_tasks = sorted(str(value) for value in required_task_filter)
            actual_tasks = sorted(str(value) for value in stats.get("task_filter", []))
            if actual_tasks != expected_tasks:
                return False, f"task_filter={actual_tasks!r}，期望 {expected_tasks!r}"
        if required_source_kind_filter is not None:
            expected_kinds = sorted(str(value) for value in required_source_kind_filter)
            actual_kinds = sorted(
                str(value) for value in stats.get("source_kind_filter", [])
            )
            if actual_kinds != expected_kinds:
                return False, (
                    f"source_kind_filter={actual_kinds!r}，期望 {expected_kinds!r}"
                )
        if (
            required_data_schema == "d324_state_action_camera_v4"
            and stats.get("source_representation") != "canonical_hand_d324_v1"
        ):
            return False, (
                f"source_representation={stats.get('source_representation')!r}，"
                "期望 'canonical_hand_d324_v1'"
            )
    except Exception as exc:
        return False, str(exc)
    return True, "absolute_d324 quantile metadata 正常"


def _archive_existing_normalizer(path: Path) -> Path | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    digest = str(raw.get("statistics_sha256") or action_normalizer_fingerprint(raw))
    archive = path.parent / "normalizer_versions" / digest / path.name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        shutil.copy2(path, archive)
        print(f"[normalizer] 已保留旧版本: {archive}")
    return archive


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按 v2 训练配置准备 action/state normalizer")
    parser.add_argument("--config", required=True, help="v2 Stage-1 或 Stage-2 训练配置")
    parser.add_argument(
        "--mode",
        choices=["auto", "force", "skip", "check", "verify"],
        default="auto",
        help=(
            "check=只读检查，发现缺失/不兼容返回退出码3；"
            "auto=合法则复用、否则重算；force=强制重算；"
            "verify=最终严格校验且失败即停；skip=完全跳过"
        ),
    )
    parser.add_argument("--split", choices=["train", "val", "all"], default="train")
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--q-low", type=float, default=0.01)
    parser.add_argument("--q-high", type=float, default=0.99)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-to-tasks", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = _resolve_path(args.config)
    cfg = load_config(config_path)
    validate_experiment_config(cfg)
    jobs = _normalizer_jobs(cfg)
    if not jobs:
        raise ValueError(
            "配置未设置逐数据集或全局 statistics_path，无法建立可复现的归一化。"
        )

    print(f"[normalizer] config={config_path}")
    if args.mode == "skip":
        print("[normalizer] mode=skip，跳过统计准备；后续 preflight 仍会检查配置文件。")
        return

    pending: list[dict[str, Any]] = []
    verification_failures: list[str] = []
    for job in jobs:
        field = str(job["field"])
        path = Path(job["output_path"])
        label = f"{job['name']}/{field}"
        required_schemas = {
            str(entry["required_data_schema"])
            for entry in job["entries"]
            if entry.get("required_data_schema")
        }
        required_schema = next(iter(required_schemas)) if len(required_schemas) == 1 else None
        task_filters = {
            tuple(sorted(str(value) for value in entry.get("task_filter", [])))
            for entry in job["entries"]
            if entry.get("task_filter") is not None
        }
        source_kind_filters = {
            tuple(sorted(str(value) for value in entry.get("source_kind_filter", [])))
            for entry in job["entries"]
            if entry.get("source_kind_filter") is not None
        }
        if len(task_filters) > 1 or len(source_kind_filters) > 1:
            raise ValueError(
                f"normalizer job {label} mixes incompatible task/source-kind filters"
            )
        checkpoint_bound_action = field == "action" and any(
            bool(entry.get("checkpoint_bound_action_normalizer", False))
            for entry in job["entries"]
        )
        valid, detail = _is_valid(
            path,
            field=field,
            required_data_schema=required_schema,
            required_task_filter=(
                None if checkpoint_bound_action else next(iter(task_filters), None)
            ),
            required_source_kind_filter=(
                None
                if checkpoint_bound_action
                else next(iter(source_kind_filters), None)
            ),
        )
        if checkpoint_bound_action and valid:
            print(
                f"[normalizer] 复用 checkpoint-bound {label}: {path} ({detail})"
            )
        elif args.mode in {"auto", "check", "verify"} and valid:
            print(f"[normalizer] 复用 {label}: {path} ({detail})")
        elif args.mode in {"check", "verify"}:
            verification_failures.append(f"{label}: {path} ({detail})")
        else:
            reason = "mode=force" if args.mode == "force" else detail
            print(f"[normalizer] 需要计算 {label}: {path} ({reason})")
            pending.append(job)
    if verification_failures:
        message = (
            "normalizer 文件检查失败:\n  - "
            + "\n  - ".join(verification_failures)
        )
        if args.mode == "check":
            print(message, file=sys.stderr)
            raise SystemExit(3)
        raise ValueError(
            message + "\n训练不会启动。"
        )
    if args.mode in {"check", "verify"}:
        print("[normalizer] 严格校验通过：所有逐数据集文件、D324 维度、语义与指纹均匹配。")
        return
    if not pending:
        print("[normalizer] 所需统计文件均已就绪。")
        return

    data_cfg = dict(cfg.get("data", {}))
    max_samples = int(
        args.max_samples
        if args.max_samples is not None
        else data_cfg.get("normalizer_max_samples", 200_000)
    )
    task_cfg = dict(data_cfg.get("task_normalizer", {}))
    per_task_max_samples = int(task_cfg.get("max_samples", max_samples))
    val_ratio = float(
        args.val_ratio if args.val_ratio is not None else data_cfg.get("val_ratio", 0.1)
    )
    index_build_workers = max(1, int(data_cfg.get("index_build_workers", 1)))
    normalizer_read_workers = max(
        1, int(data_cfg.get("normalizer_read_workers", index_build_workers))
    )
    for job in pending:
        field = str(job["field"])
        output_path = Path(job["output_path"])
        task_dirs = list(job.get("task_dirs") or _selected_task_dirs_for_entries(job["entries"]))
        job_max_samples = per_task_max_samples if job.get("task_dirs") else max_samples
        source_kind_filters = {
            tuple(sorted(str(value) for value in entry.get("source_kind_filter", [])))
            for entry in job["entries"]
            if entry.get("source_kind_filter") is not None
        }
        if len(source_kind_filters) > 1:
            raise ValueError(
                f"normalizer job {job['name']} mixes incompatible source_kind_filter values"
            )
        source_kind_filter = list(next(iter(source_kind_filters), ())) or None
        _warm_episode_index_caches(
            task_dirs,
            split=args.split,
            val_ratio=val_ratio,
            workers=index_build_workers,
        )
        print(
            f"[normalizer] dataset={job['name']}, tasks={len(task_dirs)}, "
            f"split={args.split}, max_samples={job_max_samples}, "
            f"q={args.q_low}/{args.q_high}"
        )
        # 按 task 均衡分配读取预算。旧实现虽然 reservoir 最终只保留
        # max_samples，却仍扫描整个数据集；EgoDex 会无谓读取约 370 GB。
        frames_per_task = max(1, int(math.ceil(job_max_samples / len(task_dirs))))
        print(
            f"[normalizer] task-balanced sampling: "
            f"max_frames_per_task={frames_per_task}"
        )
        stats = fit_absolute_quantile_action_normalizer(
            _iter_raw_blocks(
                task_dirs,
                split=args.split,
                val_ratio=val_ratio,
                field=field,
                max_frames_per_task=frames_per_task,
                read_workers=normalizer_read_workers,
                source_kind_filter=source_kind_filter,
            ),
            q_low=float(args.q_low),
            q_high=float(args.q_high),
            max_samples=job_max_samples,
            seed=int(args.seed),
            source=",".join(str(path) for path in task_dirs),
        )
        stats["semantic_field"] = field
        stats["dataset_name"] = str(job["name"])
        stats["dataset_split"] = args.split
        stats["task_filter"] = sorted(task_dir.name for task_dir in task_dirs)
        if source_kind_filter:
            stats["source_kind_filter"] = sorted(source_kind_filter)
        stats.update(_source_identity(task_dirs))
        _archive_existing_normalizer(output_path)
        saved_path = save_action_normalizer_stats(stats, output_path)
        print(f"[normalizer] 已保存 {job['name']}/{field}: {saved_path}")
        if args.save_to_tasks:
            filename = output_path.name
            for task_dir in task_dirs:
                _archive_existing_normalizer(task_dir / "meta" / filename)
                save_action_normalizer_stats(stats, task_dir / "meta" / filename)


if __name__ == "__main__":
    main()
