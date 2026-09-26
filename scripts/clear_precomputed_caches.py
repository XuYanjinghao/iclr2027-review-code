#!/usr/bin/env python
"""清理离线预计算缓存。

换 Stage-1 checkpoint 后，`precompute_stage1_latents_stage2.py` 生成的
Stage-1 latent cache 会失效；本脚本用于按同一套配置和路径规则删除这些
缓存文件。若同时换了 V-JEPA 权重、采样配置或相机配置，也可以清理
`precompute_vjepa_features.py` 生成的 V-JEPA feature cache。

示例：
    # 默认只 dry-run，先确认将删除哪些文件
    python scripts/clear_precomputed_caches.py --target stage1

    # 真正删除 Stage-1 latent cache
    python scripts/clear_precomputed_caches.py --target stage1 --yes

    # 只预览将要删除的 V-JEPA feature cache（不删除 Stage-1 latent cache）
    python scripts/clear_precomputed_caches.py --target vjepa --vjepa-formats all

    # 只删除 V-JEPA feature cache，并清理空目录
    python scripts/clear_precomputed_caches.py \
      --target vjepa --vjepa-formats all --prune-empty-dirs --yes

    # 同时删除 Stage-1 latent cache 和 V-JEPA feature cache
    python scripts/clear_precomputed_caches.py --target all --yes
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.stage1_latent_cache import (
    DEFAULT_STAGE1_LATENT_CACHE_DIR,
    SUPPORTED_STAGE1_LATENT_CACHE_LAYOUTS,
    normalize_stage1_latent_cache_config,
    stage1_latent_cache_path,
    stage1_latent_cache_role_dir,
    stage1_latent_manifest_path,
    with_stage1_latent_cache_namespace,
)
from dataset.vjepa_feature_cache import (
    SUPPORTED_VJEPA_CACHE_LAYOUTS,
    SUPPORTED_VJEPA_FEATURE_FORMATS,
    normalize_vjepa_cache_layout,
    namespaced_cache_dir,
    resolve_vjepa_cache_base,
    visual_encoder_metadata,
    vjepa_cache_namespace,
    vjepa_feature_cache_path,
)


@dataclass(frozen=True)
class CacheEntry:
    """一条待清理的已存在文件。"""

    path: Path
    target: str
    kind: str
    split: str
    prune_root: Path | None = None


def _resolve_project_path(path_like: str | Path) -> Path:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def _load_config(path: str | Path) -> dict[str, Any]:
    from train.common.config import load_config

    return load_config(path)


@contextmanager
def _dataset_log_context(verbose: bool):
    """默认屏蔽数据集构建时和清理无关的大量扫描日志。"""
    if verbose:
        yield
        return
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            yield


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(value) < 1024.0 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{size} B"


def _path_size(path: Path) -> int:
    try:
        return int(path.stat().st_size)
    except OSError:
        return 0


def _add_existing_entry(
    entries: dict[Path, CacheEntry],
    path: str | Path,
    *,
    target: str,
    kind: str,
    split: str,
    prune_root: str | Path | None = None,
) -> None:
    path = Path(path).expanduser()
    if not (path.is_file() or path.is_symlink()):
        return
    resolved_path = path.resolve()
    entries.setdefault(
        resolved_path,
        CacheEntry(
            path=resolved_path,
            target=target,
            kind=kind,
            split=split,
            prune_root=Path(prune_root).expanduser().resolve() if prune_root is not None else None,
        ),
    )


def _normalize_splits(value: Sequence[str] | None, default: Sequence[str]) -> list[str]:
    raw_splits = list(value) if value is not None else list(default)
    splits: list[str] = []
    for split in raw_splits:
        split = str(split)
        if split not in {"train", "val"}:
            raise ValueError(f"--splits 只支持 train/val，当前为 {split!r}")
        if split not in splits:
            splits.append(split)
    return splits


def _normalize_roles(value: Sequence[str] | None) -> list[str]:
    raw_roles = list(value) if value is not None else ["intent", "windows"]
    roles: list[str] = []
    for role in raw_roles:
        role = str(role).lower()
        if role == "window":
            role = "windows"
        if role not in {"intent", "windows"}:
            raise ValueError(f"--roles 只支持 intent/windows，当前为 {role!r}")
        if role not in roles:
            roles.append(role)
    return roles


def _normalize_vjepa_delete_formats(value: Sequence[str] | None, config_value: Any) -> list[str]:
    raw = list(value) if value is not None else config_value
    if raw is None:
        raw = ["pooled"]
    if isinstance(raw, str):
        raw_items = [raw]
    else:
        raw_items = list(raw)
    if any(str(item).lower() == "all" for item in raw_items):
        return sorted(SUPPORTED_VJEPA_FEATURE_FORMATS)
    formats: list[str] = []
    for item in raw_items:
        name = str(item).lower()
        candidates = sorted(SUPPORTED_VJEPA_FEATURE_FORMATS) if name == "both" else [name]
        for candidate in candidates:
            if candidate not in SUPPORTED_VJEPA_FEATURE_FORMATS:
                raise ValueError(
                    f"V-JEPA feature 格式只支持 {sorted(SUPPORTED_VJEPA_FEATURE_FORMATS)}、both 或 all，"
                    f"当前为 {candidate!r}"
                )
            if candidate not in formats:
                formats.append(candidate)
    return formats


def _stage1_cache_location(
    cfg: Mapping[str, Any],
    *,
    output_dir_override: str | None,
    cache_layout_override: str | None,
) -> tuple[Path, str]:
    data_cfg = dict(cfg.get("data", {}))
    latent_cfg = dict(data_cfg.get("stage1_latent_cache", {}))
    output_dir = (
        output_dir_override
        or latent_cfg.get("cache_dir")
        or latent_cfg.get("root")
        or DEFAULT_STAGE1_LATENT_CACHE_DIR
    )
    cache_layout = cache_layout_override or latent_cfg.get("cache_layout") or latent_cfg.get("layout") or "dataset_root"
    cache_cfg = normalize_stage1_latent_cache_config(
        with_stage1_latent_cache_namespace(
            {"cache_dir": output_dir, "cache_layout": cache_layout},
            cfg,
            project_root=PROJECT_ROOT,
        ),
        project_root=PROJECT_ROOT,
    )
    return Path(cache_cfg["cache_dir"]), str(cache_cfg["cache_layout"])


def collect_stage1_latent_entries(
    *,
    config_path: Path,
    splits_override: Sequence[str] | None,
    roles_override: Sequence[str] | None,
    output_dir_override: str | None,
    cache_layout_override: str | None,
    include_manifest: bool,
    max_episodes: int,
    verbose_dataset_logs: bool,
) -> tuple[dict[Path, CacheEntry], Counter[str]]:
    """按 Stage-1 latent 预计算脚本的路径规则收集已存在缓存文件。"""
    with _dataset_log_context(verbose_dataset_logs):
        from scripts.precompute_stage1_latents_stage2 import (
            _build_stage2_dataset,
            _episode_meta,
        )

    cfg = _load_config(config_path)
    if cfg.get("experiment", {}).get("stage") != "stage2_latent_policy":
        raise ValueError("Stage-1 latent cache 清理需要 v2 stage2_latent_policy 配置。")

    output_dir, cache_layout = _stage1_cache_location(
        cfg,
        output_dir_override=output_dir_override,
        cache_layout_override=cache_layout_override,
    )
    splits = _normalize_splits(splits_override, default=["train", "val"])
    roles = _normalize_roles(roles_override)

    entries: dict[Path, CacheEntry] = {}
    stats: Counter[str] = Counter()
    stats["stage1_splits"] = len(splits)
    stats["stage1_roles"] = len(roles)

    for split in splits:
        with _dataset_log_context(verbose_dataset_logs):
            dataset = _build_stage2_dataset(cfg, split=split, shuffle=False)
        episode_indices = list(range(len(dataset.episodes)))
        if max_episodes > 0:
            episode_indices = episode_indices[:max_episodes]
        stats[f"stage1_{split}_episodes_scanned"] = len(episode_indices)

        manifest_paths: set[Path] = set()
        for ep_idx in episode_indices:
            meta = _episode_meta(dataset, ep_idx)
            source_dataset_path = str(meta["dataset_path"])
            source_episode_index = int(meta["source_episode_index"])
            manifest_paths.add(
                stage1_latent_manifest_path(
                    output_dir,
                    split=split,
                    cache_layout=cache_layout,
                    source_dataset_path=source_dataset_path,
                )
            )

            if "intent" in roles:
                intent_path = stage1_latent_cache_path(
                    output_dir,
                    split=split,
                    role="intent",
                    cache_layout=cache_layout,
                    global_ep_idx=int(ep_idx),
                    source_dataset_path=source_dataset_path,
                    source_episode_index=source_episode_index,
                )
                _add_existing_entry(
                    entries,
                    intent_path,
                    target="stage1",
                    kind="intent",
                    split=split,
                    prune_root=intent_path.parent,
                )

            if "windows" in roles:
                episode_file_idx = int(ep_idx) if cache_layout == "global" else source_episode_index
                window_dir = stage1_latent_cache_role_dir(
                    output_dir,
                    split=split,
                    role="window",
                    cache_layout=cache_layout,
                    source_dataset_path=source_dataset_path,
                )
                pattern = f"episode_{episode_file_idx:08d}_start_*.pt"
                for window_path in sorted(window_dir.glob(pattern)):
                    _add_existing_entry(
                        entries,
                        window_path,
                        target="stage1",
                        kind="window",
                        split=split,
                        prune_root=window_dir,
                    )

        if include_manifest:
            for manifest_path in manifest_paths:
                _add_existing_entry(
                    entries,
                    manifest_path,
                    target="stage1",
                    kind="manifest",
                    split=split,
                )
                _add_existing_entry(
                    entries,
                    manifest_path.parent / "summary.json",
                    target="stage1",
                    kind="summary",
                    split=split,
                )

    return entries, stats


def _vjepa_cache_location(
    precompute_cfg: Mapping[str, Any],
    *,
    cache_dir_override: str | None,
    cache_layout_override: str | None,
) -> tuple[Path, str]:
    cache_layout = normalize_vjepa_cache_layout(
        cache_layout_override or precompute_cfg.get("cache_layout", precompute_cfg.get("layout", "global"))
    )
    cache_dir_value = cache_dir_override or precompute_cfg.get("cache_dir", precompute_cfg.get("output_dir"))
    if cache_dir_value is None:
        cache_dir_value = "vjepa_feature_cache" if cache_layout in {"source_dataset", "dataset_root"} else "outputs/vjepa_feature_cache"
    cache_dir = (
        Path(cache_dir_value).expanduser()
        if cache_layout in {"source_dataset", "dataset_root"}
        else _resolve_project_path(cache_dir_value)
    )
    return cache_dir, cache_layout


def collect_vjepa_entries(
    *,
    config_path: Path,
    splits_override: Sequence[str] | None,
    cache_dir_override: str | None,
    cache_layout_override: str | None,
    formats_override: Sequence[str] | None,
    include_manifest: bool,
    max_samples: int,
    verbose_dataset_logs: bool,
) -> tuple[dict[Path, CacheEntry], Counter[str]]:
    """按 V-JEPA 预计算脚本的路径规则收集已存在缓存文件。"""
    with _dataset_log_context(verbose_dataset_logs):
        from scripts.precompute_vjepa_features import (
            _build_dataset as _build_stage1_dataset,
            _iter_index_records,
            _load_precompute_config,
        )

    precompute_cfg = _load_precompute_config(config_path)
    source_config = _resolve_project_path(
        precompute_cfg.get("source_config", "configs/train/v2_stage1_action_query.yaml")
    )
    train_cfg = _load_config(source_config)
    cache_dir, cache_layout = _vjepa_cache_location(
        precompute_cfg,
        cache_dir_override=cache_dir_override,
        cache_layout_override=cache_layout_override,
    )
    model_cfg = dict(train_cfg.get("model", {}) or {})
    intent_cfg = dict(model_cfg.get("intent_encoder", {}) or {})
    visual_cfg = dict(intent_cfg.get("visual_encoder", {}) or {})
    pooling_cfg = dict(visual_cfg.get("visual_token_pooling", {}) or {})
    cache_dir = namespaced_cache_dir(
        cache_dir,
        vjepa_cache_namespace(
            visual_encoder_metadata(visual_cfg, project_root=PROJECT_ROOT),
            visual_token_pooling=pooling_cfg,
        ),
    )
    feature_formats = _normalize_vjepa_delete_formats(
        formats_override,
        precompute_cfg.get("feature_formats", ["pooled"]),
    )
    splits = _normalize_splits(splits_override, default=[str(split) for split in precompute_cfg.get("splits", ["train", "val"])])
    manifest_name = str(precompute_cfg.get("manifest_name", "manifest.jsonl"))

    entries: dict[Path, CacheEntry] = {}
    stats: Counter[str] = Counter()
    stats["vjepa_splits"] = len(splits)
    stats["vjepa_formats"] = len(feature_formats)

    for split in splits:
        with _dataset_log_context(verbose_dataset_logs):
            dataset = _build_stage1_dataset(train_cfg, split=split)
        records = list(_iter_index_records(dataset))
        if max_samples > 0:
            records = records[:max_samples]
        stats[f"vjepa_{split}_episodes_scanned"] = len(records)

        manifest_paths: set[Path] = set()
        for record in records:
            cache_base = resolve_vjepa_cache_base(
                cache_dir,
                dataset_path=record["source_dataset_path"],
                cache_layout=cache_layout,
                dataset_root_path=record["dataset_root_path"],
            )
            manifest_paths.add(cache_base / manifest_name)
            for feature_format in feature_formats:
                cache_path = vjepa_feature_cache_path(
                    cache_dir,
                    dataset_path=record["source_dataset_path"],
                    episode_index=int(record["episode_index"]),
                    feature_format=feature_format,
                    cache_layout=cache_layout,
                    dataset_root_path=record["dataset_root_path"],
                )
                _add_existing_entry(
                    entries,
                    cache_path,
                    target="vjepa",
                    kind=feature_format,
                    split=split,
                    prune_root=cache_path.parent,
                )

        if include_manifest:
            for manifest_path in manifest_paths:
                _add_existing_entry(
                    entries,
                    manifest_path,
                    target="vjepa",
                    kind="manifest",
                    split=split,
                )

    return entries, stats


def _merge_entries(*groups: dict[Path, CacheEntry]) -> dict[Path, CacheEntry]:
    merged: dict[Path, CacheEntry] = {}
    for group in groups:
        for path, entry in group.items():
            merged.setdefault(path, entry)
    return merged


def _print_summary(entries: dict[Path, CacheEntry], stats: Counter[str], *, list_limit: int) -> None:
    total_bytes = sum(_path_size(path) for path in entries)
    print(f"扫描统计: {dict(stats)}")
    print(f"匹配到已存在文件: {len(entries)} 个，总大小约 {_format_bytes(total_bytes)}")

    by_kind = Counter((entry.target, entry.kind, entry.split) for entry in entries.values())
    for (target, kind, split), count in sorted(by_kind.items()):
        print(f"  - {target}/{kind}/{split}: {count}")

    if not entries:
        return

    print("文件预览:")
    sorted_entries = sorted(entries.values(), key=lambda item: str(item.path))
    for entry in sorted_entries[: max(0, list_limit)]:
        print(f"  [{entry.target}/{entry.kind}/{entry.split}] {entry.path} ({_format_bytes(_path_size(entry.path))})")
    remaining = len(sorted_entries) - max(0, list_limit)
    if remaining > 0:
        print(f"  ... 还有 {remaining} 个文件未展示，可用 --list-limit 调整")


def _delete_entries(entries: dict[Path, CacheEntry]) -> tuple[int, int]:
    deleted = 0
    deleted_bytes = 0
    for path in sorted(entries):
        size = _path_size(path)
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        deleted += 1
        deleted_bytes += size
    return deleted, deleted_bytes


def _prune_empty_dirs(entries: dict[Path, CacheEntry]) -> int:
    pruned = 0
    candidates: list[tuple[Path, Path]] = []
    for entry in entries.values():
        if entry.prune_root is None:
            continue
        candidates.append((entry.path.parent, entry.prune_root))

    for directory, root in sorted(set(candidates), key=lambda item: len(item[0].parts), reverse=True):
        current = directory
        while True:
            try:
                current.relative_to(root)
            except ValueError:
                break
            try:
                current.rmdir()
            except OSError:
                break
            pruned += 1
            if current == root:
                break
            current = current.parent
    return pruned


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "清理 precompute_stage1_latents_stage2.py 和 precompute_vjepa_features.py "
            "生成的离线缓存。默认只做 dry-run；真正删除需要加 --yes。"
        )
    )
    parser.add_argument(
        "--target",
        default="stage1",
        choices=["stage1", "vjepa", "all"],
        help="清理目标；换 Stage-1 checkpoint 通常只需要 stage1",
    )
    parser.add_argument("--yes", action="store_true", help="确认执行删除；不加该参数只打印 dry-run 结果")
    parser.add_argument("--splits", nargs="+", default=None, help="覆盖要清理的 split，默认按各预计算脚本/配置推断")
    parser.add_argument("--keep-manifest", action="store_true", help="只删除 .pt cache，保留 manifest.jsonl/summary.json")
    parser.add_argument("--prune-empty-dirs", action="store_true", help="删除文件后顺手移除空的 cache 子目录")
    parser.add_argument("--list-limit", type=int, default=40, help="dry-run/摘要中最多展示多少个文件路径")
    parser.add_argument("--verbose-dataset-logs", action="store_true", help="显示数据集构建日志；默认屏蔽无关扫描输出")

    parser.add_argument("--stage2-config", default="configs/train/v2_stage2_latent_policy.yaml", help="Stage-2 配置文件")
    parser.add_argument("--stage1-output-dir", default=None, help="覆盖 Stage-1 latent cache 输出目录")
    parser.add_argument(
        "--stage1-cache-layout",
        default=None,
        choices=sorted(SUPPORTED_STAGE1_LATENT_CACHE_LAYOUTS),
        help="覆盖 Stage-1 latent cache 布局",
    )
    parser.add_argument("--roles", nargs="+", default=None, help="Stage-1 latent role: intent/windows，默认两者都清")
    parser.add_argument("--max-episodes", type=int, default=0, help="调试用：每个 split 最多扫描多少个 Stage-2 episode，0 表示不限制")

    parser.add_argument("--vjepa-config", default="configs/vjepa_extraction/vjepa_precompute.yaml", help="V-JEPA 预计算配置 YAML")
    parser.add_argument("--vjepa-cache-dir", default=None, help="覆盖 V-JEPA feature cache 目录")
    parser.add_argument(
        "--vjepa-cache-layout",
        default=None,
        choices=sorted(SUPPORTED_VJEPA_CACHE_LAYOUTS),
        help="覆盖 V-JEPA feature cache 布局",
    )
    parser.add_argument(
        "--vjepa-formats",
        nargs="+",
        default=None,
        help="覆盖 V-JEPA feature 格式：pooled/unpooled/both/all，默认读取 vjepa config",
    )
    parser.add_argument("--max-samples", type=int, default=0, help="调试用：每个 split 最多扫描多少个 V-JEPA episode，0 表示不限制")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    include_manifest = not args.keep_manifest

    groups: list[dict[Path, CacheEntry]] = []
    all_stats: Counter[str] = Counter()

    if args.target in {"stage1", "all"}:
        stage1_entries, stage1_stats = collect_stage1_latent_entries(
            config_path=_resolve_project_path(args.stage2_config),
            splits_override=args.splits,
            roles_override=args.roles,
            output_dir_override=args.stage1_output_dir,
            cache_layout_override=args.stage1_cache_layout,
            include_manifest=include_manifest,
            max_episodes=int(args.max_episodes),
            verbose_dataset_logs=bool(args.verbose_dataset_logs),
        )
        groups.append(stage1_entries)
        all_stats.update(stage1_stats)

    if args.target in {"vjepa", "all"}:
        vjepa_entries, vjepa_stats = collect_vjepa_entries(
            config_path=_resolve_project_path(args.vjepa_config),
            splits_override=args.splits,
            cache_dir_override=args.vjepa_cache_dir,
            cache_layout_override=args.vjepa_cache_layout,
            formats_override=args.vjepa_formats,
            include_manifest=include_manifest,
            max_samples=int(args.max_samples),
            verbose_dataset_logs=bool(args.verbose_dataset_logs),
        )
        groups.append(vjepa_entries)
        all_stats.update(vjepa_stats)

    entries = _merge_entries(*groups)
    _print_summary(entries, all_stats, list_limit=int(args.list_limit))

    if not args.yes:
        print("dry-run 完成：没有删除任何文件。确认无误后加 --yes 执行删除。")
        return

    deleted, deleted_bytes = _delete_entries(entries)
    pruned = _prune_empty_dirs(entries) if args.prune_empty_dirs else 0
    print(f"删除完成: files={deleted}, bytes={_format_bytes(deleted_bytes)}, pruned_empty_dirs={pruned}")


if __name__ == "__main__":
    main()
