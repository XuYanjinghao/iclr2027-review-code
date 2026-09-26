"""Stage-1 latent cache 的路径布局工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .vjepa_feature_cache import (
    checkpoint_file_identity,
    namespaced_cache_dir,
    source_dataset_slug,
    stable_json_hash,
    visual_encoder_metadata,
)


SUPPORTED_STAGE1_LATENT_CACHE_LAYOUTS = {"global", "source_dataset", "dataset_root"}
DEFAULT_STAGE1_LATENT_CACHE_DIR = "stage1_latent_cache/v2_stage2"
LEGACY_GLOBAL_STAGE1_LATENT_CACHE_DIR = "outputs/stage1_latent_cache/v2_stage2"


def normalize_stage1_latent_cache_layout(value: Any | None) -> str:
    """归一化 Stage-1 latent cache 目录布局。"""
    layout = str(value or "global").lower()
    if layout not in SUPPORTED_STAGE1_LATENT_CACHE_LAYOUTS:
        raise ValueError(
            "Stage-1 latent cache_layout must be one of "
            f"{sorted(SUPPORTED_STAGE1_LATENT_CACHE_LAYOUTS)}, got {layout!r}"
        )
    return layout


def normalize_stage1_latent_cache_config(
    config: Mapping[str, Any] | None,
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """归一化训练/预计算共享的 Stage-1 latent cache 配置。"""
    cfg = dict(config or {})
    layout = normalize_stage1_latent_cache_layout(cfg.get("cache_layout", cfg.get("layout", "global")))
    cache_dir = cfg.get("cache_dir", cfg.get("root"))
    if cache_dir is None:
        cache_dir = (
            LEGACY_GLOBAL_STAGE1_LATENT_CACHE_DIR
            if layout == "global"
            else DEFAULT_STAGE1_LATENT_CACHE_DIR
        )

    cache_namespace = str(cfg.get("cache_namespace", "")).strip()
    path = namespaced_cache_dir(cache_dir, cache_namespace)
    if layout == "global":
        if project_root is None:
            project_root = Path(__file__).resolve().parents[1]
        path = path.resolve() if path.is_absolute() else (Path(project_root).resolve() / path).resolve()
    elif path.is_absolute():
        path = path.resolve()

    return {
        **cfg,
        "cache_layout": layout,
        "cache_dir": path,
        "cache_namespace": cache_namespace,
    }


def stage1_latent_cache_namespace(
    config: Mapping[str, Any],
    *,
    project_root: str | Path | None = None,
) -> str:
    """Namespace latent caches by both upstream encoder checkpoints."""
    model_cfg = dict(config.get("model", {}) or {})
    intent_cfg = dict(model_cfg.get("intent_encoder", {}) or {})
    visual_cfg = dict(intent_cfg.get("visual_encoder", {}) or {})
    training_cfg = dict(config.get("training", {}) or {})
    stage2_cfg = dict(training_cfg.get("stage2", {}) or {})
    stage1_checkpoint = stage2_cfg.get("stage1_checkpoint") or training_cfg.get(
        "stage1_checkpoint"
    )
    target_stage1_checkpoint = stage2_cfg.get("target_stage1_checkpoint")
    payload: dict[str, Any] = {
        "visual_encoder": visual_encoder_metadata(
            visual_cfg,
            project_root=project_root,
        ),
        "stage1_checkpoint": (
            None
            if stage1_checkpoint in (None, "")
            else checkpoint_file_identity(
                stage1_checkpoint,
                project_root=project_root,
            )
        ),
        "target_stage1_checkpoint": (
            None
            if target_stage1_checkpoint in (None, "")
            else checkpoint_file_identity(
                target_stage1_checkpoint,
                project_root=project_root,
            )
        ),
    }
    return "stage1_" + stable_json_hash(payload)


def with_stage1_latent_cache_namespace(
    cache_config: Mapping[str, Any] | None,
    full_config: Mapping[str, Any],
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    cfg = dict(cache_config or {})
    cfg["cache_namespace"] = stage1_latent_cache_namespace(
        full_config,
        project_root=project_root,
    )
    return cfg


def resolve_stage1_latent_cache_base(
    cache_dir: str | Path,
    *,
    cache_layout: str = "global",
    source_dataset_path: str | Path | None = None,
) -> Path:
    """解析某个源任务数据集对应的 Stage-1 latent cache 根目录。"""
    layout = normalize_stage1_latent_cache_layout(cache_layout)
    path = Path(cache_dir).expanduser()
    if layout == "global" or path.is_absolute():
        return path.resolve()
    if source_dataset_path is None:
        raise ValueError(f"cache_layout={layout!r} 需要 source_dataset_path。")

    source_dataset = Path(source_dataset_path).expanduser().resolve()
    if layout == "dataset_root":
        return source_dataset.parent / path
    return source_dataset / path


def _normalize_stage1_latent_role(role: str) -> str:
    raw = str(role).lower()
    if raw == "intent":
        return "intent"
    if raw in {"window", "windows"}:
        return "windows"
    raise ValueError(f"未知 Stage-1 latent cache role: {role!r}")


def stage1_latent_cache_role_dir(
    cache_dir: str | Path,
    *,
    split: str,
    role: str,
    cache_layout: str = "global",
    source_dataset_path: str | Path | None = None,
) -> Path:
    """返回 intent/windows 文件所在目录。"""
    layout = normalize_stage1_latent_cache_layout(cache_layout)
    role_dir = _normalize_stage1_latent_role(role)
    base = resolve_stage1_latent_cache_base(
        cache_dir,
        cache_layout=layout,
        source_dataset_path=source_dataset_path,
    )
    out_dir = base / str(split) / role_dir
    if layout == "dataset_root":
        if source_dataset_path is None:
            raise ValueError("dataset_root 布局需要 source_dataset_path。")
        out_dir = out_dir / source_dataset_slug(source_dataset_path)
    return out_dir


def stage1_latent_cache_path(
    cache_dir: str | Path,
    *,
    split: str,
    role: str,
    cache_layout: str = "global",
    global_ep_idx: int | None = None,
    source_dataset_path: str | Path | None = None,
    source_episode_index: int | None = None,
    start_idx: int | None = None,
) -> Path:
    """返回单条 intent/window cache 文件路径。"""
    layout = normalize_stage1_latent_cache_layout(cache_layout)
    role_dir = stage1_latent_cache_role_dir(
        cache_dir,
        split=split,
        role=role,
        cache_layout=layout,
        source_dataset_path=source_dataset_path,
    )
    if layout == "global":
        if global_ep_idx is None:
            raise ValueError("global 布局需要 global_ep_idx。")
        episode_file_idx = int(global_ep_idx)
    else:
        if source_episode_index is None:
            raise ValueError(f"{layout} 布局需要 source_episode_index。")
        episode_file_idx = int(source_episode_index)

    normalized_role = _normalize_stage1_latent_role(role)
    if normalized_role == "intent":
        return role_dir / f"episode_{episode_file_idx:08d}.pt"
    if start_idx is None:
        raise ValueError("window cache path 需要 start_idx。")
    return role_dir / f"episode_{episode_file_idx:08d}_start_{int(start_idx):06d}.pt"


def stage1_latent_manifest_path(
    cache_dir: str | Path,
    *,
    split: str,
    cache_layout: str = "global",
    source_dataset_path: str | Path | None = None,
) -> Path:
    """返回某个 cache base 下当前 split 的 manifest 路径。"""
    base = resolve_stage1_latent_cache_base(
        cache_dir,
        cache_layout=cache_layout,
        source_dataset_path=source_dataset_path,
    )
    return base / str(split) / "manifest.jsonl"
