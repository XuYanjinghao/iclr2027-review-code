#!/usr/bin/env python
# coding=utf-8
"""
Generate LeRobot episode index caches for task-level processed datasets.

The cache file is written by dataset.lerobot_dataset.LeRobotDataset as:
    <task_dir>/episode_index_cache.json

Default behavior mirrors the current v2 Stage-1 training config:
    python scripts/generate_episode_cache.py

Useful overrides:
    python scripts/generate_episode_cache.py --config configs/train/v2_stage1_action_query.yaml
    python scripts/generate_episode_cache.py --dataset-paths ../processed_data/H2O ../processed_data_384/DexJoCo-Datasets-LeRobot-converted
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.common.config_loader import load_config


@dataclass(frozen=True)
class CacheOptions:
    n_obs_steps: int = 64
    sparse_sample_rate: int = 8
    image_size: int = 224
    val_ratio: float = 0.1
    stage: str = "stage1"
    split: str = "train"
    parquet_cache_size: int = 20
    normalizer_max_samples: int = 200_000


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_project_path(path_like: str | Path) -> Path:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def split_path_args(values: list[str] | None) -> list[str]:
    if not values:
        return []

    paths: list[str] = []
    for value in values:
        for item in value.replace(",", " ").replace("，", " ").split():
            item = item.strip()
            if item:
                paths.append(item)
    return paths


def pick_data_config(config: dict[str, Any], section: str | None) -> dict[str, Any]:
    if section:
        selected = config.get(section, {})
        if not isinstance(selected, dict):
            raise ValueError(f"Config section {section!r} is not a mapping")
        return selected

    for candidate in ("data", "dataset"):
        selected = config.get(candidate)
        if isinstance(selected, dict) and selected.get("dataset_paths"):
            return selected

    return {}


def options_from_config(config: dict[str, Any], data_cfg: dict[str, Any]) -> CacheOptions:
    common_cfg = config.get("common", {})
    if not isinstance(common_cfg, dict):
        common_cfg = {}

    return CacheOptions(
        n_obs_steps=int(data_cfg.get("n_obs_steps", 64)),
        sparse_sample_rate=int(data_cfg.get("sparse_sample_rate", 8)),
        image_size=int(data_cfg.get("image_size", common_cfg.get("image_size", 224))),
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        stage=str(data_cfg.get("stage", "stage1")),
        split=str(data_cfg.get("split", "train")),
        parquet_cache_size=int(data_cfg.get("parquet_cache_size", 20)),
        normalizer_max_samples=int(data_cfg.get("normalizer_max_samples", 200_000)),
    )


def task_dirs_from_dataset_root(dataset_path: Path) -> list[Path]:
    dataset_meta_path = dataset_path / "dataset_meta.json"
    if dataset_meta_path.exists():
        try:
            meta = load_yaml(dataset_meta_path)
            task_list = meta.get("task_list", [])
            task_ids = [
                str(item.get("task_id"))
                for item in task_list
                if isinstance(item, dict) and item.get("task_id")
            ]
            task_dirs = [dataset_path / task_id for task_id in task_ids]
            existing = [path for path in task_dirs if path.exists()]
            if existing:
                return existing
        except Exception as exc:
            print(f"警告: 无法读取 {dataset_meta_path}: {exc}，改为扫描 task_* 目录")

    return sorted(
        path
        for path in dataset_path.iterdir()
        if path.is_dir() and path.name.startswith("task_")
    )


def generate_cache_for_task(task_path: Path, options: CacheOptions) -> int:
    from dataset.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        dataset_path=str(task_path),
        n_obs_steps=options.n_obs_steps,
        sparse_sample_rate=options.sparse_sample_rate,
        image_size=options.image_size,
        split=options.split,
        val_ratio=options.val_ratio,
        augment=False,
        stage=options.stage,
        verbose=False,
        require_preprocess_stats=False,
        auto_fit_normalizer=False,
        normalizer_max_samples=options.normalizer_max_samples,
        disable_episode_split=True,
    )
    return len(dataset.episodes)


def generate_cache_for_dataset(dataset_path: Path, options: CacheOptions) -> tuple[int, int]:
    from dataset.lerobot_dataset import set_parquet_cache_size

    set_parquet_cache_size(options.parquet_cache_size)

    if (dataset_path / "data").exists():
        num_episodes = generate_cache_for_task(dataset_path, options)
        return 1, num_episodes

    task_dirs = task_dirs_from_dataset_root(dataset_path)
    if not task_dirs:
        print(f"警告: 未在 {dataset_path} 下找到 data/ 或 task_* 任务目录")
        return 0, 0

    total_episodes = 0
    ok_tasks = 0
    failed: list[str] = []
    for task_path in task_dirs:
        try:
            total_episodes += generate_cache_for_task(task_path, options)
            ok_tasks += 1
        except Exception as exc:
            failed.append(f"{task_path.name}: {exc}")

    if failed:
        print(f"  警告: {len(failed)} 个任务缓存生成失败")
        for item in failed[:5]:
            print(f"    - {item}")
        if len(failed) > 5:
            print(f"    ... 以及其他 {len(failed) - 5} 个任务")

    return ok_tasks, total_episodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate episode_index_cache.json for current LeRobot processed data."
    )
    parser.add_argument(
        "--config",
        default="configs/train/v2_stage1_action_query.yaml",
        help="读取数据集路径的训练配置。默认：configs/train/v2_stage1_action_query.yaml",
    )
    parser.add_argument(
        "--config-section",
        default=None,
        help="Config section containing dataset_paths. Defaults to auto-detecting data, then dataset.",
    )
    parser.add_argument(
        "--dataset-paths",
        nargs="+",
        default=None,
        help="Dataset roots or task dirs. Supports space-separated or comma-separated values.",
    )
    parser.add_argument("--n-obs-steps", type=int, default=None)
    parser.add_argument("--sparse-sample-rate", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--stage", default=None)
    parser.add_argument("--split", choices=["train", "val"], default=None)
    parser.add_argument("--parquet-cache-size", type=int, default=None)
    parser.add_argument("--normalizer-max-samples", type=int, default=None)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when any configured dataset path does not exist.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = resolve_project_path(args.config)
    config = load_config(config_path) if config_path.exists() else {}
    data_cfg = pick_data_config(config, args.config_section)
    options = options_from_config(config, data_cfg)

    overrides = {
        "n_obs_steps": args.n_obs_steps,
        "sparse_sample_rate": args.sparse_sample_rate,
        "image_size": args.image_size,
        "val_ratio": args.val_ratio,
        "stage": args.stage,
        "split": args.split,
        "parquet_cache_size": args.parquet_cache_size,
        "normalizer_max_samples": args.normalizer_max_samples,
    }
    options = CacheOptions(
        **{
            field: (value if value is not None else getattr(options, field))
            for field, value in overrides.items()
        }
    )

    cli_paths = split_path_args(args.dataset_paths)
    raw_paths = cli_paths or list(data_cfg.get("dataset_paths", []))
    dataset_paths = [resolve_project_path(path) for path in raw_paths]

    print("=" * 80)
    print("开始生成 Episode 索引缓存")
    print("=" * 80)
    print(f"项目目录: {PROJECT_ROOT}")
    print(f"配置文件: {config_path if config_path.exists() else '未使用'}")
    print(f"数据路径来源: {'命令行 --dataset-paths' if cli_paths else '配置文件 dataset_paths'}")
    print(
        "参数: "
        f"stage={options.stage}, split={options.split}, "
        f"n_obs_steps={options.n_obs_steps}, sparse_sample_rate={options.sparse_sample_rate}, "
        f"image_size={options.image_size}, val_ratio={options.val_ratio}"
    )

    if not dataset_paths:
        print("错误: 未找到数据路径。请在配置中设置 dataset_paths，或使用 --dataset-paths 指定。")
        return 2

    total_datasets = 0
    total_tasks = 0
    total_episodes = 0
    missing_paths: list[Path] = []

    for dataset_path in dataset_paths:
        print("\n" + "-" * 80)
        print(f"处理数据路径: {dataset_path}")
        if not dataset_path.exists():
            missing_paths.append(dataset_path)
            print(f"警告: 路径不存在，跳过: {dataset_path}")
            continue

        ok_tasks, num_episodes = generate_cache_for_dataset(dataset_path, options)
        print(f"完成: {ok_tasks} 个任务目录, {num_episodes} 个 episodes")
        total_datasets += 1
        total_tasks += ok_tasks
        total_episodes += num_episodes

    print("\n" + "=" * 80)
    print("Episode 索引缓存生成结束")
    print("=" * 80)
    print(f"成功处理数据路径: {total_datasets}")
    print(f"成功处理任务目录: {total_tasks}")
    print(f"缓存 episodes: {total_episodes}")

    if missing_paths:
        print(f"缺失路径: {len(missing_paths)}")
        for path in missing_paths:
            print(f"  - {path}")
        if args.strict:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
