"""
Unified dataset conversion entrypoint.

This script wraps all project converters and keeps the common knobs in one
place: dataset selection, output resolution, worker count, resume behavior, and
dataset-specific options such as DexJoCo Allegro model handling.
"""

from __future__ import annotations

import argparse
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.converter.arctic_converter import ARCTICConverter
from dataset.converter.base_converter import BaseDatasetConverter, get_default_mano_model_path
from dataset.converter.dexjoco_converter import (
    SOURCE_SUBSETS,
    DexJoCoConverter,
    default_allegro_model_path,
    download_allegro_model,
    validate_allegro_model,
)
from dataset.converter.dexybc_converter import DexYCBConverter
from dataset.converter.egodex_converter import EgoDexConverter
from dataset.converter.egoverse_converter import EgoVerseConverter
from dataset.converter.h2o_converter import H2OConverter
from dataset.converter.hoi4d_converter import HOI4DConverter
from dataset.converter.hot3d_converter import HOT3DConverter
from dataset.converter.taco_converter import TACOConverter

try:
    import yaml
except ImportError:  # pragma: no cover - handled at runtime with a clearer message.
    yaml = None


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    converter_class: Type[BaseDatasetConverter]
    input_subdir: str
    output_subdir: str
    aliases: Tuple[str, ...] = ()
    needs_mano: bool = True
    description: str = ""


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "TACO": DatasetSpec("TACO", TACOConverter, "TACO", "TACO"),
    "ARCTIC": DatasetSpec("ARCTIC", ARCTICConverter, "ARCTIC", "ARCTIC"),
    "DexYCB": DatasetSpec("DexYCB", DexYCBConverter, "DexYCB", "DexYCB", aliases=("DEXYCB", "DexYBC")),
    "HOI4D": DatasetSpec("HOI4D", HOI4DConverter, "HOI4D", "HOI4D"),
    "H2O": DatasetSpec("H2O", H2OConverter, "H2O", "H2O"),
    "HOT3D_Aria": DatasetSpec(
        "HOT3D_Aria",
        HOT3DConverter,
        "HOT3D_Aria",
        "HOT3D_Aria",
        aliases=("HOT3D",),
    ),
    "DexJoCo": DatasetSpec(
        "DexJoCo",
        DexJoCoConverter,
        "DexJoCo-Datasets-LeRobot",
        "DexJoCo-Datasets-LeRobot-converted",
        aliases=("DexJoCo-Datasets-LeRobot", "Allegro", "DexJoCo_Allegro"),
        needs_mano=False,
        description="DexJoCo LeRobot v3 Allegro Hand dataset",
    ),
    "EgoDex": DatasetSpec(
        "EgoDex",
        EgoDexConverter,
        "egodex",
        "EgoDex_384_canonical_d324_camera_v4",
        aliases=("EGODEX",),
        needs_mano=False,
        description="EgoDex egocentric human manipulation dataset",
    ),
    "EgoVerse": DatasetSpec(
        "EgoVerse",
        EgoVerseConverter,
        "egoverse_mecka_human_bimanual_task10",
        "EgoVerse_384_canonical_d324_camera_v4",
        aliases=("EGOVERSE",),
        needs_mano=False,
        description="EgoVerse task-stratified human Zarr v3 dataset",
    ),
}

DEFAULT_DATASET_ORDER = list(DATASET_SPECS.keys())

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "conversion" / "data_conversion.yaml"

DEFAULT_OPTIONS: Dict[str, Any] = {
    "datasets": ["all"],
    "input_base_dir": str(PROJECT_ROOT.parent / "data"),
    "output_base_dir": str(PROJECT_ROOT / "processed_data"),
    "input_path": [],
    "output_path": [],
    "target_image_size": 224,
    "fps": 30.0,
    "num_workers": 4,
    "parallel_mode": "auto",
    "start_from_dataset": None,
    "start_from_task": None,
    "resume": False,
    "dry_run": False,
    "skip_on_error": False,
    "apply_camera_alignment": False,
    "apply_augmentation": False,
    "mano_model_path": None,
    "hot3d_use_test_split": False,
    "allegro_model_path": str(default_allegro_model_path()),
    "download_allegro_model": False,
    "overwrite_model": False,
    "dexjoco_subsets": SOURCE_SUBSETS,
    "dexjoco_task": None,
    "max_episodes_per_task": None,
    "max_frames_per_episode": None,
    "skip_videos": False,
    "parquet_cache_size": 2,
    "egodex_require_all_parts": True,
    "egodex_parts": None,
    "egodex_convert_videos": True,
    "egodex_convert_actions": True,
    "egodex_video_manifest_name": "video_only_conversion_manifest.jsonl",
    "egodex_archive_legacy_actions": False,
    "egodex_shard_max_frames": 250_000,
    "egodex_shard_max_episodes": 512,
    "egodex_validation_percent": 1,
    "egodex_split_seed": 42,
    "egodex_confidence_threshold": 0.05,
    "egodex_min_valid_joints": 12,
    "egodex_max_canonical_fk_rmse_m": 0.02,
    "egodex_max_rotation_jump_degrees": 90.0,
    "egodex_canonical_smoothing_window": 5,
    "egodex_video_crf": 18,
    "egodex_video_preset": "medium",
    "egodex_video_gop": 30,
    "egodex_checksum_sources": True,
    "egodex_min_free_gb": 100.0,
    "egoverse_manifest_name": "task_stratified_manifest.csv",
}


def _alias_map() -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for canonical, spec in DATASET_SPECS.items():
        mapping[canonical.lower()] = canonical
        for alias in spec.aliases:
            mapping[alias.lower()] = canonical
    return mapping


DATASET_ALIASES = _alias_map()


def split_dataset_names(value: Any) -> List[str]:
    """Split dataset selectors from CLI/YAML friendly separators."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        names: List[str] = []
        for item in value:
            names.extend(split_dataset_names(item))
        return names
    text = str(value).strip()
    if not text:
        return []
    return [part for part in re.split(r"[\s,，、;；]+", text) if part]


def canonical_dataset_name(name: str) -> str:
    key = name.strip()
    if key.lower() == "all":
        return "all"
    canonical = DATASET_ALIASES.get(key.lower())
    if canonical is None:
        supported = ", ".join(DEFAULT_DATASET_ORDER)
        raise ValueError(f"Unsupported dataset {name!r}. Supported datasets: {supported}, all")
    return canonical


def parse_square_size(value: str) -> int:
    text = str(value).strip().lower().replace(" ", "")
    if "x" in text:
        parts = text.split("x")
        if len(parts) != 2 or parts[0] != parts[1]:
            raise argparse.ArgumentTypeError("Only square resolutions are supported, e.g. 224 or 224x224")
        text = parts[0]
    try:
        size = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid resolution: {value!r}") from exc
    if size <= 0:
        raise argparse.ArgumentTypeError("Resolution must be positive")
    return size


def _normalize_config_mapping(config: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten friendly YAML sections into argparse-style option names."""
    normalized: Dict[str, Any] = {}
    for key, value in config.items():
        if key in {"paths", "common", "dexjoco", "hot3d", "egodex", "egoverse"}:
            continue
        normalized[key] = value

    common = config.get("common") or {}
    if not isinstance(common, dict):
        raise ValueError("config section 'common' must be a mapping")
    common_key_map = {
        "resolution": "target_image_size",
        "image_size": "target_image_size",
        "workers": "num_workers",
    }
    for key, value in common.items():
        normalized[common_key_map.get(key, key)] = value

    paths = config.get("paths") or {}
    if not isinstance(paths, dict):
        raise ValueError("config section 'paths' must be a mapping")
    for key in ("input_base_dir", "output_base_dir", "input_path", "output_path", "mano_model_path"):
        if key in paths:
            normalized[key] = paths[key]

    dexjoco = config.get("dexjoco") or {}
    if not isinstance(dexjoco, dict):
        raise ValueError("config section 'dexjoco' must be a mapping")
    dexjoco_key_map = {
        "subsets": "dexjoco_subsets",
        "tasks": "dexjoco_task",
        "task": "dexjoco_task",
    }
    for key, value in dexjoco.items():
        normalized[dexjoco_key_map.get(key, key)] = value

    hot3d = config.get("hot3d") or {}
    if not isinstance(hot3d, dict):
        raise ValueError("config section 'hot3d' must be a mapping")
    hot3d_key_map = {
        "use_test_split": "hot3d_use_test_split",
    }
    for key, value in hot3d.items():
        normalized[hot3d_key_map.get(key, key)] = value

    egodex = config.get("egodex") or {}
    if not isinstance(egodex, dict):
        raise ValueError("config section 'egodex' must be a mapping")
    for key, value in egodex.items():
        normalized[f"egodex_{key}"] = value

    egoverse = config.get("egoverse") or {}
    if not isinstance(egoverse, dict):
        raise ValueError("config section 'egoverse' must be a mapping")
    for key, value in egoverse.items():
        normalized[f"egoverse_{key}"] = value

    return normalized


def load_config_file(config_path: Optional[str]) -> Dict[str, Any]:
    if not config_path:
        return {}
    path = Path(config_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Config file does not exist: {path}")
    if yaml is None:
        raise ImportError("PyYAML is required for --config support. Install pyyaml or run without --config.")
    loaded = yaml.safe_load(path.read_text()) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    return _normalize_config_mapping(loaded)


def _cli_overrides(cli_args: argparse.Namespace) -> Dict[str, Any]:
    return {
        key: value
        for key, value in vars(cli_args).items()
        if key not in {"config", "list_datasets"} and value is not None
    }


def _normalize_merged_options(options: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(options)

    aliases = {
        "scripts": "datasets",
        "image_size": "target_image_size",
        "resolution": "target_image_size",
        "workers": "num_workers",
    }
    for alias, canonical in aliases.items():
        if alias in normalized and canonical not in normalized:
            normalized[canonical] = normalized.pop(alias)

    normalized["datasets"] = split_dataset_names(normalized.get("datasets"))
    if isinstance(normalized.get("dexjoco_subsets"), str):
        normalized["dexjoco_subsets"] = [normalized["dexjoco_subsets"]]
    if isinstance(normalized.get("dexjoco_task"), str):
        normalized["dexjoco_task"] = [normalized["dexjoco_task"]]
    if normalized.get("dexjoco_task") == []:
        normalized["dexjoco_task"] = None
    if isinstance(normalized.get("egodex_parts"), str):
        normalized["egodex_parts"] = [normalized["egodex_parts"]]
    elif normalized.get("egodex_parts") is not None:
        normalized["egodex_parts"] = list(normalized["egodex_parts"])

    for key in ("input_path", "output_path"):
        value = normalized.get(key)
        if value is None:
            normalized[key] = []
        elif isinstance(value, dict):
            normalized[key] = [f"{dataset}={path}" for dataset, path in value.items()]
        elif isinstance(value, str):
            normalized[key] = [value]
        else:
            normalized[key] = list(value)

    if normalized.get("target_image_size") is not None:
        normalized["target_image_size"] = parse_square_size(str(normalized["target_image_size"]))
    if normalized.get("fps") is not None:
        normalized["fps"] = float(normalized["fps"])
    for key in (
        "num_workers", "max_episodes_per_task", "max_frames_per_episode",
        "parquet_cache_size", "egodex_shard_max_frames",
        "egodex_shard_max_episodes", "egodex_validation_percent",
        "egodex_split_seed", "egodex_min_valid_joints",
        "egodex_canonical_smoothing_window",
        "egodex_video_crf", "egodex_video_gop",
    ):
        if normalized.get(key) is not None:
            normalized[key] = int(normalized[key])

    valid_modes = {"auto", "global", "task", "serial"}
    parallel_mode = str(normalized.get("parallel_mode") or "auto").lower()
    if parallel_mode not in valid_modes:
        raise ValueError(f"Unsupported parallel_mode={parallel_mode!r}, expected one of {sorted(valid_modes)}")
    normalized["parallel_mode"] = parallel_mode

    return normalized


def merge_options(cli_args: argparse.Namespace) -> argparse.Namespace:
    merged = dict(DEFAULT_OPTIONS)
    merged.update(load_config_file(cli_args.config))
    merged.update(_cli_overrides(cli_args))
    merged = _normalize_merged_options(merged)
    merged["config"] = cli_args.config
    merged["list_datasets"] = bool(cli_args.list_datasets)
    return argparse.Namespace(**merged)


def parse_path_overrides(items: Optional[Sequence[str]]) -> Dict[str, Path]:
    overrides: Dict[str, Path] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Path override must use DATASET=/path format, got {item!r}")
        name, path = item.split("=", 1)
        canonical = canonical_dataset_name(name)
        if canonical == "all":
            raise ValueError("Path overrides must name a single dataset, not all")
        overrides[canonical] = Path(path).expanduser()
    return overrides


def resolve_datasets(requested: Sequence[str], start_from_dataset: Optional[str]) -> List[str]:
    resolved: List[str] = []
    for name in split_dataset_names(requested):
        canonical = canonical_dataset_name(name)
        if canonical == "all":
            for dataset_name in DEFAULT_DATASET_ORDER:
                if dataset_name not in resolved:
                    resolved.append(dataset_name)
        elif canonical not in resolved:
            resolved.append(canonical)

    if start_from_dataset:
        start_name = canonical_dataset_name(start_from_dataset)
        if start_name == "all":
            raise ValueError("--start_from_dataset cannot be all")
        if start_name not in resolved:
            raise ValueError(f"start_from_dataset={start_name!r} is not in selected datasets: {resolved}")
        resolved = resolved[resolved.index(start_name):]
    return resolved


def print_supported_datasets() -> None:
    print("Supported datasets:")
    for name in DEFAULT_DATASET_ORDER:
        spec = DATASET_SPECS[name]
        aliases = f" aliases={list(spec.aliases)}" if spec.aliases else ""
        note = f" - {spec.description}" if spec.description else ""
        print(f"  {name}: input={spec.input_subdir}, output={spec.output_subdir}{aliases}{note}")


def build_converter_kwargs(
    args: argparse.Namespace,
    spec: DatasetSpec,
    input_path: Path,
    output_path: Path,
    start_from_task: Optional[str],
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "apply_camera_alignment": args.apply_camera_alignment,
        "apply_augmentation": args.apply_augmentation,
        "target_image_size": args.target_image_size,
        "fps": args.fps,
        "num_workers": args.num_workers,
        "parallel_mode": args.parallel_mode,
        "start_from_task": start_from_task,
        "resume": args.resume,
        "create_output_dir": not args.dry_run,
    }

    if spec.needs_mano:
        kwargs["mano_model_path"] = args.mano_model_path or get_default_mano_model_path()

    if spec.name == "HOT3D_Aria":
        kwargs["use_train_split"] = not args.hot3d_use_test_split

    if spec.name == "DexJoCo":
        model_path = Path(args.allegro_model_path or default_allegro_model_path())
        if args.download_allegro_model:
            download_allegro_model(model_path, overwrite=args.overwrite_model)
        validate_allegro_model(model_path)
        kwargs.update({
            "allegro_model_path": str(model_path),
            "subsets": args.dexjoco_subsets,
            "task_filter": args.dexjoco_task,
            "max_episodes_per_task": args.max_episodes_per_task,
            "max_frames_per_episode": args.max_frames_per_episode,
            "skip_videos": args.skip_videos,
            "parquet_cache_size": args.parquet_cache_size,
            "apply_camera_alignment": False,
            "apply_augmentation": False,
        })

    if spec.name in {"EgoDex", "EgoVerse"}:
        kwargs.update({
            "max_episodes_per_task": args.max_episodes_per_task,
            "max_frames_per_episode": args.max_frames_per_episode,
            "skip_videos": args.skip_videos,
            "convert_videos": args.egodex_convert_videos,
            "convert_actions": args.egodex_convert_actions,
            "video_manifest_name": args.egodex_video_manifest_name,
            "archive_legacy_actions": args.egodex_archive_legacy_actions,
            "shard_max_frames": args.egodex_shard_max_frames,
            "shard_max_episodes": args.egodex_shard_max_episodes,
            "validation_percent": args.egodex_validation_percent,
            "split_seed": args.egodex_split_seed,
            "confidence_threshold": args.egodex_confidence_threshold,
            "min_valid_joints": args.egodex_min_valid_joints,
            "max_canonical_fk_rmse_m": args.egodex_max_canonical_fk_rmse_m,
            "max_rotation_jump_degrees": args.egodex_max_rotation_jump_degrees,
            "canonical_smoothing_window": args.egodex_canonical_smoothing_window,
            "video_crf": args.egodex_video_crf,
            "video_preset": args.egodex_video_preset,
            "video_gop": args.egodex_video_gop,
            "checksum_sources": args.egodex_checksum_sources,
            "min_free_gb": args.egodex_min_free_gb,
            "apply_camera_alignment": False,
            "apply_augmentation": False,
        })
        if spec.name == "EgoDex":
            kwargs["require_all_parts"] = args.egodex_require_all_parts
            kwargs["parts"] = args.egodex_parts
        else:
            kwargs["manifest_name"] = args.egoverse_manifest_name

    return kwargs


def summarize_tasks(converter: BaseDatasetConverter, limit: int = 8) -> None:
    tasks = converter.identify_tasks()
    tasks = converter._resolve_start_task(tasks)
    total_episodes = sum(len(episodes) for episodes in tasks.values())
    print(f"  tasks: {len(tasks)}")
    print(f"  episodes: {total_episodes}")
    for idx, (task_id, episodes) in enumerate(sorted(tasks.items())):
        if idx >= limit:
            print(f"  ... {len(tasks) - limit} more tasks")
            break
        print(f"  - {task_id}: {len(episodes)} episodes")


def convert_dataset(
    args: argparse.Namespace,
    dataset_name: str,
    input_path: Path,
    output_path: Path,
    start_from_task: Optional[str],
) -> bool:
    spec = DATASET_SPECS[dataset_name]
    if not input_path.exists():
        message = f"Input path does not exist: {input_path}"
        if args.skip_on_error:
            print(f"ERROR: {message}")
            return False
        raise FileNotFoundError(message)

    print()
    print("=" * 80)
    print(f"Converting dataset: {dataset_name}")
    print("=" * 80)
    print(f"input_path: {input_path}")
    print(f"output_path: {output_path}")
    print(f"target_image_size: {args.target_image_size}")
    print(f"fps: {args.fps}")
    print(f"num_workers: {args.num_workers}")
    print(f"parallel_mode: {args.parallel_mode}")
    print(f"start_from_task: {start_from_task}")
    print(f"resume: {args.resume}")

    try:
        kwargs = build_converter_kwargs(args, spec, input_path, output_path, start_from_task)
        converter = spec.converter_class(**kwargs)
        if args.dry_run:
            print("dry_run: identifying tasks only")
            summarize_tasks(converter)
        else:
            converter.convert_dataset()
        print(f"SUCCESS: {dataset_name}")
        return True
    except Exception as exc:
        print(f"FAILED: {dataset_name}: {exc}")
        traceback.print_exc()
        if args.skip_on_error:
            return False
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert one or more raw datasets to the project task-level LeRobot format",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH) if DEFAULT_CONFIG_PATH.exists() else None,
        help="YAML config path. Defaults to configs/conversion/data_conversion.yaml when it exists.",
    )
    parser.add_argument(
        "--datasets",
        "--scripts",
        nargs="+",
        default=None,
        help="Datasets/converter scripts to run. Use names such as TACO H2O DexJoCo, TACO,H2O,DexJoCo, or all.",
    )
    parser.add_argument("--list_datasets", action="store_true", help="List supported datasets and exit")
    parser.add_argument("--input_base_dir", type=str, default=None, help="Base directory for raw datasets")
    parser.add_argument("--output_base_dir", type=str, default=None, help="Base directory for converted datasets")
    parser.add_argument(
        "--input_path",
        action="append",
        default=None,
        help="Override one input path with DATASET=/path. Can be repeated.",
    )
    parser.add_argument(
        "--output_path",
        action="append",
        default=None,
        help="Override one output path with DATASET=/path. Can be repeated.",
    )
    parser.add_argument(
        "--target_image_size",
        "--image_size",
        "--resolution",
        type=parse_square_size,
        default=None,
        help="Output square video resolution. Accepts 224 or 224x224.",
    )
    parser.add_argument("--fps", type=float, default=None, help="Output video FPS")
    parser.add_argument("--num_workers", "--workers", type=int, default=None, help="Process workers per dataset")
    parser.add_argument(
        "--parallel_mode",
        type=str,
        default=None,
        choices=["auto", "global", "task", "serial"],
        help="Parallel scheduling mode. auto uses global episode scheduling when possible.",
    )
    parser.add_argument("--start_from_dataset", type=str, default=None, help="Start from this selected dataset")
    parser.add_argument("--start_from_task", type=str, default=None, help="Start from this task inside the first selected dataset")
    parser.add_argument("--resume", action="store_true", default=None, help="Skip tasks with a success marker")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Disable resume even if config enables it")
    parser.add_argument("--dry_run", action="store_true", default=None, help="Print resolved config and task counts without converting")
    parser.add_argument("--no-dry-run", dest="dry_run", action="store_false", help="Disable dry_run even if config enables it")
    parser.add_argument("--skip_on_error", action="store_true", default=None, help="Continue with later datasets when one dataset fails")
    parser.add_argument("--no-skip-on-error", dest="skip_on_error", action="store_false", help="Stop on the first dataset error")
    parser.add_argument("--apply_camera_alignment", action="store_true", default=None, help="Apply camera alignment where supported")
    parser.add_argument("--no-apply-camera-alignment", dest="apply_camera_alignment", action="store_false", help="Disable camera alignment")
    parser.add_argument("--apply_augmentation", action="store_true", default=None, help="Apply conversion-time augmentation")
    parser.add_argument("--no-apply-augmentation", dest="apply_augmentation", action="store_false", help="Disable conversion-time augmentation")
    parser.add_argument("--mano_model_path", type=str, default=None, help="MANO model directory")

    parser.add_argument("--hot3d_use_test_split", action="store_true", default=None, help="Use HOT3D test_aria instead of train_aria")

    parser.add_argument(
        "--allegro_model_path",
        type=str,
        default=None,
        help="MuJoCo Menagerie wonik_allegro model directory for DexJoCo",
    )
    parser.add_argument("--download_allegro_model", action="store_true", default=None, help="Download Allegro MJCF/assets before DexJoCo conversion")
    parser.add_argument("--no-download-allegro-model", dest="download_allegro_model", action="store_false", help="Do not download Allegro model")
    parser.add_argument("--overwrite_model", action="store_true", default=None, help="Overwrite existing Allegro model files when downloading")
    parser.add_argument("--no-overwrite-model", dest="overwrite_model", action="store_false", help="Do not overwrite Allegro model files")
    parser.add_argument("--dexjoco_subsets", nargs="+", default=None, help="DexJoCo source subsets to read")
    parser.add_argument("--dexjoco_task", action="append", default=None, help="Only convert this DexJoCo task. Can be repeated.")
    parser.add_argument("--max_episodes_per_task", type=int, default=None, help="Cap episodes per output task where supported")
    parser.add_argument("--max_frames_per_episode", type=int, default=None, help="Cap frames per episode where supported")
    parser.add_argument("--skip_videos", action="store_true", default=None, help="Debugging only: skip or replace real source videos where supported")
    parser.add_argument("--no-skip-videos", dest="skip_videos", action="store_false", help="Read and convert real source videos")
    parser.add_argument(
        "--egodex-part",
        dest="egodex_parts",
        action="append",
        default=None,
        help="Only convert this EgoDex source part (part1..part5). Can be repeated.",
    )
    parser.add_argument(
        "--convert-videos",
        dest="egodex_convert_videos",
        action="store_true",
        default=None,
        help="EgoDex/EgoVerse: convert video components.",
    )
    parser.add_argument(
        "--no-convert-videos",
        dest="egodex_convert_videos",
        action="store_false",
        help="EgoDex/EgoVerse: reuse videos from the video-only manifest.",
    )
    parser.add_argument(
        "--convert-actions",
        dest="egodex_convert_actions",
        action="store_true",
        default=None,
        help="EgoDex/EgoVerse: convert Canonical D324 action components.",
    )
    parser.add_argument(
        "--no-convert-actions",
        dest="egodex_convert_actions",
        action="store_false",
        help="EgoDex/EgoVerse: run video-only conversion.",
    )
    parser.add_argument(
        "--archive-legacy-actions",
        dest="egodex_archive_legacy_actions",
        action="store_true",
        default=None,
        help="Preserve legacy MANO data/meta under _legacy_mano_v3 before v4 action conversion.",
    )
    parser.add_argument(
        "--no-archive-legacy-actions",
        dest="egodex_archive_legacy_actions",
        action="store_false",
        help="Refuse action conversion when legacy task data exists.",
    )
    parser.add_argument(
        "--egoverse_manifest_name",
        type=str,
        default=None,
        help="EgoVerse task selection manifest filename",
    )
    parser.add_argument(
        "--parquet_cache_size",
        type=int,
        default=None,
        help="DexJoCo: source task parquet tables cached per worker; 0 disables caching",
    )
    return merge_options(parser.parse_args())


def main() -> int:
    args = parse_args()
    if args.list_datasets:
        print_supported_datasets()
        return 0

    input_base_dir = Path(args.input_base_dir).expanduser()
    output_base_dir = Path(args.output_base_dir).expanduser()
    input_overrides = parse_path_overrides(args.input_path)
    output_overrides = parse_path_overrides(args.output_path)
    datasets_to_convert = resolve_datasets(args.datasets, args.start_from_dataset)

    print("=" * 80)
    print("Dataset conversion")
    print("=" * 80)
    print(f"config: {args.config}")
    print(f"input_base_dir: {input_base_dir}")
    print(f"output_base_dir: {output_base_dir}")
    print(f"datasets: {datasets_to_convert}")
    print(f"target_image_size: {args.target_image_size}")
    print(f"num_workers: {args.num_workers}")
    print(f"parallel_mode: {args.parallel_mode}")
    print(f"resume: {args.resume}")
    print(f"dry_run: {args.dry_run}")
    if input_overrides:
        print(f"input_path overrides: {input_overrides}")
    if output_overrides:
        print(f"output_path overrides: {output_overrides}")

    results: Dict[str, bool] = {}
    for dataset_index, dataset_name in enumerate(datasets_to_convert):
        spec = DATASET_SPECS[dataset_name]
        input_path = input_overrides.get(dataset_name, input_base_dir / spec.input_subdir)
        output_path = output_overrides.get(dataset_name, output_base_dir / spec.output_subdir)
        dataset_start_task = args.start_from_task if dataset_index == 0 else None
        results[dataset_name] = convert_dataset(
            args=args,
            dataset_name=dataset_name,
            input_path=input_path,
            output_path=output_path,
            start_from_task=dataset_start_task,
        )

    print()
    print("=" * 80)
    print("Conversion summary")
    print("=" * 80)
    success_count = sum(1 for ok in results.values() if ok)
    print(f"success: {success_count}/{len(results)}")
    for dataset_name, ok in results.items():
        print(f"  {'OK' if ok else 'FAILED'} {dataset_name}")
    print(f"output_base_dir: {output_base_dir}")
    return 0 if success_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
