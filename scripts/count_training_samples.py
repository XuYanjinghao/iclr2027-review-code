#!/usr/bin/env python
# coding=utf-8
"""
Estimate Stage-1 / Stage-2 sample counts directly from raw datasets.

This script mirrors the current repository behavior as closely as possible:

1. It uses each dataset converter's identify_tasks() logic to enumerate tasks
   and episodes from raw data.
2. It estimates which episodes are actually convertible by checking whether
   the source assets contain at least one usable frame.
3. It computes:
   - converted episode counts
   - Stage-1 sample counts (1 sample = 1 converted episode)
   - Stage-2 pair counts and expanded sample counts based on:
     allow_self_combination / actor_stride / pred_horizon / split mode

Important caveats:
- Counts follow the *current codebase behavior*, not necessarily the official
  dataset paper split definitions.
- H2O currently counts all clips listed in action_train/val/test.txt because
  that is what the converter does today.
- HOT3D currently scans train_aria only because HOT3DConverter defaults to
  use_train_split=True.
- When Stage-2 uses task-level splitting, this script emulates
  scripts/create_stage2_task_split.py with a configurable seed.
- When Stage-2 uses episode-level splitting, this script emulates the current
  LeRobotDataset random split logic (seed=42 by default).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import math
import os
import pickle
import random
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "0")

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.common.config_loader import load_config


@dataclass(frozen=True)
class DatasetSpec:
    raw_name: str
    processed_name: str
    module_name: str
    class_name: str
    input_path_resolver: Callable[[Path], Path]
    extra_init_kwargs: Dict[str, Any]


DATASET_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        raw_name="ARCTIC",
        processed_name="ARCTIC",
        module_name="dataset.converter.arctic_converter",
        class_name="ARCTICConverter",
        input_path_resolver=lambda root: root / "ARCTIC",
        extra_init_kwargs={},
    ),
    DatasetSpec(
        raw_name="DexYCB",
        processed_name="DexYCB",
        module_name="dataset.converter.dexybc_converter",
        class_name="DexYCBConverter",
        input_path_resolver=lambda root: root / "DexYCB",
        extra_init_kwargs={},
    ),
    DatasetSpec(
        raw_name="H2O",
        processed_name="H2O",
        module_name="dataset.converter.h2o_converter",
        class_name="H2OConverter",
        input_path_resolver=lambda root: root / "H2O" / "H2O",
        extra_init_kwargs={},
    ),
    DatasetSpec(
        raw_name="HOI4D",
        processed_name="HOI4D",
        module_name="dataset.converter.hoi4d_converter",
        class_name="HOI4DConverter",
        input_path_resolver=lambda root: root / "HOI4D",
        extra_init_kwargs={},
    ),
    DatasetSpec(
        raw_name="HOT3D_Aria",
        processed_name="HOT3D",
        module_name="dataset.converter.hot3d_converter",
        class_name="HOT3DConverter",
        input_path_resolver=lambda root: root / "HOT3D_Aria",
        extra_init_kwargs={},
    ),
    DatasetSpec(
        raw_name="TACO",
        processed_name="TACO",
        module_name="dataset.converter.taco_converter",
        class_name="TACOConverter",
        input_path_resolver=lambda root: root / "TACO",
        extra_init_kwargs={},
    ),
)


@contextlib.contextmanager
def suppress_output(enabled: bool) -> Iterable[None]:
    if not enabled:
        yield
        return
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield


def dataset_names_from_config(config: Dict[str, Any]) -> set[str]:
    dataset_paths = config.get("dataset", {}).get("dataset_paths", [])
    return {Path(path).name for path in dataset_paths}


def infer_stage2_split_mode(config: Dict[str, Any]) -> str:
    dataset_cfg = config.get("dataset", {})
    if dataset_cfg.get("task_split_file"):
        return "task_level"
    if dataset_cfg.get("split_by_task"):
        return "task_level"
    return "episode_level"


def stage1_split_counts(num_episodes: int, val_ratio: float) -> tuple[int, int]:
    if num_episodes <= 1:
        return num_episodes, 0
    val_size = max(1, int(num_episodes * val_ratio))
    val_size = min(val_size, num_episodes - 1)
    return num_episodes - val_size, val_size


def task_level_split(task_ids: list[str], val_ratio: float, seed: int) -> tuple[list[str], list[str]]:
    if not task_ids:
        return [], []
    shuffled = list(task_ids)
    random.Random(seed).shuffle(shuffled)
    val_size = math.ceil(len(shuffled) * val_ratio)
    val_size = max(1, min(val_size, len(shuffled) - 1))
    val_tasks = shuffled[:val_size]
    train_tasks = shuffled[val_size:]
    return train_tasks, val_tasks


def stable_episode_level_split(items: list[Dict[str, Any]], val_ratio: float, seed: int) -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) <= 1:
        return shuffled, []
    val_size = max(1, int(len(shuffled) * val_ratio))
    val_size = min(val_size, len(shuffled) - 1)
    return shuffled[val_size:], shuffled[:val_size]


def count_pairs(num_episodes: int, sum_actor_starts: int, allow_self: bool) -> tuple[int, int]:
    if num_episodes <= 0:
        return 0, 0
    if allow_self:
        base_pairs = num_episodes * num_episodes
        expanded_samples = num_episodes * sum_actor_starts
    else:
        base_pairs = num_episodes * max(num_episodes - 1, 0)
        expanded_samples = max(num_episodes - 1, 0) * sum_actor_starts
    return base_pairs, expanded_samples


def format_int(value: int) -> str:
    return f"{value:,}"


def format_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    header_line = "  ".join(h.ljust(widths[idx]) for idx, h in enumerate(headers))
    sep_line = "  ".join("-" * widths[idx] for idx in range(len(headers)))
    print(header_line)
    print(sep_line)
    for row in rows:
        print("  ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(row)))


class FrameEstimator:
    def __init__(self, pred_horizon: int, actor_stride: int):
        self.pred_horizon = int(pred_horizon)
        self.actor_stride = int(actor_stride)

        self._video_frame_cache: dict[str, int] = {}
        self._pickle_len_cache: dict[str, int] = {}
        self._arctic_pose_len_cache: dict[str, int] = {}
        self._dir_count_cache: dict[tuple[str, tuple[str, ...]], int] = {}

    def actor_starts(self, num_frames: int) -> int:
        max_start = num_frames - self.pred_horizon - 1
        if self.actor_stride <= 0:
            return 1
        if max_start < 0:
            return 1
        return max_start // self.actor_stride + 1

    def video_frame_count(self, path: Path) -> int:
        key = str(path)
        cached = self._video_frame_cache.get(key)
        if cached is not None:
            return cached

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            self._video_frame_cache[key] = 0
            return 0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        frame_count = max(frame_count, 0)
        self._video_frame_cache[key] = frame_count
        return frame_count

    def dir_file_count(self, directory: Path, patterns: tuple[str, ...]) -> int:
        key = (str(directory), patterns)
        cached = self._dir_count_cache.get(key)
        if cached is not None:
            return cached
        total = 0
        for pattern in patterns:
            total += len(list(directory.glob(pattern)))
            if total > 0:
                break
        self._dir_count_cache[key] = total
        return total

    def taco_hand_frame_count(self, hand_file: Optional[Path]) -> int:
        if hand_file is None or not hand_file.exists():
            return 0
        key = str(hand_file)
        cached = self._pickle_len_cache.get(key)
        if cached is not None:
            return cached
        try:
            with open(hand_file, "rb") as f:
                payload = pickle.load(f)
            if isinstance(payload, dict):
                result = len(payload)
            elif hasattr(payload, "__len__"):
                result = len(payload)
            else:
                result = 0
        except Exception:
            result = 0
        self._pickle_len_cache[key] = result
        return result

    def arctic_pose_len(self, mano_file: Path) -> int:
        key = str(mano_file)
        cached = self._arctic_pose_len_cache.get(key)
        if cached is not None:
            return cached
        try:
            payload = np.load(mano_file, allow_pickle=True).item()
            lengths = []
            for hand in ("left", "right"):
                hand_data = payload.get(hand)
                if isinstance(hand_data, dict) and "pose" in hand_data:
                    lengths.append(int(hand_data["pose"].shape[0]))
            result = max(lengths) if lengths else 0
        except Exception:
            result = 0
        self._arctic_pose_len_cache[key] = result
        return result

    def count_episode_frames(self, raw_name: str, episode_info: Dict[str, Any]) -> tuple[int, str]:
        if raw_name == "DexYCB":
            frames = int(episode_info.get("num_frames", 0) or 0)
            return frames, "num_frames<=0" if frames <= 0 else ""

        if raw_name == "H2O":
            start_frame = int(episode_info.get("start_frame", 0))
            end_frame = episode_info.get("end_frame", None)
            rgb_dir = episode_info["rgb_dir"]
            mano_dir = episode_info["mano_dir"]
            rgb_files = sorted(rgb_dir.glob("*.jpg")) or sorted(rgb_dir.glob("*.png"))
            mano_files = sorted(mano_dir.glob("*.txt"))
            if end_frame is not None:
                rgb_len = len(rgb_files[start_frame:end_frame + 1])
                mano_len = len(mano_files[start_frame:end_frame + 1])
            else:
                rgb_len = len(rgb_files)
                mano_len = len(mano_files)
            frames = min(rgb_len, mano_len)
            return frames, "empty_clip" if frames <= 0 else ""

        if raw_name == "HOI4D":
            frames = len(list(episode_info["mano_dir"].glob("*.pickle")))
            return frames, "no_pickle_frames" if frames <= 0 else ""

        if raw_name == "HOT3D_Aria":
            total = 0
            for clip in episode_info.get("clips", [episode_info]):
                total += min(len(clip.get("hands_files", [])), len(clip.get("image_files", [])))
            return total, "empty_clip" if total <= 0 else ""

        if raw_name == "TACO":
            video_frames = self.video_frame_count(episode_info["video_file"])
            hand_frames = max(
                self.taco_hand_frame_count(episode_info.get("left_hand_file")),
                self.taco_hand_frame_count(episode_info.get("right_hand_file")),
            )
            if video_frames > 0 and hand_frames > 0:
                frames = min(video_frames, hand_frames)
            else:
                frames = max(video_frames, hand_frames)
            if frames <= 0:
                if video_frames <= 0:
                    return 0, "bad_or_empty_video"
                return 0, "empty_hand_pose"
            return frames, ""

        if raw_name == "ARCTIC":
            image_dir = episode_info["image_dir"]
            image_frames = self.dir_file_count(image_dir, ("*.jpg", "*.png"))
            pose_frames = self.arctic_pose_len(episode_info["mano_file"])
            if pose_frames > 0 and image_frames > 0:
                frames = min(image_frames, pose_frames)
            else:
                frames = max(image_frames, pose_frames)
            return frames, "empty_sequence" if frames <= 0 else ""

        raise ValueError(f"Unsupported dataset: {raw_name}")


def import_converter_class(spec: DatasetSpec, suppress_logs: bool):
    with suppress_output(suppress_logs):
        module = importlib.import_module(spec.module_name)
        return getattr(module, spec.class_name)


def build_converter(spec: DatasetSpec, raw_data_root: Path, tmp_output_root: Path, suppress_logs: bool):
    converter_class = import_converter_class(spec, suppress_logs)
    input_path = spec.input_path_resolver(raw_data_root)
    output_path = tmp_output_root / spec.processed_name
    kwargs = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "num_workers": 1,
        "worker_device": "cpu",
    }
    kwargs.update(spec.extra_init_kwargs)
    with suppress_output(suppress_logs):
        return converter_class(**kwargs)


def collect_dataset_statistics(
    spec: DatasetSpec,
    raw_data_root: Path,
    estimator: FrameEstimator,
    stage1_active_datasets: set[str],
    stage2_active_datasets: set[str],
    stage1_val_ratio: float,
    stage2_val_ratio: float,
    stage2_split_mode: str,
    stage2_split_seed: int,
    allow_self_combination: bool,
    suppress_converter_logs: bool,
) -> Dict[str, Any]:
    converter = build_converter(
        spec=spec,
        raw_data_root=raw_data_root,
        tmp_output_root=Path(tempfile.gettempdir()) / "dex_training_sample_stats",
        suppress_logs=suppress_converter_logs,
    )

    with suppress_output(suppress_converter_logs):
        identified_tasks = converter.identify_tasks()

    task_episode_stats: dict[str, list[Dict[str, Any]]] = {}
    invalid_reason_counts: Counter[str] = Counter()
    invalid_examples: list[Dict[str, str]] = []

    identified_episode_count = 0
    usable_episode_count = 0
    total_frames = 0
    total_actor_starts = 0

    for task_id, episodes in identified_tasks.items():
        identified_episode_count += len(episodes)
        usable_episodes: list[Dict[str, Any]] = []
        for episode_info in episodes:
            frames, reason = estimator.count_episode_frames(spec.raw_name, episode_info)
            if frames <= 0:
                invalid_reason_counts[reason or "invalid_episode"] += 1
                if len(invalid_examples) < 10:
                    invalid_examples.append(
                        {
                            "task_id": task_id,
                            "episode_id": str(episode_info.get("episode_id", "unknown")),
                            "reason": reason or "invalid_episode",
                        }
                    )
                continue

            actor_starts = estimator.actor_starts(frames)
            usable_episode_count += 1
            total_frames += frames
            total_actor_starts += actor_starts
            usable_episodes.append(
                {
                    "episode_id": str(episode_info.get("episode_id", "unknown")),
                    "frames": frames,
                    "actor_starts": actor_starts,
                }
            )

        if usable_episodes:
            task_episode_stats[task_id] = usable_episodes

    convertible_task_count = len(task_episode_stats)

    stage1_total = usable_episode_count
    stage1_train = 0
    stage1_val = 0
    for episodes in task_episode_stats.values():
        train_count, val_count = stage1_split_counts(len(episodes), stage1_val_ratio)
        stage1_train += train_count
        stage1_val += val_count

    all_task_base_pairs = 0
    all_task_expanded_samples = 0
    for episodes in task_episode_stats.values():
        sum_actor_starts = sum(ep["actor_starts"] for ep in episodes)
        base_pairs, expanded = count_pairs(len(episodes), sum_actor_starts, allow_self_combination)
        all_task_base_pairs += base_pairs
        all_task_expanded_samples += expanded

    if stage2_split_mode == "task_level":
        train_task_ids, val_task_ids = task_level_split(
            sorted(task_episode_stats.keys()),
            stage2_val_ratio,
            stage2_split_seed,
        )
        train_task_set = set(train_task_ids)
        val_task_set = set(val_task_ids)
        train_episode_groups = {k: v for k, v in task_episode_stats.items() if k in train_task_set}
        val_episode_groups = {k: v for k, v in task_episode_stats.items() if k in val_task_set}
    elif stage2_split_mode == "episode_level":
        train_episode_groups = {}
        val_episode_groups = {}
        for task_id, episodes in task_episode_stats.items():
            train_eps, val_eps = stable_episode_level_split(
                episodes,
                stage2_val_ratio,
                stage2_split_seed,
            )
            if train_eps:
                train_episode_groups[task_id] = train_eps
            if val_eps:
                val_episode_groups[task_id] = val_eps
    else:
        raise ValueError(f"Unsupported Stage-2 split mode: {stage2_split_mode}")

    def summarize_stage2_split(groups: dict[str, list[Dict[str, Any]]]) -> Dict[str, Any]:
        tasks = len(groups)
        episodes = sum(len(v) for v in groups.values())
        frames = sum(sum(ep["frames"] for ep in v) for v in groups.values())
        actor_starts = sum(sum(ep["actor_starts"] for ep in v) for v in groups.values())
        base_pairs = 0
        expanded_samples = 0
        for eps in groups.values():
            sum_starts = sum(ep["actor_starts"] for ep in eps)
            task_base_pairs, task_expanded = count_pairs(len(eps), sum_starts, allow_self_combination)
            base_pairs += task_base_pairs
            expanded_samples += task_expanded
        return {
            "tasks": tasks,
            "episodes": episodes,
            "frames": frames,
            "actor_starts": actor_starts,
            "base_pairs": base_pairs,
            "expanded_samples": expanded_samples,
        }

    return {
        "raw_name": spec.raw_name,
        "processed_name": spec.processed_name,
        "raw_input_path": str(spec.input_path_resolver(raw_data_root)),
        "active_stage1": spec.processed_name in stage1_active_datasets,
        "active_stage2": spec.processed_name in stage2_active_datasets,
        "identified_task_count": len(identified_tasks),
        "convertible_task_count": convertible_task_count,
        "identified_episode_count": identified_episode_count,
        "estimated_converted_episode_count": usable_episode_count,
        "invalid_episode_count": identified_episode_count - usable_episode_count,
        "invalid_reason_counts": dict(sorted(invalid_reason_counts.items())),
        "invalid_examples": invalid_examples,
        "total_frames": total_frames,
        "total_actor_starts": total_actor_starts,
        "stage1": {
            "total_samples": stage1_total,
            "train_samples": stage1_train,
            "val_samples": stage1_val,
        },
        "stage2": {
            "split_mode": stage2_split_mode,
            "all_tasks_base_pairs": all_task_base_pairs,
            "all_tasks_expanded_samples": all_task_expanded_samples,
            "train_split": summarize_stage2_split(train_episode_groups),
            "val_split": summarize_stage2_split(val_episode_groups),
        },
    }


def add_share_fields(
    dataset_stats: dict[str, Dict[str, Any]],
    stage1_active_names: set[str],
    stage2_active_names: set[str],
) -> Dict[str, Any]:
    stage1_total = sum(
        stats["stage1"]["total_samples"]
        for stats in dataset_stats.values()
        if stats["processed_name"] in stage1_active_names
    )
    stage1_train = sum(
        stats["stage1"]["train_samples"]
        for stats in dataset_stats.values()
        if stats["processed_name"] in stage1_active_names
    )
    stage2_all = sum(
        stats["stage2"]["all_tasks_expanded_samples"]
        for stats in dataset_stats.values()
        if stats["processed_name"] in stage2_active_names
    )
    stage2_train = sum(
        stats["stage2"]["train_split"]["expanded_samples"]
        for stats in dataset_stats.values()
        if stats["processed_name"] in stage2_active_names
    )

    for stats in dataset_stats.values():
        s1 = stats["stage1"]
        s2 = stats["stage2"]
        s1["total_share_among_active"] = (s1["total_samples"] / stage1_total) if stage1_total > 0 else 0.0
        s1["train_share_among_active"] = (s1["train_samples"] / stage1_train) if stage1_train > 0 else 0.0
        s2["all_tasks_expanded_share_among_active"] = (
            s2["all_tasks_expanded_samples"] / stage2_all if stage2_all > 0 else 0.0
        )
        s2["train_expanded_share_among_active"] = (
            s2["train_split"]["expanded_samples"] / stage2_train if stage2_train > 0 else 0.0
        )

    return {
        "stage1_active": {
            "total_samples": stage1_total,
            "train_samples": stage1_train,
        },
        "stage2_active": {
            "all_tasks_expanded_samples": stage2_all,
            "train_expanded_samples": stage2_train,
        },
    }


def print_summary(
    dataset_stats: dict[str, Dict[str, Any]],
    aggregate_stats: Dict[str, Any],
    stage1_active_names: set[str],
    stage2_active_names: set[str],
) -> None:
    print("")
    print("=" * 96)
    print("Raw -> Converted Episode Statistics")
    print("=" * 96)
    converted_rows = []
    for raw_name in sorted(dataset_stats.keys()):
        stats = dataset_stats[raw_name]
        converted_rows.append(
            [
                stats["processed_name"],
                str(stats["convertible_task_count"]),
                format_int(stats["identified_episode_count"]),
                format_int(stats["estimated_converted_episode_count"]),
                format_int(stats["invalid_episode_count"]),
                format_int(stats["total_frames"]),
                "Y" if stats["active_stage1"] else "N",
                "Y" if stats["active_stage2"] else "N",
            ]
        )
    print_table(
        ["Dataset", "Tasks", "IdentifiedEps", "ConvertedEps", "InvalidEps", "Frames", "S1", "S2"],
        converted_rows,
    )

    print("")
    print("=" * 96)
    print("Stage-1 Sample Counts (1 sample = 1 converted episode)")
    print("=" * 96)
    stage1_rows = []
    for raw_name in sorted(dataset_stats.keys()):
        stats = dataset_stats[raw_name]
        if stats["processed_name"] not in stage1_active_names:
            continue
        stage1_rows.append(
            [
                stats["processed_name"],
                format_int(stats["stage1"]["total_samples"]),
                format_int(stats["stage1"]["train_samples"]),
                format_int(stats["stage1"]["val_samples"]),
                format_pct(stats["stage1"]["total_share_among_active"]),
                format_pct(stats["stage1"]["train_share_among_active"]),
            ]
        )
    print_table(
        ["Dataset", "Total", "Train", "Val", "TotalShare", "TrainShare"],
        stage1_rows,
    )
    print(
        f"Stage-1 active total={format_int(aggregate_stats['stage1_active']['total_samples'])}, "
        f"train={format_int(aggregate_stats['stage1_active']['train_samples'])}"
    )

    print("")
    print("=" * 96)
    print("Stage-2 Sample Counts")
    print("=" * 96)
    stage2_rows = []
    for raw_name in sorted(dataset_stats.keys()):
        stats = dataset_stats[raw_name]
        if stats["processed_name"] not in stage2_active_names:
            continue
        stage2_rows.append(
            [
                stats["processed_name"],
                format_int(stats["stage2"]["all_tasks_base_pairs"]),
                format_int(stats["stage2"]["all_tasks_expanded_samples"]),
                format_int(stats["stage2"]["train_split"]["expanded_samples"]),
                format_int(stats["stage2"]["val_split"]["expanded_samples"]),
                format_pct(stats["stage2"]["all_tasks_expanded_share_among_active"]),
                format_pct(stats["stage2"]["train_expanded_share_among_active"]),
            ]
        )
    print_table(
        ["Dataset", "BasePairs", "ExpandedAll", "ExpandedTrain", "ExpandedVal", "AllShare", "TrainShare"],
        stage2_rows,
    )
    print(
        f"Stage-2 active expanded_all={format_int(aggregate_stats['stage2_active']['all_tasks_expanded_samples'])}, "
        f"expanded_train={format_int(aggregate_stats['stage2_active']['train_expanded_samples'])}"
    )

    invalid_datasets = [stats for stats in dataset_stats.values() if stats["invalid_episode_count"] > 0]
    if invalid_datasets:
        print("")
        print("=" * 96)
        print("Potentially Invalid Episodes")
        print("=" * 96)
        for stats in invalid_datasets:
            print(
                f"{stats['processed_name']}: invalid={stats['invalid_episode_count']} "
                f"reasons={stats['invalid_reason_counts']}"
            )
            for example in stats["invalid_examples"][:5]:
                print(
                    f"  - task={example['task_id']} "
                    f"episode={example['episode_id']} reason={example['reason']}"
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate Stage-1 / Stage-2 sample counts from raw datasets."
    )
    parser.add_argument(
        "--raw_data_root",
        type=Path,
        default=PROJECT_ROOT.parent / "data",
        help="Root directory that contains raw datasets (default: ../data).",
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
        "--stage2_split_seed",
        type=int,
        default=42,
        help="Seed used to emulate Stage-2 split generation (default: 42).",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help=(
            "Optional processed dataset names to include, e.g. DexYCB H2O HOI4D HOT3D TACO ARCTIC. "
            "By default all known datasets are scanned."
        ),
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=None,
        help="Optional path to save the full statistics as JSON.",
    )
    parser.add_argument(
        "--json_only",
        action="store_true",
        help="Print JSON only instead of human-readable tables.",
    )
    parser.add_argument(
        "--verbose_converters",
        action="store_true",
        help="Do not suppress converter import / initialization logs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    raw_data_root = args.raw_data_root.expanduser().resolve()
    stage1_config_path = args.stage1_config.expanduser().resolve()
    stage2_config_path = args.stage2_config.expanduser().resolve()

    if not raw_data_root.exists():
        raise FileNotFoundError(f"Raw data root not found: {raw_data_root}")
    if not stage1_config_path.exists():
        raise FileNotFoundError(f"Stage-1 config not found: {stage1_config_path}")
    if not stage2_config_path.exists():
        raise FileNotFoundError(f"Stage-2 config not found: {stage2_config_path}")

    stage1_config = load_config(stage1_config_path)
    stage2_config = load_config(stage2_config_path)

    stage1_active_names = dataset_names_from_config(stage1_config)
    stage2_active_names = dataset_names_from_config(stage2_config)

    selected_processed_names = {spec.processed_name for spec in DATASET_SPECS}
    if args.datasets:
        selected_processed_names = set(args.datasets)

    stage1_val_ratio = float(stage1_config.get("dataset", {}).get("val_ratio", 0.1))
    stage2_val_ratio = float(stage2_config.get("dataset", {}).get("val_ratio", 0.1))
    stage2_split_mode = infer_stage2_split_mode(stage2_config)
    pred_horizon = int(stage2_config.get("common", {}).get("pred_horizon", 50))
    actor_stride = int(stage2_config.get("dataset", {}).get("actor_stride", 0))
    allow_self_combination = bool(stage2_config.get("dataset", {}).get("allow_self_combination", False))

    estimator = FrameEstimator(pred_horizon=pred_horizon, actor_stride=actor_stride)

    dataset_stats: dict[str, Dict[str, Any]] = {}
    for spec in DATASET_SPECS:
        if spec.processed_name not in selected_processed_names:
            continue
        print(f"[scan] {spec.processed_name} <- {spec.raw_name}")
        dataset_stats[spec.raw_name] = collect_dataset_statistics(
            spec=spec,
            raw_data_root=raw_data_root,
            estimator=estimator,
            stage1_active_datasets=stage1_active_names,
            stage2_active_datasets=stage2_active_names,
            stage1_val_ratio=stage1_val_ratio,
            stage2_val_ratio=stage2_val_ratio,
            stage2_split_mode=stage2_split_mode,
            stage2_split_seed=args.stage2_split_seed,
            allow_self_combination=allow_self_combination,
            suppress_converter_logs=not args.verbose_converters,
        )

    aggregate_stats = add_share_fields(
        dataset_stats=dataset_stats,
        stage1_active_names=stage1_active_names,
        stage2_active_names=stage2_active_names,
    )

    summary = {
        "meta": {
            "raw_data_root": str(raw_data_root),
            "stage1_config": str(stage1_config_path),
            "stage2_config": str(stage2_config_path),
            "stage1_active_datasets": sorted(stage1_active_names),
            "stage2_active_datasets": sorted(stage2_active_names),
            "stage1_val_ratio": stage1_val_ratio,
            "stage2_val_ratio": stage2_val_ratio,
            "stage2_split_mode": stage2_split_mode,
            "stage2_split_seed": args.stage2_split_seed,
            "pred_horizon": pred_horizon,
            "actor_stride": actor_stride,
            "allow_self_combination": allow_self_combination,
            "notes": [
                "Counts follow current converter and dataset code behavior.",
                "Episodes with estimated frame_count <= 0 are treated as invalid and excluded from sample counts.",
                "H2O counts all clips currently enumerated by H2OConverter.",
                "HOT3D counts train_aria only by default.",
            ],
        },
        "aggregate": aggregate_stats,
        "per_dataset": dataset_stats,
    }

    if args.output_json is not None:
        output_json = args.output_json.expanduser().resolve()
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    if args.json_only:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print_summary(
            dataset_stats=dataset_stats,
            aggregate_stats=aggregate_stats,
            stage1_active_names=stage1_active_names,
            stage2_active_names=stage2_active_names,
        )
        if args.output_json is not None:
            print("")
            print(f"JSON saved to: {args.output_json.expanduser().resolve()}")


if __name__ == "__main__":
    main()
