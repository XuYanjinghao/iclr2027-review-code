"""Compute shared absolute-D324 action and state normalizer statistics.

The LeRobot parquet actions and states are expected to be canonical D324
packets. This script fits per-dimension q_low/q_high statistics directly in
that absolute D324 packet space; it does not subtract an episode, block, or
actor anchor. By default, one invocation computes and saves both fields.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.action_preprocessing import (  # noqa: E402
    ACTION_DIM,
    DEFAULT_Q_HIGH,
    DEFAULT_Q_LOW,
    MIN_SCALE,
    expand_action_to_d324,
    expand_valid_mask_to_d324,
    save_action_normalizer_stats,
    validate_action_normalizer_stats,
)
from dataset.lerobot_dataset import LeRobotDataset  # noqa: E402
from dataset.temporal_sampling import build_temporal_sampling_plan  # noqa: E402


DEFAULT_OUTPUT_NAME = "action_normalizer_d324_v2.json"
STATE_OUTPUT_NAME = "state_normalizer_d324_v2.json"
NORMALIZER_FIELDS = ("action", "state")


def _discover_task_dirs(
    dataset_roots: list[Path], task_filter: set[str] | None
) -> list[Path]:
    task_dirs: list[Path] = []
    for dataset_root in dataset_roots:
        dataset_root = dataset_root.expanduser().resolve()
        if (dataset_root / "data").exists() and (dataset_root / "meta").exists():
            candidates = [dataset_root]
        else:
            candidates = sorted(
                d
                for d in dataset_root.iterdir()
                if d.is_dir() and (d / "data").exists() and (d / "meta").exists()
            )
        for task_dir in candidates:
            if task_filter is not None and task_dir.name not in task_filter:
                continue
            task_dirs.append(task_dir)
    return task_dirs


def _resolve_task_contract(task_dirs: list[Path]) -> tuple[str | None, str | None]:
    contracts: set[tuple[str | None, str | None]] = set()
    for task_dir in task_dirs:
        info_path = task_dir / "meta" / "info.json"
        if not info_path.is_file():
            continue
        info = json.loads(info_path.read_text(encoding="utf-8"))
        contracts.add((info.get("data_schema"), info.get("representation")))
    if len(contracts) > 1:
        raise ValueError(
            "Normalizer inputs mix incompatible schema/representations: "
            f"{sorted(contracts, key=str)}"
        )
    return next(iter(contracts), (None, None))


def _iter_raw_blocks(
    task_dirs: list[Path],
    *,
    split: str,
    val_ratio: float,
    field: str,
    temporal_sampling: dict | None = None,
    max_frames_per_task: int | None = None,
    read_workers: int = 1,
    source_kind_filter: list[str] | None = None,
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    read_workers = max(1, int(read_workers))
    if read_workers > 1 and len(task_dirs) > 1:
        # executor.map 保持 task_dirs 的输出顺序，因此固定 seed 下统计结果可复现；
        # parquet 解压与 I/O 会释放 GIL，可有效并行数千个小任务。
        def read_one(task_dir: Path) -> list[tuple[np.ndarray, np.ndarray]]:
            return list(
                _iter_raw_blocks(
                    [task_dir],
                    split=split,
                    val_ratio=val_ratio,
                    field=field,
                    temporal_sampling=temporal_sampling,
                    max_frames_per_task=max_frames_per_task,
                    read_workers=1,
                    source_kind_filter=source_kind_filter,
                )
            )

        with ThreadPoolExecutor(max_workers=min(read_workers, len(task_dirs))) as pool:
            for task_blocks in pool.map(read_one, task_dirs):
                yield from task_blocks
        return

    for task_idx, task_dir in enumerate(task_dirs, start=1):
        try:
            ds = LeRobotDataset(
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
                source_kind_filter=source_kind_filter,
            )
            sampled_episode_order = list(ds.episodes)
            random.Random(0).shuffle(sampled_episode_order)

            # normalizer 只需要很小的 task-balanced 帧预算。先利用 episode
            # index 中的 num_frames 选定足够的 episodes，避免为了约 1-2k 帧
            # 把该任务的所有 parquet shards 都打开一遍。
            if (
                temporal_sampling is None
                and max_frames_per_task is not None
                and max_frames_per_task > 0
            ):
                selected_episode_order: list[dict] = []
                selected_frame_budget = 0
                for episode in sampled_episode_order:
                    selected_episode_order.append(episode)
                    selected_frame_budget += max(0, int(episode.get("num_frames", 0)))
                    if selected_frame_budget >= max_frames_per_task:
                        break
            else:
                selected_episode_order = sampled_episode_order

            episodes_by_parquet: dict[str, list[dict]] = {}
            for episode in selected_episode_order:
                episodes_by_parquet.setdefault(str(episode["parquet_file"]), []).append(episode)

            # 一个 parquet shard 往往包含数百至数万 episodes。旧逻辑会为每个
            # episode 重新扫描整张 DataFrame；这里每个 shard 只读和 groupby 一次。
            task_frames_yielded = 0
            task_budget_exhausted = False
            for parquet_file, selected_episodes in episodes_by_parquet.items():
                selected_ids = {int(item["episode_index"]) for item in selected_episodes}
                parquet_schema = pq.ParquetFile(parquet_file).schema_arrow
                required_columns = {
                    "episode_index",
                    "frame_index",
                    "observation.state",
                    "observation.state_valid_mask",
                    "valid_mask",
                    "action",
                    "action_valid_mask",
                }
                expanded_prefixes = (
                    "observation.state.",
                    "observation.state_valid_mask.",
                    "valid_mask.",
                    "action.",
                    "action_valid_mask.",
                )
                if temporal_sampling is not None:
                    required_columns.add("timestamp")
                columns = [
                    name
                    for name in parquet_schema.names
                    if name in required_columns or name.startswith(expanded_prefixes)
                ]
                # Predicate pushdown 通常只读取命中的 episode row groups；列投影
                # 同时跳过 camera pose、world joints、quality 等大列。
                frame = pq.read_table(
                    parquet_file,
                    columns=columns,
                    filters=[("episode_index", "in", sorted(selected_ids))],
                    use_threads=True,
                ).to_pandas()
                selected_frame = frame[frame["episode_index"].isin(selected_ids)]
                grouped = {
                    int(ep_idx): ep_frame.sort_values("frame_index").reset_index(drop=True)
                    for ep_idx, ep_frame in selected_frame.groupby(
                        "episode_index", sort=False
                    )
                }
                for episode in selected_episodes:
                    episode_index = int(episode["episode_index"])
                    episode_frame = grouped.get(episode_index)
                    if episode_frame is None or len(episode_frame) == 0:
                        raise ValueError(
                            f"Episode {episode_index} in {parquet_file} has no frames."
                        )
                    state, state_mask, action, action_mask = (
                        ds._extract_state_action_and_valid_masks(
                            episode_frame,
                            context=f"Episode {episode_index}",
                        )
                    )
                    if temporal_sampling is None:
                        if field == "state":
                            values, masks = state, state_mask
                        else:
                            values, masks = action, action_mask
                    else:
                        timestamps = (
                            episode_frame["timestamp"].to_numpy(dtype=np.float64)
                            if "timestamp" in episode_frame.columns
                            else None
                        )
                        sampling = build_temporal_sampling_plan(
                            num_frames=len(action),
                            config=temporal_sampling,
                            timestamps=timestamps,
                            metadata_fps=ds.meta_info.get("fps"),
                        )
                        indices = sampling.action_indices
                        if field == "state":
                            values, masks = state[indices], state_mask[indices]
                        else:
                            values, masks = action[indices], action_mask[indices]

                    if max_frames_per_task is not None and max_frames_per_task > 0:
                        remaining = max_frames_per_task - task_frames_yielded
                        if remaining <= 0:
                            task_budget_exhausted = True
                            break
                        values = values[:remaining]
                        masks = masks[:remaining]
                    if len(values) > 0:
                        yield values, masks
                        task_frames_yielded += len(values)
                    if (
                        max_frames_per_task is not None
                        and max_frames_per_task > 0
                        and task_frames_yielded >= max_frames_per_task
                    ):
                        task_budget_exhausted = True
                        break
                if task_budget_exhausted:
                    break
        except Exception as exc:
            print(f"  [warn] skipped {task_dir} ({task_idx}/{len(task_dirs)}): {exc}")


def fit_absolute_quantile_action_normalizer(
    raw_blocks: Iterable[tuple[np.ndarray, np.ndarray]],
    *,
    q_low: float = DEFAULT_Q_LOW,
    q_high: float = DEFAULT_Q_HIGH,
    max_samples: int = 200_000,
    seed: int = 0,
    source: str = "auto_fit_absolute",
) -> dict:
    """Fit per-dimension q_low/q_high stats directly on absolute D324 packets."""
    max_samples = max(1, int(max_samples))
    rng = np.random.default_rng(seed)
    samples = np.zeros((max_samples, ACTION_DIM), dtype=np.float32)
    masks = np.zeros((max_samples, ACTION_DIM), dtype=np.float32)
    seen = 0
    kept = 0

    for action_abs, valid_mask in raw_blocks:
        action_abs = expand_action_to_d324(action_abs)
        valid_mask = expand_valid_mask_to_d324(valid_mask, action_abs)
        if action_abs.shape[0] == 0:
            continue
        frame_valid = np.any(valid_mask > 0.5, axis=1)
        for row, mask in zip(action_abs[frame_valid], valid_mask[frame_valid]):
            seen += 1
            if kept < max_samples:
                slot = kept
                kept += 1
            else:
                slot = int(rng.integers(0, seen))
                if slot >= max_samples:
                    continue
            samples[slot] = row
            masks[slot] = mask

    if kept == 0:
        raise ValueError(
            "Cannot fit absolute action normalizer: no valid action frames were found."
        )

    samples = samples[:kept]
    masks = masks[:kept]
    q01 = np.zeros(ACTION_DIM, dtype=np.float32)
    q99 = np.ones(ACTION_DIM, dtype=np.float32)
    valid_counts = np.zeros(ACTION_DIM, dtype=np.int64)
    for dim in range(ACTION_DIM):
        values = samples[masks[:, dim] > 0.5, dim]
        valid_counts[dim] = int(values.size)
        if values.size == 0:
            q01[dim] = -1.0
            q99[dim] = 1.0
            continue
        q01[dim] = float(np.quantile(values, q_low))
        q99[dim] = float(np.quantile(values, q_high))
        if q99[dim] - q01[dim] < MIN_SCALE:
            center = 0.5 * (q01[dim] + q99[dim])
            q01[dim] = center - 1.0
            q99[dim] = center + 1.0

    return validate_action_normalizer_stats(
        {
            "statistics_version": "absolute_quantile_v1",
            "normalization": "quantile",
            "representation": "absolute_d324",
            "action_dim": ACTION_DIM,
            "q_low": float(q_low),
            "q_high": float(q_high),
            "action_q01": q01,
            "action_q99": q99,
            "num_seen_frames": int(seen),
            "num_sampled_frames": int(kept),
            "valid_counts": valid_counts.astype(np.int64).tolist(),
            "source": source,
        }
    )


def _resolve_output_path(output: str | None, *, field: str = "action") -> Path:
    default_name = STATE_OUTPUT_NAME if field == "state" else DEFAULT_OUTPUT_NAME
    if output is None:
        return PROJECT_ROOT / "dataset" / default_name
    out = Path(output).expanduser()
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    if out.suffix.lower() != ".json":
        out = out / default_name
    return out.resolve()


def _resolve_output_paths(args: argparse.Namespace) -> dict[str, Path]:
    """Resolve independent output files while preserving the legacy --output CLI.

    ``--output`` remains the output of the selected field in single-field mode.
    In the default ``both`` mode it controls the action output, and the state
    output is placed beside it unless ``--state-output`` is provided.
    """
    fields = NORMALIZER_FIELDS if args.field == "both" else (args.field,)
    paths: dict[str, Path] = {}

    action_output = args.action_output or args.output
    if "action" in fields:
        paths["action"] = _resolve_output_path(action_output, field="action")

    if "state" in fields:
        state_output = args.state_output
        if state_output is None and args.field == "state":
            state_output = args.output
        elif state_output is None and action_output is not None:
            action_path = _resolve_output_path(action_output, field="action")
            state_output = str(action_path.parent / STATE_OUTPUT_NAME)
        paths["state"] = _resolve_output_path(state_output, field="state")

    if len(set(paths.values())) != len(paths):
        raise ValueError("Action and state normalizer outputs must be different files.")

    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute shared absolute D324 quantile normalizer stats."
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        help="Dataset roots or task dirs, comma-separated.",
    )
    parser.add_argument(
        "--task-filter",
        type=str,
        nargs="*",
        default=None,
        help="Only include these task directory names.",
    )
    parser.add_argument(
        "--source-kind-filter",
        type=str,
        nargs="*",
        default=None,
        help="Only include matching episode source kinds (randobj/standard or randfull).",
    )
    parser.add_argument("--split", choices=["train", "val", "all"], default="train")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--q-low", type=float, default=DEFAULT_Q_LOW)
    parser.add_argument("--q-high", type=float, default=DEFAULT_Q_HIGH)
    parser.add_argument("--max-samples", type=int, default=200_000)
    parser.add_argument(
        "--read-workers",
        type=int,
        default=32,
        help="Parallel task readers used for index parsing and parquet projection.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--temporal-action-fps",
        type=float,
        default=None,
        help="Optionally fit after the same action-timeline sampling used by Stage2.",
    )
    parser.add_argument("--temporal-video-fps", type=float, default=2.0)
    parser.add_argument("--temporal-max-video-frames", type=int, default=64)
    parser.add_argument("--source-fps", type=float, default=30.0)
    parser.add_argument("--data-schema", type=str, default=None)
    parser.add_argument(
        "--field",
        choices=("both", "action", "state"),
        default="both",
        help="Fields to compute. Defaults to both action and state in one run.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Legacy output JSON path or directory. In --field both mode this controls "
            f"the action output; state is saved beside it as {STATE_OUTPUT_NAME}."
        ),
    )
    parser.add_argument(
        "--action-output",
        type=str,
        default=None,
        help=f"Action JSON path or directory. Defaults to dataset/{DEFAULT_OUTPUT_NAME}.",
    )
    parser.add_argument(
        "--state-output",
        type=str,
        default=None,
        help=f"State JSON path or directory. Defaults to dataset/{STATE_OUTPUT_NAME}.",
    )
    parser.add_argument(
        "--save-to-tasks",
        action="store_true",
        help="Also save both stats files (or the selected field) to every task's meta directory.",
    )
    args = parser.parse_args()
    args.dataset_path = [p.strip() for p in args.dataset_path.split(",") if p.strip()]
    return args


def main() -> None:
    args = parse_args()
    dataset_roots = [Path(p) for p in args.dataset_path]
    task_filter = set(args.task_filter) if args.task_filter else None
    task_dirs = _discover_task_dirs(dataset_roots, task_filter)
    if not task_dirs:
        raise SystemExit("No task directories found.")
    task_schema, source_representation = _resolve_task_contract(task_dirs)
    if (
        task_schema == "d324_state_action_camera_v4"
        and source_representation != "canonical_hand_d324_v1"
    ):
        raise ValueError(
            "camera-v4 normalizer inputs must declare "
            "representation='canonical_hand_d324_v1'"
        )
    if args.data_schema and task_schema and args.data_schema != task_schema:
        raise ValueError(
            f"--data-schema={args.data_schema!r} does not match task "
            f"metadata {task_schema!r}"
        )
    resolved_data_schema = args.data_schema or task_schema

    fields = NORMALIZER_FIELDS if args.field == "both" else (args.field,)
    output_paths = _resolve_output_paths(args)

    print(f"Absolute D324 {' + '.join(fields)} normalizer stats")
    print(f"  datasets: {len(dataset_roots)}")
    print(f"  tasks: {len(task_dirs)}")
    print(f"  split: {args.split}")
    print(f"  quantiles: q{args.q_low:g}/q{args.q_high:g}")
    stats_by_field: dict[str, dict] = {}
    temporal_sampling = None
    if args.temporal_action_fps is not None:
        temporal_sampling = {
            "enabled": True,
            "mode": "video_action_target_fps",
            "video_fps": float(args.temporal_video_fps),
            "action_fps": float(args.temporal_action_fps),
            "max_video_frames": int(args.temporal_max_video_frames),
            "source_fps_fallback": float(args.source_fps),
        }
    for field in fields:
        print(f"computing {field} stats...")
        frames_per_task = max(1, int(math.ceil(args.max_samples / len(task_dirs))))
        stats = fit_absolute_quantile_action_normalizer(
            _iter_raw_blocks(
                task_dirs,
                split=args.split,
                val_ratio=args.val_ratio,
                field=field,
                temporal_sampling=temporal_sampling,
                max_frames_per_task=frames_per_task,
                read_workers=int(args.read_workers),
                source_kind_filter=args.source_kind_filter,
            ),
            q_low=float(args.q_low),
            q_high=float(args.q_high),
            max_samples=int(args.max_samples),
            seed=int(args.seed),
            source=",".join(str(p) for p in dataset_roots),
        )
        stats["semantic_field"] = field
        stats["dataset_split"] = args.split
        stats["task_filter"] = sorted(task_dir.name for task_dir in task_dirs)
        if args.source_kind_filter:
            stats["source_kind_filter"] = sorted(str(x) for x in args.source_kind_filter)
        if resolved_data_schema:
            stats["data_schema"] = resolved_data_schema
        if source_representation:
            stats["source_representation"] = source_representation
        if temporal_sampling is not None:
            stats.update(
                {
                    "source_fps": float(args.source_fps),
                    "action_fps": float(args.temporal_action_fps),
                    "video_fps": float(args.temporal_video_fps),
                    "max_video_frames": int(args.temporal_max_video_frames),
                }
            )
        stats_by_field[field] = stats

    for field, stats in stats_by_field.items():
        output_path = save_action_normalizer_stats(stats, output_paths[field])
        print(f"saved {field}: {output_path}")
        print(
            f"  sampled frames: {stats['num_sampled_frames']}/{stats['num_seen_frames']}"
        )

    if args.save_to_tasks:
        for task_dir in task_dirs:
            for field, stats in stats_by_field.items():
                task_output_name = (
                    STATE_OUTPUT_NAME if field == "state" else DEFAULT_OUTPUT_NAME
                )
                save_action_normalizer_stats(
                    stats, task_dir / "meta" / task_output_name
                )
        print(
            f"also saved {len(stats_by_field)} stats file(s) to "
            f"{len(task_dirs)} task meta directories"
        )


if __name__ == "__main__":
    main()
