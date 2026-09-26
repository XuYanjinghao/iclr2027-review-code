"""Utilities for replaying converted LeRobot D324 episodes in DexJoCo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


D324_DIM = 324
ReplayColumn = Literal["action", "observation.state"]


@dataclass(frozen=True)
class DemoReplayEpisode:
    """One converted episode loaded from processed_data."""

    task_dir: Path
    episode_index: int
    column: ReplayColumn
    frame_indices: np.ndarray
    vectors: np.ndarray

    @property
    def num_frames(self) -> int:
        return int(self.vectors.shape[0])


def load_replay_episode(
    demo_path: str | Path,
    *,
    task_id: str,
    episode_index: int,
    column: ReplayColumn = "action",
) -> DemoReplayEpisode:
    """Load one D324 action/state sequence from a processed_data task directory.

    ``demo_path`` may point either to the processed_data root or directly to a
    single task directory. Rows are sorted by ``frame_index`` so replay follows
    the recorded temporal order even if parquet row groups are reordered.
    """

    root = Path(demo_path)
    task_dir = resolve_task_dir(root, task_id)
    vectors, frame_indices = _read_episode_column(task_dir, episode_index, column)
    return DemoReplayEpisode(
        task_dir=task_dir,
        episode_index=int(episode_index),
        column=column,
        frame_indices=frame_indices,
        vectors=vectors,
    )


def resolve_task_dir(demo_path: str | Path, task_id: str) -> Path:
    """Resolve processed_data root/task-dir input to the requested task dir."""

    path = Path(demo_path)
    if _is_lerobot_task_dir(path):
        if path.name != task_id:
            raise ValueError(
                f"demo_path points to task directory {path.name!r}, "
                f"but current eval task_id is {task_id!r}"
            )
        return path

    task_dir = path / task_id
    if not _is_lerobot_task_dir(task_dir):
        suggestions = _available_task_names(path)
        suffix = f" Available tasks: {', '.join(suggestions)}." if suggestions else ""
        raise FileNotFoundError(
            f"demo_path {path} does not contain a valid LeRobot task directory "
            f"for task_id={task_id!r}: expected {task_dir}.{suffix}"
        )
    return task_dir


def slice_replay_vectors(
    episode: DemoReplayEpisode,
    *,
    start_frame: int,
    max_steps: int,
    frame_stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return frame indices and vectors for the requested replay window."""

    start = max(0, int(start_frame))
    stride = max(1, int(frame_stride))
    if start >= episode.num_frames:
        raise ValueError(
            f"replay_start_frame={start} is outside episode_index={episode.episode_index} "
            f"with {episode.num_frames} frames"
        )
    stop = episode.num_frames if int(max_steps) <= 0 else min(episode.num_frames, start + int(max_steps) * stride)
    frame_indices = episode.frame_indices[start:stop:stride]
    vectors = episode.vectors[start:stop:stride]
    if vectors.size == 0:
        raise ValueError(
            f"empty replay window start={start} stop={stop} stride={stride} "
            f"for episode_index={episode.episode_index}"
        )
    return frame_indices, vectors


def _read_episode_column(
    task_dir: Path,
    episode_index: int,
    column: ReplayColumn,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("pyarrow is required to read processed_data parquet files for demo replay") from exc

    parquet_files = sorted((task_dir / "data").glob("**/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no parquet files under {task_dir / 'data'}")

    rows: list[tuple[int, np.ndarray]] = []
    columns = ["episode_index", "frame_index", column]
    for path in parquet_files:
        table = pq.read_table(path, columns=columns)
        data = table.to_pydict()
        for ep_idx, frame_idx, vector in zip(data["episode_index"], data["frame_index"], data[column]):
            if int(ep_idx) != int(episode_index):
                continue
            array = np.asarray(vector, dtype=np.float32).reshape(-1)
            _validate_d324(array, column=column, path=path, frame_index=int(frame_idx))
            rows.append((int(frame_idx), array))

    if not rows:
        available = _available_episode_indices(task_dir)
        suffix = f" Available episode_index values: {available}." if available else ""
        raise ValueError(f"episode_index={episode_index} not found under {task_dir}.{suffix}")

    rows.sort(key=lambda item: item[0])
    frame_indices = np.asarray([item[0] for item in rows], dtype=np.int64)
    vectors = np.stack([item[1] for item in rows], axis=0).astype(np.float32, copy=False)
    return vectors, frame_indices


def _validate_d324(array: np.ndarray, *, column: str, path: Path, frame_index: int) -> None:
    if array.shape != (D324_DIM,):
        raise ValueError(
            f"{column} in {path} frame_index={frame_index} must have shape [324], got {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{column} in {path} frame_index={frame_index} contains NaN or Inf")


def _is_lerobot_task_dir(path: Path) -> bool:
    return (path / "meta" / "info.json").is_file() and (path / "data").is_dir()


def _available_task_names(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return [child.name for child in sorted(root.iterdir(), key=lambda p: p.name) if _is_lerobot_task_dir(child)]


def _available_episode_indices(task_dir: Path) -> list[int]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return []

    values: set[int] = set()
    for path in sorted((task_dir / "data").glob("**/*.parquet")):
        table = pq.read_table(path, columns=["episode_index"])
        values.update(int(item) for item in table["episode_index"].to_pylist())
    return sorted(values)
