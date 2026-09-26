from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .cameras import CAMERA_ORDER


@dataclass(frozen=True)
class DatasetEpisode:
    task_dir: Path
    episode_index: int
    frame_indices: np.ndarray
    states: np.ndarray
    actions: np.ndarray

    @property
    def num_frames(self) -> int:
        return int(self.states.shape[0])


def resolve_task_dir(dataset_root: str | Path, task_id: str) -> Path:
    root = Path(dataset_root).expanduser().resolve()
    task_dir = root if root.name == task_id else root / task_id
    if not (task_dir / "meta/info.json").is_file():
        raise FileNotFoundError(f"invalid LeRobot task directory: {task_dir}")
    return task_dir


def load_dataset_episode(
    dataset_root: str | Path, *, task_id: str, episode_index: int
) -> DatasetEpisode:
    """Load aligned D324 state/action rows for one converted real episode."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("pyarrow is required for dataset validation") from exc

    task_dir = resolve_task_dir(dataset_root, task_id)
    episode_index = int(episode_index)
    direct = task_dir / "data/chunk-000" / f"file-{episode_index:06d}.parquet"
    candidates = [direct] if direct.is_file() else sorted((task_dir / "data").glob("**/*.parquet"))
    rows: list[tuple[int, np.ndarray, np.ndarray]] = []
    for path in candidates:
        table = pq.read_table(
            path,
            columns=["episode_index", "frame_index", "observation.state", "action"],
        ).to_pydict()
        for ep, frame, state, action in zip(
            table["episode_index"],
            table["frame_index"],
            table["observation.state"],
            table["action"],
        ):
            if int(ep) != episode_index:
                continue
            state_array = np.asarray(state, dtype=np.float32).reshape(-1)
            action_array = np.asarray(action, dtype=np.float32).reshape(-1)
            if state_array.shape != (324,) or action_array.shape != (324,):
                raise ValueError(f"invalid D324 row in {path} frame={frame}")
            if not np.all(np.isfinite(state_array)) or not np.all(np.isfinite(action_array)):
                raise ValueError(f"non-finite D324 row in {path} frame={frame}")
            rows.append((int(frame), state_array, action_array))
    if not rows:
        raise ValueError(f"episode_index={episode_index} was not found under {task_dir}")
    rows.sort(key=lambda item: item[0])
    frame_indices = np.asarray([row[0] for row in rows], dtype=np.int64)
    if not np.array_equal(frame_indices, np.arange(len(rows), dtype=np.int64)):
        raise ValueError("dataset validation requires contiguous zero-based episode frame indices")
    return DatasetEpisode(
        task_dir=task_dir,
        episode_index=episode_index,
        frame_indices=frame_indices,
        states=np.stack([row[1] for row in rows]),
        actions=np.stack([row[2] for row in rows]),
    )


class EpisodeVideoReader:
    """Random-access reader preserving the training camera order and RGB layout."""

    def __init__(self, episode: DatasetEpisode) -> None:
        self.episode = episode
        self._captures: list[cv2.VideoCapture] = []
        self._next_frames: list[int] = []
        for camera in CAMERA_ORDER:
            path = (
                episode.task_dir
                / "videos/chunk-000"
                / f"observation.images.{camera}"
                / f"file-{episode.episode_index:06d}.mp4"
            )
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                self.close()
                raise FileNotFoundError(f"cannot open dataset video: {path}")
            self._captures.append(capture)
            self._next_frames.append(0)

    def read(self, frame_index: int) -> list[np.ndarray]:
        index = int(frame_index)
        if not 0 <= index < self.episode.num_frames:
            raise IndexError(f"frame {index} outside [0,{self.episode.num_frames})")
        images: list[np.ndarray] = []
        for slot, (camera, capture) in enumerate(zip(CAMERA_ORDER, self._captures)):
            if self._next_frames[slot] != index:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, bgr = capture.read()
            if not ok or bgr is None:
                raise RuntimeError(f"failed reading {camera} frame {index}")
            self._next_frames[slot] = index + 1
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape != (384, 384, 3):
                raise ValueError(f"unexpected {camera} frame shape {rgb.shape}; expected 384x384 RGB")
            images.append(np.ascontiguousarray(rgb))
        return images

    def read_many(self, frame_indices: Iterable[int]) -> dict[int, list[np.ndarray]]:
        return {int(index): self.read(int(index)) for index in frame_indices}

    def close(self) -> None:
        for capture in self._captures:
            capture.release()
        self._captures.clear()
        self._next_frames.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
