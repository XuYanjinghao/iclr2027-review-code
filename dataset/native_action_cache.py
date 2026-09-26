"""Process-safe SQLite cache for fixed-window native raw44 actions."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np


EpisodeCacheKey = tuple[str, str, int]


def initialize_native_action_cache(path: str | Path) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(target, timeout=60.0)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS native_episodes (
                dataset_name TEXT NOT NULL,
                task_id TEXT NOT NULL,
                episode_index INTEGER NOT NULL,
                num_frames INTEGER NOT NULL,
                action_dim INTEGER NOT NULL,
                action BLOB NOT NULL,
                action_mask BLOB NOT NULL,
                PRIMARY KEY (dataset_name, task_id, episode_index)
            ) WITHOUT ROWID
            """
        )
        columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(native_episodes)")
        }
        if "action_dim" not in columns:
            connection.execute(
                "ALTER TABLE native_episodes ADD COLUMN action_dim INTEGER NOT NULL DEFAULT 44"
            )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        connection.commit()
    finally:
        connection.close()
    return target


class NativeActionCache:
    """Open a read connection lazily so forked workers never share handles."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        self._pid: int | None = None
        self._connection: sqlite3.Connection | None = None

    def __getstate__(self):
        return {"path": self.path, "_pid": None, "_connection": None}

    def _connect(self) -> sqlite3.Connection:
        pid = os.getpid()
        if self._connection is None or self._pid != pid:
            if self._connection is not None:
                self._connection.close()
            if not self.path.is_file():
                raise FileNotFoundError(f"native action cache does not exist: {self.path}")
            uri = f"file:{self.path}?mode=ro"
            self._connection = sqlite3.connect(uri, uri=True, timeout=60.0)
            self._connection.execute("PRAGMA query_only=ON")
            self._pid = pid
        return self._connection

    def get(
        self, key: EpisodeCacheKey, *, window_start: int, horizon: int = 30
    ) -> tuple[np.ndarray, np.ndarray] | None:
        row = self._connect().execute(
            """
            SELECT num_frames, action_dim, action, action_mask FROM native_episodes
            WHERE dataset_name=? AND task_id=? AND episode_index=?
            """,
            key,
        ).fetchone()
        if row is None:
            return None
        num_frames = int(row[0])
        action_dim = int(row[1])
        start = int(window_start)
        end = start + int(horizon)
        if start < 0 or end > num_frames:
            raise IndexError(
                f"native cache window [{start},{end}) exceeds episode length {num_frames}: {key}"
            )
        action = np.frombuffer(row[2], dtype=np.float32).reshape(num_frames, action_dim)
        mask = np.frombuffer(row[3], dtype=np.float32).reshape(num_frames, action_dim)
        return action[start:end].copy(), mask[start:end].copy()


class NativeActionCacheWriter:
    def __init__(self, path: str | Path):
        self.path = initialize_native_action_cache(path)
        self.connection = sqlite3.connect(self.path, timeout=60.0)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")

    def put_many(
        self,
        rows: Iterable[tuple[EpisodeCacheKey, np.ndarray, np.ndarray]],
    ) -> int:
        payload = []
        for key, action, mask in rows:
            action_array = np.asarray(action, dtype=np.float32)
            mask_array = np.asarray(mask, dtype=np.float32)
            if (
                action_array.ndim != 2
                or action_array.shape[1] <= 0
                or mask_array.shape != action_array.shape
            ):
                raise ValueError(
                    f"native cache episodes must be [T,D], got {action_array.shape}/{mask_array.shape}"
                )
            payload.append(
                (*key, len(action_array), action_array.shape[1], action_array.tobytes(), mask_array.tobytes())
            )
        if not payload:
            return 0
        self.connection.executemany(
            """
            INSERT OR IGNORE INTO native_episodes
            (dataset_name, task_id, episode_index, num_frames, action_dim, action, action_mask)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        self.connection.commit()
        return len(payload)

    def set_metadata(self, key: str, value: str) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", (key, value)
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()
