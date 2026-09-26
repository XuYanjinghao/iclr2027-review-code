"""Terminal tee logging helpers for training entrypoints."""

from __future__ import annotations

import contextlib
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterator, TextIO


class _TeeStream:
    def __init__(self, *streams: TextIO):
        self.streams = streams

    def __getattr__(self, name: str):
        return getattr(self.streams[0], name)

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.streams[0], "isatty", lambda: False)())

    def fileno(self) -> int:
        return self.streams[0].fileno()


@contextlib.contextmanager
def tee_terminal_to_log(
    *,
    log_dir: str | Path = "logs",
    prefix: str = "train",
    enabled: bool = True,
) -> Iterator[Path | None]:
    """Mirror stdout/stderr to a timestamped log file.

    This keeps terminal training output in logs/ while leaving checkpoints and
    visualization outputs in their own directories.
    """
    if not enabled:
        yield None
        return

    log_root = Path(log_dir)
    log_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_root / f"{prefix}_{timestamp}.log"

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with open(log_path, "w", encoding="utf-8") as log_fp:
        sys.stdout = _TeeStream(original_stdout, log_fp)
        sys.stderr = _TeeStream(original_stderr, log_fp)
        try:
            print(f"Terminal log: {log_path}")
            yield log_path
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
