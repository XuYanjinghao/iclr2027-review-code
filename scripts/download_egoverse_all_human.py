#!/usr/bin/env python3
"""Incrementally download a fixed snapshot of all EgoVerse human episodes.

The default ``hybrid`` mode stores the official rendered MP4 plus every Zarr
object except image arrays. This retains poses, keypoints, timestamps,
annotations, and episode metadata without downloading original frame arrays.
``full-zarr`` remains available for the original lossless layout.

Completion markers are written only after a whole s5cmd chunk succeeds, while
``cp --if-size-differ`` resumes partial files at object granularity.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Iterable, Iterator

from sqlalchemy import bindparam, text

from egomimic.utils.aws.aws_data_utils import load_env
from egomimic.utils.aws.aws_sql import create_default_engine


logging.basicConfig(level=logging.INFO, format="%(message)s")
LOGGER = logging.getLogger(__name__)

HUMAN_EMBODIMENTS = (
    "human_bimanual",
    "human_left_arm",
    "human_right_arm",
)
BASE_MANIFEST_FIELDS = (
    "episode_hash",
    "zarr_processed_path",
    "lab",
    "embodiment",
    "task",
    "num_frames",
)
HYBRID_MANIFEST_FIELDS = BASE_MANIFEST_FIELDS + ("zarr_mp4_path",)

FULL_ROW_QUERY = text(
    """
    SELECT episode_hash, zarr_processed_path, lab, embodiment, task, num_frames
    FROM app.episodes
    WHERE COALESCE(is_deleted, false) = false
      AND zarr_processed_path IS NOT NULL
      AND zarr_processed_path <> ''
      AND embodiment IN :embodiments
      AND (CAST(:episode_hash AS TEXT) IS NULL OR episode_hash = :episode_hash)
    ORDER BY episode_hash
    """
).bindparams(bindparam("embodiments", expanding=True, value=HUMAN_EMBODIMENTS))

HYBRID_ROW_QUERY = text(
    """
    SELECT episode_hash, zarr_processed_path, lab, embodiment, task, num_frames,
           zarr_mp4_path
    FROM app.episodes
    WHERE COALESCE(is_deleted, false) = false
      AND zarr_processed_path IS NOT NULL
      AND zarr_processed_path <> ''
      AND zarr_mp4_path IS NOT NULL
      AND zarr_mp4_path <> ''
      AND embodiment IN :embodiments
      AND (CAST(:episode_hash AS TEXT) IS NULL OR episode_hash = :episode_hash)
    ORDER BY episode_hash
    """
).bindparams(bindparam("embodiments", expanding=True, value=HUMAN_EMBODIMENTS))

SUMMARY_QUERY = text(
    """
    SELECT lab, embodiment, COUNT(*) AS episodes,
           COUNT(DISTINCT task) AS tasks,
           COALESCE(SUM(num_frames), 0) AS frames
    FROM app.episodes
    WHERE COALESCE(is_deleted, false) = false
      AND zarr_processed_path IS NOT NULL
      AND zarr_processed_path <> ''
      AND embodiment IN :embodiments
    GROUP BY lab, embodiment
    ORDER BY lab, embodiment
    """
).bindparams(bindparam("embodiments", expanding=True, value=HUMAN_EMBODIMENTS))


def _manifest_fields(content: str) -> tuple[str, ...]:
    return HYBRID_MANIFEST_FIELDS if content == "hybrid" else BASE_MANIFEST_FIELDS


def _iter_database_rows(
    content: str, episode_hash: str | None = None
) -> Iterator[dict[str, object]]:
    fields = _manifest_fields(content)
    query = HYBRID_ROW_QUERY if content == "hybrid" else FULL_ROW_QUERY
    engine = create_default_engine()
    try:
        # Only manifest columns are selected, so client-side buffering is modest and
        # substantially faster than a high-latency server cursor for ~400k rows.
        with engine.connect() as connection:
            result = connection.execute(
                query, {"episode_hash": episode_hash}
            ).mappings()
            for row in result:
                yield {field: row.get(field) for field in fields}
    finally:
        engine.dispose()


def _database_summary() -> list[dict[str, object]]:
    engine = create_default_engine()
    try:
        with engine.connect() as connection:
            return [dict(row) for row in connection.execute(SUMMARY_QUERY).mappings()]
    finally:
        engine.dispose()


def _print_summary(rows: list[dict[str, object]]) -> tuple[int, int]:
    total_episodes = sum(int(row["episodes"]) for row in rows)
    total_frames = sum(int(row["frames"]) for row in rows)
    print("\nCurrent downloadable human-data snapshot")
    for row in rows:
        hours = int(row["frames"]) / 108_000
        print(
            f"  {row['lab']:<10} {row['embodiment']:<18} "
            f"episodes={int(row['episodes']):>7,} tasks={int(row['tasks']):>6,} "
            f"hours={hours:>8.1f}"
        )
    print(
        f"  TOTAL episodes={total_episodes:,} "
        f"known_hours_at_30fps={total_frames / 108_000:,.1f}"
    )
    return total_episodes, total_frames


def _write_manifest(
    manifest_path: Path,
    state_dir: Path,
    content: str,
    episode_hash: str | None = None,
) -> None:
    fields = _manifest_fields(content)
    state_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        prefix="full_manifest_",
        suffix=".csv.tmp",
        dir=state_dir,
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        count = 0
        for row in _iter_database_rows(content, episode_hash):
            writer.writerow({key: "" if row[key] is None else row[key] for key in fields})
            count += 1
    temporary_path.replace(manifest_path)
    LOGGER.info(
        "Wrote fixed %s manifest with %s episodes: %s",
        content,
        f"{count:,}",
        manifest_path,
    )


def _iter_manifest(manifest_path: Path, content: str) -> Iterator[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(_manifest_fields(content)).difference(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"Manifest is missing columns: {sorted(missing)}")
        yield from reader


def _chunks(rows: Iterable[dict[str, str]], size: int) -> Iterator[list[dict[str, str]]]:
    chunk: list[dict[str, str]] = []
    for row in rows:
        chunk.append(row)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _format_bytes(value: float) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    amount = float(value)
    for unit in units:
        if abs(amount) < 1024 or unit == units[-1]:
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} TiB"


def _format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "unknown"
    remaining = max(0, int(seconds))
    days, remaining = divmod(remaining, 86_400)
    hours, remaining = divmod(remaining, 3_600)
    minutes, seconds = divmod(remaining, 60)
    if days:
        return f"{days}d {hours:02d}h {minutes:02d}m"
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def _directory_size(path: Path) -> int:
    total = 0
    if not path.is_dir():
        return total
    for root, _, filenames in os.walk(path):
        for filename in filenames:
            try:
                total += (Path(root) / filename).stat().st_size
            except FileNotFoundError:
                # s5cmd may replace a temporary object while it is sampled.
                continue
    return total


def _chunk_size_on_disk(local_dir: Path, rows: list[dict[str, str]]) -> int:
    return sum(_directory_size(local_dir / row["episode_hash"]) for row in rows)


def _s5cmd_path() -> str:
    executable = shutil.which("s5cmd")
    if executable:
        return executable
    adjacent = Path(sys.executable).resolve().parent / "s5cmd"
    if adjacent.is_file():
        return str(adjacent)
    raise RuntimeError("s5cmd was not found in PATH or beside the active Python interpreter")


def _object_uri(path: str) -> str:
    if path.startswith("s3://"):
        return path
    return "s3://rldb/" + path.lstrip("/")


def _zarr_source_uri(processed_path: str) -> str:
    if processed_path.startswith("s3://"):
        return processed_path.rstrip("/") + "/*"
    return "s3://rldb/" + processed_path.lstrip("/").rstrip("/") + "/*"


def _sync_chunk(
    rows: list[dict[str, str]],
    *,
    local_dir: Path,
    state_dir: Path,
    complete_dir: Path,
    workers: int,
    retry_count: int,
    progress_interval: float,
    content: str,
) -> tuple[int, float]:
    before_size = _chunk_size_on_disk(local_dir, rows)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f"s5cmd_{content}_",
        suffix=".txt",
        dir=state_dir,
        delete=False,
    ) as handle:
        batch_path = Path(handle.name)
        for row in rows:
            episode_hash = row["episode_hash"]
            destination = local_dir / episode_hash
            destination.mkdir(parents=True, exist_ok=True)
            if content == "hybrid":
                zarr_destination = destination / "zarr"
                zarr_destination.mkdir(parents=True, exist_ok=True)
                handle.write(
                    f'cp --if-size-differ "{_object_uri(row["zarr_mp4_path"])}" '
                    f'"{destination}/video.mp4"\n'
                )
                handle.write(
                    'cp --if-size-differ --exclude "images.*/*" '
                    f'"{_zarr_source_uri(row["zarr_processed_path"])}" '
                    f'"{zarr_destination}/"\n'
                )
            else:
                handle.write(
                    f'cp --if-size-differ "{_zarr_source_uri(row["zarr_processed_path"])}" '
                    f'"{destination}/"\n'
                )

    load_env()
    endpoint = os.environ.get("R2_ENDPOINT_URL")
    access_key = os.environ.get("R2_ACCESS_KEY_ID")
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY")
    if not all((endpoint, access_key, secret_key)):
        batch_path.unlink(missing_ok=True)
        raise RuntimeError("R2 credentials are missing from ~/.egoverse_env")

    environment = os.environ.copy()
    environment.update(
        AWS_ACCESS_KEY_ID=str(access_key),
        AWS_SECRET_ACCESS_KEY=str(secret_key),
        AWS_DEFAULT_REGION="auto",
        AWS_REGION="auto",
    )
    command = [
        _s5cmd_path(),
        "--endpoint-url",
        str(endpoint),
        "--numworkers",
        str(workers),
        "--retry-count",
        str(retry_count),
        "--log",
        "error",
        "--stat",
        "run",
        str(batch_path),
    ]
    started = time.monotonic()
    previous_time = started
    previous_size = before_size
    process = subprocess.Popen(command, env=environment)
    try:
        while True:
            try:
                return_code = process.wait(timeout=progress_interval)
                break
            except subprocess.TimeoutExpired:
                now = time.monotonic()
                current_size = _chunk_size_on_disk(local_dir, rows)
                recent_bytes = max(0, current_size - previous_size)
                total_new_bytes = max(0, current_size - before_size)
                recent_rate = recent_bytes / max(now - previous_time, 1e-6)
                average_rate = total_new_bytes / max(now - started, 1e-6)
                LOGGER.info(
                    "  active chunk: downloaded=%s recent=%s/s average=%s/s "
                    "elapsed=%s",
                    _format_bytes(total_new_bytes),
                    _format_bytes(recent_rate),
                    _format_bytes(average_rate),
                    _format_duration(now - started),
                )
                previous_time = now
                previous_size = current_size
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    finally:
        batch_path.unlink(missing_ok=True)

    elapsed = time.monotonic() - started
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)
    after_size = _chunk_size_on_disk(local_dir, rows)
    for row in rows:
        (complete_dir / row["episode_hash"]).touch()
    return max(0, after_size - before_size), elapsed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument(
        "--content",
        choices=("hybrid", "full-zarr"),
        default="hybrid",
        help="hybrid downloads MP4 + non-image Zarr (default); full-zarr downloads all arrays.",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--retry-count", type=int, default=20)
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=15.0,
        help="Seconds between live speed reports for an active chunk.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--episode-hash",
        help="Download only this episode from the fixed manifest (useful for validation).",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        help="Stop after this many pending episodes in the current invocation.",
    )
    parser.add_argument(
        "--skip-existing-dir",
        type=Path,
        action="append",
        default=[],
        help=(
            "Skip hashes already present as episode directories under this path. "
            "May be supplied more than once for older downloads."
        ),
    )
    parser.add_argument(
        "--refresh-manifest",
        action="store_true",
        help="Refresh the fixed snapshot to include newly published episodes.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.workers < 1 or args.chunk_size < 1 or args.retry_count < 0:
        raise ValueError("workers/chunk-size must be positive and retry-count non-negative")
    if args.max_episodes is not None and args.max_episodes < 1:
        raise ValueError("max-episodes must be positive")
    if args.progress_interval < 1:
        raise ValueError("progress-interval must be at least 1 second")

    if args.episode_hash:
        total_episodes = 1
        print(f"\nSingle-episode validation: {args.episode_hash}")
    else:
        summary = _database_summary()
        total_episodes, _ = _print_summary(summary)
    marker_name = "hybrid_completed" if args.content == "hybrid" else "completed"
    complete_dir = args.local_dir / ".egoverse_state" / marker_name
    completed_before = sum(1 for path in complete_dir.iterdir() if path.is_file()) if complete_dir.is_dir() else 0
    print(f"  existing completion markers: {completed_before:,}")
    print(f"  upper-bound pending episodes: {max(0, total_episodes - completed_before):,}")
    if args.dry_run:
        print("Dry run: no manifest or episode data was written.")
        return

    state_dir = args.local_dir / ".egoverse_state"
    complete_dir.mkdir(parents=True, exist_ok=True)
    if args.episode_hash:
        manifest_name = f"sample_{args.episode_hash}_{args.content}_manifest.csv"
    else:
        manifest_name = (
            "all_human_hybrid_manifest.csv"
            if args.content == "hybrid"
            else "all_human_manifest.csv"
        )
    manifest_path = args.local_dir / manifest_name
    if args.refresh_manifest or not manifest_path.is_file():
        if args.refresh_manifest and manifest_path.is_file():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup = state_dir / f"{manifest_path.stem}_{stamp}.csv"
            shutil.copy2(manifest_path, backup)
            LOGGER.info("Backed up previous manifest: %s", backup)
        _write_manifest(manifest_path, state_dir, args.content, args.episode_hash)
    else:
        LOGGER.info("Reusing fixed full-data manifest: %s", manifest_path)

    complete_hashes = {
        path.name for path in complete_dir.iterdir() if path.is_file()
    }
    external_hashes: set[str] = set()
    for directory in args.skip_existing_dir:
        if not directory.is_dir():
            raise RuntimeError(f"Skip-existing directory does not exist: {directory}")
        found = {path.name for path in directory.iterdir() if path.is_dir()}
        external_hashes.update(found)
        LOGGER.info(
            "Will skip %s existing episode directories found under %s",
            f"{len(found):,}",
            directory,
        )
    satisfied_hashes = complete_hashes | external_hashes
    manifest_total = 0
    completed = 0
    selected_total = 0
    for row in _iter_manifest(manifest_path, args.content):
        if args.episode_hash and row["episode_hash"] != args.episode_hash:
            continue
        selected_total += 1
        manifest_total += 1
        completed += row["episode_hash"] in satisfied_hashes
    if args.episode_hash and selected_total == 0:
        raise RuntimeError(f"Episode is not present in this manifest: {args.episode_hash}")
    LOGGER.info(
        "Fixed-manifest resume status: complete=%s pending=%s total=%s",
        f"{completed:,}",
        f"{manifest_total - completed:,}",
        f"{manifest_total:,}",
    )

    pending_rows = (
        row
        for row in _iter_manifest(manifest_path, args.content)
        if (not args.episode_hash or row["episode_hash"] == args.episode_hash)
        and row["episode_hash"] not in satisfied_hashes
    )
    if args.max_episodes is not None:
        pending_rows = (
            row for index, row in enumerate(pending_rows) if index < args.max_episodes
        )
    session_started = time.monotonic()
    session_bytes = 0
    session_completed = 0
    for index, chunk in enumerate(_chunks(pending_rows, args.chunk_size), start=1):
        LOGGER.info("Chunk %s: syncing %s episodes", f"{index:,}", f"{len(chunk):,}")
        new_bytes, chunk_elapsed = _sync_chunk(
            chunk,
            local_dir=args.local_dir,
            state_dir=state_dir,
            complete_dir=complete_dir,
            workers=args.workers,
            retry_count=args.retry_count,
            progress_interval=args.progress_interval,
            content=args.content,
        )
        completed += len(chunk)
        session_completed += len(chunk)
        session_bytes += new_bytes
        elapsed = time.monotonic() - session_started
        episode_rate = session_completed / max(elapsed, 1e-6)
        remaining = manifest_total - completed
        eta = remaining / episode_rate if episode_rate > 0 else None
        LOGGER.info(
            "Progress: %s/%s (%.3f%%), session=%s, recent=%s/s, "
            "average=%s/s, ETA~%s",
            f"{completed:,}",
            f"{manifest_total:,}",
            completed / manifest_total * 100,
            _format_bytes(session_bytes),
            _format_bytes(new_bytes / max(chunk_elapsed, 1e-6)),
            _format_bytes(session_bytes / max(elapsed, 1e-6)),
            _format_duration(eta),
        )

    if args.episode_hash or args.max_episodes is not None:
        LOGGER.info("Requested subset finished successfully.")
    else:
        LOGGER.info("All episodes in the fixed manifest have completion markers.")


if __name__ == "__main__":
    main()
