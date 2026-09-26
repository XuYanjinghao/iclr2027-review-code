"""Dataset-root episode index backed by compact memory-mapped binary files."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Iterator

import numpy as np


INDEX_VERSION = "dex-global-episode-index-v1"
INDEX_DIRNAME = ".dex_global_episode_index_v1"
MISSING_STRING = np.uint32(0xFFFFFFFF)
MISSING_INT = np.int64(-(2**63))
STRING_FIELDS = (
    "parquet_file",
    "episode_id",
    "source_id",
    "task_id",
    "video_file",
    "parquet_shard",
    "action_semantics",
    "equivalence_id",
    "equivalence_group_id",
)
RECORD_DTYPE = np.dtype(
    [
        ("episode_index", "<i8"),
        ("num_frames", "<i4"),
        ("video_start_frame", "<i8"),
        ("video_end_frame", "<i8"),
        ("split", "u1"),
        *((field, "<u4") for field in STRING_FIELDS),
    ],
    align=False,
)


def _file_signature(path: Path) -> list[int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return [int(stat.st_size), int(stat.st_mtime_ns)]


def _task_signature(dataset_root: Path, task_id: str) -> dict[str, Any]:
    task_path = dataset_root / task_id
    return {
        "task_id": task_id,
        "episode_index_cache": _file_signature(task_path / "episode_index_cache.json"),
        "info": _file_signature(task_path / "meta" / "info.json"),
    }


def source_signature(dataset_root: str | Path, task_ids: Sequence[str]) -> str:
    """Hash cheap source metadata without parsing millions of JSON records."""
    root = Path(dataset_root).resolve()
    digest = hashlib.sha256()
    digest.update(INDEX_VERSION.encode("ascii"))
    for task_id in task_ids:
        payload = _task_signature(root, str(task_id))
        digest.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


class GlobalEpisodeIndex:
    """Read-only owner of the record and string-table memory maps."""

    def __init__(self, index_dir: str | Path) -> None:
        self.index_dir = Path(index_dir)
        self.manifest = json.loads(
            (self.index_dir / "manifest.json").read_text(encoding="utf-8")
        )
        if self.manifest.get("version") != INDEX_VERSION:
            raise ValueError(f"unsupported global episode index: {self.manifest.get('version')!r}")
        self.records = np.memmap(
            self.index_dir / "records.bin",
            dtype=RECORD_DTYPE,
            mode="r",
            shape=(int(self.manifest["record_count"]),),
        )
        self.string_offsets = np.memmap(
            self.index_dir / "string_offsets.bin",
            dtype="<u8",
            mode="r",
            shape=(int(self.manifest["string_count"]) + 1,),
        )
        self._string_blob = np.memmap(
            self.index_dir / "strings.bin",
            dtype="u1",
            mode="r",
            shape=(int(self.manifest["string_bytes"]),),
        )
        self.task_spans = {
            str(item["task_id"]): (int(item["start"]), int(item["stop"]))
            for item in self.manifest["tasks"]
        }
        self.dataset_root = Path(str(self.manifest["dataset_root"])).resolve()
        self._decoded_strings: dict[int, str] = {}
        self._relocated_paths: dict[tuple[str, str], str] = {}

    def __getstate__(self) -> dict[str, str]:
        return {"index_dir": str(self.index_dir)}

    def __setstate__(self, state: Mapping[str, str]) -> None:
        self.__init__(state["index_dir"])

    def decode_string(self, string_id: int) -> str | None:
        value = int(string_id)
        if value == int(MISSING_STRING):
            return None
        cached = self._decoded_strings.get(value)
        if cached is not None:
            return cached
        start = int(self.string_offsets[value])
        stop = int(self.string_offsets[value + 1])
        decoded = self._string_blob[start:stop].tobytes().decode("utf-8")
        self._decoded_strings[value] = decoded
        return decoded

    def relocate_dataset_path(self, value: str, task_id: str) -> str:
        """Relocate absolute paths embedded on another host under this dataset root."""
        key = (str(value), str(task_id))
        cached = self._relocated_paths.get(key)
        if cached is not None:
            return cached
        path = Path(str(value))
        relocated = str(value)
        if path.is_absolute() and not path.is_relative_to(self.dataset_root):
            positions = [index for index, part in enumerate(path.parts) if part == str(task_id)]
            if positions:
                relocated = str(self.dataset_root.joinpath(*path.parts[positions[-1] :]))
        self._relocated_paths[key] = relocated
        return relocated

    def task(self, task_id: str) -> "MMapEpisodeSequence":
        start, stop = self.task_spans[str(task_id)]
        return MMapEpisodeSequence(self, np.arange(start, stop, dtype=np.int64))


class MMapEpisodeSequence(Sequence[dict[str, Any]]):
    """Lazy mapping view over selected global record positions."""

    def __init__(self, owner: GlobalEpisodeIndex, positions: np.ndarray) -> None:
        self.owner = owner
        self.positions = np.asarray(positions, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.positions.size)

    @property
    def num_frames_array(self) -> np.ndarray:
        return np.asarray(self.owner.records["num_frames"][self.positions], dtype=np.int64)

    @property
    def episode_index_array(self) -> np.ndarray:
        return np.asarray(self.owner.records["episode_index"][self.positions], dtype=np.int64)

    def select_split(self, split: str) -> "MMapEpisodeSequence | None":
        requested = 2 if str(split).lower() == "val" else 1
        split_codes = np.asarray(self.owner.records["split"][self.positions])
        if not np.any(split_codes != 0):
            return None
        return MMapEpisodeSequence(self.owner, self.positions[split_codes == requested])

    def select_positions(self, positions: np.ndarray) -> "MMapEpisodeSequence":
        return MMapEpisodeSequence(self.owner, self.positions[np.asarray(positions, dtype=np.int64)])

    def __getitem__(self, index):
        if isinstance(index, slice):
            return MMapEpisodeSequence(self.owner, self.positions[index])
        position = int(index)
        if position < 0:
            position += len(self)
        if position < 0 or position >= len(self):
            raise IndexError(position)
        record = self.owner.records[int(self.positions[position])]
        result: dict[str, Any] = {
            "episode_index": int(record["episode_index"]),
            "num_frames": int(record["num_frames"]),
        }
        for field in STRING_FIELDS:
            value = self.owner.decode_string(int(record[field]))
            if value is not None:
                result[field] = value
        task_id = str(result.get("task_id", ""))
        if task_id:
            for field in ("parquet_file", "video_file", "parquet_shard"):
                value = result.get(field)
                if value:
                    result[field] = self.owner.relocate_dataset_path(str(value), task_id)
        start = int(record["video_start_frame"])
        end = int(record["video_end_frame"])
        if start != int(MISSING_INT) and start != 0:
            result["video_start_frame"] = start
        if end != int(MISSING_INT):
            result["video_end_frame"] = end
        split_code = int(record["split"])
        if split_code:
            result["episode_metadata"] = {"split": "train" if split_code == 1 else "val"}
        return result


def _load_task_records(cache_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    records = payload.get("episodes")
    if not isinstance(records, list) or not records:
        raise ValueError(f"invalid or empty per-task episode index: {cache_path}")
    if payload.get("version") != "1.6-virtual-video":
        metadata_path = cache_path.parent / "meta" / "episodes.jsonl"
        metadata: dict[int, dict[str, Any]] = {}
        if metadata_path.is_file():
            with metadata_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        item = json.loads(line)
                        if item.get("episode_index") is not None:
                            metadata[int(item["episode_index"])] = item
        records = [
            {**record, **metadata.get(int(record["episode_index"]), {})}
            for record in records
        ]
    return records


def _build_index(dataset_root: Path, task_ids: Sequence[str], target: Path) -> None:
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}-{time.time_ns()}")
    temporary.mkdir(parents=True, exist_ok=False)
    string_ids: dict[str, int] = {}
    strings: list[bytes] = []
    task_entries: list[dict[str, Any]] = []
    total = 0

    def encode_string(value: Any) -> np.uint32:
        if value is None:
            return MISSING_STRING
        text = str(value)
        existing = string_ids.get(text)
        if existing is None:
            existing = len(strings)
            string_ids[text] = existing
            strings.append(text.encode("utf-8"))
        return np.uint32(existing)

    try:
        with (temporary / "records.bin").open("wb") as record_handle:
            for task_id in task_ids:
                records = _load_task_records(
                    dataset_root / str(task_id) / "episode_index_cache.json"
                )
                packed = np.empty(len(records), dtype=RECORD_DTYPE)
                packed["episode_index"] = [int(item["episode_index"]) for item in records]
                packed["num_frames"] = [int(item["num_frames"]) for item in records]
                packed["video_start_frame"] = [
                    int(item.get("video_start_frame", MISSING_INT)) for item in records
                ]
                packed["video_end_frame"] = [
                    int(item.get("video_end_frame", MISSING_INT))
                    if item.get("video_end_frame") is not None
                    else MISSING_INT
                    for item in records
                ]
                packed["split"] = [
                    1 if str((item.get("episode_metadata") or {}).get("split", "")).lower() == "train"
                    else 2 if str((item.get("episode_metadata") or {}).get("split", "")).lower() == "val"
                    else 0
                    for item in records
                ]
                for field in STRING_FIELDS:
                    packed[field] = [
                        encode_string(
                            item.get(field, task_id if field == "task_id" else None)
                        )
                        for item in records
                    ]
                packed.tofile(record_handle)
                task_entries.append(
                    {"task_id": str(task_id), "start": total, "stop": total + len(records)}
                )
                total += len(records)

        offsets = np.empty(len(strings) + 1, dtype="<u8")
        offsets[0] = 0
        with (temporary / "strings.bin").open("wb") as string_handle:
            for index, value in enumerate(strings, start=1):
                string_handle.write(value)
                offsets[index] = offsets[index - 1] + len(value)
        offsets.tofile(temporary / "string_offsets.bin")
        manifest = {
            "version": INDEX_VERSION,
            "dataset_root": str(dataset_root),
            "source_signature": source_signature(dataset_root, task_ids),
            "record_count": total,
            "record_size": RECORD_DTYPE.itemsize,
            "string_count": len(strings),
            "string_bytes": int(offsets[-1]),
            "tasks": task_entries,
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        if target.exists():
            backup = target.with_name(f".{target.name}.old-{os.getpid()}")
            os.replace(target, backup)
            os.replace(temporary, target)
            shutil.rmtree(backup, ignore_errors=True)
        else:
            os.replace(temporary, target)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def load_or_build_global_episode_index(
    dataset_root: str | Path,
    task_ids: Sequence[str],
    *,
    cache_dir: str | Path | None = None,
) -> GlobalEpisodeIndex:
    """Open a current global index, rebuilding it atomically when necessary."""
    root = Path(dataset_root).resolve()
    base = Path(cache_dir).expanduser() if cache_dir else root / INDEX_DIRNAME
    if not base.is_absolute():
        base = root / base
    taskset_hash = hashlib.sha256(
        (str(root) + "\0" + "\0".join(str(task_id) for task_id in task_ids)).encode("utf-8")
    ).hexdigest()[:16]
    target = base / taskset_hash
    expected_signature = source_signature(root, task_ids)
    manifest_path = target / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        complete = all(
            (target / filename).is_file()
            for filename in ("records.bin", "strings.bin", "string_offsets.bin")
        )
        if (
            complete
            and manifest.get("version") == INDEX_VERSION
            and manifest.get("source_signature") == expected_signature
            and [item.get("task_id") for item in manifest.get("tasks", [])]
            == [str(task_id) for task_id in task_ids]
        ):
            return GlobalEpisodeIndex(target)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        pass

    lock_path = target.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock_handle:
        try:
            import fcntl

            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass
        try:
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("source_signature") == expected_signature:
                    return GlobalEpisodeIndex(target)
            _build_index(root, task_ids, target)
        finally:
            try:
                import fcntl

                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            except ImportError:
                pass
    return GlobalEpisodeIndex(target)


def iter_index_manifests(dataset_roots: Iterator[str | Path]) -> Iterator[Path]:
    for root in dataset_roots:
        base = Path(root).expanduser().resolve() / INDEX_DIRNAME
        if base.is_dir():
            yield from base.glob("*/manifest.json")
