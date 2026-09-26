"""Self-contained V3 Stage-1 records stored in mmap-friendly shards."""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import random
import subprocess
import threading
import bisect
from collections import OrderedDict, defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import BatchSampler, Dataset


V3_SHARD_SCHEMA_VERSION = 1
V3_INT8_SHARD_SCHEMA_VERSION = 2
V3_SUPPORTED_SHARD_SCHEMA_VERSIONS = {
    V3_SHARD_SCHEMA_VERSION,
    V3_INT8_SHARD_SCHEMA_VERSION,
}
V3_VISUAL_SHAPE = (1, 2, 576, 1024)
V3_VISUAL_SCALE_SHAPE = (1, 2, 576, 1)
V3_ACTION_SHAPE = (30, 324)
V3_VISUAL_BYTES = math.prod(V3_VISUAL_SHAPE) * torch.float16.itemsize
REQUIRED_TENSORS = {
    "visual_features": (torch.float16, V3_VISUAL_SHAPE),
    "action": (torch.float32, V3_ACTION_SHAPE),
    "valid_mask": (torch.float32, V3_ACTION_SHAPE),
    "vision_mask": (torch.bool, (2,)),
    "camera_valid": (torch.bool, (1,)),
}
INT8_REQUIRED_TENSORS = {
    "visual_features_q": (torch.int8, V3_VISUAL_SHAPE),
    "visual_features_scale": (torch.float16, V3_VISUAL_SCALE_SHAPE),
    "action": (torch.float32, V3_ACTION_SHAPE),
    "valid_mask": (torch.float32, V3_ACTION_SHAPE),
    "vision_mask": (torch.bool, (2,)),
    "camera_valid": (torch.bool, (1,)),
}
INDEX_COLUMNS = (
    "sample_id", "source_index", "dataset_name", "task_id", "equivalence_id", "episode_index",
    "window_start", "window_end", "shard_id", "row_id", "cache_identity",
)


class CompactRecordTable(Sequence[Mapping[str, Any]]):
    """Columnar shard index with a mapping-compatible row view.

    The 3k-hour human corpus contains millions of windows.  Turning its parquet
    index into one Python dict per row costs several GiB and defeats the point
    of sharded I/O.  Keep numeric columns in NumPy and dictionary-encode strings
    while preserving the small ``records[index][column]`` API used by samplers.
    """

    _STRING_COLUMNS = {"dataset_name", "task_id", "equivalence_id", "cache_identity"}

    def __init__(self, frame: pd.DataFrame):
        self._length = int(len(frame))
        self._numeric: dict[str, np.ndarray] = {}
        self._string_codes: dict[str, np.ndarray] = {}
        self._string_values: dict[str, tuple[str, ...]] = {}
        for name in frame.columns:
            if name in self._STRING_COLUMNS:
                categorical = pd.Categorical(frame[name])
                self._string_codes[name] = categorical.codes.astype(np.int32, copy=False)
                self._string_values[name] = tuple(str(value) for value in categorical.categories)
            else:
                self._numeric[name] = frame[name].to_numpy(copy=False)

    def __len__(self) -> int:
        return self._length

    def value(self, index: int, name: str) -> Any:
        index = int(index)
        if name in self._numeric:
            value = self._numeric[name][index]
            return value.item() if isinstance(value, np.generic) else value
        code = int(self._string_codes[name][index])
        return None if code < 0 else self._string_values[name][code]

    def column(self, name: str) -> np.ndarray:
        if name in self._numeric:
            return self._numeric[name]
        codes = self._string_codes[name]
        values = self._string_values[name]
        return np.asarray([None if code < 0 else values[int(code)] for code in codes], dtype=object)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(self._length))]
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        return {
            name: self.value(index, name)
            for name in (*self._numeric.keys(), *self._string_codes.keys())
        }


class ConcatenatedRecordTable(Sequence[Mapping[str, Any]]):
    """Zero-copy logical concatenation with collision-free global shard IDs."""

    def __init__(self, tables: Sequence[CompactRecordTable], shard_offsets: Sequence[int]):
        self.tables = tuple(tables)
        self.shard_offsets = tuple(int(value) for value in shard_offsets)
        self.cumulative = np.cumsum([len(table) for table in self.tables], dtype=np.int64)

    def __len__(self) -> int:
        return int(self.cumulative[-1]) if len(self.cumulative) else 0

    def _route(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        source = bisect.bisect_right(self.cumulative, index)
        previous = 0 if source == 0 else int(self.cumulative[source - 1])
        return source, index - previous

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        source, local = self._route(int(index))
        row = dict(self.tables[source][local])
        row["shard_id"] = int(row["shard_id"]) + self.shard_offsets[source]
        return row

    def column(self, name: str) -> np.ndarray:
        chunks = []
        for table, offset in zip(self.tables, self.shard_offsets):
            values = table.column(name)
            chunks.append(values.astype(np.int64, copy=False) + offset if name == "shard_id" else values)
        return np.concatenate(chunks) if chunks else np.asarray([], dtype=np.int64)


def sha256_file(path: str | Path, *, chunk_bytes: int = 32 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


class ShardReadAhead:
    """Warm shards into page cache or atomically stage them on fast local storage."""

    def __init__(
        self,
        *,
        chunk_bytes: int = 32 << 20,
        queue_depth: int = 2,
        staging_dir: str | Path | None = None,
        staging_capacity_bytes: int = 384 << 30,
        staging_copy_command: str | Path | None = None,
        staging_io_depth: int = 32,
        staging_path_resolver: Callable[[Path], Path] | None = None,
    ):
        self.chunk_bytes = max(1 << 20, int(chunk_bytes))
        self.staging_dir = Path(staging_dir).expanduser().resolve() if staging_dir else None
        self.staging_capacity_bytes = max(1, int(staging_capacity_bytes))
        self.staging_copy_command = (
            Path(staging_copy_command).expanduser().resolve() if staging_copy_command else None
        )
        self.staging_io_depth = max(1, int(staging_io_depth))
        self.staging_path_resolver = staging_path_resolver
        if self.staging_copy_command is not None and not os.access(self.staging_copy_command, os.X_OK):
            raise FileNotFoundError(
                f"V3 staging copy helper is not executable: {self.staging_copy_command}"
            )
        if self.staging_dir is not None:
            self.staging_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[
            tuple[str, tuple[Path, ...], threading.Event] | None
        ] = queue.Queue(maxsize=max(1, int(queue_depth)))
        self._error: BaseException | None = None
        self.bytes_read = 0
        self.requests_completed = 0
        self.staging_copy_seconds = 0.0
        self.staging_copy_files = 0
        self.cache_drop_requests = 0
        self.cache_drop_bytes = 0
        self._thread = threading.Thread(target=self._run, name="v3-shard-readahead", daemon=True)
        self._thread.start()

    def _staged_path(self, source: Path) -> Path:
        assert self.staging_dir is not None
        if self.staging_path_resolver is not None:
            return Path(self.staging_path_resolver(source)).expanduser().resolve()
        return self.staging_dir / source.name

    def _evict_for(self, required_bytes: int, protected: set[Path]) -> None:
        assert self.staging_dir is not None
        files = [path for path in self.staging_dir.rglob("*.safetensors") if path.is_file()]
        used = sum(path.stat().st_size for path in files)
        candidates = sorted(
            (path for path in files if path not in protected),
            key=lambda path: path.stat().st_mtime_ns,
        )
        while used + required_bytes > self.staging_capacity_bytes and candidates:
            victim = candidates.pop(0)
            size = victim.stat().st_size
            victim.unlink()
            used -= size
        if used + required_bytes > self.staging_capacity_bytes:
            raise RuntimeError(
                f"V3 staging cache capacity is too small: used={used} required={required_bytes} "
                f"capacity={self.staging_capacity_bytes}"
            )

    def _copy_to_staging(self, source: Path, temporary: Path) -> None:
        if self.staging_copy_command is not None:
            completed = subprocess.run(
                [
                    str(self.staging_copy_command),
                    str(source),
                    str(temporary),
                    str(max(1, self.chunk_bytes >> 20)),
                    str(self.staging_io_depth),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    "V3 direct staging copy failed: "
                    f"source={source} returncode={completed.returncode} "
                    f"stderr={completed.stderr.strip()!r}"
                )
            try:
                metrics = json.loads(completed.stdout.strip().splitlines()[-1])
            except (IndexError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    f"V3 direct staging copy returned invalid metrics: {completed.stdout!r}"
                ) from exc
            source_size = source.stat().st_size
            if int(metrics.get("bytes", -1)) != source_size:
                raise RuntimeError(
                    "V3 direct staging copy byte count mismatch: "
                    f"source={source_size} copied={metrics.get('bytes')!r}"
                )
            self.bytes_read += source_size
            self.staging_copy_seconds += float(metrics.get("seconds", 0.0))
            self.staging_copy_files += 1
            return

        buffer = bytearray(self.chunk_bytes)
        view = memoryview(buffer)
        with source.open("rb", buffering=0) as input_stream, temporary.open("wb", buffering=0) as output_stream:
            while count := input_stream.readinto(view):
                output_stream.write(view[:count])
                self.bytes_read += int(count)
            os.fsync(output_stream.fileno())

    def _stage(self, paths: tuple[Path, ...]) -> None:
        assert self.staging_dir is not None
        destinations = {self._staged_path(path) for path in paths}
        missing: list[tuple[Path, Path]] = []
        for source in paths:
            destination = self._staged_path(source)
            if destination.is_file() and destination.stat().st_size == source.stat().st_size:
                continue
            destination.unlink(missing_ok=True)
            missing.append((source, destination))
        self._evict_for(sum(source.stat().st_size for source, _ in missing), destinations)
        for source, destination in missing:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + f".part-{os.getpid()}")
            try:
                self._copy_to_staging(source, temporary)
                if temporary.stat().st_size != source.stat().st_size:
                    raise RuntimeError(
                        f"V3 staged shard size mismatch: {temporary} != {source}"
                    )
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        for destination in destinations:
            if destination.is_file():
                os.utime(destination, None)

    def _run(self) -> None:
        buffer = bytearray(self.chunk_bytes)
        view = memoryview(buffer)
        while True:
            request = self._queue.get()
            if request is None:
                return
            operation, paths, event = request
            try:
                if operation == "drop":
                    self._drop_page_cache(paths)
                elif self.staging_dir is not None:
                    self._stage(paths)
                else:
                    for path in paths:
                        with path.open("rb", buffering=0) as stream:
                            while count := stream.readinto(view):
                                self.bytes_read += int(count)
                if operation == "warm":
                    self.requests_completed += 1
            except BaseException as exc:  # propagated at the training boundary
                self._error = exc
            finally:
                event.set()

    def _drop_page_cache(self, paths: tuple[Path, ...]) -> None:
        """Release consumed archive pages without disturbing staged files."""

        if self.staging_dir is not None or not hasattr(os, "posix_fadvise"):
            return
        advice = getattr(os, "POSIX_FADV_DONTNEED", None)
        if advice is None:
            return
        released = 0
        for path in paths:
            descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
            try:
                os.posix_fadvise(descriptor, 0, 0, advice)
                released += path.stat().st_size
            finally:
                os.close(descriptor)
        self.cache_drop_requests += 1
        self.cache_drop_bytes += released

    def submit(self, paths: Sequence[str | Path]) -> threading.Event:
        self.raise_if_failed()
        event = threading.Event()
        self._queue.put(("warm", tuple(Path(path) for path in paths), event))
        return event

    def drop(self, paths: Sequence[str | Path]) -> threading.Event:
        """Queue a release after consumers have moved past these paths."""

        self.raise_if_failed()
        event = threading.Event()
        self._queue.put(("drop", tuple(Path(path) for path in paths), event))
        return event

    def wait(self, event: threading.Event) -> None:
        event.wait()
        self.raise_if_failed()

    def raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError("V3 shard readahead failed") from self._error

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        self.raise_if_failed()


class V3ShardedRecordDataset(Dataset):
    """Map-style reader for self-contained V3 safetensors shards."""

    def __init__(
        self,
        root: str | Path,
        *,
        index_path: str | Path | None = None,
        allow_index_subset: bool = False,
        expected_cache_identity: str | None = None,
        expected_dataset_names: Sequence[str] | None = None,
        max_open_shards: int = 4,
        staging_dir: str | Path | None = None,
        include_visual: bool = True,
    ):
        self.root = Path(root).expanduser().resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"V3 shard manifest does not exist: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.storage_layout = str(self.manifest.get("storage_layout", "self_contained_v1"))
        if self.storage_layout not in {"self_contained_v1", "factorized_visual_action_v1"}:
            raise ValueError(f"Unsupported V3 shard storage layout: {self.storage_layout!r}")
        schema_version = int(self.manifest.get("schema_version", -1))
        if schema_version not in V3_SUPPORTED_SHARD_SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported V3 shard schema: {self.manifest.get('schema_version')!r}")
        self.visual_dtype = str(self.manifest.get("visual_dtype", "float16"))
        self.include_visual = bool(include_visual)
        if self.visual_dtype not in {"float16", "int8_per_token_symmetric"}:
            raise ValueError(f"Unsupported V3 shard visual dtype: {self.visual_dtype!r}")
        if self.visual_dtype == "int8_per_token_symmetric" and schema_version != V3_INT8_SHARD_SCHEMA_VERSION:
            raise ValueError("INT8 V3 shards require schema_version=2")
        resolved_index = Path(index_path).expanduser().resolve() if index_path else self.root / "index.parquet"
        if not resolved_index.is_file():
            raise FileNotFoundError(f"V3 shard index does not exist: {resolved_index}")
        frame = pd.read_parquet(resolved_index, columns=list(INDEX_COLUMNS))
        missing = sorted(set(INDEX_COLUMNS) - set(frame.columns))
        if missing:
            raise ValueError(f"V3 shard index is missing columns: {missing}")
        manifest_count = int(self.manifest.get("sample_count", -1))
        manifest_identity = str(self.manifest.get("cache_identity", ""))
        if expected_cache_identity and manifest_identity != str(expected_cache_identity):
            raise ValueError(
                "V3 shard cache identity mismatch: "
                f"manifest={manifest_identity!r} expected={str(expected_cache_identity)!r}"
            )
        if allow_index_subset:
            if not 0 < len(frame) <= manifest_count:
                raise ValueError(
                    f"V3 shard subset index must contain 1..{manifest_count} rows, got {len(frame)}"
                )
        elif len(frame) != manifest_count:
            raise ValueError(
                f"V3 shard count mismatch: index={len(frame)} manifest={manifest_count}"
            )
        identities = set(frame["cache_identity"].astype(str).unique())
        if identities != {manifest_identity}:
            raise ValueError(
                "V3 shard index cache identity mismatch: "
                f"index={sorted(identities)} manifest={manifest_identity!r}"
            )
        if frame["sample_id"].duplicated().any():
            raise ValueError("V3 shard index contains duplicate sample_id values")
        if frame[["shard_id", "row_id"]].duplicated().any():
            raise ValueError("V3 shard index contains duplicate shard_id/row_id records")
        manifest_shards = {
            int(item["shard_id"]): int(item.get("visual_sample_count", item["sample_count"]))
            for item in self.manifest.get("shards", [])
        }
        unknown_shards = sorted(set(frame["shard_id"].astype(int)) - set(manifest_shards))
        if unknown_shards:
            raise ValueError(f"V3 shard index references unknown shard IDs: {unknown_shards[:16]}")
        row_limits = frame["shard_id"].astype(int).map(manifest_shards)
        row_ids = frame["row_id"].astype(int)
        invalid_rows = (row_ids < 0) | (row_ids >= row_limits)
        if bool(invalid_rows.any()):
            raise ValueError("V3 shard index contains out-of-range row_id values")
        if expected_dataset_names is not None:
            expected_names = {str(value) for value in expected_dataset_names}
            actual_names = set(frame["dataset_name"].astype(str).unique())
            if actual_names != expected_names:
                raise ValueError(
                    "V3 shard subset dataset mismatch: "
                    f"index={sorted(actual_names)} expected={sorted(expected_names)}"
                )
        self.records = CompactRecordTable(frame)
        del frame
        if self.storage_layout == "factorized_visual_action_v1":
            visual_root = self._resolve_manifest_root(self.manifest.get("visual_root", "."))
            action_root = self._resolve_manifest_root(self.manifest.get("action_root", "."))
            self.shard_files = {
                int(item["shard_id"]): (
                    visual_root / str(item["visual_path"]),
                    action_root / str(item["action_path"]),
                )
                for item in self.manifest.get("shards", [])
            }
        else:
            self.shard_files = {
                int(item["shard_id"]): (self.root / str(item["path"]),)
                for item in self.manifest.get("shards", [])
            }
        self.staging_dir = (
            Path(staging_dir).expanduser().resolve() / str(self.manifest.get("cache_identity", "unknown"))
            if staging_dir
            else None
        )
        self.max_open_shards = max(1, int(max_open_shards))
        self._open_shards: OrderedDict[int, dict[str, torch.Tensor]] = OrderedDict()
        self.preprocess_stats = None
        self.preprocess_stats_by_dataset = None
        self.action_normalizer_metadata = dict(self.manifest.get("action_normalizer", {}))

    def _resolve_manifest_root(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path.resolve() if path.is_absolute() else (self.root / path).resolve()

    def __len__(self) -> int:
        return len(self.records)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_open_shards"] = OrderedDict()
        return state

    def shard_path(self, shard_id: int) -> Path:
        """Backward-compatible primary path (the visual component)."""
        return self.shard_paths(shard_id)[0]

    def staged_path_for_source(self, source: str | Path) -> Path:
        if self.staging_dir is None:
            raise RuntimeError("V3 shard dataset has no staging directory")
        return self.staging_dir / Path(source).name

    def shard_paths(self, shard_id: int) -> tuple[Path, ...]:
        sources = self.source_shard_paths(shard_id)
        if self.staging_dir is None:
            return sources
        resolved = []
        for source in sources:
            staged = self.staging_dir / source.name
            resolved.append(staged if staged.is_file() else source)
        return tuple(resolved)

    def source_shard_path(self, shard_id: int) -> Path:
        """Backward-compatible primary source path (the visual component)."""
        return self.source_shard_paths(shard_id)[0]

    def source_shard_paths(self, shard_id: int) -> tuple[Path, ...]:
        try:
            paths = self.shard_files[int(shard_id)]
        except KeyError as exc:
            raise KeyError(f"Unknown V3 shard_id={shard_id}") from exc
        if not self.include_visual and self.storage_layout == "factorized_visual_action_v1":
            return (paths[1],)
        return paths

    def _read_shard_component(self, path: Path) -> dict[str, torch.Tensor]:
        if self.include_visual:
            return load_file(path, device="cpu")
        with safe_open(path, framework="pt", device="cpu") as handle:
            return {
                key: handle.get_tensor(key)
                for key in ("action", "valid_mask")
                if key in handle.keys()
            }

    def _read_source_component(self, source: Path) -> dict[str, torch.Tensor]:
        """Read a staged component, falling back if cache eviction races the open.

        Readahead stages the next macroblock while DataLoader workers can still
        hold indices from the current one.  The staging cache is allowed to
        evict old files, so a worker may observe a staged file and then lose it
        before ``safe_open`` opens the path.  The archive source is immutable;
        retrying it preserves correctness and turns this rare race into an I/O
        slowdown instead of terminating a long training run.
        """
        if self.staging_dir is None:
            return self._read_shard_component(source)
        staged = self.staging_dir / source.name
        if not staged.is_file():
            return self._read_shard_component(source)
        try:
            return self._read_shard_component(staged)
        except FileNotFoundError:
            return self._read_shard_component(source)

    def _shard(self, shard_id: int) -> dict[str, torch.Tensor]:
        shard_id = int(shard_id)
        cached = self._open_shards.get(shard_id)
        if cached is not None:
            self._open_shards.move_to_end(shard_id)
            return cached
        tensors: dict[str, torch.Tensor] = {}
        for source in self.source_shard_paths(shard_id):
            component = self._read_source_component(source)
            duplicate = sorted(set(tensors).intersection(component))
            if duplicate:
                raise ValueError(f"Factorized V3 shard has duplicate tensors {duplicate}: {source}")
            tensors.update(component)
        if not self.include_visual:
            missing = sorted({"action", "valid_mask"} - set(tensors))
            if missing:
                raise ValueError(f"Action-only V3 shard is missing tensors: {missing}")
        elif self.visual_dtype == "int8_per_token_symmetric":
            validate_int8_shard_tensors(tensors)
        else:
            validate_shard_tensors(tensors)
        self._open_shards[shard_id] = tensors
        while len(self._open_shards) > self.max_open_shards:
            self._open_shards.popitem(last=False)
        return tensors

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[int(index)]
        tensors = self._shard(int(record["shard_id"]))
        row = int(record["row_id"])
        action = tensors["action"][row]
        valid = tensors["valid_mask"][row]
        sample = {
            "demo_action": action,
            "action_norm": action,
            "valid_mask": valid,
            "action_source": "action",
            "data_schema": "d324_state_action_camera_v4",
            "dataset_name": str(record["dataset_name"]),
            "task_id": str(record["task_id"]),
            "equivalence_id": None if pd.isna(record["equivalence_id"]) else str(record["equivalence_id"]),
            "episode_index": int(record["episode_index"]),
            "window_start": int(record["window_start"]),
            "window_end": int(record["window_end"]),
            "source_index": int(record["source_index"]),
            "sample_id": int(record["sample_id"]),
            "episode_length": int(action.shape[0]),
            "sampled_action_length": int(action.shape[0]),
        }
        if not self.include_visual:
            return sample
        sample.update({
            "visual_feature_kind": "vjepa_precomputed",
            "vision_attention_mask": tensors["vision_mask"][row],
            "camera_valid_mask": tensors["camera_valid"][row],
            "camera_names": ["first_person"],
            "sampled_video_length": 2,
            "sampled_visual_token_length": 2,
        })
        if self.visual_dtype == "int8_per_token_symmetric":
            sample["demo_vision_features_q"] = tensors["visual_features_q"][row]
            sample["demo_vision_features_scale"] = tensors["visual_features_scale"][row]
        else:
            sample["demo_vision_features"] = tensors["visual_features"][row]
        return sample


class V3ConcatenatedShardedRecordDataset(Dataset):
    """Present independent shard archives as one collision-free training set."""

    def __init__(
        self,
        datasets: Sequence[V3ShardedRecordDataset],
        *,
        expected_dataset_names: Sequence[str] | None = None,
    ):
        self.datasets = tuple(datasets)
        if not self.datasets:
            raise ValueError("V3 concatenated shard dataset requires at least one source")
        visual_dtypes = {dataset.visual_dtype for dataset in self.datasets}
        if len(visual_dtypes) != 1:
            raise ValueError(f"V3 shard sources cannot mix visual dtypes: {sorted(visual_dtypes)}")
        records_per_shard = {
            int(dataset.manifest.get("records_per_shard", 1024)) for dataset in self.datasets
        }
        if len(records_per_shard) != 1:
            raise ValueError(f"V3 shard sources disagree on records_per_shard: {sorted(records_per_shard)}")
        self.visual_dtype = next(iter(visual_dtypes))
        self._sample_cumulative = np.cumsum([len(dataset) for dataset in self.datasets], dtype=np.int64)
        shard_offsets: list[int] = []
        next_offset = 0
        self._shard_routes: dict[int, tuple[V3ShardedRecordDataset, int]] = {}
        for dataset in self.datasets:
            shard_offsets.append(next_offset)
            local_ids = sorted(dataset.shard_files)
            for local_id in local_ids:
                self._shard_routes[next_offset + int(local_id)] = (dataset, int(local_id))
            next_offset += (max(local_ids) + 1) if local_ids else 0
        self.records = ConcatenatedRecordTable(
            [dataset.records for dataset in self.datasets], shard_offsets
        )
        actual_names = set(str(value) for value in self.records.column("dataset_name"))
        if expected_dataset_names is not None and actual_names != {str(value) for value in expected_dataset_names}:
            raise ValueError(
                f"V3 concatenated dataset mismatch: actual={sorted(actual_names)} "
                f"expected={sorted(str(value) for value in expected_dataset_names)}"
            )
        self.manifest = {
            "cache_identity": "v3_concat_" + hashlib.sha256(
                "|".join(str(dataset.manifest.get("cache_identity", "")) for dataset in self.datasets).encode()
            ).hexdigest()[:16],
            "sample_count": len(self.records),
            "records_per_shard": next(iter(records_per_shard)),
            "visual_dtype": self.visual_dtype,
        }
        self.shard_files = {
            shard_id: dataset.source_shard_paths(local_id)
            for shard_id, (dataset, local_id) in self._shard_routes.items()
        }
        child_staging_dirs = [dataset.staging_dir for dataset in self.datasets]
        if all(path is not None for path in child_staging_dirs):
            staging_parents = {path.parent for path in child_staging_dirs if path is not None}
            if len(staging_parents) != 1:
                raise ValueError(
                    "V3 concatenated sources must share one staging-cache parent: "
                    f"{sorted(str(path) for path in staging_parents)}"
                )
            self.staging_dir = next(iter(staging_parents))
        else:
            self.staging_dir = None
        self._staged_paths_by_source: dict[Path, Path] = {}
        for dataset in self.datasets:
            if dataset.staging_dir is None:
                continue
            for paths in dataset.shard_files.values():
                for source in paths:
                    self._staged_paths_by_source[Path(source).resolve()] = (
                        dataset.staged_path_for_source(source)
                    )
        self.preprocess_stats = None
        self.preprocess_stats_by_dataset = None
        self.action_normalizer_metadata = {
            "per_source": {
                str(index): dataset.action_normalizer_metadata
                for index, dataset in enumerate(self.datasets)
            }
        }

    def __len__(self) -> int:
        return len(self.records)

    def _sample_route(self, index: int) -> tuple[V3ShardedRecordDataset, int]:
        if index < 0:
            index += len(self)
        source = bisect.bisect_right(self._sample_cumulative, index)
        previous = 0 if source == 0 else int(self._sample_cumulative[source - 1])
        return self.datasets[source], index - previous

    def __getitem__(self, index: int) -> dict[str, Any]:
        dataset, local = self._sample_route(int(index))
        return dataset[local]

    def source_shard_paths(self, shard_id: int) -> tuple[Path, ...]:
        try:
            dataset, local_id = self._shard_routes[int(shard_id)]
        except KeyError as exc:
            raise KeyError(f"Unknown concatenated V3 shard_id={shard_id}") from exc
        return dataset.source_shard_paths(local_id)

    def source_shard_path(self, shard_id: int) -> Path:
        return self.source_shard_paths(shard_id)[0]

    def staged_path_for_source(self, source: str | Path) -> Path:
        try:
            return self._staged_paths_by_source[Path(source).resolve()]
        except KeyError as exc:
            raise KeyError(f"Unknown concatenated V3 source path: {source}") from exc


class TaskDiverseShardBatchSampler(BatchSampler):
    """Block-local, without-replacement batches maximizing distinct tasks."""

    def __init__(
        self,
        dataset: V3ShardedRecordDataset,
        *,
        batch_size: int,
        drop_last: bool = True,
        shuffle: bool = True,
        seed: int = 42,
        macroblock_shards: int | None = None,
        shuffle_buffer_samples: int | None = None,
        read_ahead: bool = True,
        read_ahead_chunk_mib: int = 32,
        drop_consumed_cache: bool = False,
        cache_release_lag_groups: int = 2,
        staging_capacity_gib: int = 384,
        staging_copy_command: str | Path | None = None,
        staging_io_depth: int = 32,
        min_unique_tasks_per_batch: int = 0,
        min_unique_task_fraction: float = 0.0,
        strict_task_diversity: bool = False,
        shard_selection_candidates: int = 256,
        optimizer_batch_size: int | None = None,
        min_unique_tasks_per_optimizer_batch: int = 0,
        temporal_exclusion_frames: int = 0,
        strict_temporal_diversity: bool = False,
    ):
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        samples_per_shard = max(1, int(dataset.manifest.get("records_per_shard", 1024)))
        target_buffer = int(shuffle_buffer_samples or max(16_384, 256 * self.batch_size))
        self.macroblock_shards = max(
            1, int(macroblock_shards or math.ceil(target_buffer / samples_per_shard))
        )
        self._indices_by_shard: dict[int, list[int]] = defaultdict(list)
        records = dataset.records
        if hasattr(records, "column"):
            shard_column = records.column("shard_id")
            task_column = records.column("task_id")
        else:
            # Stage-2 visual-only caches expose their validated parquet index as
            # a list of row mappings; the sampler accepts both representations.
            shard_column = (record["shard_id"] for record in records)
            task_column = (record["task_id"] for record in records)
        self._task_ids = tuple(str(value) for value in task_column)
        self._tasks_by_shard: dict[int, set[str]] = defaultdict(set)
        self._shard_ids: list[int] = []
        for index, shard_id in enumerate(shard_column):
            shard_id = int(shard_id)
            self._shard_ids.append(shard_id)
            self._indices_by_shard[shard_id].append(index)
            self._tasks_by_shard[shard_id].add(self._task_ids[index])
        self._task_count = len(set(self._task_ids))
        requested_minimum = max(
            int(min_unique_tasks_per_batch),
            int(math.ceil(float(min_unique_task_fraction) * self.batch_size)),
        )
        self.min_unique_tasks_per_batch = max(0, requested_minimum)
        self.strict_task_diversity = bool(strict_task_diversity)
        self.shard_selection_candidates = max(1, int(shard_selection_candidates))
        self.optimizer_batch_size = int(optimizer_batch_size or self.batch_size)
        if self.optimizer_batch_size < self.batch_size or self.optimizer_batch_size % self.batch_size:
            raise ValueError("optimizer_batch_size must be a positive multiple of loader batch_size")
        self.min_unique_tasks_per_optimizer_batch = max(
            0, int(min_unique_tasks_per_optimizer_batch)
        )
        self.temporal_exclusion_frames = max(0, int(temporal_exclusion_frames))
        self.strict_temporal_diversity = bool(strict_temporal_diversity)
        if self.strict_temporal_diversity and self.temporal_exclusion_frames <= 0:
            raise ValueError(
                "strict_temporal_diversity requires temporal_exclusion_frames > 0"
            )
        if self.strict_temporal_diversity and not self.drop_last:
            raise ValueError(
                "strict_temporal_diversity requires drop_last=True so every emitted "
                "optimizer pool is complete"
            )
        if hasattr(records, "column"):
            self._dataset_names = records.column("dataset_name")
            self._episode_indices = records.column("episode_index")
            self._window_starts = records.column("window_start")
            self._equivalence_ids = records.column("equivalence_id")
        else:
            self._dataset_names = tuple(record["dataset_name"] for record in records)
            self._episode_indices = tuple(record["episode_index"] for record in records)
            self._window_starts = tuple(record["window_start"] for record in records)
            self._equivalence_ids = tuple(record.get("equivalence_id") for record in records)
        # Construct the background reader lazily from __iter__. DataLoader fork
        # workers are launched before the generator body runs, avoiding a fork
        # from a parent that already owns a live Python thread.
        self._read_ahead_enabled = bool(read_ahead)
        self._readahead_config = (
            {
                "chunk_bytes": max(1, int(read_ahead_chunk_mib)) << 20,
                "staging_dir": dataset.staging_dir,
                "staging_capacity_bytes": max(1, int(staging_capacity_gib)) << 30,
                "staging_copy_command": staging_copy_command,
                "staging_io_depth": staging_io_depth,
                "staging_path_resolver": getattr(dataset, "staged_path_for_source", None),
            }
            if read_ahead or drop_consumed_cache else None
        )
        self._readahead: ShardReadAhead | None = None
        self.drop_consumed_cache = bool(drop_consumed_cache)
        self.cache_release_lag_groups = max(2, int(cache_release_lag_groups))
        self._retained_cache_paths: tuple[Path, ...] = ()
        self.batches_consumed = 0
        self.degraded_batches = 0
        self.total_batches = 0
        self.unique_tasks_sum = 0
        self.temporal_conflict_rejections = 0
        self.prefetch_underruns = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.batches_consumed = 0

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "batches_consumed": self.batches_consumed}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.epoch = int(state.get("epoch", 0))
        self.batches_consumed = int(state.get("batches_consumed", 0))

    def mark_consumed(self, count: int = 1) -> None:
        self.batches_consumed += int(count)

    def _make_task_diverse_batches(self, indices: Sequence[int], rng: random.Random) -> list[list[int]]:
        queues: dict[str, deque[int]] = {}
        for index in indices:
            task = self._task_ids[int(index)]
            queues.setdefault(task, deque()).append(int(index))
        for items in queues.values():
            shuffled = list(items)
            rng.shuffle(shuffled)
            items.clear()
            items.extend(shuffled)

        batches: list[list[int]] = []
        while queues:
            tasks = list(queues)
            rng.shuffle(tasks)
            tasks.sort(key=lambda task: len(queues[task]), reverse=True)
            batch: list[int] = []
            used_equivalence: set[str] = set()
            used_episode: set[tuple[str, int]] = set()
            while len(batch) < self.optimizer_batch_size and queues:
                available = [task for task in tasks if task in queues]
                if not available:
                    tasks = list(queues)
                    rng.shuffle(tasks)
                    tasks.sort(key=lambda task: len(queues[task]), reverse=True)
                    available = tasks
                task = available[0]
                candidates = queues[task]
                chosen_pos = 0
                for pos, candidate in enumerate(list(candidates)[:16]):
                    record = self.dataset.records[candidate]
                    equivalence = record.get("equivalence_id")
                    episode = (str(record["dataset_name"]), int(record["episode_index"]))
                    if (equivalence is None or pd.isna(equivalence) or str(equivalence) not in used_equivalence) and episode not in used_episode:
                        chosen_pos = pos
                        break
                candidates.rotate(-chosen_pos)
                index = candidates.popleft()
                candidates.rotate(chosen_pos)
                record = self.dataset.records[index]
                equivalence = record.get("equivalence_id")
                if equivalence is not None and not pd.isna(equivalence):
                    used_equivalence.add(str(equivalence))
                used_episode.add((str(record["dataset_name"]), int(record["episode_index"])))
                batch.append(index)
                tasks.remove(task)
                if not candidates:
                    del queues[task]
            if batch:
                optimizer_unique_tasks = len({self._task_ids[index] for index in batch})
                if (
                    len(batch) == self.optimizer_batch_size
                    and optimizer_unique_tasks < self.min_unique_tasks_per_optimizer_batch
                    and self.strict_task_diversity
                ):
                    raise RuntimeError(
                        "V3 SigLIP optimizer-batch task-diversity contract violated: "
                        f"unique_tasks={optimizer_unique_tasks} "
                        f"required={self.min_unique_tasks_per_optimizer_batch} "
                        f"optimizer_batch_size={self.optimizer_batch_size}"
                    )
                # The selection order cycles through tasks before reusing one.
                # Preserve that order across loader chunks so the chunks merged
                # into one SigLIP pool do not repeatedly contain the same top
                # tasks.  Shuffle only inside each I/O-sized loader chunk.
                for start in range(0, len(batch), self.batch_size):
                    chunk = batch[start : start + self.batch_size]
                    rng.shuffle(chunk)
                    batches.append(chunk)
        return batches

    def _trajectory_key(self, index: int) -> tuple[str, str, int]:
        index = int(index)
        return (
            str(self._dataset_names[index]),
            self._task_ids[index],
            int(self._episode_indices[index]),
        )

    def _compatible_temporal_candidate(
        self,
        index: int,
        selected_starts: Mapping[tuple[str, str, int], list[int]],
    ) -> bool:
        key = self._trajectory_key(index)
        starts = selected_starts.get(key)
        if not starts:
            return True
        start = int(self._window_starts[int(index)])
        position = bisect.bisect_left(starts, start)
        if position > 0 and start - starts[position - 1] <= self.temporal_exclusion_frames:
            return False
        if position < len(starts) and starts[position] - start <= self.temporal_exclusion_frames:
            return False
        return True

    def _pop_temporally_compatible(
        self,
        candidates: deque[int],
        selected_starts: Mapping[tuple[str, str, int], list[int]],
        used_trajectories: set[tuple[str, str, int]],
        used_equivalence: set[str],
    ) -> int | None:
        """Pop one compatible row, preferring a new trajectory/equivalence group."""
        fallback_position: int | None = None
        for position, candidate in enumerate(candidates):
            candidate = int(candidate)
            if not self._compatible_temporal_candidate(candidate, selected_starts):
                self.temporal_conflict_rejections += 1
                continue
            if fallback_position is None:
                fallback_position = position
            trajectory = self._trajectory_key(candidate)
            equivalence = self._equivalence_ids[candidate]
            unseen_equivalence = (
                equivalence is None
                or pd.isna(equivalence)
                or str(equivalence) not in used_equivalence
            )
            if trajectory not in used_trajectories and unseen_equivalence:
                fallback_position = position
                break
            # Match the previous bounded preference search without making the
            # hard temporal constraint probabilistic. If the first candidates
            # are all from an already-used trajectory, any compatible fallback
            # is still valid and prevents an O(n^2) scan of a dominant task.
            if position >= 15 and fallback_position is not None:
                break
        if fallback_position is None:
            return None
        candidates.rotate(-fallback_position)
        chosen = int(candidates.popleft())
        candidates.rotate(fallback_position)
        return chosen

    def _validate_temporal_optimizer_batch(self, batch: Sequence[int]) -> None:
        if len(batch) != self.optimizer_batch_size:
            raise RuntimeError(
                "V3 temporal-diversity optimizer pool must be complete: "
                f"samples={len(batch)} required={self.optimizer_batch_size}"
            )
        if len(set(int(index) for index in batch)) != len(batch):
            raise RuntimeError("V3 temporal-diversity optimizer pool contains duplicate rows")
        starts_by_trajectory: dict[tuple[str, str, int], list[int]] = defaultdict(list)
        for index in batch:
            starts_by_trajectory[self._trajectory_key(int(index))].append(
                int(self._window_starts[int(index)])
            )
        for trajectory, starts in starts_by_trajectory.items():
            starts.sort()
            for left, right in zip(starts, starts[1:]):
                if right - left <= self.temporal_exclusion_frames:
                    raise RuntimeError(
                        "V3 SigLIP temporal-diversity contract violated: "
                        f"trajectory={trajectory!r} starts=({left},{right}) "
                        f"required_delta_frames>{self.temporal_exclusion_frames}"
                    )

    def _make_temporally_diverse_batches(
        self,
        indices: Sequence[int],
        rng: random.Random,
    ) -> tuple[list[list[int]], list[int]]:
        """Build complete optimizer pools and return every unused row as carry.

        Rows are consumed without replacement. A partially constructed pool is
        returned to the caller in full so it can be combined with the next
        macroblock instead of weakening the temporal contract at an I/O edge.
        """
        queues: dict[str, deque[int]] = {}
        for index in indices:
            queues.setdefault(self._task_ids[int(index)], deque()).append(int(index))
        for items in queues.values():
            shuffled = list(items)
            rng.shuffle(shuffled)
            items.clear()
            items.extend(shuffled)

        batches: list[list[int]] = []
        while sum(len(items) for items in queues.values()) >= self.optimizer_batch_size:
            optimizer_batch: list[int] = []
            selected_starts: dict[tuple[str, str, int], list[int]] = defaultdict(list)
            used_trajectories: set[tuple[str, str, int]] = set()
            used_equivalence: set[str] = set()
            blocked_tasks: set[str] = set()
            task_round: deque[str] = deque()
            while len(optimizer_batch) < self.optimizer_batch_size and queues:
                if not task_round:
                    tasks = [task for task in queues if task not in blocked_tasks]
                    if not tasks:
                        break
                    rng.shuffle(tasks)
                    tasks.sort(key=lambda task: len(queues[task]), reverse=True)
                    task_round.extend(tasks)
                task = task_round.popleft()
                candidates = queues.get(task)
                if not candidates:
                    continue
                chosen = self._pop_temporally_compatible(
                    candidates,
                    selected_starts,
                    used_trajectories,
                    used_equivalence,
                )
                if chosen is None:
                    blocked_tasks.add(task)
                    continue
                trajectory = self._trajectory_key(chosen)
                start = int(self._window_starts[chosen])
                bisect.insort(selected_starts[trajectory], start)
                used_trajectories.add(trajectory)
                equivalence = self._equivalence_ids[chosen]
                if equivalence is not None and not pd.isna(equivalence):
                    used_equivalence.add(str(equivalence))
                optimizer_batch.append(chosen)
                if not candidates:
                    del queues[task]

            if len(optimizer_batch) != self.optimizer_batch_size:
                carry = list(optimizer_batch)
                for candidates in queues.values():
                    carry.extend(candidates)
                if len(carry) != sum(len(items) for items in queues.values()) + len(optimizer_batch):
                    raise RuntimeError("V3 temporal-diversity carry accounting mismatch")
                return batches, carry

            self._validate_temporal_optimizer_batch(optimizer_batch)
            optimizer_unique_tasks = len({self._task_ids[index] for index in optimizer_batch})
            if (
                optimizer_unique_tasks < self.min_unique_tasks_per_optimizer_batch
                and self.strict_task_diversity
            ):
                raise RuntimeError(
                    "V3 SigLIP optimizer-batch task-diversity contract violated: "
                    f"unique_tasks={optimizer_unique_tasks} "
                    f"required={self.min_unique_tasks_per_optimizer_batch} "
                    f"optimizer_batch_size={self.optimizer_batch_size}"
                )
            for start in range(0, len(optimizer_batch), self.batch_size):
                chunk = optimizer_batch[start : start + self.batch_size]
                rng.shuffle(chunk)
                batches.append(chunk)

        carry = [index for candidates in queues.values() for index in candidates]
        return batches, carry

    def _make_temporally_diverse_batches_with_retries(
        self,
        indices: Sequence[int],
        rng: random.Random,
        *,
        group_index: int,
        max_attempts: int = 16,
    ) -> tuple[list[list[int]], list[int]]:
        """Retry a greedy temporal schedule before declaring a full pool impossible.

        The constraint itself remains strict. Retries only change queue order, which
        prevents a valid final optimizer pool from being stranded by an unlucky
        greedy ordering on small datasets that are cycled many times.
        """
        best_batches, best_carry = self._make_temporally_diverse_batches(indices, rng)
        if len(best_carry) < self.optimizer_batch_size:
            return best_batches, best_carry
        for attempt in range(1, max(1, int(max_attempts))):
            retry_seed = (
                (self.seed + self.epoch + 1) * 1_000_003
                + (int(group_index) + 1) * 9_973
                + attempt * 104_729
            )
            retry_rng = random.Random(retry_seed)
            candidate_batches, candidate_carry = self._make_temporally_diverse_batches(
                indices, retry_rng
            )
            if len(candidate_carry) < len(best_carry):
                best_batches, best_carry = candidate_batches, candidate_carry
            if len(best_carry) < self.optimizer_batch_size:
                break
        return best_batches, best_carry

    def _make_diverse_shard_groups(self, rng: random.Random) -> list[list[int]]:
        """Choose non-local shards greedily so every staged macroblock spans tasks.

        Each selected shard is still copied sequentially as a large file.  Only
        the order of those large copies changes, avoiding per-sample HDD seeks.
        """
        remaining = list(self._indices_by_shard)
        if self.shuffle:
            rng.shuffle(remaining)
        groups: list[list[int]] = []
        while remaining:
            group = [remaining.pop()]
            covered = set(self._tasks_by_shard[group[0]])
            while remaining and len(group) < self.macroblock_shards:
                width = min(len(remaining), self.shard_selection_candidates)
                start = len(remaining) - width
                best_position = max(
                    range(start, len(remaining)),
                    key=lambda position: len(self._tasks_by_shard[remaining[position]] - covered),
                )
                shard_id = remaining.pop(best_position)
                group.append(shard_id)
                covered.update(self._tasks_by_shard[shard_id])
            groups.append(group)
        # A short tail macroblock is the most likely place to violate the
        # SigLIP negative-pool contract.  Merge it with the preceding block;
        # this affects at most one block and keeps every read shard-sized.
        if len(groups) > 1 and len(groups[-1]) < self.macroblock_shards:
            groups[-2].extend(groups.pop())
        return groups

    def __iter__(self) -> Iterator[list[int]]:
        if self._readahead is None and self._readahead_config is not None:
            self._readahead = ShardReadAhead(**self._readahead_config)
        if self.drop_consumed_cache and self._readahead is not None and self._retained_cache_paths:
            # The previous iterator has been fully consumed before DataLoader
            # asks for another epoch, so its protected tail is now safe to
            # release.  Keeping the tail until here avoids racing queued
            # worker batches at the previous epoch boundary.
            self._readahead.drop(self._retained_cache_paths)
            self._retained_cache_paths = ()
        rng = random.Random(self.seed + self.epoch)
        groups = self._make_diverse_shard_groups(rng)
        events: dict[int, threading.Event] = {}
        replaying_consumed_batches = self._readahead is not None and self.batches_consumed > 0
        if (
            self._read_ahead_enabled
            and self._readahead is not None
            and groups
            and not replaying_consumed_batches
        ):
            events[0] = self._readahead.submit([
                path for shard in groups[0] for path in self.dataset.source_shard_paths(shard)
            ])
        carry: list[int] = []
        generated_batches = 0
        for group_index, shard_group in enumerate(groups):
            if (
                self._read_ahead_enabled
                and self._readahead is not None
                and not replaying_consumed_batches
            ):
                if group_index > 0 and not events[group_index].is_set():
                    self.prefetch_underruns += 1
                self._readahead.wait(events[group_index])
                if group_index + 1 < len(groups):
                    events[group_index + 1] = self._readahead.submit(
                        [
                            path
                            for shard in groups[group_index + 1]
                            for path in self.dataset.source_shard_paths(shard)
                        ]
                    )
            release_index = group_index - self.cache_release_lag_groups
            if (
                self.drop_consumed_cache
                and self._readahead is not None
                and release_index >= 0
            ):
                self._readahead.drop([
                    path
                    for shard in groups[release_index]
                    for path in self.dataset.source_shard_paths(shard)
                ])
            indices = carry
            for shard_id in shard_group:
                indices.extend(self._indices_by_shard[shard_id])
            if self.strict_temporal_diversity:
                group_batches, carry = self._make_temporally_diverse_batches_with_retries(
                    indices,
                    rng,
                    group_index=group_index,
                )
            else:
                group_batches = self._make_task_diverse_batches(indices, rng)
                carry = group_batches.pop() if group_batches and len(group_batches[-1]) < self.batch_size else []
            if replaying_consumed_batches:
                group_end = generated_batches + len(group_batches)
                if group_end <= self.batches_consumed:
                    # Scheduling consumed groups is necessary to reproduce RNG and
                    # carry state, but their tensors will never be read again.
                    generated_batches = group_end
                    continue

                # This is the first group containing an unconsumed batch. Stage
                # the current group plus any earlier carry shards that are still
                # referenced by its output, then return to normal read-ahead.
                required_shards = set(shard_group)
                for batch in group_batches[self.batches_consumed - generated_batches :]:
                    required_shards.update(self._shard_ids[int(index)] for index in batch)
                required_shards.update(self._shard_ids[int(index)] for index in carry)
                current_event = self._readahead.submit([
                    path
                    for shard in sorted(required_shards)
                    for path in self.dataset.source_shard_paths(shard)
                ])
                self._readahead.wait(current_event)
                if group_index + 1 < len(groups):
                    events[group_index + 1] = self._readahead.submit(
                        [
                            path
                            for shard in groups[group_index + 1]
                            for path in self.dataset.source_shard_paths(shard)
                        ]
                    )
                replaying_consumed_batches = False
            for batch in group_batches:
                generated_batches += 1
                if generated_batches <= self.batches_consumed:
                    continue
                unique_tasks = len({self._task_ids[index] for index in batch})
                self.total_batches += 1
                self.unique_tasks_sum += unique_tasks
                if unique_tasks < self.min_unique_tasks_per_batch:
                    self.degraded_batches += 1
                    if self.strict_task_diversity:
                        raise RuntimeError(
                            "V3 SigLIP task-diversity contract violated: "
                            f"batch_unique_tasks={unique_tasks} "
                            f"required={self.min_unique_tasks_per_batch} "
                            f"macroblock_shards={len(shard_group)}"
                        )
                yield batch
        if self.drop_consumed_cache and groups:
            retained_groups = groups[-self.cache_release_lag_groups :]
            self._retained_cache_paths = tuple(
                path
                for group in retained_groups
                for shard in group
                for path in self.dataset.source_shard_paths(shard)
            )
        if carry and self.strict_temporal_diversity and len(carry) >= self.optimizer_batch_size:
            raise RuntimeError(
                "V3 SigLIP temporal-diversity contract cannot schedule final carry: "
                f"remaining_samples={len(carry)} optimizer_batch_size={self.optimizer_batch_size} "
                f"exclusion_frames={self.temporal_exclusion_frames}"
            )
        if carry and not self.drop_last:
            generated_batches += 1
            if generated_batches > self.batches_consumed:
                yield carry

    def __len__(self) -> int:
        size = len(self.dataset)
        if self.strict_temporal_diversity and self.drop_last:
            optimizer_batches = size // self.optimizer_batch_size
            return optimizer_batches * (self.optimizer_batch_size // self.batch_size)
        return size // self.batch_size if self.drop_last else math.ceil(size / self.batch_size)

    def io_metrics(self) -> dict[str, float]:
        return {
            "unique_tasks_per_batch": self.unique_tasks_sum / max(1, self.total_batches),
            "minimum_unique_tasks_per_batch": float(self.min_unique_tasks_per_batch),
            "task_diversity_degraded_batches": float(self.degraded_batches),
            "temporal_exclusion_frames": float(self.temporal_exclusion_frames),
            "temporal_conflict_rejections": float(self.temporal_conflict_rejections),
            "readahead_bytes": float(self._readahead.bytes_read if self._readahead else 0),
            "readahead_requests": float(self._readahead.requests_completed if self._readahead else 0),
            "prefetch_underruns": float(self.prefetch_underruns),
            "cache_drop_requests": float(
                self._readahead.cache_drop_requests if self._readahead else 0
            ),
            "cache_drop_bytes": float(
                self._readahead.cache_drop_bytes if self._readahead else 0
            ),
            "staging_copy_seconds": float(self._readahead.staging_copy_seconds if self._readahead else 0),
            "staging_copy_files": float(self._readahead.staging_copy_files if self._readahead else 0),
        }


def validate_shard_tensors(tensors: Mapping[str, torch.Tensor]) -> int:
    return _validate_shard_tensor_layout(tensors, REQUIRED_TENSORS)


def validate_int8_shard_tensors(tensors: Mapping[str, torch.Tensor]) -> int:
    """Validate per-token symmetric INT8 V-JEPA shards."""
    return _validate_shard_tensor_layout(tensors, INT8_REQUIRED_TENSORS)


def _validate_shard_tensor_layout(
    tensors: Mapping[str, torch.Tensor],
    required: Mapping[str, tuple[torch.dtype, tuple[int, ...]]],
) -> int:
    missing = sorted(set(required) - set(tensors))
    if missing:
        raise ValueError(f"V3 shard is missing tensors: {missing}")
    sample_count: int | None = None
    for name, (dtype, sample_shape) in required.items():
        tensor = tensors[name]
        if tensor.dtype != dtype or tuple(tensor.shape[1:]) != sample_shape:
            raise ValueError(
                f"V3 shard tensor {name} must be [N,{','.join(map(str, sample_shape))}] {dtype}, "
                f"got {tuple(tensor.shape)} {tensor.dtype}"
            )
        if sample_count is None:
            sample_count = int(tensor.shape[0])
        elif int(tensor.shape[0]) != sample_count:
            raise ValueError("V3 shard tensors have inconsistent sample counts")
    return int(sample_count or 0)


class V3ShardWriter:
    """Resumable writer for fixed-shape, self-contained V3 records."""

    def __init__(
        self,
        root: str | Path,
        *,
        records_per_shard: int = 1024,
        cache_identity: str,
        action_normalizer: Mapping[str, Any] | None = None,
        resume: bool = False,
    ):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.records_per_shard = max(1, int(records_per_shard))
        self.cache_identity = str(cache_identity)
        self.action_normalizer = dict(action_normalizer or {})
        self._samples: list[dict[str, Any]] = []
        self.shards: list[dict[str, Any]] = []
        self.sample_count = 0
        existing_manifest = self.root / "manifest.json"
        if resume and existing_manifest.is_file():
            manifest = json.loads(existing_manifest.read_text(encoding="utf-8"))
            if str(manifest.get("cache_identity")) != self.cache_identity:
                raise ValueError(
                    f"Cannot resume V3 shards with a different cache identity: "
                    f"{manifest.get('cache_identity')} != {self.cache_identity}"
                )
            if int(manifest.get("records_per_shard", -1)) != self.records_per_shard:
                raise ValueError(
                    f"Cannot resume V3 shards with records_per_shard={self.records_per_shard}; "
                    f"existing={manifest.get('records_per_shard')}"
                )
        sidecars = sorted(self.root.glob("shard-*.index.parquet")) if resume else []
        for expected_shard_id, sidecar in enumerate(sidecars):
            shard_id = int(sidecar.name.split("-")[1].split(".")[0])
            if shard_id != expected_shard_id:
                raise ValueError(f"V3 resume requires contiguous shard IDs; found {shard_id} after {expected_shard_id - 1}")
            shard_path = self.root / f"shard-{shard_id:06d}.safetensors"
            if not shard_path.is_file():
                raise FileNotFoundError(f"Resume sidecar has no tensor shard: {sidecar}")
            sidecar_frame = pd.read_parquet(sidecar, columns=["sample_id", "cache_identity"])
            identities = set(sidecar_frame["cache_identity"].astype(str).unique())
            if identities != {self.cache_identity}:
                raise ValueError(f"V3 resume sidecar identity mismatch in {sidecar}: {sorted(identities)}")
            rows = len(sidecar_frame)
            checksum_path = self.root / f"shard-{shard_id:06d}.sha256"
            checksum = (
                checksum_path.read_text(encoding="ascii").strip()
                if checksum_path.is_file()
                else sha256_file(shard_path)
            )
            self.shards.append({
                "shard_id": shard_id,
                "path": shard_path.name,
                "sample_count": rows,
                "sha256": checksum,
                "size_bytes": shard_path.stat().st_size,
            })
            self.sample_count += rows
        if not resume and any(self.root.glob("shard-*.safetensors")):
            raise FileExistsError(f"Shard output is not empty: {self.root}; use resume=True")

    @property
    def resume_sample_count(self) -> int:
        return self.sample_count

    def add(self, sample: Mapping[str, Any]) -> None:
        visual = torch.as_tensor(sample["demo_vision_features"]).detach().cpu().contiguous()
        action = torch.as_tensor(sample["demo_action"]).detach().cpu().float().contiguous()
        valid = torch.as_tensor(sample["valid_mask"]).detach().cpu().float().contiguous()
        vision_mask = torch.as_tensor(sample.get("vision_attention_mask", [True, True])).detach().cpu().bool().contiguous()
        camera_valid = torch.as_tensor(sample.get("camera_valid_mask", [True])).detach().cpu().bool().contiguous()
        tensors = {
            "visual_features": visual.unsqueeze(0),
            "action": action.unsqueeze(0),
            "valid_mask": valid.unsqueeze(0),
            "vision_mask": vision_mask.unsqueeze(0),
            "camera_valid": camera_valid.unsqueeze(0),
        }
        validate_shard_tensors(tensors)
        self._samples.append({"tensors": tensors, "metadata": dict(sample)})
        if len(self._samples) >= self.records_per_shard:
            self.flush()

    def flush(self) -> None:
        if not self._samples:
            return
        shard_id = len(self.shards)
        tensors = {
            name: torch.cat([sample["tensors"][name] for sample in self._samples], dim=0).contiguous()
            for name in REQUIRED_TENSORS
        }
        count = validate_shard_tensors(tensors)
        shard_name = f"shard-{shard_id:06d}.safetensors"
        shard_path = self.root / shard_name
        temporary = self.root / f".{shard_name}.tmp"
        save_file(
            tensors,
            temporary,
            metadata={
                "schema_version": str(V3_SHARD_SCHEMA_VERSION),
                "cache_identity": self.cache_identity,
            },
        )
        os.replace(temporary, shard_path)
        rows = []
        for row_id, sample in enumerate(self._samples):
            metadata = sample["metadata"]
            rows.append({
                "sample_id": self.sample_count + row_id,
                "source_index": int(metadata.get("source_index", -1)),
                "dataset_name": str(metadata.get("dataset_name", "")),
                "task_id": str(metadata.get("task_id", "")),
                "equivalence_id": metadata.get("equivalence_id"),
                "episode_index": int(metadata.get("episode_index", -1)),
                "window_start": int(metadata.get("window_start", 0)),
                "window_end": int(metadata.get("window_end", 30)),
                "shard_id": shard_id,
                "row_id": row_id,
                "cache_identity": self.cache_identity,
            })
        sidecar = self.root / f"shard-{shard_id:06d}.index.parquet"
        sidecar_tmp = self.root / f".{sidecar.name}.tmp"
        pd.DataFrame(rows, columns=INDEX_COLUMNS).to_parquet(sidecar_tmp, index=False)
        os.replace(sidecar_tmp, sidecar)
        checksum = sha256_file(shard_path)
        checksum_tmp = self.root / f".shard-{shard_id:06d}.sha256.tmp"
        checksum_tmp.write_text(checksum + "\n", encoding="ascii")
        os.replace(checksum_tmp, self.root / f"shard-{shard_id:06d}.sha256")
        self.shards.append({
            "shard_id": shard_id,
            "path": shard_name,
            "sample_count": count,
            "sha256": checksum,
            "size_bytes": shard_path.stat().st_size,
        })
        self.sample_count += count
        self._samples.clear()

    def finalize(self) -> dict[str, Any]:
        self.flush()
        sidecars = sorted(self.root.glob("shard-*.index.parquet"))
        if not sidecars:
            raise ValueError("Cannot finalize an empty V3 shard dataset")
        index = pd.concat((pd.read_parquet(path) for path in sidecars), ignore_index=True)
        index_tmp = self.root / ".index.parquet.tmp"
        index.to_parquet(index_tmp, index=False)
        os.replace(index_tmp, self.root / "index.parquet")
        manifest = {
            "schema_version": V3_SHARD_SCHEMA_VERSION,
            "cache_identity": self.cache_identity,
            "sample_count": self.sample_count,
            "records_per_shard": self.records_per_shard,
            "visual_dtype": "float16",
            "visual_shape": list(V3_VISUAL_SHAPE),
            "action_shape": list(V3_ACTION_SHAPE),
            "action_normalizer": self.action_normalizer,
            "shards": self.shards,
        }
        manifest_tmp = self.root / ".manifest.json.tmp"
        manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(manifest_tmp, self.root / "manifest.json")
        return manifest


def verify_v3_shard_dataset(root: str | Path, *, verify_checksums: bool = True) -> dict[str, Any]:
    root = Path(root).expanduser().resolve()
    dataset = V3ShardedRecordDataset(root)
    manifest = dataset.manifest
    index = pd.read_parquet(root / "index.parquet")
    total = 0
    for shard in manifest.get("shards", []):
        shard_id = int(shard["shard_id"])
        paths = dataset.source_shard_paths(shard_id)
        tensors: dict[str, torch.Tensor] = {}
        for component_index, path in enumerate(paths):
            if not path.is_file():
                raise FileNotFoundError(f"Missing V3 shard component: {path}")
            checksum_key = "sha256" if len(paths) == 1 else (
                "visual_sha256" if component_index == 0 else "action_sha256"
            )
            expected_checksum = shard.get(checksum_key)
            if verify_checksums and expected_checksum and sha256_file(path) != str(expected_checksum):
                raise ValueError(f"V3 shard checksum mismatch: {path}")
            component = load_file(path, device="cpu")
            duplicate = sorted(set(tensors).intersection(component))
            if duplicate:
                raise ValueError(f"V3 shard components duplicate tensors {duplicate}: {path}")
            tensors.update(component)
        if str(manifest.get("visual_dtype", "float16")) == "int8_per_token_symmetric":
            count = validate_int8_shard_tensors(tensors)
        else:
            count = validate_shard_tensors(tensors)
        physical_count = int(shard.get("visual_sample_count", shard["sample_count"]))
        if count != physical_count:
            raise ValueError(f"V3 shard sample count mismatch: {path}")
        logical_count = int(shard["sample_count"])
        shard_index_count = int((index["shard_id"] == shard_id).sum())
        if shard_index_count != logical_count:
            raise ValueError(
                f"V3 shard index count mismatch: shard={shard_id} "
                f"manifest={logical_count} index={shard_index_count}"
            )
        total += logical_count
    if total != len(index) or total != int(manifest.get("sample_count", -1)):
        raise ValueError(f"V3 shard aggregate count mismatch: shards={total} index={len(index)}")
    return {"sample_count": total, "shard_count": len(manifest.get("shards", []))}
