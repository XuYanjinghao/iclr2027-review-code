#!/usr/bin/env python
"""Extract EgoVerse V3 V-JEPA windows into resumable INT8 run caches.

The output deliberately does not choose the final training shard order.  It
stores extraction-order runs large enough for sequential HDD I/O, plus a
complete row index that a later external shuffle can use to build any desired
shard permutation.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import shutil
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from decord import VideoReader, cpu
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.temporal_sampling import build_temporal_sampling_plan  # noqa: E402
from dataset.vjepa_feature_cache import stable_json_hash, visual_encoder_metadata  # noqa: E402
from scripts.precompute_vjepa_features import _build_encoder  # noqa: E402
from train.common.config_loader import load_config  # noqa: E402


SCHEMA_VERSION = 1
QUANTIZATION = "per_token_symmetric_int8_fp16_scale_v1"
VISUAL_SHAPE = (1, 2, 576, 1024)
SCALE_SHAPE = (1, 2, 576, 1)
INDEX_COLUMNS = (
    "sample_id",
    "manifest_record_index",
    "task_id",
    "episode_index",
    "source_id",
    "video_file",
    "window_start",
    "window_end",
    "frame_0",
    "frame_1",
    "frame_2",
    "frame_3",
    "run_id",
    "row_id",
)


@dataclass(frozen=True)
class VideoRecord:
    manifest_record_index: int
    task_id: str
    episode_index: int
    source_id: str
    video_file: str
    video_path: Path
    num_frames: int
    fps: float


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(dict(value), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256(path: Path, *, chunk_bytes: int = 32 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": _sha256(path),
    }


def load_video_records(manifest: Path, dataset_root: Path) -> list[VideoRecord]:
    """Return the last successful manifest row for each output video."""
    latest: dict[str, tuple[int, dict[str, Any]]] = {}
    with manifest.open("r", encoding="utf-8") as stream:
        for record_index, line in enumerate(stream):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            # ``skipped`` means the converter found an already complete output
            # video and intentionally avoided rewriting it.  It is just as
            # cacheable as a freshly ``converted`` row.
            if item.get("status") not in {"converted", "skipped"} or not item.get("video_file"):
                continue
            latest[str(item["video_file"])] = (record_index, item)

    records: list[VideoRecord] = []
    for record_index, item in latest.values():
        video_file = str(item["video_file"])
        path = dataset_root / video_file
        if not path.is_file():
            continue
        records.append(
            VideoRecord(
                manifest_record_index=int(record_index),
                task_id=str(item["task_id"]),
                episode_index=int(item["episode_index"]),
                source_id=str(item.get("source_id", video_file)),
                video_file=video_file,
                video_path=path,
                num_frames=int(item["num_frames"]),
                fps=float(item.get("fps", 30.0)),
            )
        )
    records.sort(key=lambda item: (item.task_id, item.episode_index, item.source_id))
    return records


def window_starts(num_frames: int, *, window_frames: int, stride: int) -> range:
    if num_frames < window_frames:
        return range(0)
    return range(0, num_frames - window_frames + 1, stride)


def sampled_window_indices(
    start: int,
    *,
    window_frames: int,
    fps: float,
    temporal_sampling: Mapping[str, Any],
) -> np.ndarray:
    plan = build_temporal_sampling_plan(
        num_frames=window_frames,
        config=temporal_sampling,
        metadata_fps=fps,
    )
    indices = np.asarray(plan.video_indices, dtype=np.int64) + int(start)
    if tuple(indices.shape) != (4,):
        raise ValueError(f"V3 windows require exactly four sampled frames, got {indices}")
    return indices


class WindowCatalogDataset(Dataset):
    """O(log videos) mapping from one global window row to its source video."""

    def __init__(
        self,
        records: Sequence[VideoRecord],
        *,
        window_frames: int,
        stride: int,
    ) -> None:
        self.records = list(records)
        self.window_frames = int(window_frames)
        self.stride = int(stride)
        self.counts = [
            len(window_starts(item.num_frames, window_frames=self.window_frames, stride=self.stride))
            for item in self.records
        ]
        self.cumulative = np.cumsum(self.counts, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.cumulative[-1]) if len(self.cumulative) else 0

    def __getitem__(self, index: int) -> tuple[int, VideoRecord, int]:
        index = int(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        record_index = bisect.bisect_right(self.cumulative, index)
        previous = 0 if record_index == 0 else int(self.cumulative[record_index - 1])
        local_window = index - previous
        return record_index, self.records[record_index], local_window * self.stride


class RangeBatchSampler(Sampler[list[int]]):
    def __init__(self, start: int, stop: int, batch_size: int) -> None:
        self.start = int(start)
        self.stop = int(stop)
        self.batch_size = int(batch_size)

    def __iter__(self):
        for start in range(self.start, self.stop, self.batch_size):
            yield list(range(start, min(self.stop, start + self.batch_size)))

    def __len__(self) -> int:
        return max(0, math.ceil((self.stop - self.start) / self.batch_size))


def decode_window_batch(
    items: Sequence[tuple[int, VideoRecord, int]],
    *,
    window_frames: int,
    stride: int,
    temporal_sampling: Mapping[str, Any],
    decode_threads: int,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Decode a contiguous catalog chunk, opening each source video once."""
    frames_by_row: list[torch.Tensor] = []
    rows: list[dict[str, Any]] = []
    offset = 0
    while offset < len(items):
        record_index, record, _ = items[offset]
        stop = offset + 1
        while stop < len(items) and items[stop][1].video_path == record.video_path:
            stop += 1
        group = items[offset:stop]
        reader = VideoReader(str(record.video_path), ctx=cpu(0), num_threads=decode_threads)
        actual_frames = len(reader)
        if actual_frames < record.num_frames:
            raise ValueError(
                f"Video shorter than manifest: {record.video_path} "
                f"{actual_frames} < {record.num_frames}"
            )
        sampled = [
            sampled_window_indices(
                window_start,
                window_frames=window_frames,
                fps=record.fps,
                temporal_sampling=temporal_sampling,
            )
            for _, _, window_start in group
        ]
        flat_indices = np.concatenate(sampled).tolist()
        decoded = reader.get_batch(flat_indices).asnumpy()
        decoded = decoded.reshape(len(group), 4, *decoded.shape[1:])
        decoded_tensor = torch.from_numpy(decoded).permute(0, 1, 4, 2, 3).contiguous()
        frames_by_row.extend(decoded_tensor.unbind(0))
        for (_, _, window_start), indices in zip(group, sampled):
            next_window = window_start + stride
            if next_window + window_frames > record.num_frames:
                next_record_index = record_index + 1
                next_window = 0
            else:
                next_record_index = record_index
            rows.append(
                {
                    "manifest_record_index": record.manifest_record_index,
                    "task_id": record.task_id,
                    "episode_index": record.episode_index,
                    "source_id": record.source_id,
                    "video_file": record.video_file,
                    "window_start": int(window_start),
                    "window_end": int(window_start + window_frames),
                    "frame_0": int(indices[0]),
                    "frame_1": int(indices[1]),
                    "frame_2": int(indices[2]),
                    "frame_3": int(indices[3]),
                    "next_record_index": int(next_record_index),
                    "next_window_start": int(next_window),
                }
            )
        offset = stop
    return torch.stack(frames_by_row, dim=0), rows


def configure_decode_worker(_: int) -> None:
    torch.set_num_threads(1)


def quantize_per_token(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Match quantize_v3_sharded_records.py exactly at the FP16 boundary."""
    fp16 = features.to(torch.float16)
    values = fp16.float()
    scale = values.abs().amax(dim=-1, keepdim=True).div_(127.0).clamp_min_(1e-8)
    quantized = torch.round(values / scale).clamp_(-127, 127).to(torch.int8)
    return quantized, scale.to(torch.float16)


class RunWriter:
    def __init__(
        self,
        root: Path,
        *,
        records_per_run: int,
        contract: Mapping[str, Any],
        min_free_bytes: int,
        staging_root: Path | None = None,
        max_staged_runs: int = 256,
        max_in_memory_runs: int = 8,
    ) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.records_per_run = int(records_per_run)
        self.min_free_bytes = int(min_free_bytes)
        self.staging_root = staging_root
        self.max_staged_runs = max(1, int(max_staged_runs))
        self.max_in_memory_runs = max(1, int(max_in_memory_runs))
        self.contract = dict(contract)
        self._q: list[torch.Tensor] = []
        self._scale: list[torch.Tensor] = []
        self._rows: list[dict[str, Any]] = []
        self._count = 0
        self.next_run_id, self.sample_count, self.resume_cursor = self._load_commits()
        self._publisher: ThreadPoolExecutor | None = None
        self._publish_futures: list[Future] = []
        self._stager: ThreadPoolExecutor | None = None
        self._stage_futures: list[Future] = []
        if self.staging_root is not None:
            self.staging_root.mkdir(parents=True, exist_ok=True)
            staging_contract = self.staging_root / "contract.json"
            if staging_contract.is_file():
                if json.loads(staging_contract.read_text(encoding="utf-8")) != self.contract:
                    raise ValueError("NVMe staging contract differs from the output contract")
            else:
                _atomic_json(staging_contract, self.contract)
            self._publisher = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vjepa-run-publisher")
            self._adopt_staged_runs()
            self._stager = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vjepa-run-stager")

    def _load_commits(self) -> tuple[int, int, tuple[int, int]]:
        contract_path = self.root / "contract.json"
        if contract_path.is_file():
            existing = json.loads(contract_path.read_text(encoding="utf-8"))
            if existing != self.contract:
                raise ValueError("INT8 run cache contract differs from the existing output")
        else:
            if any(self.root.iterdir()):
                raise FileExistsError(f"Output is non-empty without contract.json: {self.root}")
            _atomic_json(contract_path, self.contract)

        commits = sorted((self.root / "commits").glob("run-*.json")) if (self.root / "commits").is_dir() else []
        expected_run = 0
        sample_count = 0
        cursor = (0, 0)
        for path in commits:
            item = json.loads(path.read_text(encoding="utf-8"))
            if int(item["run_id"]) != expected_run:
                raise ValueError(f"Non-contiguous run commits at {path}")
            data_path = self.root / str(item["data_path"])
            index_path = self.root / str(item["index_path"])
            if not data_path.is_file() or not index_path.is_file():
                raise FileNotFoundError(f"Committed run is incomplete: {path}")
            sample_count += int(item["sample_count"])
            cursor = (int(item["next_record_index"]), int(item["next_window_start"]))
            expected_run += 1
        return expected_run, sample_count, cursor

    def _adopt_staged_runs(self) -> None:
        assert self.staging_root is not None
        ready_root = self.staging_root / "ready"
        if not ready_root.is_dir():
            return
        for ready_path in sorted(ready_root.glob("run-*.json")):
            item = json.loads(ready_path.read_text(encoding="utf-8"))
            run_id = int(item["run_id"])
            if run_id < self.next_run_id:
                continue
            if run_id != self.next_run_id:
                raise ValueError(f"Non-contiguous staged run at {ready_path}")
            data_path = self.staging_root / str(item["staged_data_path"])
            index_path = self.staging_root / str(item["staged_index_path"])
            if not data_path.is_file() or not index_path.is_file():
                raise FileNotFoundError(f"Staged run is incomplete: {ready_path}")
            self.sample_count += int(item["sample_count"])
            self.resume_cursor = (
                int(item["next_record_index"]),
                int(item["next_window_start"]),
            )
            self.next_run_id += 1
            self._enqueue_publish(item, ready_path)

    def _copy_atomic(self, source: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
        with source.open("rb") as src, temporary.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=32 << 20)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temporary, destination)

    def _publish_staged(self, item: Mapping[str, Any], ready_path: Path) -> None:
        assert self.staging_root is not None
        if shutil.disk_usage(self.root).free < self.min_free_bytes:
            raise OSError("Output free space fell below the safety floor")
        data_path = self.root / str(item["data_path"])
        index_path = self.root / str(item["index_path"])
        commit_path = self.root / "commits" / f"run-{int(item['run_id']):06d}.json"
        if not commit_path.is_file():
            self._copy_atomic(
                self.staging_root / str(item["staged_data_path"]),
                data_path,
            )
            self._copy_atomic(
                self.staging_root / str(item["staged_index_path"]),
                index_path,
            )
            published = {
                key: value
                for key, value in item.items()
                if key not in {"staged_data_path", "staged_index_path"}
            }
            published["size_bytes"] = data_path.stat().st_size
            _atomic_json(commit_path, published)
        ready_path.unlink(missing_ok=True)
        (self.staging_root / str(item["staged_data_path"])).unlink(missing_ok=True)
        (self.staging_root / str(item["staged_index_path"])).unlink(missing_ok=True)

    def _enqueue_publish(self, item: Mapping[str, Any], ready_path: Path) -> None:
        assert self._publisher is not None
        self._publish_futures.append(self._publisher.submit(self._publish_staged, dict(item), ready_path))
        while len(self._publish_futures) >= self.max_staged_runs:
            self._publish_futures.pop(0).result()

    def _check_publisher(self) -> None:
        while self._publish_futures and self._publish_futures[0].done():
            self._publish_futures.pop(0).result()

    def _stage_run(
        self,
        q: torch.Tensor,
        scale: torch.Tensor,
        rows: Sequence[Mapping[str, Any]],
        commit: Mapping[str, Any],
    ) -> tuple[dict[str, Any], Path]:
        assert self.staging_root is not None
        run_id = int(commit["run_id"])
        staged_data_rel = Path("runs") / f"run-{run_id:06d}.safetensors"
        staged_index_rel = Path("index") / f"run-{run_id:06d}.parquet"
        data_path = self.staging_root / staged_data_rel
        index_path = self.staging_root / staged_index_rel
        data_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        data_tmp = data_path.with_name(f".{data_path.name}.tmp-{os.getpid()}")
        index_tmp = index_path.with_name(f".{index_path.name}.tmp-{os.getpid()}")
        save_file(
            {
                "visual_features_q": q,
                "visual_features_scale": scale,
                "vision_mask": torch.ones((len(rows), 2), dtype=torch.bool),
                "camera_valid": torch.ones((len(rows), 1), dtype=torch.bool),
            },
            data_tmp,
            metadata={
                "schema_version": str(SCHEMA_VERSION),
                "quantization": QUANTIZATION,
                "cache_identity": str(self.contract["cache_identity"]),
            },
        )
        pd.DataFrame(rows, columns=INDEX_COLUMNS).to_parquet(index_tmp, index=False)
        os.replace(data_tmp, data_path)
        os.replace(index_tmp, index_path)
        staged_commit = dict(commit)
        staged_commit["staged_data_path"] = str(staged_data_rel)
        staged_commit["staged_index_path"] = str(staged_index_rel)
        staged_commit["size_bytes"] = data_path.stat().st_size
        ready_path = self.staging_root / "ready" / f"run-{run_id:06d}.json"
        _atomic_json(ready_path, staged_commit)
        return staged_commit, ready_path

    def _collect_one_stage(self) -> None:
        staged_commit, ready_path = self._stage_futures.pop(0).result()
        self._enqueue_publish(staged_commit, ready_path)

    def _check_stager(self) -> None:
        while self._stage_futures and self._stage_futures[0].done():
            self._collect_one_stage()

    @property
    def pending(self) -> int:
        return self._count

    def add_batch(
        self,
        q: torch.Tensor,
        scale: torch.Tensor,
        rows: Sequence[Mapping[str, Any]],
    ) -> None:
        if int(q.shape[0]) != len(rows) or int(scale.shape[0]) != len(rows):
            raise ValueError("Quantized tensor and metadata row counts differ")
        self._check_stager()
        self._check_publisher()
        offset = 0
        while offset < len(rows):
            take = min(self.records_per_run - self._count, len(rows) - offset)
            self._q.append(q[offset : offset + take].detach().cpu().contiguous())
            self._scale.append(scale[offset : offset + take].detach().cpu().contiguous())
            self._rows.extend(dict(row) for row in rows[offset : offset + take])
            self._count += take
            offset += take
            if self._count == self.records_per_run:
                self.flush()

    def flush(self) -> None:
        if not self._count:
            return
        write_root = self.staging_root or self.root
        free = shutil.disk_usage(write_root).free
        if free < self.min_free_bytes:
            raise OSError(
                f"Free space below safety floor: free={free} required={self.min_free_bytes}"
            )
        run_id = self.next_run_id
        data_rel = Path("runs") / f"run-{run_id:06d}.safetensors"
        index_rel = Path("index") / f"run-{run_id:06d}.parquet"
        q = torch.cat(self._q, dim=0)
        scale = torch.cat(self._scale, dim=0)
        if tuple(q.shape[1:]) != VISUAL_SHAPE or tuple(scale.shape[1:]) != SCALE_SHAPE:
            raise ValueError(f"Unexpected quantized V3 shapes: {q.shape}/{scale.shape}")
        rows = []
        for row_id, source in enumerate(self._rows):
            row = dict(source)
            row.update(
                sample_id=self.sample_count + row_id,
                run_id=run_id,
                row_id=row_id,
            )
            rows.append(row)
        last = self._rows[-1]
        commit = {
            "run_id": run_id,
            "sample_count": self._count,
            "first_sample_id": self.sample_count,
            "data_path": str(data_rel),
            "index_path": str(index_rel),
            "size_bytes": 0,
            "next_record_index": int(last["next_record_index"]),
            "next_window_start": int(last["next_window_start"]),
        }
        if self.staging_root is None:
            data_path = self.root / data_rel
            index_path = self.root / index_rel
            data_path.parent.mkdir(parents=True, exist_ok=True)
            index_path.parent.mkdir(parents=True, exist_ok=True)
            data_tmp = data_path.with_name(f".{data_path.name}.tmp-{os.getpid()}")
            index_tmp = index_path.with_name(f".{index_path.name}.tmp-{os.getpid()}")
            save_file(
                {
                    "visual_features_q": q,
                    "visual_features_scale": scale,
                    "vision_mask": torch.ones((self._count, 2), dtype=torch.bool),
                    "camera_valid": torch.ones((self._count, 1), dtype=torch.bool),
                },
                data_tmp,
                metadata={
                    "schema_version": str(SCHEMA_VERSION),
                    "quantization": QUANTIZATION,
                    "cache_identity": str(self.contract["cache_identity"]),
                },
            )
            pd.DataFrame(rows, columns=INDEX_COLUMNS).to_parquet(index_tmp, index=False)
            os.replace(data_tmp, data_path)
            os.replace(index_tmp, index_path)
            commit["size_bytes"] = data_path.stat().st_size
            _atomic_json(self.root / "commits" / f"run-{run_id:06d}.json", commit)
        else:
            assert self._stager is not None
            self._stage_futures.append(self._stager.submit(self._stage_run, q, scale, rows, commit))
            while len(self._stage_futures) >= self.max_in_memory_runs:
                self._collect_one_stage()
        self.sample_count += self._count
        self.resume_cursor = (
            int(last["next_record_index"]),
            int(last["next_window_start"]),
        )
        self.next_run_id += 1
        self._q.clear()
        self._scale.clear()
        self._rows.clear()
        self._count = 0

    def close(self) -> None:
        self.flush()
        if self._stager is not None:
            try:
                while self._stage_futures:
                    self._collect_one_stage()
            finally:
                self._stager.shutdown(wait=True, cancel_futures=False)
        if self._publisher is not None:
            try:
                for future in self._publish_futures:
                    future.result()
            finally:
                self._publish_futures.clear()
                self._publisher.shutdown(wait=True, cancel_futures=False)

    def abort(self) -> None:
        if self._stager is not None:
            for future in self._stage_futures:
                future.cancel()
            self._stager.shutdown(wait=False, cancel_futures=True)
        if self._publisher is None:
            return
        for future in self._publish_futures:
            future.cancel()
        self._publisher.shutdown(wait=False, cancel_futures=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/vjepa_extraction/egoverse_hybrid_v3_int8_runs.yaml"),
    )
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run(config_path: Path, *, max_windows: int = 0, dry_run: bool = False) -> None:
    cfg = load_config(config_path)
    dataset_root = Path(cfg["dataset_root"]).expanduser().resolve()
    manifest = Path(cfg.get("manifest", dataset_root / "video_only_conversion_manifest.jsonl")).expanduser().resolve()
    output_root = Path(cfg["output_root"]).expanduser().resolve()
    visual_cfg = dict(cfg["model"])
    temporal_cfg = dict(cfg["temporal_sampling"])
    records_per_run = int(cfg.get("records_per_run", 1024))
    batch_size = int(cfg.get("batch_size", 256))
    decode_batch_size = int(cfg.get("decode_batch_size", 32))
    decode_workers = int(cfg.get("decode_workers", 8))
    prefetch_factor = int(cfg.get("prefetch_factor", 2))
    decode_threads = int(cfg.get("decode_threads", 2))
    if decode_batch_size <= 0 or batch_size % decode_batch_size != 0:
        raise ValueError("decode_batch_size must be positive and divide batch_size")
    min_free_bytes = int(float(cfg.get("min_free_gb", 100)) * (1 << 30))
    staging_root_value = cfg.get("staging_root")
    staging_root = (
        Path(staging_root_value).expanduser().resolve()
        if staging_root_value
        else None
    )
    max_staged_runs = int(cfg.get("max_staged_runs", 256))
    max_in_memory_runs = int(cfg.get("max_in_memory_runs", 8))
    window_frames = int(temporal_cfg["window_action_frames"])
    stride = int(temporal_cfg["window_stride"])
    records = load_video_records(manifest, dataset_root)
    total_windows = sum(
        len(window_starts(item.num_frames, window_frames=window_frames, stride=stride))
        for item in records
    )
    encoder_meta = visual_encoder_metadata(visual_cfg, project_root=PROJECT_ROOT)
    contract = {
        "schema_version": SCHEMA_VERSION,
        "format": "vjepa_v3_visual_run_cache",
        "quantization": QUANTIZATION,
        "cache_identity": "egoverse_hybrid_v3_dense_" + stable_json_hash(
            {"encoder": encoder_meta, "temporal_sampling": temporal_cfg, "quantization": QUANTIZATION}
        ) + "_int8pt_v1",
        "dataset_root": str(dataset_root),
        "source_manifest": _manifest_signature(manifest),
        "encoder": encoder_meta,
        "temporal_sampling": temporal_cfg,
        "records_per_run": records_per_run,
        "visual_shape": list(VISUAL_SHAPE),
        "scale_shape": list(SCALE_SHAPE),
    }
    print(
        f"[vjepa-int8-runs] videos={len(records)} windows={total_windows} "
        f"batch={batch_size} decode_batch={decode_batch_size} "
        f"decode_workers={decode_workers} records_per_run={records_per_run} "
        f"output={output_root}"
    )
    if dry_run:
        print(json.dumps(contract, ensure_ascii=False, indent=2))
        return

    writer = RunWriter(
        output_root,
        records_per_run=records_per_run,
        contract=contract,
        min_free_bytes=min_free_bytes,
        staging_root=staging_root,
        max_staged_runs=max_staged_runs,
        max_in_memory_runs=max_in_memory_runs,
    )
    resume_record, resume_window = writer.resume_cursor
    print(
        f"[vjepa-int8-runs] resume samples={writer.sample_count} "
        f"record={resume_record} window_start={resume_window}"
    )
    device = torch.device(str(cfg.get("device", "cuda")))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but unavailable")
    encoder = _build_encoder(visual_cfg, device)
    encoder.eval()

    pending_frames: list[torch.Tensor] = []
    pending_rows: list[dict[str, Any]] = []
    produced_this_run = 0

    def encode_pending() -> None:
        nonlocal produced_this_run
        if not pending_frames:
            return
        video = torch.stack(pending_frames, dim=0).to(device, non_blocking=True)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            encoded = encoder(video)
            encoded = encoded.to(torch.float16).unsqueeze(1)
            q, scale = quantize_per_token(encoded)
        writer.add_batch(q.cpu(), scale.cpu(), pending_rows)
        produced_this_run += len(pending_rows)
        progress.update(len(pending_rows))
        pending_frames.clear()
        pending_rows.clear()

    progress_total = total_windows - writer.sample_count
    if max_windows > 0:
        progress_total = min(progress_total, max_windows)
    progress = tqdm(total=max(0, progress_total), desc="vjepa-int8-runs", unit="window")
    stop = False
    stop_index = total_windows
    if max_windows > 0:
        stop_index = min(stop_index, writer.sample_count + max_windows)
    catalog = WindowCatalogDataset(
        records,
        window_frames=window_frames,
        stride=stride,
    )
    loader_kwargs: dict[str, Any] = {
        "dataset": catalog,
        "batch_sampler": RangeBatchSampler(writer.sample_count, stop_index, decode_batch_size),
        "num_workers": decode_workers,
        "collate_fn": partial(
            decode_window_batch,
            window_frames=window_frames,
            stride=stride,
            temporal_sampling=temporal_cfg,
            decode_threads=decode_threads,
        ),
        "pin_memory": device.type == "cuda",
    }
    if decode_workers > 0:
        loader_kwargs.update(
            persistent_workers=True,
            prefetch_factor=prefetch_factor,
            multiprocessing_context="fork",
            worker_init_fn=configure_decode_worker,
        )
    loader = DataLoader(**loader_kwargs)
    try:
        for decoded_frames, decoded_rows in loader:
            pending_frames.extend(decoded_frames.unbind(0))
            pending_rows.extend(decoded_rows)
            if len(pending_frames) == batch_size:
                encode_pending()
            elif len(pending_frames) > batch_size:
                raise RuntimeError("Decoded chunks crossed an inference batch boundary")
        encode_pending()
        writer.close()
    except BaseException:
        writer.abort()
        raise
    finally:
        progress.close()
    print(
        f"[vjepa-int8-runs] stopped={stop} new_samples={produced_this_run} "
        f"total_samples={writer.sample_count} runs={writer.next_run_id}"
    )


def main() -> None:
    args = _parse_args()
    run(args.config.resolve(), max_windows=max(0, args.max_windows), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
