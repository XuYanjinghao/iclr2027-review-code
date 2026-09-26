#!/usr/bin/env python
"""Extract config-selected DexJoCo V-JEPA windows directly into INT8 shards."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import sys
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.temporal_sampling import normalize_temporal_sampling_config  # noqa: E402
from dataset.vjepa_feature_cache import (  # noqa: E402
    stable_json_hash,
    visual_encoder_metadata,
)
from scripts.precompute_vjepa_features import (  # noqa: E402
    _DirectVideoPrecomputeDataset,
    _PrecomputeRecordIndex,
    _RangeBatchSampler,
    _build_dataset,
    _build_encoder,
    _ceil_div,
    _collate_precompute_batch,
    _configure_precompute_worker,
    _merge_precompute_chunks,
    _pad_temporal_tokens,
    _resolve_visual_encoder_cfg,
)
from train.common.config_loader import load_config  # noqa: E402


SCHEMA_VERSION = 1
QUANTIZATION = "per_token_symmetric_int8_fp16_scale_v1"
INDEX_COLUMNS = (
    "sample_id",
    "source_index",
    "dataset_name",
    "task_id",
    "source_dataset_path",
    "episode_index",
    "window_start",
    "window_end",
    "frame_indices",
    "camera_names",
    "shard_id",
    "row_id",
    "cache_identity",
)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(dict(value), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def quantize_per_token(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Match the human INT8 shard contract at the FP16 encoder boundary."""
    values = features.float()
    scale = values.abs().amax(dim=-1, keepdim=True).div_(127.0).clamp_min_(1e-8)
    quantized = torch.round(values / scale).clamp_(-127, 127).to(torch.int8)
    return quantized, scale.to(torch.float16)


class Int8ShardWriter:
    def __init__(
        self,
        root: Path,
        *,
        records_per_shard: int,
        contract: Mapping[str, Any],
        min_free_bytes: int,
    ) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.records_per_shard = max(1, int(records_per_shard))
        self.contract = dict(contract)
        self.min_free_bytes = max(0, int(min_free_bytes))
        self._q: list[torch.Tensor] = []
        self._scale: list[torch.Tensor] = []
        self._vision_mask: list[torch.Tensor] = []
        self._camera_valid: list[torch.Tensor] = []
        self._rows: list[dict[str, Any]] = []
        self._count = 0
        self.next_shard_id, self.sample_count = self._load_commits()

    def _load_commits(self) -> tuple[int, int]:
        contract_path = self.root / "contract.json"
        if contract_path.is_file():
            existing = json.loads(contract_path.read_text(encoding="utf-8"))
            if existing != self.contract:
                raise ValueError("INT8 shard contract differs from the existing output")
        else:
            if any(self.root.iterdir()):
                raise FileExistsError(f"Output is non-empty without contract.json: {self.root}")
            _atomic_json(contract_path, self.contract)

        commits = sorted((self.root / "commits").glob("shard-*.json")) if (self.root / "commits").is_dir() else []
        sample_count = 0
        for expected_id, path in enumerate(commits):
            item = json.loads(path.read_text(encoding="utf-8"))
            if int(item["shard_id"]) != expected_id:
                raise ValueError(f"Non-contiguous shard commits at {path}")
            data_path = self.root / str(item["data_path"])
            index_path = self.root / str(item["index_path"])
            if not data_path.is_file() or not index_path.is_file():
                raise FileNotFoundError(f"Committed shard is incomplete: {path}")
            sample_count += int(item["sample_count"])
        return len(commits), sample_count

    def add_batch(
        self,
        q: torch.Tensor,
        scale: torch.Tensor,
        vision_mask: torch.Tensor,
        camera_valid: torch.Tensor,
        rows: Sequence[Mapping[str, Any]],
    ) -> None:
        count = len(rows)
        if any(int(tensor.shape[0]) != count for tensor in (q, scale, vision_mask, camera_valid)):
            raise ValueError("Quantized tensors, masks, and index rows must have equal batch size")
        offset = 0
        while offset < count:
            take = min(self.records_per_shard - self._count, count - offset)
            target = slice(offset, offset + take)
            self._q.append(q[target].detach().cpu().contiguous())
            self._scale.append(scale[target].detach().cpu().contiguous())
            self._vision_mask.append(vision_mask[target].detach().cpu().contiguous())
            self._camera_valid.append(camera_valid[target].detach().cpu().contiguous())
            self._rows.extend(dict(row) for row in rows[target])
            self._count += take
            offset += take
            if self._count == self.records_per_shard:
                self.flush()

    def flush(self) -> None:
        if not self._count:
            return
        free = shutil.disk_usage(self.root).free
        if free < self.min_free_bytes:
            raise OSError(f"Output free space below safety floor: free={free} required={self.min_free_bytes}")

        shard_id = self.next_shard_id
        data_rel = Path("shards") / f"shard-{shard_id:06d}.safetensors"
        index_rel = Path("index") / f"shard-{shard_id:06d}.parquet"
        data_path = self.root / data_rel
        index_path = self.root / index_rel
        data_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        data_tmp = data_path.with_name(f".{data_path.name}.tmp-{os.getpid()}")
        index_tmp = index_path.with_name(f".{index_path.name}.tmp-{os.getpid()}")

        q = torch.cat(self._q, dim=0)
        scale = torch.cat(self._scale, dim=0)
        vision_mask = torch.cat(self._vision_mask, dim=0)
        camera_valid = torch.cat(self._camera_valid, dim=0)
        rows: list[dict[str, Any]] = []
        for row_id, source in enumerate(self._rows):
            row = dict(source)
            row.update(
                sample_id=self.sample_count + row_id,
                shard_id=shard_id,
                row_id=row_id,
                cache_identity=str(self.contract["cache_identity"]),
            )
            rows.append(row)

        save_file(
            {
                "visual_features_q": q,
                "visual_features_scale": scale,
                "vision_mask": vision_mask,
                "camera_valid": camera_valid,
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
        commit = {
            "shard_id": shard_id,
            "sample_count": self._count,
            "first_sample_id": self.sample_count,
            "data_path": str(data_rel),
            "index_path": str(index_rel),
            "size_bytes": data_path.stat().st_size,
        }
        _atomic_json(self.root / "commits" / f"shard-{shard_id:06d}.json", commit)
        self.sample_count += self._count
        self.next_shard_id += 1
        self._q.clear()
        self._scale.clear()
        self._vision_mask.clear()
        self._camera_valid.clear()
        self._rows.clear()
        self._count = 0

    def close(self) -> None:
        self.flush()
        commits = sorted((self.root / "commits").glob("shard-*.json"))
        manifest = {
            **self.contract,
            "sample_count": self.sample_count,
            "shard_count": len(commits),
            "shards": [json.loads(path.read_text(encoding="utf-8")) for path in commits],
        }
        _atomic_json(self.root / "manifest.json", manifest)


def _source_config_signature(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _relocation_stable_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Drop host-local file identity fields before validating a relocated cache."""
    stable = copy.deepcopy(dict(contract))
    stable.pop("cache_identity", None)
    source = stable.get("source_config")
    if isinstance(source, dict):
        source.pop("path", None)
        source.pop("mtime_ns", None)
    encoder = stable.get("encoder")
    if isinstance(encoder, dict):
        weights = encoder.get("weights_file_identity")
        if isinstance(weights, dict):
            for key in ("resolved_path", "ctime_ns", "device", "inode"):
                weights.pop(key, None)
    return stable


def _adopt_relocated_contract(root: Path, contract: Mapping[str, Any]) -> dict[str, Any]:
    contract_path = root / "contract.json"
    if not contract_path.is_file():
        return dict(contract)
    existing = json.loads(contract_path.read_text(encoding="utf-8"))
    if _relocation_stable_contract(existing) != _relocation_stable_contract(contract):
        raise ValueError("Relocated INT8 shard contract has semantic differences")
    print(
        "[dexjoco-int8] relocated contract validated; "
        f"adopting existing cache_identity={existing['cache_identity']}"
    )
    return existing


def run(config_path: Path, *, max_windows: int = 0, dry_run: bool = False) -> None:
    cfg = load_config(config_path)
    source_config = (PROJECT_ROOT / str(cfg["source_config"])).resolve()
    train_cfg = load_config(source_config)
    data_cfg = dict(train_cfg["data"])
    visual_cfg = _resolve_visual_encoder_cfg(train_cfg)
    temporal_cfg = normalize_temporal_sampling_config(data_cfg.get("temporal_sampling"))
    if not temporal_cfg.get("enumerate_windows", False):
        raise ValueError("Direct INT8 extraction requires enumerate_windows=true")
    if int(temporal_cfg.get("window_stride", 0)) != 1:
        raise ValueError("This conversion is intentionally bound to window_stride=1")
    source_filters = {
        str(kind)
        for spec in data_cfg.get("dataset_paths", [])
        for kind in spec.get("source_kind_filter", [])
    }
    if source_filters != {"randobj"}:
        raise ValueError(f"Refusing to extract non-randobj sources: {sorted(source_filters)}")

    output_root = Path(cfg["output_root"]).expanduser().resolve()
    batch_size = int(cfg.get("batch_size", 128))
    decode_batch_size = int(cfg.get("decode_batch_size", 8))
    decode_workers = int(cfg.get("decode_workers", 16))
    if decode_batch_size <= 0 or batch_size <= 0 or batch_size % decode_batch_size:
        raise ValueError("decode_batch_size must be positive and divide batch_size")
    records_per_shard = int(cfg.get("records_per_shard", 512))
    prefetch_factor = int(cfg.get("prefetch_factor", 2))
    decode_threads = int(cfg.get("decode_threads", 1))
    min_free_bytes = int(float(cfg.get("min_free_gb", 100)) * (1 << 30))
    device = torch.device(str(cfg.get("device", "cuda")))
    device_ids = [int(value) for value in cfg.get("device_ids", [])]

    dataset = _build_dataset(
        train_cfg,
        split="train",
        index_build_workers_override=max(1, min(decode_workers, 8)),
        lazy_precompute_index=True,
    )
    catalog = _PrecomputeRecordIndex(dataset)
    total_windows = len(catalog)
    camera_count = len(visual_cfg["camera_names"])
    tubelet_size = int(visual_cfg.get("tubelet_size", 2))
    target_tokens = _ceil_div(int(temporal_cfg["max_video_frames"]), tubelet_size)
    visual_shape = [camera_count, target_tokens, 576, int(visual_cfg.get("hidden_dim", 1024))]
    scale_shape = [*visual_shape[:-1], 1]
    encoder_meta = visual_encoder_metadata(visual_cfg, project_root=PROJECT_ROOT)
    identity_payload = {
        "encoder": encoder_meta,
        "temporal_sampling": temporal_cfg,
        "dataset_paths": data_cfg.get("dataset_paths"),
        "quantization": QUANTIZATION,
        "visual_shape": visual_shape,
    }
    computed_cache_identity = (
        "dexjoco_randobj_v3_dense_" + stable_json_hash(identity_payload) + "_int8pt_v1"
    )
    contract = {
        "schema_version": SCHEMA_VERSION,
        "format": "dexjoco_v3_visual_int8_shards",
        "quantization": QUANTIZATION,
        "cache_identity": computed_cache_identity,
        "source_config": _source_config_signature(source_config),
        "encoder": encoder_meta,
        "temporal_sampling": temporal_cfg,
        "dataset_paths": data_cfg.get("dataset_paths"),
        "records_per_shard": records_per_shard,
        "visual_shape": visual_shape,
        "scale_shape": scale_shape,
        "visual_dtype": "int8_per_token_symmetric",
        "visual_scale_dtype": "float16",
        "total_windows": total_windows,
    }
    resume_relocated_contract = bool(cfg.get("resume_relocated_contract", False))
    expected_cache_identity = cfg.get("expected_cache_identity")
    if expected_cache_identity is not None:
        expected_cache_identity = str(expected_cache_identity)
        if not resume_relocated_contract:
            raise ValueError(
                "expected_cache_identity requires resume_relocated_contract=true"
            )
        if not expected_cache_identity.startswith(
            "dexjoco_randobj_v3_dense_"
        ) or not expected_cache_identity.endswith("_int8pt_v1"):
            raise ValueError(f"Invalid expected_cache_identity: {expected_cache_identity}")
        if not (output_root / "contract.json").is_file():
            print(
                "[dexjoco-int8] no relocated contract is present; adopting the "
                f"configured expected_cache_identity={expected_cache_identity} "
                f"instead of host-derived identity={computed_cache_identity}"
            )
            contract["cache_identity"] = expected_cache_identity
    if resume_relocated_contract:
        contract = _adopt_relocated_contract(output_root, contract)
    if expected_cache_identity is not None and contract["cache_identity"] != expected_cache_identity:
        raise ValueError(
            "INT8 shard cache identity differs from expected_cache_identity: "
            f"actual={contract['cache_identity']} expected={expected_cache_identity}"
        )
    print(
        f"[dexjoco-int8] windows={total_windows} cameras={camera_count} "
        f"visual_shape={visual_shape} batch={batch_size} decode_batch={decode_batch_size} "
        f"workers={decode_workers} output={output_root}"
    )
    if dry_run:
        print(json.dumps(contract, ensure_ascii=False, indent=2))
        return
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but unavailable")

    writer = Int8ShardWriter(
        output_root,
        records_per_shard=records_per_shard,
        contract=contract,
        min_free_bytes=min_free_bytes,
    )
    start_index = writer.sample_count
    stop_index = total_windows
    if max_windows > 0:
        stop_index = min(stop_index, start_index + int(max_windows))
    print(f"[dexjoco-int8] resume samples={start_index} stop={stop_index}")
    if start_index >= stop_index:
        writer.close()
        return

    loader_dataset: Dataset = _DirectVideoPrecomputeDataset(
        catalog,
        image_size=int(visual_cfg.get("image_size", 384)),
        video_decode_threads=decode_threads,
    )
    loader_kwargs: dict[str, Any] = {
        "dataset": loader_dataset,
        "batch_sampler": _RangeBatchSampler(start_index, stop_index, decode_batch_size),
        "num_workers": decode_workers,
        "collate_fn": _collate_precompute_batch,
        "pin_memory": device.type == "cuda",
    }
    if decode_workers > 0:
        loader_kwargs.update(
            persistent_workers=True,
            prefetch_factor=prefetch_factor,
            multiprocessing_context="fork",
            worker_init_fn=partial(
                _configure_precompute_worker,
                worker_threads=1,
                video_cache_size=0,
                parquet_cache_size=0,
                episode_cache_size=0,
            ),
        )
    loader = DataLoader(**loader_kwargs)
    merged = _merge_precompute_chunks(loader, batch_size)
    encoder = _build_encoder(visual_cfg, device)
    if len(device_ids) > 1:
        if device.type != "cuda" or device.index not in (None, device_ids[0]):
            raise ValueError("Multi-GPU extraction requires the primary CUDA device first in device_ids")
        if max(device_ids) >= torch.cuda.device_count():
            raise ValueError(
                f"Requested CUDA device_ids={device_ids}, available={torch.cuda.device_count()}"
            )
        encoder = torch.nn.DataParallel(encoder, device_ids=device_ids, output_device=device_ids[0])
        print(f"[dexjoco-int8] encoder data_parallel device_ids={device_ids}")
    progress = tqdm(total=stop_index - start_index, desc="dexjoco-vjepa-int8", unit="window")
    try:
        for (
            batch_indices,
            raw_video,
            frame_validity,
            camera_validity,
            frame_counts,
            sampled_video_indices,
        ) in merged:
            raw_video = raw_video.to(device, non_blocking=True)
            frame_validity_gpu = frame_validity.to(device, non_blocking=True)
            camera_validity_gpu = camera_validity.to(device, non_blocking=True)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                encoded = encoder(
                    raw_video,
                    frame_validity=frame_validity_gpu,
                    camera_validity=camera_validity_gpu,
                )
                encoded, vision_mask = _pad_temporal_tokens(
                    encoded,
                    target_tokens=target_tokens,
                    frame_counts=frame_counts,
                    tubelet_size=tubelet_size,
                )
                encoded = encoded.to(torch.float16)
                if list(encoded.shape[1:]) != visual_shape:
                    raise ValueError(f"Unexpected encoded shape: {tuple(encoded.shape)}")
                q, scale = quantize_per_token(encoded)

            rows: list[dict[str, Any]] = []
            for source_index, sampled in zip(batch_indices, sampled_video_indices):
                record = catalog[int(source_index)]
                rows.append(
                    {
                        "source_index": int(source_index),
                        "dataset_name": "DexJoCo",
                        "task_id": str(record.get("task_id", Path(record["source_dataset_path"]).name)),
                        "source_dataset_path": str(record["source_dataset_path"]),
                        "episode_index": int(record["episode_index"]),
                        "window_start": int(record["window_start"]),
                        "window_end": int(record["window_end"]),
                        "frame_indices": json.dumps([int(value) for value in sampled]),
                        "camera_names": json.dumps(list(record["camera_names"])),
                    }
                )
            writer.add_batch(
                q.cpu(),
                scale.cpu(),
                vision_mask.cpu(),
                camera_validity.cpu(),
                rows,
            )
            progress.update(len(rows))
        writer.close()
    finally:
        progress.close()
    print(
        f"[dexjoco-int8] complete total_samples={writer.sample_count} "
        f"shards={writer.next_shard_id}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/vjepa_extraction/dexjoco_randobj_v3_int8_shards.yaml"),
    )
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.config.resolve(), max_windows=max(0, args.max_windows), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
