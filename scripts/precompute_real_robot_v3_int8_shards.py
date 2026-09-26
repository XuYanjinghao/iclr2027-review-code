#!/usr/bin/env python
"""Extract approved real-robot windows into Stage-2 V-JEPA INT8 shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.vjepa_feature_cache import stable_json_hash, visual_encoder_metadata  # noqa: E402
from scripts.precompute_dexjoco_v3_int8_shards import (  # noqa: E402
    QUANTIZATION,
    SCHEMA_VERSION,
    Int8ShardWriter,
    quantize_per_token,
)
from scripts.precompute_vjepa_features import (  # noqa: E402
    _DirectVideoPrecomputeDataset,
    _RangeBatchSampler,
    _build_encoder,
    _ceil_div,
    _collate_precompute_batch,
    _configure_precompute_worker,
    _merge_precompute_chunks,
    _pad_temporal_tokens,
    _resolve_visual_encoder_cfg,
)
from train.common.config_loader import load_config  # noqa: E402


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def _file_signature(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _load_records(
    dataset_root: Path,
    task_filter: Sequence[str],
    camera_names: Sequence[str],
    window_stride: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if window_stride <= 0:
        raise ValueError("window_stride must be positive")
    dataset_meta_path = dataset_root / "dataset_meta.json"
    dataset_meta = json.loads(dataset_meta_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    allowlist_signatures: dict[str, Any] = {}
    task_window_counts: dict[str, int] = {}
    task_run_counts: dict[str, int] = {}

    for task_id in task_filter:
        task_root = dataset_root / str(task_id)
        info_path = task_root / "meta" / "info.json"
        episodes_path = task_root / "meta" / "episodes.jsonl"
        windows_path = task_root / "meta" / "training_windows.jsonl"
        if not all(path.is_file() for path in (info_path, episodes_path, windows_path)):
            raise FileNotFoundError(f"Incomplete task metadata under {task_root}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("data_schema") != "d324_state_action_v2":
            raise ValueError(f"Unexpected data schema for {task_id}: {info.get('data_schema')!r}")
        if list(info.get("camera_names", [])) != list(camera_names):
            raise ValueError(f"Camera order mismatch for {task_id}")
        if int(info.get("action_window_frames", 0)) != 30:
            raise ValueError(f"Expected 30-frame action windows for {task_id}")

        episodes = {
            int(row["episode_index"]): row
            for line in episodes_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
            for row in [json.loads(line)]
        }
        seen: set[tuple[int, int]] = set()
        approved: list[dict[str, Any]] = []
        for line in windows_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            episode_index = int(row["episode_index"])
            window_start = int(row["action_start_frame"])
            window_end = int(row["action_end_frame_inclusive"]) + 1
            sampled = [int(value) for value in row["visual_frame_indices"]]
            key = (episode_index, window_start)
            if key in seen:
                raise ValueError(f"Duplicate approved window for {task_id}: {key}")
            seen.add(key)
            episode = episodes.get(episode_index)
            if episode is None:
                raise ValueError(f"Unknown episode {episode_index} in {windows_path}")
            num_frames = int(episode["num_frames"])
            if window_end - window_start != 30 or not (0 <= window_start < window_end <= num_frames):
                raise ValueError(f"Invalid action window for {task_id}: {row}")
            if len(sampled) != 2 or any(value < 0 or value >= num_frames for value in sampled):
                raise ValueError(f"Invalid visual indices for {task_id}: {row}")
            expected_sampled = [max(0, window_start - 8), window_start]
            if sampled != expected_sampled:
                raise ValueError(
                    f"Unexpected causal visual indices for {task_id}: "
                    f"actual={sampled} expected={expected_sampled}"
                )
            approved.append(
                {
                    "episode_index": episode_index,
                    "window_start": window_start,
                    "window_end": window_end,
                    "continuity_id": int(row["continuity_id"]),
                    "num_frames": num_frames,
                }
            )
        if len(approved) != int(info.get("allowed_window_count", -1)):
            raise ValueError(
                f"Approved-window count mismatch for {task_id}: "
                f"loaded={len(approved)} metadata={info.get('allowed_window_count')}"
            )

        # The release allowlist stores disjoint, approved 30-frame anchors.
        # Merge only adjacent anchors in the same physical episode and
        # continuity segment, then reproduce the DexJoCo Stage-2 convention by
        # sliding a 30-frame action target through each approved run.
        runs: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        for row in approved:
            if current:
                previous = current[-1]
                contiguous = (
                    row["episode_index"] == previous["episode_index"]
                    and row["continuity_id"] == previous["continuity_id"]
                    and row["window_start"] == previous["window_start"] + 30
                )
                if not contiguous:
                    runs.append(current)
                    current = []
            current.append(row)
        if current:
            runs.append(current)

        task_start = len(records)
        for run in runs:
            run_start = int(run[0]["window_start"])
            run_end = int(run[-1]["window_end"])
            episode_index = int(run[0]["episode_index"])
            num_frames = int(run[0]["num_frames"])
            for window_start in range(run_start, run_end - 30 + 1, window_stride):
                records.append(
                    {
                        "source_dataset_path": str(task_root.resolve()),
                        "episode_index": episode_index,
                        "window_start": window_start,
                        "window_end": window_start + 30,
                        "sampled_frame_indices": [max(0, window_start - 8), window_start],
                        "task_id": str(task_id),
                        "camera_names": list(camera_names),
                    }
                )
        task_window_counts[str(task_id)] = len(records) - task_start
        task_run_counts[str(task_id)] = len(runs)
        allowlist_signatures[str(task_id)] = _file_signature(windows_path)

    expected_tasks = {str(item["task_id"]) for item in dataset_meta.get("task_list", [])}
    missing = set(map(str, task_filter)) - expected_tasks
    if missing:
        raise ValueError(f"Unknown task_filter entries: {sorted(missing)}")
    return records, {
        "dataset_meta": _file_signature(dataset_meta_path),
        "training_window_allowlists": allowlist_signatures,
        "approved_run_policy": "same_episode_same_continuity_adjacent_30_frame_anchors",
        "window_stride": window_stride,
        "task_run_counts": task_run_counts,
        "task_window_counts": task_window_counts,
    }


def run(config_path: Path, *, max_windows: int = 0, dry_run: bool = False) -> None:
    cfg = _load_yaml(config_path)
    source_config = (PROJECT_ROOT / str(cfg["source_config"])).resolve()
    train_cfg = load_config(source_config)
    visual_cfg = _resolve_visual_encoder_cfg(train_cfg)
    camera_names = list(visual_cfg["camera_names"])
    dataset_root = Path(cfg["dataset_root"]).expanduser().resolve()
    task_filter = [str(value) for value in cfg.get("task_filter", [])]
    window_stride = int(cfg.get("window_stride", 1))
    records, source_signatures = _load_records(
        dataset_root,
        task_filter,
        camera_names,
        window_stride,
    )

    output_root = Path(cfg["output_root"]).expanduser().resolve()
    records_per_shard = int(cfg.get("records_per_shard", 512))
    batch_size = int(cfg.get("batch_size", 96))
    decode_batch_size = int(cfg.get("decode_batch_size", 8))
    decode_workers = int(cfg.get("decode_workers", 24))
    prefetch_factor = int(cfg.get("prefetch_factor", 2))
    decode_threads = int(cfg.get("decode_threads", 1))
    min_free_bytes = int(float(cfg.get("min_free_gb", 100)) * (1 << 30))
    device = torch.device(str(cfg.get("device", "cuda:0")))
    device_ids = [int(value) for value in cfg.get("device_ids", [])]
    if batch_size <= 0 or decode_batch_size <= 0 or batch_size % decode_batch_size:
        raise ValueError("decode_batch_size must be positive and divide batch_size")

    tubelet_size = int(visual_cfg.get("tubelet_size", 2))
    target_tokens = _ceil_div(2, tubelet_size)
    visual_shape = [len(camera_names), target_tokens, 576, int(visual_cfg.get("hidden_dim", 1024))]
    scale_shape = [*visual_shape[:-1], 1]
    encoder_meta = visual_encoder_metadata(visual_cfg, project_root=PROJECT_ROOT)
    identity_payload = {
        "encoder": encoder_meta,
        "dataset_root": str(dataset_root),
        "tasks": task_filter,
        "source_signatures": source_signatures,
        "quantization": QUANTIZATION,
        "visual_shape": visual_shape,
    }
    cache_identity = "real_robot_v3_dense_" + stable_json_hash(identity_payload) + "_int8pt_v1"
    contract = {
        "schema_version": SCHEMA_VERSION,
        "format": "dexjoco_v3_visual_int8_shards",
        "quantization": QUANTIZATION,
        "cache_identity": cache_identity,
        "source_config": _file_signature(source_config),
        "source_dataset": {
            "name": str(cfg.get("dataset_name", dataset_root.name)),
            "root": str(dataset_root),
            "tasks": task_filter,
            **source_signatures,
        },
        "encoder": encoder_meta,
        "temporal_sampling": {
            "source_fps": 30.0,
            "video_fps": 4.0,
            "action_fps": 30.0,
            "window_action_frames": 30,
            "window_stride": window_stride,
            "max_video_frames": 2,
            "causal_visual_context": True,
            "window_source": "meta/training_windows.jsonl",
        },
        "records_per_shard": records_per_shard,
        "visual_shape": visual_shape,
        "scale_shape": scale_shape,
        "visual_dtype": "int8_per_token_symmetric",
        "visual_scale_dtype": "float16",
        "total_windows": len(records),
    }
    print(
        f"[real-robot-int8] windows={len(records)} tasks={task_filter} cameras={len(camera_names)} "
        f"visual_shape={visual_shape} batch={batch_size} decode_batch={decode_batch_size} "
        f"workers={decode_workers} devices={device_ids} output={output_root}"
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
    stop_index = len(records)
    if max_windows > 0:
        stop_index = min(stop_index, start_index + int(max_windows))
    print(f"[real-robot-int8] resume samples={start_index} stop={stop_index}")
    if start_index >= stop_index:
        writer.close()
        return

    loader_dataset: Dataset = _DirectVideoPrecomputeDataset(
        records,
        image_size=int(visual_cfg.get("image_size", 384)),
        video_decode_threads=decode_threads,
    )
    loader_kwargs: dict[str, Any] = {
        "dataset": loader_dataset,
        "batch_sampler": _RangeBatchSampler(start_index, stop_index, decode_batch_size),
        "num_workers": decode_workers,
        "collate_fn": _collate_precompute_batch,
        "pin_memory": True,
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
    encoder = _build_encoder(visual_cfg, device)
    if len(device_ids) > 1:
        if device.index not in (None, device_ids[0]) or max(device_ids) >= torch.cuda.device_count():
            raise ValueError(
                f"Invalid primary/device_ids combination: device={device}, "
                f"device_ids={device_ids}, available={torch.cuda.device_count()}"
            )
        encoder = torch.nn.DataParallel(encoder, device_ids=device_ids, output_device=device_ids[0])
        print(f"[real-robot-int8] encoder data_parallel device_ids={device_ids}")

    progress = tqdm(total=stop_index - start_index, desc="real-robot-vjepa-int8", unit="window")
    try:
        for batch_indices, raw_video, frame_validity, camera_validity, frame_counts, sampled in _merge_precompute_chunks(loader, batch_size):
            raw_video = raw_video.to(device, non_blocking=True)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                encoded = encoder(
                    raw_video,
                    frame_validity=frame_validity.to(device, non_blocking=True),
                    camera_validity=camera_validity.to(device, non_blocking=True),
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
            for source_index, sampled_indices in zip(batch_indices, sampled):
                record = records[int(source_index)]
                rows.append(
                    {
                        "source_index": int(source_index),
                        "dataset_name": str(cfg.get("dataset_name", dataset_root.name)),
                        "task_id": str(record["task_id"]),
                        "source_dataset_path": str(record["source_dataset_path"]),
                        "episode_index": int(record["episode_index"]),
                        "window_start": int(record["window_start"]),
                        "window_end": int(record["window_end"]),
                        "frame_indices": json.dumps([int(value) for value in sampled_indices]),
                        "camera_names": json.dumps(camera_names),
                    }
                )
            writer.add_batch(q.cpu(), scale.cpu(), vision_mask.cpu(), camera_validity.cpu(), rows)
            progress.update(len(rows))
        writer.close()
    finally:
        progress.close()
    print(f"[real-robot-int8] complete total_samples={writer.sample_count} shards={writer.next_shard_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/vjepa_extraction/real_robot_d324_v3_int8_shards_3gpu.yaml"),
    )
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.config.resolve(), max_windows=max(0, args.max_windows), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
