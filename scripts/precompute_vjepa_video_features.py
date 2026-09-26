#!/usr/bin/env python
"""Extract V-JEPA 2.1 features directly from video-only conversion manifests.

This entrypoint complements ``precompute_vjepa_features.py``.  It does not
require parquet/action metadata, so it can process both partially converted
EgoDex and video-only EgoVerse datasets.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
from decord import VideoReader, cpu
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.temporal_sampling import build_temporal_sampling_plan
from dataset.vjepa_feature_cache import (
    build_vjepa_feature_cache_identity,
    build_vjepa_feature_metadata,
    namespaced_cache_dir,
    resolve_vjepa_cache_base,
    stable_json_hash,
    visual_encoder_metadata,
    vjepa_cache_namespace,
    vjepa_feature_cache_path,
)
from models.v2.visual import VisualTokenPooler
from scripts.precompute_vjepa_features import (
    _build_encoder,
    _cache_file_has_content,
    _dtype_from_config,
    _write_cache_identity,
)
from train.common.config_loader import load_config


@dataclass(frozen=True)
class VideoRecord:
    dataset_name: str
    dataset_root: Path
    task_id: str
    episode_index: int
    video_path: Path
    source_id: str
    declared_frames: int | None
    start_frame: int | None = None
    end_frame: int | None = None
    segment_id: str | None = None
    segment_text: str | None = None
    parent_task_id: str | None = None

    @property
    def task_path(self) -> Path:
        return self.dataset_root / self.task_id


@dataclass(frozen=True)
class PreparedVideo:
    record: VideoRecord
    frames: torch.Tensor
    indices: np.ndarray
    source_frames: int
    source_fps: float


def _resolve_path(value: str | Path, *, base: Path = PROJECT_ROOT) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _load_config(path: Path) -> dict[str, Any]:
    return load_config(path)


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
            if isinstance(value, dict):
                yield value


def discover_video_records(dataset_cfg: Mapping[str, Any]) -> list[VideoRecord]:
    """Read and de-duplicate a video-only conversion manifest."""
    root = _resolve_path(dataset_cfg["root"])
    manifest = _resolve_path(
        dataset_cfg.get("manifest", "video_only_conversion_manifest.jsonl"),
        base=root,
    )
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    if not manifest.is_file():
        raise FileNotFoundError(f"Video manifest does not exist: {manifest}")

    dataset_name = str(dataset_cfg.get("name", root.name))
    latest: dict[str, dict[str, Any]] = {}
    for item in _iter_jsonl(manifest):
        video_file = item.get("video_file")
        if video_file:
            identity = str(item.get("segment_id") or video_file)
            latest[identity] = item

    records: list[VideoRecord] = []
    for item in latest.values():
        video_file = str(item["video_file"])
        video_path = _resolve_path(video_file, base=root)
        if not video_path.is_file():
            continue
        task_id = str(item.get("task_id") or Path(video_file).parts[0])
        declared = item.get("num_frames")
        records.append(
            VideoRecord(
                dataset_name=dataset_name,
                dataset_root=root,
                task_id=task_id,
                episode_index=int(item["episode_index"]),
                video_path=video_path,
                source_id=str(item.get("source_id", video_file)),
                declared_frames=int(declared) if declared is not None else None,
                start_frame=(
                    int(item["start_frame"])
                    if item.get("start_frame") is not None
                    else None
                ),
                end_frame=(
                    int(item["end_frame"])
                    if item.get("end_frame") is not None
                    else None
                ),
                segment_id=(
                    str(item["segment_id"]) if item.get("segment_id") else None
                ),
                segment_text=(
                    str(item["segment_text"]) if item.get("segment_text") else None
                ),
                parent_task_id=(
                    str(item["parent_task_id"])
                    if item.get("parent_task_id")
                    else None
                ),
            )
        )
    records.sort(key=lambda record: (record.task_id, record.episode_index, record.source_id))
    return records


def sample_frame_indices(
    *,
    num_frames: int,
    source_fps: float,
    target_fps: float,
    max_video_frames: int | None,
) -> np.ndarray:
    """Use the training-time sampler, or sample the complete duration if uncapped."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if source_fps <= 0 or target_fps <= 0:
        raise ValueError("source_fps and target_fps must be positive")
    if max_video_frames is not None and int(max_video_frames) > 0:
        plan = build_temporal_sampling_plan(
            num_frames=int(num_frames),
            metadata_fps=float(source_fps),
            config={
                "enabled": True,
                "mode": "video_4fps_action_native",
                "video_fps": float(target_fps),
                "max_video_frames": int(max_video_frames),
                "source_fps_fallback": float(source_fps),
            },
        )
        return plan.video_indices

    duration = float(num_frames) / float(source_fps)
    count = max(1, int(np.ceil(duration * float(target_fps) - 1e-9)))
    sample_times = np.arange(count, dtype=np.float64) / float(target_fps)
    indices = np.rint(sample_times * float(source_fps)).astype(np.int64)
    indices = np.clip(indices, 0, num_frames - 1)
    return np.asarray(list(dict.fromkeys(indices.tolist())), dtype=np.int64)


def _estimated_sample_count(
    record: VideoRecord,
    *,
    target_fps: float,
    max_video_frames: int | None,
    source_fps_fallback: float,
) -> int:
    if record.declared_frames is None:
        return int(max_video_frames or 0)
    return int(
        sample_frame_indices(
            num_frames=record.declared_frames,
            source_fps=source_fps_fallback,
            target_fps=target_fps,
            max_video_frames=max_video_frames,
        ).size
    )


def _cache_path(
    record: VideoRecord,
    *,
    cache_dir: str | Path,
    feature_format: str,
) -> Path:
    return vjepa_feature_cache_path(
        cache_dir,
        dataset_path=record.task_path,
        episode_index=record.episode_index,
        feature_format=feature_format,
        cache_layout="dataset_root",
        dataset_root_path=record.dataset_root,
    )


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(value), ensure_ascii=False, sort_keys=True) + "\n")


def _encoder_metadata(model_cfg: Mapping[str, Any]) -> dict[str, Any]:
    return visual_encoder_metadata(model_cfg, project_root=PROJECT_ROOT)


def _prepare_video(
    *,
    record: VideoRecord,
    target_fps: float,
    max_video_frames: int | None,
    source_fps_fallback: float,
    decode_threads: int,
) -> PreparedVideo:
    reader = VideoReader(
        str(record.video_path),
        ctx=cpu(0),
        num_threads=decode_threads,
    )
    num_frames = len(reader)
    source_fps = float(reader.get_avg_fps() or source_fps_fallback)
    segment_start = int(record.start_frame or 0)
    segment_end = int(record.end_frame if record.end_frame is not None else num_frames)
    if segment_start < 0 or segment_end <= segment_start or segment_end > num_frames:
        raise ValueError(
            f"Invalid frame interval [{segment_start}, {segment_end}) "
            f"for {record.video_path} with {num_frames} frames"
        )
    indices = sample_frame_indices(
        num_frames=segment_end - segment_start,
        source_fps=source_fps,
        target_fps=target_fps,
        max_video_frames=max_video_frames,
    )
    indices = indices + segment_start
    frames = torch.from_numpy(reader.get_batch(indices.tolist()).asnumpy()).permute(
        0, 3, 1, 2
    ).contiguous()
    return PreparedVideo(
        record=record,
        frames=frames,
        indices=indices,
        source_frames=num_frames,
        source_fps=source_fps,
    )


def _encode_prepared_batch(
    *,
    prepared: list[PreparedVideo],
    encoder: torch.nn.Module,
    pooler: VisualTokenPooler,
    device: torch.device,
    output_dtype: torch.dtype,
    feature_format: str,
) -> list[torch.Tensor]:
    """Batch equal/similar-length clips while preserving exact valid lengths."""
    if not prepared:
        return []
    max_frames = max(int(item.frames.shape[0]) for item in prepared)
    channels, height, width = prepared[0].frames.shape[1:]
    video = torch.zeros(
        len(prepared),
        max_frames,
        channels,
        height,
        width,
        dtype=torch.uint8,
        pin_memory=device.type == "cuda",
    )
    validity = torch.zeros(len(prepared), max_frames, dtype=torch.bool)
    frame_counts: list[int] = []
    for row, item in enumerate(prepared):
        count = int(item.frames.shape[0])
        video[row, :count].copy_(item.frames)
        validity[row, :count] = True
        frame_counts.append(count)

    video = video.to(device=device, non_blocking=True)
    validity = validity.to(device=device, non_blocking=True)
    with torch.inference_mode():
        features = encoder(video, frame_validity=validity)
        if feature_format == "pooled":
            features = pooler(features)
    features = features.to(device="cpu", dtype=output_dtype)
    tubelet_size = int(encoder.tubelet_size)
    outputs = []
    for row, frame_count in enumerate(frame_counts):
        token_count = max(1, (frame_count + tubelet_size - 1) // tubelet_size)
        outputs.append(features[row, :token_count].unsqueeze(0).clone().contiguous())
    return outputs


def _iter_batches(items: list[VideoRecord], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract V-JEPA 2.1 features from video-only manifests"
    )
    parser.add_argument(
        "--config",
        default="configs/vjepa_extraction/vjepa_video_precompute_2fps_8x8.yaml",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--dataset", action="append", help="Only process this dataset name")
    parser.add_argument("--batch-size", type=int, help="Override GPU video batch size")
    parser.add_argument("--decode-workers", type=int, help="Override parallel CPU decoders")
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


def run(config_path: Path, args: argparse.Namespace) -> None:
    cfg = _load_config(config_path)
    model_cfg = dict(cfg["model"])
    sampling_cfg = dict(cfg["sampling"])
    pooling_cfg = dict(cfg["visual_token_pooling"])
    output_cfg = dict(cfg["output"])

    target_fps = float(sampling_cfg["video_fps"])
    max_video_frames_raw = sampling_cfg.get("max_video_frames", 64)
    max_video_frames = (
        None
        if max_video_frames_raw in (None, 0, "null", "none")
        else int(max_video_frames_raw)
    )
    source_fps_fallback = float(sampling_cfg.get("source_fps_fallback", 30.0))
    decode_threads = max(1, int(sampling_cfg.get("decode_threads", 1)))
    batch_size = max(
        1,
        int(
            args.batch_size
            if args.batch_size is not None
            else sampling_cfg.get("batch_size", 8)
        ),
    )
    decode_workers = max(
        1,
        int(
            args.decode_workers
            if args.decode_workers is not None
            else sampling_cfg.get("decode_workers", batch_size)
        ),
    )
    feature_format = str(output_cfg.get("feature_format", "pooled")).lower()
    if feature_format not in {"pooled", "unpooled", "dense"}:
        raise ValueError("output.feature_format must be pooled, unpooled, or dense")
    output_dtype = _dtype_from_config(output_cfg.get("dtype", "float16"))
    visual_encoder_meta = _encoder_metadata(model_cfg)
    cache_namespace = vjepa_cache_namespace(
        visual_encoder_meta,
        visual_token_pooling=pooling_cfg,
    )
    cache_dir = str(
        namespaced_cache_dir(output_cfg["cache_dir"], cache_namespace)
    )
    sampling_meta = {
        "enabled": True,
        "mode": "video_only_manifest",
        "video_fps": target_fps,
        "max_video_frames": int(max_video_frames or 0),
        "source_fps_fallback": source_fps_fallback,
    }
    overwrite = (
        bool(output_cfg.get("overwrite", False))
        if args.overwrite is None
        else bool(args.overwrite)
    )

    selected_names = set(args.dataset or [])
    dataset_records: list[tuple[Mapping[str, Any], list[VideoRecord]]] = []
    for dataset_cfg in cfg.get("datasets", []):
        name = str(dataset_cfg.get("name", Path(dataset_cfg["root"]).name))
        if selected_names and name not in selected_names:
            continue
        records = discover_video_records(dataset_cfg)
        dataset_records.append((dataset_cfg, records))
    records = [record for _, items in dataset_records for record in items]
    if args.max_videos is not None:
        records = records[: max(0, int(args.max_videos))]
    if not records:
        raise RuntimeError("No converted videos matched the configuration")

    print(
        f"[vjepa-video] config={config_path} videos={len(records)} "
        f"fps={target_fps:g} max_frames={max_video_frames or 'full'} "
        f"grid={pooling_cfg.get('spatial_grid')} format={feature_format} "
        f"cache_dir={cache_dir} batch_size={batch_size} "
        f"decode_workers={decode_workers}"
    )
    for dataset_cfg, items in dataset_records:
        print(f"  {dataset_cfg.get('name')}: {len(items)} videos under {dataset_cfg.get('root')}")
    if args.dry_run:
        for record in records[:3]:
            print(f"  {record.video_path} -> {_cache_path(record, cache_dir=cache_dir, feature_format=feature_format)}")
        return

    device = torch.device(str(cfg.get("device", "cuda")))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    encoder = _build_encoder(model_cfg, device)
    pooler = VisualTokenPooler(pooling_cfg).to(device).eval()

    def cache_identity(record: VideoRecord) -> str:
        return build_vjepa_feature_cache_identity(
            dataset_path=record.task_path,
            episode_index=record.episode_index,
            camera_names=["first_person"],
            temporal_sampling=sampling_meta,
            image_size=int(model_cfg.get("image_size", 384)),
            feature_format=feature_format,
            visual_encoder=visual_encoder_meta,
            visual_token_pooling=(
                pooling_cfg if feature_format == "pooled" else None
            ),
        )

    processed = skipped = failed = 0
    manifests: dict[Path, Path] = {}
    pending: list[VideoRecord] = []
    for record in records:
        output_path = _cache_path(
            record,
            cache_dir=cache_dir,
            feature_format=feature_format,
        )
        if (
            _cache_file_has_content(
                output_path,
                expected_identity=cache_identity(record),
            )
            and not overwrite
        ):
            skipped += 1
            continue
        pending.append(record)
    pending.sort(
        key=lambda record: (
            _estimated_sample_count(
                record,
                target_fps=target_fps,
                max_video_frames=max_video_frames,
                source_fps_fallback=source_fps_fallback,
            ),
            record.dataset_name,
            record.task_id,
            record.episode_index,
        )
    )

    progress = tqdm(total=len(pending), desc="vjepa-video")
    with ThreadPoolExecutor(max_workers=decode_workers) as executor:
        batch_iterator = iter(_iter_batches(pending, batch_size))
        record_batch = next(batch_iterator, None)
        prepared_futures = (
            [
                executor.submit(
                    _prepare_video,
                    record=record,
                    target_fps=target_fps,
                    max_video_frames=max_video_frames,
                    source_fps_fallback=source_fps_fallback,
                    decode_threads=decode_threads,
                )
                for record in record_batch
            ]
            if record_batch
            else []
        )
        while record_batch is not None:
            try:
                prepared_batch = [future.result() for future in prepared_futures]
                # Start decoding the next batch before the current GPU forward.
                # This overlaps video I/O/CPU decode with GPU compute and cache writes.
                next_record_batch = next(batch_iterator, None)
                next_prepared_futures = (
                    [
                        executor.submit(
                            _prepare_video,
                            record=record,
                            target_fps=target_fps,
                            max_video_frames=max_video_frames,
                            source_fps_fallback=source_fps_fallback,
                            decode_threads=decode_threads,
                        )
                        for record in next_record_batch
                    ]
                    if next_record_batch
                    else []
                )
                batch_features = _encode_prepared_batch(
                    prepared=prepared_batch,
                    encoder=encoder,
                    pooler=pooler,
                    device=device,
                    output_dtype=output_dtype,
                    feature_format=feature_format,
                )
            except Exception as exc:
                failed += len(record_batch)
                print(
                    f"\n[vjepa-video] FAILED batch starting at "
                    f"{record_batch[0].video_path}: {exc}",
                    file=sys.stderr,
                )
                if not bool(cfg.get("skip_on_error", False)):
                    raise
                progress.update(len(record_batch))
                record_batch = next(batch_iterator, None)
                prepared_futures = (
                    [
                        executor.submit(
                            _prepare_video,
                            record=record,
                            target_fps=target_fps,
                            max_video_frames=max_video_frames,
                            source_fps_fallback=source_fps_fallback,
                            decode_threads=decode_threads,
                        )
                        for record in record_batch
                    ]
                    if record_batch
                    else []
                )
                continue

            for prepared_video, features in zip(prepared_batch, batch_features):
                record = prepared_video.record
                record_cache_identity = cache_identity(record)
                output_path = _cache_path(
                    record,
                    cache_dir=cache_dir,
                    feature_format=feature_format,
                )
                metadata = build_vjepa_feature_metadata(
                    dataset_path=record.task_path,
                    episode_index=record.episode_index,
                    camera_names=["first_person"],
                    temporal_sampling=sampling_meta,
                    image_size=int(model_cfg.get("image_size", 384)),
                    feature_format=feature_format,
                    visual_encoder=visual_encoder_meta,
                    visual_token_pooling=pooling_cfg if feature_format == "pooled" else None,
                    feature_shape=list(features.shape),
                    feature_dtype=str(features.dtype).replace("torch.", ""),
                    data_schema="d324_state_action_camera_v3",
                    action_representation="absolute_d324",
                )
                metadata.update(
                    {
                        "dataset_name": record.dataset_name,
                        "source_id": record.source_id,
                        "source_video": str(record.video_path),
                        "source_video_frames": int(prepared_video.source_frames),
                        "source_video_fps": prepared_video.source_fps,
                        "sampled_video_frames": int(prepared_video.indices.size),
                        "segment_id": record.segment_id,
                        "segment_text": record.segment_text,
                        "parent_task_id": record.parent_task_id,
                        "segment_start_frame": int(record.start_frame or 0),
                        "segment_end_frame": int(
                            record.end_frame
                            if record.end_frame is not None
                            else prepared_video.source_frames
                        ),
                        "camera_storage": {
                            "mode": "single_first_person",
                            "configured_camera_count": 1,
                            "stored_camera_count": 1,
                            "trimmed_trailing_slots": 0,
                        },
                    }
                )
                metadata["cache_identity"] = record_cache_identity
                metadata["metadata_hash"] = stable_json_hash(
                    {key: value for key, value in metadata.items() if key != "metadata_hash"}
                )
                payload = {
                    "features": features,
                    "vision_attention_mask": torch.ones(
                        features.shape[1], dtype=torch.bool
                    ),
                    "camera_valid_mask": torch.ones(1, dtype=torch.bool),
                    "sampled_frame_indices": torch.from_numpy(
                        prepared_video.indices.astype(np.int32)
                    ),
                    "metadata": metadata,
                }
                _atomic_torch_save(payload, output_path)
                _write_cache_identity(output_path, record_cache_identity)
                manifest_path = (
                    resolve_vjepa_cache_base(
                        cache_dir,
                        dataset_path=record.task_path,
                        cache_layout="dataset_root",
                        dataset_root_path=record.dataset_root,
                    )
                    / str(output_cfg.get("manifest_name", "manifest.jsonl"))
                )
                manifests[record.dataset_root] = manifest_path
                _append_jsonl(
                    manifest_path,
                    {
                        "dataset_name": record.dataset_name,
                        "task_id": record.task_id,
                        "episode_index": record.episode_index,
                        "segment_id": record.segment_id,
                        "segment_text": record.segment_text,
                        "segment_start_frame": int(record.start_frame or 0),
                        "segment_end_frame": int(
                            record.end_frame
                            if record.end_frame is not None
                            else prepared_video.source_frames
                        ),
                        "source_video": str(record.video_path),
                        "cache_path": str(output_path),
                        "feature_shape": list(features.shape),
                        "metadata_hash": metadata["metadata_hash"],
                    },
                )
                processed += 1
            progress.update(len(record_batch))
            record_batch = next_record_batch
            prepared_futures = next_prepared_futures
    progress.close()

    print(
        f"[vjepa-video] complete processed={processed} skipped={skipped} "
        f"failed={failed} manifests={len(manifests)}"
    )


def main() -> None:
    args = _parse_args()
    run(_resolve_path(args.config), args)


if __name__ == "__main__":
    main()
