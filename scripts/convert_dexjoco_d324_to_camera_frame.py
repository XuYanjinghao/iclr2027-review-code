#!/usr/bin/env python
"""Derive a standalone first-person-camera-frame DexJoCo D324 dataset.

The source dataset is never modified.  Only standard/randobj episodes are
eligible because their fixed MuJoCo first-person camera extrinsics can be
recovered exactly from the task XML.  D324 layout and absolute-target semantics
are preserved while state and action geometry is expressed in OpenCV camera
coordinates (+X right, +Y down, +Z forward).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.action_preprocessing import (  # noqa: E402
    fit_absolute_quantile_action_normalizer,
    save_action_normalizer_stats,
)
from dataset.d324_coordinate_frames import (  # noqa: E402
    mujoco_camera_world_to_opencv,
    transform_absolute_d324,
)
from validation.visualize_dexjoco_conversion import _camera_parameters  # noqa: E402


SOURCE_REPRESENTATION = "dexjoco_allegro_fk_d324_v3"
TARGET_REPRESENTATION = "dexjoco_allegro_fk_d324_first_person_camera_opencv_v1"
TARGET_ACTION_SEMANTICS = "dexjoco_control_target_camera_absolute_d324"
TARGET_SCHEMA = "d324_state_action_camera_frame_v1"
STANDARD_SUBSET = "dexjoco_lerobot_datasets"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Existing converted DexJoCo root")
    parser.add_argument("--output", required=True, help="New standalone dataset root")
    parser.add_argument(
        "--video-mode",
        choices=("reflink", "hardlink", "copy", "none"),
        default="reflink",
        help="How selected episode videos are materialized in the new root.",
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--normalizer-max-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", action="append", default=[], help="Optional task filter")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _selected_records(task_dir: Path) -> list[dict[str, Any]]:
    records = [
        json.loads(line)
        for line in (task_dir / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = [
        record
        for record in records
        if (record.get("episode_metadata") or {}).get("source_subset") == STANDARD_SUBSET
    ]
    if not selected:
        raise RuntimeError(f"No standard/randobj episodes in {task_dir}")
    return selected


def _camera_transform(task: str, records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    metadata = records[0].get("episode_metadata") or {}
    camera_map = dict(metadata.get("source_camera_map") or {})
    source_key = camera_map.get("first_person", metadata.get("source_camera_key"))
    if not source_key:
        raise RuntimeError(f"{task}: missing first-person source camera key")
    position, world_from_camera, intrinsic, camera_metadata = _camera_parameters(
        task, str(source_key), 384, 384
    )
    rotation, translation = mujoco_camera_world_to_opencv(position, world_from_camera)
    metadata_out = {
        **camera_metadata,
        "source_camera_key": str(source_key),
        "coordinate_convention": "opencv_x_right_y_down_z_forward",
        "rotation_camera_from_world": rotation.tolist(),
        "translation_camera_from_world": translation.tolist(),
        "intrinsic_384": intrinsic.numpy().tolist(),
    }
    return rotation, translation, metadata_out


def _list_to_numpy(column: pa.Array) -> np.ndarray:
    values = column.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    width = len(column[0].as_py()) if len(column) else 324
    return values.reshape(len(column), width)


def _numpy_to_list(values: np.ndarray, original: pa.Array) -> pa.Array:
    flat = pa.array(np.asarray(values, dtype=np.float32).reshape(-1), type=pa.float32())
    offsets = pa.array(np.arange(len(values) + 1, dtype=np.int32) * values.shape[1])
    result = pa.ListArray.from_arrays(offsets, flat)
    return result.cast(original.type)


def _update_task_stats(accumulators: dict[str, dict[str, Any]], name: str, values: np.ndarray) -> None:
    acc = accumulators.setdefault(
        name,
        {
            "count": 0,
            "sum": np.zeros(values.shape[1], dtype=np.float64),
            "sum_sq": np.zeros(values.shape[1], dtype=np.float64),
            "min": np.full(values.shape[1], np.inf, dtype=np.float64),
            "max": np.full(values.shape[1], -np.inf, dtype=np.float64),
        },
    )
    acc["count"] += len(values)
    acc["sum"] += values.sum(axis=0, dtype=np.float64)
    acc["sum_sq"] += np.square(values, dtype=np.float64).sum(axis=0)
    acc["min"] = np.minimum(acc["min"], values.min(axis=0))
    acc["max"] = np.maximum(acc["max"], values.max(axis=0))


def _finalize_task_stats(accumulators: dict[str, dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, acc in accumulators.items():
        count = max(1, int(acc["count"]))
        mean = acc["sum"] / count
        variance = np.maximum(acc["sum_sq"] / count - mean * mean, 0.0)
        output[name] = {
            "mean": mean.astype(np.float32).tolist(),
            "std": np.sqrt(variance).astype(np.float32).tolist(),
            "min": acc["min"].astype(np.float32).tolist(),
            "max": acc["max"].astype(np.float32).tolist(),
        }
    return output


def _convert_parquet(
    source: Path,
    destination: Path,
    selected_indices: set[int],
    rotation: np.ndarray,
    translation: np.ndarray,
    batch_size: int,
) -> tuple[int, dict[str, Any]]:
    parquet = pq.ParquetFile(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    rows = 0
    accumulators: dict[str, dict[str, Any]] = {}
    selected_array = pa.array(sorted(selected_indices), type=pa.int64())
    try:
        for batch in parquet.iter_batches(batch_size=batch_size):
            keep = pc.is_in(batch.column(batch.schema.get_field_index("episode_index")), value_set=selected_array)
            batch = batch.filter(keep)
            if batch.num_rows == 0:
                continue
            for name, mask_name in (
                ("observation.state", "observation.state_valid_mask"),
                ("action", "action_valid_mask"),
            ):
                index = batch.schema.get_field_index(name)
                original = batch.column(index)
                values = _list_to_numpy(original)
                converted = transform_absolute_d324(values, rotation, translation)
                mask = _list_to_numpy(
                    batch.column(batch.schema.get_field_index(mask_name))
                )
                # A rigid transform maps an all-zero invalid wrist to the
                # camera translation and a canonical rotation.  Restore the
                # dataset invariant that every invalid component is zero.
                converted *= (mask > 0.5).astype(np.float32)
                batch = batch.set_column(index, name, _numpy_to_list(converted, original))
                _update_task_stats(accumulators, name, converted)
            table = pa.Table.from_batches([batch])
            if writer is None:
                writer = pq.ParquetWriter(destination, table.schema, compression="zstd")
            writer.write_table(table)
            rows += batch.num_rows
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise RuntimeError(f"No selected rows written from {source}")
    return rows, _finalize_task_stats(accumulators)


def _materialize_file(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        os.link(source, destination)
    elif mode == "copy":
        shutil.copy2(source, destination)
    elif mode == "reflink":
        subprocess.run(
            ["cp", "--reflink=always", "--preserve=mode,timestamps", str(source), str(destination)],
            check=True,
        )
    else:
        raise ValueError(mode)


def _copy_selected_videos(source_task: Path, output_task: Path, selected_indices: set[int], mode: str) -> int:
    if mode == "none":
        return 0
    count = 0
    videos_root = source_task / "videos"
    for source in videos_root.rglob("file-*.mp4"):
        try:
            episode_index = int(source.stem.split("-")[-1])
        except ValueError:
            continue
        if episode_index not in selected_indices:
            continue
        _materialize_file(source, output_task / source.relative_to(source_task), mode)
        count += 1
    return count


def _copy_and_update_metadata(
    source_task: Path,
    output_task: Path,
    records: list[dict[str, Any]],
    rows: int,
    stats: dict[str, Any],
    camera_metadata: dict[str, Any],
) -> None:
    meta_out = output_task / "meta"
    meta_out.mkdir(parents=True, exist_ok=True)
    for name in ("tasks.jsonl",):
        source = source_task / "meta" / name
        if source.is_file():
            shutil.copy2(source, meta_out / name)
    converted_records = []
    for record in records:
        record = json.loads(json.dumps(record))
        record["action_semantics"] = TARGET_ACTION_SEMANTICS
        metadata = record.setdefault("episode_metadata", {})
        metadata.update(
            {
                "source_representation": metadata.get("representation", SOURCE_REPRESENTATION),
                "representation": TARGET_REPRESENTATION,
                "action_semantics": TARGET_ACTION_SEMANTICS,
                "coordinate_frame": "first_person_camera_opencv",
                "camera_geometry": camera_metadata,
            }
        )
        converted_records.append(record)
    (meta_out / "episodes.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in converted_records),
        encoding="utf-8",
    )

    info = _read_json(source_task / "meta" / "info.json")
    info.update(
        {
            "num_episodes": len(records),
            "total_frames": rows,
            "data_schema": TARGET_SCHEMA,
            "source_data_schema": info.get("data_schema"),
            "representation": TARGET_REPRESENTATION,
            "source_representation": info.get("representation", SOURCE_REPRESENTATION),
            "action_semantics": TARGET_ACTION_SEMANTICS,
            "coordinate_frame": "first_person_camera_opencv",
            "camera_geometry": camera_metadata,
        }
    )
    _write_json(meta_out / "info.json", info)
    _write_json(meta_out / "stats.json", stats)
    success = _read_json(source_task / "meta" / "_SUCCESS.json")
    success.update(
        {
            "expected_episodes": len(records),
            "success_episodes": len(records),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "derived_coordinate_frame": "first_person_camera_opencv",
        }
    )
    _write_json(meta_out / "_SUCCESS.json", success)


def _iter_blocks(root: Path, field: str) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    mask_name = "action_valid_mask" if field == "action" else "observation.state_valid_mask"
    for path in sorted(root.glob("*/data/chunk-000/file-000.parquet")):
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=2048, columns=[field, mask_name]):
            yield _list_to_numpy(batch.column(0)), _list_to_numpy(batch.column(1))


def _write_normalizers(root: Path, max_samples: int, seed: int) -> None:
    for field, filename in (
        ("action", "action_normalizer_first_person_camera_absolute_d324_v1.json"),
        ("observation.state", "state_normalizer_first_person_camera_absolute_d324_v1.json"),
    ):
        stats = fit_absolute_quantile_action_normalizer(
            _iter_blocks(root, field),
            max_samples=max_samples,
            seed=seed,
            source=str(root),
        )
        stats.update(
            {
                "semantic_field": "action" if field == "action" else "state",
                "reference_frame": "first_person_camera_opencv",
                "data_schema": TARGET_SCHEMA,
                "source_representation": SOURCE_REPRESENTATION,
            }
        )
        save_action_normalizer_stats(stats, root / filename)


def main() -> None:
    args = parse_args()
    source_root = Path(args.input).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    if source_root == output_root:
        raise ValueError("Input and output roots must differ")
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists; pass --overwrite to replace: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    task_filter = set(args.task)
    source_meta = _read_json(source_root / "dataset_meta.json")
    task_summaries = []
    for task_entry in source_meta.get("task_list", []):
        task = str(task_entry["task_id"])
        if task_filter and task not in task_filter:
            continue
        source_task = source_root / task
        output_task = output_root / task
        records = _selected_records(source_task)
        selected_indices = {int(record["episode_index"]) for record in records}
        rotation, translation, camera_metadata = _camera_transform(task, records)
        rows, stats = _convert_parquet(
            source_task / "data" / "chunk-000" / "file-000.parquet",
            output_task / "data" / "chunk-000" / "file-000.parquet",
            selected_indices,
            rotation,
            translation,
            args.batch_size,
        )
        videos = _copy_selected_videos(source_task, output_task, selected_indices, args.video_mode)
        _copy_and_update_metadata(source_task, output_task, records, rows, stats, camera_metadata)
        task_summaries.append({"task_id": task, "num_episodes": len(records)})
        print(f"[camera-frame] {task}: episodes={len(records)} rows={rows} videos={videos}", flush=True)

    if not task_summaries:
        raise RuntimeError("No tasks selected")
    conversion_info = dict(source_meta.get("conversion_info") or {})
    conversion_info.update(
        {
            "derived_from": str(source_root),
            "source_representation": conversion_info.get("representation", SOURCE_REPRESENTATION),
            "representation": TARGET_REPRESENTATION,
            "action_semantics": TARGET_ACTION_SEMANTICS,
            "coordinate_frame": "first_person_camera_opencv",
            "source_subsets": [STANDARD_SUBSET],
            "video_materialization": args.video_mode,
        }
    )
    dataset_meta = {
        **source_meta,
        "dataset_name": str(source_meta.get("dataset_name", "DexJoCo")) + "-FirstPersonCameraD324",
        "task_list": task_summaries,
        "total_episodes": sum(item["num_episodes"] for item in task_summaries),
        "conversion_info": conversion_info,
    }
    _write_json(output_root / "dataset_meta.json", dataset_meta)
    _write_normalizers(output_root, args.normalizer_max_samples, args.seed)
    print(f"[camera-frame] complete: {output_root}")


if __name__ == "__main__":
    main()
