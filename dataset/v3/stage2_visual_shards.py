"""Visual-only INT8 V-JEPA shards layered over the Stage-2 action dataset."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import torch
from safetensors.torch import load_file
from torch.utils.data import Dataset


EXPECTED_FORMAT = "dexjoco_v3_visual_int8_shards"
EXPECTED_QUANTIZATION = "per_token_symmetric_int8_fp16_scale_v1"
VISUAL_SHAPE = (3, 1, 576, 1024)
SCALE_SHAPE = (3, 1, 576, 1)


class V3Stage2VisualShardDataset(Dataset):
    """Replace raw video with an index-aligned visual-only INT8 shard record."""

    def __init__(
        self,
        dataset: Dataset,
        root: str | Path,
        *,
        expected_cache_identity: str | None = None,
        max_open_shards: int = 2,
        verify_sample_identity: bool = True,
        task_filter: Sequence[str] | None = None,
    ) -> None:
        self.dataset = dataset
        self.root = Path(root).expanduser().resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Stage-2 visual shard manifest does not exist: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("format") != EXPECTED_FORMAT:
            raise ValueError(f"Unsupported Stage-2 visual shard format: {self.manifest.get('format')!r}")
        if self.manifest.get("quantization") != EXPECTED_QUANTIZATION:
            raise ValueError(
                "Unsupported Stage-2 visual quantization: "
                f"{self.manifest.get('quantization')!r}"
            )
        identity = str(self.manifest.get("cache_identity", ""))
        if expected_cache_identity and identity != str(expected_cache_identity):
            raise ValueError(
                f"Stage-2 visual cache identity mismatch: {identity!r} != "
                f"{str(expected_cache_identity)!r}"
            )
        sample_count = int(self.manifest.get("sample_count", -1))
        requested_task_ids = (
            {str(task_id) for task_id in task_filter}
            if task_filter
            else None
        )
        if tuple(self.manifest.get("scale_shape", ())) != SCALE_SHAPE:
            raise ValueError(f"Unexpected Stage-2 visual scale shape: {self.manifest.get('scale_shape')}")

        self.camera_names = list(self.manifest.get("encoder", {}).get("camera_names", []))
        if self.camera_names != ["first_person", "wrist_left", "wrist_right"]:
            raise ValueError(f"Unexpected Stage-2 visual camera order: {self.camera_names}")
        self.max_open_shards = max(1, int(max_open_shards))
        self.verify_sample_identity = bool(verify_sample_identity)
        self._open_shards: OrderedDict[int, dict[str, torch.Tensor]] = OrderedDict()
        self.shard_files: dict[int, Path] = {}
        self.records: list[dict[str, Any]] = []
        cached_task_ids: set[str] = set()

        expected_source_index = 0
        for expected_shard_id, shard in enumerate(self.manifest.get("shards", [])):
            shard_id = int(shard["shard_id"])
            if shard_id != expected_shard_id:
                raise ValueError(f"Non-contiguous Stage-2 visual shard id: {shard_id}")
            first_sample_id = int(shard["first_sample_id"])
            shard_count = int(shard["sample_count"])
            if first_sample_id != expected_source_index:
                raise ValueError(
                    f"Non-contiguous Stage-2 visual samples at shard {shard_id}: "
                    f"{first_sample_id} != {expected_source_index}"
                )
            data_path = self.root / str(shard["data_path"])
            index_path = self.root / str(shard["index_path"])
            if not data_path.is_file() or not index_path.is_file():
                raise FileNotFoundError(f"Incomplete Stage-2 visual shard {shard_id}")
            frame = pd.read_parquet(
                index_path,
                columns=[
                    "sample_id", "source_index", "dataset_name", "task_id",
                    "episode_index", "window_start", "window_end", "shard_id", "row_id",
                ],
            )
            if len(frame) != shard_count:
                raise ValueError(
                    f"Stage-2 shard/index count mismatch for {shard_id}: "
                    f"{shard_count} != {len(frame)}"
                )
            for row_id, record in enumerate(frame.to_dict(orient="records")):
                source_index = expected_source_index + row_id
                if (
                    int(record["sample_id"]) != source_index
                    or int(record["source_index"]) != source_index
                    or int(record["shard_id"]) != shard_id
                    or int(record["row_id"]) != row_id
                ):
                    raise ValueError(
                        f"Misaligned Stage-2 visual index at source_index={source_index}"
                    )
                task_id = str(record["task_id"])
                cached_task_ids.add(task_id)
                if requested_task_ids is None or task_id in requested_task_ids:
                    self.records.append(record)
            self.shard_files[shard_id] = data_path
            expected_source_index += shard_count
        if expected_source_index != sample_count:
            raise ValueError(
                f"Stage-2 visual manifest is incomplete: indexed={expected_source_index} "
                f"expected={sample_count}"
            )
        if requested_task_ids is not None:
            missing_task_ids = sorted(requested_task_ids - cached_task_ids)
            if missing_task_ids:
                raise ValueError(
                    "Stage-2 visual shard task_filter contains tasks absent from cache: "
                    f"{missing_task_ids}"
                )
        if len(dataset) != len(self.records):
            selected = sorted(requested_task_ids) if requested_task_ids is not None else "all"
            raise ValueError(
                "Stage-2 source dataset/cache length mismatch after task filtering: "
                f"dataset={len(dataset)} cache={len(self.records)} tasks={selected}"
            )

        self.preprocess_stats = getattr(dataset, "preprocess_stats", None)
        self.preprocess_stats_by_dataset = getattr(dataset, "preprocess_stats_by_dataset", None)
        self.state_preprocess_stats = getattr(dataset, "state_preprocess_stats", None)
        self.state_preprocess_stats_by_dataset = getattr(
            dataset, "state_preprocess_stats_by_dataset", None
        )
        self.staging_dir = None

    def __len__(self) -> int:
        return len(self.records)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_open_shards"] = OrderedDict()
        return state

    def source_shard_path(self, shard_id: int) -> Path:
        return self.shard_files[int(shard_id)]

    def source_shard_paths(self, shard_id: int) -> tuple[Path, ...]:
        """Match the generic sharded-dataset interface used by read-ahead."""
        return (self.source_shard_path(shard_id),)

    def _shard(self, shard_id: int) -> dict[str, torch.Tensor]:
        shard_id = int(shard_id)
        cached = self._open_shards.get(shard_id)
        if cached is not None:
            self._open_shards.move_to_end(shard_id)
            return cached
        tensors = load_file(self.source_shard_path(shard_id), device="cpu")
        required = {
            "visual_features_q": (torch.int8, VISUAL_SHAPE),
            "visual_features_scale": (torch.float16, SCALE_SHAPE),
            "vision_mask": (torch.bool, (1,)),
            "camera_valid": (torch.bool, (3,)),
        }
        for name, (dtype, shape) in required.items():
            value = tensors.get(name)
            if value is None or value.dtype != dtype or tuple(value.shape[1:]) != shape:
                raise ValueError(
                    f"Invalid tensor {name!r} in Stage-2 visual shard {shard_id}: "
                    f"shape={getattr(value, 'shape', None)} dtype={getattr(value, 'dtype', None)}"
                )
        self._open_shards[shard_id] = tensors
        while len(self._open_shards) > self.max_open_shards:
            self._open_shards.popitem(last=False)
        return tensors

    def __getitem__(self, index: int) -> dict[str, Any]:
        index = int(index)
        record = self.records[index]
        sample = self.dataset[index]
        if self.verify_sample_identity:
            checks = {
                "task_id": str(record["task_id"]),
                "episode_index": int(record["episode_index"]),
                "window_start": int(record["window_start"]),
                "window_end": int(record["window_end"]),
            }
            for key, expected in checks.items():
                actual = sample.get(key)
                if actual is not None and type(expected)(actual) != expected:
                    raise ValueError(
                        f"Stage-2 cache/source identity mismatch at index={index}, "
                        f"{key}: source={actual!r} cache={expected!r}"
                    )
        tensors = self._shard(int(record["shard_id"]))
        row = int(record["row_id"])
        sample.pop("demo_vision_features", None)
        sample.update({
            "demo_vision_features_q": tensors["visual_features_q"][row],
            "demo_vision_features_scale": tensors["visual_features_scale"][row],
            "vision_attention_mask": tensors["vision_mask"][row],
            "camera_valid_mask": tensors["camera_valid"][row],
            "camera_names": list(self.camera_names),
            "visual_feature_kind": "vjepa_precomputed",
        })
        return sample

    def get_episode_lengths(self):
        return self.dataset.get_episode_lengths()

    def get_sample_length_records(self):
        return self.dataset.get_sample_length_records()
