"""Persistent deterministic subsets for bounded training-data budgets."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset


FIXED_SUBSET_VERSION = 1


def _sha256_file(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _identity_hash(identity: Any) -> str:
    encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


class FixedSubsetDataset(Dataset):
    """Dataset view whose source-index membership is persisted across runs."""

    def __init__(self, dataset: Dataset, indices: np.ndarray, *, metadata: dict[str, Any]):
        self.dataset = dataset
        self.indices = indices
        self.fixed_subset_metadata = metadata

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, index: int):
        return self.dataset[int(self.indices[int(index)])]

    def subset_position_for_source_range(self, start: int, end: int) -> int:
        """Return one subset-local position whose source index is in [start, end)."""
        position = int(np.searchsorted(self.indices, int(start), side="left"))
        if position >= len(self) or int(self.indices[position]) >= int(end):
            raise LookupError(
                f"fixed subset has no member in source range [{start}, {end})"
            )
        return position

    def __getattr__(self, name: str):
        dataset = object.__getattribute__(self, "dataset")
        return getattr(dataset, name)


def load_or_create_fixed_subset(
    dataset: Dataset,
    *,
    sample_count: int,
    seed: int,
    index_path: str | Path,
    source_identity: Any,
) -> FixedSubsetDataset:
    """Create once, then strictly reuse a deterministic no-replacement subset."""

    dataset_size = len(dataset)
    sample_count = int(sample_count)
    seed = int(seed)
    if sample_count <= 0:
        raise ValueError("fixed_subset.sample_count must be > 0")
    if sample_count > dataset_size:
        raise ValueError(
            f"fixed subset requests {sample_count} samples from a dataset of {dataset_size}"
        )

    index_path = Path(index_path).expanduser().resolve()
    metadata_path = index_path.with_suffix(index_path.suffix + ".json")
    identity_hash = _identity_hash(source_identity)
    expected = {
        "version": FIXED_SUBSET_VERSION,
        "dataset_size": int(dataset_size),
        "sample_count": sample_count,
        "seed": seed,
        "source_identity": identity_hash,
    }

    if index_path.is_file() or metadata_path.is_file():
        if not index_path.is_file() or not metadata_path.is_file():
            raise RuntimeError(
                f"fixed subset is incomplete; expected both {index_path} and {metadata_path}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        mismatches = {
            key: (metadata.get(key), value)
            for key, value in expected.items()
            if metadata.get(key) != value
        }
        if mismatches:
            raise ValueError(
                f"fixed subset metadata mismatch for {index_path}: {mismatches}. "
                "Use a new index_path for a different subset contract."
            )
        if metadata.get("index_sha256") != _sha256_file(index_path):
            raise ValueError(f"fixed subset index checksum mismatch: {index_path}")
        indices = np.load(index_path, mmap_mode="r", allow_pickle=False)
        if indices.dtype != np.int64 or indices.shape != (sample_count,):
            raise ValueError(
                f"invalid fixed subset index shape/dtype: {indices.shape}/{indices.dtype}"
            )
        print(
            f"[fixed-subset] reuse {sample_count}/{dataset_size} samples "
            f"seed={seed} index={index_path}",
            flush=True,
        )
        return FixedSubsetDataset(dataset, indices, metadata=metadata)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(dataset_size, size=sample_count, replace=False)).astype(
        np.int64, copy=False
    )
    temporary_index = index_path.with_name(f".{index_path.name}.tmp-{os.getpid()}")
    temporary_metadata = metadata_path.with_name(f".{metadata_path.name}.tmp-{os.getpid()}")
    try:
        with temporary_index.open("wb") as stream:
            np.save(stream, indices, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_index, index_path)
        metadata = {**expected, "index_sha256": _sha256_file(index_path)}
        temporary_metadata.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_metadata, metadata_path)
    finally:
        temporary_index.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)

    print(
        f"[fixed-subset] created {sample_count}/{dataset_size} samples "
        f"seed={seed} index={index_path}",
        flush=True,
    )
    return FixedSubsetDataset(
        dataset,
        np.load(index_path, mmap_mode="r", allow_pickle=False),
        metadata=metadata,
    )
