#!/usr/bin/env python
"""Build a strict zero-copy subset index over existing V3 tensor shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.v3.sharded_records import INDEX_COLUMNS


def _sha256(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_metadata(
    *,
    source_index: Path,
    fixed_indices: Path,
    frame: pd.DataFrame,
    dataset_names: list[str],
) -> dict[str, object]:
    identities = sorted(frame["cache_identity"].astype(str).unique())
    return {
        "version": 1,
        "source_index": str(source_index),
        "source_index_sha256": _sha256(source_index),
        "fixed_indices": str(fixed_indices),
        "fixed_indices_sha256": _sha256(fixed_indices),
        "sample_count": int(len(frame)),
        "dataset_names": sorted(dataset_names),
        "dataset_counts": {
            str(key): int(value)
            for key, value in frame["dataset_name"].astype(str).value_counts().sort_index().items()
        },
        "cache_identities": identities,
    }


def _validate_frame(
    frame: pd.DataFrame,
    *,
    fixed_indices: np.ndarray,
    dataset_names: list[str],
) -> None:
    missing = sorted(set(INDEX_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"subset index is missing columns: {missing}")
    if len(frame) != len(fixed_indices):
        raise ValueError(
            f"subset count mismatch: index={len(frame)} fixed_indices={len(fixed_indices)}"
        )
    if frame["sample_id"].duplicated().any():
        raise ValueError("subset index contains duplicate sample_id values")
    if frame["source_index"].duplicated().any():
        raise ValueError("subset index contains duplicate source_index values")
    actual_sources = np.sort(frame["source_index"].to_numpy(dtype=np.int64, copy=False))
    expected_sources = np.sort(np.asarray(fixed_indices, dtype=np.int64))
    if not np.array_equal(actual_sources, expected_sources):
        raise ValueError("subset index source_index membership differs from fixed indices")
    actual_datasets = set(frame["dataset_name"].astype(str).unique())
    expected_datasets = {str(value) for value in dataset_names}
    if actual_datasets != expected_datasets:
        raise ValueError(
            f"subset dataset mismatch: actual={sorted(actual_datasets)} "
            f"expected={sorted(expected_datasets)}"
        )
    identities = set(frame["cache_identity"].astype(str).unique())
    if len(identities) != 1:
        raise ValueError(f"subset must have exactly one cache identity, got {sorted(identities)}")


def build(args: argparse.Namespace) -> None:
    source_index = Path(args.source_index).expanduser().resolve()
    fixed_indices_path = Path(args.fixed_indices).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    metadata_path = output.with_suffix(output.suffix + ".json")
    dataset_names = [str(value) for value in args.dataset_names]
    fixed_indices = np.load(fixed_indices_path, mmap_mode="r", allow_pickle=False)
    if fixed_indices.dtype != np.int64 or fixed_indices.ndim != 1:
        raise ValueError(
            f"fixed indices must be a 1D int64 array, got {fixed_indices.shape}/{fixed_indices.dtype}"
        )

    if args.verify_only:
        if not output.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"subset index is incomplete: {output} / {metadata_path}")
        frame = pd.read_parquet(output, columns=list(INDEX_COLUMNS))
        _validate_frame(frame, fixed_indices=fixed_indices, dataset_names=dataset_names)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected = _expected_metadata(
            source_index=source_index,
            fixed_indices=fixed_indices_path,
            frame=frame,
            dataset_names=dataset_names,
        )
        mismatches = {
            key: (metadata.get(key), value)
            for key, value in expected.items()
            if metadata.get(key) != value
        }
        if metadata.get("output_sha256") != _sha256(output):
            mismatches["output_sha256"] = (metadata.get("output_sha256"), _sha256(output))
        if mismatches:
            raise ValueError(f"subset index metadata mismatch: {mismatches}")
        print(json.dumps({**expected, "output": str(output), "verified": True}, indent=2))
        return

    source = pd.read_parquet(source_index, columns=list(INDEX_COLUMNS))
    source = source[source["dataset_name"].astype(str).isin(dataset_names)]
    if source["source_index"].duplicated().any():
        raise ValueError("source shard index has duplicate source_index values")
    source_by_index = source.set_index("source_index", drop=False)
    requested = np.asarray(fixed_indices, dtype=np.int64)
    missing = requested[~np.isin(requested, source_by_index.index.to_numpy(dtype=np.int64))]
    if missing.size:
        raise ValueError(f"fixed indices are missing from source shard index: {missing[:16].tolist()}")
    frame = source_by_index.loc[requested].copy()
    frame = frame.sort_values(["shard_id", "row_id"], kind="stable").reset_index(drop=True)
    _validate_frame(frame, fixed_indices=fixed_indices, dataset_names=dataset_names)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    metadata_temporary = metadata_path.with_name(f".{metadata_path.name}.tmp-{os.getpid()}")
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, output)
        metadata = _expected_metadata(
            source_index=source_index,
            fixed_indices=fixed_indices_path,
            frame=frame,
            dataset_names=dataset_names,
        )
        metadata["output_sha256"] = _sha256(output)
        metadata_temporary.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(metadata_temporary, metadata_path)
    finally:
        temporary.unlink(missing_ok=True)
        metadata_temporary.unlink(missing_ok=True)
    print(json.dumps({**metadata, "output": str(output)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index", required=True)
    parser.add_argument("--fixed-indices", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-names", nargs="+", required=True)
    parser.add_argument("--verify-only", action="store_true")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
