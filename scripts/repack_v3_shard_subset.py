#!/usr/bin/env python3
"""Materialize a sparse V3 index subset into compact self-contained shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_COLUMNS = (
    "sample_id", "source_index", "dataset_name", "task_id", "equivalence_id",
    "episode_index", "window_start", "window_end", "shard_id", "row_id",
    "cache_identity",
)
TENSOR_KEYS = (
    "action", "camera_valid", "valid_mask", "vision_mask",
    "visual_features_q", "visual_features_scale",
)


def sha256(path: Path, chunk_size: int = 32 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def source_shard_path(root: Path, manifest: dict[str, Any], shard_id: int) -> Path:
    item = next(value for value in manifest["shards"] if int(value["shard_id"]) == shard_id)
    return root / str(item["path"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--subset-index", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--records-per-shard", type=int, default=1024)
    args = parser.parse_args()

    source_root = args.source_root.expanduser().resolve()
    subset_index = args.subset_index.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    records_per_shard = int(args.records_per_shard)
    if records_per_shard <= 0:
        raise ValueError("records-per-shard must be positive")

    source_manifest = json.loads((source_root / "manifest.json").read_text())
    subset = pd.read_parquet(subset_index, columns=list(INDEX_COLUMNS))
    if subset.empty:
        raise ValueError("subset index is empty")
    if subset[["shard_id", "row_id"]].duplicated().any():
        raise ValueError("subset index contains duplicate source rows")
    subset = subset.sort_values(["shard_id", "row_id"], kind="stable").reset_index(drop=True)

    identity_payload = {
        "source_cache_identity": source_manifest["cache_identity"],
        "subset_index_sha256": sha256(subset_index),
        "records_per_shard": records_per_shard,
    }
    identity_hash = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    cache_identity = f"v3_compact_subset_{identity_hash}_int8pt_v1"

    output_root.mkdir(parents=True, exist_ok=True)
    contract_path = output_root / "contract.json"
    contract = {**identity_payload, "cache_identity": cache_identity}
    if contract_path.exists():
        if json.loads(contract_path.read_text()) != contract:
            raise ValueError(f"existing output contract differs: {output_root}")
    else:
        if any(output_root.iterdir()):
            raise FileExistsError(f"output is non-empty without contract: {output_root}")
        atomic_json(contract_path, contract)

    pending_tensors: dict[str, list[torch.Tensor]] = {key: [] for key in TENSOR_KEYS}
    pending_rows: list[dict[str, Any]] = []
    pending_count = 0
    output_shards: list[dict[str, Any]] = []
    output_frames: list[pd.DataFrame] = []
    sample_count = 0

    def flush() -> None:
        nonlocal pending_count, pending_rows, sample_count
        if not pending_count:
            return
        output_id = len(output_shards)
        output_path = output_root / f"shard-{output_id:06d}.safetensors"
        temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
        tensors = {key: torch.cat(values, dim=0).contiguous() for key, values in pending_tensors.items()}
        save_file(
            tensors,
            temporary,
            metadata={
                "schema_version": str(source_manifest["schema_version"]),
                "quantization": str(source_manifest["quantization"]),
                "cache_identity": cache_identity,
                "source_cache_identity": str(source_manifest["cache_identity"]),
            },
        )
        os.replace(temporary, output_path)
        frame = pd.DataFrame(pending_rows, columns=list(INDEX_COLUMNS))
        frame["sample_id"] = range(sample_count, sample_count + pending_count)
        frame["shard_id"] = output_id
        frame["row_id"] = range(pending_count)
        frame["cache_identity"] = cache_identity
        output_frames.append(frame)
        output_shards.append({
            "shard_id": output_id,
            "path": output_path.name,
            "sample_count": pending_count,
            "size_bytes": output_path.stat().st_size,
            "sha256": sha256(output_path),
        })
        sample_count += pending_count
        print(f"[repack] wrote shard={output_id} rows={pending_count} total={sample_count}", flush=True)
        for values in pending_tensors.values():
            values.clear()
        pending_rows = []
        pending_count = 0

    for source_id, group in subset.groupby("shard_id", sort=True):
        source_id = int(source_id)
        source_path = source_shard_path(source_root, source_manifest, source_id)
        row_ids = torch.as_tensor(group["row_id"].to_numpy(), dtype=torch.long)
        selected: dict[str, torch.Tensor] = {}
        with safe_open(source_path, framework="pt", device="cpu") as handle:
            if set(handle.keys()) != set(TENSOR_KEYS):
                raise ValueError(f"unexpected tensors in {source_path}: {handle.keys()}")
            for key in TENSOR_KEYS:
                selected[key] = handle.get_tensor(key).index_select(0, row_ids).contiguous()
        records = group.to_dict("records")
        offset = 0
        while offset < len(records):
            take = min(records_per_shard - pending_count, len(records) - offset)
            target = slice(offset, offset + take)
            for key in TENSOR_KEYS:
                pending_tensors[key].append(selected[key][target])
            pending_rows.extend(records[target])
            pending_count += take
            offset += take
            if pending_count == records_per_shard:
                flush()
        print(f"[repack] source_shard={source_id} selected={len(group)}", flush=True)

    flush()
    index_path = output_root / "index.parquet"
    index_tmp = index_path.with_name(f".{index_path.name}.tmp-{os.getpid()}")
    output_index = pd.concat(output_frames, ignore_index=True)
    output_index.to_parquet(index_tmp, index=False)
    os.replace(index_tmp, index_path)

    dataset_names = sorted(output_index["dataset_name"].astype(str).unique())
    normalizers = dict(source_manifest.get("action_normalizer", {}).get("per_dataset", {}))
    manifest = {
        **{key: value for key, value in source_manifest.items() if key != "shards"},
        "cache_identity": cache_identity,
        "source_cache_identity": source_manifest["cache_identity"],
        "source_subset_index_sha256": sha256(subset_index),
        "sample_count": sample_count,
        "records_per_shard": records_per_shard,
        "action_normalizer": {"per_dataset": {name: normalizers[name] for name in dataset_names}},
        "shards": output_shards,
    }
    atomic_json(output_root / "manifest.json", manifest)
    print(json.dumps({
        "output_root": str(output_root), "cache_identity": cache_identity,
        "sample_count": sample_count, "shard_count": len(output_shards),
        "dataset_names": dataset_names, "index_sha256": sha256(index_path),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
