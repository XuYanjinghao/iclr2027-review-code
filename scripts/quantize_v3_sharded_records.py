#!/usr/bin/env python
"""Convert FP16 V3 shards to resumable per-token symmetric INT8 shards.

Shard IDs, row IDs, sample ordering, actions and masks are preserved. Only the
dense V-JEPA tensor is replaced by INT8 values plus one FP16 scale per token.
The source tree is read-only and is never modified.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from safetensors.torch import load_file, save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.v3.sharded_records import (  # noqa: E402
    V3_INT8_SHARD_SCHEMA_VERSION,
    sha256_file,
    validate_int8_shard_tensors,
    validate_shard_tensors,
)


QUANTIZATION = "per_token_symmetric_int8_fp16_scale_v1"


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _source_signature(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _quantize_visual(visual: torch.Tensor, *, rows_per_chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.empty(visual.shape, dtype=torch.int8)
    scale = torch.empty((*visual.shape[:-1], 1), dtype=torch.float16)
    for start in range(0, int(visual.shape[0]), rows_per_chunk):
        stop = min(int(visual.shape[0]), start + rows_per_chunk)
        values = visual[start:stop].float()
        chunk_scale = values.abs().amax(dim=-1, keepdim=True).div_(127.0).clamp_min_(1e-8)
        q[start:stop].copy_(torch.round(values / chunk_scale).clamp_(-127, 127).to(torch.int8))
        scale[start:stop].copy_(chunk_scale.to(torch.float16))
    return q, scale


def _convert_one(source: Path, output: Path, *, identity: str, rows_per_chunk: int) -> dict[str, Any]:
    source_tensors = load_file(source, device="cpu")
    count = validate_shard_tensors(source_tensors)
    q, scale = _quantize_visual(source_tensors["visual_features"], rows_per_chunk=rows_per_chunk)
    output_tensors = {
        "visual_features_q": q,
        "visual_features_scale": scale,
        "action": source_tensors["action"],
        "valid_mask": source_tensors["valid_mask"],
        "vision_mask": source_tensors["vision_mask"],
        "camera_valid": source_tensors["camera_valid"],
    }
    validate_int8_shard_tensors(output_tensors)
    temporary = output.with_name(f".{output.name}.tmp")
    save_file(
        output_tensors,
        temporary,
        metadata={
            "schema_version": str(V3_INT8_SHARD_SCHEMA_VERSION),
            "cache_identity": identity,
            "quantization": QUANTIZATION,
            "source_shard": source.name,
        },
    )
    os.replace(temporary, output)
    del output_tensors, q, scale, source_tensors
    written = load_file(output, device="cpu")
    if validate_int8_shard_tensors(written) != count:
        raise ValueError(f"Converted shard row count changed: {output}")
    return {
        "path": output.name,
        "sample_count": count,
        "sha256": sha256_file(output),
        "size_bytes": output.stat().st_size,
    }


def _inspect_staged(path: Path, *, expected_count: int) -> dict[str, Any]:
    """Validate and reuse a fully written NVMe shard after an interruption."""
    if validate_int8_shard_tensors(load_file(path, device="cpu")) != expected_count:
        raise ValueError(f"Staged shard row count changed: {path}")
    return {
        "path": path.name,
        "sample_count": expected_count,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _publish_staged(
    staged: Path,
    output: Path,
    *,
    copy_command: Path | None,
    chunk_mib: int,
    io_depth: int,
) -> None:
    """Atomically publish one staged shard without rereading the HDD output."""
    temporary = output.with_name(f".{output.name}.tmp")
    if copy_command is None:
        with staged.open("rb") as source, temporary.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=max(1, chunk_mib) << 20)
            destination.flush()
            os.fsync(destination.fileno())
    else:
        subprocess.run(
            [str(copy_command), str(staged), str(temporary), str(chunk_mib), str(io_depth)],
            check=True,
        )
    if temporary.stat().st_size != staged.stat().st_size:
        raise ValueError(f"Published shard size changed: {staged} -> {temporary}")
    os.replace(temporary, output)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-identity", default=None)
    parser.add_argument("--rows-per-chunk", type=int, default=8)
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="NVMe rolling buffer; separates HDD reads from HDD writes in batches",
    )
    parser.add_argument("--batch-shards", type=int, default=128)
    parser.add_argument("--copy-command", type=Path, default=None)
    parser.add_argument("--copy-chunk-mib", type=int, default=1)
    parser.add_argument("--copy-io-depth", type=int, default=32)
    parser.add_argument(
        "--publish-copy-command",
        type=Path,
        default=None,
        help="Optional NVMe-to-output copier; default is single-stream buffered sequential write",
    )
    parser.add_argument("--publish-chunk-mib", type=int, default=32)
    parser.add_argument(
        "--stage-source",
        action="store_true",
        help="Native-AIO prefetch each HDD source shard to NVMe while quantizing the previous shard",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if source_root == output_root:
        raise ValueError("Source and output roots must be different")
    source_manifest_path = source_root / "manifest.json"
    source_index_path = source_root / "index.parquet"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if str(source_manifest.get("visual_dtype")) != "float16":
        raise ValueError("Source manifest must contain FP16 visual features")
    if not source_index_path.is_file():
        raise FileNotFoundError(source_index_path)
    torch.set_num_threads(max(1, args.torch_threads))
    rows_per_chunk = max(1, args.rows_per_chunk)
    batch_shards = max(1, args.batch_shards)
    source_identity = str(source_manifest["cache_identity"])
    identity = args.cache_identity or f"{source_identity}_int8pt_v1"
    work_root = None
    if args.work_dir is not None:
        work_root = args.work_dir.expanduser().resolve() / identity
        if work_root in {source_root, output_root}:
            raise ValueError("NVMe work directory must differ from source and output roots")
        work_root.mkdir(parents=True, exist_ok=True)
    copy_command = args.copy_command.expanduser().resolve() if args.copy_command else None
    if copy_command is not None and not os.access(copy_command, os.X_OK):
        raise FileNotFoundError(f"Copy command is not executable: {copy_command}")
    publish_copy_command = (
        args.publish_copy_command.expanduser().resolve() if args.publish_copy_command else None
    )
    if publish_copy_command is not None and not os.access(publish_copy_command, os.X_OK):
        raise FileNotFoundError(f"Publish copy command is not executable: {publish_copy_command}")
    if args.stage_source and work_root is None:
        raise ValueError("--stage-source requires --work-dir")
    source_work_root = None
    quant_work_root = work_root
    if args.stage_source:
        source_work_root = work_root / "source"
        quant_work_root = work_root / "quantized"
        source_work_root.mkdir(parents=True, exist_ok=True)
        quant_work_root.mkdir(parents=True, exist_ok=True)
    signature = _source_signature(source_manifest_path)
    output_root.mkdir(parents=True, exist_ok=True)
    state_path = output_root / "conversion_state.json"
    if state_path.is_file():
        if not args.resume:
            raise FileExistsError(f"Conversion state already exists; pass --resume: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        expected = (str(source_root), signature, identity)
        actual = (state.get("source_root"), state.get("source_manifest_sha256"), state.get("cache_identity"))
        if actual != expected:
            raise ValueError(f"Resume contract mismatch: {actual!r} != {expected!r}")
    else:
        if any(output_root.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {output_root}")
        state = {
            "format": QUANTIZATION,
            "source_root": str(source_root),
            "source_manifest_sha256": signature,
            "cache_identity": identity,
            "shards": [],
        }
        _atomic_json(state_path, state)

    lock_handle = (output_root / ".conversion.lock").open("w", encoding="ascii")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"Another INT8 shard conversion is already active for {output_root}") from exc
    lock_handle.write(f"pid={os.getpid()}\n")
    lock_handle.flush()

    completed = {int(item["shard_id"]): item for item in state["shards"]}
    shards = [item for item in source_manifest["shards"] if int(item["shard_id"]) >= args.start_shard]
    if args.max_shards > 0:
        shards = shards[: args.max_shards]
    selected_ids = {int(item["shard_id"]) for item in shards}
    started = time.monotonic()
    pending: list[tuple[int, dict[str, Any]]] = []
    for position, source_entry in enumerate(shards, 1):
        shard_id = int(source_entry["shard_id"])
        if shard_id in completed:
            output = output_root / str(completed[shard_id]["path"])
            if not output.is_file() or output.stat().st_size != int(completed[shard_id]["size_bytes"]):
                raise FileNotFoundError(f"Completed output shard is missing or truncated: {output}")
        else:
            pending.append((position, source_entry))

    for batch_start in range(0, len(pending), batch_shards if work_root else 1):
        batch = pending[batch_start : batch_start + (batch_shards if work_root else 1)]
        staged_batch: list[tuple[int, dict[str, Any], dict[str, Any], Path, float]] = []
        print(
            f"[int8-shards] batch stage start pending={len(batch)} "
            f"mode={'nvme-buffer' if work_root else 'direct'}",
            flush=True,
        )
        def quant_target(entry: dict[str, Any]) -> Path:
            assert quant_work_root is not None
            legacy = work_root / str(entry["path"]) if args.stage_source else None
            return legacy if legacy is not None and legacy.is_file() else quant_work_root / str(entry["path"])

        def prefetch_source(entry: dict[str, Any]) -> Path:
            source = source_root / str(entry["path"])
            if source_work_root is None:
                return source
            staged_source = source_work_root / str(entry["path"])
            if staged_source.is_file():
                if staged_source.stat().st_size != source.stat().st_size:
                    raise ValueError(f"Staged source shard is truncated: {staged_source}")
                return staged_source
            _publish_staged(
                source,
                staged_source,
                copy_command=copy_command,
                chunk_mib=max(1, args.copy_chunk_mib),
                io_depth=max(1, args.copy_io_depth),
            )
            return staged_source

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="v3-int8-source-prefetch") as executor:
            source_future: Future[Path] | None = None
            for batch_index, (position, source_entry) in enumerate(batch):
                target = quant_target(source_entry) if work_root is not None else output_root / str(source_entry["path"])
                target_ready = work_root is not None and target.is_file()
                if source_future is None and not target_ready:
                    source_future = executor.submit(prefetch_source, source_entry)
                source = None if target_ready else source_future.result()

                next_future: Future[Path] | None = None
                if batch_index + 1 < len(batch):
                    next_entry = batch[batch_index + 1][1]
                    next_target = quant_target(next_entry) if work_root is not None else output_root / str(next_entry["path"])
                    if not (work_root is not None and next_target.is_file()):
                        next_future = executor.submit(prefetch_source, next_entry)

                shard_id = int(source_entry["shard_id"])
                shard_started = time.monotonic()
                if target_ready:
                    result = _inspect_staged(target, expected_count=int(source_entry["sample_count"]))
                    reused = True
                else:
                    assert source is not None
                    result = _convert_one(source, target, identity=identity, rows_per_chunk=rows_per_chunk)
                    reused = False
                    if source_work_root is not None and source.parent == source_work_root:
                        source.unlink()
                result["shard_id"] = shard_id
                result["source_sha256"] = str(source_entry["sha256"])
                staged_batch.append((position, source_entry, result, target, shard_started))
                print(
                    f"[int8-shards] staged {position}/{len(shards)} shard={shard_id} "
                    f"seconds={time.monotonic() - shard_started:.1f} reused={reused}",
                    flush=True,
                )
                source_future = next_future

        if work_root is not None:
            print(f"[int8-shards] batch publish start shards={len(staged_batch)}", flush=True)
        for position, source_entry, result, staged, shard_started in staged_batch:
            shard_id = int(source_entry["shard_id"])
            output = output_root / str(source_entry["path"])
            publish_started = time.monotonic()
            if work_root is not None:
                _publish_staged(
                    staged,
                    output,
                    copy_command=publish_copy_command,
                    chunk_mib=max(1, args.publish_chunk_mib),
                    io_depth=max(1, args.copy_io_depth),
                )
            state["shards"].append(result)
            state["shards"].sort(key=lambda item: int(item["shard_id"]))
            _atomic_json(state_path, state)
            if work_root is not None:
                staged.unlink()
            ratio = int(result["size_bytes"]) / int(source_entry["size_bytes"])
            print(
                f"[int8-shards] committed {position}/{len(shards)} shard={shard_id} "
                f"size_ratio={ratio:.4f} publish_seconds={time.monotonic() - publish_started:.1f} "
                f"total_seconds={time.monotonic() - shard_started:.1f}",
                flush=True,
            )

    final_shards = [item for item in state["shards"] if int(item["shard_id"]) in selected_ids]
    final_shards.sort(key=lambda item: int(item["shard_id"]))
    if len(final_shards) != len(shards):
        raise RuntimeError(f"Conversion incomplete: completed={len(final_shards)} expected={len(shards)}")
    index = pd.read_parquet(source_index_path)
    index = index.loc[index["shard_id"].astype(int).isin(selected_ids)].copy()
    index["cache_identity"] = identity
    index_tmp = output_root / ".index.parquet.tmp"
    index.to_parquet(index_tmp, index=False)
    os.replace(index_tmp, output_root / "index.parquet")
    manifest = {
        **{key: value for key, value in source_manifest.items() if key != "shards"},
        "schema_version": V3_INT8_SHARD_SCHEMA_VERSION,
        "cache_identity": identity,
        "sample_count": int(len(index)),
        "visual_dtype": "int8_per_token_symmetric",
        "visual_scale_dtype": "float16",
        "visual_scale_granularity": "per_token_last_dimension",
        "quantization": QUANTIZATION,
        "source_cache_identity": source_identity,
        "source_manifest_sha256": signature,
        "shards": final_shards,
    }
    _atomic_json(output_root / "manifest.json", manifest)
    source_bytes = sum(int(item["size_bytes"]) for item in shards)
    output_bytes = sum(int(item["size_bytes"]) for item in final_shards)
    print(
        f"[int8-shards] complete shards={len(final_shards)} samples={len(index)} "
        f"size_ratio={output_bytes / source_bytes:.4f} seconds={time.monotonic() - started:.1f} "
        f"output={output_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
