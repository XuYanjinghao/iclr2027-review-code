#!/usr/bin/env python3
"""Join committed V3 visual runs with normalized D324 action sidecars.

The visual safetensors are never copied.  Each committed visual run receives a
small, row-aligned action safetensors file and a training index sidecar.  The
tool is resumable and may follow a concurrently running visual extractor; only
source runs with an atomic commit record are consumed.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import multiprocessing
import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.action_preprocessing import (  # noqa: E402
    action_normalizer_metadata,
    load_action_normalizer_stats,
    resolve_action_normalizer_representation,
)
from dataset.lerobot_dataset import LeRobotDataset  # noqa: E402
from dataset.v3.sharded_records import (  # noqa: E402
    INDEX_COLUMNS,
    V3_ACTION_SHAPE,
    V3_INT8_SHARD_SCHEMA_VERSION,
)
from dataset.vjepa_feature_cache import stable_json_hash  # noqa: E402
from train.common.config import load_config  # noqa: E402


LAYOUT = "factorized_visual_action_v1"
QUANTIZATION = "per_token_symmetric_int8_fp16_scale_v1"
ACTION_SCHEMA = "d324_state_action_camera_v4"
ACTION_REPRESENTATION = "canonical_hand_d324_v1"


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


class ActionProvider:
    """Resolve one visual index row to the exact normalized action window."""

    def __init__(self, config_path: Path, *, dataset_name: str, max_open_tasks: int = 8):
        cfg = load_config(config_path)
        self.cfg = dict(cfg)
        self.data_cfg = dict(cfg.get("data", {}))
        entries = [
            dict(raw) if isinstance(raw, Mapping) else {"path": raw}
            for raw in self.data_cfg.get("dataset_paths", [])
        ]
        matches = [
            entry for entry in entries
            if bool(entry.get("enabled", True))
            and str(entry.get("name", Path(str(entry.get("path", ""))).name)) == str(dataset_name)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Action config must expose exactly one dataset named {dataset_name!r}; "
                f"found={[entry.get('name') for entry in entries]!r}"
            )
        self.entry = matches[0]
        self.dataset_root = Path(str(self.entry["path"])).expanduser().resolve()
        self.dataset_name = str(dataset_name)
        self._task_lookup: dict[str, dict[tuple[int, int], int]] = {}
        self._task_datasets: OrderedDict[str, LeRobotDataset] = OrderedDict()
        self.max_open_tasks = max(1, int(max_open_tasks))
        statistics_path = self.entry.get("statistics_path", self.data_cfg.get("statistics_path"))
        if not statistics_path:
            raise ValueError("Factorized action shards require an explicit action normalizer")
        statistics_path = Path(str(statistics_path)).expanduser()
        if not statistics_path.is_absolute():
            statistics_path = PROJECT_ROOT / statistics_path
        self.preprocess_stats = load_action_normalizer_stats(statistics_path)
        self.normalizer = action_normalizer_metadata(self.preprocess_stats)

    def _open_task(self, task_id: str) -> LeRobotDataset:
        cached = self._task_datasets.get(task_id)
        if cached is not None:
            self._task_datasets.move_to_end(task_id)
            return cached
        task_path = self.dataset_root / task_id
        if not task_path.is_dir():
            raise KeyError(f"Action dataset is missing task {task_id!r}")
        common_cfg = dict(self.cfg.get("common", {}))
        entry = self.entry
        data = self.data_cfg
        dataset = LeRobotDataset(
            dataset_path=str(task_path),
            n_obs_steps=int(data.get("n_obs_steps", 64)),
            min_episode_frames=data.get("min_episode_frames"),
            sparse_sample_rate=int(data.get("sparse_sample_rate", 8)),
            image_size=int(common_cfg.get("image_size", 224)),
            split="train",
            val_ratio=0.0,
            stage="stage1",
            augment=False,
            preprocess_stats=self.preprocess_stats,
            action_normalizer_representation=resolve_action_normalizer_representation(data),
            auto_fit_normalizer=False,
            # Visual extraction covers every committed episode.  Action
            # sidecars must therefore include metadata-val episodes too;
            # train/val filtering here would break physical row alignment.
            disable_episode_split=bool(data.get("disable_episode_split", True)),
            video_decode_threads=int(data.get("video_decode_threads", 1)),
            max_episode_frames=int(data.get("max_episode_frames", 0)),
            max_episode_duration_seconds=float(
                entry.get("max_episode_duration_seconds", data.get("max_episode_duration_seconds", 0.0))
            ),
            include_max_episode_duration=bool(
                entry.get("include_max_episode_duration", data.get("include_max_episode_duration", True))
            ),
            random_crop_long_episodes=False,
            temporal_sampling=dict(data.get("temporal_sampling", {})),
            camera_names=list(entry.get("camera_names", data.get("camera_names", ["first_person"]))),
            visual_feature_cache={"enabled": False},
            required_data_schema=entry.get("required_data_schema", data.get("required_data_schema")),
            max_episodes=int(entry.get("max_train_episodes_per_task", entry.get("max_episodes_per_task", 0))),
            episode_limit_mode=str(entry.get("episode_limit_mode", "first")),
            episode_limit_seed=int(entry.get("episode_limit_seed", 42)),
            source_kind_filter=entry.get("source_kind_filter", data.get("source_kind_filter")),
            require_explicit_action=True,
            load_visual=False,
            lazy_temporal_windows=bool(data.get("lazy_temporal_windows", True)),
        )
        self._task_datasets[task_id] = dataset
        self._task_datasets.move_to_end(task_id)
        while len(self._task_datasets) > self.max_open_tasks:
            evicted, _ = self._task_datasets.popitem(last=False)
            self._task_lookup.pop(evicted, None)
        return dataset

    def _lookup_for_task(self, task_id: str) -> tuple[Any, dict[tuple[int, int], int]]:
        task_dataset = self._open_task(str(task_id))
        lookup = self._task_lookup.get(task_id)
        if lookup is None:
            lookup = {}
            for index, episode in enumerate(task_dataset.episodes):
                key = (int(episode["episode_index"]), int(episode.get("window_start", 0)))
                if key in lookup:
                    raise ValueError(f"Duplicate action window for task={task_id!r} key={key}")
                lookup[key] = index
            self._task_lookup[task_id] = lookup
        return task_dataset, lookup

    def get(self, row: Mapping[str, Any]) -> dict[str, Any]:
        task_id = str(row["task_id"])
        key = (int(row["episode_index"]), int(row["window_start"]))
        task_dataset, lookup = self._lookup_for_task(task_id)
        if key not in lookup:
            raise KeyError(f"Action window is missing for task={task_id!r} key={key}")
        sample = dict(task_dataset[lookup[key]])
        action = torch.as_tensor(sample["demo_action"]).detach().cpu().float().contiguous()
        valid = torch.as_tensor(sample["valid_mask"]).detach().cpu().float().contiguous()
        if tuple(action.shape) != V3_ACTION_SHAPE or tuple(valid.shape) != V3_ACTION_SHAPE:
            raise ValueError(f"Action window must be {V3_ACTION_SHAPE}, got {action.shape}/{valid.shape}")
        if int(sample.get("window_start", row["window_start"])) != int(row["window_start"]):
            raise ValueError(f"Action/visual window_start mismatch for {task_id!r} {key}")
        return {
            "action": action,
            "valid_mask": valid,
            "equivalence_id": sample.get("equivalence_id"),
        }


class FactorizedWriter:
    def __init__(
        self,
        output_root: Path,
        visual_root: Path,
        visual_contract: Mapping[str, Any],
        provider: ActionProvider,
        *,
        skip_invalid_rows: bool = False,
    ):
        self.root = output_root
        self.visual_root = visual_root
        self.visual_contract = dict(visual_contract)
        self.provider = provider
        self.skip_invalid_rows = bool(skip_invalid_rows)
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = "v3_factorized_" + stable_json_hash({
            "visual_cache_identity": self.visual_contract["cache_identity"],
            "action_normalizer": provider.normalizer,
            "layout": LAYOUT,
        }) + "_int8pt_v1"
        self.contract = {
            "schema_version": V3_INT8_SHARD_SCHEMA_VERSION,
            "storage_layout": LAYOUT,
            "cache_identity": self.identity,
            "visual_cache_identity": self.visual_contract["cache_identity"],
            "visual_root": str(self.visual_root),
            "action_root": ".",
            "records_per_shard": int(self.visual_contract["records_per_run"]),
            "visual_dtype": "int8_per_token_symmetric",
            "visual_scale_dtype": "float16",
            "quantization": QUANTIZATION,
            "visual_shape": list(self.visual_contract["visual_shape"]),
            "action_shape": list(V3_ACTION_SHAPE),
            "action_normalizer": provider.normalizer,
        }
        contract_path = self.root / "contract.json"
        if contract_path.is_file():
            existing = json.loads(contract_path.read_text(encoding="utf-8"))
            if existing != self.contract:
                raise ValueError("Factorized shard contract differs from existing output")
        elif any(self.root.iterdir()):
            raise FileExistsError(f"Output is non-empty without contract.json: {self.root}")
        else:
            _atomic_json(contract_path, self.contract)

    def committed_ids(self, *, rebuild_excluded: bool = False) -> set[int]:
        result: set[int] = set()
        for path in sorted((self.root / "commits").glob("run-*.json")):
            item = json.loads(path.read_text(encoding="utf-8"))
            run_id = int(item["shard_id"])
            action_path = self.root / str(item["action_path"])
            index_path = self.root / str(item["index_path"])
            if not action_path.is_file() or not index_path.is_file():
                raise FileNotFoundError(f"Committed factorized run is incomplete: {path}")
            if rebuild_excluded and int(item.get("excluded_sample_count", 0)) > 0:
                continue
            result.add(run_id)
        return result

    def add_visual_commit(self, visual_commit_path: Path) -> None:
        visual = json.loads(visual_commit_path.read_text(encoding="utf-8"))
        run_id = int(visual["run_id"])
        visual_index_path = self.visual_root / str(visual["index_path"])
        frame = pd.read_parquet(visual_index_path).sort_values("row_id").reset_index(drop=True)
        if len(frame) != int(visual["sample_count"]):
            raise ValueError(f"Visual index count mismatch for run {run_id}")
        actions: list[torch.Tensor] = []
        valid_masks: list[torch.Tensor] = []
        output_rows: list[dict[str, Any]] = []
        exclusions: dict[str, dict[str, Any]] = {}
        for row in frame.to_dict(orient="records"):
            try:
                resolved = self.provider.get(row)
            except (FileNotFoundError, KeyError, ValueError) as exc:
                if not self.skip_invalid_rows:
                    raise
                task_id = str(row["task_id"])
                item = exclusions.setdefault(task_id, {"sample_count": 0, "error": str(exc)})
                item["sample_count"] += 1
                actions.append(torch.zeros(V3_ACTION_SHAPE, dtype=torch.float32))
                valid_masks.append(torch.zeros(V3_ACTION_SHAPE, dtype=torch.float32))
                continue
            actions.append(resolved["action"])
            valid_masks.append(resolved["valid_mask"])
            output_rows.append({
                "sample_id": int(row["sample_id"]),
                "source_index": int(row.get("manifest_record_index", -1)),
                "dataset_name": self.provider.dataset_name,
                "task_id": str(row["task_id"]),
                "equivalence_id": resolved["equivalence_id"],
                "episode_index": int(row["episode_index"]),
                "window_start": int(row["window_start"]),
                "window_end": int(row["window_end"]),
                "shard_id": run_id,
                "row_id": int(row["row_id"]),
                "cache_identity": self.identity,
            })

        action_rel = Path("actions") / f"action-run-{run_id:06d}.safetensors"
        index_rel = Path("index") / f"run-{run_id:06d}.parquet"
        action_path = self.root / action_rel
        index_path = self.root / index_rel
        action_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        action_tmp = action_path.with_name(f".{action_path.name}.tmp-{os.getpid()}")
        index_tmp = index_path.with_name(f".{index_path.name}.tmp-{os.getpid()}")
        save_file(
            {"action": torch.stack(actions), "valid_mask": torch.stack(valid_masks)},
            action_tmp,
            metadata={"schema_version": str(V3_INT8_SHARD_SCHEMA_VERSION), "cache_identity": self.identity},
        )
        pd.DataFrame(output_rows, columns=INDEX_COLUMNS).to_parquet(index_tmp, index=False)
        os.replace(action_tmp, action_path)
        os.replace(index_tmp, index_path)
        commit = {
            "shard_id": run_id,
            "sample_count": len(output_rows),
            "visual_sample_count": len(frame),
            "excluded_sample_count": len(frame) - len(output_rows),
            "excluded_tasks": exclusions,
            "visual_path": str(visual["data_path"]),
            "action_path": str(action_rel),
            "index_path": str(index_rel),
            "visual_size_bytes": int(visual["size_bytes"]),
            "action_size_bytes": action_path.stat().st_size,
            "action_sha256": _sha256(action_path),
        }
        _atomic_json(self.root / "commits" / f"run-{run_id:06d}.json", commit)

    def finalize(self) -> dict[str, Any]:
        commits = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((self.root / "commits").glob("run-*.json"))
        ]
        if not commits:
            raise ValueError("Cannot finalize an empty factorized dataset")
        expected = list(range(len(commits)))
        actual = [int(item["shard_id"]) for item in commits]
        if actual != expected:
            raise ValueError(f"Final factorized commits must be contiguous: tail={actual[-8:]}")
        index_tmp = self.root / ".index.parquet.tmp"
        writer: pq.ParquetWriter | None = None
        try:
            for item in commits:
                if int(item["sample_count"]) == 0:
                    continue
                frame = pd.read_parquet(self.root / str(item["index_path"]), columns=list(INDEX_COLUMNS))
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(index_tmp, table.schema, compression="zstd")
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        os.replace(index_tmp, self.root / "index.parquet")
        manifest = {
            **self.contract,
            "sample_count": sum(int(item["sample_count"]) for item in commits),
            "source_sample_count": sum(
                int(item.get("visual_sample_count", item["sample_count"])) for item in commits
            ),
            "excluded_sample_count": sum(int(item.get("excluded_sample_count", 0)) for item in commits),
            "shard_count": sum(int(item["sample_count"]) > 0 for item in commits),
            "shards": [item for item in commits if int(item["sample_count"]) > 0],
        }
        _atomic_json(self.root / "manifest.json", manifest)
        return manifest


_WORKER_WRITER: FactorizedWriter | None = None


def _init_factorized_worker(
    output_root: str,
    visual_root: str,
    visual_contract: Mapping[str, Any],
    action_config: str,
    dataset_name: str,
    skip_invalid_rows: bool,
) -> None:
    global _WORKER_WRITER
    provider = ActionProvider(Path(action_config), dataset_name=dataset_name)
    _WORKER_WRITER = FactorizedWriter(
        Path(output_root), Path(visual_root), visual_contract, provider,
        skip_invalid_rows=skip_invalid_rows,
    )


def _build_visual_commit_worker(visual_commit_path: str) -> int:
    if _WORKER_WRITER is None:
        raise RuntimeError("Factorized shard worker was not initialized")
    path = Path(visual_commit_path)
    _WORKER_WRITER.add_visual_commit(path)
    return int(path.stem.split("-")[-1])


def _task_action_ready(dataset_root: Path, task_id: str) -> bool:
    success_path = dataset_root / task_id / "meta" / "_SUCCESS.json"
    try:
        payload = json.loads(success_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    return (
        payload.get("data_schema") == ACTION_SCHEMA
        and payload.get("representation") == ACTION_REPRESENTATION
        and int(payload.get("success_episodes", -1))
        == int(payload.get("expected_episodes", -2))
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual-root", type=Path, required=True)
    parser.add_argument("--action-config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset-name", default="EgoVerse")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--expected-samples", type=int, default=0)
    parser.add_argument("--max-runs", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--defer-unready-runs",
        action="store_true",
        help=(
            "In follow mode, assemble only runs whose tasks have an atomic "
            "canonical-D324 _SUCCESS marker and retry other runs later."
        ),
    )
    parser.add_argument(
        "--skip-invalid-rows",
        action="store_true",
        help="Write zero placeholders but exclude rows whose D324 action cannot be resolved.",
    )
    parser.add_argument(
        "--rebuild-excluded",
        action="store_true",
        help="Rebuild previously committed runs that excluded invalid action rows.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    visual_root = args.visual_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    visual_contract = json.loads((visual_root / "contract.json").read_text(encoding="utf-8"))
    if str(visual_contract.get("format")) != "vjepa_v3_visual_run_cache":
        raise ValueError("Expected an EgoVerse V3 visual run cache")
    provider = ActionProvider(args.action_config.resolve(), dataset_name=args.dataset_name)
    writer = FactorizedWriter(
        output_root,
        visual_root,
        visual_contract,
        provider,
        skip_invalid_rows=args.skip_invalid_rows,
    )
    lock = (output_root / ".assembly.lock").open("w", encoding="ascii")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(f"pid={os.getpid()}\n")
    lock.flush()
    converted_this_run = 0
    run_tasks: dict[int, tuple[str, ...]] = {}
    ready_tasks: set[str] = set()
    executor = None
    if args.workers > 1 and not args.finalize_only:
        executor = ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_factorized_worker,
            initargs=(
                str(output_root), str(visual_root), visual_contract,
                str(args.action_config.resolve()), str(args.dataset_name),
                bool(args.skip_invalid_rows),
            ),
        )
    try:
        while not args.finalize_only:
            completed = writer.committed_ids(rebuild_excluded=args.rebuild_excluded)
            source_commits = sorted((visual_root / "commits").glob("run-*.json"))
            pending = [path for path in source_commits if int(path.stem.split("-")[-1]) not in completed]
            if args.max_runs > 0:
                pending = pending[: max(0, args.max_runs - converted_this_run)]
            if args.defer_unready_runs:
                ready_paths: list[Path] = []
                for path in pending:
                    run_id = int(path.stem.split("-")[-1])
                    tasks = run_tasks.get(run_id)
                    if tasks is None:
                        commit = json.loads(path.read_text(encoding="utf-8"))
                        frame = pd.read_parquet(
                            visual_root / str(commit["index_path"]),
                            columns=["task_id"],
                        )
                        tasks = tuple(sorted(set(frame["task_id"].astype(str))))
                        run_tasks[run_id] = tasks
                    all_ready = True
                    for task_id in tasks:
                        if task_id not in ready_tasks:
                            if _task_action_ready(provider.dataset_root, task_id):
                                ready_tasks.add(task_id)
                            else:
                                all_ready = False
                    if all_ready:
                        ready_paths.append(path)
                if len(ready_paths) != len(pending):
                    print(
                        f"[factorized-actions] ready_runs={len(ready_paths)} "
                        f"deferred_runs={len(pending) - len(ready_paths)}",
                        flush=True,
                    )
                pending = ready_paths
            if executor is None:
                run_ids = []
                for path in pending:
                    writer.add_visual_commit(path)
                    run_ids.append(int(path.stem.split("-")[-1]))
            else:
                run_ids = executor.map(
                    _build_visual_commit_worker,
                    (str(path) for path in pending),
                    chunksize=1,
                )
            for run_id in run_ids:
                converted_this_run += 1
                completed.add(int(run_id))
                print(
                    f"[factorized-actions] committed run=run-{int(run_id):06d} "
                    f"total={len(completed)} new={converted_this_run}",
                    flush=True,
                )
            if args.max_runs > 0 and converted_this_run >= args.max_runs:
                break
            if args.expected_samples > 0:
                committed_samples = sum(
                    int(item.get("visual_sample_count", item["sample_count"]))
                    for path in (output_root / "commits").glob("run-*.json")
                    for item in [json.loads(path.read_text(encoding="utf-8"))]
                )
                if committed_samples > int(args.expected_samples):
                    raise RuntimeError(
                        f"Committed sample count exceeds expectation: "
                        f"committed={committed_samples} expected={args.expected_samples}"
                    )
                if committed_samples == int(args.expected_samples):
                    break
            if not args.follow:
                break
            time.sleep(max(1.0, float(args.poll_seconds)))
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    if args.finalize or args.finalize_only:
        if args.expected_samples <= 0:
            raise ValueError("--finalize requires --expected-samples to prevent a partial manifest")
        committed_samples = sum(
            int(item.get("visual_sample_count", item["sample_count"]))
            for path in (output_root / "commits").glob("run-*.json")
            for item in [json.loads(path.read_text(encoding="utf-8"))]
        )
        if committed_samples != int(args.expected_samples):
            raise RuntimeError(
                f"Refusing partial finalization: committed={committed_samples} "
                f"expected={args.expected_samples}"
            )
        manifest = writer.finalize()
        print(json.dumps({
            "output": str(output_root),
            "sample_count": manifest["sample_count"],
            "source_sample_count": manifest["source_sample_count"],
            "excluded_sample_count": manifest["excluded_sample_count"],
            "shard_count": manifest["shard_count"],
            "cache_identity": manifest["cache_identity"],
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
