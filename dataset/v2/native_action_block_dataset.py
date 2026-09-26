"""Fixed-duration Stage-1 samples in universal five-finger raw52 space."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
from torch.utils.data import Dataset

from dataset.universal_raw52 import (
    RAW52_DIM,
    d324_to_universal_raw52,
    fit_universal_raw52_stats,
    normalize_universal_raw52,
)
from dataset.native_action_cache import NativeActionCache


def _canonical_native_stats(raw: Mapping[str, Any], *, path: Path | None = None) -> dict[str, Any]:
    stats = dict(raw)
    expected_metadata = {
        "representation": "universal_raw52_v1",
        "normalization": "quantile",
        "semantic_field": "action",
    }
    for key, expected in expected_metadata.items():
        actual = stats.get(key)
        if actual is not None and str(actual) != expected:
            location = f" in {path}" if path is not None else ""
            raise ValueError(
                f"universal raw52 normalizer{location} has {key}={actual!r}; "
                f"expected {expected!r}"
            )
    for key in ("action_dim", "dim"):
        actual = stats.get(key)
        if actual is not None and int(actual) != RAW52_DIM:
            location = f" in {path}" if path is not None else ""
            raise ValueError(
                f"universal raw52 normalizer{location} has {key}={actual}; expected {RAW52_DIM}"
            )
    q01 = np.asarray(stats.get("q01", stats.get("action_q01")), dtype=np.float32)
    q99 = np.asarray(stats.get("q99", stats.get("action_q99")), dtype=np.float32)
    if q01.shape != (RAW52_DIM,) or q99.shape != (RAW52_DIM,):
        raise ValueError(
            f"universal raw52 normalizer must contain {RAW52_DIM}-D quantiles, "
            f"got {q01.shape}/{q99.shape}"
        )
    stats.update(
        {
            "statistics_version": "universal_raw52_quantile_v1",
            "representation": "universal_raw52_v1",
            "normalization": "quantile",
            "semantic_field": "action",
            "action_dim": RAW52_DIM,
            "dim": RAW52_DIM,
            "q01": q01,
            "q99": q99,
            "action_q01": q01,
            "action_q99": q99,
        }
    )
    if path is not None:
        stats["statistics_path"] = str(path)
    return stats


def _jsonable(stats: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in stats.items()
        if key != "statistics_path"
    }


class DexJoCoNativeActionBlockDataset(Dataset):
    """Convert a fixed 30-step D324 window to normalized universal raw52.

    The wrapped loader remains responsible for selecting a temporally aligned
    action/video window.  This adapter changes only the action representation
    and exposes the native statistics as the checkpoint's normalizer contract.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        statistics_path: str | Path | None = None,
        statistics_paths: Mapping[str, str | Path] | None = None,
        split: str,
        auto_fit: bool = False,
        max_samples: int = 200_000,
        samples_per_episode: int = 8,
        seed: int = 0,
        allegro_model_path: str | None = None,
        native_action_cache_path: str | Path | None = None,
        require_native_action_cache: bool = False,
    ) -> None:
        self.dataset = dataset
        self.split = str(split)
        self.allegro_model_path = allegro_model_path
        self.native_action_cache = (
            NativeActionCache(native_action_cache_path)
            if native_action_cache_path
            else None
        )
        self.require_native_action_cache = bool(require_native_action_cache)
        dataset_names = list(getattr(dataset, "dataset_names", ["DexJoCo"]))
        configured_paths = {
            str(name): Path(path).expanduser().resolve()
            for name, path in dict(statistics_paths or {}).items()
        }
        if configured_paths:
            missing_names = sorted(set(dataset_names) - set(configured_paths))
            unexpected_names = sorted(set(configured_paths) - set(dataset_names))
            if missing_names or unexpected_names:
                raise ValueError(
                    "universal raw52 normalizer dataset names do not match loader sources: "
                    f"missing={missing_names}, unexpected={unexpected_names}"
                )
        else:
            if statistics_path is None:
                raise ValueError("universal raw52 requires statistics_path or statistics_paths")
            shared_path = Path(statistics_path).expanduser().resolve()
            configured_paths = {name: shared_path for name in dataset_names}

        source_datasets = list(getattr(dataset, "datasets", [dataset]))
        if len(source_datasets) != len(dataset_names):
            raise ValueError(
                "universal raw52 source dataset/name count mismatch: "
                f"datasets={len(source_datasets)}, names={len(dataset_names)}"
            )
        stats_by_dataset: dict[str, dict[str, Any]] = {}
        for source_index, (dataset_name, source_dataset) in enumerate(
            zip(dataset_names, source_datasets)
        ):
            path = configured_paths[dataset_name]
            if path.is_file():
                stats = _canonical_native_stats(
                    json.loads(path.read_text(encoding="utf-8")),
                    path=path,
                )
            elif auto_fit and self.split == "train":
                stats = self._fit_stats(
                    source_dataset,
                    dataset_name=dataset_name,
                    max_samples=max_samples,
                    samples_per_episode=samples_per_episode,
                    seed=seed + source_index,
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(_jsonable(stats), indent=2), encoding="utf-8")
                stats["statistics_path"] = str(path)
            else:
                raise FileNotFoundError(
                    f"universal raw52 normalizer does not exist for {dataset_name}: {path}. "
                    "Build the train loader once with data.auto_fit_native_normalizer=true."
                )
            if int(stats.get("prediction_horizon", 30)) != 30:
                raise ValueError(
                    f"{dataset_name} universal raw52 normalizer prediction_horizon must be 30, "
                    f"got {stats.get('prediction_horizon')}"
                )
            stats_by_dataset[dataset_name] = stats

        self.statistics_paths = configured_paths
        self.statistics_path = next(iter(configured_paths.values()))
        self.preprocess_stats_by_dataset = stats_by_dataset
        self.preprocess_stats = (
            next(iter(stats_by_dataset.values())) if len(stats_by_dataset) == 1 else None
        )

    def _fit_stats(
        self,
        source_dataset: Dataset,
        *,
        dataset_name: str,
        max_samples: int,
        samples_per_episode: int,
        seed: int,
    ) -> dict[str, Any]:
        max_samples = max(1, int(max_samples))
        rng = np.random.default_rng(seed)
        # Sample every episode before the relatively expensive D324 -> raw44
        # inversion.  The per-episode cap prevents long trajectories/tasks from
        # dominating both startup cost and the quantiles.
        per_episode_cap = min(max(1, int(samples_per_episode)), max_samples)
        action_blocks: list[np.ndarray] = []
        mask_blocks: list[np.ndarray] = []
        max_episodes = max(1, math.ceil(max_samples / per_episode_cap))
        episode_count = 0
        for d324, d324_mask in self._sample_raw_episode_blocks(
            source_dataset,
            max_episodes=max_episodes,
            rng=rng,
        ):
            episode_count += 1
            d324 = np.asarray(d324)
            d324_mask = np.asarray(d324_mask)
            valid_indices = np.flatnonzero(np.any(d324_mask > 0.5, axis=1))
            if valid_indices.size == 0:
                continue
            if valid_indices.size > per_episode_cap:
                valid_indices = np.sort(
                    rng.choice(valid_indices, size=per_episode_cap, replace=False)
                )
            action, mask = d324_to_universal_raw52(
                d324[valid_indices],
                d324_mask[valid_indices],
                dataset_name=dataset_name,
                allegro_model_path=self.allegro_model_path,
            )
            valid_rows = np.any(mask > 0.5, axis=1)
            if np.any(valid_rows):
                action_blocks.append(action[valid_rows])
                mask_blocks.append(mask[valid_rows])
            if episode_count % 100 == 0:
                sampled_count = sum(len(block) for block in action_blocks)
                print(
                    f"  {dataset_name} universal raw52 normalizer: {episode_count} episodes, "
                    f"{sampled_count} sampled frames",
                    flush=True,
                )
        if not action_blocks:
            raise RuntimeError(
                f"cannot fit universal raw52 normalizer for {dataset_name}: no valid actions"
            )
        sampled_actions = np.concatenate(action_blocks, axis=0)
        sampled_masks = np.concatenate(mask_blocks, axis=0)
        if len(sampled_actions) > max_samples:
            selected = np.sort(
                rng.choice(len(sampled_actions), size=max_samples, replace=False)
            )
            sampled_actions = sampled_actions[selected]
            sampled_masks = sampled_masks[selected]
        stats = fit_universal_raw52_stats(
            sampled_actions, sampled_masks, semantic_field="action"
        )
        stats.update(
            {
                "representation": "universal_raw52_v1",
                "normalization": "quantile",
                "semantic_field": "action",
                "dataset_split": self.split,
                "source_fps": 30.0,
                "action_fps": 30.0,
                "video_fps": 4.0,
                "prediction_horizon": 30,
                "dataset_name": str(dataset_name),
            }
        )
        return _canonical_native_stats(stats)

    @staticmethod
    def _sample_raw_episode_blocks(
        source_dataset: Dataset,
        *,
        max_episodes: int,
        rng: np.random.Generator,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Uniformly sample physical episodes before running expensive D324 IK."""
        episode_refs: list[tuple[Any, Mapping[str, Any]]] = []

        def collect(dataset: Any) -> None:
            task_datasets = getattr(dataset, "task_datasets", None)
            if isinstance(task_datasets, Mapping):
                for child in task_datasets.values():
                    collect(child)
                return
            child_datasets = getattr(dataset, "datasets", None)
            if child_datasets is not None:
                for child in child_datasets:
                    collect(child)
                return
            loader = getattr(dataset, "load_raw_action_episode", None)
            if not callable(loader):
                loader = getattr(dataset, "_load_action_and_valid_mask", None)
            episodes = getattr(dataset, "source_episodes", None)
            if callable(loader) and episodes is not None:
                episode_refs.extend((dataset, episode) for episode in episodes)

        collect(source_dataset)
        if episode_refs:
            sample_count = min(int(max_episodes), len(episode_refs))
            selected = rng.choice(len(episode_refs), size=sample_count, replace=False)
            sampled_refs = [episode_refs[int(index)] for index in selected.tolist()]
            sampled_refs.sort(
                key=lambda item: (
                    str(getattr(item[0], "dataset_path", "")),
                    str(item[1].get("parquet_file", "")),
                    int(item[1].get("episode_index", -1)),
                )
            )
            shard_counts: dict[tuple[int, str], int] = {}
            for dataset, episode in sampled_refs:
                shard_key = (id(dataset), str(episode.get("parquet_file", "")))
                shard_counts[shard_key] = shard_counts.get(shard_key, 0) + 1
            for dataset, episode in sampled_refs:
                episode_loader = getattr(dataset, "load_raw_action_episode", None)
                shard_key = (id(dataset), str(episode.get("parquet_file", "")))
                use_whole_shard_cache = shard_counts.get(shard_key, 0) >= 64
                if callable(episode_loader) and not use_whole_shard_cache:
                    yield episode_loader(episode)
                else:
                    yield dataset._load_action_and_valid_mask(episode)
            return

        raw_blocks = getattr(source_dataset, "iter_raw_action_blocks", None)
        if raw_blocks is None:
            raise TypeError(
                "wrapped Stage-1 dataset must expose physical source_episodes or "
                "iter_raw_action_blocks()"
            )
        for index, block in enumerate(raw_blocks()):
            if index >= int(max_episodes):
                break
            yield block

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset[index]
        dataset_name = str(sample.get("dataset_name", ""))
        if dataset_name not in self.preprocess_stats_by_dataset:
            raise KeyError(
                f"universal raw52 sample has unknown dataset_name={dataset_name!r}; "
                f"known={sorted(self.preprocess_stats_by_dataset)}"
            )
        stats = self.preprocess_stats_by_dataset[dataset_name]
        cache_key = (
            dataset_name,
            str(sample.get("task_id", "")),
            int(sample.get("episode_index", -1)),
        )
        cached = (
            self.native_action_cache.get(
                cache_key, window_start=int(sample.get("window_start", 0))
            )
            if self.native_action_cache is not None
            else None
        )
        if cached is None:
            if self.require_native_action_cache:
                raise KeyError(f"native action cache miss: {cache_key}")
            raw52, mask52 = d324_to_universal_raw52(
                sample["raw_action_abs"].detach().cpu().numpy(),
                sample["valid_mask"].detach().cpu().numpy(),
                dataset_name=dataset_name,
                allegro_model_path=self.allegro_model_path,
            )
            sample["native_action_cache_hit"] = False
        else:
            raw52, mask52 = cached
            sample["native_action_cache_hit"] = True
        if raw52.shape != (30, RAW52_DIM):
            raise ValueError(
                f"universal action-block sample must be [30,{RAW52_DIM}], got {raw52.shape}; "
                "check temporal_sampling.window_action_frames/action_fps."
            )
        normalized = normalize_universal_raw52(raw52, stats)
        sample["demo_action"] = sample["action_norm"] = np_to_tensor(normalized)
        sample["raw_action_abs"] = np_to_tensor(raw52)
        sample["action_rel"] = np_to_tensor(normalized)
        sample["valid_mask"] = np_to_tensor(mask52)
        sample["normalizer_stats"] = stats
        return sample

    def get_episode_lengths(self):
        return [30] * len(self)

    def get_sample_length_records(self):
        records = getattr(self.dataset, "get_sample_length_records", lambda: [])()
        for record in records:
            record["action_frames"] = 30
            record["video_frames"] = 4
        return records


def np_to_tensor(value: np.ndarray):
    import torch

    return torch.from_numpy(np.asarray(value, dtype=np.float32).copy())
