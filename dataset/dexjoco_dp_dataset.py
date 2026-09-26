"""Actor-only raw-RGB dataset adapter for the isolated DexJoCo DP baseline."""

from __future__ import annotations

from collections import OrderedDict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List
import uuid

import numpy as np
import torch

from dataset.lerobot_dataset import _read_parquet_episode
from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset


class DexJoCoDPDataset(Stage2CrossCombinationDataset):
    """Reuse action windows while guaranteeing that no intent demo is loaded.

    The parent dataset owns the tested DexJoCo indexing and D324 normalization.
    This adapter replaces its intent load with a one-element dummy and exposes
    only actor observation history to the DP collator.  With feature caches
    disabled, ``actor_vision_features`` contains raw RGB rather than V-JEPA or
    DINO features.
    """

    def __init__(self, *args: Any, dp_state_cache_size: int = 16, **kwargs: Any) -> None:
        # This cache contains only D324 state/action arrays, never RGB frames.
        # It is process-local after DataLoader forks and deliberately separate
        # from the parent's full-episode cache.
        self.dp_state_cache_size = max(0, int(dp_state_cache_size))
        self._dp_state_cache: "OrderedDict[int, Dict[str, torch.Tensor]]" = OrderedDict()
        self._dp_replay_cache_dir: Path | None = None
        self._dp_replay_arrays: Dict[str, np.ndarray] | None = None
        self._dp_episode_offsets: np.ndarray | None = None
        kwargs.setdefault("summary_mode", "actor_only_dp")
        super().__init__(*args, **kwargs)

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        # Every worker opens its own read-only mmap handles. Passing live mmap
        # objects through spawn is both expensive and unnecessary.
        state["_dp_replay_arrays"] = None
        return state

    def _replay_signature(self) -> str:
        episodes = []
        for episode in self.episodes:
            lerobot_ds = episode["lerobot_ds"]
            source = lerobot_ds.episodes[int(episode["local_ep_idx"])]
            parquet = Path(source["parquet_file"])
            episode_index = int(source["episode_index"])
            files = [parquet]
            files.extend(
                Path(lerobot_ds.dataset_path)
                / "videos"
                / "chunk-000"
                / f"observation.images.{camera}"
                / f"file-{episode_index:06d}.mp4"
                for camera in self.camera_names
            )
            file_stats = []
            for path in files:
                stat = path.stat()
                file_stats.append((str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns)))
            episodes.append(
                {
                    "episode_index": episode_index,
                    "num_frames": int(episode["num_frames"]),
                    "files": file_stats,
                }
            )
        payload = {
            "format": "dexjoco_dp_replay_mmap_v1",
            "image_size": int(self.image_size),
            "camera_names": list(self.camera_names),
            "episodes": episodes,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _manifest_is_valid(cache_dir: Path, signature: str) -> bool:
        manifest_path = cache_dir / "manifest.json"
        if not manifest_path.is_file():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        required = (
            "images.npy",
            "states.npy",
            "state_masks.npy",
            "actions.npy",
            "action_masks.npy",
            "episode_offsets.npy",
        )
        return (
            manifest.get("format") == "dexjoco_dp_replay_mmap_v1"
            and manifest.get("signature") == signature
            and all((cache_dir / name).is_file() for name in required)
        )

    def prepare_replay_cache(self, cache_dir: str | Path, *, rebuild: bool = False) -> Path:
        """Materialize an official-DP-style contiguous replay buffer once.

        Training workers only mmap and slice these arrays. MP4/parquet decoding
        happens here, before the model and CUDA context are created.
        """
        cache_dir = Path(cache_dir).expanduser().resolve()
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        signature = self._replay_signature()
        lock_path = cache_dir.parent / f".{cache_dir.name}.lock"
        with lock_path.open("a+") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            if not rebuild and self._manifest_is_valid(cache_dir, signature):
                print(f"✅ 使用 DexJoCo DP replay cache: {cache_dir}", flush=True)
            else:
                tmp_dir = cache_dir.parent / f".{cache_dir.name}.building-{uuid.uuid4().hex}"
                tmp_dir.mkdir(parents=False, exist_ok=False)
                try:
                    lengths = np.asarray(
                        [int(episode["num_frames"]) for episode in self.episodes],
                        dtype=np.int64,
                    )
                    offsets = np.concatenate(
                        [np.zeros(1, dtype=np.int64), np.cumsum(lengths, dtype=np.int64)]
                    )
                    total = int(offsets[-1])
                    views = len(self.camera_names)
                    arrays = {
                        "images": np.lib.format.open_memmap(
                            tmp_dir / "images.npy",
                            mode="w+",
                            dtype=np.uint8,
                            shape=(total, views, 3, self.image_size, self.image_size),
                        ),
                        "states": np.lib.format.open_memmap(
                            tmp_dir / "states.npy", mode="w+", dtype=np.float32, shape=(total, 324)
                        ),
                        "state_masks": np.lib.format.open_memmap(
                            tmp_dir / "state_masks.npy", mode="w+", dtype=np.float32, shape=(total, 324)
                        ),
                        "actions": np.lib.format.open_memmap(
                            tmp_dir / "actions.npy", mode="w+", dtype=np.float32, shape=(total, 324)
                        ),
                        "action_masks": np.lib.format.open_memmap(
                            tmp_dir / "action_masks.npy", mode="w+", dtype=np.float32, shape=(total, 324)
                        ),
                    }
                    print(
                        f"⏳ 构建 DexJoCo DP replay cache: episodes={len(self.episodes)}, "
                        f"frames={total}, path={cache_dir}",
                        flush=True,
                    )
                    for ep_idx, episode in enumerate(self.episodes):
                        lerobot_ds = episode["lerobot_ds"]
                        local_ep_idx = int(episode["local_ep_idx"])
                        source = lerobot_ds.episodes[local_ep_idx]
                        episode_index = int(source["episode_index"])
                        ep_df = _read_parquet_episode(source["parquet_file"], episode_index)
                        ep_df = ep_df.sort_values("frame_index").reset_index(drop=True)
                        state, state_mask, action, action_mask = (
                            lerobot_ds._extract_state_action_and_valid_masks(
                                ep_df, context=f"DexJoCo DP episode {episode_index}"
                            )
                        )
                        expected = int(lengths[ep_idx])
                        if len(state) != expected:
                            raise ValueError(
                                f"episode {episode_index} metadata/parquet length mismatch: "
                                f"{expected} != {len(state)}"
                            )
                        images, camera_valid = lerobot_ds.load_raw_video_frames(
                            local_ep_idx, list(range(expected))
                        )
                        if not bool(camera_valid.all()):
                            invalid = [
                                name
                                for name, valid in zip(self.camera_names, camera_valid.tolist())
                                if not valid
                            ]
                            raise ValueError(
                                f"episode {episode_index} has invalid DP cameras: {invalid}"
                            )
                        start, end = int(offsets[ep_idx]), int(offsets[ep_idx + 1])
                        arrays["images"][start:end] = images.numpy()
                        arrays["states"][start:end] = state
                        arrays["state_masks"][start:end] = state_mask
                        arrays["actions"][start:end] = action
                        arrays["action_masks"][start:end] = action_mask
                        if (ep_idx + 1) % 10 == 0 or ep_idx + 1 == len(self.episodes):
                            print(
                                f"  replay cache: {ep_idx + 1}/{len(self.episodes)} episodes",
                                flush=True,
                            )
                    for array in arrays.values():
                        array.flush()
                    np.save(tmp_dir / "episode_offsets.npy", offsets, allow_pickle=False)
                    manifest = {
                        "format": "dexjoco_dp_replay_mmap_v1",
                        "signature": signature,
                        "num_episodes": len(self.episodes),
                        "num_frames": total,
                        "camera_names": list(self.camera_names),
                        "image_size": int(self.image_size),
                    }
                    (tmp_dir / "manifest.json").write_text(
                        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                    del arrays
                    if cache_dir.exists():
                        stale = cache_dir.parent / f"{cache_dir.name}.stale-{int(time.time())}"
                        os.replace(cache_dir, stale)
                        print(f"  旧 replay cache 已保留为: {stale}", flush=True)
                    os.replace(tmp_dir, cache_dir)
                    print(f"✅ DexJoCo DP replay cache 构建完成: {cache_dir}", flush=True)
                except BaseException:
                    # Keep an incomplete directory clearly marked and out of
                    # the cache path; a later run can safely build a new one.
                    failed = tmp_dir.with_name(f"{tmp_dir.name}.failed")
                    if tmp_dir.exists():
                        os.replace(tmp_dir, failed)
                    raise
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

        self._dp_replay_cache_dir = cache_dir
        self._dp_replay_arrays = None
        self._dp_episode_offsets = np.load(cache_dir / "episode_offsets.npy", mmap_mode="r")
        return cache_dir

    def _open_replay_arrays(self) -> Dict[str, np.ndarray]:
        if self._dp_replay_cache_dir is None:
            raise RuntimeError("prepare_replay_cache() must run before sampling DexJoCo DP")
        if self._dp_replay_arrays is None:
            self._dp_replay_arrays = {
                name: np.load(self._dp_replay_cache_dir / f"{name}.npy", mmap_mode="r")
                for name in ("images", "states", "state_masks", "actions", "action_masks")
            }
        if self._dp_episode_offsets is None:
            self._dp_episode_offsets = np.load(
                self._dp_replay_cache_dir / "episode_offsets.npy", mmap_mode="r"
            )
        return self._dp_replay_arrays

    def _load_intent_episode(self, ep_idx: int) -> Dict[str, Any]:
        del ep_idx
        action = torch.zeros(1, 324, dtype=torch.float32)
        return {
            "vision": torch.zeros(1, 3, self.image_size, self.image_size),
            "vision_attention_mask": torch.zeros(1, dtype=torch.bool),
            "camera_valid_mask": torch.zeros(1, dtype=torch.bool),
            "action": action,
            "raw_action_abs": action.clone(),
            "action_rel": action.clone(),
            "anchor_state": action[0].clone(),
            "valid_mask": torch.zeros_like(action),
            "preprocess_stats": self.preprocess_stats,
            "normalizer_stats": self.preprocess_stats,
        }

    def _load_dp_episode_state(self, ep_idx: int) -> Dict[str, torch.Tensor]:
        """Load one episode's low-dimensional arrays without decoding video."""
        cached = self._dp_state_cache.get(int(ep_idx))
        if cached is not None:
            self._dp_state_cache.move_to_end(int(ep_idx))
            return cached

        episode = self.episodes[int(ep_idx)]
        lerobot_ds = episode["lerobot_ds"]
        source_episode = lerobot_ds.episodes[int(episode["local_ep_idx"])]
        episode_index = int(source_episode["episode_index"])
        ep_df = _read_parquet_episode(source_episode["parquet_file"], episode_index)
        ep_df = ep_df.sort_values("frame_index").reset_index(drop=True)
        if len(ep_df) == 0:
            raise ValueError(
                f"Episode {episode_index} in {source_episode['parquet_file']} has no frames"
            )
        state, state_mask, action, action_mask = lerobot_ds._extract_state_action_and_valid_masks(
            ep_df,
            context=f"DexJoCo DP episode {episode_index}",
        )
        result = {
            "raw_state_abs": torch.from_numpy(state.copy()),
            "state_valid_mask": torch.from_numpy(state_mask.copy()),
            "raw_action_abs": torch.from_numpy(action.copy()),
            "action_valid_mask": torch.from_numpy(action_mask.copy()),
        }
        if self.dp_state_cache_size > 0:
            self._dp_state_cache[int(ep_idx)] = result
            self._dp_state_cache.move_to_end(int(ep_idx))
            while len(self._dp_state_cache) > self.dp_state_cache_size:
                self._dp_state_cache.popitem(last=False)
        return result

    def _load_actor_episode(self, ep_idx: int, start_idx: int | None = None) -> Dict[str, Any]:
        """Load exactly To RGB frames and Tp D324 actions for one DP sample.

        The inherited Stage-2 implementation materializes RGB from MP4 during
        training. This override only slices the prebuilt contiguous replay
        mmap, matching the data path used by the official DP SequenceSampler.
        """
        episode = self.episodes[int(ep_idx)]
        lerobot_ds = episode["lerobot_ds"]
        arrays = self._open_replay_arrays()
        assert self._dp_episode_offsets is not None
        episode_offset = int(self._dp_episode_offsets[int(ep_idx)])
        episode_end = int(self._dp_episode_offsets[int(ep_idx) + 1])
        total_frames = episode_end - episode_offset
        if total_frames <= 0:
            raise ValueError(f"DexJoCo DP episode {ep_idx} has no action frames")

        max_start = max(0, total_frames - self.pred_horizon)
        if start_idx is None:
            start_idx = random.randint(0, max_start) if max_start else 0
        else:
            start_idx = min(max(int(start_idx), 0), max_start)

        history_indices, history_validity = self._history_frame_indices(start_idx)
        replay_history_indices = np.asarray(history_indices, dtype=np.int64) + episode_offset
        images = torch.from_numpy(np.asarray(arrays["images"][replay_history_indices]).copy())
        camera_valid_mask = torch.ones(len(self.camera_names), dtype=torch.bool)
        history_valid = torch.as_tensor(history_validity, dtype=torch.bool)
        if not bool(history_valid.all()):
            images = images.clone()
            images[~history_valid] = 0

        proprio_raw_abs = torch.from_numpy(
            np.asarray(arrays["states"][replay_history_indices]).copy()
        )
        proprio_valid_mask = torch.from_numpy(
            np.asarray(arrays["state_masks"][replay_history_indices]).copy()
        )
        proprio_raw_abs[~history_valid] = 0
        proprio_valid_mask[~history_valid] = 0
        anchor_state = torch.from_numpy(
            np.asarray(arrays["states"][episode_offset + start_idx]).copy()
        )
        state_stats = lerobot_ds.state_preprocess_stats
        proprio_processed = self._process_action_tensors(
            proprio_raw_abs,
            proprio_valid_mask,
            state_stats,
            anchor_state=anchor_state,
        )

        action_end = start_idx + self.pred_horizon
        global_action_start = episode_offset + start_idx
        global_action_end = min(episode_offset + action_end, episode_end)
        action_gt_raw_abs = torch.from_numpy(
            np.asarray(arrays["actions"][global_action_start:global_action_end]).copy()
        )
        action_gt_valid_mask = torch.from_numpy(
            np.asarray(arrays["action_masks"][global_action_start:global_action_end]).copy()
        )
        if action_gt_raw_abs.shape[0] < self.pred_horizon:
            available = int(action_gt_raw_abs.shape[0])
            pad = self.pred_horizon - available
            last = (
                action_gt_raw_abs[-1:]
                if available
                else torch.from_numpy(np.asarray(arrays["actions"][episode_end - 1:episode_end]).copy())
            )
            action_gt_raw_abs = torch.cat([action_gt_raw_abs, last.expand(pad, -1)], dim=0)
            action_gt_valid_mask = torch.cat(
                [
                    action_gt_valid_mask,
                    torch.zeros(pad, action_gt_valid_mask.shape[-1], dtype=action_gt_valid_mask.dtype),
                ],
                dim=0,
            )
        action_stats = lerobot_ds.preprocess_stats
        target_processed = self._process_action_tensors(
            action_gt_raw_abs,
            action_gt_valid_mask,
            action_stats,
            anchor_state=anchor_state,
        )

        return {
            "vision": images,
            "vision_attention_mask": history_valid,
            "camera_valid_mask": camera_valid_mask,
            "proprio": proprio_processed["action_norm"],
            "proprio_raw_abs": proprio_raw_abs,
            "proprio_rel": proprio_processed["action_rel"],
            "proprio_valid_mask": proprio_valid_mask,
            "action_gt": target_processed["action_norm"],
            "action_gt_raw_abs": action_gt_raw_abs,
            "action_gt_rel": target_processed["action_rel"],
            "action_gt_camera_delta": torch.zeros_like(action_gt_raw_abs),
            "action_gt_valid_mask": target_processed["valid_mask"],
            "target_vision": None,
            "target_vision_attention_mask": None,
            "anchor_state": anchor_state,
            "start_idx": start_idx,
            "visual_frame_t": start_idx,
            "visual_start_t": history_indices[0],
            "action_start_t": start_idx,
            "action_end_t": action_end - 1,
            "preprocess_stats": action_stats,
            "normalizer_stats": action_stats,
            "state_preprocess_stats": state_stats,
            "state_normalizer_stats": state_stats,
            "data_schema": lerobot_ds.meta_info.get("data_schema"),
        }


class DexJoCoDPDataCollator:
    """Collate only the observation/action fields consumed by Diffusion Policy."""

    def __call__(self, instances: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not instances:
            raise ValueError("cannot collate an empty batch")
        images = torch.stack([sample["actor_vision_features"] for sample in instances])
        proprio = torch.stack([sample["actor_proprio"] for sample in instances])
        proprio_mask = torch.stack([sample["actor_valid_mask"] for sample in instances])
        action = torch.stack([sample["action_gt"] for sample in instances])
        action_mask = torch.stack([sample["action_gt_valid_mask"] for sample in instances])
        return {
            "images": images,
            "proprio": proprio,
            "proprio_valid_mask": proprio_mask,
            "action": action,
            "action_valid_mask": action_mask,
            "task_id": [sample.get("raw_task_id", sample.get("task_id")) for sample in instances],
        }
