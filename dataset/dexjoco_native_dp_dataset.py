"""Native raw46/raw44 view over the existing D324 DexJoCo replay cache."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from dataset.action_preprocessing import (
    load_action_normalizer_stats,
    require_action_normalizer_stats,
)
from dataset.dexjoco_dp_dataset import DexJoCoDPDataset
from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset
from dataset.dexjoco_native import (
    d324_to_native_action,
    d324_to_native_state,
    fit_native_quantile_stats,
    normalize_native,
)


class DexJoCoNativeDPDataset(DexJoCoDPDataset):
    def prepare_native_replay_cache(
        self,
        d324_cache_dir: str | Path,
        native_cache_dir: str | Path,
        *,
        rebuild: bool = False,
        allegro_model_path: str | None = None,
    ) -> Path:
        self.prepare_replay_cache(d324_cache_dir, rebuild=False)
        target = Path(native_cache_dir).expanduser().resolve()
        source_manifest = json.loads(
            (Path(d324_cache_dir).expanduser().resolve() / "manifest.json").read_text(encoding="utf-8")
        )
        source_signature = str(source_manifest.get("signature", ""))
        manifest_path = target / "manifest.json"
        if not rebuild and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("format") == "dexjoco_native_replay_v1"
                and manifest.get("source_d324_signature") == source_signature
            ):
                self._native_cache_dir = target
                return target
        target.mkdir(parents=True, exist_ok=True)
        arrays = self._open_replay_arrays()
        offsets = np.asarray(self._dp_episode_offsets)
        count = len(arrays["actions"])
        native_states = np.lib.format.open_memmap(target / "states.npy", mode="w+", dtype=np.float32, shape=(count, 46))
        native_state_masks = np.lib.format.open_memmap(target / "state_masks.npy", mode="w+", dtype=np.float32, shape=(count, 46))
        native_actions = np.lib.format.open_memmap(target / "actions.npy", mode="w+", dtype=np.float32, shape=(count, 44))
        native_action_masks = np.lib.format.open_memmap(target / "action_masks.npy", mode="w+", dtype=np.float32, shape=(count, 44))
        for episode in range(len(offsets) - 1):
            start, end = int(offsets[episode]), int(offsets[episode + 1])
            state, state_mask = d324_to_native_state(
                arrays["states"][start:end], arrays["state_masks"][start:end], allegro_model_path=allegro_model_path
            )
            action, action_mask = d324_to_native_action(
                arrays["actions"][start:end], arrays["action_masks"][start:end], allegro_model_path=allegro_model_path
            )
            native_states[start:end], native_state_masks[start:end] = state, state_mask
            native_actions[start:end], native_action_masks[start:end] = action, action_mask
            if (episode + 1) % 10 == 0 or episode + 1 == len(offsets) - 1:
                print(f"  native raw46/raw44 extraction: {episode + 1}/{len(offsets) - 1} episodes", flush=True)
        for item in (native_states, native_state_masks, native_actions, native_action_masks):
            item.flush()
        action_stats = fit_native_quantile_stats(native_actions, native_action_masks, semantic_field="action")
        state_stats = fit_native_quantile_stats(native_states, native_state_masks, semantic_field="state")
        (target / "action_normalizer.json").write_text(json.dumps(action_stats, indent=2), encoding="utf-8")
        (target / "state_normalizer.json").write_text(json.dumps(state_stats, indent=2), encoding="utf-8")
        manifest_path.write_text(json.dumps({"format": "dexjoco_native_replay_v1", "source_d324_signature": source_signature, "num_frames": count, "state_dim": 46, "action_dim": 44}, indent=2), encoding="utf-8")
        self._native_cache_dir = target
        self._native_arrays = None
        return target

    def __getstate__(self):
        state = super().__getstate__()
        state["_native_arrays"] = None
        return state

    def _open_native_arrays(self):
        if not hasattr(self, "_native_cache_dir"):
            raise RuntimeError("prepare_native_replay_cache() must run before sampling")
        if getattr(self, "_native_arrays", None) is None:
            self._native_arrays = {
                name: np.load(self._native_cache_dir / f"{name}.npy", mmap_mode="r")
                for name in ("states", "state_masks", "actions", "action_masks")
            }
            self._native_action_stats = json.loads((self._native_cache_dir / "action_normalizer.json").read_text())
            self._native_state_stats = json.loads((self._native_cache_dir / "state_normalizer.json").read_text())
        return self._native_arrays

    def _load_actor_episode(self, ep_idx: int, start_idx: int | None = None) -> Dict[str, Any]:
        sample = super()._load_actor_episode(ep_idx, start_idx)
        arrays = self._open_native_arrays()
        offset = int(self._dp_episode_offsets[int(ep_idx)])
        end = int(self._dp_episode_offsets[int(ep_idx) + 1])
        start_idx = int(sample["start_idx"])
        history_indices, history_validity = self._history_frame_indices(start_idx)
        history = np.asarray(history_indices, dtype=np.int64) + offset
        proprio = np.asarray(arrays["states"][history]).copy()
        proprio_mask = np.asarray(arrays["state_masks"][history]).copy()
        history_valid = np.asarray(history_validity, dtype=bool)
        proprio[~history_valid], proprio_mask[~history_valid] = 0, 0
        action_end = min(offset + start_idx + self.pred_horizon, end)
        action = np.asarray(arrays["actions"][offset + start_idx:action_end]).copy()
        action_mask = np.asarray(arrays["action_masks"][offset + start_idx:action_end]).copy()
        if len(action) < self.pred_horizon:
            pad = self.pred_horizon - len(action)
            action = np.concatenate([action, np.repeat(action[-1:], pad, axis=0)], axis=0)
            action_mask = np.concatenate([action_mask, np.zeros((pad, 44), dtype=np.float32)], axis=0)
        sample.update({
            "proprio": torch.from_numpy(normalize_native(proprio, self._native_state_stats)),
            "proprio_valid_mask": torch.from_numpy(proprio_mask),
            "action_gt": torch.from_numpy(normalize_native(action, self._native_action_stats)),
            "action_gt_valid_mask": torch.from_numpy(action_mask),
        })
        return sample


class DexJoCoNativeDPDataCollator:
    def __call__(self, instances: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = {
            "images": torch.stack([x["actor_vision_features"] for x in instances]),
            "proprio": torch.stack([x["actor_proprio"] for x in instances]),
            "proprio_valid_mask": torch.stack([x["actor_valid_mask"] for x in instances]),
            "action": torch.stack([x["action_gt"] for x in instances]),
            "action_valid_mask": torch.stack([x["action_gt_valid_mask"] for x in instances]),
        }
        if "decoded_action_gt" in instances[0]:
            batch["decoded_action"] = torch.stack([x["decoded_action_gt"] for x in instances])
            batch["decoded_action_valid_mask"] = torch.stack(
                [x["decoded_action_gt_valid_mask"] for x in instances]
            )
        return batch


class DexJoCoIntentActorNativeActionDataset(DexJoCoNativeDPDataset):
    """V2 intent/actor samples with a native raw44 action target.

    Unlike :class:`DexJoCoNativeDPDataset`, this view deliberately leaves the
    actor branch untouched (normalized D324 proprio/fused tokens).  Only the
    future action target is replaced.  This is the data contract required by
    the intent+actor-conditioned native-action DP-T ablation.
    """

    NATIVE_CACHE_VERSION = "dexjoco_v2_native_action_v1"

    def prepare_v2_native_action_cache(
        self,
        cache_dir: str | Path,
        *,
        prediction_horizon: int,
        rebuild: bool = False,
        allegro_model_path: str | None = None,
    ) -> Path:
        target = Path(cache_dir).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        signature_payload = {
            "version": self.NATIVE_CACHE_VERSION,
            "episodes": [
                {
                    "dataset": str(ep.get("dataset_name", "")),
                    "task": str(ep.get("raw_task_id", ep.get("task_id", ""))),
                    "local_episode": int(ep.get("local_ep_idx", -1)),
                }
                for ep in self.episodes
            ],
            "temporal_sampling": self.temporal_sampling,
        }
        signature = hashlib.sha256(
            json.dumps(signature_payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        manifest_path = target / "manifest.json"
        if not rebuild and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("format") == self.NATIVE_CACHE_VERSION
                and manifest.get("signature") == signature
                and int(manifest.get("num_episodes", -1)) == len(self.episodes)
            ):
                self._attach_v2_native_action_cache(target, prediction_horizon)
                return target

        episode_actions: list[np.ndarray] = []
        episode_masks: list[np.ndarray] = []
        offsets = [0]
        for ep_idx in range(len(self.episodes)):
            data = self._load_base_episode(ep_idx, role="target")
            action, mask = d324_to_native_action(
                data["raw_action_abs"].detach().cpu().numpy(),
                data["valid_mask"].detach().cpu().numpy(),
                allegro_model_path=allegro_model_path,
            )
            episode_actions.append(action)
            episode_masks.append(mask)
            offsets.append(offsets[-1] + len(action))
            if (ep_idx + 1) % 10 == 0 or ep_idx + 1 == len(self.episodes):
                print(
                    f"  v2 native raw44 action cache: {ep_idx + 1}/{len(self.episodes)} episodes",
                    flush=True,
                )

        actions = np.concatenate(episode_actions, axis=0)
        masks = np.concatenate(episode_masks, axis=0)
        np.save(target / "actions.npy", actions, allow_pickle=False)
        np.save(target / "action_masks.npy", masks, allow_pickle=False)
        np.save(target / "episode_offsets.npy", np.asarray(offsets, dtype=np.int64), allow_pickle=False)
        stats = fit_native_quantile_stats(actions, masks, semantic_field="action")
        (target / "action_normalizer.json").write_text(
            json.dumps(stats, indent=2), encoding="utf-8"
        )
        manifest_path.write_text(
            json.dumps(
                {
                    "format": self.NATIVE_CACHE_VERSION,
                    "signature": signature,
                    "num_episodes": len(self.episodes),
                    "num_frames": int(len(actions)),
                    "action_dim": 44,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self._attach_v2_native_action_cache(target, prediction_horizon)
        return target

    def _attach_v2_native_action_cache(self, cache_dir: Path, prediction_horizon: int) -> None:
        self._v2_native_cache_dir = cache_dir
        self._v2_native_prediction_horizon = int(prediction_horizon)
        self._v2_native_arrays = None

    def __getstate__(self):
        state = super().__getstate__()
        state["_v2_native_arrays"] = None
        return state

    def _open_v2_native_arrays(self):
        if getattr(self, "_v2_native_arrays", None) is None:
            root = self._v2_native_cache_dir
            self._v2_native_arrays = {
                "actions": np.load(root / "actions.npy", mmap_mode="r"),
                "action_masks": np.load(root / "action_masks.npy", mmap_mode="r"),
                "offsets": np.load(root / "episode_offsets.npy", mmap_mode="r"),
            }
            self._v2_native_action_stats = json.loads(
                (root / "action_normalizer.json").read_text(encoding="utf-8")
            )
        return self._v2_native_arrays

    def _native_target(self, ep_idx: int, start_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        arrays = self._open_v2_native_arrays()
        offsets = arrays["offsets"]
        ep_start, ep_end = int(offsets[ep_idx]), int(offsets[ep_idx + 1])
        horizon = self._v2_native_prediction_horizon
        begin = ep_start + int(start_idx)
        end = min(begin + horizon, ep_end)
        action = np.asarray(arrays["actions"][begin:end]).copy()
        mask = np.asarray(arrays["action_masks"][begin:end]).copy()
        if len(action) == 0:
            action = np.zeros((horizon, 44), dtype=np.float32)
            mask = np.zeros_like(action)
        elif len(action) < horizon:
            pad = horizon - len(action)
            action = np.concatenate([action, np.repeat(action[-1:], pad, axis=0)], axis=0)
            mask = np.concatenate([mask, np.zeros((pad, 44), dtype=np.float32)], axis=0)
        return (
            torch.from_numpy(normalize_native(action, self._v2_native_action_stats)),
            torch.from_numpy(mask),
        )

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = super().__getitem__(idx)
        ep_idx = int(sample["actor_ep_idx"])
        start_idx = int(sample.get("actor_start_idx", 0))
        action, mask = self._native_target(ep_idx, start_idx)
        sample["action_gt"] = action
        sample["action_gt_valid_mask"] = mask
        return sample

    def _load_actor_episode(self, ep_idx: int, start_idx: int | None = None) -> Dict[str, Any]:
        # Bypass DexJoCoNativeDPDataset._load_actor_episode: actor proprio must
        # remain the V2 D324 condition. __getitem__ replaces only action_gt.
        return Stage2CrossCombinationDataset._load_actor_episode(self, ep_idx, start_idx)


class DexJoCoNativeObservationLatentTargetDataset(Stage2CrossCombinationDataset):
    """V2 latent targets paired with original DP RGB/raw46 observations."""

    MAPPING_CACHE_VERSION = "dexjoco_native_observation_mapping_v1"

    def prepare_native_action_targets(
        self,
        *,
        action_statistics_path: str | Path,
        allegro_model_path: str | None = None,
        native_cache_dir: str | Path | None = None,
        replay_cache_dir: str | Path | None = None,
    ) -> None:
        """Attach the raw44 target contract used by online and cached windows."""
        action_stats = load_action_normalizer_stats(action_statistics_path)
        require_action_normalizer_stats(
            action_stats,
            representation="dexjoco_native44",
            stats_path=action_statistics_path,
        )
        self._native_observation_action_stats = action_stats
        self._native_observation_allegro_model_path = allegro_model_path
        self.preprocess_stats = action_stats
        self.action_normalizer_representation = "dexjoco_native44"
        self.stage1_cache_action_stats = action_stats
        self.cache_actor_fused_tokens = False
        self._native_target_arrays = None
        if native_cache_dir is not None and replay_cache_dir is not None:
            native_root = Path(native_cache_dir).expanduser().resolve()
            replay_root = Path(replay_cache_dir).expanduser().resolve()
            native_manifest = json.loads(
                (native_root / "manifest.json").read_text(encoding="utf-8")
            )
            replay_manifest = json.loads(
                (replay_root / "manifest.json").read_text(encoding="utf-8")
            )
            if native_manifest.get("source_d324_signature") != replay_manifest.get("signature"):
                raise ValueError("native raw44 cache does not match the configured D324 replay cache")
            self._native_target_cache_dir = native_root
            self._native_target_replay_dir = replay_root

    def _open_native_target_arrays(self):
        if not hasattr(self, "_native_target_cache_dir"):
            return None
        if getattr(self, "_native_target_arrays", None) is None:
            self._native_target_arrays = {
                "actions": np.load(self._native_target_cache_dir / "actions.npy", mmap_mode="r"),
                "action_masks": np.load(
                    self._native_target_cache_dir / "action_masks.npy", mmap_mode="r"
                ),
                "episode_offsets": np.load(
                    self._native_target_replay_dir / "episode_offsets.npy", mmap_mode="r"
                ),
            }
        return self._native_target_arrays

    def _cached_native_target(
        self, ep_idx: int, start_idx: int, horizon: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        arrays = self._open_native_target_arrays()
        if arrays is None:
            return None
        target_data = self._load_base_episode(ep_idx, role="target")
        sampled = target_data.get("sampled_action_indices")
        source_indices = np.asarray(
            sampled if sampled is not None else np.arange(target_data["raw_action_abs"].shape[0]),
            dtype=np.int64,
        )
        selected = source_indices[int(start_idx) : int(start_idx) + int(horizon)]
        if len(selected) != int(horizon):
            return None
        offset = int(arrays["episode_offsets"][int(ep_idx)])
        absolute_indices = offset + selected
        return (
            np.asarray(arrays["actions"][absolute_indices]).copy(),
            np.asarray(arrays["action_masks"][absolute_indices]).copy(),
        )

    def prepare_native_observation_source(
        self,
        *,
        replay_cache_dir: str | Path,
        native_cache_dir: str | Path,
        mapping_cache_dir: str | Path,
        action_statistics_path: str | Path,
        rebuild_mapping: bool = False,
        allegro_model_path: str | None = None,
    ) -> None:
        replay = Path(replay_cache_dir).expanduser().resolve()
        native = Path(native_cache_dir).expanduser().resolve()
        mapping = Path(mapping_cache_dir).expanduser().resolve()
        self.prepare_native_action_targets(
            action_statistics_path=action_statistics_path,
            allegro_model_path=allegro_model_path,
            native_cache_dir=native_cache_dir,
            replay_cache_dir=replay_cache_dir,
        )
        replay_manifest = json.loads((replay / "manifest.json").read_text(encoding="utf-8"))
        native_manifest = json.loads((native / "manifest.json").read_text(encoding="utf-8"))
        if replay_manifest.get("format") != "dexjoco_dp_replay_mmap_v1":
            raise ValueError(f"invalid DexJoCo replay cache: {replay}")
        if native_manifest.get("format") != "dexjoco_native_replay_v1":
            raise ValueError(f"invalid DexJoCo native cache: {native}")
        if native_manifest.get("source_d324_signature") != replay_manifest.get("signature"):
            raise ValueError("native raw46 cache does not match the configured RGB replay cache")
        if int(replay_manifest.get("num_episodes", -1)) != len(self.episodes):
            raise ValueError(
                "native observation replay episode count does not match the V2 dataset: "
                f"{replay_manifest.get('num_episodes')} != {len(self.episodes)}"
            )
        if list(replay_manifest.get("camera_names", [])) != ["first_person", "wrist_right"]:
            raise ValueError("native observation replay must contain first_person and wrist_right")
        if int(replay_manifest.get("image_size", 0)) != 96:
            raise ValueError("native observation replay must use 96x96 RGB")

        signature = hashlib.sha256(
            json.dumps(
                {
                    "version": self.MAPPING_CACHE_VERSION,
                    "replay_signature": replay_manifest["signature"],
                    "target_sampling": self.role_temporal_sampling["target"],
                    "actor_sampling": self.role_temporal_sampling["actor"],
                },
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        mapping.mkdir(parents=True, exist_ok=True)
        manifest_path = mapping / "manifest.json"
        valid_mapping = False
        if not rebuild_mapping and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            valid_mapping = (
                manifest.get("format") == self.MAPPING_CACHE_VERSION
                and manifest.get("signature") == signature
                and (mapping / "target_indices.npy").is_file()
                and (mapping / "target_offsets.npy").is_file()
                and (mapping / "actor_indices.npy").is_file()
                and (mapping / "actor_offsets.npy").is_file()
            )
        if not valid_mapping:
            target_indices: list[np.ndarray] = []
            actor_indices: list[np.ndarray] = []
            target_offsets = [0]
            actor_offsets = [0]
            for ep_idx in range(len(self.episodes)):
                target_data = self._load_base_episode(ep_idx, role="target")
                actor_data = self._load_base_episode(ep_idx, role="actor")
                target_sampled = target_data.get("sampled_action_indices")
                actor_sampled = actor_data.get("sampled_action_indices")
                target_idx = np.asarray(
                    target_sampled
                    if target_sampled is not None
                    else np.arange(target_data["raw_action_abs"].shape[0]),
                    dtype=np.int64,
                )
                actor_idx = np.asarray(
                    actor_sampled
                    if actor_sampled is not None
                    else np.arange(actor_data["raw_state_abs"].shape[0]),
                    dtype=np.int64,
                )
                target_indices.append(target_idx)
                actor_indices.append(actor_idx)
                target_offsets.append(target_offsets[-1] + len(target_idx))
                actor_offsets.append(actor_offsets[-1] + len(actor_idx))
            np.save(mapping / "target_indices.npy", np.concatenate(target_indices), allow_pickle=False)
            np.save(mapping / "target_offsets.npy", np.asarray(target_offsets, dtype=np.int64), allow_pickle=False)
            np.save(mapping / "actor_indices.npy", np.concatenate(actor_indices), allow_pickle=False)
            np.save(mapping / "actor_offsets.npy", np.asarray(actor_offsets, dtype=np.int64), allow_pickle=False)
            manifest_path.write_text(
                json.dumps(
                    {
                        "format": self.MAPPING_CACHE_VERSION,
                        "signature": signature,
                        "num_episodes": len(self.episodes),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        self._native_observation_replay_dir = replay
        self._native_observation_native_dir = native
        self._native_observation_mapping_dir = mapping
        self._native_observation_arrays = None

    def __getstate__(self):
        state = super().__getstate__()
        state["_native_observation_arrays"] = None
        return state

    def _open_native_observation_arrays(self):
        if getattr(self, "_native_observation_arrays", None) is None:
            replay = self._native_observation_replay_dir
            native = self._native_observation_native_dir
            mapping = self._native_observation_mapping_dir
            self._native_observation_arrays = {
                "images": np.load(replay / "images.npy", mmap_mode="r"),
                "replay_offsets": np.load(replay / "episode_offsets.npy", mmap_mode="r"),
                "states": np.load(native / "states.npy", mmap_mode="r"),
                "state_masks": np.load(native / "state_masks.npy", mmap_mode="r"),
                "target_indices": np.load(mapping / "target_indices.npy", mmap_mode="r"),
                "target_offsets": np.load(mapping / "target_offsets.npy", mmap_mode="r"),
                "actor_indices": np.load(mapping / "actor_indices.npy", mmap_mode="r"),
                "actor_offsets": np.load(mapping / "actor_offsets.npy", mmap_mode="r"),
            }
            self._native_observation_state_stats = json.loads(
                (native / "state_normalizer.json").read_text(encoding="utf-8")
            )
        return self._native_observation_arrays

    def _native_observation(self, ep_idx: int, target_start_idx: int):
        arrays = self._open_native_observation_arrays()
        t0, t1 = int(arrays["target_offsets"][ep_idx]), int(arrays["target_offsets"][ep_idx + 1])
        a0, a1 = int(arrays["actor_offsets"][ep_idx]), int(arrays["actor_offsets"][ep_idx + 1])
        target_indices = arrays["target_indices"][t0:t1]
        actor_indices = arrays["actor_indices"][a0:a1]
        target_pos = min(max(int(target_start_idx), 0), max(len(target_indices) - 1, 0))
        current_source = int(target_indices[target_pos])
        current_actor_pos = int(np.searchsorted(actor_indices, current_source, side="right") - 1)
        current_actor_pos = max(current_actor_pos, 0)
        history_positions, history_validity = self._history_frame_indices(current_actor_pos)
        source_indices = np.asarray(
            [int(actor_indices[min(max(pos, 0), len(actor_indices) - 1)]) for pos in history_positions],
            dtype=np.int64,
        )
        replay_offset = int(arrays["replay_offsets"][ep_idx])
        replay_indices = replay_offset + source_indices
        images = np.asarray(arrays["images"][replay_indices]).copy()
        states = np.asarray(arrays["states"][replay_indices]).copy()
        masks = np.asarray(arrays["state_masks"][replay_indices]).copy()
        validity = np.asarray(history_validity, dtype=bool)
        images[~validity] = 0
        states[~validity] = 0
        masks[~validity] = 0
        return (
            torch.from_numpy(images),
            torch.from_numpy(normalize_native(states, self._native_observation_state_stats)),
            torch.from_numpy(masks),
        )

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # This policy has no intent branch.  The generic Stage-2 dataset would
        # still load a full intent episode here (hundreds of D324 actions and
        # V-JEPA tokens) before the policy discards it, which makes every first
        # DataLoader batch unnecessarily slow.  Read only the cached target
        # window and the native DP observation instead.
        combination = self.combinations[idx]
        actor_ep_idx = int(self._combo_get(combination, "actor_ep_idx"))
        actor_start_idx = self._combo_get(combination, "actor_start_idx", None)
        task_id = str(self._combo_get(combination, "task_id"))
        pair_type = str(self._combo_get(combination, "pair_type", "H_H"))
        window_latent = self._load_window_stage1_latent(actor_ep_idx, actor_start_idx)
        if window_latent is None:
            raise RuntimeError(
                "native observation latent policy requires a valid Stage-1 window cache"
            )
        sample = dict(window_latent)
        sample.update(
            {
                "task_id": task_id,
                "raw_task_id": self.episodes[actor_ep_idx].get("raw_task_id", task_id),
                "pair_type": pair_type,
                "intent_source_type": "none",
                "actor_source_type": self.episodes[actor_ep_idx].get("source_type", "human"),
                "robot_id": self.episodes[actor_ep_idx].get("robot_id", "dexhand"),
                "actor_ep_idx": actor_ep_idx,
                "normalizer_stats": self.preprocess_stats,
            }
        )
        # The cached actor condition is not used by this route; replacing it
        # also prevents the collator from carrying unnecessary 512-D tokens.
        sample["actor_fused_tokens"] = None
        sample["actor_fused_token_validity"] = None
        images, proprio, proprio_mask = self._native_observation(
            actor_ep_idx, int(sample.get("actor_start_idx", actor_start_idx or 0))
        )
        sample["actor_vision_features"] = images
        sample["actor_vision_attention_mask"] = torch.ones(images.shape[0], dtype=torch.bool)
        sample["actor_camera_valid_mask"] = torch.ones(images.shape[1], dtype=torch.bool)
        sample["actor_proprio"] = proprio
        sample["actor_valid_mask"] = proprio_mask
        sample["actor_fused_tokens"] = None
        sample["actor_fused_token_validity"] = None
        sample["intent_fused_tokens"] = None
        sample["intent_fused_token_validity"] = None
        return sample

    def _load_actor_episode(self, ep_idx: int, start_idx: int | None = None) -> Dict[str, Any]:
        """Select the aligned D324 window, then expose the Stage-1 raw44 target."""
        sample = super()._load_actor_episode(ep_idx, start_idx)
        cached = self._cached_native_target(
            ep_idx,
            int(sample.get("start_idx", start_idx or 0)),
            int(sample["action_gt_raw_abs"].shape[0]),
        )
        if cached is None:
            action, mask = d324_to_native_action(
                sample["action_gt_raw_abs"].detach().cpu().numpy(),
                sample["action_gt_valid_mask"].detach().cpu().numpy(),
                allegro_model_path=self._native_observation_allegro_model_path,
            )
        else:
            action, mask = cached
        action_tensor = torch.from_numpy(action.astype(np.float32, copy=False))
        mask_tensor = torch.from_numpy(mask.astype(np.float32, copy=False))
        sample.update(
            {
                "action_gt": torch.from_numpy(
                    normalize_native(action, self._native_observation_action_stats)
                ),
                "action_gt_raw_abs": action_tensor,
                "action_gt_rel": action_tensor,
                "action_gt_camera_delta": torch.zeros_like(action_tensor),
                "action_gt_valid_mask": mask_tensor,
                "normalizer_stats": self._native_observation_action_stats,
            }
        )
        return sample
