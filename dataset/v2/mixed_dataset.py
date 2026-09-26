"""Mixed human/robot sample adapters for the v2 training path.

The first implementation supports the existing human LeRobot datasets and
normalizes their sample keys to the v2 public interface. Robot datasets can be
added behind the same fields without changing model/trainer code.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch
from torch.utils.data import Dataset

from dataset.task_lerobot_dataset import MultiTaskLeRobotDataset


class HumanLeRobotV2Adapter(Dataset):
    """Expose current human LeRobot episodes using the v2 mixed-data schema."""

    def __init__(self, cfg: Mapping[str, Any], *, split: str = "train"):
        data_cfg = dict(cfg)
        dataset_paths = data_cfg.get("dataset_paths", [])
        if not dataset_paths:
            raise ValueError("data.dataset_paths must be set for HumanLeRobotV2Adapter")

        self.dataset = MultiTaskLeRobotDataset(
            dataset_paths=dataset_paths,
            n_obs_steps=int(data_cfg.get("n_obs_steps", 64)),
            sparse_sample_rate=int(data_cfg.get("sparse_sample_rate", 8)),
            image_size=int(data_cfg.get("image_size", 224)),
            split=split,
            val_ratio=float(data_cfg.get("val_ratio", 0.1)),
            stage=str(data_cfg.get("stage", "stage1")),
            augment=bool(dict(data_cfg.get("augmentation", {})).get("enabled", False)) and split == "train",
            augmentation_config=dict(data_cfg.get("augmentation", {})),
            split_by_task=bool(data_cfg.get("split_by_task", False)),
            task_split_file=data_cfg.get("task_split_file"),
            video_cache_size=int(data_cfg.get("video_cache_size", 512)),
            parquet_cache_size=int(data_cfg.get("parquet_cache_size", 20)),
            temporal_sampling=dict(data_cfg.get("temporal_sampling", {})),
        )
        self.robot_id = str(data_cfg.get("human_robot_id", "human"))

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.dataset[idx]
        action = sample["demo_action"]
        return {
            "source_type": "human_demo",
            "robot_id": self.robot_id,
            "task_id": sample.get("task_id", ""),
            "video": sample["demo_vision_features"],
            "action": action,
            "valid_mask": sample.get("valid_mask", torch.ones_like(action)),
            "proprio": action[-1:].clone() if action.numel() > 0 else torch.zeros(1, action.shape[-1]),
        }


def collate_v2_mixed(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate v2 samples with simple right padding for variable-length episodes."""
    max_t = max(item["action"].shape[0] for item in batch)
    action_dim = batch[0]["action"].shape[-1]
    max_v = max(item["video"].shape[0] for item in batch)
    video_shape = batch[0]["video"].shape[1:]

    actions = []
    valid_masks = []
    videos = []
    proprios = []
    for item in batch:
        action = item["action"]
        valid_mask = item["valid_mask"]
        video = item["video"]
        if action.shape[0] < max_t:
            pad = action[-1:].expand(max_t - action.shape[0], action_dim)
            action = torch.cat([action, pad], dim=0)
            valid_pad = torch.zeros(max_t - valid_mask.shape[0], valid_mask.shape[-1], dtype=valid_mask.dtype)
            valid_mask = torch.cat([valid_mask, valid_pad], dim=0)
        if video.shape[0] < max_v:
            video_pad = video[-1:].expand(max_v - video.shape[0], *video_shape)
            video = torch.cat([video, video_pad], dim=0)
        actions.append(action)
        valid_masks.append(valid_mask)
        videos.append(video)
        proprios.append(item["proprio"])

    return {
        "source_type": [item["source_type"] for item in batch],
        "robot_id": [item["robot_id"] for item in batch],
        "task_id": [item["task_id"] for item in batch],
        "video": torch.stack(videos, dim=0),
        "action": torch.stack(actions, dim=0),
        "valid_mask": torch.stack(valid_masks, dim=0),
        "proprio": torch.stack(proprios, dim=0),
    }
