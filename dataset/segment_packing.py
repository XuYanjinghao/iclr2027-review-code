"""Stage-1 cached V-JEPA 的 segment-isolated packing 数据包装器。"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SegmentPackingConfig:
    enabled: bool = False
    visual_token_capacity: int = 32
    action_frame_capacity: int = 512
    max_segments_per_pack: int = 8
    packs_per_microbatch: int = 1
    sampler: str = "first_fit_decreasing"
    require_visual_feature_cache: bool = True
    seed: int = 42
    t_patch: int = 4
    visual_token_stride: int = 2


def normalize_segment_packing_config(
    config: Mapping[str, Any] | None,
    *,
    default_packs_per_microbatch: int,
    t_patch: int,
    visual_token_stride: int = 2,
    seed: int = 42,
) -> SegmentPackingConfig:
    cfg = dict(config or {})
    sampler = str(cfg.get("sampler", "first_fit_decreasing")).lower()
    if sampler not in {"first_fit_decreasing"}:
        raise ValueError("data.segment_packing.sampler currently only supports 'first_fit_decreasing'")
    return SegmentPackingConfig(
        enabled=bool(cfg.get("enabled", False)),
        visual_token_capacity=max(1, int(cfg.get("visual_token_capacity", 32))),
        action_frame_capacity=max(1, int(cfg.get("action_frame_capacity", 512))),
        max_segments_per_pack=max(1, int(cfg.get("max_segments_per_pack", 8))),
        packs_per_microbatch=max(1, int(cfg.get("packs_per_microbatch", default_packs_per_microbatch))),
        sampler=sampler,
        require_visual_feature_cache=bool(cfg.get("require_visual_feature_cache", True)),
        seed=int(cfg.get("seed", seed)),
        t_patch=max(1, int(cfg.get("t_patch", t_patch))),
        visual_token_stride=max(1, int(cfg.get("visual_token_stride", visual_token_stride))),
    )


def _align_up(value: int, multiple: int) -> int:
    return int(math.ceil(max(0, int(value)) / max(1, int(multiple))) * max(1, int(multiple)))


def _record_cost(record: Mapping[str, Any], cfg: SegmentPackingConfig) -> tuple[int, int]:
    visual_frames = int(record.get("video_tokens", record.get("video_frames", 1)))
    if "video_tokens" not in record:
        # length_records 里的 video_frames 是 raw video 采样帧数；cached V-JEPA
        # 路线按 tubelet/stride 折算成 token 时间步。
        visual_frames = int(math.ceil(max(1, visual_frames) / cfg.visual_token_stride))
    action_frames = _align_up(int(record.get("action_frames", 1)), cfg.t_patch)
    return max(1, visual_frames), max(cfg.t_patch, action_frames)


def _length_ratio(lengths: torch.Tensor) -> torch.Tensor:
    lengths = lengths.to(dtype=torch.float32)
    lengths = lengths[lengths > 0]
    if lengths.numel() == 0:
        return torch.tensor(1.0, dtype=torch.float32)
    return lengths.max() / lengths.min().clamp_min(1.0)


def build_segment_pack_plan(
    length_records: Sequence[Mapping[str, Any]],
    cfg: SegmentPackingConfig,
) -> list[list[int]]:
    """用 first-fit decreasing 把短 episode 装进固定容量 packed row。"""
    items: list[tuple[int, int, int, float]] = []
    for index, record in enumerate(length_records):
        visual_cost, action_cost = _record_cost(record, cfg)
        if visual_cost > cfg.visual_token_capacity:
            raise ValueError(
                f"sample {index} visual tokens {visual_cost} exceed capacity {cfg.visual_token_capacity}"
            )
        if action_cost > cfg.action_frame_capacity:
            raise ValueError(
                f"sample {index} action frames {action_cost} exceed capacity {cfg.action_frame_capacity}"
            )
        score = max(
            visual_cost / float(cfg.visual_token_capacity),
            action_cost / float(cfg.action_frame_capacity),
        )
        items.append((index, visual_cost, action_cost, score))

    items.sort(key=lambda item: item[3], reverse=True)
    packs: list[dict[str, Any]] = []
    for index, visual_cost, action_cost, _ in items:
        target = None
        for pack in packs:
            if len(pack["indices"]) >= cfg.max_segments_per_pack:
                continue
            if pack["visual"] + visual_cost > cfg.visual_token_capacity:
                continue
            if pack["action"] + action_cost > cfg.action_frame_capacity:
                continue
            target = pack
            break
        if target is None:
            target = {"indices": [], "visual": 0, "action": 0}
            packs.append(target)
        target["indices"].append(index)
        target["visual"] += visual_cost
        target["action"] += action_cost

    rng = random.Random(cfg.seed)
    rng.shuffle(packs)
    return [list(pack["indices"]) for pack in packs]


class SegmentPackedDataset(Dataset):
    """把多个 cached V-JEPA episode 拼进一个固定容量 packed row。"""

    def __init__(
        self,
        base_dataset: Dataset,
        *,
        length_records: Sequence[Mapping[str, Any]],
        config: SegmentPackingConfig,
    ):
        if not config.enabled:
            raise ValueError("SegmentPackedDataset requires config.enabled=true")
        self.base_dataset = base_dataset
        self.config = config
        self.length_records = [dict(record) for record in length_records]
        self.pack_plan = build_segment_pack_plan(length_records, config)

    def __len__(self) -> int:
        return len(self.pack_plan)

    def __getitem__(self, index: int) -> dict[str, Any]:
        samples = [self.base_dataset[sample_idx] for sample_idx in self.pack_plan[index]]
        return pack_cached_vjepa_segments(samples, self.config)

    def get_pack_length_records(self) -> list[dict[str, Any]]:
        """返回 pack row 级别的长度和来源信息，用于梯度累积窗口重排。"""
        records: list[dict[str, Any]] = []
        for pack in self.pack_plan:
            primary_scores = []
            visual_total = 0
            action_total = 0
            source_values: dict[str, list[str]] = {
                "dataset_name": [],
                "task_id": [],
                "source_key": [],
            }
            for sample_idx in pack:
                record = self.length_records[int(sample_idx)]
                visual_cost, action_cost = _record_cost(record, self.config)
                visual_total += visual_cost
                action_total += action_cost
                primary_scores.append(
                    max(
                        visual_cost / float(self.config.visual_token_capacity),
                        action_cost / float(self.config.action_frame_capacity),
                    )
                )
                for key in source_values:
                    value = record.get(key)
                    if value is not None:
                        source_values[key].append(str(value))

            pack_record: dict[str, Any] = {
                "primary_cost": max(primary_scores) if primary_scores else 0.0,
                "video_frames": visual_total,
                "action_frames": action_total,
                "source_fps": 1.0,
                "sample_count": len(pack),
            }
            for key, values in source_values.items():
                if values:
                    pack_record[key] = sorted(set(values))
            records.append(pack_record)
        return records


def pack_cached_vjepa_segments(
    samples: Sequence[Mapping[str, Any]],
    cfg: SegmentPackingConfig,
) -> dict[str, Any]:
    if not samples:
        raise ValueError("pack_cached_vjepa_segments requires at least one sample")
    if len(samples) > cfg.max_segments_per_pack:
        raise ValueError(f"pack has {len(samples)} segments, max={cfg.max_segments_per_pack}")

    first = samples[0]["demo_vision_features"]
    if str(samples[0].get("visual_feature_kind", "")) != "vjepa_precomputed" or first.dim() != 4:
        raise ValueError("segment packing only supports cached V-JEPA samples [V,T,P,D]")
    n_camera, _, n_patch, feat_dim = first.shape
    action_dim = int(samples[0]["demo_action"].shape[-1])

    vision = torch.zeros(n_camera, cfg.visual_token_capacity, n_patch, feat_dim, dtype=first.dtype)
    action = torch.zeros(cfg.action_frame_capacity, action_dim, dtype=samples[0]["demo_action"].dtype)
    valid_mask = torch.zeros(cfg.action_frame_capacity, action_dim, dtype=samples[0]["valid_mask"].dtype)
    attention_mask = torch.zeros(cfg.action_frame_capacity, dtype=torch.bool)
    vision_attention_mask = torch.zeros(cfg.visual_token_capacity, dtype=torch.bool)
    camera_valid_mask = torch.zeros(n_camera, dtype=torch.bool)
    vision_segment_ids = torch.full((cfg.visual_token_capacity,), -1, dtype=torch.long)
    action_segment_ids = torch.full((cfg.action_frame_capacity,), -1, dtype=torch.long)
    vision_local_time_ids = torch.full((cfg.visual_token_capacity,), -1, dtype=torch.long)
    action_local_time_ids = torch.full((cfg.action_frame_capacity,), -1, dtype=torch.long)
    segment_valid_mask = torch.zeros(cfg.max_segments_per_pack, dtype=torch.bool)
    segment_camera_valid_mask = torch.zeros(cfg.max_segments_per_pack, n_camera, dtype=torch.bool)
    segment_action_start = torch.full((cfg.max_segments_per_pack,), -1, dtype=torch.long)
    segment_action_length = torch.zeros(cfg.max_segments_per_pack, dtype=torch.long)
    segment_visual_start = torch.full((cfg.max_segments_per_pack,), -1, dtype=torch.long)
    segment_visual_length = torch.zeros(cfg.max_segments_per_pack, dtype=torch.long)

    raw_action_abs = torch.zeros(cfg.action_frame_capacity, action_dim, dtype=samples[0].get("raw_action_abs", samples[0]["demo_action"]).dtype)
    action_rel = torch.zeros_like(raw_action_abs)
    action_norm = torch.zeros_like(action)
    anchor_states = []
    episode_lengths = []
    original_episode_lengths = []
    sampled_video_lengths = []
    sampled_action_lengths = []
    source_fps = []
    is_long_sample = []
    episode_indices = []

    visual_offset = 0
    action_offset = 0
    for segment_id, sample in enumerate(samples):
        if str(sample.get("visual_feature_kind", "")) != "vjepa_precomputed":
            raise ValueError("segment packing cannot mix raw video and cached V-JEPA samples")
        sample_vision = sample["demo_vision_features"]
        if sample_vision.shape[0] != n_camera or tuple(sample_vision.shape[2:]) != (n_patch, feat_dim):
            raise ValueError("all packed V-JEPA samples must share camera/patch/feature dimensions")

        sample_vision_mask = torch.as_tensor(
            sample.get("vision_attention_mask", torch.ones(sample_vision.shape[1], dtype=torch.bool)),
            dtype=torch.bool,
        ).reshape(-1)
        mask_len = min(int(sample_vision.shape[1]), int(sample_vision_mask.numel()))
        valid_visual_positions = torch.nonzero(sample_vision_mask[:mask_len], as_tuple=False).reshape(-1)
        visual_len = int(valid_visual_positions.numel())
        if visual_len <= 0:
            raise ValueError("packed V-JEPA sample has no valid visual tokens")
        if visual_offset + visual_len > cfg.visual_token_capacity:
            raise ValueError("packed visual length exceeds visual_token_capacity")

        action_len = int(sample["demo_action"].shape[0])
        aligned_action_len = _align_up(action_len, cfg.t_patch)
        if action_offset + aligned_action_len > cfg.action_frame_capacity:
            raise ValueError("packed action length exceeds action_frame_capacity")

        vision[:, visual_offset : visual_offset + visual_len] = sample_vision[:, valid_visual_positions]
        vision_attention_mask[visual_offset : visual_offset + visual_len] = True
        vision_segment_ids[visual_offset : visual_offset + visual_len] = segment_id
        vision_local_time_ids[visual_offset : visual_offset + visual_len] = valid_visual_positions.to(torch.long)

        action[action_offset : action_offset + action_len] = sample["demo_action"]
        valid_mask[action_offset : action_offset + action_len] = sample["valid_mask"]
        attention_mask[action_offset : action_offset + action_len] = True
        action_segment_ids[action_offset : action_offset + aligned_action_len] = segment_id
        action_local_time_ids[action_offset : action_offset + aligned_action_len] = torch.arange(aligned_action_len)

        if "raw_action_abs" in sample:
            raw_action_abs[action_offset : action_offset + action_len] = sample["raw_action_abs"]
        if "action_rel" in sample:
            action_rel[action_offset : action_offset + action_len] = sample["action_rel"]
        if "action_norm" in sample:
            action_norm[action_offset : action_offset + action_len] = sample["action_norm"]
        else:
            action_norm[action_offset : action_offset + action_len] = sample["demo_action"]

        cam_valid = torch.as_tensor(sample.get("camera_valid_mask", torch.ones(n_camera)), dtype=torch.bool).reshape(-1)
        cam_valid = cam_valid[:n_camera]
        camera_valid_mask[: cam_valid.numel()] |= cam_valid
        segment_camera_valid_mask[segment_id, : cam_valid.numel()] = cam_valid
        segment_valid_mask[segment_id] = True
        segment_action_start[segment_id] = action_offset
        segment_action_length[segment_id] = action_len
        segment_visual_start[segment_id] = visual_offset
        segment_visual_length[segment_id] = visual_len

        anchor_states.append(sample["anchor_state"])
        episode_lengths.append(int(sample.get("episode_length", action_len)))
        original_episode_lengths.append(int(sample.get("original_episode_length", action_len)))
        sampled_video_lengths.append(int(sample.get("sampled_video_length", visual_len)))
        sampled_action_lengths.append(int(sample.get("sampled_action_length", action_len)))
        source_fps.append(float(sample.get("source_fps", 0.0)))
        is_long_sample.append(bool(sample.get("is_long_sample", False)))
        episode_indices.append(int(sample.get("episode_index", -1)))

        visual_offset += visual_len
        action_offset += aligned_action_len

    return {
        "visual_feature_kind": "vjepa_precomputed_packed",
        "demo_vision_features": vision,
        "demo_action": action,
        "valid_mask": valid_mask,
        "attention_mask": attention_mask,
        "vision_attention_mask": vision_attention_mask,
        "camera_valid_mask": camera_valid_mask,
        "vision_segment_ids": vision_segment_ids,
        "action_segment_ids": action_segment_ids,
        "vision_local_time_ids": vision_local_time_ids,
        "action_local_time_ids": action_local_time_ids,
        "segment_valid_mask": segment_valid_mask,
        "segment_camera_valid_mask": segment_camera_valid_mask,
        "segment_action_start": segment_action_start,
        "segment_action_length": segment_action_length,
        "segment_visual_start": segment_visual_start,
        "segment_visual_length": segment_visual_length,
        "raw_action_abs": raw_action_abs,
        "action_rel": action_rel,
        "action_norm": action_norm,
        "anchor_state": torch.stack(anchor_states + [torch.zeros_like(anchor_states[0])] * (cfg.max_segments_per_pack - len(anchor_states))),
        "episode_length": torch.as_tensor(episode_lengths + [0] * (cfg.max_segments_per_pack - len(episode_lengths)), dtype=torch.long),
        "original_episode_length": torch.as_tensor(original_episode_lengths + [0] * (cfg.max_segments_per_pack - len(original_episode_lengths)), dtype=torch.long),
        "sampled_video_length": torch.as_tensor(sampled_video_lengths + [0] * (cfg.max_segments_per_pack - len(sampled_video_lengths)), dtype=torch.long),
        "sampled_action_length": torch.as_tensor(sampled_action_lengths + [0] * (cfg.max_segments_per_pack - len(sampled_action_lengths)), dtype=torch.long),
        "source_fps": torch.as_tensor(source_fps + [0.0] * (cfg.max_segments_per_pack - len(source_fps)), dtype=torch.float32),
        "is_long_sample": torch.as_tensor(is_long_sample + [False] * (cfg.max_segments_per_pack - len(is_long_sample)), dtype=torch.bool),
        "episode_index": torch.as_tensor(episode_indices + [-1] * (cfg.max_segments_per_pack - len(episode_indices)), dtype=torch.long),
        "sample_count": torch.tensor(len(samples), dtype=torch.long),
        "batch_max_video_frames": torch.tensor(cfg.visual_token_capacity, dtype=torch.long),
        "batch_max_action_frames": torch.tensor(cfg.action_frame_capacity, dtype=torch.long),
        "batch_padded_video_frames": torch.tensor(cfg.visual_token_capacity, dtype=torch.long),
        "batch_padded_action_frames": torch.tensor(cfg.action_frame_capacity, dtype=torch.long),
        "vision_frame_utilization": vision_attention_mask.float().mean(),
        "camera_utilization": segment_camera_valid_mask.float().mean(),
        "action_frame_utilization": attention_mask.float().mean(),
        "batch_video_length_ratio": _length_ratio(segment_visual_length[segment_valid_mask]),
        "batch_action_length_ratio": _length_ratio(segment_action_length[segment_valid_mask]),
    }


class DataCollatorForPackedSegments:
    """把 SegmentPackedDataset 的 packed rows stack 成 microbatch。"""

    def __call__(self, instances: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not instances:
            raise ValueError("DataCollatorForPackedSegments got empty instances")
        batch: dict[str, Any] = {}
        tensor_keys = [key for key, value in instances[0].items() if isinstance(value, torch.Tensor)]
        for key in tensor_keys:
            batch[key] = torch.stack([inst[key] for inst in instances], dim=0)
        batch["visual_feature_kind"] = "vjepa_precomputed_packed"
        batch["sample_count"] = torch.stack([inst["sample_count"] for inst in instances]).sum()
        for key in ("vision_frame_utilization", "camera_utilization", "action_frame_utilization"):
            if key in batch:
                batch[key] = batch[key].float().mean()
        for key in ("batch_max_video_frames", "batch_max_action_frames"):
            if key in batch:
                batch[key] = batch[key].max()
        for key in ("batch_padded_video_frames", "batch_padded_action_frames"):
            if key in batch:
                batch[key] = batch[key].sum()
        if "segment_visual_length" in batch and "segment_valid_mask" in batch:
            batch["batch_video_length_ratio"] = _length_ratio(batch["segment_visual_length"][batch["segment_valid_mask"]])
        if "segment_action_length" in batch and "segment_valid_mask" in batch:
            batch["batch_action_length_ratio"] = _length_ratio(batch["segment_action_length"][batch["segment_valid_mask"]])
        return batch
