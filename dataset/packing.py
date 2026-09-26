"""Length-aware padding-budget batching for Stage-1."""

from __future__ import annotations

import random
from collections import Counter
from typing import Iterator, Mapping, Sequence

from torch.utils.data import BatchSampler


class FixedSizeBatchSampler(BatchSampler):
    """支持 set_epoch 的固定大小 batch sampler。

    DataLoader 自带 shuffle 在梯度累积窗口内无法控制 microbatch 顺序；
    这个 sampler 用于先生成常规 microbatch，再交给外层 sampler 重排。
    """

    def __init__(
        self,
        dataset_size: int,
        *,
        batch_size: int,
        drop_last: bool,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.dataset_size = max(0, int(dataset_size))
        self.batch_size = max(1, int(batch_size))
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        self._cached_epoch: int | None = None
        self._cached_batches: list[list[int]] | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._cached_epoch = None
        self._cached_batches = None

    def _make_batches(self) -> list[list[int]]:
        indices = list(range(self.dataset_size))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(indices)

        batches: list[list[int]] = []
        for start in range(0, len(indices), self.batch_size):
            batch = indices[start : start + self.batch_size]
            if len(batch) == self.batch_size or (batch and not self.drop_last):
                batches.append(batch)
        return batches

    def _batches(self) -> list[list[int]]:
        if self._cached_batches is None or self._cached_epoch != self.epoch:
            self._cached_batches = self._make_batches()
            self._cached_epoch = self.epoch
        return self._cached_batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._batches()

    def __len__(self) -> int:
        return len(self._batches())


class AccumulationBalancedBatchSampler(BatchSampler):
    """把连续 microbatch 重排成更均衡的梯度累积窗口。

    内层 sampler 仍负责按长度/预算构造每个 microbatch；这里仅调整
    microbatch 的顺序，让每个 optimizer update 尽量同时看到短样本、长样本
    以及不同 dataset/task 来源。
    """

    def __init__(
        self,
        base_sampler: BatchSampler,
        lengths: Sequence[Mapping[str, object] | int | float],
        *,
        grad_accum_steps: int,
        max_video_frames: int | None = None,
        target_video_fps: float | None = None,
        shuffle: bool = True,
        length_bins: int = 2,
        balance_keys: Sequence[str] = ("dataset_name", "task_id"),
        seed: int = 42,
        candidate_pool: int = 16,
    ):
        self.base_sampler = base_sampler
        self.lengths = [self._normalize_record(item) for item in lengths]
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.max_video_frames = int(max_video_frames) if max_video_frames is not None else None
        self.target_video_fps = float(target_video_fps) if target_video_fps is not None else None
        self.shuffle = bool(shuffle)
        self.length_bins = max(1, int(length_bins))
        self.balance_keys = tuple(str(key) for key in balance_keys)
        self.seed = int(seed)
        self.candidate_pool = max(1, int(candidate_pool))
        self.epoch = 0

    @staticmethod
    def _normalize_record(item: Mapping[str, object] | int | float) -> dict[str, object]:
        if isinstance(item, Mapping):
            return dict(item)
        return {"episode_length": float(item)}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if hasattr(self.base_sampler, "set_epoch"):
            self.base_sampler.set_epoch(epoch)

    def _record_score(self, index: int) -> float:
        record = self.lengths[int(index)]
        for key in ("primary_cost", "length_score", "episode_length"):
            if key in record:
                return max(0.0, float(record[key]))
        if "video_frames" in record and "action_frames" in record:
            video_frames = max(1.0, float(record["video_frames"]))
            action_frames = max(1.0, float(record["action_frames"]))
            action_fps = max(
                1e-6,
                float(record.get("action_fps", record.get("source_fps", 1.0))),
            )
            if self.max_video_frames is not None and self.target_video_fps is not None:
                video_cost = video_frames / float(self.max_video_frames)
                action_cost = action_frames / action_fps * self.target_video_fps / float(self.max_video_frames)
                return max(video_cost, action_cost)
            return max(video_frames, action_frames)
        if "video_frames" in record:
            return max(0.0, float(record["video_frames"]))
        if "action_frames" in record:
            return max(0.0, float(record["action_frames"]))
        return 0.0

    def _batch_score(self, batch: Sequence[int]) -> float:
        if not batch:
            return 0.0
        return max(self._record_score(index) for index in batch)

    def _record_balance_values(self, index: int) -> set[tuple[str, str]]:
        record = self.lengths[int(index)]
        values: set[tuple[str, str]] = set()
        for key in self.balance_keys:
            if key not in record:
                continue
            raw_value = record[key]
            if raw_value is None:
                continue
            if isinstance(raw_value, (list, tuple, set)):
                candidates = raw_value
            else:
                candidates = [raw_value]
            for value in candidates:
                if value is None:
                    continue
                values.add((key, str(value)))
        return values

    def _batch_balance_values(self, batch: Sequence[int]) -> set[tuple[str, str]]:
        values: set[tuple[str, str]] = set()
        for index in batch:
            values.update(self._record_balance_values(index))
        return values

    def _pop_balanced_candidate(
        self,
        bins: list[list[dict[str, object]]],
        preferred_bin: int,
        used_values: Counter[tuple[str, str]],
    ) -> dict[str, object] | None:
        bin_order = [preferred_bin]
        bin_order.extend(idx for idx in range(len(bins)) if idx != preferred_bin)
        for bin_idx in bin_order:
            candidates = bins[bin_idx]
            if not candidates:
                continue
            search_upto = min(len(candidates), self.candidate_pool)
            best_pos = 0
            best_penalty: tuple[int, int] | None = None
            for pos, info in enumerate(candidates[:search_upto]):
                values = info["values"]
                overlap = sum(used_values[value] for value in values)
                penalty = (overlap, len(values))
                if best_penalty is None or penalty < best_penalty:
                    best_penalty = penalty
                    best_pos = pos
            return candidates.pop(best_pos)
        return None

    def _mix_batches(self, batches: list[list[int]]) -> list[list[int]]:
        if self.grad_accum_steps <= 1 or self.length_bins <= 1 or len(batches) <= 1:
            return batches

        infos = [
            {
                "batch": batch,
                "score": self._batch_score(batch),
                "values": self._batch_balance_values(batch),
            }
            for batch in batches
        ]
        infos.sort(key=lambda item: float(item["score"]))

        bins: list[list[dict[str, object]]] = [[] for _ in range(self.length_bins)]
        total = len(infos)
        for rank, info in enumerate(infos):
            bin_idx = min(self.length_bins - 1, rank * self.length_bins // max(1, total))
            bins[bin_idx].append(info)

        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            for items in bins:
                rng.shuffle(items)

        mixed: list[list[int]] = []
        group_idx = 0
        while any(bins):
            used_values: Counter[tuple[str, str]] = Counter()
            for slot in range(self.grad_accum_steps):
                preferred_bin = (slot + group_idx) % self.length_bins
                info = self._pop_balanced_candidate(bins, preferred_bin, used_values)
                if info is None:
                    break
                values = info["values"]
                used_values.update(values)
                mixed.append(list(info["batch"]))
            group_idx += 1
        return mixed

    def __iter__(self) -> Iterator[list[int]]:
        batches = [list(batch) for batch in self.base_sampler]
        yield from self._mix_batches(batches)

    def __len__(self) -> int:
        return len(self.base_sampler)


class PaddedBudgetPackBatchSampler(BatchSampler):
    """按“collate 后实际 padding 成本”组 batch 的 Stage-1 sampler。

    这里约束模型真正看到的近似成本：

        样本数 × batch 内最大视频长度
        样本数 × batch 内最大动作等效长度

    这更接近当前 DataCollator 的动态 padding 行为，可以把短样本拼进同一个
    固定预算，同时避免一个长样本把一堆短样本全部 padding 到很长。
    """

    def __init__(
        self,
        lengths: Sequence[Mapping[str, float | int]],
        *,
        target_padded_packs: float,
        max_video_frames: int,
        target_video_fps: float,
        shuffle: bool = True,
        bucket_size_multiplier: int = 50,
        max_length_ratio: float = 1.5,
        max_samples_per_batch: int = 16,
        seed: int = 42,
    ):
        self.lengths = [dict(item) for item in lengths]
        self.target_padded_packs = max(1e-6, float(target_padded_packs))
        self.max_video_frames = max(1, int(max_video_frames))
        self.target_video_fps = float(target_video_fps)
        self.shuffle = bool(shuffle)
        self.bucket_size_multiplier = max(1, int(bucket_size_multiplier))
        self.max_length_ratio = max(1.0, float(max_length_ratio))
        self.max_samples_per_batch = max(1, int(max_samples_per_batch))
        self.seed = int(seed)
        self.epoch = 0
        self._cached_epoch: int | None = None
        self._cached_batches: list[list[int]] | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._cached_epoch = None
        self._cached_batches = None

    def _costs(self, index: int) -> tuple[float, float, float]:
        item = self.lengths[index]
        video_frames = max(1.0, float(item["video_frames"]))
        action_frames = max(1.0, float(item["action_frames"]))
        action_fps = max(1e-6, float(item.get("action_fps", item["source_fps"])))
        video_cost = video_frames / float(self.max_video_frames)
        action_time_frames = action_frames / action_fps * self.target_video_fps
        action_cost = action_time_frames / float(self.max_video_frames)
        return video_cost, action_cost, max(video_cost, action_cost)

    def _batch_stats(self, batch: Sequence[int]) -> tuple[int, float, float, float, float]:
        if not batch:
            return 0, 0.0, 0.0, 1.0, 0.0
        video_costs = []
        action_costs = []
        primary_costs = []
        for index in batch:
            video_cost, action_cost, primary = self._costs(index)
            video_costs.append(video_cost)
            action_costs.append(action_cost)
            primary_costs.append(primary)
        count = len(batch)
        padded_video_cost = count * max(video_costs)
        padded_action_cost = count * max(action_costs)
        min_primary = max(min(primary_costs), 1e-9)
        length_ratio = max(primary_costs) / min_primary
        primary = max(primary_costs)
        return count, padded_video_cost, padded_action_cost, length_ratio, primary

    def _fits(self, batch: Sequence[int], index: int) -> bool:
        candidate = [*batch, index]
        count, padded_video_cost, padded_action_cost, length_ratio, _ = self._batch_stats(candidate)
        if count > self.max_samples_per_batch:
            return False
        if padded_video_cost > self.target_padded_packs + 1e-9:
            return False
        if padded_action_cost > self.target_padded_packs + 1e-9:
            return False
        return length_ratio <= self.max_length_ratio + 1e-9

    def _make_batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)

        # 在局部随机桶内按长度降序做 first-fit。这样每个 batch 通常由
        # 相近长度样本组成，同时短样本会自然填满固定预算。
        bucket_size = max(
            1,
            int(round(self.target_padded_packs)) * self.bucket_size_multiplier * 4,
        )
        batches: list[list[int]] = []
        for start in range(0, len(indices), bucket_size):
            bucket = indices[start : start + bucket_size]
            bucket.sort(key=lambda idx: self._costs(idx)[2], reverse=True)
            current: list[int] = []
            for index in bucket:
                if current and not self._fits(current, index):
                    batches.append(current)
                    current = [index]
                else:
                    current.append(index)
            if current:
                batches.append(current)

        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def _batches(self) -> list[list[int]]:
        if self._cached_batches is None or self._cached_epoch != self.epoch:
            self._cached_batches = self._make_batches()
            self._cached_epoch = self.epoch
        return self._cached_batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._batches()

    def __len__(self) -> int:
        return len(self._batches())
