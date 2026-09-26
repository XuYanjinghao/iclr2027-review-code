"""Actor-only native DP observations paired with cached Stage-1 latents."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Dict, Mapping

import torch

from dataset.dexjoco_native_dp_dataset import DexJoCoNativeDPDataset


LATENT_NORMALIZER_FORMAT = "dexjoco_latent_standard_v1"


def fit_or_load_latent_normalizer(
    cache_root: str | Path,
    *,
    split: str,
    latent_dim: int,
    statistics_path: str | Path | None = None,
    force: bool = False,
    std_floor: float = 1e-6,
) -> dict[str, Any]:
    """Fit per-channel statistics over valid Stage-1 tokens in one split."""
    root = Path(cache_root).expanduser().resolve()
    manifest_path = root / split / "manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Stage-1 latent manifest does not exist: {manifest_path}")
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    stats_path = (
        Path(statistics_path).expanduser().resolve()
        if statistics_path is not None
        else root / split / "latent_normalizer.json"
    )
    if not force and stats_path.is_file():
        saved = json.loads(stats_path.read_text(encoding="utf-8"))
        if (
            saved.get("format") == LATENT_NORMALIZER_FORMAT
            and saved.get("manifest_sha256") == manifest_sha256
            and int(saved.get("latent_dim", -1)) == int(latent_dim)
        ):
            return saved

    total = torch.zeros(int(latent_dim), dtype=torch.float64)
    total_sq = torch.zeros_like(total)
    valid_token_count = 0
    sample_count = 0
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if str(record.get("role")) != "window":
                continue
            payload = torch.load(
                Path(record["cache_path"]).expanduser().resolve(),
                map_location="cpu",
                weights_only=False,
            )
            latent = payload["target_fused_tokens"].to(dtype=torch.float64)
            validity = payload["target_fused_token_validity"].bool()
            if latent.ndim != 2 or latent.shape[1] != int(latent_dim):
                raise ValueError(
                    f"latent statistics shape mismatch in {record['cache_path']}: "
                    f"{tuple(latent.shape)}"
                )
            selected = latent[validity]
            if selected.numel() == 0:
                continue
            total += selected.sum(dim=0)
            total_sq += selected.square().sum(dim=0)
            valid_token_count += int(selected.shape[0])
            sample_count += 1
    if valid_token_count == 0:
        raise RuntimeError(f"no valid Stage-1 latent tokens found in {manifest_path}")
    mean = total / valid_token_count
    variance = (total_sq / valid_token_count - mean.square()).clamp_min(0.0)
    std = variance.sqrt().clamp_min(float(std_floor))
    stats = {
        "format": LATENT_NORMALIZER_FORMAT,
        "normalization": "per_channel_standard",
        "split": str(split),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "latent_dim": int(latent_dim),
        "sample_count": int(sample_count),
        "valid_token_count": int(valid_token_count),
        "std_floor": float(std_floor),
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def validate_latent_normalizer(
    stats: Mapping[str, Any], *, latent_dim: int
) -> dict[str, Any]:
    normalized = dict(stats)
    if normalized.get("format") != LATENT_NORMALIZER_FORMAT:
        raise ValueError(f"unsupported latent normalizer format: {normalized.get('format')!r}")
    if int(normalized.get("latent_dim", -1)) != int(latent_dim):
        raise ValueError(
            f"latent normalizer dim mismatch: {normalized.get('latent_dim')} != {latent_dim}"
        )
    mean = torch.as_tensor(normalized.get("mean"), dtype=torch.float32)
    std = torch.as_tensor(normalized.get("std"), dtype=torch.float32)
    if mean.shape != (int(latent_dim),) or std.shape != mean.shape:
        raise ValueError("latent normalizer mean/std must be one-dimensional latent_dim arrays")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not torch.all(std > 0):
        raise ValueError("latent normalizer mean/std must be finite and std must be positive")
    return normalized


class DexJoCoLatentDPDataset(DexJoCoNativeDPDataset):
    """Standalone DP samples without Stage-2 intent/actor pair construction."""

    def attach_latent_targets(
        self,
        *,
        cache_dir: str | Path,
        latent_horizon: int,
        latent_dim: int,
        cache_version: int,
        semantics_signature: str,
        latent_normalizer: Mapping[str, Any],
    ) -> None:
        cache_root = Path(cache_dir).expanduser().resolve()
        manifest_path = cache_root / self.split / "manifest.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Stage-1 latent manifest does not exist: {manifest_path}")

        combinations: list[tuple[int, int, str]] = []
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if str(record.get("role")) != "window":
                    continue
                ep_idx = int(record["global_ep_idx"])
                start_idx = int(record["actor_start_idx"])
                cache_path = Path(record["cache_path"]).expanduser().resolve()
                if not 0 <= ep_idx < len(self.episodes):
                    raise ValueError(f"latent manifest episode index out of range: {ep_idx}")
                combinations.append((ep_idx, start_idx, str(cache_path)))
        if not combinations:
            raise RuntimeError(f"no window latents found in {manifest_path}")
        combinations.sort(key=lambda item: (item[0], item[1]))

        self._latent_dp_combinations = combinations
        self._latent_horizon = int(latent_horizon)
        self._latent_dim = int(latent_dim)
        self._latent_cache_version = int(cache_version)
        self._latent_semantics_signature = str(semantics_signature)
        self._latent_normalizer = validate_latent_normalizer(
            latent_normalizer, latent_dim=self._latent_dim
        )
        self._latent_mean = torch.as_tensor(
            self._latent_normalizer["mean"], dtype=torch.float32
        )
        self._latent_std = torch.as_tensor(
            self._latent_normalizer["std"], dtype=torch.float32
        )
        print(
            "[dexjoco-latent-dp] actor-only dataset attached: "
            f"samples={len(combinations)}, target=H{self._latent_horizon}x{self._latent_dim}, "
            "normalization=per_channel_standard, intent_loaded=False, stage2_pairing=False",
            flush=True,
        )

    def __len__(self) -> int:
        combinations = getattr(self, "_latent_dp_combinations", None)
        return len(combinations) if combinations is not None else super().__len__()

    def _load_latent(
        self, path: str, *, expected_target_start: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("cache_format") != "dex_v2_stage1_latent":
            raise ValueError(f"invalid Stage-1 latent cache format: {path}")
        if int(payload.get("cache_version", -1)) != self._latent_cache_version:
            raise ValueError(
                f"Stage-1 latent cache version mismatch in {path}: "
                f"{payload.get('cache_version')} != {self._latent_cache_version}"
            )
        metadata = dict(payload.get("metadata", {}))
        cached_target_start = int(metadata.get("actor_start_idx", -1))
        if cached_target_start != int(expected_target_start):
            raise ValueError(
                f"latent manifest/cache start mismatch in {path}: "
                f"{cached_target_start} != {expected_target_start}"
            )
        signature = str(metadata.get("window_semantics_signature", ""))
        if signature != self._latent_semantics_signature:
            raise ValueError(
                f"Stage-1 latent semantics mismatch in {path}: "
                f"{signature!r} != {self._latent_semantics_signature!r}"
            )
        latent = payload["target_fused_tokens"].float()
        validity = payload["target_fused_token_validity"].bool()
        expected = (self._latent_horizon, self._latent_dim)
        if tuple(latent.shape) != expected:
            raise ValueError(
                f"latent target shape mismatch in {path}: {tuple(latent.shape)} != {expected}"
            )
        if tuple(validity.shape) != (self._latent_horizon,):
            raise ValueError(
                f"latent validity shape mismatch in {path}: {tuple(validity.shape)}"
            )
        decoded_action = payload["action_gt"].float()
        decoded_action_mask = payload["action_gt_valid_mask"].float()
        expected_action = (self._latent_horizon, 44)
        if tuple(decoded_action.shape) != expected_action:
            raise ValueError(
                f"cached action target shape mismatch in {path}: "
                f"{tuple(decoded_action.shape)} != {expected_action}"
            )
        if tuple(decoded_action_mask.shape) != expected_action:
            raise ValueError(
                f"cached action mask shape mismatch in {path}: "
                f"{tuple(decoded_action_mask.shape)} != {expected_action}"
            )
        latent = (latent - self._latent_mean) / self._latent_std
        return (
            latent,
            validity.unsqueeze(-1).expand_as(latent).float(),
            decoded_action,
            decoded_action_mask,
            int(metadata.get("action_start_t", -1)),
        )

    def __getitem__(self, index: int) -> Dict[str, Any]:
        ep_idx, target_start_idx, cache_path = self._latent_dp_combinations[index]
        latent, latent_mask, decoded_action, decoded_action_mask, cached_action_start = self._load_latent(
            cache_path, expected_target_start=target_start_idx
        )
        if cached_action_start < 0:
            raise ValueError(f"latent cache has no valid action_start_t: {cache_path}")
        # The cache payload records the exact source-frame action window used
        # by Stage-1.  It is authoritative; the legacy mapping cache can wrap
        # at episode tails and must not drive standalone DP observation time.
        actor = self._load_actor_episode(ep_idx, start_idx=cached_action_start)
        actual_actor_start = int(actor["start_idx"])
        if actual_actor_start != cached_action_start:
            raise ValueError(
                "latent/DP observation temporal alignment mismatch: "
                f"actor={actual_actor_start}, cache_action_start={cached_action_start}, "
                f"path={cache_path}"
            )
        episode = self.episodes[ep_idx]
        return {
            "actor_vision_features": actor["vision"],
            "actor_proprio": actor["proprio"],
            "actor_valid_mask": actor["proprio_valid_mask"],
            "action_gt": latent,
            "action_gt_valid_mask": latent_mask,
            "decoded_action_gt": decoded_action,
            "decoded_action_gt_valid_mask": decoded_action_mask,
            "task_id": episode.get("task_id"),
            "raw_task_id": episode.get("raw_task_id", episode.get("task_id")),
            "actor_ep_idx": ep_idx,
            "actor_start_idx": actual_actor_start,
            "latent_start_idx": target_start_idx,
        }
