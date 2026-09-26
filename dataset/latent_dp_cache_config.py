"""Resolve the V2 cache producer paired with standalone latent DP training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from dataset.stage1_latent_cache import with_stage1_latent_cache_namespace
from train.common.config_loader import load_config


def resolve_latent_dp_precompute_config(
    training_config: Mapping[str, Any],
    *,
    project_root: str | Path,
) -> tuple[dict[str, Any], str]:
    root = Path(project_root).resolve()
    model_cfg = dict(training_config.get("model", {}))
    data_cfg = dict(training_config.get("data", {}))
    latent_cfg = dict(data_cfg.get("latent_cache", {}))
    source_value = latent_cfg.get("precompute_config")
    if not source_value:
        raise ValueError("data.latent_cache.precompute_config is required")
    source_path = Path(source_value).expanduser()
    if not source_path.is_absolute():
        source_path = root / source_path
    producer = load_config(source_path.resolve())

    decoder_cfg = dict(model_cfg.get("latent_decoder", {}))
    checkpoint = decoder_cfg.get("stage1_checkpoint")
    if not checkpoint:
        raise ValueError("model.latent_decoder.stage1_checkpoint is required")
    producer.setdefault("training", {}).setdefault("stage2", {})[
        "stage1_checkpoint"
    ] = str(checkpoint)

    common_cfg = dict(producer.get("common", {}))
    bottleneck_cfg = dict(dict(producer.get("model", {})).get("latent_bottleneck", {}))
    producer_cache_cfg = dict(dict(producer.get("data", {})).get("stage1_latent_cache", {}))
    if str(producer_cache_cfg.get("cache_layout")) != "dataset_root":
        raise ValueError("standalone latent DP cache producer must use cache_layout=dataset_root")
    producer_cache_dir = Path(str(producer_cache_cfg.get("cache_dir", "")))
    consumer_cache_dir = Path(str(latent_cfg.get("cache_dir", "")))
    suffix = producer_cache_dir.parts
    if not suffix or consumer_cache_dir.parts[-len(suffix):] != suffix:
        raise ValueError(
            "standalone latent DP cache_dir must end with the producer cache_dir: "
            f"training={consumer_cache_dir}, producer={producer_cache_dir}"
        )
    expected = {
        "latent_horizon": int(common_cfg.get("pred_horizon", -1)),
        "latent_dim": int(bottleneck_cfg.get("output_dim", -1)),
        "cache_version": int(producer_cache_cfg.get("required_window_cache_version", -1)),
        "semantics_signature": str(producer_cache_cfg.get("window_semantics_signature", "")),
    }
    actual = {
        "latent_horizon": int(model_cfg.get("latent_horizon", -1)),
        "latent_dim": int(model_cfg.get("latent_dim", -1)),
        "cache_version": int(latent_cfg.get("required_cache_version", -1)),
        "semantics_signature": str(latent_cfg.get("semantics_signature", "")),
    }
    if actual != expected:
        raise ValueError(
            "standalone latent DP and cache producer contracts differ: "
            f"training={actual}, producer={expected}"
        )

    namespaced = with_stage1_latent_cache_namespace(
        producer_cache_cfg,
        producer,
        project_root=root,
    )
    namespace = str(namespaced["cache_namespace"])
    producer.setdefault("data", {})["stage1_latent_cache"] = {
        **producer_cache_cfg,
        "cache_namespace": namespace,
    }
    return producer, namespace
