from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pandas as pd
import pytest
import torch

from dataset.lerobot_dataset import LeRobotDataset
from dataset.temporal_sampling import build_temporal_sampling_plan, normalize_temporal_sampling_config
from dataset.vjepa_feature_cache import normalize_visual_feature_cache_config, visual_encoder_metadata
from scripts.preflight_v3_data import (
    _configure_preflight_batch,
    _configured_sharded_splits,
    _validate_v3_batch,
)
from train.common.config import load_config, validate_experiment_config
from train.train import (
    _apply_run_subdir,
    _move_v3_batch,
    _resolve_v3_training_steps,
    _v3_batch_config_hash,
    _v3_wandb_payload,
)


def test_v3_configs_parse_without_changing_v2_dispatch():
    for path in (
        "configs/train/v3_stage1_action_representation.yaml",
        "configs/train/v3_stage1_action_representation_cached.yaml",
        "configs/train/v3_stage1_action_representation_sharded.yaml",
        "configs/train/v3_stage1_action_representation_siglip_only.yaml",
        "configs/train/v3_stage1_action_representation_siglip_only_all_human_dexjoco.yaml",
        "configs/train/v3_stage1_action_representation_ibot_only.yaml",
        "configs/train/v3_stage1_action_decoder.yaml",
        "configs/train/v2_stage1_action_query.yaml",
    ):
        validate_experiment_config(load_config(path))


def test_v3_stage1_ablation_configs_select_exactly_one_objective():
    siglip = load_config(
        "configs/train/v3_stage1_action_representation_siglip_only.yaml"
    )
    ibot = load_config(
        "configs/train/v3_stage1_action_representation_ibot_only.yaml"
    )

    assert siglip["training"]["loss_weights"] == {"siglip": 1.0, "ibot": 0.0}
    assert siglip["data"]["load_visual"] is True
    assert ibot["training"]["loss_weights"] == {"siglip": 0.0, "ibot": 1.0}
    assert ibot["data"]["load_visual"] is False
    assert siglip["training"]["max_samples"] == 11_117_568
    assert ibot["training"]["max_samples"] == 11_117_568
    assert siglip["training"]["max_steps"] == 21_714
    assert ibot["training"]["max_steps"] == 21_714
    assert siglip["training"]["epochs"] == ibot["training"]["epochs"] == 3
    assert len(siglip["data"]["sharded_records"]["sources"]) == 2
    assert len(ibot["data"]["sharded_records"]["sources"]) == 2


def test_v3_stage1_siglip_only_full_mixture_includes_dexjoco():
    cfg = load_config(
        "configs/train/v3_stage1_action_representation_siglip_only_all_human_dexjoco.yaml"
    )

    sharded = cfg["data"]["sharded_records"]
    assert sharded["expected_dataset_names"] == ["EgoDex", "EgoVerse", "DexJoCo"]
    assert [source["expected_dataset_names"] for source in sharded["sources"]] == [
        ["EgoDex", "DexJoCo"],
        ["EgoVerse"],
    ]
    assert sharded["sources"][0]["index_path"].endswith(
        "egodex_dexjoco_all_int8_sharded.parquet"
    )
    assert cfg["training"]["loss_weights"] == {"siglip": 1.0, "ibot": 0.0}
    assert cfg["training"]["max_samples"] == 11_148_288
    assert cfg["training"]["max_steps"] == 21_774


def test_v3_stage1_validation_rejects_no_active_objective():
    cfg = load_config("configs/train/v3_stage1_action_representation_ibot_only.yaml")
    cfg["training"]["loss_weights"] = {"siglip": 0.0, "ibot": 0.0}
    with pytest.raises(ValueError, match="at least one|requires SigLIP"):
        validate_experiment_config(cfg)


def test_v3_action_mae_configs_define_a_full_d324_temporary_decoder():
    mae = load_config("configs/train/v3_stage1_action_mae.yaml")
    validate_experiment_config(mae)
    assert mae["data"]["load_visual"] is False
    assert mae["training"]["loss_weights"] == {
        "siglip": 0.0, "ibot": 0.0, "action_mae": 1.0,
    }
    assert mae["model"]["action_mae_decoder"]["action_dim"] == 324
    assert mae["model"]["action_mae_decoder"]["target_layout"] == "full"
    assert mae["model"]["v3_encoder"]["action"]["layer_aggregation"]["last_k"] == 3
    assert [entry["name"] for entry in mae["data"]["dataset_paths"]] == [
        "EgoDex", "EgoVerse",
    ]
    assert mae["data"]["sharded_records"]["expected_dataset_names"] == [
        "EgoDex", "EgoVerse",
    ]
    assert mae["training"]["batch_size"] == 1536
    assert mae["training"]["max_steps"] == 30000

    decoder = load_config("configs/train/v3_stage1_action_mae_production_decoder.yaml")
    validate_experiment_config(decoder)
    assert decoder["experiment"]["stage"] == "v3_decoder_train"
    assert decoder["model"]["action_decoder"]["action_dim"] == 198
    assert [entry["name"] for entry in decoder["data"]["dataset_paths"]] == ["DexJoCo"]
    assert decoder["data"]["sharded_records"]["enabled"] is False

    stage2 = load_config("configs/train/v3_stage2_base_action_mae_ablation.yaml")
    validate_experiment_config(stage2)
    codec = stage2["model"]["latent_codec"]
    assert codec["extraction"] == {"mode": "last_k_mean", "last_k": 3}
    assert "last3_layer_sum_mean" in codec["representation_version"]
    assert "action_mae" in codec["statistics_path"]


def test_v3_stage1_validation_requires_visual_data_for_siglip():
    cfg = load_config("configs/train/v3_stage1_action_representation_siglip_only.yaml")
    cfg["data"]["load_visual"] = False
    with pytest.raises(ValueError, match="load_visual"):
        validate_experiment_config(cfg)


def test_v3_stage1_action_only_batch_skips_visual_transfer():
    item = {
        "demo_action": torch.randn(2, 30, 324),
        "valid_mask": torch.ones(2, 30, 324),
        "action_sources": ["action", "action"],
    }
    moved = _move_v3_batch(
        item, torch.device("cpu"), stage="v3_stage1_pretrain"
    )
    assert set(moved) == {"action", "valid_mask"}


def test_v3_preflight_batch_override_keeps_sharded_sampler_consistent():
    cfg = load_config("configs/train/v3_stage1_action_representation_ibot_only.yaml")
    _configure_preflight_batch(cfg, 1)

    assert cfg["training"]["batch_size"] == 1
    assert cfg["data"]["train_loader_batch_size"] == 1
    assert cfg["data"]["drop_last"] is False
    assert cfg["data"]["siglip_temporal_diversity"]["enabled"] is False
    assert cfg["data"]["sharded_records"]["min_unique_tasks_per_batch"] == 0
    assert _configured_sharded_splits(cfg) == {"train"}


def test_v3_sample_budget_repeats_for_each_configured_epoch():
    assert _resolve_v3_training_steps(
        {
            "max_samples": 4_000_000,
            "epochs": 5,
            "gradient_accumulation_steps": 1,
        },
        batch_size=128,
    ) == (31_250, 156_250, 5)


def test_v3_explicit_max_steps_remains_a_total_step_budget():
    assert _resolve_v3_training_steps(
        {"max_steps": 12_345},
        batch_size=128,
    ) == (12_345, 12_345, 1)


def test_v3_explicit_max_steps_caps_an_epoch_sample_budget():
    assert _resolve_v3_training_steps(
        {
            "max_samples": 11_117_568,
            "epochs": 7,
            "max_steps": 50_000,
        },
        batch_size=1_536,
    ) == (7_238, 50_000, 7)


def test_v3_epoch_budget_does_not_invalidate_batch_calibration():
    base = {"training": {"batch_size": 128, "max_samples": 4_000_000}}
    repeated = {
        "training": {
            "batch_size": 128,
            "max_samples": 4_000_000,
            "epochs": 5,
        }
    }
    assert _v3_batch_config_hash(base) == _v3_batch_config_hash(repeated)


def test_v3_validation_rejects_extra_stage1_loss():
    cfg = load_config("configs/train/v3_stage1_action_representation_cached.yaml")
    cfg["training"]["loss_weights"]["action_rec"] = 1.0
    with pytest.raises(ValueError, match="forbids"):
        validate_experiment_config(cfg)


def test_v3_stage1_uses_last_two_action_layers_and_final_visual_layer():
    cfg = load_config("configs/train/v3_stage1_action_representation_cached.yaml")
    action_cfg = cfg["model"]["v3_encoder"]["action"]
    visual_cfg = cfg["model"]["v3_encoder"]["visual"]
    assert action_cfg["output_layer"] == "final"
    assert action_cfg["layer_aggregation"] == {
        "enabled": True,
        "last_k": 2,
        "mode": "sum",
        "normalize_each_layer": True,
        "scale": "mean",
    }
    assert visual_cfg["layer_aggregation"]["enabled"] is False
    assert "final_layer" in visual_cfg["v3_cache_identity"]["representation_version"]
    assert "final_layer" in cfg["data"]["visual_feature_cache"]["cache_dir"]


def test_v3_validation_rejects_action_last_k_larger_than_tower_depth():
    cfg = load_config("configs/train/v3_stage1_action_representation_cached.yaml")
    cfg["model"]["v3_encoder"]["action"]["layer_aggregation"] = {
        "enabled": True,
        "last_k": 9,
    }
    with pytest.raises(ValueError, match="last_k"):
        validate_experiment_config(cfg)


def test_v3_decoder_outputs_each_hands_d99_prefix():
    cfg = load_config("configs/train/v3_stage1_action_decoder.yaml")
    decoder = cfg["model"]["action_decoder"]
    assert decoder == {
        "horizon": 30,
        "max_horizon": 30,
        "action_dim": 198,
        "target_layout": "bimanual_prefix",
        "source_hand_dim": 162,
        "output_hand_dim": 99,
        "decoder_dim": 512,
        "depth": 5,
        "num_heads": 8,
        "mlp_ratio": 4.0,
        "dropout": 0.1,
    }
    assert cfg["training"]["decoder_latent_noise"] == {
        "enabled": True,
        "normalization": "feature_stats",
        "distribution": "uniform",
        "tau": 0.05,
        "clean_probability": 0.25,
        "warmup_steps": 5000,
        "eps": 1e-5,
    }
    assert cfg["wandb"] == {
        "enabled": True,
        "project": "dexterous-v3-decoder",
        "run_name": None,
        "init_timeout": 120,
    }


def test_v3_decoder_uses_an_isolated_run_directory_by_default():
    cfg = load_config("configs/train/v3_stage1_action_decoder.yaml")
    cfg["runtime"]["run_tag"] = "v3_action_decoder_20260827_153000"
    args = Namespace(
        _output_dir_from_runtime=True,
        _checkpoint_dir_from_runtime=True,
        wandb_run_name=None,
    )

    output_dir, checkpoint_dir = _apply_run_subdir(
        cfg,
        args,
        stage="v3_decoder_train",
        output_dir=Path(cfg["runtime"]["output_dir"]),
        checkpoint_dir=Path(cfg["runtime"]["checkpoint_dir"]),
    )

    assert output_dir == Path(
        "outputs/v3_action_decoder/v3_action_decoder_20260827_153000"
    )
    assert checkpoint_dir == Path(
        "checkpoints/v3_action_decoder/v3_action_decoder_20260827_153000"
    )
    assert args.wandb_run_name == "v3_action_decoder_20260827_153000"


def test_v3_decoder_keeps_action_only_throughput_overrides():
    cfg = load_config("configs/train/v3_stage1_action_decoder.yaml")

    assert cfg["training"]["batch_size"] == 512
    assert cfg["data"]["train_loader_batch_size"] == 64
    assert cfg["data"]["num_workers"] == 32
    assert cfg["data"]["max_num_workers"] == 32
    assert cfg["data"]["prefetch_factor"] == 4
    assert cfg["data"]["pin_memory"] is False


def test_v3_wandb_payload_maps_decoder_noise_and_gradient_metrics():
    payload = _v3_wandb_payload(
        {
            "loss": 1.2,
            "decoder_loss": 1.1,
            "decoder_grad_norm": 2.3,
            "decoder_latent_noise_std": 0.02,
            "decoder_latent_noise_ratio": 0.03,
            "decoder_latent_noise_tau": 0.05,
            "decoder_latent_clean_fraction": 0.25,
            "decoder_latent_feature_std": 0.7,
        },
        global_step=42,
        learning_rate=2e-4,
    )
    assert payload["global_step"] == 42
    assert payload["loss/decoder"] == 1.1
    assert payload["train/decoder_grad_norm"] == 2.3
    assert payload["decoder/latent_noise_std"] == 0.02
    assert payload["decoder/latent_noise_ratio"] == 0.03
    assert payload["decoder/latent_noise_tau"] == 0.05
    assert payload["decoder/latent_clean_fraction"] == 0.25
    assert payload["decoder/latent_feature_std"] == 0.7


def test_v3_validation_rejects_full_d324_decoder_output():
    cfg = load_config("configs/train/v3_stage1_action_decoder.yaml")
    cfg["model"]["action_decoder"]["action_dim"] = 324
    with pytest.raises(ValueError, match="D198"):
        validate_experiment_config(cfg)


def test_v3_validation_requires_a_clean_noisy_decoder_mix():
    cfg = load_config("configs/train/v3_stage1_action_decoder.yaml")
    cfg["training"]["decoder_latent_noise"]["clean_probability"] = 0.0
    with pytest.raises(ValueError, match="clean_probability"):
        validate_experiment_config(cfg)


def test_dense_cache_is_supported_and_v3_fingerprint_is_opt_in():
    normalized = normalize_visual_feature_cache_config({"enabled": True, "format": "dense"})
    assert normalized["format"] == "dense"
    v2_meta = visual_encoder_metadata({"type": "vjepa2_1", "output_dim": 1024})
    v3_meta = visual_encoder_metadata({
        "type": "vjepa2_1", "output_dim": 1024,
        "v3_cache_identity": {"spatial_grid": 24, "window_frames": 4},
    })
    assert "v3_cache_identity" not in v2_meta
    assert v3_meta["v3_cache_identity"]["spatial_grid"] == 24


def test_temporal_config_carries_physical_window_duration():
    cfg = normalize_temporal_sampling_config({
        "enabled": True, "mode": "video_action_target_fps",
        "video_fps": 4, "action_fps": 30, "max_video_frames": 4,
        "window_action_frames": 30, "window_duration_seconds": 1.0,
    })
    assert cfg["window_duration_seconds"] == 1.0
    plan = build_temporal_sampling_plan(
        num_frames=30,
        timestamps=[index / 30.0 for index in range(30)],
        config=cfg,
    )
    assert plan.video_indices.size == 4
    assert plan.action_indices.size == 30


def test_require_explicit_action_disables_state_shift_fallback():
    dataset = LeRobotDataset.__new__(LeRobotDataset)
    dataset.require_explicit_action = True
    state = [list(map(float, range(324))) for _ in range(30)]
    frame = pd.DataFrame({"observation.state": state})
    with pytest.raises(ValueError, match="显式 action"):
        dataset._extract_state_action_and_valid_masks(frame, context="DexJoCo smoke")


def test_v3_preflight_accepts_batched_dense_cache_shape():
    batch_size = 2
    _validate_v3_batch(
        {
            "demo_action": torch.zeros(batch_size, 30, 324),
            "valid_mask": torch.ones(batch_size, 30, 324, dtype=torch.bool),
            "action_sources": ["action"] * batch_size,
            "data_schemas": ["d324_state_action_camera_v4"] * batch_size,
            "demo_vision_features": torch.zeros(batch_size, 1, 2, 576, 1024),
            "vision_attention_mask": torch.ones(batch_size, 1, dtype=torch.bool),
        },
        label="test",
        feature_source="precomputed",
    )
