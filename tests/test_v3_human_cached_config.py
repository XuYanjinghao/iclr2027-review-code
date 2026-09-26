from pathlib import Path

import torch

from train.common.config import load_config, validate_experiment_config
from train.train import _move_v3_batch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs/train/v3_stage1_action_representation_human_cached.yaml"
SHARDED_CONFIG_PATH = PROJECT_ROOT / "configs/train/v3_stage1_action_representation_human_sharded.yaml"
INT8_SHARDED_CONFIG_PATH = PROJECT_ROOT / "configs/train/v3_stage1_action_representation_human_int8_sharded.yaml"


def test_v3_human_cached_config_reuses_human_feature_cache_without_record_shards():
    cfg = load_config(CONFIG_PATH)
    validate_experiment_config(cfg)

    data = cfg["data"]
    sources = {entry["name"]: entry for entry in data["dataset_paths"]}
    assert set(sources) == {"EgoDex", "EgoVerse"}
    assert all(entry["required_data_schema"] == "d324_state_action_camera_v4" for entry in sources.values())
    assert data["visual_feature_cache"]["enabled"] is True
    assert data["visual_feature_cache"]["granularity"] == "window"
    assert data["visual_feature_cache"]["strict_metadata"] is True
    assert data["sharded_records"]["enabled"] is False
    assert data["num_workers"] == 32
    assert data["max_num_workers"] == 32
    assert data["train_loader_batch_size"] == 64
    assert data["prefetch_factor"] == 2
    assert data["pin_memory"] is True
    assert data["async_batch_pin_memory"] is False
    assert data["fixed_subset"]["enabled"] is True
    assert data["fixed_subset"]["sample_count"] == 1_799_680
    assert data["fixed_subset"]["seed"] == 42
    assert cfg["training"]["batch_size"] == 1_536
    assert cfg["training"]["max_samples"] == 1_799_680
    assert cfg["training"]["epochs"] == 9
    assert cfg["training"]["save_every_steps"] == 1_172
    assert cfg["runtime"]["create_run_subdir"] is True


def test_cpu_smoke_promotes_fp16_cached_visual_features_to_fp32():
    item = {
        "demo_action": torch.zeros(1, 30, 324),
        "valid_mask": torch.ones(1, 30, 324),
        "demo_vision_features": torch.zeros(1, 1, 2, 576, 1024, dtype=torch.float16),
        "vision_attention_mask": torch.ones(1, 2, dtype=torch.bool),
        "action_sources": ["action"],
        "equivalence_ids": [None],
        "task_ids": ["human-smoke"],
    }

    moved = _move_v3_batch(item, torch.device("cpu"), stage="v3_stage1_pretrain")

    assert moved["visual_features"].dtype == torch.float32


def test_v3_human_sharded_config_reuses_archived_tensor_shards_by_filtered_index():
    cfg = load_config(SHARDED_CONFIG_PATH)
    validate_experiment_config(cfg)
    data = cfg["data"]
    shard = data["sharded_records"]
    assert shard["enabled"] is True
    assert shard["split"] == "train"
    assert shard["allow_index_subset"] is True
    assert shard["expected_cache_identity"] == "v3_records_5e80f2fb71fc3cdb"
    assert shard["expected_dataset_names"] == ["EgoDex", "EgoVerse"]
    assert shard["macroblock_shards"] == 4
    assert shard["read_ahead_chunk_mib"] == 1
    assert shard["staging_dir"] == "runtime/v3_shard_staging"
    assert shard["staging_copy_command"] == "runtime/bin/v3_direct_copy"
    assert shard["staging_io_depth"] == 32
    assert data["fixed_subset"]["enabled"] is False
    assert cfg["training"]["batch_size"] == 1_536
    assert cfg["training"]["max_samples"] == 1_799_680


def test_v3_human_int8_sharded_config_uses_independent_cache_identity():
    cfg = load_config(INT8_SHARDED_CONFIG_PATH)
    validate_experiment_config(cfg)
    shard = cfg["data"]["sharded_records"]
    assert "v3_dense_int8_per_token" in shard["root"]
    assert shard["index_path"].endswith("egodex_egoverse_500h_seed42_int8_sharded.parquet")
    assert shard["expected_cache_identity"] == "v3_records_5e80f2fb71fc3cdb_int8pt_v1"
