from collections.abc import Mapping
from pathlib import Path

import yaml

from dataset.latent_dp_cache_config import resolve_latent_dp_precompute_config
from train.common.config_loader import load_config


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs" / "train"


def _raw_config(name: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))


def test_stage_bases_are_separate_and_own_different_concerns():
    stage1_base = _raw_config("v2_stage1_base.yaml")
    stage2_base = _raw_config("v2_stage2_base.yaml")

    assert stage1_base["experiment"]["stage"] == "stage1_pretrain"
    assert stage2_base["experiment"]["stage"] == "stage2_latent_policy"
    assert "actor_conditioning_mode" not in stage2_base["experiment"]
    assert "model" in stage1_base
    assert "model" in stage2_base
    assert stage2_base["model"]["intent_encoder"]["structure"] == "vjepa2_action_query"
    assert stage2_base["model"]["intent_encoder"]["action_encoder"]["t_patch"] == 8
    assert (
        stage2_base["data"]["statistics_path"]
        == "dataset/action_normalizer_dexjoco_absolute_d324_v1.json"
    )
    assert stage2_base["data"]["visual_feature_cache"]["enabled"] is True
    assert stage2_base["data"]["stage1_latent_cache"]["use_windows"] is True
    assert stage2_base["data"]["num_workers"] == 16
    assert stage2_base["data"]["prefetch_factor"] == 3
    assert stage2_base["data"]["dataset_groups"][0]["name"] == "DexJoCo-DexHand-v2"
    assert stage2_base["training"]["loss_weights"]["decode"] == 1.0
    assert "epochs" not in stage2_base["training"]
    assert stage2_base["training"]["max_steps"] == 30000
    assert stage2_base["training"]["warmup_unit"] == "steps"
    assert stage2_base["training"]["warmup"] == 300
    assert stage2_base["training"]["save_every_unit"] == "steps"
    assert stage2_base["training"]["save_every"] == 4000
    assert stage2_base["training"]["ema"]["save_every_unit"] == "steps"
    assert stage2_base["training"]["ema"]["save_every"] == 4000


def test_d324_action_block_stage1_contract():
    cfg = load_config(CONFIG_DIR / "v2_stage1_action_block_native44.yaml")

    assert cfg["experiment"]["stage"] == "stage1_pretrain"
    assert cfg["common"]["action_dim"] == 324
    assert cfg["common"]["pred_horizon"] == 30
    assert cfg["data"]["dataset_variant"] == "human_lerobot"
    assert [entry["name"] for entry in cfg["data"]["dataset_paths"]] == [
        "EgoDex", "EgoVerse", "DexJoCo"
    ]
    assert all(entry.get("statistics_path") for entry in cfg["data"]["dataset_paths"])
    assert all(
        entry.get("visual_feature_cache", {}).get("identity_policy") == "visual_only"
        for entry in cfg["data"]["dataset_paths"]
    )
    sampling = cfg["data"]["temporal_sampling"]
    assert sampling["window_action_frames"] == 30
    assert sampling["action_fps"] == 30.0
    assert sampling["max_video_frames"] == 4
    assert sampling["video_fps"] == 4.0
    assert sampling["enumerate_windows"] is True
    assert sampling["window_stride"] == 30
    cache = cfg["data"]["visual_feature_cache"]
    assert cache["enabled"] is True
    assert cache["granularity"] == "window"
    action_encoder = cfg["model"]["intent_encoder"]["action_encoder"]
    assert action_encoder["action_space"] == "human_mano"
    assert action_encoder["action_dim"] == 324
    assert action_encoder["t_patch"] == 8
    assert action_encoder["support_bimanual"] is True
    action_decoder = cfg["model"]["action_decoder"]
    assert action_decoder["action_dim"] == 198
    assert action_decoder["target_layout"] == "bimanual_prefix"
    assert action_decoder["source_hand_dim"] == 162
    assert action_decoder["output_hand_dim"] == 99
    assert cfg["model"]["latent_bottleneck"]["output_dim"] == 128
    assert cfg["model"]["latent_dit_policy"]["policy_tokens"] == "auto"
    assert cfg["model"]["latent_dit_policy"]["intent_cond_len"] == 48
    probabilities = cfg["training"]["stage1_reconstruction_mask_schedule"]["probabilities"]
    assert probabilities == {"partial": 0.40, "clean": 0.10, "video_only": 0.50}
    assert cfg["training"]["alignment_monitor"]["enabled"] is True
    assert cfg["training"]["loss_weights"] == {
        "action_rec": 1.0,
        "action_velocity": 0.0,
        "global_alignment": 0.05,
        "vam": 0.0,
        "flow": 0.0,
        "decode": 0.0,
    }


def test_spatiotemporal_ablation_enables_all_three_fixes_and_isolated_cache():
    cfg = load_config(
        CONFIG_DIR / "v2_stage2_encoded_state_latent_space_REPA_spatiotemporal_ablation.yaml"
    )

    assert cfg["common"]["pred_horizon"] == 16
    assert cfg["model"]["latent_dit_policy"]["enable_repa"] is True
    assert (
        cfg["model"]["latent_dit_policy"]["action_position_encoding"]
        == "factorized_temporal_rope_group_embedding"
    )
    assert cfg["data"]["actor_visual_precompute"] == "online_vjepa_two_frames"
    assert cfg["data"]["target_visual_selection"] == "adjacent_vjepa_tokens"
    assert cfg["data"]["stage1_latent_cache"]["required_window_cache_version"] == 3
    assert "spatiotemporal_ablation" in cfg["data"]["stage1_latent_cache"]["cache_dir"]

    launcher = (REPO_ROOT / "scripts" / "one_click_train_v2_stage2.sh").read_text(encoding="utf-8")
    assert '8) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_spatiotemporal_ablation.yaml"' in launcher
    assert '7)\n            read -r -p "请输入配置文件路径: " CONFIG_PATH' in launcher
    assert '--batch-size "${VJEPA_CACHE_BATCH_SIZE:-2}"' in launcher
    assert 'STAGE1_CACHE_WINDOW_BATCH="${STAGE1_LATENT_CACHE_WINDOW_BATCH_SIZE:-64}"' in launcher
    assert '--intent_batch_size "${STAGE1_LATENT_CACHE_INTENT_BATCH_SIZE:-32}"' in launcher
    assert '--loader_workers "${STAGE1_LATENT_CACHE_LOADER_WORKERS:-16}"' in launcher
    assert '--device "${STAGE1_LATENT_CACHE_DEVICE:-cuda}"' in launcher
    assert 'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"' in launcher
    assert '--video_decode_threads "${STAGE1_LATENT_CACHE_VIDEO_DECODE_THREADS:-2}"' in launcher
    assert '--writer_workers "${STAGE1_LATENT_CACHE_WRITER_WORKERS:-16}"' in launcher


def test_stage1_experiments_inherit_only_stage1_base():
    action_raw = _raw_config("v2_stage1_action_query.yaml")
    shared_raw = _raw_config("v2_stage1_pretrain.yaml")
    action = load_config(CONFIG_DIR / "v2_stage1_action_query.yaml")
    shared = load_config(CONFIG_DIR / "v2_stage1_pretrain.yaml")

    assert action_raw["extends"] == "v2_stage1_base.yaml"
    assert shared_raw["extends"] == "v2_stage1_base.yaml"
    assert action["model"]["intent_encoder"]["structure"] == "vjepa2_action_query"
    assert action["model"]["intent_encoder"]["fusion"]["type"] == "action_query_cross_attention"
    assert shared["model"]["intent_encoder"]["structure"] == "vjepa2_masked_video"
    assert shared["model"]["intent_encoder"]["fusion"]["type"] == "source_balanced_shared_query"


def test_true_action_d324_uses_10fps_and_eight_frame_action_patches():
    cfg = load_config(CONFIG_DIR / "v2_stage1_action_query_true_action_d324.yaml")

    assert cfg["data"]["temporal_sampling"]["action_fps"] == 10.0
    assert cfg["model"]["intent_encoder"]["action_encoder"]["t_patch"] == 8
    assert cfg["training"]["resume_checkpoint"] is None
    assert cfg["data"]["statistics_path"] is None
    assert cfg["data"]["auto_fit_normalizer"] is False
    sources = {entry["name"]: entry for entry in cfg["data"]["dataset_paths"]}
    assert set(sources) == {"EgoDex", "EgoVerse", "DexJoCo"}
    assert all(source["statistics_path"] for source in sources.values())
    assert sources["EgoDex"]["camera_names"] == ["first_person"]
    assert sources["EgoVerse"]["camera_names"] == ["first_person"]
    assert sources["DexJoCo"]["camera_names"] == [
        "first_person",
        "wrist_left",
        "wrist_right",
    ]


def test_stage2_actor_routes_are_independent_experiment_files():
    direct_raw = _raw_config("v2_stage2_direct_state_latent_space.yaml")
    encoded_raw = _raw_config("v2_stage2_encoded_state_latent_space.yaml")
    direct = load_config(CONFIG_DIR / "v2_stage2_direct_state_latent_space.yaml")
    encoded = load_config(CONFIG_DIR / "v2_stage2_encoded_state_latent_space.yaml")

    assert direct_raw["extends"] == "v2_stage2_base.yaml"
    assert encoded_raw["extends"] == "v2_stage2_base.yaml"
    assert direct_raw["model"] == {"latent_dit_policy": {"proprio_conditioning": "history"}}
    assert encoded_raw["model"] == {"latent_dit_policy": {"proprio_conditioning": None}}
    assert direct_raw["data"] == {"stage1_latent_cache": {"use_windows": False}}
    assert encoded_raw["data"] == {"num_workers": 32, "prefetch_factor": 2}

    assert direct["experiment"]["actor_conditioning_mode"] == "direct_proprio_current_image"
    assert direct["model"]["latent_dit_policy"]["proprio_conditioning"] == "history"
    assert direct["data"]["stage1_latent_cache"]["use_windows"] is False
    assert direct["data"]["num_workers"] == 16
    assert direct["data"]["prefetch_factor"] == 3
    assert "epochs" not in direct["training"]
    assert direct["training"]["max_steps"] == 30000
    assert direct["training"]["warmup"] == 300
    assert direct["training"]["save_every"] == 4000

    assert encoded["experiment"]["actor_conditioning_mode"] == "encoded_actor"
    assert encoded["model"]["latent_dit_policy"]["proprio_conditioning"] is None
    assert encoded["data"]["stage1_latent_cache"]["use_windows"] is True
    assert encoded["data"]["num_workers"] == 32
    assert encoded["data"]["prefetch_factor"] == 2
    assert "epochs" not in encoded["training"]
    assert encoded["training"]["max_steps"] == 30000
    assert encoded["training"]["warmup"] == 300
    assert encoded["training"]["save_every"] == 4000


def test_stage2_direct_state_action_space_changes_only_generation_route():
    raw = _raw_config("v2_stage2_direct_state_action_space.yaml")
    cfg = load_config(CONFIG_DIR / "v2_stage2_direct_state_action_space.yaml")

    assert raw["extends"] == "v2_stage2_direct_state_latent_space.yaml"
    assert cfg["experiment"]["actor_conditioning_mode"] == "direct_proprio_current_image"
    assert cfg["model"]["latent_dit_policy"]["proprio_conditioning"] == "history"
    assert cfg["model"]["action_generator"]["predict_space"] == "normalized_action"
    assert cfg["model"]["latent_dit_policy"]["policy_tokens"] == "auto"
    assert cfg["data"]["load_target_visual"] is False
    assert cfg["training"]["loss_weights"]["flow"] == 1.0
    assert cfg["training"]["loss_weights"]["decode"] == 0
    assert cfg["training"]["loss_weights"]["sample_decode"] == 0
    assert raw["model"].keys() == {"action_generator"}
    assert raw["data"] == {"load_target_visual": False}
    assert raw["training"] == {"loss_weights": {"decode": 0}}


def test_encoded_state_repa_is_an_isolated_true_action_ablation():
    baseline = load_config(CONFIG_DIR / "v2_stage2_encoded_state_latent_space_true_action_d324.yaml")
    repa = load_config(CONFIG_DIR / "v2_stage2_encoded_state_latent_space_REPA.yaml")

    assert "enable_repa" not in baseline["model"]["latent_dit_policy"]
    assert "repa" not in baseline["training"]["loss_weights"]
    assert repa["model"]["latent_dit_policy"]["enable_repa"] is True
    assert repa["model"]["latent_dit_policy"]["repa_layer_depth"] == 4
    assert repa["training"]["loss_weights"]["repa"] == 0.5
    assert repa["data"]["dataset_groups"] == baseline["data"]["dataset_groups"]
    assert repa["model"]["latent_dit_policy"]["proprio_conditioning"] is None


def test_repa_h50_fixed_intent_branch_ablation_changes_only_pairing_and_runtime():
    raw = _raw_config("v2_stage2_encoded_state_latent_space_REPA_h50_fixed_intent_branch.yaml")
    cfg = load_config(CONFIG_DIR / "v2_stage2_encoded_state_latent_space_REPA_h50_fixed_intent_branch.yaml")

    assert raw["extends"] == "v2_stage2_encoded_state_latent_space_REPA.yaml"
    assert raw["data"] == {"mixing": {"pair_mode": "actor_window_fixed_intent"}}
    assert cfg["data"]["mixing"]["pair_mode"] == "actor_window_fixed_intent"
    assert cfg["common"]["pred_horizon"] == 50
    assert cfg["model"]["latent_dit_policy"]["enable_repa"] is True
    assert cfg["runtime"]["run_name_prefix"].endswith("_h50_fixed_intent_branch")

    launcher = (REPO_ROOT / "scripts" / "one_click_train_v2_stage2.sh").read_text(encoding="utf-8")
    assert (
        '9) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_fixed_intent_branch.yaml"'
        in launcher
    )


def test_repa_h50_dexjoco_domain_configs_are_separate():
    randobj = load_config(
        CONFIG_DIR / "v2_stage2_encoded_state_latent_space_REPA_h50_randobj.yaml"
    )
    randfull = load_config(
        CONFIG_DIR / "v2_stage2_encoded_state_latent_space_REPA_h50_randfull.yaml"
    )

    assert randobj["data"]["dataset_groups"][0]["source_kind_filter"] == ["randobj"]
    assert randfull["data"]["dataset_groups"][0]["source_kind_filter"] == ["randfull"]
    assert randobj["data"]["actor_stride"] == 1
    assert randfull["data"]["actor_stride"] == 2
    assert randobj["runtime"]["output_dir"] != randfull["runtime"]["output_dir"]


def test_repa_h50_randobj_single_task_configs_and_launcher_entries():
    tasks = [
        "click_mouse",
        "fold_glasses",
        "hammer_nail",
        "pick_bucket",
        "pinch_tongs",
        "water_plant",
    ]
    launcher = (REPO_ROOT / "scripts" / "one_click_train_v2_stage2.sh").read_text(
        encoding="utf-8"
    )
    output_dirs = set()
    for choice, task in enumerate(tasks, start=10):
        filename = f"v2_stage2_encoded_state_latent_space_REPA_h50_randobj_{task}.yaml"
        cfg = load_config(CONFIG_DIR / filename)
        group = cfg["data"]["dataset_groups"][0]
        assert group["task_filter"] == [task]
        assert group["source_kind_filter"] == ["randobj"]
        assert cfg["data"]["actor_stride"] == 1
        assert cfg["runtime"]["config_path"] == f"configs/train/{filename}"
        output_dirs.add(cfg["runtime"]["output_dir"])
        assert f'{choice}) CONFIG_PATH="configs/train/{filename}"' in launcher

    assert len(output_dirs) == len(tasks)
    assert (
        '16) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randfull.yaml"'
        in launcher
    )


def test_pick_bucket_task_id_ablation_only_replaces_intent_conditioning():
    baseline = load_config(
        CONFIG_DIR / "v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket.yaml"
    )
    ablation = load_config(
        CONFIG_DIR
        / "v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_task_id.yaml"
    )

    assert ablation["experiment"]["intent_conditioning_mode"] == "task_id"
    assert ablation["model"]["task_id_conditioning"] == {
        "task_ids": ["pick_bucket"],
        "num_tokens": 1,
    }
    assert ablation["experiment"]["actor_conditioning_mode"] == baseline["experiment"][
        "actor_conditioning_mode"
    ]
    assert ablation["model"]["latent_dit_policy"] == baseline["model"]["latent_dit_policy"]
    assert ablation["model"]["flow_matching"] == baseline["model"]["flow_matching"]
    assert ablation["training"] == baseline["training"]
    assert ablation["data"] == baseline["data"]
    assert ablation["runtime"]["output_dir"].endswith("_pick_bucket_task_id")

    launcher = (REPO_ROOT / "scripts" / "one_click_train_v2_stage2.sh").read_text(
        encoding="utf-8"
    )
    assert (
        '25) CONFIG_PATH="configs/train/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_task_id.yaml"'
        in launcher
    )


def test_native44_intent_actor_dp_inherits_v2_conditions():
    baseline = load_config(
        CONFIG_DIR / "v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket.yaml"
    )
    cfg = load_config(CONFIG_DIR / "dexjoco_dp_t_native44_intent_actor.yaml")

    assert cfg["experiment"]["policy_variant"] == "native44_intent_actor_dp_t"
    assert cfg["experiment"]["intent_conditioning_mode"] == "demo"
    assert cfg["experiment"]["actor_conditioning_mode"] == baseline["experiment"][
        "actor_conditioning_mode"
    ]
    assert cfg["model"]["intent_encoder"] == baseline["model"]["intent_encoder"]
    assert cfg["model"]["condition_adapters"] == baseline["model"]["condition_adapters"]
    assert cfg["model"]["native_action_diffusion"]["action_dim"] == 44
    assert cfg["model"]["native_action_diffusion"]["prediction_horizon"] == 16
    assert cfg["data"]["dataset_variant"] == "dexjoco_intent_actor_native44"


def test_native_observation_latent_dp_changes_only_the_diffusion_target():
    baseline = load_config(CONFIG_DIR / "dexjoco_dp_t_native44.yaml")
    cfg = load_config(CONFIG_DIR / "dexjoco_dp_t_native44_latent_noise.yaml")

    assert cfg["experiment"]["method"] == "dexjoco_dp_t_native44_latent"
    assert cfg["experiment"]["implementation"] == "standalone_native_latent"
    assert cfg["experiment"]["condition"] == "vision_and_native_proprioception"
    for key in (
        "observation_horizon", "action_horizon", "num_cameras", "image_size",
        "crop_size", "spatial_keypoints", "model_dim", "depth", "num_heads",
        "mlp_ratio", "attention_dropout", "num_diffusion_steps",
    ):
        assert cfg["model"][key] == baseline["model"][key]
    assert cfg["model"]["diffusion_target"] == "stage1_latent"
    assert cfg["model"]["latent_dim"] == 64
    assert cfg["model"]["latent_horizon"] == 30
    assert cfg["model"]["latent_decoder"]["action_dim"] == 44
    assert cfg["model"]["latent_decoder"]["horizon"] == 30
    assert "intent_encoder" not in cfg["model"]
    assert "condition_adapters" not in cfg["model"]
    assert "latent_dit_policy" not in cfg["model"]
    assert "flow_matching" not in cfg["model"]
    assert "stage1_latent_cache" not in cfg["data"]
    assert cfg["data"]["latent_cache"]["required_cache_version"] == 4
    assert "mapping_cache_dir" not in cfg["data"]["latent_cache"]
    assert cfg["data"]["latent_cache"]["precompute_config"].endswith(
        "dexjoco_dp_t_native44_latent_cache.yaml"
    )
    producer, namespace = resolve_latent_dp_precompute_config(
        cfg, project_root=REPO_ROOT
    )
    assert namespace.startswith("stage1_")
    assert producer["data"]["stage1_latent_cache"]["use_intent"] is False
    assert producer["data"]["stage1_latent_cache"]["use_windows"] is True
    assert producer["training"]["stage2"]["stage1_checkpoint"] == cfg["model"][
        "latent_decoder"
    ]["stage1_checkpoint"]
    assert cfg["model"]["latent_decoder"]["stage1_checkpoint"].endswith(
        "v2_stage1_action_block_native44_20260814_192557/ema_checkpoint_step_12000.pth"
    )
    launcher = (REPO_ROOT / "scripts" / "one_click_train_v2_stage2.sh").read_text(
        encoding="utf-8"
    )
    assert '27) CONFIG_PATH="configs/train/dexjoco_dp_t_native44_latent_noise.yaml"' in launcher
    assert 'TRAINING_METHOD' in launcher
    assert 'dexjoco_dp_t_native44_latent' in launcher
    assert 'scripts/resolve_latent_dp_cache_config.py' in launcher
    assert '--roles windows' in launcher
    assert '--data-preflight' in launcher


def test_native44_observation_latent_v2_repa_uses_native_stage1_and_v2_generator():
    cfg = load_config(CONFIG_DIR / "dexjoco_dp_native44_observation_latent_v2_repa.yaml")
    assert cfg["experiment"]["policy_variant"] == "native_observation_latent_dit"
    assert cfg["data"]["dataset_variant"] == "dexjoco_native_observation_latent_target"
    assert cfg["common"]["action_dim"] == 44
    assert cfg["common"]["pred_horizon"] == 30
    assert cfg["model"]["intent_encoder"]["action_encoder"]["action_dim"] == 44
    assert cfg["model"]["latent_bottleneck"]["output_dim"] == 64
    assert cfg["model"]["action_decoder"]["action_dim"] == 44
    assert cfg["model"]["latent_dit_policy"]["enable_repa"] is True
    assert cfg["model"]["flow_matching"]["prediction"] == "x"
    assert cfg["training"]["loss_weights"]["flow"] == 1.0
    assert cfg["training"]["loss_weights"]["repa"] == 0.5
    assert cfg["training"]["loss_weights"]["decode"] == 1.0
    assert cfg["training"]["loss_weights"]["smooth"] == 0.01
    assert cfg["training"]["loss_weights"]["wrist_pos"] == 0.0
    assert cfg["training"]["loss_weights"]["wrist_z"] == 0.0
    assert cfg["training"]["loss_weights"]["wrist_rot"] == 0.0
    assert cfg["training"]["loss_weights"]["wrist_smooth"] == 0.0
    assert cfg["training"]["stage2"]["stage1_checkpoint"].endswith(
        "v2_stage1_action_block_native44_20260814_192557/ema_checkpoint_step_30000.pth"
    )
    assert cfg["data"]["stage1_latent_cache"]["cache_dir"] == (
        "stage1_latent_cache/native44_action_block_h30_v1"
    )
    launcher = (REPO_ROOT / "scripts" / "one_click_train_v2_stage2.sh").read_text(encoding="utf-8")
    assert '28) CONFIG_PATH="configs/train/dexjoco_dp_native44_observation_latent_v2_repa.yaml"' in launcher
    assert "precompute_stage1_latents_stage2.py" in launcher


def test_true_action_d324_configs_use_parallel_outputs_and_new_schema():
    names = [
        "v2_stage2_direct_state_latent_space_true_action_d324.yaml",
        "v2_stage2_encoded_state_latent_space_true_action_d324.yaml",
        "v2_stage2_direct_state_action_space_true_action_d324.yaml",
    ]
    for name in names:
        raw = _raw_config(name)
        cfg = load_config(CONFIG_DIR / name)
        assert "data" not in raw
        assert cfg["data"]["required_data_schema"] == "d324_state_action_v2"
        assert "true_action_d324" in cfg["runtime"]["checkpoint_dir"]
        assert cfg["data"]["statistics_path"].endswith(
            "action_normalizer_dexjoco_absolute_d324_v1.json"
        )
        assert cfg["data"]["state_statistics_path"].endswith("state_normalizer_d324_v2.json")


def test_stage2_children_only_declare_values_changed_from_parent():
    def collect_redundant_values(value, parent, path=""):
        redundant = []
        if isinstance(value, Mapping):
            for key, child_value in value.items():
                if key == "extends" or not isinstance(parent, Mapping) or key not in parent:
                    continue
                child_path = f"{path}.{key}" if path else key
                redundant.extend(collect_redundant_values(child_value, parent[key], child_path))
        elif value == parent:
            redundant.append(path)
        return redundant

    for path in sorted(CONFIG_DIR.glob("v2_stage2*.yaml")):
        raw = _raw_config(path.name)
        parent_name = raw.get("extends")
        if not isinstance(parent_name, str):
            continue
        parent = load_config(path.parent / parent_name)
        assert collect_redundant_values(raw, parent) == [], path.name


def test_legacy_stage2_config_is_a_direct_route_compatibility_alias():
    raw = _raw_config("v2_stage2_latent_policy.yaml")
    legacy = load_config(CONFIG_DIR / "v2_stage2_latent_policy.yaml")
    direct = load_config(CONFIG_DIR / "v2_stage2_direct_state_latent_space.yaml")

    assert raw["extends"] == "v2_stage2_direct_state_latent_space.yaml"
    assert legacy["experiment"] == direct["experiment"]
    assert legacy["model"] == direct["model"]
    assert legacy["data"] == direct["data"]
    assert legacy["training"] == direct["training"]


def test_cached_stage1_config_keeps_chained_inheritance():
    cached = load_config(CONFIG_DIR / "v2_stage1_action_query_vjepa_cached.yaml")

    assert cached["experiment"]["stage"] == "stage1_pretrain"
    assert cached["model"]["intent_encoder"]["structure"] == "vjepa2_action_query"
    assert cached["model"]["intent_encoder"]["visual_encoder"]["feature_source"] == "precomputed"
    assert cached["data"]["visual_feature_cache"]["enabled"] is True


def test_repa_multirate_h40_preserves_encoder_topology_and_role_rates():
    cfg = load_config(
        CONFIG_DIR / "v2_stage2_encoded_state_latent_space_REPA_multirate_h40.yaml"
    )

    assert cfg["common"]["pred_horizon"] == 40
    assert cfg["model"]["action_decoder"]["horizon"] == 40
    assert cfg["model"]["intent_encoder"]["action_encoder"]["t_patch"] == 8
    assert cfg["data"]["actor_history_frames"] == 9
    assert cfg["data"]["target_visual_frames"] == 8
    assert cfg["data"]["target_visual_selection"] == "adjacent_vjepa_raw_frames"

    rates = cfg["data"]["role_temporal_sampling"]
    assert (rates["intent"]["video_fps"], rates["intent"]["action_fps"]) == (2.0, 10.0)
    assert (rates["actor"]["video_fps"], rates["actor"]["action_fps"]) == (2.0, 10.0)
    assert (rates["target"]["video_fps"], rates["target"]["action_fps"]) == (6.0, 30.0)
