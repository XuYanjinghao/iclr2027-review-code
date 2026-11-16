from __future__ import annotations

import json
import numpy as np
import pytest
import torch
import torch.nn as nn
from pathlib import Path

from dataset.temporal_sampling import build_causal_visual_context_indices, build_temporal_sampling_plan
from dataset.v3 import V3Stage2Collator
from models.v3.latent_codec import (
    V3ActionLatentCodec,
    V3LatentContract,
    mean_last_k_hidden_layers,
    validate_latent_contract,
    file_sha256,
    state_dict_sha256,
)
from models.rotary import apply_rotary_embedding
from models.v3.stage2 import V3LatentDiT
from models.v3.stage2_runner import (
    V3Stage2Runner,
    construct_flow_matching_pair,
    euler_integrate_velocity,
    iterative_denoise_clean_prediction,
    recover_clean_latent,
    sample_beta_flow_time,
)
from scripts.preflight_v3_stage2_data import _validate_batch as validate_stage2_batch
from train.common.config import load_config, validate_experiment_config
from train.train import _move_v3_batch


def _tiny_dit() -> V3LatentDiT:
    return V3LatentDiT({
        "latent_dim": 8,
        "hidden_dim": 16,
        "token_count": 4,
        "state_dim": 6,
        "visual_dim": 16,
        "depth": 2,
        "heads": 4,
        "mlp_ratio": 2.0,
        "repa": {"enabled": True, "layer_depth": 1},
    })


def test_rotary_embedding_matches_lookup_table_reference():
    torch.manual_seed(3)
    query = torch.randn(2, 4, 7, 8)
    key = torch.randn_like(query)
    positions = torch.arange(7).repeat(2, 1)
    head_dim = query.shape[-1]
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    frequencies = torch.outer(torch.arange(7, dtype=torch.float32), inv_freq)
    cosine = torch.repeat_interleave(frequencies.cos(), 2, dim=-1)[positions].unsqueeze(1)
    sine = torch.repeat_interleave(frequencies.sin(), 2, dim=-1)[positions].unsqueeze(1)

    def rotate_half(value):
        return torch.stack((-value[..., 1::2], value[..., 0::2]), dim=-1).flatten(-2)

    expected_query = query * cosine + rotate_half(query) * sine
    expected_key = key * cosine + rotate_half(key) * sine
    actual_query, actual_key = apply_rotary_embedding(query, key, positions)
    assert torch.equal(actual_query, expected_query)
    assert torch.equal(actual_key, expected_key)


def test_v3_visual_condition_cache_preserves_output_and_input_gradient():
    torch.manual_seed(7)
    model = _tiny_dit().eval()
    visual = torch.randn(1, 9, 16)
    state = torch.randn(1, 6)
    flow_time = torch.tensor([0.4])
    visual_mask = torch.ones(1, 9, dtype=torch.bool)

    latent = torch.randn(1, 4, 8, requires_grad=True)
    eager = model(latent, flow_time, visual, state, visual_mask=visual_mask)["velocity"]
    eager_grad = torch.autograd.grad(eager.sum(), latent)[0]

    cached_latent = latent.detach().clone().requires_grad_(True)
    prepared = model.prepare_visual_condition(visual)
    cached = model(
        cached_latent, flow_time, visual, state, visual_mask=visual_mask,
        prepared_visual_condition=prepared,
    )["velocity"]
    cached_grad = torch.autograd.grad(cached.sum(), cached_latent)[0]

    assert torch.equal(cached, eager)
    assert torch.equal(cached_grad, eager_grad)


def test_v3_stage2_config_uses_v2_three_camera_order():
    cfg = load_config("configs/train/v3_stage2_latent_flow_repa.yaml")
    validate_experiment_config(cfg)
    expected = ["first_person", "wrist_left", "wrist_right"]
    assert cfg["data"]["camera_names"] == expected
    assert cfg["model"]["actor_visual"]["camera_names"] == expected
    assert cfg["model"]["actor_visual"]["num_cameras"] == 3
    assert cfg["model"]["actor_visual"]["camera_slot_policy"] == "fixed_config_slots"
    assert cfg["data"]["state_statistics_path"].endswith("state_normalizer_d324_v2.json")
    assert "weight" not in cfg["model"]["repa"]
    assert cfg["model"]["latent_dit"]["depth"] == 10
    assert cfg["model"]["latent_dit"]["hidden_dim"] == 768
    assert cfg["model"]["latent_dit"]["heads"] == 12
    assert cfg["model"]["state_condition"]["output_dim"] == 768
    assert cfg["training"]["loss_weights"]["smooth"] == 0.01
    codec_cfg = cfg["model"]["latent_codec"]
    expected_export = "checkpoints/v3_action_decoder_last3/v3_stage1_action_decoder_last3_20260906_171350/v3_action_representation_with_decoder.pth"
    assert codec_cfg["encoder_checkpoint"] == expected_export
    assert codec_cfg["decoder_checkpoint"] == expected_export


def test_stage2_launcher_passes_latent_stats_override_to_trainer():
    launcher = Path("scripts/run_train_v3_stage2.sh").read_text(encoding="utf-8")
    assert '--latent_stats_path "${LATENT_STATS_PATH}"' in launcher


def test_cached_pick_bucket_config_is_single_task_and_uses_isolated_outputs():
    cfg = load_config("configs/train/v3_stage2_latent_flow_repa_cached_pick_bucket.yaml")
    validate_experiment_config(cfg)
    assert cfg["model"]["actor_visual"]["feature_source"] == "dense_cache"
    assert cfg["data"]["visual_feature_cache"]["enabled"] is True
    assert cfg["data"]["visual_feature_cache"]["granularity"] == "window"
    assert cfg["data"]["dataset_paths"][0]["task_filter"] == ["pick_bucket"]
    assert cfg["data"]["camera_names"] == ["first_person", "wrist_right"]
    assert cfg["model"]["actor_visual"]["camera_names"] == [
        "first_person",
        "wrist_right",
    ]
    assert cfg["model"]["actor_visual"]["num_cameras"] == 2
    assert cfg["data"]["temporal_sampling"]["window_stride"] == 1
    assert cfg["training"]["batch_size"] == 128
    assert cfg["data"]["train_loader_batch_size"] == 8
    assert cfg["data"]["async_batch_prefetch_depth"] == 8
    assert cfg["data"]["prefetch_factor"] == 4
    assert not cfg["training"].get("step_profiler", {}).get("enabled", False)
    assert cfg["device"] == "auto"
    assert cfg["model"]["latent_codec"]["statistics_path"].endswith("_pick_bucket.pt")
    dataset = cfg["data"]["dataset_paths"][0]
    assert dataset["checkpoint_bound_action_normalizer"] is True
    assert dataset["state_statistics_path"].endswith(
        "state_normalizer_dexjoco_pick_bucket_d324_v2.json"
    )
    assert cfg["runtime"]["output_dir"].endswith("_cached_pick_bucket")


def test_cached_pick_bucket_decode_loss_config_adds_v2_style_action_supervision():
    cfg = load_config(
        "configs/train/v3_stage2_latent_flow_repa_cached_pick_bucket_decode_loss.yaml"
    )
    validate_experiment_config(cfg)
    assert cfg["training"]["loss_weights"] == {
        "flow": 1.0,
        "repa": 0.5,
        "smooth": 0.01,
        "decode": 1.0,
    }
    assert cfg["data"]["dataset_paths"][0]["task_filter"] == ["pick_bucket"]
    assert cfg["data"]["dataset_paths"][0]["source_kind_filter"] == ["randobj"]
    assert cfg["data"]["temporal_sampling"]["window_stride"] == 1
    assert cfg["data"]["load_visual"] is False
    assert cfg["data"]["visual_feature_cache"]["enabled"] is False
    shard_cfg = cfg["data"]["stage2_visual_shards"]
    assert shard_cfg["enabled"] is True
    assert shard_cfg["root"] == "../v3_stage2_cache/dexjoco_randobj_all_vjepa_int8pt_v1"
    assert shard_cfg["expected_cache_identity"] == (
        "dexjoco_randobj_v3_dense_bdbcd36cf2ec743b_int8pt_v1"
    )
    assert cfg["model"]["actor_visual"]["camera_names"] == [
        "first_person",
        "wrist_left",
        "wrist_right",
    ]
    assert cfg["runtime"]["output_dir"].endswith("_decode_loss")


def test_online_randobj_decode_loss_config_covers_single_and_bimanual_tasks():
    cfg = load_config(
        "configs/train/v3_stage2_latent_flow_repa_randobj_decode_loss.yaml"
    )
    validate_experiment_config(cfg)
    assert cfg["model"]["actor_visual"]["feature_source"] == "raw_video"
    assert cfg["data"]["visual_feature_cache"]["enabled"] is False
    assert cfg["training"]["loss_weights"] == {
        "flow": 1.0,
        "repa": 0.5,
        "smooth": 0.01,
        "decode": 1.0,
    }
    dataset = cfg["data"]["dataset_paths"][0]
    assert dataset["name"] == "DexJoCo"
    assert dataset["source_kind_filter"] == ["randobj"]
    assert dataset["statistics_path"].endswith(
        "action_normalizer_dexjoco_absolute_d324_v1.json"
    )
    assert dataset["state_statistics_path"].endswith("_randobj_all_d324_v2.json")
    assert dataset["checkpoint_bound_action_normalizer"] is True
    assert cfg["data"]["statistics_path"] == dataset["statistics_path"]
    assert cfg["data"]["state_statistics_path"] == dataset["state_statistics_path"]
    assert dataset["task_filter"] == [
        "click_mouse",
        "fold_glasses",
        "hammer_nail",
        "pick_bucket",
        "pinch_tongs",
        "water_plant",
        "bimanual_assembly",
        "bimanual_hanoi",
        "bimanual_microwave_cook",
        "bimanual_photograph",
        "bimanual_unlock_ipad",
    ]
    assert cfg["data"]["temporal_sampling"]["window_stride"] == 1
    assert cfg["model"]["latent_codec"]["statistics_path"].endswith(
        "_randobj_all.pt"
    )
    assert cfg["runtime"]["output_dir"].endswith("_randobj_decode_loss")
    state_stats = json.loads(
        Path(dataset["state_statistics_path"]).read_text(encoding="utf-8")
    )
    assert state_stats["semantic_field"] == "state"
    assert state_stats["source_kind_filter"] == ["randobj"]
    assert sorted(state_stats["task_filter"]) == sorted(dataset["task_filter"])
    assert state_stats["num_sampled_frames"] == 200000



def test_raw_action_target_ablation_changes_only_target_space_and_runtime():
    base = load_config(
        "configs/train/"
        "v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached_codec_20260917_205225_1gpu_compile.yaml"
    )
    ablation = load_config(
        "configs/train/"
        "v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached_raw_action_target.yaml"
    )
    validate_experiment_config(ablation)

    assert ablation["model"]["diffusion_target"] == "raw_action"
    assert ablation["model"]["latent_dit"]["latent_dim"] == 324
    assert ablation["model"]["repa"] == {
        "enabled": False,
        "layer_depth": 4,
        "target": None,
    }
    assert ablation["model"]["flow_matching"]["formulation"] == "velocity"
    assert ablation["model"]["flow_matching"]["solver"] == "euler"
    assert {
        key for key, value in ablation["training"]["loss_weights"].items()
        if float(value) != 0.0
    } == {"flow"}
    assert ablation["model"]["latent_codec"] == base["model"]["latent_codec"]
    assert {
        key: value
        for key, value in ablation["model"]["latent_dit"].items()
        if key != "latent_dim"
    } == {
        key: value
        for key, value in base["model"]["latent_dit"].items()
        if key != "latent_dim"
    }
    expected_data = dict(base["data"])
    expected_data["train_loader_batch_size"] = 128
    expected_data["stage2_visual_shards"] = {
        **base["data"]["stage2_visual_shards"],
        "root": "/data/coding/v3_stage2_cache/dexjoco_randobj_all_vjepa_int8pt_v1",
    }
    assert ablation["data"] == expected_data
    expected_training = dict(base["training"])
    expected_training.update({"batch_size": 128, "device_ids": [0], "max_steps": 120000})
    expected_training["resume_sampler_state"] = False
    expected_training["skip_nonfinite_updates"] = True
    expected_training["max_consecutive_nonfinite_updates"] = 8
    expected_training["loss_weights"] = {
        **base["training"]["loss_weights"],
        "action_reconstruction": 0.0,
        "flow": 1.0,
        "repa": 0.0,
        "decode": 0.0,
        "smooth": 0.0,
    }
    assert ablation["training"] == expected_training
    assert ablation["runtime"]["output_dir"].endswith(
        "_raw_action_d324_flow_matching_int8_cached_v3"
    )

def test_v3_stage2_one_click_launcher_offers_all_dexjoco_single_tasks():
    launcher = Path("scripts/one_click_train_v3_stage2.sh").read_text(encoding="utf-8")
    assert "2) pick_bucket only (dense cache)" in launcher
    assert '2) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_pick_bucket.yaml"' in launcher
    assert "3) pick_bucket + decoded action loss (INT8 shards)" in launcher
    assert '3) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_cached_pick_bucket_decode_loss.yaml"' in launcher
    assert "4) All rand_obj tasks + decoded action loss (online V-JEPA)" in launcher
    assert '4) CONFIG_PATH="configs/train/v3_stage2_latent_flow_repa_randobj_decode_loss.yaml"' in launcher
    assert "5) All rand_obj tasks + decoded action loss (INT8 shards)" in launcher
    assert (
        '5) CONFIG_PATH="configs/train/'
        'v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached.yaml"'
        in launcher
    )
    single_task_choices = {
        3: "pick_bucket",
        6: "bimanual_assembly",
        7: "bimanual_hanoi",
        8: "bimanual_microwave_cook",
        9: "bimanual_photograph",
        10: "bimanual_unlock_ipad",
        11: "click_mouse",
        12: "fold_glasses",
        13: "hammer_nail",
        14: "pinch_tongs",
        15: "water_plant",
    }
    for choice, task in single_task_choices.items():
        assert f"{choice:2d}) {task} + decoded action loss (INT8 shards)" in launcher
        config_path = (
            f"configs/train/v3_stage2_latent_flow_repa_cached_{task}_decode_loss.yaml"
        )
        assert f'{choice}) CONFIG_PATH="{config_path}"' in launcher
        cfg = load_config(config_path)
        dataset = cfg["data"]["dataset_paths"][0]
        assert dataset["task_filter"] == [task]
        assert dataset["source_kind_filter"] == ["randobj"]
        assert dataset["checkpoint_bound_action_normalizer"] is True
        assert dataset["state_statistics_path"].endswith(
            f"state_normalizer_dexjoco_{task}_d324_v2.json"
        )
        assert cfg["data"]["state_statistics_path"] == dataset["state_statistics_path"]
        assert cfg["data"]["load_visual"] is False
        assert cfg["data"]["visual_feature_cache"]["enabled"] is False
        assert cfg["data"]["stage2_visual_shards"]["enabled"] is True
    assert "16) bimanual_microwave_cook K=1 last-layer ablation" in launcher
    assert (
        '16) CONFIG_PATH="configs/train/'
        'v3_stage2_latent_flow_repa_cached_bimanual_microwave_cook_last1_decode_loss.yaml"'
        in launcher
    )
    assert "17) All rand_obj tasks K=1 last-layer ablation (INT8 shards)" in launcher
    assert (
        '17) CONFIG_PATH="configs/train/'
        'v3_stage2_latent_flow_repa_randobj_last1_decode_loss_int8_cached.yaml"'
        in launcher
    )
    assert "18) All rand_obj tasks raw Stage-1 latent ablation" in launcher
    assert (
        '18) CONFIG_PATH="configs/train/'
        'v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached_no_latent_normalization.yaml"'
        in launcher
    )
    assert "19) Custom config path" in launcher
    assert "--check-only" in launcher
    assert "Compute missing or stale V3 action-latent statistics" in launcher
    assert "--mode check" in launcher
    assert 'NORMALIZER_MODE="${NORMALIZER_MODE:-auto}"' in launcher
    assert 'RUN_NORMALIZER:-1' in launcher
    assert "--mode verify" in launcher
    assert 'feature_source == "raw_video" and not cache_enabled' in launcher
    assert 'if [[ "${INPUT_MODE}" == "raw_video" ]]' in launcher
    assert 'input_mode = "int8_shards"' in launcher
    assert 'if [[ "${INPUT_MODE}" == "int8_shards" ]]' in launcher
    assert "feature extraction skipped" in launcher
    assert "dense V-JEPA cache generation skipped" in launcher
    assert "dense-cache verification skipped" in launcher
    assert 'CACHE_SPLITS_TEXT="${CACHE_SPLITS:-train}"' in launcher
    assert 'PREFLIGHT_SPLITS_TEXT="${PREFLIGHT_SPLITS:-train}"' in launcher
    assert 'VJEPA_CACHE_BATCH_SIZE:-256' in launcher
    assert "--verify-only --verify-identities" in launcher
    assert "preflight_v3_stage2_data.py" in launcher


def test_microwave_last1_ablation_keeps_stage2_settings_and_bootstraps_codec():
    base = load_config(
        "configs/train/"
        "v3_stage2_latent_flow_repa_cached_bimanual_microwave_cook_decode_loss.yaml"
    )
    ablation = load_config(
        "configs/train/"
        "v3_stage2_latent_flow_repa_cached_bimanual_microwave_cook_last1_decode_loss.yaml"
    )
    codec = ablation["model"]["latent_codec"]
    assert codec["extraction"] == {"mode": "last_k_mean", "last_k": 1}
    assert codec["representation_version"].endswith("last1_layer_sum_mean_v2")
    assert codec["statistics_path"].endswith(
        "v3_action_latent_stats_k1_bimanual_microwave_cook.pt"
    )
    bootstrap = ablation["runtime"]["codec_bootstrap"]
    assert bootstrap["enabled"] is True
    assert bootstrap["decoder_training_config"].endswith(
        "v3_stage1_action_decoder_last1.yaml"
    )
    assert ablation["training"] == base["training"]
    assert ablation["data"] == base["data"]
    assert ablation["model"]["latent_dit"] == base["model"]["latent_dit"]
    assert ablation["model"]["repa"] == base["model"]["repa"]

    decoder = load_config("configs/train/v3_stage1_action_decoder_last1.yaml")
    assert decoder["experiment"]["stage"] == "v3_decoder_train"
    assert decoder["model"]["v3_encoder"]["action"]["layer_aggregation"]["last_k"] == 1
    assert decoder["training"]["resume_checkpoint"] is None
    assert decoder["data"]["load_visual"] is False
    assert len(decoder["data"]["dataset_paths"]) == 1
    decoder_dataset = decoder["data"]["dataset_paths"][0]
    assert decoder_dataset["name"] == "DexJoCo"
    assert "task_filter" not in decoder_dataset
    assert "source_kind_filter" not in decoder_dataset


def test_v3_dit_main_sequence_contains_only_action_latents():
    model = _tiny_dit()
    output = model(
        torch.randn(2, 4, 8),
        torch.rand(2),
        torch.randn(2, 9, 16),
        torch.randn(2, 6),
        return_repa=True,
    )
    assert output["velocity"].shape == (2, 4, 8)
    assert output["repa_prediction"].shape == (2, 4, 8)
    assert model.state_adapter(torch.randn(2, 6)).shape == (2, 16)
    with pytest.raises(ValueError, match="main sequence"):
        model(
            torch.randn(2, 5, 8),
            torch.rand(2),
            torch.randn(2, 9, 16),
            torch.randn(2, 6),
        )


def test_v3_dit_projects_native_visual_width_once():
    model = V3LatentDiT({
        "latent_dim": 8,
        "hidden_dim": 12,
        "token_count": 4,
        "state_dim": 6,
        "visual_dim": 16,
        "depth": 2,
        "heads": 3,
        "mlp_ratio": 2.0,
        "repa": {"enabled": True, "layer_depth": 1},
    })
    output = model(
        torch.randn(2, 4, 8),
        torch.rand(2),
        torch.randn(2, 9, 16),
        torch.randn(2, 6),
        return_repa=True,
    )
    assert isinstance(model.visual_projection, nn.Linear)
    assert model.visual_projection.in_features == 16
    assert model.visual_projection.out_features == 12
    assert output["velocity"].shape == (2, 4, 8)


def test_state_validity_is_consumed_without_becoming_a_token():
    model = _tiny_dit()
    state = torch.randn(2, 6)
    all_valid = torch.ones_like(state, dtype=torch.bool)
    partially_invalid = all_valid.clone()
    partially_invalid[:, 0] = False
    valid_embedding = model.state_adapter(state, all_valid)
    invalid_embedding = model.state_adapter(state, partially_invalid)
    assert valid_embedding.shape == invalid_embedding.shape == (2, 16)
    # Invalid DoFs are explicitly masked before the MLP. The learned
    # invalidity projection is zero-initialized but can learn the distinction.
    torch.testing.assert_close(
        invalid_embedding,
        model.state_adapter(state * partially_invalid, partially_invalid),
    )


def test_last_k_extraction_is_configurable():
    layers = [torch.full((2, 4, 8), float(index)) for index in range(1, 9)]
    assert torch.equal(mean_last_k_hidden_layers(layers, 1), layers[-1])
    assert torch.equal(mean_last_k_hidden_layers(layers, 2), (layers[-2] + layers[-1]) / 2)
    assert torch.equal(mean_last_k_hidden_layers(layers, 4), torch.full((2, 4, 8), 6.5))


def test_latent_contract_mismatch_fails_loudly():
    expected = V3LatentContract("v3-k2", 8, "last_k_mean", 2, 30, 512)
    metadata = {"latent_contract": {**expected.to_dict(), "last_k": 4}}
    with pytest.raises(ValueError, match="last_k"):
        validate_latent_contract(expected, metadata, source="decoder")


def test_file_sha256_detects_checkpoint_overwrite(tmp_path):
    checkpoint = tmp_path / "encoder.pth"
    checkpoint.write_bytes(b"encoder-a")
    first = file_sha256(checkpoint)
    checkpoint.write_bytes(b"encoder-b")
    assert file_sha256(checkpoint) != first


def test_state_dict_sha256_tracks_weights_not_mapping_order():
    first = {"b": torch.tensor([2.0]), "a": torch.tensor([1.0])}
    reordered = {"a": first["a"].clone(), "b": first["b"].clone()}
    assert state_dict_sha256(first) == state_dict_sha256(reordered)
    reordered["b"][0] = 3.0
    assert state_dict_sha256(first) != state_dict_sha256(reordered)


class _DummyEncoder(nn.Module):
    depth = 8
    embed_dim = 3
    horizon = 2
    latent_definition = {
        "source": "last_k_layers",
        "last_k": 2,
        "aggregation": "sum",
        "scale": "mean",
    }

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))

    def forward(self, action, valid_mask=None):
        del valid_mask
        return action[..., :3] * self.weight


class _RecordingDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))
        self.last_input = None

    def forward(self, latent, **kwargs):
        del kwargs
        self.last_input = latent.detach().clone()
        return latent * self.weight


def test_codec_denormalizes_before_frozen_decoder():
    encoder = _DummyEncoder()
    decoder = _RecordingDecoder()
    codec = V3ActionLatentCodec(
        encoder,
        decoder,
        contract=V3LatentContract("v3", 8, "last_k_mean", 2, 2, 3),
        latent_mean=torch.tensor([1.0, 2.0, 3.0]),
        latent_std=torch.tensor([2.0, 3.0, 4.0]),
        eps=0.0,
    )
    normalized = torch.ones(1, 2, 3)
    codec.decode_normalized(normalized)
    assert torch.equal(decoder.last_input, torch.tensor([[[3.0, 5.0, 7.0], [3.0, 5.0, 7.0]]]))
    assert all(not parameter.requires_grad for parameter in encoder.parameters())
    assert all(not parameter.requires_grad for parameter in decoder.parameters())


def test_codec_decode_loss_backpropagates_to_latent_but_not_frozen_decoder():
    decoder = _RecordingDecoder()
    codec = V3ActionLatentCodec(
        _DummyEncoder(),
        decoder,
        contract=V3LatentContract("v3", 8, "last_k_mean", 2, 2, 3),
        latent_mean=torch.zeros(3),
        latent_std=torch.ones(3),
        eps=0.0,
    )
    normalized = torch.ones(1, 2, 3, requires_grad=True)
    decoded = codec.decode_normalized_with_input_grad(normalized)
    decoded.square().mean().backward()

    assert normalized.grad is not None
    assert torch.count_nonzero(normalized.grad) > 0
    assert decoder.weight.grad is None



def test_decoder_action_target_forward_backward_bypasses_codec_networks_and_repa():
    class TargetSelector(nn.Module):
        action_dim = 3

        def select_target(self, value):
            return value[..., :3]

        def forward(self, *_args, **_kwargs):
            raise AssertionError("direct decoder-layout target must bypass decoder forward")

    class ForbiddenCodec(nn.Module):
        def __init__(self):
            super().__init__()
            self.action_decoder = TargetSelector()

        def encode_raw(self, *_args, **_kwargs):
            raise AssertionError("direct action target must bypass the action encoder")

        def decode_normalized_with_input_grad(self, *_args, **_kwargs):
            raise AssertionError("direct action target must bypass decoder forward")

    runner = V3Stage2Runner.__new__(V3Stage2Runner)
    nn.Module.__init__(runner)
    runner.contract = V3LatentContract("latent-d6", 1, "last_k_mean", 1, 3, 6)
    runner.action_dim = 4
    runner.diffusion_target = "decoder_action"
    runner.target_dim = 3
    runner.codec = ForbiddenCodec()
    runner.camera_names = ("first_person", "wrist_left", "wrist_right")
    runner.num_cameras = 3
    runner.visual_encoder = None
    runner.visual_dim = 1024
    runner.deployment_only = False
    runner.camera_embedding = nn.Parameter(torch.zeros(3, 1024))
    runner.dit = V3LatentDiT({
        "latent_dim": 3,
        "hidden_dim": 8,
        "token_count": 3,
        "state_dim": 6,
        "visual_dim": 1024,
        "depth": 1,
        "heads": 2,
        "mlp_ratio": 2.0,
        "repa": {"enabled": False},
    })
    runner.ema_dit = runner.dit
    runner.ema_camera_embedding = runner.camera_embedding.detach().clone()
    runner.num_inference_steps = 2
    runner.prediction_type = "velocity"
    runner.inference_solver = "euler"
    runner.beta_a = 1.5
    runner.beta_b = 1.0
    runner.time_scale = 0.999
    runner.time_offset = 0.001
    runner.action_reconstruction_weight = 0.0
    runner.flow_weight = 1.0
    runner.repa_weight = 0.0
    runner.decode_weight = 0.0
    runner.smooth_weight = 0.0

    future_action = torch.randn(2, 3, 4)
    future_valid = torch.ones_like(future_action, dtype=torch.bool)
    output = runner.compute_loss_stage2(
        actor_images=torch.randn(2, 3, 576, 1024),
        actor_state=torch.randn(2, 6),
        actor_state_valid_mask=torch.ones(2, 6, dtype=torch.bool),
        actor_camera_valid_mask=torch.ones(2, 3, dtype=torch.bool),
        future_action=future_action,
        future_valid=future_valid,
    )
    output["loss"].backward()

    assert torch.isfinite(output["loss"])
    assert runner.dit.input_projection.in_features == runner.target_dim
    assert runner.dit.repa_head is None
    assert output["action_reconstruction_loss"].item() == 0.0
    assert output["flow_loss"].item() == output["loss"].item()
    assert output["repa_loss"].item() == 0.0
    assert output["decode_loss"].item() == 0.0
    assert output["smooth_loss"].item() == 0.0
    assert runner.dit.input_projection.weight.grad is not None

    validation = runner.compute_validation_stage2(
        actor_images=torch.randn(2, 3, 576, 1024),
        actor_state=torch.randn(2, 6),
        actor_state_valid_mask=torch.ones(2, 6, dtype=torch.bool),
        actor_camera_valid_mask=torch.ones(2, 3, dtype=torch.bool),
        future_action=future_action,
        future_valid=future_valid,
        sample=True,
    )
    assert torch.isfinite(validation["action_mse"])
    prediction = runner.predict_action(
        torch.randn(2, 3, 576, 1024),
        torch.randn(2, 6),
        camera_validity=torch.ones(2, 3, dtype=torch.bool),
        state_validity=torch.ones(2, 6, dtype=torch.bool),
        num_inference_steps=2,
        use_ema=False,
    )
    assert prediction.shape == (2, 3, 3)

def test_beta_velocity_flow_and_euler_direction():
    tau = sample_beta_flow_time(
        4096,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert float(tau.min()) >= 0.001
    assert float(tau.max()) < 1.0
    clean = torch.randn(2, 4, 8)
    noise = torch.randn_like(clean)
    at_noise, velocity, _ = construct_flow_matching_pair(clean, torch.ones(2), noise)
    at_clean, _, _ = construct_flow_matching_pair(clean, torch.zeros(2), noise)
    assert torch.equal(at_noise, noise)
    assert torch.equal(at_clean, clean)
    assert torch.equal(velocity, noise - clean)
    halfway, _, _ = construct_flow_matching_pair(
        clean, torch.full((2,), 0.5), noise
    )
    torch.testing.assert_close(
        recover_clean_latent(halfway, velocity, torch.full((2,), 0.5)),
        clean,
    )
    recovered = euler_integrate_velocity(at_noise, lambda _z, _tau: velocity, num_steps=10)
    torch.testing.assert_close(recovered, clean)


def test_clean_action_prediction_sampler_returns_perfect_clean_prediction():
    noise = torch.randn(2, 4, 3)
    clean = torch.randn_like(noise)
    marked: list[int] = []
    generated = iterative_denoise_clean_prediction(
        noise,
        lambda _sample, _time: clean,
        num_steps=5,
        step_callback=marked.append,
    )
    torch.testing.assert_close(generated, clean)
    assert marked == [0, 1, 2, 3, 4]


def test_euler_inference_profiling_callback_marks_every_step():
    initial = torch.zeros(1, 2, 3)
    marked: list[int] = []

    result = euler_integrate_velocity(
        initial,
        lambda z, _tau: torch.ones_like(z),
        num_steps=4,
        step_callback=marked.append,
    )

    assert marked == [0, 1, 2, 3]
    torch.testing.assert_close(result, -torch.ones_like(initial))


def test_causal_visual_context_never_uses_future_frame():
    indices = build_causal_visual_context_indices(
        current_index=30,
        num_frames=100,
        video_fps=4.0,
        metadata_fps=30.0,
    )
    assert indices.tolist() == [22, 30]
    irregular = np.cumsum(np.asarray([0.0] + [0.03] * 99))
    timestamp_indices = build_causal_visual_context_indices(
        current_index=30,
        num_frames=100,
        video_fps=4.0,
        timestamps=irregular,
    )
    assert timestamp_indices.shape == (2,)
    assert int(timestamp_indices.max()) <= 30


def test_stage2_action_horizon_is_independent_of_two_frame_visual_history():
    plan = build_temporal_sampling_plan(
        num_frames=15,
        metadata_fps=15.0,
        config={
            "enabled": True,
            "mode": "video_action_target_fps",
            "video_fps": 4.0,
            "action_fps": 30.0,
            "max_video_frames": 2,
            "window_action_frames": 30,
            "window_duration_seconds": 1.0,
            "causal_visual_context": True,
            "allow_action_upsampling": True,
        },
    )
    assert plan.max_duration_seconds == 1.0
    assert plan.action_fps == 30.0
    assert plan.action_indices.shape == (30,)
    assert int(plan.action_indices.max()) < 15


def test_stage2_collator_uses_state_t_and_two_causal_frames():
    sample = {
        "demo_vision_features": torch.zeros(2, 3, 3, 32, 32, dtype=torch.uint8),
        "demo_state": torch.arange(30 * 324, dtype=torch.float32).reshape(30, 324),
        "state_valid_mask": torch.ones(30, 324, dtype=torch.bool),
        "demo_action": torch.zeros(30, 324),
        "valid_mask": torch.ones(30, 324),
        "camera_names": ["first_person", "wrist_left", "wrist_right"],
        "camera_valid_mask": torch.tensor([True, True, False]),
        "action_source": "action",
    }
    batch = V3Stage2Collator()([sample])
    assert batch["actor_images"].shape == (1, 2, 3, 3, 32, 32)
    assert batch["actor_camera_valid_mask"].tolist() == [[True, True, False]]
    assert torch.equal(batch["actor_state"][0], sample["demo_state"][0])
    assert batch["actor_state_valid_mask"].all()
    assert batch["future_action"].shape == (1, 30, 324)


def test_stage2_three_camera_dense_tokens_keep_views_and_build_mask():
    runner = V3Stage2Runner.__new__(V3Stage2Runner)
    nn.Module.__init__(runner)
    runner.camera_names = ("first_person", "wrist_left", "wrist_right")
    runner.num_cameras = 3
    runner.visual_encoder = None
    runner.visual_dim = 1024
    runner.deployment_only = False
    runner.camera_embedding = nn.Parameter(torch.zeros(3, 1024))
    dense = torch.randn(2, 3, 576, 1024)
    camera_valid = torch.tensor([[True, True, True], [True, False, True]])
    tokens, token_mask = runner.encode_visual(dense, camera_validity=camera_valid)
    assert tokens.shape == (2, 1728, 1024)
    assert token_mask.shape == (2, 1728)
    assert token_mask[0].all()
    assert not token_mask[1, 576:1152].any()
    assert torch.count_nonzero(tokens[1, 576:1152]) == 0


def test_stage2_int8_shard_batch_passes_preflight_and_cpu_transfer():
    sample = {
        "demo_vision_features_q": torch.ones(3, 1, 576, 1024, dtype=torch.int8),
        "demo_vision_features_scale": torch.full(
            (3, 1, 576, 1), 0.5, dtype=torch.float16
        ),
        "visual_feature_kind": "vjepa_precomputed",
        "vision_attention_mask": torch.ones(1, dtype=torch.bool),
        "demo_state": torch.zeros(30, 324),
        "state_valid_mask": torch.ones(30, 324, dtype=torch.bool),
        "demo_action": torch.zeros(30, 324),
        "valid_mask": torch.ones(30, 324),
        "camera_names": ["first_person", "wrist_left", "wrist_right"],
        "camera_valid_mask": torch.tensor([True, True, True]),
        "action_source": "action",
    }
    batch = V3Stage2Collator()([sample])
    validate_stage2_batch(
        batch,
        label="int8-test",
        feature_source="dense_cache",
        num_cameras=3,
    )
    moved = _move_v3_batch(
        batch, torch.device("cpu"), stage="v3_stage2_latent_flow"
    )
    assert moved["actor_images"].dtype == torch.float32
    assert moved["actor_images"].shape == (1, 3, 576, 1024)
    assert float(moved["actor_images"][0, 0, 0, 0]) == 0.5


def test_stage2_pick_bucket_collator_and_runner_use_two_real_cameras():
    sample = {
        "demo_vision_features": torch.randn(2, 1, 576, 1024),
        "visual_feature_kind": "vjepa_precomputed",
        "vision_attention_mask": torch.ones(1, dtype=torch.bool),
        "demo_state": torch.zeros(30, 324),
        "state_valid_mask": torch.ones(30, 324, dtype=torch.bool),
        "demo_action": torch.zeros(30, 324),
        "valid_mask": torch.ones(30, 324),
        "camera_names": ["first_person", "wrist_right"],
        "camera_valid_mask": torch.tensor([True, True]),
        "action_source": "action",
    }
    batch = V3Stage2Collator(["first_person", "wrist_right"])([sample])
    assert batch["actor_images"].shape == (1, 2, 576, 1024)
    assert batch["actor_camera_valid_mask"].shape == (1, 2)

    runner = V3Stage2Runner.__new__(V3Stage2Runner)
    nn.Module.__init__(runner)
    runner.camera_names = ("first_person", "wrist_right")
    runner.num_cameras = 2
    runner.visual_encoder = None
    runner.visual_dim = 1024
    runner.deployment_only = False
    runner.camera_embedding = nn.Parameter(torch.zeros(2, 1024))
    tokens, token_mask = runner.encode_visual(
        batch["actor_images"],
        camera_validity=batch["actor_camera_valid_mask"],
    )
    assert tokens.shape == (1, 1152, 1024)
    assert token_mask.shape == (1, 1152)
    assert token_mask.all()


def test_raw_latent_ablation_disables_codec_normalization_and_uses_requested_codec():
    cfg = load_config(
        "configs/train/"
        "v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached_no_latent_normalization.yaml"
    )
    validate_experiment_config(cfg)

    codec_cfg = cfg["model"]["latent_codec"]
    expected_codec = (
        "checkpoints/v3_action_decoder/v3_stage1_action_decoder_20260906_103140/"
        "v3_action_representation_with_decoder.pth"
    )
    assert codec_cfg["normalization_enabled"] is False
    assert codec_cfg["extraction"]["last_k"] == 2
    assert codec_cfg["encoder_checkpoint"] == expected_codec
    assert codec_cfg["decoder_checkpoint"] == expected_codec
    assert cfg["model"]["repa"]["target"] == "clean_raw_action_latent"
    assert cfg["training"]["torch_compile"]["enabled"] is False
    assert cfg["runtime"]["output_dir"].endswith("_no_latent_normalization")


def test_codec_can_bypass_latent_normalization_in_both_directions():
    decoder = _RecordingDecoder()
    codec = V3ActionLatentCodec(
        _DummyEncoder(),
        decoder,
        contract=V3LatentContract("v3", 8, "last_k_mean", 2, 2, 3),
        latent_mean=torch.tensor([10.0, 20.0, 30.0]),
        latent_std=torch.tensor([2.0, 3.0, 4.0]),
        eps=0.0,
        normalization_enabled=False,
    )
    raw = torch.randn(1, 2, 3, requires_grad=True)

    assert codec.normalize(raw) is raw
    decoded = codec.decode_normalized_with_input_grad(raw)
    assert torch.equal(decoder.last_input, raw.detach())
    decoded.sum().backward()
    assert torch.equal(raw.grad, torch.ones_like(raw))


def test_randobj_int8_config_enables_readahead_and_bounded_inductor_fusion():
    cfg = load_config(
        "configs/train/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached.yaml"
    )
    validate_experiment_config(cfg)

    assert cfg["data"]["stage2_visual_shards"]["read_ahead"] is True
    compile_cfg = cfg["training"]["torch_compile"]
    assert compile_cfg["enabled"] is True
    assert compile_cfg["max_fusion_size"] == 16
    assert compile_cfg["persistent_reductions"] is False
    assert compile_cfg["eager_visual_rms_norm"] is True
    profiler_cfg = cfg["training"]["step_profiler"]
    assert profiler_cfg["enabled"] is True
    assert profiler_cfg["profile_freq"] == 100


def test_task_id_conditioning_is_zero_residual_at_initialization():
    torch.manual_seed(91)
    baseline = _tiny_dit().eval()
    conditioned = V3LatentDiT({
        "latent_dim": 8,
        "hidden_dim": 16,
        "token_count": 4,
        "state_dim": 6,
        "visual_dim": 16,
        "depth": 2,
        "heads": 4,
        "mlp_ratio": 2.0,
        "repa": {"enabled": True, "layer_depth": 1},
        "task_id_conditioning": {"enabled": True, "num_tasks": 3},
    }).eval()
    incompatible = conditioned.load_state_dict(baseline.state_dict(), strict=False)
    assert incompatible.missing_keys == ["task_embedding.weight"]
    assert incompatible.unexpected_keys == []
    assert torch.count_nonzero(conditioned.task_embedding.weight) == 0

    latent = torch.randn(2, 4, 8)
    flow_time = torch.tensor([0.2, 0.8])
    visual = torch.randn(2, 9, 16)
    state = torch.randn(2, 6)
    expected = baseline(latent, flow_time, visual, state)["velocity"]
    actual = conditioned(
        latent,
        flow_time,
        visual,
        state,
        task_indices=torch.tensor([0, 2]),
    )["velocity"]
    assert torch.equal(actual, expected)
    with pytest.raises(ValueError, match="task_indices must be"):
        conditioned(latent, flow_time, visual, state)


def test_task_id_collator_maps_configured_names_and_rejects_unknown():
    sample = {
        "demo_vision_features": torch.zeros(2, 3, 3, 16, 16, dtype=torch.uint8),
        "demo_state": torch.zeros(30, 324),
        "state_valid_mask": torch.ones(30, 324, dtype=torch.bool),
        "demo_action": torch.zeros(30, 324),
        "valid_mask": torch.ones(30, 324),
        "camera_names": ["first_person", "wrist_left", "wrist_right"],
        "camera_valid_mask": torch.tensor([True, True, True]),
        "action_source": "action",
        "task_id": "pick_bucket",
    }
    collator = V3Stage2Collator(task_ids=["click_mouse", "pick_bucket"])
    batch = collator([sample])
    assert batch["task_indices"].dtype == torch.long
    assert batch["task_indices"].tolist() == [1]
    moved = _move_v3_batch(batch, torch.device("cpu"), stage="v3_stage2_latent_flow")
    assert moved["task_indices"].tolist() == [1]

    with pytest.raises(ValueError, match="Unknown V3 Stage-2 task ID"):
        collator([{**sample, "task_id": "not_configured"}])


def test_three_ablation_configs_pin_the_120k_baseline_contract():
    prefix = "configs/train/v3_stage2_latent_flow_repa_randobj_decode_loss_int8_cached"
    paths = {
        "task": f"{prefix}_task_id.yaml",
        "raw": f"{prefix}_no_latent_normalization_baseline_codec.yaml",
        "codec": f"{prefix}_codec_20260910_131832.yaml",
    }
    configs = {name: load_config(path) for name, path in paths.items()}
    for name, cfg in configs.items():
        validate_experiment_config(cfg)
        assert "extends:" not in Path(paths[name]).read_text(encoding="utf-8")
        assert cfg["model"]["latent_codec"]["extraction"]["last_k"] == 2
        assert cfg["training"]["max_steps"] == 120000
        assert cfg["training"]["batch_size"] == 128
        assert cfg["data"]["stage2_visual_shards"]["read_ahead"] is False
        assert cfg["training"]["step_profiler"]["enabled"] is False

    baseline_codec = (
        "checkpoints/v3_action_decoder/"
        "v3_stage1_action_decoder_20260907_134901_frozen_from_stage2_120000/"
        "v3_action_representation_with_decoder.pth"
    )
    assert configs["task"]["model"]["latent_codec"]["decoder_checkpoint"] == baseline_codec
    assert configs["raw"]["model"]["latent_codec"]["decoder_checkpoint"] == baseline_codec
    assert configs["raw"]["model"]["latent_codec"]["normalization_enabled"] is False
    assert configs["raw"]["model"]["repa"]["target"] == "clean_raw_action_latent"
    assert configs["codec"]["model"]["latent_codec"]["decoder_checkpoint"].endswith(
        "v3_stage1_action_decoder_20260910_131832/v3_action_representation_with_decoder.pth"
    )
