from __future__ import annotations

import copy

import pytest
import torch

from models.v3.action import (
    AnatomicalFrameEmbedder,
    StructuredActionMaskGenerator,
    V3ActionEncoder,
    expand_v3_group_mask,
)
from models.v3.encoder import DexterousMappingV3Encoder
from models.v3.runner import DexterousMappingV3Runner
from train.train import _load_v3_action_encoder_checkpoint


def _runner_config(stage: str = "v3_stage1_pretrain") -> dict:
    return {
        "experiment": {"method": "v3_action_representation", "stage": stage},
        "common": {"action_dim": 324, "pred_horizon": 30},
        "model": {
            "v3_encoder": {
                "visual": {"feature_source": "precomputed"},
                "action": {
                    "action_dim": 324, "horizon": 30, "embed_dim": 512,
                    "depth": 1, "num_heads": 8, "dropout": 0.0,
                },
                "alignment": {
                    "video_dim": 1024, "action_dim": 512,
                    "projection_dim": 64, "num_heads": 8,
                },
                "ibot": {
                    "prototype_count": 32, "head_hidden_dim": 64, "bottleneck_dim": 16,
                    "teacher_temperature_warmup_steps": 4,
                    "mask": {
                        "modes": ["temporal_span", "temporal_part_block"],
                        "ratio": 0.5, "temporal_span_frames": 4,
                    },
                },
            },
            "action_decoder": {
                "horizon": 30, "max_horizon": 30, "action_dim": 198,
                "target_layout": "bimanual_prefix",
                "source_hand_dim": 162, "output_hand_dim": 99,
                "decoder_dim": 512, "depth": 1, "num_heads": 8, "dropout": 0.0,
            },
        },
        "training": {"loss_weights": {"siglip": 1.0, "ibot": 0.75}},
    }


def _action_mae_runner_config() -> dict:
    config = _runner_config()
    config["training"]["loss_weights"] = {
        "siglip": 0.0, "ibot": 0.0, "action_mae": 1.0,
    }
    config["model"]["v3_encoder"]["action_mae"] = {
        "velocity_weight": 0.0,
        "mask": {
            "modes": ["temporal_span", "temporal_part_block"],
            "ratio": 0.5,
            "temporal_span_frames": 4,
        },
    }
    config["model"]["action_mae_decoder"] = {
        "horizon": 30, "max_horizon": 30, "action_dim": 324,
        "target_layout": "full", "decoder_dim": 512,
        "depth": 1, "num_heads": 8, "dropout": 0.0,
    }
    return config


def test_v3_action_is_one_token_per_frame_and_validity_is_separate():
    encoder = V3ActionEncoder({
        "action_dim": 324, "horizon": 30, "embed_dim": 512,
        "depth": 1, "num_heads": 8, "dropout": 0.0,
    })
    action = torch.randn(2, 30, 324)
    validity = torch.ones_like(action)
    validity[0, -2:] = 0
    output = encoder(action, validity, return_encoding=True)
    assert output.tokens.shape == (2, 30, 512)
    assert output.group_validity.shape == (2, 30, 12)
    assert not output.timestep_validity[0, -2:].any()
    assert torch.count_nonzero(output.tokens[0, -2:]) == 0


def test_v3_action_representation_supports_configurable_last_k_sum():
    encoder = V3ActionEncoder({
        "action_dim": 324, "horizon": 30, "embed_dim": 512,
        "depth": 8, "num_heads": 8, "dropout": 0.0,
        "output_layer": "final",
        "layer_aggregation": {
            "enabled": True, "last_k": 2, "mode": "sum",
            "normalize_each_layer": True, "scale": "mean",
        },
    })
    assert encoder.latent_definition == {
        "source": "last_k_layers",
        "layer_indices": [7, 8],
        "last_k": 2,
        "post_norm": True,
        "aggregation": "sum",
        "scale": "mean",
    }
    with pytest.raises(ValueError, match="output_layer='final'"):
        V3ActionEncoder({"output_layer": "last_k"})
    with pytest.raises(ValueError, match="exceeds"):
        V3ActionEncoder({"depth": 2, "layer_aggregation": {"enabled": True, "last_k": 4}})


def test_v3_action_transformer_width_scales_independently_of_latent_dim():
    encoder = V3ActionEncoder({
        "action_dim": 324, "horizon": 30, "embed_dim": 512,
        "transformer_dim": 768, "depth": 2, "num_heads": 12, "dropout": 0.0,
        "layer_aggregation": {
            "enabled": True, "last_k": 2, "mode": "sum",
            "normalize_each_layer": True, "scale": "mean",
        },
    })
    output = encoder(torch.randn(2, 30, 324))
    assert encoder.transformer_dim == 768
    assert encoder.embed_dim == 512
    assert output.shape == (2, 30, 512)
    assert encoder.frame_embedder.frame_fuse.out_features == 768
    assert encoder.representation_projection.in_features == 768
    assert encoder.representation_projection.out_features == 512


def test_v3_action_last_k_aggregation_is_the_decoder_latent():
    class AddLayer(torch.nn.Module):
        def __init__(self, value: float):
            super().__init__()
            self.value = value

        def forward(self, x, **_):
            return x + self.value

    encoder = V3ActionEncoder({
        "action_dim": 324, "horizon": 30, "embed_dim": 16,
        "depth": 3, "num_heads": 4, "dropout": 0.0,
        "layer_aggregation": {
            "enabled": True, "last_k": 2, "mode": "sum",
            "normalize_each_layer": False, "scale": "mean",
        },
    })
    encoder.layers = torch.nn.ModuleList([AddLayer(1.0), AddLayer(2.0), AddLayer(4.0)])
    action = torch.randn(1, 30, 324)
    embedded = encoder.frame_embedder(action).tokens
    # Tower states are x+1, x+3, x+7; the latent is mean(last two)=x+5.
    latent = encoder(action)
    assert torch.allclose(latent, embedded + 5.0, atol=1e-6)


def test_anatomical_mask_changes_only_requested_group_and_is_not_raw_zero():
    torch.manual_seed(3)
    embedder = AnatomicalFrameEmbedder(part_embed_dim=32, embed_dim=512)
    action = torch.randn(1, 30, 324)
    group_mask = torch.zeros(1, 30, 12, dtype=torch.bool)
    group_mask[:, 5:10, 1] = True
    clean = embedder(action, return_group_embeddings=True)
    masked = embedder(action, group_mask=group_mask, return_group_embeddings=True)
    assert torch.equal(clean.group_embeddings[:, :, 0], masked.group_embeddings[:, :, 0])
    assert not torch.equal(clean.group_embeddings[:, 5:10, 1], masked.group_embeddings[:, 5:10, 1])
    zero_action = action.clone()
    thumb_indices = embedder.group_indices[1]
    zero_action[:, 5:10, list(thumb_indices)] = 0
    zero = embedder(zero_action, return_group_embeddings=True)
    assert not torch.equal(zero.group_embeddings[:, 5:10, 1], masked.group_embeddings[:, 5:10, 1])


def test_structured_mask_never_targets_invalid_groups():
    valid = torch.ones(2, 30, 12, dtype=torch.bool)
    valid[0, :, 1] = False
    valid[1, -5:] = False
    mask = StructuredActionMaskGenerator({
        "ratio": 0.5, "temporal_span_frames": 4,
        "modes": ["temporal_span", "temporal_part_block"],
    })(valid)
    assert mask.shape == valid.shape
    assert mask.any(dim=(1, 2)).all()
    assert not (mask & ~valid).any()


def test_group_mask_expands_to_exact_d324_anatomical_indices():
    action = torch.zeros(1, 30, 324)
    group_mask = torch.zeros(1, 30, 12, dtype=torch.bool)
    group_mask[:, 7, 1] = True
    expanded = expand_v3_group_mask(group_mask, action)
    expected = torch.zeros_like(expanded)
    expected[:, 7, list(AnatomicalFrameEmbedder().group_indices[1])] = True
    assert torch.equal(expanded, expected)


@pytest.mark.parametrize("mode", ["temporal_span", "temporal_part_block"])
def test_structured_mask_vectorized_path_selects_exact_target(mode: str):
    torch.manual_seed(17)
    valid = torch.rand(9, 30, 12) > 0.23
    valid[0] = False
    valid[1, -7:] = False
    ratio = 0.37
    mask = StructuredActionMaskGenerator({
        "ratio": ratio,
        "temporal_span_frames": 4,
        "modes": [mode],
    })(valid)

    valid_count = valid.sum(dim=(1, 2))
    expected = torch.round(valid_count.float() * ratio).long()
    expected = torch.where(valid_count > 0, expected.clamp_min(1), torch.zeros_like(expected))
    expected = torch.minimum(expected, valid_count)
    assert torch.equal(mask.sum(dim=(1, 2)), expected)
    assert not (mask & ~valid).any()


def test_anatomical_group_indices_are_cached_without_changing_checkpoint_keys():
    embedder = AnatomicalFrameEmbedder(part_embed_dim=8, embed_dim=32)
    buffers = dict(embedder.named_buffers())
    assert len([name for name in buffers if name.startswith("_group_indices_")]) == 12
    assert not any(name.startswith("_group_indices_") for name in embedder.state_dict())


def test_dense_visual_contract_has_no_spatial_pooling():
    encoder = DexterousMappingV3Encoder({
        "visual": {"feature_source": "precomputed"},
        "action": {"action_dim": 324, "horizon": 30, "embed_dim": 512, "depth": 1},
        "alignment": {"video_dim": 1024, "action_dim": 512, "projection_dim": 64},
    })
    dense = torch.randn(2, 1, 2, 576, 1024)
    assert encoder.encode_video(dense).shape == (2, 1152, 1024)
    with pytest.raises(ValueError, match="dense"):
        encoder.encode_video(torch.randn(2, 1, 2, 64, 1024))


def test_stage1_has_exact_two_loss_contract_and_frozen_ema_teacher():
    torch.manual_seed(5)
    runner = DexterousMappingV3Runner(_runner_config())
    action = torch.randn(2, 30, 324)
    visual = torch.randn(2, 2, 576, 1024)
    output = runner.compute_loss_stage1(visual, action, valid_mask=torch.ones_like(action))
    expected = output["siglip_loss"] + 0.75 * output["ibot_loss"]
    assert torch.allclose(output["loss"].detach(), expected, atol=1e-5)
    output["loss"].backward()
    assert any(parameter.grad is not None for parameter in runner.action_student.parameters())
    assert all(not parameter.requires_grad for parameter in runner.ibot.teacher_encoder.parameters())
    assert all(parameter.grad is None for parameter in runner.ibot.teacher_encoder.parameters())


def test_stage1_siglip_only_does_not_build_or_run_ibot():
    config = _runner_config()
    config["training"]["loss_weights"] = {"siglip": 1.0, "ibot": 0.0}
    runner = DexterousMappingV3Runner(config)
    assert runner.encoder.alignment is not None
    assert runner.ibot is None
    assert runner.mask_generator is None

    output = runner.compute_loss_stage1(
        torch.randn(2, 2, 576, 1024),
        torch.randn(2, 30, 324),
        valid_mask=torch.ones(2, 30, 324),
    )
    assert "siglip_loss" in output
    assert "ibot_loss" not in output
    assert torch.equal(output["loss"].detach(), output["siglip_loss"])
    assert runner.post_optimizer_step(step=1, total_steps=10) == 0.0


def test_stage1_ibot_only_does_not_build_or_require_visual_branch():
    config = _runner_config()
    config["training"]["loss_weights"] = {"siglip": 0.0, "ibot": 1.0}
    runner = DexterousMappingV3Runner(config)
    assert runner.encoder.alignment is None
    assert runner.encoder.visual_encoder is None
    assert runner.ibot is not None

    output = runner.compute_loss_stage1(
        action=torch.randn(2, 30, 324),
        valid_mask=torch.ones(2, 30, 324),
    )
    assert "ibot_loss" in output
    assert "siglip_loss" not in output
    assert torch.equal(output["loss"].detach(), output["ibot_loss"])
    output["loss"].backward()
    assert any(parameter.grad is not None for parameter in runner.action_student.parameters())


def test_stage1_action_mae_is_action_only_and_updates_encoder_and_temporary_decoder():
    torch.manual_seed(23)
    runner = DexterousMappingV3Runner(_action_mae_runner_config())
    assert runner.encoder.alignment is None
    assert runner.encoder.visual_encoder is None
    assert runner.ibot is None
    assert runner.action_mae_decoder is not None
    assert all(not parameter.requires_grad for parameter in runner.decoder.parameters())

    output = runner.compute_loss_stage1(
        action=torch.randn(1, 30, 324),
        valid_mask=torch.ones(1, 30, 324),
    )
    assert 0.0 < output["action_mae_masked_dof_ratio"] <= 1.0
    assert torch.equal(output["loss"].detach(), output["action_mae_loss"])
    output["loss"].backward()
    assert any(parameter.grad is not None for parameter in runner.action_student.parameters())
    assert any(parameter.grad is not None for parameter in runner.action_mae_decoder.parameters())
    assert all(parameter.grad is None for parameter in runner.decoder.parameters())
    assert runner.action_encoder_export()["pretraining_objectives"] == {
        "siglip": False, "ibot": False, "action_mae": True,
    }


def test_action_mae_masks_raw_targets_before_the_encoder_and_scores_only_masked_dofs():
    torch.manual_seed(29)
    runner = DexterousMappingV3Runner(_action_mae_runner_config()).eval()
    action = torch.randn(1, 30, 324)
    validity = torch.ones_like(action, dtype=torch.bool)
    group_mask = torch.zeros(1, 30, 12, dtype=torch.bool)
    group_mask[:, 8:12, 2] = True
    dof_mask = expand_v3_group_mask(group_mask, action)

    first = runner.compute_action_mae(action, validity, group_mask=group_mask)
    masked_changed = action.clone()
    masked_changed[dof_mask] += 100.0
    second = runner.compute_action_mae(masked_changed, validity, group_mask=group_mask)
    assert torch.allclose(
        first["action_mae_prediction"], second["action_mae_prediction"], atol=1e-6
    )

    runner.action_mae_decoder.forward = lambda encoder_tokens, **_: encoder_tokens.new_zeros(
        encoder_tokens.shape[0], 30, 324
    )
    scored = runner.compute_action_mae(action, validity, group_mask=group_mask)
    unmasked_changed = action.clone()
    unmasked_changed[~dof_mask] += 100.0
    third = runner.compute_action_mae(unmasked_changed, validity, group_mask=group_mask)
    assert torch.equal(scored["loss"], third["loss"])


def test_teacher_ema_updates_after_optimizer_step():
    runner = DexterousMappingV3Runner(_runner_config())
    teacher_before = copy.deepcopy(next(runner.ibot.teacher_encoder.parameters()).detach())
    center_before = runner.ibot.center.clone()
    action = torch.randn(2, 30, 324)
    clean = runner.action_student(action, torch.ones_like(action), return_encoding=True)
    group_mask = runner.mask_generator(clean.group_validity)
    runner.ibot(runner.action_student, action, torch.ones_like(action), group_mask)
    assert torch.equal(center_before, runner.ibot.center)
    with torch.no_grad():
        next(runner.action_student.parameters()).add_(1.0)
    momentum = runner.post_optimizer_step(step=1, total_steps=10)
    teacher_after = next(runner.ibot.teacher_encoder.parameters()).detach()
    assert 0.996 <= momentum <= 1.0
    assert not torch.equal(teacher_before, teacher_after)
    assert not torch.equal(center_before, runner.ibot.center)


def test_decoder_stage_freezes_encoder_and_reconstructs_each_hand_d99():
    runner = DexterousMappingV3Runner(_runner_config("v3_decoder_train"))
    assert all(not parameter.requires_grad for parameter in runner.action_student.parameters())
    assert all(parameter.requires_grad for parameter in runner.decoder.parameters())
    action = torch.randn(2, 30, 324)
    output = runner.compute_loss_decoder(action, valid_mask=torch.ones_like(action))
    assert output["action_prediction"].shape == (2, 30, 198)
    output["loss"].backward()
    assert all(parameter.grad is None for parameter in runner.action_student.parameters())
    assert any(parameter.grad is not None for parameter in runner.decoder.parameters())


def test_v3_decoder_loss_ignores_each_hands_auxiliary_joint_positions():
    runner = DexterousMappingV3Runner(_runner_config("v3_decoder_train"))
    runner.decoder.forward = lambda encoder_tokens, **_: encoder_tokens.new_zeros(
        encoder_tokens.shape[0], 30, 198
    )
    action = torch.randn(1, 30, 324)
    validity = torch.ones_like(action)
    first = runner.compute_loss_decoder(action, valid_mask=validity)["loss"]

    auxiliary_changed = action.clone()
    auxiliary_changed[..., 99:162] += 1000.0
    auxiliary_changed[..., 261:324] -= 1000.0
    second = runner.compute_loss_decoder(auxiliary_changed, valid_mask=validity)["loss"]

    assert torch.equal(runner.decoder.select_target(action), runner.decoder.select_target(auxiliary_changed))
    assert torch.equal(first, second)


def test_v3_decoder_expands_hand_level_validity_to_d198():
    runner = DexterousMappingV3Runner(_runner_config("v3_decoder_train"))
    action = torch.randn(1, 30, 324)
    hand_validity = torch.ones(1, 30, 2, dtype=torch.bool)
    hand_validity[..., 0] = False
    output = runner.compute_loss_decoder(action, valid_mask=hand_validity)
    assert output["loss"].isfinite()


def test_v3_decoder_noise_is_added_in_normalized_feature_space_with_clean_mix():
    cfg = _runner_config("v3_decoder_train")
    cfg["training"]["decoder_latent_noise"] = {
        "enabled": True,
        "normalization": "feature_stats",
        "distribution": "uniform",
        "tau": 0.05,
        "clean_probability": 0.25,
        "warmup_steps": 0,
        "eps": 1e-5,
    }
    runner = DexterousMappingV3Runner(cfg)
    scales = torch.tensor([0.1, 1.0, 10.0, 100.0]).view(1, 1, 4)
    latent = torch.randn(128, 30, 4) * scales
    validity = torch.ones(128, 30, dtype=torch.bool)
    validity[:, -2:] = False

    torch.manual_seed(7)
    noisy, stats = runner._decoder_latent_input(latent, validity=validity)
    delta = noisy - latent
    changed = delta[:, :-2].abs().sum(dim=(1, 2)) > 0
    clean_fraction = (~changed).float().mean()
    feature_std = latent[:, :-2].std(dim=(0, 1), correction=0)
    normalized_delta = delta[:, :-2] / feature_std.view(1, 1, -1)
    noisy_rows = normalized_delta[changed]
    normalized_noise_std = noisy_rows.std(dim=(0, 1), correction=0)

    assert torch.equal(noisy[:, -2:], latent[:, -2:])
    assert 0.15 < clean_fraction < 0.35
    assert torch.isclose(stats["decoder_latent_clean_fraction"], clean_fraction)
    assert 0.0 < stats["decoder_latent_noise_std"] <= 0.05
    assert normalized_noise_std.max() / normalized_noise_std.min() < 1.25
    assert stats["decoder_latent_noise_ratio"] > 0


def test_v3_decoder_noise_warms_up_and_is_disabled_in_eval():
    cfg = _runner_config("v3_decoder_train")
    cfg["training"]["decoder_latent_noise"] = {
        "enabled": True,
        "normalization": "feature_stats",
        "distribution": "uniform",
        "tau": 0.05,
        "clean_probability": 0.25,
        "warmup_steps": 100,
        "eps": 1e-5,
    }
    runner = DexterousMappingV3Runner(cfg)
    latent = torch.randn(8, 30, 16)
    validity = torch.ones(8, 30, dtype=torch.bool)

    _, early = runner._decoder_latent_input(latent, validity=validity, optimizer_step=0)
    _, ready = runner._decoder_latent_input(latent, validity=validity, optimizer_step=99)
    assert torch.isclose(early["decoder_latent_noise_tau"], torch.tensor(0.0005))
    assert torch.isclose(ready["decoder_latent_noise_tau"], torch.tensor(0.05))

    runner.eval()
    clean, eval_stats = runner._decoder_latent_input(latent, validity=validity, optimizer_step=99)
    assert torch.equal(clean, latent)
    assert eval_stats["decoder_latent_noise_std"] == 0
    assert eval_stats["decoder_latent_clean_fraction"] == 1


def test_downstream_exports_strictly_reload(tmp_path):
    source = DexterousMappingV3Runner(_runner_config())
    encoder_path = tmp_path / "v3_action_encoder_only.pth"
    encoder_export = source.action_encoder_export({"representation": "absolute_d324"})
    assert "final_layer" in encoder_export["representation_version"]
    assert encoder_export["latent_definition"] == source.action_student.latent_definition
    assert encoder_export["d324_schema"]["semantic"] == "absolute_d324"
    assert len(encoder_export["d324_schema"]["groups"]) == 12
    torch.save(encoder_export, encoder_path)
    target = DexterousMappingV3Runner(_runner_config("v3_decoder_train"))
    _load_v3_action_encoder_checkpoint(encoder_path, target)
    assert target.encoder_pretraining_objectives == encoder_export["pretraining_objectives"]
    for expected, actual in zip(source.action_student.parameters(), target.action_student.parameters()):
        assert torch.equal(expected, actual)
    combined = target.encoder_decoder_export({"representation": "absolute_d324"})
    assert combined["checkpoint_format"] == "dex_v3_action_encoder_decoder"
    assert combined["checkpoint_version"] == 3
    assert combined["shape_contract"] == {"input": [30, 324], "latent": [30, 512]}
    assert combined["decoder_shape_contract"] == {"input": [30, 512], "output": [30, 198]}
    assert combined["decoder_target_layout"] == {
        "name": "bimanual_prefix",
        "source_hand_dim": 162,
        "output_hand_dim": 99,
        "hand_count": 2,
    }
    assert combined["decoder_latent_noise"]["normalization"] == "feature_stats"


def test_action_mae_metadata_survives_production_decoder_export(tmp_path):
    source = DexterousMappingV3Runner(_action_mae_runner_config())
    encoder_path = tmp_path / "action_mae_encoder.pth"
    torch.save(source.action_encoder_export(), encoder_path)

    target = DexterousMappingV3Runner(_runner_config("v3_decoder_train"))
    _load_v3_action_encoder_checkpoint(encoder_path, target)
    combined = target.encoder_decoder_export()
    assert combined["pretraining_objectives"] == {
        "siglip": False, "ibot": False, "action_mae": True,
    }


def test_full_stage1_checkpoint_enforces_latent_definition(tmp_path):
    source = DexterousMappingV3Runner(_runner_config())
    target = DexterousMappingV3Runner(_runner_config("v3_decoder_train"))
    checkpoint = {
        "checkpoint_format": "dex_v3_train",
        "stage": "v3_stage1_pretrain",
        "representation_version": source.representation_version,
        "latent_definition": source.action_student.latent_definition,
        "model_state_dict": {
            f"encoder.action_student.{key}": value
            for key, value in source.action_student.state_dict().items()
        },
    }
    path = tmp_path / "final_checkpoint.pth"
    torch.save(checkpoint, path)
    _load_v3_action_encoder_checkpoint(path, target)

    checkpoint["latent_definition"] = {**checkpoint["latent_definition"], "source": "last_k"}
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="latent definition mismatch"):
        _load_v3_action_encoder_checkpoint(path, target)


def test_final_layer_checkpoint_can_initialize_last_k_decoder_extraction(tmp_path, capsys):
    source = DexterousMappingV3Runner(_runner_config())
    target_config = _runner_config("v3_decoder_train")
    target_config["model"]["v3_encoder"]["action"]["layer_aggregation"] = {
        "enabled": True,
        "last_k": 1,
        "mode": "sum",
        "normalize_each_layer": True,
        "scale": "mean",
    }
    target = DexterousMappingV3Runner(target_config)
    checkpoint = {
        "checkpoint_format": "dex_v3_train",
        "stage": "v3_stage1_pretrain",
        "representation_version": source.representation_version,
        "latent_definition": source.action_student.latent_definition,
        "model_state_dict": {
            f"encoder.action_student.{key}": value
            for key, value in source.action_student.state_dict().items()
        },
    }
    path = tmp_path / "final_layer_checkpoint.pth"
    torch.save(checkpoint, path)

    _load_v3_action_encoder_checkpoint(path, target)

    assert target.action_student.latent_definition["source"] == "last_k_layers"
    assert "post-hoc latent extraction" in capsys.readouterr().out
    for expected, actual in zip(source.action_student.parameters(), target.action_student.parameters()):
        assert torch.equal(expected, actual)


def test_last_k_checkpoint_can_initialize_different_last_k_decoder_extraction(tmp_path, capsys):
    source_config = _runner_config()
    source_config["model"]["v3_encoder"]["action"].update({
        "depth": 3,
        "layer_aggregation": {
            "enabled": True,
            "last_k": 2,
            "mode": "sum",
            "normalize_each_layer": True,
            "scale": "mean",
        },
    })
    source = DexterousMappingV3Runner(source_config)
    target_config = copy.deepcopy(source_config)
    target_config["experiment"]["stage"] = "v3_decoder_train"
    target_config["model"]["v3_encoder"]["action"]["layer_aggregation"]["last_k"] = 3
    target = DexterousMappingV3Runner(target_config)
    checkpoint = {
        "checkpoint_format": "dex_v3_train",
        "stage": "v3_stage1_pretrain",
        "representation_version": source.representation_version,
        "latent_definition": source.action_student.latent_definition,
        "model_state_dict": {
            f"encoder.action_student.{key}": value
            for key, value in source.action_student.state_dict().items()
        },
    }
    path = tmp_path / "last2_checkpoint.pth"
    torch.save(checkpoint, path)

    _load_v3_action_encoder_checkpoint(path, target)

    assert target.action_student.latent_definition["last_k"] == 3
    assert "post-hoc latent extraction" in capsys.readouterr().out
    for expected, actual in zip(source.action_student.parameters(), target.action_student.parameters()):
        assert torch.equal(expected, actual)
