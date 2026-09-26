import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.dexterous_mapping_runner import DexterousMappingRunner
from models.rdt.model import DexDiT
from models.v2 import ActorContextBatch, DexterousMappingV2Runner, IntentDemoBatch, TargetFutureBatch
from models.v2.components import (
    ConditionMLP,
    ConditionQFormer,
    SharedQueryFusion,
    SourceBalancedSharedQueryFusion,
    UnifiedActionDecoder,
    UnifiedActionEncoder,
    VJEPAMaskGenerator,
    VisualFeatureDecoder,
    VisualTokenPooler,
    masked_mse,
)
from models.v2.vjepa2 import FrozenVJEPA2VideoEncoder
from models.v2.action import NATIVE44_ANATOMICAL_GROUPS
from models.v2.runner import (
    _stage2_decoded_wrist_losses,
    apply_repa_guidance,
    build_rtc_prefix_plan,
    pad_rtc_known_prefix,
)
from train.common.config import build_model_from_config, validate_experiment_config
from train.train import (
    _move_stage2_real_batch,
    _v2_stage2_absolute_rollout_metrics,
)
from dataset.action_preprocessing import ACTION_DIM, HAND_DIM, IDENTITY_6D
from dataset.stage2_cross_dataset import DataCollatorForStage2, Stage2CrossCombinationDataset
from scripts.precompute_stage1_latents_stage2 import _window_starts


def tiny_v2_config(stage="stage1_pretrain"):
    return {
        "experiment": {"method": "v2_latent_action", "stage": stage},
        "common": {"action_dim": 324, "pred_horizon": 6},
        "model": {
            "vision_dim": 16,
            "intent_encoder": {
                "structure": "vjepa2_masked_video",
                "dim": 32,
                "visual_encoder": {
                    "type": "vjepa2_1",
                    "feature_source": "precomputed",
                    "output_dim": 16,
                    "patch_mask_ratio": 0.5,
                    "temporal_mask_ratio": 0.0,
                    "visual_loss_scope": "all",
                },
                "action_encoder": {
                    "type": "transformer_mae",
                    "action_space": "human_mano",
                    "action_dim": 324,
                    "dim": 32,
                    "depth": 1,
                    "num_heads": 4,
                    "t_patch": 2,
                    "support_bimanual": True,
                },
                "fusion": {"depth": 1, "num_heads": 4},
            },
            "action_decoder": {
                "horizon": 6,
                "max_horizon": 16,
                "action_dim": 324,
                "decoder_dim": 32,
                "depth": 1,
                "num_heads": 4,
            },
            "visual_feature_decoder": {
                "target_dim": 16,
                "decoder_dim": 32,
                "attention_type": "cross_attention",
                "depth": 1,
                "num_heads": 4,
                "max_temporal_tokens": 8,
                "max_patch_tokens": 8,
            },
            "actor_condition_encoder": {
                "visual_dim": 16,
                "dim": 32,
                "proprio_dim": 324,
                "robot_ids": ["xhand"],
            },
            "action_generator": {"predict_space": "fused_tokens"},
            "latent_dit_policy": {
                "dim": 32,
                "depth": 2,
                "heads": 4,
                "actor_cond_len": 6,
                "policy_tokens": 36,
                "dtype": "float32",
            },
            "flow_matching": {"x0_sigma": 1.0, "num_inference_steps": 2},
        },
        "training": {
            "loss_weights": {
                "action_rec": 1.0,
                "visual_pred": 0.1,
                "smooth": 0.01,
                "flow": 1.0,
                "decode": 0.1,
            }
        },
    }


def tiny_baseline_config():
    return {
        "experiment": {"method": "baseline_direct_action", "stage": "legacy_stage2"},
        "common": {"action_dim": 324, "pred_horizon": 4},
        "model": {
            "vision_dim": 16,
            "embed_dim": 32,
            "intent_cond_len": 4,
            "vision_cond_len": 4,
            "proprio_dim": 324,
            "intent_branch": {
                "encoder_depth": 1,
                "decoder_depth": 1,
                "num_heads": 4,
                "t_patch": 2,
                "sparse_sample_rate": 2,
                "support_bimanual": True,
                "vision_fusion": {"fusion_type": "film", "vision_token_mode": "cls"},
            },
            "dit": {"hidden_size": 32, "depth": 1, "num_heads": 4, "intent_dim": 32, "vision_dim": 32},
        },
    }


def tiny_v2_dinov3_config():
    cfg = tiny_v2_config("stage1_pretrain")
    cfg["model"]["intent_encoder"]["structure"] = "dinov3_action_decoder"
    cfg["model"]["intent_encoder"]["visual_encoder"]["type"] = "dinov3"
    cfg["model"]["intent_encoder"]["visual_encoder"]["patch_mask_ratio"] = 0.0
    cfg["model"]["intent_encoder"]["visual_encoder"]["temporal_mask_ratio"] = 0.0
    return cfg


def tiny_v2_shared_query_config(stage="stage1_pretrain"):
    cfg = tiny_v2_config(stage)
    cfg["model"]["intent_encoder"]["fusion"] = {
        "type": "source_balanced_shared_query",
        "num_shared_queries": 4,
        "depth": 1,
        "num_heads": 4,
    }
    cfg["model"]["latent_dit_policy"]["policy_tokens"] = 4
    cfg["model"]["condition_adapters"] = {
        "intent_qformer": {"enabled": True, "num_queries": 4, "depth": 1, "num_heads": 4},
        "actor_qformer": {
            "enabled": True,
            "num_queries": 3,
            "depth": 1,
            "num_heads": 4,
            "append_robot_token": True,
        },
    }
    cfg["model"]["latent_dit_policy"]["actor_cond_len"] = 4
    cfg["model"]["intent_encoder"]["action_encoder"]["token_mask_ratio"] = 0.5
    cfg["model"]["intent_encoder"]["visual_encoder"]["visual_loss_scope"] = "masked"
    cfg["training"]["loss_weights"]["latent_balance"] = 0.01
    return cfg


def configure_direct_route_for_validation(cfg):
    cfg["experiment"]["actor_conditioning_mode"] = "direct_proprio_current_image"
    visual_cfg = cfg["model"]["intent_encoder"]["visual_encoder"]
    visual_cfg["feature_source"] = "raw_video"
    visual_cfg["allow_missing_weights"] = True
    data_cfg = cfg.setdefault("data", {})
    data_cfg["visual_feature_cache"] = {"enabled": False}
    data_cfg["stage1_latent_cache"] = {
        "enabled": False,
        "use_intent": True,
        "use_windows": False,
    }
    return cfg


def make_v2_batch(batch_size=2):
    return {
        "visual_features": torch.randn(batch_size, 3, 2, 16),
        "action": torch.randn(batch_size, 8, 324),
        "valid_mask": torch.ones(batch_size, 8, 324),
        "current_proprio": torch.randn(batch_size, 1, 324),
        "robot_id": ["human"] * batch_size,
    }


def test_config_builds_baseline_and_v2():
    validate_experiment_config(tiny_v2_config())
    assert isinstance(build_model_from_config(tiny_v2_config()), DexterousMappingV2Runner)
    assert isinstance(build_model_from_config(tiny_baseline_config()), DexterousMappingRunner)


def test_stage2_shared_query_policy_tokens_must_match_latent_tokens():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["model"]["latent_dit_policy"]["policy_tokens"] = 5
    try:
        validate_experiment_config(cfg)
    except ValueError as exc:
        assert "policy_tokens" in str(exc)
        assert "num_shared_queries" in str(exc)
    else:
        raise AssertionError("Stage-2 shared-query policy token 数应与 fused latent 数量一致")


def test_v2_stage2_config_rejects_residual_future_target_mode():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["data"] = {"future_wrist_target_mode": "residual_to_actor"}
    try:
        validate_experiment_config(cfg)
    except ValueError as exc:
        assert "future_wrist_target_mode" in str(exc)
        assert "absolute" in str(exc)
    else:
        raise AssertionError("v2 Stage-2 should reject residual future target mode")


def test_v2_stage2_config_rejects_relative_action_normalizer():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["data"] = {
        "future_wrist_target_mode": "absolute",
        "action_normalizer": {"representation": "relative_to_anchor"},
    }
    try:
        validate_experiment_config(cfg)
    except ValueError as exc:
        assert "action_normalizer.representation" in str(exc)
        assert "absolute_d324" in str(exc)
    else:
        raise AssertionError("v2 Stage-2 should reject relative action normalizer config")


def test_v2_stage2_dit_proprio_conditioning_config_modes():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    validate_experiment_config(cfg)
    model = DexterousMappingV2Runner(cfg)
    proprio = torch.randn(2, 3, 324)
    assert model.dit_proprio_conditioning == "current"
    assert torch.allclose(model._dit_proprio(proprio), proprio[:, -1:])

    cfg["model"]["latent_dit_policy"]["proprio_conditioning"] = "history"
    validate_experiment_config(cfg)
    history_model = DexterousMappingV2Runner(cfg)
    assert history_model.dit_proprio_conditioning == "history"
    assert torch.allclose(history_model._dit_proprio(proprio), proprio)
    history_model.latent_dit_policy.eval()
    noisy = torch.randn(2, history_model.policy_tokens, history_model.generation_dim)
    time = torch.full((2,), 0.5)
    intent_cond = torch.randn(2, 4, history_model.latent_dit_policy.hidden_size)
    vision_cond = torch.randn(
        2,
        4,
        history_model.latent_dit_policy.vision_adaptor.in_features,
    )
    output = history_model.latent_dit_policy(noisy, proprio, time, intent_cond, vision_cond)
    changed_proprio = proprio.clone()
    changed_proprio[:, 0] += 5.0
    changed_output = history_model.latent_dit_policy(
        noisy, changed_proprio, time, intent_cond, vision_cond
    )
    assert not torch.allclose(output, changed_output)

    padded_mask = torch.tensor([[False, True, True], [False, True, True]])
    masked_output = history_model.latent_dit_policy(
        noisy,
        proprio,
        time,
        intent_cond,
        vision_cond,
        proprio_mask=padded_mask,
    )
    changed_padding = proprio.clone()
    changed_padding[:, 0] += 1000.0
    changed_masked_output = history_model.latent_dit_policy(
        noisy,
        changed_padding,
        time,
        intent_cond,
        vision_cond,
        proprio_mask=padded_mask,
    )
    assert torch.allclose(masked_output, changed_masked_output, atol=1e-5, rtol=1e-5)

    cfg["model"]["latent_dit_policy"]["proprio_conditioning"] = "null"
    validate_experiment_config(cfg)
    null_model = DexterousMappingV2Runner(cfg)
    assert null_model.dit_proprio_conditioning == "null"
    assert null_model._dit_proprio(proprio) is None
    assert not hasattr(null_model.latent_dit_policy, "proprio_proj")

    cfg["model"]["latent_dit_policy"]["proprio_conditioning"] = "bad_mode"
    try:
        validate_experiment_config(cfg)
    except ValueError as exc:
        assert "proprio_conditioning" in str(exc)
    else:
        raise AssertionError("invalid DiT proprio conditioning mode should be rejected")


def test_v2_stage2_null_dit_proprio_reaches_policy():
    class CapturePolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proprios = []

        def forward(self, noisy_action, proprio, t, intent_cond, vision_cond):
            self.proprios.append(None if proprio is None else proprio.detach().clone())
            return torch.zeros_like(noisy_action)

    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["model"]["latent_dit_policy"]["proprio_conditioning"] = "null"
    model = DexterousMappingV2Runner(cfg)
    capture_policy = CapturePolicy()
    model.latent_dit_policy = capture_policy

    bsz = 2
    intent = IntentDemoBatch(
        visual_features=None,
        action=None,
        fused_tokens=torch.randn(bsz, 4, 32),
    )
    actor = ActorContextBatch(
        visual_features=None,
        proprio=torch.randn(bsz, 3, 324),
        current_t=torch.full((bsz,), 2, dtype=torch.long),
        visual_start_t=torch.zeros(bsz, dtype=torch.long),
        visual_end_t=torch.full((bsz,), 2, dtype=torch.long),
        proprio_t=torch.full((bsz,), 2, dtype=torch.long),
        robot_id=["human", "human"],
        fused_tokens=torch.randn(bsz, 4, 32),
    )
    _ = model.predict_action(intent, actor, num_steps=1)

    assert capture_policy.proprios
    assert all(item is None for item in capture_policy.proprios)


def test_v2_stage2_direct_mode_respects_proprio_config():
    cfg = configure_direct_route_for_validation(
        tiny_v2_shared_query_config("stage2_latent_policy")
    )
    cfg["model"]["latent_dit_policy"]["proprio_conditioning"] = "null"
    validate_experiment_config(cfg)
    model = DexterousMappingV2Runner(cfg)

    assert model.actor_conditioning_mode == "direct_proprio_current_image"
    assert model.dit_proprio_conditioning == "null"
    assert not hasattr(model.latent_dit_policy, "proprio_proj")
    model.setup_stage2_training(freeze_stage1=True)
    model.train()
    assert all(not param.requires_grad for param in model.actor_condition_encoder.parameters())
    assert all(not param.requires_grad for param in model.actor_qformer.parameters())
    assert not model.actor_condition_encoder.training
    assert not model.actor_qformer.training

    cfg["experiment"]["actor_conditioning_mode"] = "unknown"
    try:
        validate_experiment_config(cfg)
    except ValueError as exc:
        assert "actor_conditioning_mode" in str(exc)
    else:
        raise AssertionError("invalid actor conditioning mode should be rejected")


def test_v2_stage2_direct_mode_allows_visual_cache_but_rejects_source_conflicts():
    cfg = configure_direct_route_for_validation(
        tiny_v2_shared_query_config("stage2_latent_policy")
    )

    cfg["model"]["intent_encoder"]["visual_encoder"]["feature_source"] = "precomputed"
    try:
        validate_experiment_config(cfg)
    except ValueError as exc:
        assert "visual_feature_cache.enabled=true" in str(exc)
    else:
        raise AssertionError("precomputed visual source should require its cache")

    cfg["data"]["visual_feature_cache"]["enabled"] = True
    validate_experiment_config(cfg)

    cfg["model"]["intent_encoder"]["visual_encoder"]["feature_source"] = "raw_video"
    try:
        validate_experiment_config(cfg)
    except ValueError as exc:
        assert "choose one visual source" in str(exc)
    else:
        raise AssertionError("raw visual source should not silently consume a feature cache")

    cfg["model"]["intent_encoder"]["visual_encoder"]["feature_source"] = "precomputed"
    cfg["data"]["stage1_latent_cache"].update(enabled=True, use_windows=True)
    try:
        validate_experiment_config(cfg)
    except ValueError as exc:
        assert "stage1_latent_cache.use_windows" in str(exc)
    else:
        raise AssertionError("direct visual route should reject a cache without visual history")

    cfg["data"]["stage1_latent_cache"]["use_windows"] = False
    validate_experiment_config(cfg)


def test_v2_stage2_direct_mode_uses_all_configured_visual_history():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["experiment"]["actor_conditioning_mode"] = "direct_proprio_current_image"
    cfg["data"] = {"camera_names": ["front", "wrist"]}
    model = DexterousMappingV2Runner(cfg).eval()

    bsz = 2
    visual = torch.randn(bsz, 2, 3, 2, 16)
    vision_mask = torch.tensor([[True, True, False], [True, False, False]])
    camera_mask = torch.tensor([[True, False], [True, True]])
    actor_kwargs = {
        "proprio": torch.randn(bsz, 3, 324),
        "valid_mask": torch.ones(bsz, 3, 324),
        "vision_attention_mask": vision_mask,
        "camera_valid_mask": camera_mask,
        "current_t": torch.full((bsz,), 2, dtype=torch.long),
        "visual_start_t": torch.zeros(bsz, dtype=torch.long),
        "visual_end_t": torch.full((bsz,), 2, dtype=torch.long),
        "proprio_t": torch.full((bsz,), 2, dtype=torch.long),
        "robot_id": ["human", "human"],
    }
    actor = ActorContextBatch(visual_features=visual, **actor_kwargs)
    tokens, token_mask = model.encode_actor_condition_with_mask(actor)

    # Two cameras x three configured timesteps x two patches.
    assert tokens.shape == (bsz, 12, 32)
    expected_mask = torch.tensor(
        [
            [True, True, True, True, False, False, False, False, False, False, False, False],
            [True, True, False, False, False, False, True, True, False, False, False, False],
        ]
    )
    assert torch.equal(token_mask, expected_mask)

    changed_history = visual.clone()
    changed_history[0, 0, 2] -= 1000.0
    changed_history[0, 1] += 1000.0
    changed_history[1, :, 1:] += 1000.0
    changed_tokens, changed_mask = model.encode_actor_condition_with_mask(
        ActorContextBatch(visual_features=changed_history, **actor_kwargs)
    )
    assert torch.allclose(tokens, changed_tokens)
    assert torch.equal(token_mask, changed_mask)

    changed_valid_history = visual.clone()
    changed_valid_history[0, 0, 0] += 1000.0
    valid_changed_tokens, _ = model.encode_actor_condition_with_mask(
        ActorContextBatch(visual_features=changed_valid_history, **actor_kwargs)
    )
    assert not torch.allclose(tokens, valid_changed_tokens)


def test_v2_stage2_direct_mode_encodes_raw_multiview_rgb_online():
    class DummyVideoEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inputs = []

        def forward(self, video, *, frame_validity=None, camera_validity=None):
            self.inputs.append(
                (
                    video.shape,
                    frame_validity.clone() if frame_validity is not None else None,
                    camera_validity.clone() if camera_validity is not None else None,
                )
            )
            bsz, t_steps = video.shape[:2]
            if video.dim() == 6:
                n_camera = video.shape[2]
                return torch.randn(bsz, n_camera, t_steps, 2, 16, device=video.device)
            return torch.randn(bsz, t_steps, 2, 16, device=video.device)

    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["experiment"]["actor_conditioning_mode"] = "direct_proprio_current_image"
    cfg["model"]["intent_encoder"]["visual_encoder"]["feature_source"] = "raw_video"
    cfg["data"] = {"camera_names": ["front", "wrist"]}
    model = DexterousMappingV2Runner(cfg).eval()
    dummy_encoder = DummyVideoEncoder()
    model.vjepa_video_encoder = dummy_encoder

    bsz = 2
    frame_mask = torch.tensor([[True, True], [False, True]])
    camera_mask = torch.tensor([[True, False], [True, True]])
    actor = ActorContextBatch(
        visual_features=torch.randn(bsz, 2, 2, 3, 8, 8),
        proprio=torch.randn(bsz, 2, 324),
        valid_mask=torch.ones(bsz, 2, 324),
        vision_attention_mask=frame_mask,
        camera_valid_mask=camera_mask,
        current_t=torch.ones(bsz, dtype=torch.long),
        visual_start_t=torch.zeros(bsz, dtype=torch.long),
        visual_end_t=torch.ones(bsz, dtype=torch.long),
        proprio_t=torch.ones(bsz, dtype=torch.long),
        robot_id=["human", "human"],
    )
    tokens, token_mask = model.encode_actor_condition_with_mask(actor)

    assert dummy_encoder.inputs[0][0] == torch.Size([bsz, 2, 2, 3, 8, 8])
    assert torch.equal(dummy_encoder.inputs[0][1], frame_mask)
    assert torch.equal(dummy_encoder.inputs[0][2], camera_mask)
    assert tokens.shape == (bsz, 8, 32)
    assert token_mask.shape == (bsz, 8)

    # Even with cached features configured for training, deployment may submit
    # raw single-camera RGB; its shape routes it through the frozen encoder.
    model.visual_feature_source = "precomputed"
    single_actor = ActorContextBatch(
        visual_features=torch.randn(bsz, 2, 3, 8, 8),
        proprio=actor.proprio,
        valid_mask=actor.valid_mask,
        vision_attention_mask=frame_mask,
        camera_valid_mask=None,
        current_t=actor.current_t,
        visual_start_t=actor.visual_start_t,
        visual_end_t=actor.visual_end_t,
        proprio_t=actor.proprio_t,
        robot_id=actor.robot_id,
    )
    single_tokens, single_mask = model.encode_actor_condition_with_mask(single_actor)
    assert dummy_encoder.inputs[1][0] == torch.Size([bsz, 2, 3, 8, 8])
    assert single_tokens.shape == (bsz, 4, 32)
    assert single_mask.shape == (bsz, 4)


def test_v2_stage2_direct_mode_feeds_proprio_and_image_to_dit():
    class CapturePolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(
            self,
            noisy_action,
            proprio,
            t,
            intent_cond,
            vision_cond,
            intent_mask=None,
            vision_mask=None,
            proprio_mask=None,
        ):
            self.calls.append(
                (
                    proprio.detach().clone(),
                    vision_cond.detach().clone(),
                    vision_mask.detach().clone(),
                    proprio_mask.detach().clone(),
                )
            )
            return torch.zeros_like(noisy_action)

    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["experiment"]["actor_conditioning_mode"] = "direct_proprio_current_image"
    cfg["model"]["latent_dit_policy"]["proprio_conditioning"] = "current"
    model = DexterousMappingV2Runner(cfg).eval()
    capture_policy = CapturePolicy()
    model.latent_dit_policy = capture_policy

    bsz = 2
    proprio = torch.randn(bsz, 3, 324)
    actor = ActorContextBatch(
        visual_features=torch.randn(bsz, 3, 2, 16),
        proprio=proprio,
        valid_mask=torch.ones(bsz, 3, 324),
        vision_attention_mask=torch.ones(bsz, 3, dtype=torch.bool),
        current_t=torch.full((bsz,), 2, dtype=torch.long),
        visual_start_t=torch.zeros(bsz, dtype=torch.long),
        visual_end_t=torch.full((bsz,), 2, dtype=torch.long),
        proprio_t=torch.full((bsz,), 2, dtype=torch.long),
        robot_id=["human", "human"],
    )
    model.predict_action(
        intent=IntentDemoBatch(
            visual_features=None,
            action=None,
            fused_tokens=torch.randn(bsz, 4, 32),
            fused_token_validity=torch.ones(bsz, 4, dtype=torch.bool),
        ),
        actor=actor,
        num_steps=1,
    )

    assert len(capture_policy.calls) == 1
    captured_proprio, captured_image, captured_mask, captured_proprio_mask = capture_policy.calls[0]
    assert torch.allclose(captured_proprio, proprio[:, -1:])
    assert captured_image.shape == (bsz, 6, 32)
    assert torch.equal(captured_mask, torch.ones(bsz, 6, dtype=torch.bool))
    assert torch.equal(captured_proprio_mask, torch.ones(bsz, 1, dtype=torch.bool))


def test_v2_stage1_config_rejects_relative_action_normalizer():
    cfg = tiny_v2_shared_query_config("stage1_pretrain")
    cfg["data"] = {"action_normalizer": {"representation": "relative_to_anchor"}}
    try:
        validate_experiment_config(cfg)
    except ValueError as exc:
        assert "action_normalizer.representation" in str(exc)
        assert "absolute_d324" in str(exc)
    else:
        raise AssertionError("v2 Stage-1 should reject relative action normalizer config")


def test_v2_stage2_time_shift_uses_noise_direction_and_auto_dim():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["model"]["flow_matching"]["time_shift"] = {
        "enabled": True,
        "base_dim": 32,
        "effective_dim": "auto",
        "apply_to": "noise",
    }
    model = DexterousMappingV2Runner(cfg)
    assert model.flow_time_shift_effective_dim == 4 * 32
    assert model.flow_time_shift_alpha == 2.0

    t = torch.tensor([0.2, 0.5, 0.8])
    shifted = model._shift_flow_time(t)
    noise = 1.0 - t
    shifted_noise = 2.0 * noise / (1.0 + noise)
    expected = 1.0 - shifted_noise

    assert torch.allclose(shifted, expected)
    assert torch.all(shifted < t)

    grid = model._flow_sampling_time_grid(2, device=t.device, dtype=t.dtype)
    raw_grid = torch.tensor([0.0, 0.5, 1.0], device=t.device, dtype=t.dtype)
    assert grid.shape == raw_grid.shape
    assert grid[0] > 0.0
    assert grid[1] < raw_grid[1]
    assert grid[-1] < 1.0

    cfg["model"]["flow_matching"]["time_shift"]["enabled"] = False
    no_shift_model = DexterousMappingV2Runner(cfg)
    no_shift_grid = no_shift_model._flow_sampling_time_grid(2, device=t.device, dtype=t.dtype)
    assert torch.allclose(no_shift_grid, raw_grid)


def test_action_tokenizer_human_and_robot_shapes():
    human = UnifiedActionEncoder(
        {"action_space": "human_mano", "action_dim": 324, "dim": 32, "depth": 1, "num_heads": 4, "t_patch": 2},
        default_action_dim=324,
    )
    human_tokens = human(torch.randn(2, 7, 324), valid_mask=torch.ones(2, 7, 2))
    assert human_tokens.shape[0] == 2
    assert human_tokens.shape[-1] == 32

    robot = UnifiedActionEncoder(
        {
            "action_space": "robot",
            "action_dim": 20,
            "dim": 32,
            "depth": 1,
            "num_heads": 4,
            "t_patch": 2,
            "robot_group_size": 8,
        },
        default_action_dim=20,
    )
    robot_tokens = robot(torch.randn(2, 5, 20))
    assert robot_tokens.shape[0] == 2
    assert robot_tokens.shape[-1] == 32


def test_native44_one_step_tokens_preserve_time_and_validity_metadata():
    encoder = UnifiedActionEncoder(
        {
            "action_space": "dexjoco_native44",
            "action_dim": 44,
            "dim": 32,
            "depth": 1,
            "num_heads": 4,
            "t_patch": 1,
            "grouping": "native44_anatomical",
            "native44_part_fusion": {"depth": 2, "num_heads": 4, "dropout": 0.0},
        },
        default_action_dim=44,
    )
    action = torch.randn(2, 30, 44)
    valid = torch.ones_like(action)
    valid[1, -3:] = 0
    batch = encoder.tokenize_with_metadata(action, valid_mask=valid)

    assert batch.tokens.shape == (2, 30, 32)
    assert batch.meta.group_idx.unique().tolist() == [0]
    assert batch.meta.t_start[0].tolist() == list(range(30))
    assert batch.token_validity[0].all()
    assert not batch.token_validity[1, -3:].any()

    _, time_validity, group_validity = encoder._tokenize_native44_parts(action, valid)
    assert group_validity.shape == (2, 30, 10)
    assert group_validity[0].all()
    assert not time_validity[1, -3:].any()


def test_native44_group_order_and_invalid_hand_masking():
    assert [(name, indices) for name, indices, _, _ in NATIVE44_ANATOMICAL_GROUPS] == [
        ("right_tcp", tuple(range(0, 6))),
        ("right_index", tuple(range(6, 10))),
        ("right_middle", tuple(range(10, 14))),
        ("right_ring", tuple(range(14, 18))),
        ("right_thumb", tuple(range(18, 22))),
        ("left_tcp", tuple(range(22, 28))),
        ("left_index", tuple(range(28, 32))),
        ("left_middle", tuple(range(32, 36))),
        ("left_ring", tuple(range(36, 40))),
        ("left_thumb", tuple(range(40, 44))),
    ]
    encoder = UnifiedActionEncoder(
        {
            "action_space": "dexjoco_native44",
            "action_dim": 44,
            "dim": 32,
            "depth": 1,
            "num_heads": 4,
            "t_patch": 1,
            "grouping": "native44_anatomical",
            "native44_part_fusion": {"depth": 2, "num_heads": 4, "dropout": 0.0},
        },
        default_action_dim=44,
    )
    action = torch.randn(1, 2, 44)
    valid = torch.ones_like(action)
    valid[:, 0, :22] = 0
    valid[:, 1, 22:] = 0

    fused, time_validity, group_validity = encoder._tokenize_native44_parts(action, valid)

    assert fused.shape == (1, 2, 32)
    assert time_validity.tolist() == [[True, True]]
    assert group_validity[0, 0].tolist() == [False] * 5 + [True] * 5
    assert group_validity[0, 1].tolist() == [True] * 5 + [False] * 5


def test_v2_stage1_forward_smoke_and_masked_loss():
    model = DexterousMappingV2Runner(tiny_v2_config("stage1_pretrain"))
    batch = make_v2_batch()
    batch["valid_mask"][:, :, 162:] = 0
    out = model.compute_loss_stage1(**batch, loss_weights=tiny_v2_config()["training"]["loss_weights"])
    assert {"loss", "action_rec_loss", "visual_pred_loss", "smooth_loss", "fused_token_norm"} <= set(out)
    out["loss"].backward()

    pred = torch.ones(1, 1, 4)
    target = torch.zeros(1, 1, 4)
    mask = torch.tensor([[[1.0, 1.0, 0.0, 0.0]]])
    assert torch.isclose(masked_mse(pred, target, mask), torch.tensor(1.0))

    # A singleton feature mask must be normalized after broadcasting, not inflate
    # the loss by the latent width (the original RTC regression was 512x).
    singleton_mask = torch.ones(1, 1, 1)
    assert torch.isclose(masked_mse(pred, target, singleton_mask), torch.tensor(1.0))


def test_rtc_prefix_plan_uses_full_latent_patches_and_exact_action_delay():
    token_time_ids = torch.tensor(list(range(3)) * 12)
    full_prefix, token_mask, action_postfix = build_rtc_prefix_plan(
        torch.tensor([0, 3]),
        action_horizon=6,
        t_patch=2,
        token_time_ids=token_time_ids,
    )
    assert full_prefix.tolist() == [0, 2]
    assert token_mask.shape == (2, 36, 1)
    assert token_mask[0].sum().item() == 0
    assert token_mask[1].sum().item() == 12
    assert action_postfix[0, :, 0].tolist() == [True] * 6
    assert action_postfix[1, :, 0].tolist() == [False, False, False, True, True, True]

    action = torch.arange(2 * 6, dtype=torch.float32).view(2, 6, 1)
    padded, _ = pad_rtc_known_prefix(action, torch.tensor([1, 3]))
    assert padded[0, :, 0].tolist() == [0.0] * 6
    assert padded[1, :, 0].tolist() == [6.0, 7.0, 8.0, 8.0, 8.0, 8.0]


def test_stage1_decoder_latent_noising_only_feeds_decoder():
    class CaptureActionDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.last_input = None

        def forward(self, encoder_tokens, *, horizon=None, **_kwargs):
            self.last_input = encoder_tokens.detach().clone()
            return encoder_tokens.new_zeros(encoder_tokens.shape[0], int(horizon), 324)

    cfg = tiny_v2_shared_query_config("stage1_pretrain")
    cfg["training"]["stage1"] = {
        "decoder_latent_noise": {
            "enabled": True,
            "std": 1.0,
            "mode": "fixed",
            "detach_scale": True,
        }
    }
    model = DexterousMappingV2Runner(cfg)
    model.use_visual_prediction = False
    capture_decoder = CaptureActionDecoder()
    model.action_decoder = capture_decoder
    clean = torch.ones(2, 4, 32)
    validity = torch.ones(2, 4, dtype=torch.bool)

    def fake_encode(*_args, **_kwargs):
        return {
            "visual_features": torch.zeros(2, 1, 1, 16),
            "visual_tokens": torch.zeros(2, 1, 32),
            "visual_mask": torch.zeros(2, 1, dtype=torch.bool),
            "visual_context_indices": torch.zeros(2, 1, dtype=torch.long),
            "visual_target_indices": torch.zeros(2, 0, dtype=torch.long),
            "visual_context_validity": torch.ones(2, 1, dtype=torch.bool),
            "visual_target_validity": torch.zeros(2, 0, dtype=torch.bool),
            "action_token_validity": validity,
            "action_target_validity": None,
            "action_target_meta": None,
            "fused_tokens": clean,
            "fused_token_validity": validity,
        }

    model.encode_visual_action = fake_encode
    batch = make_v2_batch(batch_size=2)
    out = model.compute_loss_stage1(**batch, loss_weights=cfg["training"]["loss_weights"])

    assert capture_decoder.last_input is not None
    assert not torch.allclose(capture_decoder.last_input, clean)
    assert torch.allclose(clean, torch.ones_like(clean))
    assert out["decoder_latent_noise_std"] > 0
    assert out["decoder_latent_noise_ratio"] > 0


def test_stage1_decoder_latent_noising_disabled_in_eval_and_scales_modes():
    cfg = tiny_v2_shared_query_config("stage1_pretrain")
    cfg["training"]["stage1"] = {
        "decoder_latent_noise": {
            "enabled": True,
            "std": 0.5,
            "mode": "relative_norm",
            "detach_scale": True,
        }
    }
    model = DexterousMappingV2Runner(cfg)
    fused = torch.ones(2, 4, 32)
    validity = torch.ones(2, 4, dtype=torch.bool)

    model.eval()
    eval_noisy, eval_stats = model._stage1_decoder_latent_input(fused, validity=validity)
    assert torch.allclose(eval_noisy, fused)
    assert torch.isclose(eval_stats["decoder_latent_noise_std"], torch.tensor(0.0))

    model.train()
    torch.manual_seed(0)
    rel_noisy, rel_stats = model._stage1_decoder_latent_input(fused, validity=validity)
    assert not torch.allclose(rel_noisy, fused)
    assert torch.isclose(rel_stats["decoder_latent_noise_std"], torch.tensor(0.5), atol=1e-6)

    model.stage1_decoder_latent_noise_mode = "fixed"
    model.stage1_decoder_latent_noise_std = 0.25
    torch.manual_seed(0)
    fixed_noisy, fixed_stats = model._stage1_decoder_latent_input(fused, validity=validity)
    assert not torch.allclose(fixed_noisy, fused)
    assert torch.isclose(fixed_stats["decoder_latent_noise_std"], torch.tensor(0.25), atol=1e-6)

    model.stage1_decoder_latent_noise_enabled = False
    disabled_noisy, disabled_stats = model._stage1_decoder_latent_input(fused, validity=validity)
    assert torch.allclose(disabled_noisy, fused)
    assert torch.isclose(disabled_stats["decoder_latent_noise_std"], torch.tensor(0.0))


def test_stage2_decoded_wrist_losses_use_wrist_slices_and_masks():
    pred = torch.zeros(1, 2, 324)
    target = torch.zeros_like(pred)
    pred[..., 96:99] = 2.0
    pred[..., 258:261] = 2.0
    pred[..., 90:96] = 3.0
    pred[..., 252:258] = 3.0
    valid_mask = torch.ones_like(pred)

    losses = _stage2_decoded_wrist_losses(pred, target, valid_mask, require_wrist=True)

    assert torch.isclose(losses["wrist_pos_loss"], torch.tensor(4.0))
    assert torch.isclose(losses["wrist_z_loss"], torch.tensor(4.0))
    assert torch.isclose(losses["wrist_rot_loss"], torch.tensor(9.0))
    assert torch.isclose(losses["wrist_smooth_loss"], torch.tensor(0.0))

    valid_mask[..., 90:99] = 0
    valid_mask[..., 252:261] = 0
    masked_losses = _stage2_decoded_wrist_losses(pred, target, valid_mask, require_wrist=True)
    assert torch.isclose(masked_losses["wrist_pos_loss"], torch.tensor(0.0))
    assert torch.isclose(masked_losses["wrist_z_loss"], torch.tensor(0.0))
    assert torch.isclose(masked_losses["wrist_rot_loss"], torch.tensor(0.0))


def test_v2_stage1_multicamera_precomputed_features_and_decoder_context():
    cfg = tiny_v2_config("stage1_pretrain")
    cfg["data"] = {"camera_names": ["first_person", "wrist_left"]}
    cfg["model"]["intent_encoder"]["visual_encoder"]["camera_names"] = ["first_person", "wrist_left"]
    cfg["model"]["intent_encoder"]["visual_encoder"]["visual_target_max_tokens"] = 4
    model = DexterousMappingV2Runner(cfg)
    batch = make_v2_batch(batch_size=2)
    batch["visual_features"] = torch.randn(2, 2, 3, 2, 16)
    batch["vision_attention_mask"] = torch.tensor(
        [
            [True, True, True],
            [True, True, False],
        ]
    )
    batch["camera_valid_mask"] = torch.tensor(
        [
            [True, False],
            [True, True],
        ]
    )

    enc = model.encode_visual_action(
        batch["visual_features"],
        batch["action"],
        valid_mask=batch["valid_mask"],
        vision_attention_mask=batch["vision_attention_mask"],
        camera_valid_mask=batch["camera_valid_mask"],
        apply_visual_mask=True,
    )
    assert enc["visual_tokens"].shape[0] == 2
    assert enc["visual_target_indices"].shape[1] <= 4
    out = model.compute_loss_stage1(**batch, loss_weights=cfg["training"]["loss_weights"])
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


def test_action_valid_mask_zeroes_invalid_dof_gradients():
    model = UnifiedActionEncoder(
        {"action_space": "human_mano", "action_dim": 324, "dim": 32, "depth": 1, "num_heads": 4, "t_patch": 2},
        default_action_dim=324,
    )
    action = torch.randn(1, 4, 324, requires_grad=True)
    valid_mask = torch.ones(1, 4, 324)
    valid_mask[..., 162:] = 0

    encoded = model(action, valid_mask=valid_mask)
    loss = encoded.pow(2).sum()
    loss.backward()

    assert torch.allclose(action.grad[..., 162:], torch.zeros_like(action.grad[..., 162:]), atol=1e-8)
    assert action.grad[..., :162].abs().sum() > 0


def test_vjepa_mask_generator_context_target_shapes():
    masker = VJEPAMaskGenerator(patch_mask_ratio=0.5, temporal_mask_ratio=0.0)
    visual = torch.randn(2, 3, 2, 16)
    out = masker(visual)
    assert out["context_features"].shape == (2, 3, 16)
    assert out["target_indices"].shape == (2, 3)
    assert out["target_mask"].shape == (2, 6)
    assert not (out["context_mask"] & out["target_mask"]).any()


def test_vjepa_mask_generator_validity_uses_spatiotemporal_ratio():
    visual = torch.randn(2, 4, 5, 16)
    validity = torch.ones(2, 20, dtype=torch.bool)
    validity[1, :4] = False
    masker = VJEPAMaskGenerator(patch_mask_ratio=0.5, temporal_mask_ratio=0.5)

    out = masker(visual, token_validity=validity)

    # min_valid=16 and combined mask ratio=1-(1-.5)*(1-.5)=.75.
    assert out["target_indices"].shape == (2, 12)
    assert torch.gather(validity, 1, out["target_indices"]).all()


def test_visual_token_pooler_pools_4d_and_5d_patch_grids():
    pooler = VisualTokenPooler({"enabled": True, "spatial_grid": 12, "mode": "adaptive_avg", "temporal_stride": 1})
    visual_4d = torch.randn(2, 3, 576, 16)
    visual_5d = torch.randn(2, 4, 3, 576, 16)

    pooled_4d = pooler(visual_4d)
    pooled_5d = pooler(visual_5d)

    assert pooled_4d.shape == (2, 3, 144, 16)
    assert pooled_5d.shape == (2, 4, 3, 144, 16)


def test_v2_visual_pooling_runs_before_mask_and_keeps_indices_in_bounds():
    cfg = tiny_v2_config("stage1_pretrain")
    cfg["model"]["intent_encoder"]["visual_encoder"]["visual_token_pooling"] = {
        "enabled": True,
        "spatial_grid": 2,
        "mode": "adaptive_avg",
        "temporal_stride": 1,
    }
    cfg["model"]["intent_encoder"]["visual_encoder"]["visual_target_max_tokens"] = 3
    cfg["model"]["visual_feature_decoder"]["max_patch_tokens"] = 4
    model = DexterousMappingV2Runner(cfg)
    batch = make_v2_batch(batch_size=2)
    batch["visual_features"] = torch.randn(2, 3, 16, 16)

    enc = model.encode_visual_action(
        batch["visual_features"],
        batch["action"],
        valid_mask=batch["valid_mask"],
        apply_visual_mask=True,
    )

    assert tuple(enc["visual_features"].shape) == (2, 3, 4, 16)
    assert enc["visual_target_indices"].shape[1] <= 3
    assert int(enc["visual_context_indices"].max().item()) < 3 * 4


def test_vjepa_sliding_chunk_average_preserves_temporal_length():
    encoder = FrozenVJEPA2VideoEncoder.__new__(FrozenVJEPA2VideoEncoder)
    encoder.tubelet_size = 2
    calls = {"count": 0}

    def fake_encode(x):
        offset = calls["count"] * 10.0
        calls["count"] += 1
        bsz, frames = x.shape[:2]
        tokens = x.reshape(bsz, frames // 2, 2, -1).mean(dim=2)
        return tokens.unsqueeze(-1) + offset

    encoder._encode_preprocessed = fake_encode
    x = torch.arange(10, dtype=torch.float32).view(1, 10, 1, 1, 1)

    out = encoder._encode_preprocessed_in_chunks(x, chunk_frames=4, stride_frames=2)

    expected = torch.tensor([0.5, 7.5, 19.5, 31.5, 38.5]).view(1, 5, 1, 1)
    assert out.shape == (1, 5, 1, 1)
    assert torch.allclose(out, expected)


def test_vjepa_last_k_layer_sum_keeps_dense_token_shape():
    class FakeBlock(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = float(value)

        def forward(self, x):
            return x + self.value, None

    class FakeEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = 3
            self.blocks = torch.nn.ModuleList([FakeBlock(1), FakeBlock(2), FakeBlock(3), FakeBlock(4)])
            self.hierarchical_layers = [0, 1, 2, 3]
            self.norms_block = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])

        def forward(self, x):
            tokens = x.new_zeros(x.shape[0], 8, 3)
            for block in self.blocks:
                tokens, _ = block(tokens)
            return tokens

    encoder = FrozenVJEPA2VideoEncoder.__new__(FrozenVJEPA2VideoEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.encoder = FakeEncoder()
    encoder.image_size = 2
    encoder.patch_size = 1
    encoder.tubelet_size = 2
    encoder.freeze_backbone = True
    encoder.layer_aggregation_enabled = True
    encoder.layer_aggregation_last_k = 2
    encoder.layer_aggregation_mode = "sum"
    encoder.layer_aggregation_normalize_each_layer = False
    encoder.layer_aggregation_scale = "mean"

    x = torch.zeros(1, 4, 3, 2, 2)
    out = encoder._encode_preprocessed(x)

    assert out.shape == (1, 2, 4, 3)
    assert torch.allclose(out, torch.full_like(out, 8.0))


def test_shared_query_fusion_respects_context_padding_shape():
    fusion = SharedQueryFusion(dim=32, num_shared_queries=4, depth=1, num_heads=4)
    context = torch.randn(2, 7, 32)
    validity = torch.tensor(
        [
            [True, True, True, False, False, False, False],
            [True, True, True, True, True, True, True],
        ]
    )
    out = fusion(context, context_validity=validity)
    assert out.shape == (2, 4, 32)
    assert torch.isfinite(out).all()
    assert torch.allclose(out.mean(dim=-1), torch.zeros(2, 4), atol=1e-5)
    assert torch.allclose(out.var(dim=-1, unbiased=False), torch.ones(2, 4), atol=5e-4)


def test_source_balanced_fusion_respects_padding_and_balanced_gates():
    fusion = SourceBalancedSharedQueryFusion(dim=32, num_shared_queries=4, depth=2, num_heads=4)
    visual = torch.randn(2, 5, 32)
    action = torch.randn(2, 3, 32)
    visual_validity = torch.tensor(
        [
            [True, True, False, False, False],
            [True, True, True, True, True],
        ]
    )
    action_validity = torch.tensor(
        [
            [True, False, False],
            [True, True, True],
        ]
    )
    out = fusion(
        visual,
        action,
        visual_validity=visual_validity,
        action_validity=action_validity,
    )
    gate_probs = fusion.source_gate_probs()
    assert out.shape == (2, 4, 32)
    assert torch.isfinite(out).all()
    assert torch.allclose(gate_probs, torch.full_like(gate_probs, 0.5))
    assert torch.allclose(out.mean(dim=-1), torch.zeros(2, 4), atol=1e-5)
    assert torch.allclose(out.var(dim=-1, unbiased=False), torch.ones(2, 4), atol=5e-4)


def test_condition_qformer_shapes_and_padding():
    qformer = ConditionQFormer(dim=32, num_queries=256, depth=1, num_heads=4)
    context = torch.randn(2, 7, 32)
    validity = torch.tensor(
        [
            [True, True, True, False, False, False, False],
            [False, False, False, False, False, False, False],
        ]
    )
    out = qformer(context, context_validity=validity)
    assert out.shape == (2, 256, 32)
    assert torch.isfinite(out).all()


def test_condition_mlp_preserves_tokens_and_zeros_padding():
    projector = ConditionMLP(dim=32, hidden_dim=48, dropout=0.0)
    context = torch.randn(2, 7, 32)
    validity = torch.tensor(
        [
            [True, True, True, False, False, False, False],
            [True, True, True, True, True, True, True],
        ]
    )

    out = projector(context, context_validity=validity)

    assert out.shape == context.shape
    assert torch.count_nonzero(out[0, 3:]) == 0
    assert torch.isfinite(out).all()


def test_llava_mlp_condition_adapters_preserve_masks_and_append_robot_token():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["model"]["condition_adapters"].update(
        {
            "intent_adapter": {
                "enabled": True,
                "type": "mlp2x_gelu",
                "hidden_dim": 32,
                "dropout": 0.0,
            },
            "actor_adapter": {
                "enabled": True,
                "type": "mlp2x_gelu",
                "hidden_dim": 32,
                "dropout": 0.0,
                "append_robot_token": True,
            },
        }
    )
    model = DexterousMappingV2Runner(cfg)
    validity = torch.tensor(
        [
            [True, True, False, False, False],
            [True, True, True, True, True],
        ]
    )
    intent = IntentDemoBatch(
        visual_features=None,
        action=None,
        fused_tokens=torch.randn(2, 5, 32),
        fused_token_validity=validity,
    )
    actor = ActorContextBatch(
        visual_features=None,
        proprio=torch.randn(2, 2, 324),
        current_t=torch.ones(2, dtype=torch.long),
        visual_start_t=torch.zeros(2, dtype=torch.long),
        visual_end_t=torch.ones(2, dtype=torch.long),
        proprio_t=torch.ones(2, dtype=torch.long),
        robot_id=["xhand", "xhand"],
        fused_tokens=torch.randn(2, 5, 32),
        fused_token_validity=validity,
    )

    intent_tokens, intent_mask = model.encode_intent_condition_with_mask(intent)
    actor_tokens, actor_mask = model.encode_actor_condition_with_mask(actor)

    assert isinstance(model.intent_qformer, ConditionMLP)
    assert isinstance(model.actor_qformer, ConditionMLP)
    assert intent_tokens.shape == (2, 5, 32)
    assert torch.equal(intent_mask, validity)
    assert actor_tokens.shape == (2, 6, 32)
    assert torch.equal(
        actor_mask,
        torch.cat([validity, torch.ones(2, 1, dtype=torch.bool)], dim=1),
    )
    policy_out = model._forward_latent_dit(
        torch.randn(2, model.policy_tokens, model.generation_dim),
        torch.randn(2, 1, 324),
        torch.rand(2),
        intent_tokens,
        actor_tokens,
        actor_mask,
        torch.ones(2, 1, dtype=torch.bool),
        intent_mask,
    )
    assert policy_out.shape == (2, model.policy_tokens, model.generation_dim)


def test_stage2_pair_generation_supports_hh_hr_rr():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.actor_stride = 0
    dataset.pred_horizon = 6
    dataset.allow_self_combination = False
    dataset.pair_mode = "source_ratio"
    dataset.stage2_sampling_ratio = {"H_H": 1.0, "H_R": 1.0, "R_R": 1.0}
    dataset.episodes = [
        {"source_type": "human", "num_frames": 20},
        {"source_type": "human", "num_frames": 20},
        {"source_type": "robot", "num_frames": 20},
        {"source_type": "robot", "num_frames": 20},
    ]
    dataset.task_to_episodes = {"task_a": [0, 1, 2, 3]}

    combinations = dataset._generate_cross_combinations(shuffle=False)
    pair_types = {item["pair_type"] for item in combinations}

    assert {"H_H", "H_R", "R_R"} <= pair_types
    assert all(item["task_id"] == "task_a" for item in combinations)


def test_stage2_pair_generation_same_dataset_task_ignores_source_ratios():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.actor_stride = 0
    dataset.pred_horizon = 6
    dataset.allow_self_combination = False
    dataset.pair_mode = "same_dataset_task"
    dataset.stage2_sampling_ratio = {"H_H": 0.0, "H_R": 0.0, "R_R": 0.0}
    dataset.episodes = [
        {"source_type": "human", "num_frames": 20},
        {"source_type": "robot", "num_frames": 20},
        {"source_type": "mixed", "num_frames": 20},
        {"source_type": "human", "num_frames": 20},
        {"source_type": "robot", "num_frames": 20},
    ]
    dataset.task_to_episodes = {
        "dataset_a/task_a": [0, 1, 2],
        "dataset_b/task_a": [3, 4],
    }

    combinations = dataset._generate_cross_combinations(shuffle=False)

    assert len(combinations) == 8
    assert {item["pair_type"] for item in combinations} == {"same_dataset_task"}
    assert all(item["intent_ep_idx"] != item["actor_ep_idx"] for item in combinations)
    assert all(
        item["intent_ep_idx"] in dataset.task_to_episodes[item["task_id"]]
        and item["actor_ep_idx"] in dataset.task_to_episodes[item["task_id"]]
        for item in combinations
    )


def test_stage2_pair_generation_fixed_intent_is_deterministic():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.actor_stride = 0
    dataset.pred_horizon = 6
    dataset.allow_self_combination = False
    dataset.compact_combinations = False
    dataset.split = "train"
    dataset.pair_mode = dataset._normalize_pair_mode("actor_window_fixed_intent")
    dataset.episodes = [
        {"source_type": "human", "num_frames": 20},
        {"source_type": "human", "num_frames": 20},
        {"source_type": "human", "num_frames": 20},
    ]
    dataset.task_to_episodes = {"task_a": [0, 1, 2]}

    combinations = dataset._generate_cross_combinations(shuffle=False)
    first_pass = [combinations[i] for i in range(len(combinations))]
    second_pass = [combinations[i] for i in range(len(combinations))]

    assert first_pass == second_pass
    assert {item["pair_type"] for item in first_pass} == {"actor_window_fixed_intent"}
    assert {item["intent_ep_idx"] for item in first_pass} == {0}
    assert all(item["intent_ep_idx"] != item["actor_ep_idx"] for item in first_pass)


def test_stage2_dataset_rejects_residual_future_target_mode():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.action_normalizer_representation = "absolute_d324"
    dataset.future_wrist_target_mode = "residual_to_actor"

    try:
        dataset._validate_future_wrist_target_mode()
    except ValueError as exc:
        assert "absolute" in str(exc)
    else:
        raise AssertionError("residual future target mode should be rejected on the absolute path")

    dataset.future_wrist_target_mode = "absolute"
    dataset._validate_future_wrist_target_mode()


def test_stage2_cached_vjepa_visual_window_uses_sample_index_mapping():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.sparse_sample_rate = 8
    vision = torch.arange(4, dtype=torch.float32).view(1, 4, 1, 1)
    data = {
        "visual_feature_kind": "vjepa_precomputed",
        "sampled_action_indices": torch.arange(64),
        "sampled_video_indices": torch.tensor([0, 8, 16, 24, 32, 40, 48, 56]),
        "vjepa_cache_metadata": {"visual_encoder": {"tubelet_size": 2}},
    }
    vision_mask = torch.tensor([True, True, False, True])

    selected, valid = dataset._select_vision_window(
        vision,
        frame_indices=[0, 8, 30, 56],
        frame_validity=[True, True, True, True],
        data=data,
        vision_attention_mask=vision_mask,
    )

    assert selected[:, :, 0, 0].tolist() == [[0.0, 0.0, 0.0, 3.0]]
    assert valid.tolist() == [True, True, False, True]


def test_stage2_cached_actor_images_use_adjacent_vjepa_tokens():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.sparse_sample_rate = 8
    dataset.actor_history_frames = 1
    vision = torch.arange(4, dtype=torch.float32).view(1, 4, 1, 1)
    data = {
        "visual_feature_kind": "vjepa_precomputed",
        "sampled_action_indices": torch.arange(64),
        "sampled_video_indices": torch.tensor([0, 8, 16, 24, 32, 40, 48, 56]),
        "vjepa_cache_metadata": {"visual_encoder": {"tubelet_size": 2}},
    }

    selected, valid, cache_indices = dataset._select_cached_actor_visual_window(
        vision,
        current_action_frame=30,
        data=data,
        vision_attention_mask=torch.ones(4, dtype=torch.bool),
    )

    # Action frame 30 aligns to cache token 2. The image pair must be the
    # adjacent cache entries [1, 2], not two action-rate frames that both map
    # to cache token 2.
    assert cache_indices == [1, 2]
    assert selected[:, :, 0, 0].tolist() == [[1.0, 2.0]]
    assert valid.tolist() == [True, True]


def test_stage2_cached_actor_images_left_pad_before_first_cache_token():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.sparse_sample_rate = 8
    dataset.actor_history_frames = 1
    vision = torch.arange(4, dtype=torch.float32).view(1, 4, 1, 1)
    data = {
        "visual_feature_kind": "vjepa_precomputed",
        "sampled_action_indices": torch.arange(8),
        "sampled_video_indices": torch.tensor([0, 4, 8, 12, 16, 20, 24, 28]),
        "vjepa_cache_metadata": {"visual_encoder": {"tubelet_size": 2}},
    }

    selected, valid, cache_indices = dataset._select_cached_actor_visual_window(
        vision,
        current_action_frame=0,
        data=data,
        vision_attention_mask=torch.ones(4, dtype=torch.bool),
    )

    assert cache_indices == [0, 0]
    assert selected[:, :, 0, 0].tolist() == [[0.0, 0.0]]
    assert valid.tolist() == [False, True]


def test_stage2_eight_raw_target_frames_select_four_vjepa_tokens():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.sparse_sample_rate = 5
    dataset.target_visual_frames = 8
    dataset.target_visual_selection = "adjacent_vjepa_raw_frames"
    vision = torch.arange(12, dtype=torch.float32).view(1, 12, 1, 1)
    data = {
        "visual_feature_kind": "vjepa_precomputed",
        "sampled_action_indices": torch.arange(60),
        "sampled_video_indices": torch.arange(0, 60, 5),
        "vjepa_cache_metadata": {"visual_encoder": {"tubelet_size": 2}},
    }

    selected, valid, cache_indices = dataset._select_adjacent_target_visual_tokens(
        vision,
        action_start=20,
        data=data,
        vision_attention_mask=torch.ones(12, dtype=torch.bool),
    )

    assert cache_indices == [2, 3, 4, 5]
    assert selected[:, :, 0, 0].tolist() == [[2.0, 3.0, 4.0, 5.0]]
    assert valid.tolist() == [True, True, True, True]


def test_stage2_multirate_actor_history_starts_after_nine_10hz_steps():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.multirate_sampling_enabled = True
    dataset.actor_history_frames = 9
    dataset.role_temporal_sampling = {
        "actor": {"action_fps": 10.0},
        "target": {"action_fps": 30.0},
    }

    assert dataset._minimum_actor_target_start() == 27

    dataset.pred_horizon = 40
    dataset.episodes = [{"num_frames": 100}]
    assert _window_starts(dataset, 0, stride=2) == list(range(27, 61, 2))


def test_stage2_collator_pads_actor_and_target_vision_masks():
    collator = DataCollatorForStage2()
    base = {
        "intent_action": torch.zeros(5, 324),
        "intent_raw_action_abs": torch.zeros(5, 324),
        "intent_action_rel": torch.zeros(5, 324),
        "intent_anchor_state": torch.zeros(324),
        "intent_valid_mask": torch.ones(5, 324),
        "actor_proprio": torch.zeros(3, 324),
        "actor_valid_mask": torch.ones(3, 324),
        "actor_proprio_raw_abs": torch.zeros(3, 324),
        "actor_proprio_rel": torch.zeros(3, 324),
        "actor_anchor_state": torch.zeros(324),
        "action_gt": torch.zeros(6, 324),
        "action_gt_raw_abs": torch.zeros(6, 324),
        "action_gt_rel": torch.zeros(6, 324),
        "action_gt_valid_mask": torch.ones(6, 324),
        "actor_current_t": 2,
        "actor_visual_start_t": 0,
        "actor_visual_end_t": 2,
        "actor_proprio_t": 2,
        "target_action_start_t": 3,
        "target_action_end_t": 8,
        "target_visual_start_t": 3,
        "target_visual_end_t": 6,
        "task_id": "task_a",
        "raw_task_id": "task_a",
        "pair_type": "H_R",
        "intent_source_type": "human",
        "actor_source_type": "robot",
        "robot_id": "xhand",
    }
    samples = [
        {
            **base,
            "intent_vision_features": torch.zeros(2, 3, 8, 8),
            "intent_vision_attention_mask": torch.tensor([True, True]),
            "intent_camera_valid_mask": torch.tensor([True, False]),
            "actor_vision_features": torch.zeros(3, 3, 8, 8),
            "actor_vision_attention_mask": torch.tensor([False, True, True]),
            "actor_camera_valid_mask": torch.tensor([True, False, True]),
            "target_vision_features": torch.zeros(4, 3, 8, 8),
            "target_vision_attention_mask": torch.tensor([True, True, True, True]),
            "target_camera_valid_mask": torch.tensor([False, True]),
        },
        {
            **base,
            "intent_vision_features": torch.zeros(1, 3, 8, 8),
            "intent_vision_attention_mask": torch.tensor([True]),
            "intent_camera_valid_mask": torch.tensor([True]),
            "actor_vision_features": torch.zeros(3, 3, 8, 8),
            "actor_vision_attention_mask": torch.tensor([True, True, True]),
            "actor_camera_valid_mask": torch.tensor([False, True]),
            "target_vision_features": torch.zeros(2, 3, 8, 8),
            "target_vision_attention_mask": torch.tensor([True, False]),
            "target_camera_valid_mask": torch.tensor([True, False, True]),
        },
    ]

    batch = collator(samples)

    assert batch["intent_vision_attention_mask"].tolist() == [[True, True], [False, True]]
    assert batch["actor_vision_attention_mask"].tolist() == [[False, True, True], [True, True, True]]
    assert batch["target_vision_attention_mask"].tolist() == [[True, True, True, True], [True, False, False, False]]
    assert batch["intent_camera_valid_mask"].tolist() == [[True, False], [True, False]]
    assert batch["actor_camera_valid_mask"].tolist() == [[True, False, True], [False, True, False]]
    assert batch["target_camera_valid_mask"].tolist() == [[False, True, False], [True, False, True]]
    assert batch["robot_id"] == ["xhand", "xhand"]

    moved = _move_stage2_real_batch(batch, torch.device("cpu"))
    assert moved["intent"].camera_valid_mask.tolist() == [[True, False], [True, False]]
    assert moved["actor"].camera_valid_mask.tolist() == [[True, False, True], [False, True, False]]
    assert moved["target"].camera_valid_mask.tolist() == [[False, True, False], [True, False, True]]


def test_stage2_absolute_rollout_metrics_invert_relative_quantile_targets():
    stats = {
        "statistics_version": "relative_quantile_v1",
        "normalization": "quantile",
        "representation": "relative_to_anchor",
        "action_q01": [-1.0] * ACTION_DIM,
        "action_q99": [1.0] * ACTION_DIM,
    }
    anchor = torch.zeros(1, ACTION_DIM)
    anchor[:, 90:96] = torch.tensor(IDENTITY_6D)
    anchor[:, HAND_DIM + 90 : HAND_DIM + 96] = torch.tensor(IDENTITY_6D)
    anchor[:, 96] = 10.0

    target_norm = torch.zeros(1, 2, ACTION_DIM)
    target_norm[:, :, 90:96] = torch.tensor(IDENTITY_6D)
    target_norm[:, :, HAND_DIM + 90 : HAND_DIM + 96] = torch.tensor(IDENTITY_6D)
    target_norm[0, :, 96] = torch.tensor([1.0, 0.5])

    raw_abs = torch.zeros_like(target_norm)
    raw_abs[:, :, 90:96] = torch.tensor(IDENTITY_6D)
    raw_abs[:, :, HAND_DIM + 90 : HAND_DIM + 96] = torch.tensor(IDENTITY_6D)
    raw_abs[0, :, 96] = torch.tensor([11.0, 10.5])
    valid_mask = torch.ones_like(target_norm)
    sampled_norm = target_norm.clone()
    sampled_norm[0, :, 96] += 0.25

    metrics = _v2_stage2_absolute_rollout_metrics(
        sampled_norm,
        target_norm,
        {
            "normalizer_stats": stats,
            "actor_anchor_state": anchor,
            "action_gt_raw_abs": raw_abs,
            "action_gt_valid_mask": valid_mask,
        },
    )

    assert metrics["target_abs_roundtrip_mse"].item() < 1e-10
    assert metrics["target_wrist_pos_abs_roundtrip_mae"].item() < 1e-6
    assert metrics["sample_abs_mse"].item() > 0.0
    assert metrics["sample_wrist_pos_abs_mae"].item() > 0.0


def test_v2_stage2_uses_offline_stage1_latents_without_visual_inputs():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["model"]["flow_matching"]["prediction"] = "x"
    model = DexterousMappingV2Runner(cfg)
    collator = DataCollatorForStage2()
    samples = []
    for _ in range(2):
        samples.append(
            {
                "intent_fused_tokens": torch.randn(4, 32),
                "intent_fused_token_validity": torch.ones(4, dtype=torch.bool),
                "actor_fused_tokens": torch.randn(4, 32),
                "actor_fused_token_validity": torch.ones(4, dtype=torch.bool),
                "target_fused_tokens": torch.randn(4, 32),
                "target_fused_token_validity": torch.ones(4, dtype=torch.bool),
                "actor_proprio": torch.randn(3, 324),
                "actor_valid_mask": torch.ones(3, 324),
                "action_gt": torch.randn(6, 324),
                "action_gt_valid_mask": torch.ones(6, 324),
                "actor_current_t": 2,
                "actor_visual_start_t": 0,
                "actor_visual_end_t": 2,
                "actor_proprio_t": 2,
                "target_action_start_t": 3,
                "target_action_end_t": 8,
                "target_visual_start_t": 3,
                "target_visual_end_t": 8,
                "task_id": "task_a",
                "raw_task_id": "task_a",
                "pair_type": "same_dataset_task",
                "intent_source_type": "human",
                "actor_source_type": "human",
                "robot_id": "human",
            }
        )

    batch = collator(samples)
    moved = _move_stage2_real_batch(batch, torch.device("cpu"))
    assert moved["intent"].visual_features is None
    assert moved["target"].visual_features is None
    out = model.compute_loss_stage2(
        intent=moved["intent"],
        actor=moved["actor"],
        target=moved["target"],
        loss_weights=cfg["training"]["loss_weights"],
    )
    assert {"loss", "flow_loss", "decode_loss"} <= set(out)
    out["loss"].backward()


def test_v2_rae_latent_normalization_round_trips_at_decoder_boundary(tmp_path):
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["model"]["flow_matching"]["prediction"] = "x"
    mean = torch.arange(4 * 32, dtype=torch.float32).view(4, 32) / 100.0
    var = torch.full((4, 32), 4.0)
    statistics_path = tmp_path / "rae_stats.pt"
    torch.save({"format": "dex_v2_rae_latent_stats_v1", "mean": mean, "var": var}, statistics_path)
    cfg["model"]["latent_normalization"] = {
        "enabled": True,
        "statistics_path": str(statistics_path),
        "eps": 1e-5,
    }

    model = DexterousMappingV2Runner(cfg)
    raw = torch.randn(2, 4, 32)
    normalized = model.normalize_generation_latent(raw)
    restored = model.denormalize_generation_latent(normalized)
    assert torch.allclose(restored, raw, atol=1e-5)
    assert torch.allclose(model.latent_normalization_mean, mean)
    assert torch.allclose(model.latent_normalization_var, var)

    bsz = 2
    intent = IntentDemoBatch(
        visual_features=None,
        action=None,
        fused_tokens=torch.randn(bsz, 4, 32),
        fused_token_validity=torch.ones(bsz, 4, dtype=torch.bool),
    )
    actor = ActorContextBatch(
        visual_features=None,
        fused_tokens=torch.randn(bsz, 4, 32),
        fused_token_validity=torch.ones(bsz, 4, dtype=torch.bool),
        proprio=torch.randn(bsz, 3, 324),
        valid_mask=torch.ones(bsz, 3, 324),
        current_t=torch.full((bsz,), 2, dtype=torch.long),
        visual_start_t=torch.zeros(bsz, dtype=torch.long),
        visual_end_t=torch.full((bsz,), 2, dtype=torch.long),
        proprio_t=torch.full((bsz,), 2, dtype=torch.long),
        robot_id=["xhand"] * bsz,
    )
    target = TargetFutureBatch(
        visual_features=None,
        fused_tokens=torch.randn(bsz, 4, 32),
        fused_token_validity=torch.ones(bsz, 4, dtype=torch.bool),
        action=torch.randn(bsz, 6, 324),
        valid_mask=torch.ones(bsz, 6, 324),
        action_start_t=torch.full((bsz,), 3, dtype=torch.long),
        action_end_t=torch.full((bsz,), 8, dtype=torch.long),
        visual_start_t=torch.full((bsz,), 3, dtype=torch.long),
        visual_end_t=torch.full((bsz,), 8, dtype=torch.long),
    )
    loss = model.compute_loss_stage2(
        intent=intent,
        actor=actor,
        target=target,
        loss_weights=cfg["training"]["loss_weights"],
    )["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    sampled = model.predict_action(intent, actor, num_steps=1)
    assert sampled.shape == (bsz, 6, 324)


def test_v2_stage2_task_id_condition_replaces_demo_intent_and_is_trainable():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["experiment"]["intent_conditioning_mode"] = "task_id"
    cfg["model"]["task_id_conditioning"] = {
        "task_ids": ["pick_bucket"],
        "num_tokens": 1,
    }
    cfg["model"]["flow_matching"]["prediction"] = "x"
    validate_experiment_config(cfg)
    model = DexterousMappingV2Runner(cfg)
    model.setup_stage2_training()

    bsz = 2
    intent = IntentDemoBatch(visual_features=None, action=None)
    actor = ActorContextBatch(
        visual_features=None,
        fused_tokens=torch.randn(bsz, 4, 32),
        fused_token_validity=torch.ones(bsz, 4, dtype=torch.bool),
        proprio=torch.randn(bsz, 3, 324),
        valid_mask=torch.ones(bsz, 3, 324),
        current_t=torch.full((bsz,), 2, dtype=torch.long),
        visual_start_t=torch.zeros(bsz, dtype=torch.long),
        visual_end_t=torch.full((bsz,), 2, dtype=torch.long),
        proprio_t=torch.full((bsz,), 2, dtype=torch.long),
        robot_id=["xhand"] * bsz,
    )
    target = TargetFutureBatch(
        visual_features=None,
        fused_tokens=torch.randn(bsz, 4, 32),
        fused_token_validity=torch.ones(bsz, 4, dtype=torch.bool),
        action=torch.randn(bsz, 6, 324),
        valid_mask=torch.ones(bsz, 6, 324),
        action_start_t=torch.full((bsz,), 3, dtype=torch.long),
        action_end_t=torch.full((bsz,), 8, dtype=torch.long),
    )

    out = model.compute_loss_stage2(
        intent=intent,
        actor=actor,
        target=target,
        task_ids=["pick_bucket"] * bsz,
        loss_weights=cfg["training"]["loss_weights"],
    )
    out["loss"].backward()

    assert model.task_id_prompt is not None
    assert model.task_id_prompt.weight.grad is not None
    assert all(not param.requires_grad for param in model.intent_qformer.parameters())
    assert all(param.requires_grad for param in model.task_id_prompt.parameters())
    sampled = model.predict_action(
        intent,
        actor,
        task_ids=["pick_bucket"] * bsz,
        num_steps=1,
    )
    assert sampled.shape == (bsz, 6, 324)

    try:
        model.compute_loss_stage2(
            intent=intent,
            actor=actor,
            target=target,
            task_ids=["unknown_task"] * bsz,
        )
    except ValueError as exc:
        assert "Unknown task ID" in str(exc)
    else:
        raise AssertionError("task-ID intent conditioning must reject unknown task IDs")


def test_stage2_window_latent_cache_tensors_match_current_lengths():
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.actor_history_length = 2
    dataset.pred_horizon = 4
    payload = {
        "actor_proprio": torch.arange(3 * 324, dtype=torch.float32).view(3, 324),
        "actor_valid_mask": torch.ones(3, 324),
        "action_gt": torch.ones(2, 324),
        "action_gt_valid_mask": torch.ones(2, 324),
    }

    normalized = dataset._normalize_window_stage1_latent_payload(payload)

    assert normalized["actor_proprio"].shape == (2, 324)
    assert torch.equal(normalized["actor_proprio"], payload["actor_proprio"][-2:])
    assert normalized["actor_valid_mask"].shape == (2, 324)
    assert normalized["action_gt"].shape == (4, 324)
    assert normalized["action_gt_valid_mask"].shape == (4, 324)
    assert torch.equal(normalized["action_gt"][:2], payload["action_gt"])
    assert torch.count_nonzero(normalized["action_gt"][2:]) == 0
    assert torch.count_nonzero(normalized["action_gt_valid_mask"][2:]) == 0


def test_v2_stage2_allows_cached_intent_with_online_window_encoding():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["model"]["flow_matching"]["prediction"] = "x"
    model = DexterousMappingV2Runner(cfg)
    collator = DataCollatorForStage2()
    samples = []
    for _ in range(2):
        samples.append(
            {
                "intent_fused_tokens": torch.randn(4, 32),
                "intent_fused_token_validity": torch.ones(4, dtype=torch.bool),
                "actor_vision_features": torch.randn(3, 2, 16),
                "actor_vision_attention_mask": torch.ones(3, dtype=torch.bool),
                "actor_proprio": torch.randn(3, 324),
                "actor_valid_mask": torch.ones(3, 324),
                "action_gt": torch.randn(6, 324),
                "action_gt_valid_mask": torch.ones(6, 324),
                "target_vision_features": torch.randn(6, 2, 16),
                "target_vision_attention_mask": torch.ones(6, dtype=torch.bool),
                "actor_current_t": 2,
                "actor_visual_start_t": 0,
                "actor_visual_end_t": 2,
                "actor_proprio_t": 2,
                "target_action_start_t": 3,
                "target_action_end_t": 8,
                "target_visual_start_t": 3,
                "target_visual_end_t": 8,
                "task_id": "task_a",
                "raw_task_id": "task_a",
                "pair_type": "same_dataset_task",
                "intent_source_type": "human",
                "actor_source_type": "human",
                "robot_id": "human",
            }
        )

    batch = collator(samples)
    moved = _move_stage2_real_batch(batch, torch.device("cpu"))
    assert moved["intent"].fused_tokens is not None
    assert moved["intent"].visual_features is None
    assert moved["actor"].fused_tokens is None
    assert moved["target"].fused_tokens is None
    out = model.compute_loss_stage2(
        intent=moved["intent"],
        actor=moved["actor"],
        target=moved["target"],
        loss_weights=cfg["training"]["loss_weights"],
    )
    assert {"loss", "flow_loss", "decode_loss"} <= set(out)
    out["loss"].backward()


def test_v2_source_balanced_stage1_masks_context_tokens_and_loss_keys():
    cfg = tiny_v2_shared_query_config("stage1_pretrain")
    model = DexterousMappingV2Runner(cfg)
    batch = make_v2_batch()
    enc = model.encode_visual_action(
        batch["visual_features"],
        batch["action"],
        valid_mask=batch["valid_mask"],
        apply_visual_mask=True,
        apply_action_mask=True,
    )
    total_visual_tokens = batch["visual_features"].shape[1] * batch["visual_features"].shape[2]
    assert enc["fused_tokens"].shape == (2, 4, 32)
    assert enc["visual_tokens"].shape[1] < total_visual_tokens
    assert enc["visual_target_indices"].shape[1] > 0
    assert enc["action_target_validity"].sum() > 0

    raw_action_batch = model.action_encoder.tokenize_with_metadata(batch["action"], valid_mask=batch["valid_mask"])
    assert enc["action_token_validity"].shape[1] < raw_action_batch.tokens.shape[1]

    out = model.compute_loss_stage1(**batch, loss_weights=cfg["training"]["loss_weights"])
    assert {
        "loss",
        "action_masked_rec_loss",
        "visual_masked_loss",
        "smooth_loss",
        "latent_balance_loss",
        "latent_token_diversity_loss",
        "source_gate_balance_loss",
        "source_gate_visual_mean",
        "source_gate_action_mean",
    } <= set(out)
    assert torch.isclose(out["source_gate_visual_mean"], torch.tensor(0.5), atol=1e-6)
    assert torch.isclose(out["source_gate_action_mean"], torch.tensor(0.5), atol=1e-6)
    out["loss"].backward()


def test_stage1_packed_segment_masks_forward_backward():
    cfg = tiny_v2_shared_query_config("stage1_pretrain")
    cfg["data"] = {"camera_names": ["first_person", "wrist_left"]}
    cfg["model"]["intent_encoder"]["visual_encoder"]["camera_names"] = ["first_person", "wrist_left"]
    cfg["model"]["intent_encoder"]["visual_encoder"]["visual_target_max_tokens"] = 4
    model = DexterousMappingV2Runner(cfg)
    batch = {
        "visual_features": torch.randn(1, 2, 4, 2, 16),
        "action": torch.randn(1, 16, 324),
        "valid_mask": torch.ones(1, 16, 324),
        "vision_attention_mask": torch.ones(1, 4, dtype=torch.bool),
        "camera_valid_mask": torch.tensor([[True, True]]),
        "vision_segment_ids": torch.tensor([[0, 0, 1, 1]]),
        "action_segment_ids": torch.tensor([[0] * 8 + [1] * 8]),
        "vision_local_time_ids": torch.tensor([[0, 1, 0, 1]]),
        "action_local_time_ids": torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7]]),
        "segment_valid_mask": torch.tensor([[True, True]]),
        "segment_camera_valid_mask": torch.tensor([[[True, False], [True, True]]]),
    }

    enc = model.encode_visual_action(
        batch["visual_features"],
        batch["action"],
        valid_mask=batch["valid_mask"],
        vision_attention_mask=batch["vision_attention_mask"],
        camera_valid_mask=batch["camera_valid_mask"],
        vision_segment_ids=batch["vision_segment_ids"],
        action_segment_ids=batch["action_segment_ids"],
        vision_local_time_ids=batch["vision_local_time_ids"],
        action_local_time_ids=batch["action_local_time_ids"],
        segment_valid_mask=batch["segment_valid_mask"],
        segment_camera_valid_mask=batch["segment_camera_valid_mask"],
        apply_visual_mask=True,
        apply_action_mask=True,
    )
    assert enc["fused_tokens"].shape == (1, 8, 32)
    assert enc["fused_segment_ids"].tolist() == [[0, 0, 0, 0, 1, 1, 1, 1]]
    assert not (
        enc["visual_context_segment_ids"][0, enc["visual_context_validity"][0]] < 0
    ).any()

    out = model.compute_loss_stage1(**batch, loss_weights=cfg["training"]["loss_weights"])
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


def test_stage1_packed_segment_compact_fusion_forward_backward():
    cfg = tiny_v2_shared_query_config("stage1_pretrain")
    cfg["data"] = {"camera_names": ["first_person", "wrist_left"]}
    cfg["model"]["intent_encoder"]["fusion"]["packed_attention_mode"] = "compact"
    cfg["model"]["intent_encoder"]["visual_encoder"]["camera_names"] = ["first_person", "wrist_left"]
    cfg["model"]["intent_encoder"]["visual_encoder"]["visual_target_max_tokens"] = 4
    model = DexterousMappingV2Runner(cfg)
    batch = {
        "visual_features": torch.randn(1, 2, 4, 2, 16),
        "action": torch.randn(1, 16, 324),
        "valid_mask": torch.ones(1, 16, 324),
        "vision_attention_mask": torch.ones(1, 4, dtype=torch.bool),
        "camera_valid_mask": torch.tensor([[True, True]]),
        "vision_segment_ids": torch.tensor([[0, 0, 1, 1]]),
        "action_segment_ids": torch.tensor([[0] * 8 + [1] * 8]),
        "vision_local_time_ids": torch.tensor([[0, 1, 0, 1]]),
        "action_local_time_ids": torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7]]),
        "segment_valid_mask": torch.tensor([[True, True]]),
        "segment_camera_valid_mask": torch.tensor([[[True, False], [True, True]]]),
    }

    enc = model.encode_visual_action(
        batch["visual_features"],
        batch["action"],
        valid_mask=batch["valid_mask"],
        vision_attention_mask=batch["vision_attention_mask"],
        camera_valid_mask=batch["camera_valid_mask"],
        vision_segment_ids=batch["vision_segment_ids"],
        action_segment_ids=batch["action_segment_ids"],
        vision_local_time_ids=batch["vision_local_time_ids"],
        action_local_time_ids=batch["action_local_time_ids"],
        segment_valid_mask=batch["segment_valid_mask"],
        segment_camera_valid_mask=batch["segment_camera_valid_mask"],
        apply_visual_mask=True,
        apply_action_mask=True,
    )
    assert enc["fused_tokens"].shape == (1, 8, 32)
    assert enc["fused_segment_ids"].tolist() == [[0, 0, 0, 0, 1, 1, 1, 1]]
    assert enc["fused_token_validity"].all()

    out = model.compute_loss_stage1(**batch, loss_weights=cfg["training"]["loss_weights"])
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


def test_decode_packed_actions_accepts_bfloat16_decoder_output():
    model = DexterousMappingV2Runner(tiny_v2_shared_query_config("stage1_pretrain"))

    class BFloat16Decoder(torch.nn.Module):
        def forward(self, context, *, horizon, context_validity=None, query_validity=None):
            base = context.mean(dim=1, keepdim=True)[..., :3]
            return base.expand(-1, horizon, -1).to(torch.bfloat16)

    model.action_decoder = BFloat16Decoder()
    pred = model._decode_packed_actions(
        torch.randn(1, 4, 32, dtype=torch.float32),
        fused_token_validity=torch.ones(1, 4, dtype=torch.bool),
        fused_segment_ids=torch.tensor([[0, 0, 1, 1]]),
        action_segment_ids=torch.tensor([[0, 0, 1, 1]]),
        action_local_time_ids=torch.tensor([[0, 1, 0, 1]]),
        action_attention_mask=torch.ones(1, 4, dtype=torch.bool),
        segment_valid_mask=torch.tensor([[True, True]]),
        horizon=4,
        action_dim=3,
    )

    assert pred.dtype == torch.bfloat16
    assert pred.shape == (1, 4, 3)


def test_segment_block_mask_and_smooth_loss_do_not_cross_boundaries():
    model = DexterousMappingV2Runner(tiny_v2_shared_query_config("stage1_pretrain"))
    segment_ids = torch.tensor([[0, 0, 1, -1]])
    token_validity = torch.tensor([[1.0, 1.0, 1.0, 0.0]])

    mask = model._segment_block_attention_mask(segment_ids, token_validity)

    assert mask[0, 0, 1]
    assert not mask[0, 0, 2]
    assert not mask[0, 2, 0]
    assert mask[0, 3, 0]
    assert mask[0, 3, 2]

    pred = torch.tensor([[[0.0], [10.0], [12.0]]])
    target = torch.zeros_like(pred)
    valid_mask = torch.ones_like(pred)
    smooth = model._segment_temporal_smooth_loss(
        pred,
        target,
        valid_mask=valid_mask,
        action_segment_ids=torch.tensor([[0, 1, 1]]),
    )
    assert torch.isclose(smooth, torch.tensor(4.0))


def test_visual_feature_decoder_self_attention_output_shape():
    decoder = VisualFeatureDecoder(
        {
            "target_dim": 16,
            "decoder_dim": 32,
            "attention_type": "self_attention",
            "depth": 1,
            "num_heads": 4,
            "max_temporal_tokens": 8,
            "max_patch_tokens": 8,
        },
        latent_dim=32,
        target_dim=16,
    )
    fused_tokens = torch.randn(2, 5, 32)
    target_indices = torch.tensor([[0, 2, 5], [1, 3, 4]])
    out = decoder(fused_tokens, target_indices=target_indices, visual_shape=torch.Size([2, 3, 2, 16]))
    assert out.shape == (2, 3, 16)


def test_visual_feature_decoder_cross_attention_uses_visible_context_tokens():
    decoder = VisualFeatureDecoder(
        {
            "target_dim": 16,
            "decoder_dim": 32,
            "attention_type": "cross_attention",
            "depth": 1,
            "num_heads": 4,
            "dropout": 0.0,
            "max_temporal_tokens": 8,
            "max_patch_tokens": 8,
        },
        latent_dim=32,
        target_dim=16,
    )
    decoder.eval()
    fused_tokens = torch.randn(1, 4, 32)
    target_indices = torch.tensor([[0, 2]])
    visible_a = torch.randn(1, 3, 32)
    visible_b = visible_a.flip(dims=[-1]) * 2.0

    with torch.no_grad():
        out_a = decoder(
            fused_tokens,
            target_indices=target_indices,
            visual_shape=torch.Size([1, 3, 2, 16]),
            visible_context_tokens=visible_a,
        )
        out_b = decoder(
            fused_tokens,
            target_indices=target_indices,
            visual_shape=torch.Size([1, 3, 2, 16]),
            visible_context_tokens=visible_b,
        )
    assert out_a.shape == (1, 2, 16)
    assert not torch.allclose(out_a, out_b)


def test_visual_feature_decoder_cross_attention_output_shape():
    decoder = VisualFeatureDecoder(
        {
            "target_dim": 16,
            "decoder_dim": 32,
            "attention_type": "cross_attention",
            "depth": 1,
            "num_heads": 4,
            "max_temporal_tokens": 8,
            "max_patch_tokens": 8,
        },
        latent_dim=32,
        target_dim=16,
    )
    fused_tokens = torch.randn(2, 5, 32)
    visible_context = torch.randn(2, 7, 32)
    visible_validity = torch.tensor(
        [
            [True, True, True, False, False, False, False],
            [True, True, True, True, True, True, True],
        ]
    )
    target_indices = torch.tensor([[0, 2, 5], [1, 3, 4]])

    out = decoder(
        fused_tokens,
        target_indices=target_indices,
        visual_shape=torch.Size([2, 3, 2, 16]),
        visible_context_tokens=visible_context,
        visible_context_validity=visible_validity,
    )

    assert out.shape == (2, 3, 16)


def test_v2_visual_targets_are_layer_normalized_per_token():
    model = DexterousMappingV2Runner(tiny_v2_config("stage1_pretrain"))
    visual_features = torch.randn(2, 3, 2, 16, requires_grad=True)
    indices = torch.tensor([[0, 3], [1, 5]])

    targets = model._gather_visual_targets(visual_features, indices)

    assert not targets.requires_grad
    assert torch.allclose(targets.mean(dim=-1), torch.zeros(2, 2), atol=1e-5)
    assert torch.allclose(targets.var(dim=-1, unbiased=False), torch.ones(2, 2), atol=5e-4)


def test_v2_stage1_visual_loss_scope_masked_only():
    class ZeroVisualDecoder(torch.nn.Module):
        def forward(self, fused_tokens, target_indices, visual_shape=None, context_validity=None, **kwargs):
            return fused_tokens.new_zeros(fused_tokens.shape[0], target_indices.shape[1], 16)

    class DeterministicMasker(torch.nn.Module):
        def forward(self, visual_features):
            bsz, t_steps, n_patch, feat_dim = visual_features.shape
            flat = visual_features.reshape(bsz, t_steps * n_patch, feat_dim)
            mask = torch.zeros(bsz, t_steps * n_patch, dtype=torch.bool, device=visual_features.device)
            mask[:, 1] = True
            context_indices = torch.tensor([[0, 2, 3, 4, 5]], device=visual_features.device).expand(bsz, -1)
            target_indices = torch.tensor([[1]], device=visual_features.device).expand(bsz, -1)
            return {
                "context_features": torch.gather(
                    flat,
                    1,
                    context_indices.unsqueeze(-1).expand(-1, -1, feat_dim),
                ),
                "context_indices": context_indices,
                "target_indices": target_indices,
                "target_mask": mask,
                "context_mask": ~mask,
            }

    cfg = tiny_v2_config("stage1_pretrain")
    cfg["model"]["intent_encoder"]["visual_encoder"]["visual_loss_scope"] = "masked"
    model = DexterousMappingV2Runner(cfg)
    model.visual_feature_decoder = ZeroVisualDecoder()
    model.visual_masker = DeterministicMasker()

    pattern = torch.tensor([-1.0, 1.0] * 8)
    visual_features = pattern.view(1, 1, 1, 16).expand(1, 2, 3, 16).clone()
    expected = F.layer_norm(pattern, (16,)).abs().mean()
    batch = {
        "visual_features": visual_features,
        "action": torch.randn(1, 4, 324),
        "valid_mask": torch.ones(1, 4, 324),
        "current_proprio": torch.randn(1, 1, 324),
        "robot_id": ["human"],
    }
    out = model.compute_loss_stage1(**batch, loss_weights=cfg["training"]["loss_weights"])
    assert torch.isclose(out["visual_masked_loss"], expected, atol=1e-5)
    assert torch.isclose(out["visual_pred_loss"], expected, atol=1e-5)


def test_v2_stage1_visual_loss_scope_all_uses_all_tokens():
    class ZeroVisualDecoder(torch.nn.Module):
        def forward(self, fused_tokens, target_indices, visual_shape=None, context_validity=None, **kwargs):
            return fused_tokens.new_zeros(fused_tokens.shape[0], target_indices.shape[1], 16)

    cfg = tiny_v2_config("stage1_pretrain")
    cfg["model"]["intent_encoder"]["visual_encoder"]["visual_loss_scope"] = "all"
    model = DexterousMappingV2Runner(cfg)
    model.visual_feature_decoder = ZeroVisualDecoder()
    pattern = torch.tensor([-1.0, 1.0] * 8)
    visual_features = pattern.view(1, 1, 1, 16).expand(1, 2, 3, 16).clone()
    expected = F.layer_norm(pattern, (16,)).abs().mean()
    batch = {
        "visual_features": visual_features,
        "action": torch.randn(1, 4, 324),
        "valid_mask": torch.ones(1, 4, 324),
        "current_proprio": torch.randn(1, 1, 324),
        "robot_id": ["human"],
    }
    out = model.compute_loss_stage1(**batch, loss_weights=cfg["training"]["loss_weights"])
    assert torch.isclose(out["visual_masked_loss"], expected, atol=1e-5)
    assert torch.isclose(out["visual_visible_near_loss"], expected, atol=1e-5)
    assert torch.isclose(out["visual_pred_loss"], expected * 1.1, atol=1e-5)


def test_v2_stage2_decoder_last_layers_only_unfreezes_tail():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["model"]["action_decoder"]["depth"] = 3
    model = DexterousMappingV2Runner(cfg)

    model.setup_stage2_training(
        freeze_stage1=True,
        train_decoder_last_layers=True,
        decoder_train_last_n_layers=1,
    )

    trainable = {
        name
        for name, param in model.action_decoder.named_parameters()
        if param.requires_grad
    }
    assert any(name.startswith("decoder.layers.2.") for name in trainable)
    assert not any(name.startswith("decoder.layers.0.") for name in trainable)
    assert not any(name.startswith("decoder.layers.1.") for name in trainable)
    assert {"norm.weight", "norm.bias", "pred.weight", "pred.bias"} <= trainable
    assert "query_token" not in trainable
    assert "time_embed.weight" not in trainable


def test_v2_stage2_freeze_stage1_keeps_frozen_modules_eval_after_train():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    model = DexterousMappingV2Runner(cfg)

    model.setup_stage2_training(
        freeze_stage1=True,
        train_decoder_last_layers=True,
        decoder_train_last_n_layers=1,
    )
    model.train()

    frozen_stage1_modules = (
        model.vision_projector,
        model.action_encoder,
        model.action_to_model,
        model.visual_action_fusion,
        model.visual_feature_decoder,
        model.visual_camera_embed,
    )
    assert all(not module.training for module in frozen_stage1_modules)
    assert all(
        not param.requires_grad
        for module in frozen_stage1_modules
        for param in module.parameters()
    )
    assert model.latent_dit_policy.training
    assert model.actor_condition_encoder.training
    assert model.intent_qformer.training
    assert model.actor_qformer.training


def test_v2_dinov3_structure_does_not_use_visual_prediction():
    model = DexterousMappingV2Runner(tiny_v2_dinov3_config())
    batch = make_v2_batch()
    out = model.compute_loss_stage1(**batch, loss_weights=tiny_v2_dinov3_config()["training"]["loss_weights"])
    assert torch.isclose(out["visual_pred_loss"], torch.tensor(0.0))


def test_v2_stage2_forward_smoke():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["model"]["flow_matching"]["prediction"] = "x"
    cfg["model"]["latent_dit_policy"].update(enable_repa=True, repa_layer_depth=1)
    cfg["training"]["loss_weights"]["repa"] = 0.5
    cfg["training"]["loss_weights"]["sample_decode"] = 0.5
    model = DexterousMappingV2Runner(cfg)
    assert model.flow_prediction == "x"
    batch = make_v2_batch()
    bsz = 2
    actor = ActorContextBatch(
        visual_features=torch.randn(bsz, 3, 2, 16),
        proprio=torch.randn(bsz, 3, 324),
        valid_mask=torch.ones(bsz, 3, 324),
        vision_attention_mask=torch.ones(bsz, 3, dtype=torch.bool),
        current_t=torch.full((bsz,), 2, dtype=torch.long),
        visual_start_t=torch.zeros(bsz, dtype=torch.long),
        visual_end_t=torch.full((bsz,), 2, dtype=torch.long),
        proprio_t=torch.full((bsz,), 2, dtype=torch.long),
        robot_id=["human", "human"],
    )
    actor_tokens = model.encode_actor_condition(actor)
    assert actor_tokens.shape == (bsz, 4, 32)
    out = model.compute_loss_stage2(
        intent=IntentDemoBatch(
            visual_features=batch["visual_features"],
            action=batch["action"],
            valid_mask=batch["valid_mask"],
        ),
        actor=actor,
        target=TargetFutureBatch(
            visual_features=torch.randn(bsz, 4, 2, 16),
            vision_attention_mask=torch.ones(bsz, 4, dtype=torch.bool),
            action=torch.randn(bsz, 6, 324),
            valid_mask=torch.ones(bsz, 6, 324),
            action_start_t=torch.full((bsz,), 3, dtype=torch.long),
            action_end_t=torch.full((bsz,), 6, dtype=torch.long),
            visual_start_t=torch.full((bsz,), 3, dtype=torch.long),
            visual_end_t=torch.full((bsz,), 6, dtype=torch.long),
        ),
        loss_weights=cfg["training"]["loss_weights"],
    )
    assert {
        "loss",
        "flow_loss",
        "repa_loss",
        "decode_loss",
        "sample_decode_loss",
        "wrist_z_loss",
        "wrist_z_weighted_loss",
    } <= set(out)
    out["loss"].backward()
    assert out["repa_loss"].item() > 0.0
    assert model.latent_dit_policy.repa_head.ffn_final.fc2.weight.grad is not None
    assert any(param.grad is not None for param in model.latent_dit_policy.blocks[0].parameters())

    with torch.no_grad():
        pred = model.predict_action(
            intent=IntentDemoBatch(
                visual_features=batch["visual_features"],
                action=batch["action"],
                valid_mask=batch["valid_mask"],
            ),
            actor=actor,
        )
    assert pred.shape == (bsz, 6, 324)


def test_v2_stage2_rtc_trains_from_cached_targets_without_future_visual_prefix():
    cfg = tiny_v2_config("stage2_latent_policy")
    cfg["model"]["latent_dit_policy"].update(
        action_position_encoding="factorized_temporal_rope_group_embedding",
        rtc={"prefix_conditioning": True},
    )
    cfg["training"]["rtc"] = {
        "enabled": True,
        "delay_distribution": {
            "kind": "uniform_integer",
            "min_policy_steps": 3,
            "max_policy_steps": 3,
        },
        "prefix_flow_time": 1.0,
        "prefix_clean": True,
        "prefix_latent_source": "action_only_known_prefix_v1",
        "loss_scope": "postfix_only",
        "token_alignment": "full_tpatch_only",
    }
    validate_experiment_config(cfg)
    model = DexterousMappingV2Runner(cfg)
    bsz = 2
    intent = IntentDemoBatch(
        visual_features=None,
        action=None,
        fused_tokens=torch.randn(bsz, 36, 32),
        fused_token_validity=torch.ones(bsz, 36, dtype=torch.bool),
    )
    actor = ActorContextBatch(
        visual_features=None,
        fused_tokens=torch.randn(bsz, 36, 32),
        fused_token_validity=torch.ones(bsz, 36, dtype=torch.bool),
        proprio=torch.randn(bsz, 3, 324),
        valid_mask=torch.ones(bsz, 3, 324),
        current_t=torch.full((bsz,), 2, dtype=torch.long),
        visual_start_t=torch.zeros(bsz, dtype=torch.long),
        visual_end_t=torch.full((bsz,), 2, dtype=torch.long),
        proprio_t=torch.full((bsz,), 2, dtype=torch.long),
        robot_id=["human"] * bsz,
    )
    target = TargetFutureBatch(
        visual_features=None,
        fused_tokens=torch.randn(bsz, 36, 32),
        fused_token_validity=torch.ones(bsz, 36, dtype=torch.bool),
        action=torch.randn(bsz, 6, 324),
        valid_mask=torch.ones(bsz, 6, 324),
        action_start_t=torch.full((bsz,), 3, dtype=torch.long),
        action_end_t=torch.full((bsz,), 8, dtype=torch.long),
    )
    out = model.compute_loss_stage2(
        intent=intent,
        actor=actor,
        target=target,
        loss_weights=cfg["training"]["loss_weights"],
    )
    assert torch.isfinite(out["loss"])
    assert out["flow_loss"].item() < 100.0
    assert out["rtc_delay_mean"].item() == 3.0
    assert out["rtc_full_prefix_mean"].item() == 2.0
    assert torch.isclose(out["rtc_prefix_token_fraction"], torch.tensor(1.0 / 3.0))
    assert torch.isclose(out["rtc_action_postfix_fraction"], torch.tensor(0.5))
    out["loss"].backward()


def test_dexdit_repa_head_matches_full_shape_and_backpropagates_from_early_layer():
    model = DexDiT(
        output_dim=8,
        horizon=3,
        hidden_size=16,
        depth=2,
        num_heads=4,
        intent_cond_len=2,
        vision_cond_len=2,
        proprio_dim=5,
        intent_dim=16,
        vision_dim=16,
        dtype=torch.float32,
        enable_repa=True,
        repa_layer_depth=1,
    )
    full, repa = model(
        torch.randn(2, 3, 8),
        torch.randn(2, 1, 5),
        torch.rand(2),
        torch.randn(2, 2, 16),
        torch.randn(2, 2, 16),
    )
    target = torch.randn_like(full)

    assert full.shape == repa.shape == target.shape
    torch.nn.functional.mse_loss(repa, target).backward()
    assert model.repa_head.ffn_final.fc2.weight.grad is not None
    assert any(param.grad is not None for param in model.blocks[0].parameters())


def test_dexdit_factorized_action_topology_uses_temporal_rope_and_group_ids():
    model = DexDiT(
        output_dim=8,
        horizon=48,
        hidden_size=16,
        depth=1,
        num_heads=4,
        intent_cond_len=2,
        vision_cond_len=2,
        proprio_dim=8,
        intent_dim=16,
        vision_dim=16,
        dtype=torch.float32,
        use_proprio_token=False,
        action_position_encoding="factorized_temporal_rope_group_embedding",
        action_num_groups=12,
        action_num_time_tokens=4,
    )

    assert model.action_time_ids.tolist() == list(range(4)) * 12
    assert model.action_group_ids.tolist() == [group for group in range(12) for _ in range(4)]
    assert model.action_group_embed is not None
    assert tuple(model.action_group_embed.weight.shape) == (12, 16)
    output = model(
        torch.randn(2, 48, 8),
        None,
        torch.rand(2),
        torch.randn(2, 2, 16),
        torch.randn(2, 2, 16),
    )
    assert output.shape == (2, 48, 8)


def test_dexdit_legacy_action_topology_keeps_linear_rope_positions():
    model = DexDiT(
        output_dim=8,
        horizon=6,
        hidden_size=16,
        depth=1,
        num_heads=4,
        intent_cond_len=2,
        vision_cond_len=2,
        proprio_dim=8,
        intent_dim=16,
        vision_dim=16,
        dtype=torch.float32,
        use_proprio_token=False,
    )

    assert model.action_time_ids.tolist() == list(range(6))
    assert model.action_group_embed is None


def test_repa_guidance_matches_raev2_formula_and_time_interval():
    full = torch.tensor([[[3.0]], [[5.0]]])
    repa = torch.tensor([[[1.0]], [[2.0]]])
    t = torch.tensor([0.5, 0.95])

    identity = apply_repa_guidance(full, repa, t, scale=1.0, t_min=0.0, t_max=0.9)
    guided_125 = apply_repa_guidance(full, repa, t, scale=1.25, t_min=0.0, t_max=0.9)
    guided_178 = apply_repa_guidance(full, repa, t, scale=1.78, t_min=0.0, t_max=0.9)

    assert identity is full
    assert torch.allclose(guided_125[0], repa[0] + 1.25 * (full[0] - repa[0]))
    assert torch.equal(guided_125[1], full[1])
    assert torch.allclose(guided_178[0], repa[0] + 1.78 * (full[0] - repa[0]))


def test_repa_configuration_rejects_unsupported_settings():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["model"]["latent_dit_policy"].update(enable_repa=True, repa_layer_depth=1)
    try:
        DexterousMappingV2Runner(cfg)
    except ValueError as exc:
        assert "prediction: x" in str(exc)
    else:
        raise AssertionError("REPA must reject velocity prediction")

    cfg["model"]["flow_matching"]["prediction"] = "x"
    cfg["model"]["latent_dit_policy"]["repa_layer_depth"] = 3
    try:
        DexterousMappingV2Runner(cfg)
    except ValueError as exc:
        assert "repa_layer_depth" in str(exc)
    else:
        raise AssertionError("REPA must reject a layer depth outside the DiT")

    cfg["model"]["latent_dit_policy"]["enable_repa"] = False
    cfg["guidance"] = {"ig": {"scale": 1.25, "t_min": 0.0, "t_max": 0.9}}
    try:
        DexterousMappingV2Runner(cfg)
    except RuntimeError as exc:
        assert "未训练 REPA head" in str(exc)
    else:
        raise AssertionError("guidance must reject checkpoints without a trained REPA head")

    cfg["guidance"]["ig"]["scale"] = 0.9
    try:
        DexterousMappingV2Runner(cfg)
    except ValueError as exc:
        assert "scale must be >= 1.0" in str(exc)
    else:
        raise AssertionError("REPA guidance must reject scale < 1")


def test_v2_stage2_normalized_action_flow_bypasses_target_encoder_and_decoder():
    class FailIfCalledDecoder(torch.nn.Module):
        def forward(self, *args, **kwargs):
            raise AssertionError("action-space flow must bypass the Stage-1 action decoder")

    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["experiment"]["actor_conditioning_mode"] = "direct_proprio_current_image"
    cfg["model"]["action_generator"] = {"predict_space": "normalized_action"}
    cfg["model"]["latent_dit_policy"]["policy_tokens"] = "auto"
    cfg["model"]["flow_matching"]["prediction"] = "x"
    cfg["data"] = {
        "visual_feature_cache": {"enabled": True},
        "stage1_latent_cache": {"enabled": False, "use_windows": False},
        "load_target_visual": False,
    }
    cfg["training"]["loss_weights"].update(flow=1.0, decode=0.0, sample_decode=0.0)
    validate_experiment_config(cfg)

    model = DexterousMappingV2Runner(cfg)
    assert model.action_generation_space == "normalized_action"
    assert model.policy_tokens == cfg["common"]["pred_horizon"]
    assert model.generation_dim == cfg["common"]["action_dim"]
    assert model.flow_time_shift_effective_dim == float(
        cfg["common"]["pred_horizon"] * cfg["common"]["action_dim"]
    )
    model.action_decoder = FailIfCalledDecoder()

    bsz = 2
    intent = IntentDemoBatch(
        visual_features=None,
        action=None,
        fused_tokens=torch.randn(bsz, 4, 32),
        fused_token_validity=torch.ones(bsz, 4, dtype=torch.bool),
    )
    actor = ActorContextBatch(
        visual_features=torch.randn(bsz, 3, 2, 16),
        proprio=torch.randn(bsz, 3, 324),
        valid_mask=torch.ones(bsz, 3, 324),
        vision_attention_mask=torch.ones(bsz, 3, dtype=torch.bool),
        current_t=torch.full((bsz,), 2, dtype=torch.long),
        visual_start_t=torch.zeros(bsz, dtype=torch.long),
        visual_end_t=torch.full((bsz,), 2, dtype=torch.long),
        proprio_t=torch.full((bsz,), 2, dtype=torch.long),
        robot_id=["human", "human"],
    )
    target = TargetFutureBatch(
        visual_features=None,
        action=torch.randn(bsz, 6, 324),
        valid_mask=torch.ones(bsz, 6, 324),
        action_start_t=torch.full((bsz,), 3, dtype=torch.long),
        action_end_t=torch.full((bsz,), 8, dtype=torch.long),
    )

    out = model.compute_loss_stage2(
        intent=intent,
        actor=actor,
        target=target,
        loss_weights=cfg["training"]["loss_weights"],
    )
    assert torch.allclose(out["flow_loss"], out["decode_loss"])
    out["loss"].backward()

    sampled = model.predict_action(intent, actor, num_steps=1)
    assert sampled.shape == (bsz, 6, 324)


def test_v2_stage2_normalized_action_flow_requires_flow_supervision():
    cfg = tiny_v2_shared_query_config("stage2_latent_policy")
    cfg["model"]["action_generator"] = {"predict_space": "normalized_action"}
    cfg["model"]["latent_dit_policy"]["policy_tokens"] = "auto"
    cfg["training"]["loss_weights"].update(flow=0.0, decode=0.0, sample_decode=0.0)

    try:
        validate_experiment_config(cfg)
    except ValueError as exc:
        assert "loss_weights.flow > 0" in str(exc)
    else:
        raise AssertionError("action-space flow should not allow its primary flow loss to be disabled")


def test_v2_stage2_rejects_future_actor_context():
    model = DexterousMappingV2Runner(tiny_v2_config("stage2_latent_policy"))
    batch = make_v2_batch(batch_size=1)
    intent = IntentDemoBatch(batch["visual_features"], batch["action"], batch["valid_mask"])
    actor = ActorContextBatch(
        visual_features=torch.randn(1, 1, 2, 16),
        proprio=torch.randn(1, 1, 324),
        current_t=torch.tensor([3]),
        visual_start_t=torch.tensor([3]),
        visual_end_t=torch.tensor([4]),
        proprio_t=torch.tensor([3]),
        robot_id=["human"],
    )
    target = TargetFutureBatch(
        visual_features=torch.randn(1, 1, 2, 16),
        action=torch.randn(1, 6, 324),
        valid_mask=torch.ones(1, 6, 324),
        action_start_t=torch.tensor([4]),
        action_end_t=torch.tensor([9]),
    )
    try:
        model.compute_loss_stage2(intent=intent, actor=actor, target=target)
    except ValueError as exc:
        assert "actor_visual_features" in str(exc)
    else:
        raise AssertionError("future actor visual context should be rejected")


def test_v2_stage2_accepts_current_action_and_rejects_past_target_action():
    model = DexterousMappingV2Runner(tiny_v2_config("stage2_latent_policy"))
    batch = make_v2_batch(batch_size=1)
    intent = IntentDemoBatch(batch["visual_features"], batch["action"], batch["valid_mask"])
    actor = ActorContextBatch(
        visual_features=torch.randn(1, 1, 2, 16),
        proprio=torch.randn(1, 1, 324),
        current_t=torch.tensor([3]),
        visual_start_t=torch.tensor([2]),
        visual_end_t=torch.tensor([3]),
        proprio_t=torch.tensor([3]),
        robot_id=["human"],
    )
    current_target = TargetFutureBatch(
        visual_features=torch.randn(1, 1, 2, 16),
        action=torch.randn(1, 6, 324),
        valid_mask=torch.ones(1, 6, 324),
        action_start_t=torch.tensor([3]),
        action_end_t=torch.tensor([8]),
    )
    model.compute_loss_stage2(intent=intent, actor=actor, target=current_target)

    past_target = TargetFutureBatch(
        visual_features=torch.randn(1, 1, 2, 16),
        action=torch.randn(1, 6, 324),
        valid_mask=torch.ones(1, 6, 324),
        action_start_t=torch.tensor([2]),
        action_end_t=torch.tensor([7]),
    )
    try:
        model.compute_loss_stage2(intent=intent, actor=actor, target=past_target)
    except ValueError as exc:
        assert "target.action_start_t" in str(exc)
    else:
        raise AssertionError("target action before current_t should be rejected")


def test_unified_action_decoder_returns_d324_without_embodiment_heads():
    decoder = UnifiedActionDecoder(
        {
            "horizon": 5,
            "max_horizon": 12,
            "action_dim": 324,
            "decoder_dim": 32,
            "depth": 1,
            "num_heads": 4,
        },
        latent_dim=32,
        horizon=5,
        human_action_dim=324,
    )
    z = torch.randn(2, 3, 32)
    assert decoder(z).shape == (2, 5, 324)
    assert decoder(z, horizon=9).shape == (2, 9, 324)
    validity = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, True, True, True],
        ]
    )
    masked = decoder(z, horizon=5, query_validity=validity)
    assert torch.count_nonzero(masked[0, 3:]) == 0
    assert not hasattr(decoder, "robot_heads")
    assert not hasattr(decoder, "proprio_proj")


def test_v2_stage1_reconstructs_full_action_length():
    model = DexterousMappingV2Runner(tiny_v2_config("stage1_pretrain"))
    batch = make_v2_batch(batch_size=1)
    batch["action"] = torch.randn(1, 11, 324)
    batch["valid_mask"] = torch.ones(1, 11, 324)
    out = model.compute_loss_stage1(**batch, loss_weights=tiny_v2_config()["training"]["loss_weights"])
    assert torch.isfinite(out["loss"])
