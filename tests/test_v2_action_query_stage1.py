import sys
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from dataset.lerobot_dataset import DataCollatorForHumanDemo
from models.v2.alignment import (
    SigLIPVideoActionAlignment,
    explicit_equivalence_mask,
    matching_nonempty_id_mask,
    sample_similarity_weighted_negatives,
)
from models.v2.action import UnifiedActionDecoder
from models.v2.runner import DexterousMappingV2Runner
from train.train import Stage1BranchScheduler, _move_stage1_real_batch, _synthetic_v2_batch


def tiny_action_query_config(stage: str = "stage1_pretrain") -> dict:
    return {
        "experiment": {"method": "v2_latent_action", "stage": stage},
        "common": {"action_dim": 324, "pred_horizon": 6},
        "model": {
            "vision_dim": 16,
            "intent_encoder": {
                "structure": "vjepa2_action_query",
                "dim": 32,
                "visual_encoder": {
                    "type": "vjepa2_1",
                    "feature_source": "precomputed",
                    "output_dim": 16,
                },
                "action_encoder": {
                    "action_space": "human_mano",
                    "action_dim": 324,
                    "dim": 32,
                    "depth": 1,
                    "num_heads": 4,
                    "t_patch": 2,
                    "support_bimanual": True,
                    "mask_scaffold_enabled": True,
                    "dropout": 0.0,
                },
                "fusion": {
                    "type": "action_query_cross_attention",
                    "depth": 1,
                    "num_heads": 4,
                    "dropout": 0.0,
                },
            },
            "global_alignment": {"projection_dim": 32, "num_heads": 4},
            "vam": {"num_heads": 4, "top_k": 8, "random_negative_warmup_ratio": 0.1},
            "action_decoder": {
                "horizon": 6,
                "max_horizon": 16,
                "action_dim": 324,
                "decoder_dim": 32,
                "depth": 1,
                "num_heads": 4,
                "dropout": 0.0,
            },
            "actor_condition_encoder": {
                "visual_dim": 16,
                "dim": 32,
                "proprio_dim": 324,
                "robot_ids": ["xhand"],
            },
            "condition_adapters": {
                "intent_qformer": {"enabled": True, "num_queries": 8, "depth": 1, "num_heads": 4},
                "actor_qformer": {"enabled": True, "num_queries": 4, "depth": 1, "num_heads": 4},
            },
            "latent_dit_policy": {
                "policy_tokens": "auto",
                "dim": 32,
                "depth": 1,
                "heads": 4,
                "intent_cond_len": 8,
                "actor_cond_len": 5,
                "dtype": "float32",
            },
            "flow_matching": {"x0_sigma": 1.0, "num_inference_steps": 2},
        },
        "training": {
            "partial_mask": {"ratio": 0.75, "modes": ["temporal_span", "temporal_part_block"]},
            "stage1_reconstruction_mask_schedule": {
                "window_steps": 100,
                "probabilities": {"partial": 0.8, "clean": 0.1, "video_only": 0.1},
                "mask_ratios": {"partial": 0.75, "clean": 0.0, "video_only": 1.0},
            },
            "loss_weights": {
                "action_rec": 1.0,
                "global_alignment": 0.1,
                "vam": 0.1,
                "action_velocity": 0.05,
            },
        },
        "seed": 7,
    }


def tiny_batch(batch_size: int = 2, action_steps: int = 8) -> dict:
    return {
        "visual_features": torch.randn(batch_size, 3, 4, 16),
        "action": torch.randn(batch_size, action_steps, 324),
        "valid_mask": torch.ones(batch_size, action_steps, 324),
        "action_attention_mask": torch.ones(batch_size, action_steps, dtype=torch.bool),
        "vision_attention_mask": torch.ones(batch_size, 3, dtype=torch.bool),
    }


def test_action_query_latent_bottleneck_outputs_compact_per_step_tokens():
    cfg = tiny_action_query_config()
    cfg["common"] = {"action_dim": 44, "pred_horizon": 30}
    cfg["model"]["intent_encoder"]["action_encoder"].update(
        {
            "action_space": "dexjoco_native44",
            "action_dim": 44,
            "t_patch": 1,
            "grouping": "native44_anatomical",
            "native44_part_fusion": {"depth": 2, "num_heads": 4, "dropout": 0.0},
            "support_bimanual": True,
        }
    )
    cfg["model"]["latent_bottleneck"] = {"enabled": True, "output_dim": 128}
    cfg["model"]["action_decoder"].update(
        {"horizon": 30, "max_horizon": 30, "action_dim": 44}
    )
    cfg["model"]["condition_adapters"]["intent_qformer"].update(
        {"num_queries": 30, "num_heads": 4}
    )
    model = DexterousMappingV2Runner(cfg)
    enc = model.encode_visual_action(
        torch.randn(2, 3, 4, 16),
        torch.randn(2, 30, 44),
        valid_mask=torch.ones(2, 30, 44),
        vision_attention_mask=torch.ones(2, 3, dtype=torch.bool),
    )

    assert enc["action_tokens"].shape == (2, 30, 32)
    assert enc["fusion_tokens"].shape == (2, 30, 32)
    assert enc["fused_tokens"].shape == (2, 30, 128)
    decoded = model.action_decoder(enc["fused_tokens"])
    assert decoded.shape == (2, 30, 44)


def test_bimanual_prefix_decoder_selects_each_hands_first_99_dimensions():
    decoder = UnifiedActionDecoder(
        {
            "action_dim": 198,
            "target_layout": "bimanual_prefix",
            "source_hand_dim": 162,
            "output_hand_dim": 99,
            "decoder_dim": 16,
            "depth": 1,
            "num_heads": 4,
        },
        latent_dim=16,
        horizon=2,
        human_action_dim=324,
    )
    full = torch.arange(324, dtype=torch.float32).view(1, 1, 324)

    selected = decoder.select_target(full)

    expected = torch.cat([full[..., :99], full[..., 162:261]], dim=-1)
    assert selected.shape == (1, 1, 198)
    assert torch.equal(selected, expected)


def test_d324_action_query_reconstructs_compact_action_target():
    cfg = tiny_action_query_config()
    cfg["common"] = {"action_dim": 324, "pred_horizon": 6}
    cfg["model"]["intent_encoder"]["action_encoder"].update(
        {
            "action_space": "human_mano",
            "action_dim": 324,
            "t_patch": 2,
            "support_bimanual": True,
        }
    )
    cfg["model"]["action_decoder"].update(
        {
            "action_dim": 198,
            "target_layout": "bimanual_prefix",
            "source_hand_dim": 162,
            "output_hand_dim": 99,
        }
    )
    model = DexterousMappingV2Runner(cfg).train()
    batch = tiny_batch()

    out = model.compute_loss_stage1(
        **batch,
        branch="clean",
        loss_weights={
            "action_rec": 1.0,
            "action_velocity": 0.0,
            "global_alignment": 0.0,
            "vam": 0.0,
        },
    )
    out["loss"].backward()

    assert torch.isfinite(out["loss"])
    assert model.action_encoder.human_tokenizer is not None
    assert model.action_encoder.human_tokenizer.n_groups == 12
    assert model.action_decoder.pred.out_features == 198
    assert grad_norm(model.action_decoder) > 0


def test_pure_action_reconstruction_skips_alignment_and_vam_pass():
    cfg = tiny_action_query_config()
    model = DexterousMappingV2Runner(cfg)
    batch = tiny_batch(action_steps=6)
    weights = {
        "action_rec": 1.0,
        "action_velocity": 0.0,
        "global_alignment": 0.0,
        "vam": 0.0,
    }

    with patch.object(
        model.global_alignment,
        "forward",
        side_effect=AssertionError("alignment must be skipped"),
    ):
        out = model.compute_loss_stage1(
            **batch,
            branch="video_only",
            loss_weights=weights,
        )

    assert torch.allclose(out["loss"].detach(), out["action_rec_loss"])
    assert out["global_alignment_loss"].item() == 0.0
    assert out["vam_loss"].item() == 0.0


def test_alignment_only_skips_vam_negative_fusion_and_backpropagates():
    model = DexterousMappingV2Runner(tiny_action_query_config()).train()
    weights = {
        "action_rec": 0.0,
        "action_velocity": 0.0,
        "global_alignment": 1.0,
        "vam": 0.0,
    }
    with patch.object(
        model,
        "_compute_vam_action_query",
        side_effect=AssertionError("VAM negative fusion must be skipped"),
    ):
        out = model.compute_loss_stage1(
            **tiny_batch(), branch="clean", loss_weights=weights
        )
    out["loss"].backward()

    assert out["global_alignment_loss"].item() > 0
    assert out["vam_loss"].item() == 0
    assert grad_norm(model.global_alignment) > 0


def grad_norm(module: torch.nn.Module) -> float:
    return sum(
        float(parameter.grad.detach().abs().sum())
        for parameter in module.parameters()
        if parameter.grad is not None
    )


def test_stage1_device_placement_keeps_stage2_only_modules_off_training_device():
    model = DexterousMappingV2Runner(tiny_action_query_config())
    model.setup_stage1_training()
    model.move_stage1_to_device("meta", offload_device="cpu")
    model.train()

    assert next(model.action_encoder.parameters()).device.type == "meta"
    assert next(model.action_decoder.parameters()).device.type == "meta"
    assert next(model.latent_dit_policy.parameters()).device.type == "cpu"
    assert next(model.actor_condition_encoder.parameters()).device.type == "cpu"
    assert next(model.intent_qformer.parameters()).device.type == "cpu"
    assert next(model.actor_qformer.parameters()).device.type == "cpu"
    assert all(not module.training for module in model._stage1_stage2_only_modules())
    assert all(
        not parameter.requires_grad
        for module in model._stage1_stage2_only_modules()
        for parameter in module.parameters()
    )


def test_action_query_three_views_keep_full_topology_and_video_only_hides_action():
    model = DexterousMappingV2Runner(tiny_action_query_config()).eval()
    batch = tiny_batch()
    clean = model.encode_visual_action(**{k: v for k, v in batch.items() if k != "action_attention_mask"})
    partial = model.encode_visual_action(
        **{k: v for k, v in batch.items() if k != "action_attention_mask"}, action_view="partial"
    )
    video_only = model.encode_visual_action(
        **{k: v for k, v in batch.items() if k != "action_attention_mask"}, action_view="video_only"
    )
    changed = dict(batch)
    changed["action"] = torch.randn_like(batch["action"]) * 10
    video_only_changed = model.encode_visual_action(
        **{k: v for k, v in changed.items() if k != "action_attention_mask"}, action_view="video_only"
    )

    assert clean["fused_tokens"].shape == partial["fused_tokens"].shape == video_only["fused_tokens"].shape
    assert clean["fused_tokens"].shape == (2, 48, 32)
    assert torch.equal(clean["fused_token_validity"], partial["fused_token_validity"])
    assert 0.65 <= float(partial["action_view_mask"].float().mean()) <= 0.85
    assert torch.equal(video_only["action_view_mask"], video_only["action_token_validity"])
    assert torch.allclose(video_only["action_tokens"], video_only_changed["action_tokens"], atol=1e-6)
    assert torch.allclose(video_only["fused_tokens"], video_only_changed["fused_tokens"], atol=1e-6)
    assert model.policy_tokens == 36


def test_zero_mask_reconstruction_updates_decoder_encoder_and_fusion():
    model = DexterousMappingV2Runner(tiny_action_query_config()).train()
    weights = {
        "action_rec": 1.0,
        "global_alignment": 0.0,
        "vam": 0.0,
        "action_velocity": 0.0,
    }
    out = model.compute_loss_stage1(**tiny_batch(), branch="clean", loss_weights=weights)
    out["loss"].backward()
    assert grad_norm(model.action_decoder) > 0
    assert grad_norm(model.action_encoder) > 0
    assert grad_norm(model.visual_action_fusion) > 0
    assert grad_norm(model.vision_projector) > 0


def test_clean_alignment_and_vam_update_encoder_and_fusion_without_decoder():
    model = DexterousMappingV2Runner(tiny_action_query_config()).train()
    weights = {
        "action_rec": 0.0,
        "global_alignment": 1.0,
        "vam": 1.0,
        "action_velocity": 0.0,
    }
    out = model.compute_loss_stage1(**tiny_batch(), branch="clean", loss_weights=weights)
    out["loss"].backward()
    assert grad_norm(model.action_decoder) == 0
    assert grad_norm(model.action_encoder) > 0
    assert grad_norm(model.visual_action_fusion) > 0
    assert grad_norm(model.vision_projector) > 0
    assert out["global_positive_pairs"] == 2
    assert out["vam_action_negative_candidates"] == 1
    assert out["vam_video_negative_candidates"] == 1


def test_alignment_and_vam_are_computed_for_every_reconstruction_mask_variant():
    model = DexterousMappingV2Runner(tiny_action_query_config()).eval()
    for branch in ("partial", "clean", "video_only"):
        out = model.compute_loss_stage1(
            **tiny_batch(),
            branch=branch,
            loss_weights={"action_rec": 0.0, "global_alignment": 1.0, "vam": 1.0},
        )
        assert out["global_positive_pairs"] == 2
        assert out["vam_action_negative_candidates"] == 1
        assert out["vam_video_negative_candidates"] == 1


def test_vam_without_legal_negative_returns_finite_zero():
    model = DexterousMappingV2Runner(tiny_action_query_config()).train()
    out = model.compute_loss_stage1(
        **tiny_batch(batch_size=1),
        branch="clean",
        loss_weights={"action_rec": 0.0, "global_alignment": 1.0, "vam": 1.0},
    )
    assert torch.isfinite(out["loss"])
    assert out["vam_loss"] == 0
    assert out["vam_skipped_fraction"] == 1


def test_siglip_only_expands_explicit_equivalence_pairs():
    head = SigLIPVideoActionAlignment(8, projection_dim=8, num_heads=2)
    video = torch.randn(3, 4, 8)
    action = torch.randn(3, 5, 8)
    without_ids = head(video, action)
    with_ids = head(video, action, equivalence_ids=["same", "same", None])
    assert without_ids["positive_mask"].sum() == 3
    assert with_ids["positive_mask"].sum() == 5
    assert not with_ids["positive_mask"][0, 2]
    assert with_ids["equivalent_positive_pairs"] == 2
    assert torch.isclose(with_ids["equivalence_id_coverage"], torch.tensor(2 / 3))


def test_pair_id_masks_vectorize_nonempty_string_equivalence():
    ids = [1, "1", None, "", "other"]
    expected = torch.zeros(5, 5, dtype=torch.bool)
    expected[0, 1] = True
    expected[1, 0] = True
    assert torch.equal(
        explicit_equivalence_mask(ids, batch_size=5, device=torch.device("cpu")),
        expected,
    )
    assert torch.equal(
        matching_nonempty_id_mask(ids, batch_size=5, device=torch.device("cpu")),
        expected,
    )


def test_siglip_loss_uses_row_sum_then_batch_mean():
    head = SigLIPVideoActionAlignment(8, projection_dim=8, num_heads=2)
    out = head(torch.randn(4, 3, 8), torch.randn(4, 5, 8))
    pair_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        out["logits"].float(),
        out["positive_mask"].float(),
        reduction="none",
    )
    expected = (pair_loss * out["pair_validity"].float()).sum(dim=1).mean()
    assert torch.allclose(out["loss"], expected)
    pair_mean = (pair_loss * out["pair_validity"].float()).sum() / out["pair_validity"].sum()
    assert torch.allclose(out["loss"], pair_mean * 4)


def test_siglip_fixed_negative_count_and_same_task_filtering():
    torch.manual_seed(0)
    head = SigLIPVideoActionAlignment(
        8,
        projection_dim=8,
        num_heads=2,
        num_negatives=2,
        ignore_same_task_negatives=True,
    )
    out = head(
        torch.randn(5, 3, 8),
        torch.randn(5, 4, 8),
        task_ids=["same", "same", "b", "c", "d"],
    )

    assert not out["negative_candidate_mask"][0, 1]
    assert not out["negative_candidate_mask"][1, 0]
    assert out["ignored_same_task_pairs"] == 2
    assert torch.equal(out["sampled_negative_mask"].sum(dim=1), torch.full((5,), 2))
    assert out["target_negative_pairs_per_row"] == 2
    assert out["effective_negative_pairs_per_valid_row"] == 2

    pair_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        out["logits"].float(),
        out["positive_mask"].float(),
        reduction="none",
    )
    positive_loss = (pair_loss * out["positive_mask"].float()).sum(dim=1)
    sampled = out["sampled_negative_mask"].float()
    negative_loss = (pair_loss * sampled).sum(dim=1) / sampled.sum(dim=1) * 2
    assert torch.allclose(out["loss"], (positive_loss + negative_loss).mean())


def test_siglip_scales_legal_negative_mean_when_candidates_are_below_target():
    head = SigLIPVideoActionAlignment(
        8,
        projection_dim=8,
        num_heads=2,
        num_negatives=5,
        ignore_same_task_negatives=True,
    )
    out = head(
        torch.randn(3, 3, 8),
        torch.randn(3, 4, 8),
        task_ids=["same", "same", "other"],
    )
    assert torch.equal(out["sampled_negative_mask"].sum(dim=1), torch.tensor([1, 1, 2]))
    assert out["effective_negative_pairs_per_valid_row"] == 5

    pair_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        out["logits"].float(),
        out["positive_mask"].float(),
        reduction="none",
    )
    positive_loss = (pair_loss * out["positive_mask"].float()).sum(dim=1)
    sampled = out["sampled_negative_mask"].float()
    negative_loss = (pair_loss * sampled).sum(dim=1) / sampled.sum(dim=1) * 5
    assert torch.allclose(out["loss"], (positive_loss + negative_loss).mean())


def test_action_query_alignment_auto_parameters_follow_training_batch_size():
    cfg = tiny_action_query_config()
    cfg["training"]["batch_size"] = 4
    cfg["model"]["global_alignment"].update(
        {
            "num_negatives": "auto",
            "logit_bias_init": "auto",
            "ignore_same_task_negatives": True,
        }
    )
    model = DexterousMappingV2Runner(cfg)
    assert model.global_alignment is not None
    assert model.global_alignment.num_negatives == 3
    assert torch.isclose(model.global_alignment.logit_scale.exp(), torch.tensor(10.0))
    assert torch.isclose(model.global_alignment.logit_bias, torch.tensor(-1.0986123))


def test_action_query_rejects_silently_unsupported_alignment_options():
    cfg = tiny_action_query_config()
    cfg["model"]["global_alignment"]["pooling"] = "mean"
    try:
        DexterousMappingV2Runner(cfg)
    except ValueError as exc:
        assert "global_alignment.pooling" in str(exc)
    else:
        raise AssertionError("未实现的 Global Alignment pooling 不应被静默忽略")


def test_hard_negative_sampler_respects_legal_mask():
    similarities = torch.tensor([[1.0, 0.9, 0.1], [0.8, 1.0, 0.7], [0.2, 0.6, 1.0]])
    legal = ~torch.eye(3, dtype=torch.bool)
    legal[0, 1] = False
    sampled = sample_similarity_weighted_negatives(
        similarities,
        legal,
        top_k=2,
        temperature=0.07,
        random_only=False,
    )
    assert sampled[0] == 2
    assert all(legal[row, int(sampled[row])] for row in range(3))


def test_hard_negative_sampler_top_k_zero_uses_all_legal_candidates():
    torch.manual_seed(0)
    similarities = torch.zeros(128, 4)
    legal = torch.ones_like(similarities, dtype=torch.bool)
    sampled = sample_similarity_weighted_negatives(
        similarities,
        legal,
        top_k=0,
        temperature=0.07,
        random_only=False,
    )
    assert set(sampled.tolist()) == {0, 1, 2, 3}


def test_quota_scheduler_is_exact_and_resume_stable():
    cfg = tiny_action_query_config()
    scheduler = Stage1BranchScheduler(cfg)
    first_window = [scheduler.branch(step) for step in range(100)]
    assert first_window.count("partial") == 80
    assert first_window.count("clean") == 10
    assert first_window.count("video_only") == 10
    resumed = Stage1BranchScheduler(cfg)
    assert [scheduler.branch(step) for step in range(37, 130)] == [resumed.branch(step) for step in range(37, 130)]


def test_collator_and_device_move_preserve_optional_pair_ids():
    instances = []
    for index, equivalence_id in enumerate(("group-a", None)):
        item = {
            "demo_vision_features": torch.zeros(2, 1, 3, 8, 8, dtype=torch.uint8),
            "demo_action": torch.zeros(4, 324),
            "valid_mask": torch.ones(4, 324),
            "episode_length": 4,
            "equivalence_id": equivalence_id,
            "task_id": f"task-{index}",
        }
        instances.append(item)
    collated = DataCollatorForHumanDemo(padding_side="right")(instances)
    moved = _move_stage1_real_batch(collated, torch.device("cpu"))
    assert moved["equivalence_ids"] == ["group-a", None]
    assert moved["task_ids"] == ["task-0", "task-1"]


def test_stage2_auto_policy_tokens_match_target_and_wrong_explicit_value_is_rejected():
    cfg = tiny_action_query_config(stage="stage2_latent_policy")
    model = DexterousMappingV2Runner(cfg).eval()
    batch = _synthetic_v2_batch(cfg, stage="stage2_latent_policy", device=torch.device("cpu"))
    out = model.compute_loss_stage2(**batch)
    assert torch.isfinite(out["loss"])
    assert model.policy_tokens == 36

    wrong_cfg = tiny_action_query_config(stage="stage2_latent_policy")
    wrong_cfg["model"]["latent_dit_policy"]["policy_tokens"] = 35
    wrong_model = DexterousMappingV2Runner(wrong_cfg).eval()
    wrong_batch = _synthetic_v2_batch(wrong_cfg, stage="stage2_latent_policy", device=torch.device("cpu"))
    try:
        wrong_model.compute_loss_stage2(**wrong_batch)
    except ValueError as exc:
        assert "policy_tokens" in str(exc)
    else:
        raise AssertionError("错误的显式 policy_tokens 应触发 Stage-2 shape 检查")
