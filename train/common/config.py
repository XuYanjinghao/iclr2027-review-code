"""Config loading and dispatch helpers for the unified training entrypoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from models.dexterous_mapping_runner import DexterousMappingRunner
from models.v2 import DexterousMappingV2Runner
from models.v3 import DexterousMappingV3Runner, V3Stage2Runner
from models.baselines.dexjoco_intent_actor_dp import (
    DexJoCoIntentActorDiffusionTransformerPolicy,
)
from models.baselines.dexjoco_native_observation_latent_dp import (
    DexJoCoNativeObservationLatentPolicy,
)
from models.v2.runner import (
    _normalize_action_generation_space,
    _normalize_actor_conditioning_mode,
    _normalize_dit_proprio_conditioning,
    _normalize_intent_conditioning_mode,
)
from dataset.action_preprocessing import resolve_action_normalizer_representation
from dataset.stage2_target_representation import resolve_future_wrist_target_mode
from dataset.temporal_sampling import normalize_temporal_sampling_config
from train.common.config_loader import load_config


def _validate_v3_stage2_config(cfg: Mapping[str, Any]) -> None:
    """Validate the method-defining V3 Stage-2 contracts without loading artifacts."""
    common_cfg = dict(cfg.get("common", {}))
    if int(common_cfg.get("state_dim", 0)) != 324:
        raise ValueError("V3 Stage-2 requires common.state_dim=324")
    model_cfg = dict(cfg.get("model", {}))
    diffusion_target = str(model_cfg.get("diffusion_target", "action_latent")).lower()
    if diffusion_target not in {"action_latent", "raw_action", "decoder_action"}:
        raise ValueError(
            "V3 Stage-2 diffusion_target must be action_latent, raw_action, or decoder_action"
        )
    codec_cfg = dict(model_cfg.get("latent_codec", {}))
    extraction = dict(codec_cfg.get("extraction", {}))
    if int(codec_cfg.get("latent_dim", 0)) != 512 or int(codec_cfg.get("token_count", 0)) != 30:
        raise ValueError("V3 Stage-2 latent codec requires token_count=30 and latent_dim=512")
    if str(extraction.get("mode", "")).lower() != "last_k_mean":
        raise ValueError("V3 Stage-2 latent extraction requires mode=last_k_mean")
    last_k = int(extraction.get("last_k", 0))
    depth = int(codec_cfg.get("encoder_depth", 0))
    if not 1 <= last_k <= depth:
        raise ValueError("V3 Stage-2 latent extraction last_k must be in [1, encoder_depth]")
    if diffusion_target != "decoder_action":
        for key in ("encoder_checkpoint", "decoder_checkpoint", "statistics_path"):
            if not codec_cfg.get(key):
                raise ValueError(f"V3 Stage-2 requires model.latent_codec.{key}")

    visual_cfg = dict(model_cfg.get("actor_visual", {}))
    if int(visual_cfg.get("frames", 0)) != 2 or float(visual_cfg.get("fps", 0.0)) != 4.0:
        raise ValueError("V3 Stage-2 actor visual requires two frames at 4 FPS")
    canonical_cameras = ["first_person", "wrist_left", "wrist_right"]
    expected_cameras = list(visual_cfg.get("camera_names", []))
    if (
        not expected_cameras
        or len(expected_cameras) > len(canonical_cameras)
        or len(set(expected_cameras)) != len(expected_cameras)
        or expected_cameras != [name for name in canonical_cameras if name in expected_cameras]
        or expected_cameras[0] != "first_person"
    ):
        raise ValueError(
            "V3 Stage-2 actor_visual.camera_names must be a canonical ordered "
            f"subset of {canonical_cameras} beginning with first_person"
        )
    if int(visual_cfg.get("num_cameras", 0)) != len(expected_cameras):
        raise ValueError("V3 Stage-2 actor visual num_cameras must match camera_names")
    if str(visual_cfg.get("camera_slot_policy", "")).lower() != "fixed_config_slots":
        raise ValueError("V3 Stage-2 actor visual requires fixed_config_slots camera semantics")
    if int(visual_cfg.get("hidden_dim", 0)) != 1024:
        raise ValueError("V3 Stage-2 dense V-JEPA condition requires hidden_dim=1024")
    if str(visual_cfg.get("spatial_pooling", "")).lower() != "none":
        raise ValueError("V3 Stage-2 forbids actor visual spatial pooling")
    if str(visual_cfg.get("projection", "")).lower() != "none":
        raise ValueError("V3 Stage-2 forbids actor visual channel projection")

    dit_cfg = dict(model_cfg.get("latent_dit", {}))
    decoder_cfg = dict(codec_cfg.get("action_decoder", {}))
    if diffusion_target == "raw_action":
        target_dim = int(common_cfg.get("action_dim", 324))
    elif diffusion_target == "decoder_action":
        target_dim = int(decoder_cfg.get("action_dim", 0))
    else:
        target_dim = 512
    dit_hidden_dim = int(dit_cfg.get("hidden_dim", 0))
    dit_depth = int(dit_cfg.get("depth", 0))
    dit_heads = int(dit_cfg.get("heads", 0))
    required_dit = (
        int(dit_cfg.get("latent_dim", 0)) == target_dim
        and dit_hidden_dim > 512
        and dit_depth > 0
        and dit_heads > 0
        and dit_hidden_dim % dit_heads == 0
        and str(dit_cfg.get("position_encoding", "")).lower() == "temporal_rope"
        and str(dit_cfg.get("self_attention", "")).lower() == "bidirectional"
    )
    if not required_dit:
        raise ValueError(
            f"V3 Stage-2 latent_dit must use D{target_dim}, hidden_dim > 512, "
            "positive depth/heads with divisible attention heads, and "
            "bidirectional temporal RoPE"
        )
    state_cfg = dict(model_cfg.get("state_condition", {}))
    if (
        str(state_cfg.get("type", "")).lower() != "mlp3x_gelu"
        or int(state_cfg.get("input_dim", 0)) != 324
        or int(state_cfg.get("output_dim", 0)) != dit_hidden_dim
    ):
        raise ValueError(
            "V3 Stage-2 requires state_condition mlp3x_gelu D324->D(hidden_dim)"
        )
    condition_cfg = dict(dit_cfg.get("condition", {}))
    task_cfg = dict(model_cfg.get("task_id_conditioning", {}))
    task_conditioning_enabled = bool(task_cfg.get("enabled", False))
    expected_condition = {
        "state_injection": "adaptive_rmsnorm",
        "visual_injection": "cross_attention",
        "flow_time_injection": "adaptive_rmsnorm",
    }
    if task_conditioning_enabled:
        task_ids = [str(value).strip() for value in task_cfg.get("task_ids", [])]
        if not task_ids or any(not value for value in task_ids):
            raise ValueError(
                "V3 task-ID conditioning requires non-empty "
                "model.task_id_conditioning.task_ids"
            )
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("V3 model.task_id_conditioning.task_ids must be unique")
        if str(task_cfg.get("injection", "")).lower() != "global_condition_residual":
            raise ValueError(
                "V3 task-ID conditioning requires injection=global_condition_residual"
            )
        if str(task_cfg.get("initialization", "")).lower() != "zeros":
            raise ValueError("V3 task-ID conditioning requires initialization=zeros")
        if str(task_cfg.get("unknown_task_policy", "")).lower() != "error":
            raise ValueError("V3 task-ID conditioning requires unknown_task_policy=error")
        expected_condition["task_id_injection"] = "global_condition_residual"
    if condition_cfg != expected_condition:
        raise ValueError(f"V3 Stage-2 latent_dit.condition is fixed to {expected_condition}")
    if str(dit_cfg.get("input_projection", "")).lower() != "linear" or str(
        dit_cfg.get("output_projection", "")
    ).lower() != "linear":
        raise ValueError("V3 Stage-2 input/output projections are fixed to linear")

    flow_cfg = dict(model_cfg.get("flow_matching", {}))
    formulation = str(flow_cfg.get("formulation", "")).lower()
    solver = str(flow_cfg.get("solver", "")).lower()
    valid_pairs = {("velocity", "euler")}
    if diffusion_target == "decoder_action":
        valid_pairs.add(("clean_action", "clean_prediction"))
    if (
        (formulation, solver) not in valid_pairs
        or str(flow_cfg.get("time_distribution", "")).lower() != "beta"
        or float(flow_cfg.get("beta_a", 0.0)) != 1.5
        or float(flow_cfg.get("beta_b", 0.0)) != 1.0
        or int(flow_cfg.get("num_inference_steps", 0)) <= 0
    ):
        raise ValueError(
            "V3 Stage-2 requires velocity/Euler Beta(1.5,1.0) FM; only legacy "
            "decoder_action also permits clean_action/clean_prediction"
        )
    repa_cfg = dict(model_cfg.get("repa", {}))
    repa_enabled = bool(repa_cfg.get("enabled", False))
    repa_weight = float(
        dict(cfg.get("training", {})).get("loss_weights", {}).get("repa", 0.0)
    )
    if diffusion_target in {"decoder_action", "raw_action"} and not repa_enabled:
        # Direct-action FM does not need a separate representation-alignment
        # head. If it is disabled, its loss must be disabled as well.
        if repa_weight != 0.0:
            raise ValueError(
                f"V3 {diffusion_target} ablation requires training.loss_weights.repa=0 "
                "when model.repa.enabled=false"
            )
    elif diffusion_target == "decoder_action":
        raise ValueError("V3 decoder_action ablation requires model.repa.enabled=false")
    else:
        expected_repa_target = (
            "clean_normalized_action"
            if diffusion_target == "raw_action"
            else (
                "clean_normalized_action_latent"
                if bool(codec_cfg.get("normalization_enabled", True))
                else "clean_raw_action_latent"
            )
        )
        if not repa_enabled or str(repa_cfg.get("target", "")).lower() != expected_repa_target:
            raise ValueError(f"V3 Stage-2 REPA target must be {expected_repa_target}")

    data_cfg = dict(cfg.get("data", {}))
    if list(data_cfg.get("camera_names", [])) != expected_cameras:
        raise ValueError(
            "V3 Stage-2 data.camera_names must exactly match "
            "model.actor_visual.camera_names"
        )
    if not bool(data_cfg.get("require_explicit_action", False)):
        raise ValueError("V3 Stage-2 requires explicit future action targets")
    shared_state_stats = data_cfg.get("state_statistics_path")
    for entry in data_cfg.get("dataset_paths", []):
        if isinstance(entry, Mapping) and not entry.get("state_statistics_path", shared_state_stats):
            raise ValueError(
                "Every V3 Stage-2 dataset source requires state_statistics_path"
            )
    temporal = normalize_temporal_sampling_config(data_cfg.get("temporal_sampling"))
    if (
        not temporal["enabled"]
        or str(temporal["mode"]) != "video_action_target_fps"
        or float(temporal.get("video_fps", 0.0)) != 4.0
        or float(temporal.get("action_fps", 0.0)) != 30.0
        or int(temporal.get("max_video_frames", 0)) != 2
        or int(temporal.get("window_action_frames", 0)) != 30
        or not bool(temporal.get("causal_visual_context", False))
        or not bool(temporal.get("allow_action_upsampling", False))
    ):
        raise ValueError("V3 Stage-2 requires causal F2@4FPS context and explicit F30@30FPS action resampling")
    loss_weights = dict(cfg.get("training", {}).get("loss_weights", {}))
    active = {key for key, value in loss_weights.items() if float(value) != 0.0}
    permitted = {"flow", "repa", "decode", "smooth", "action_reconstruction"}
    if active - permitted:
        raise ValueError(f"V3 Stage-2 has unsupported losses: {sorted(active - permitted)}")
    if diffusion_target == "decoder_action":
        expected_active = (
            {"action_reconstruction"} if formulation == "clean_action" else {"flow"}
        )
        if active != expected_active:
            raise ValueError(f"V3 decoder_action requires active losses {expected_active}")
    if any(float(value) < 0.0 for value in loss_weights.values()):
        raise ValueError("V3 Stage-2 loss weights must be non-negative")
    if formulation == "clean_action":
        if float(loss_weights.get("action_reconstruction", 0.0)) <= 0.0:
            raise ValueError("V3 clean_action requires action_reconstruction weight > 0")
    elif float(loss_weights.get("flow", 0.0)) <= 0.0:
        raise ValueError("V3 latent Stage-2 requires flow weight > 0")


def validate_experiment_config(cfg: Mapping[str, Any]) -> None:
    experiment = dict(cfg.get("experiment", {}))
    method = experiment.get("method")
    stage = experiment.get("stage")
    if method not in {"baseline_direct_action", "v2_latent_action", "v3_action_representation"}:
        raise ValueError(
            "experiment.method must be baseline_direct_action, v2_latent_action, "
            "or v3_action_representation, "
            f"got {method!r}"
        )
    valid_stages = {
        "stage1_pretrain",
        "stage2_latent_policy",
        "legacy_stage1",
        "legacy_stage2",
        "legacy_stage3",
        "v3_stage1_pretrain",
        "v3_decoder_train",
        "v3_stage2_latent_flow",
    }
    if stage not in valid_stages:
        raise ValueError(f"experiment.stage must be one of {sorted(valid_stages)}, got {stage!r}")

    if method == "v3_action_representation":
        if stage not in {"v3_stage1_pretrain", "v3_decoder_train", "v3_stage2_latent_flow"}:
            raise ValueError(
                "v3_action_representation only supports v3_stage1_pretrain, "
                "v3_decoder_train, or v3_stage2_latent_flow"
            )
        common_cfg = dict(cfg.get("common", {}))
        if int(common_cfg.get("action_dim", 0)) != 324 or int(common_cfg.get("pred_horizon", 0)) != 30:
            raise ValueError("V3 requires common.action_dim=324 and common.pred_horizon=30")
        model_cfg = dict(cfg.get("model", {}))
        if stage == "v3_stage2_latent_flow":
            _validate_v3_stage2_config(cfg)
            return
        v3_cfg = dict(model_cfg.get("v3_encoder", {}))
        visual_cfg = dict(v3_cfg.get("visual", {}))
        action_cfg = dict(v3_cfg.get("action", {}))
        alignment_cfg = dict(v3_cfg.get("alignment", {}))
        loss_weights = dict(cfg.get("training", {}).get("loss_weights", {}))
        siglip_weight = float(loss_weights.get("siglip", 1.0))
        ibot_weight = float(loss_weights.get("ibot", 1.0))
        action_mae_weight = float(loss_weights.get("action_mae", 0.0))
        if stage == "v3_stage1_pretrain":
            if siglip_weight < 0.0 or ibot_weight < 0.0 or action_mae_weight < 0.0:
                raise ValueError("V3 Stage-1 loss weights must be non-negative")
            if siglip_weight == 0.0 and ibot_weight == 0.0 and action_mae_weight == 0.0:
                raise ValueError("V3 Stage-1 requires SigLIP, iBOT, action-MAE, or a combination")
            if siglip_weight not in {0.0, 1.0}:
                raise ValueError("V3 Stage-1 SigLIP coefficient must be 0.0 or 1.0")
        siglip_enabled = stage != "v3_stage1_pretrain" or siglip_weight > 0.0
        if int(action_cfg.get("action_dim", 0)) != 324 or int(action_cfg.get("horizon", 0)) != 30:
            raise ValueError("V3 action encoder requires action_dim=324 and horizon=30")
        if int(action_cfg.get("embed_dim", action_cfg.get("dim", 0))) != 512:
            raise ValueError("V3 action encoder requires embed_dim=512")
        decoder_cfg = dict(model_cfg.get("action_decoder", {}))
        if (
            int(decoder_cfg.get("action_dim", 0)) != 198
            or str(decoder_cfg.get("target_layout", "")).lower() != "bimanual_prefix"
            or int(decoder_cfg.get("source_hand_dim", 0)) != 162
            or int(decoder_cfg.get("output_hand_dim", 0)) != 99
        ):
            raise ValueError(
                "V3 action decoder must output bimanual D198 as the D99 prefix "
                "of each D162 hand"
            )
        if stage == "v3_stage1_pretrain" and action_mae_weight > 0.0:
            action_mae_cfg = dict(v3_cfg.get("action_mae", {}))
            mae_mask_cfg = dict(action_mae_cfg.get("mask", {}))
            mae_decoder_cfg = dict(model_cfg.get("action_mae_decoder", {}))
            if (
                int(mae_decoder_cfg.get("action_dim", 0)) != 324
                or str(mae_decoder_cfg.get("target_layout", "")).lower() != "full"
                or int(mae_decoder_cfg.get("horizon", 0)) != 30
            ):
                raise ValueError(
                    "V3 action-MAE decoder must reconstruct the full D324 action at horizon 30"
                )
            mask_ratio = float(mae_mask_cfg.get("ratio", 0.0))
            if not 0.0 < mask_ratio <= 1.0:
                raise ValueError("V3 action-MAE mask ratio must be in (0, 1]")
            if float(action_mae_cfg.get("velocity_weight", 0.05)) < 0.0:
                raise ValueError("V3 action-MAE velocity_weight must be non-negative")
        if str(action_cfg.get("output_layer", "final")).lower() != "final":
            raise ValueError("V3 Stage-1 action representation must use output_layer=final")
        action_layer_aggregation = dict(action_cfg.get("layer_aggregation", {}))
        action_last_k = int(action_layer_aggregation.get("last_k", 1))
        action_depth = int(action_cfg.get("depth", 0))
        if action_last_k <= 0 or action_last_k > action_depth:
            raise ValueError(
                "V3 action.layer_aggregation.last_k must be in [1, action.depth]"
            )
        if str(action_layer_aggregation.get("mode", "sum")).lower() != "sum":
            raise ValueError("V3 action.layer_aggregation.mode must be 'sum'")
        if str(action_layer_aggregation.get("scale", "mean")).lower() not in {"mean", "sqrt_k"}:
            raise ValueError("V3 action.layer_aggregation.scale must be 'mean' or 'sqrt_k'")
        if str(action_cfg.get("tokenization", "frame")).lower() != "frame" or int(action_cfg.get("t_patch", 1)) != 1:
            raise ValueError("V3 requires frame tokenization with t_patch=1")
        if siglip_enabled and (
            int(alignment_cfg.get("video_dim", 0)) != 1024
            or int(alignment_cfg.get("action_dim", 0)) != 512
        ):
            raise ValueError("V3 asymmetric alignment requires video_dim=1024 and action_dim=512")
        if list(dict(cfg.get("data", {})).get("camera_names", [])) != ["first_person"]:
            raise ValueError("V3 data.camera_names must be exactly [first_person]")
        data_cfg = dict(cfg.get("data", {}))
        temporal = normalize_temporal_sampling_config(data_cfg.get("temporal_sampling"))
        if not temporal["enabled"] or str(temporal["mode"]) != "video_action_target_fps":
            raise ValueError("V3 requires enabled video_action_target_fps temporal sampling")
        required_temporal = (
            float(temporal.get("video_fps", 0.0)) == 4.0
            and float(temporal.get("action_fps", 0.0)) == 30.0
            and int(temporal.get("max_video_frames", 0)) == 4
            and int(temporal.get("window_action_frames", 0)) == 30
            and float(temporal.get("window_duration_seconds", 0.0)) == 1.0
        )
        if not required_temporal:
            raise ValueError("V3 requires a 1.0s window with 4 FPS/F4 video and 30 FPS/F30 action")
        if resolve_action_normalizer_representation(data_cfg) != "absolute_d324":
            raise ValueError("V3 requires data.action_normalizer.representation=absolute_d324")
        if not bool(data_cfg.get("require_explicit_action", False)):
            raise ValueError("V3 requires data.require_explicit_action=true")
        source = str(visual_cfg.get("feature_source", "raw_video"))
        if (
            stage == "v3_stage1_pretrain"
            and siglip_enabled
            and not bool(data_cfg.get("load_visual", True))
        ):
            raise ValueError("V3 SigLIP training requires data.load_visual=true")
        if siglip_enabled and source not in {"raw_video", "precomputed", "dense_cache"}:
            raise ValueError("V3 visual feature_source must be raw_video, precomputed, or dense_cache")
        if stage == "v3_stage1_pretrain" and siglip_enabled and source == "raw_video" and not bool(visual_cfg.get("allow_missing_weights", False)):
            weights_path = visual_cfg.get("weights_path")
            if not weights_path or not Path(weights_path).expanduser().exists():
                raise FileNotFoundError(f"V3 V-JEPA weights do not exist: {weights_path!r}")
        if stage == "v3_stage1_pretrain" and siglip_enabled and source != "raw_video":
            cache_cfg = dict(data_cfg.get("visual_feature_cache", {}))
            shard_cfg = dict(data_cfg.get("sharded_records", {}))
            sharded_enabled = bool(shard_cfg.get("enabled", False))
            if sharded_enabled and not (shard_cfg.get("root") or shard_cfg.get("sources")):
                raise ValueError(
                    "V3 sharded records require data.sharded_records.root or sources"
                )
            if not sharded_enabled and (
                not bool(cache_cfg.get("enabled", False))
                or str(cache_cfg.get("format", "")).lower() != "dense"
            ):
                raise ValueError("V3 precomputed visual features require enabled dense cache")
        if stage != "v3_stage1_pretrain" and siglip_weight != 1.0:
            raise ValueError("V3 Stage-1 fixes the SigLIP coefficient to 1.0")
        forbidden = {"action_rec", "visual_rec", "visual_pred", "vam", "flow", "decode", "repa"}
        active_forbidden = sorted(key for key in forbidden if float(loss_weights.get(key, 0.0)) != 0.0)
        if stage == "v3_stage1_pretrain" and active_forbidden:
            raise ValueError(f"V3 Stage-1 forbids additional losses: {active_forbidden}")
        if stage == "v3_decoder_train":
            decoder_noise_cfg = dict(cfg.get("training", {}).get("decoder_latent_noise", {}))
            if not bool(decoder_noise_cfg.get("enabled", False)):
                raise ValueError("V3 decoder training requires decoder_latent_noise.enabled=true")
            if str(decoder_noise_cfg.get("normalization", "")).lower() != "feature_stats":
                raise ValueError("V3 decoder latent noise requires normalization=feature_stats")
            if str(decoder_noise_cfg.get("distribution", "")).lower() != "uniform":
                raise ValueError("V3 decoder latent noise requires distribution=uniform")
            if float(decoder_noise_cfg.get("tau", 0.0)) <= 0.0:
                raise ValueError("V3 decoder latent noise tau must be > 0")
            clean_probability = float(decoder_noise_cfg.get("clean_probability", -1.0))
            if not 0.0 < clean_probability < 1.0:
                raise ValueError("V3 decoder latent noise clean_probability must be in (0, 1)")
            if int(decoder_noise_cfg.get("warmup_steps", -1)) < 0:
                raise ValueError("V3 decoder latent noise warmup_steps must be >= 0")
            if float(decoder_noise_cfg.get("eps", 0.0)) <= 0.0:
                raise ValueError("V3 decoder latent noise eps must be > 0")
        return

    if method == "v2_latent_action":
        actor_conditioning_mode = _normalize_actor_conditioning_mode(
            experiment.get("actor_conditioning_mode", "encoded_actor")
        )
        intent_conditioning_mode = _normalize_intent_conditioning_mode(
            experiment.get("intent_conditioning_mode", "demo")
        )
        model_cfg = dict(cfg.get("model", {}))
        policy_variant = str(experiment.get("policy_variant", "latent_dit"))
        if policy_variant not in {
            "latent_dit",
            "native44_intent_actor_dp_t",
            "native_observation_latent_dit",
        }:
            raise ValueError(
                "experiment.policy_variant must be 'latent_dit', "
                "'native44_intent_actor_dp_t', or 'native_observation_latent_dit', "
                f"got {policy_variant!r}"
            )
        if policy_variant == "native44_intent_actor_dp_t":
            native_cfg = dict(model_cfg.get("native_action_diffusion", {}))
            if int(native_cfg.get("action_dim", 0)) != 44:
                raise ValueError("native44_intent_actor_dp_t requires action_dim=44")
            if int(native_cfg.get("prediction_horizon", 0)) <= 0:
                raise ValueError("native44_intent_actor_dp_t requires prediction_horizon > 0")
        if intent_conditioning_mode == "task_id":
            if stage != "stage2_latent_policy":
                raise ValueError("task-ID intent conditioning is only supported for stage2_latent_policy")
            task_cfg = dict(model_cfg.get("task_id_conditioning", {}))
            task_ids = [str(task_id).strip() for task_id in task_cfg.get("task_ids", [])]
            if not task_ids or any(not task_id for task_id in task_ids):
                raise ValueError(
                    "model.task_id_conditioning.task_ids must contain at least one non-empty task ID"
                )
            if len(set(task_ids)) != len(task_ids):
                raise ValueError("model.task_id_conditioning.task_ids must be unique")
            if int(task_cfg.get("num_tokens", 1)) <= 0:
                raise ValueError("model.task_id_conditioning.num_tokens must be > 0")
        intent_encoder_cfg = dict(model_cfg.get("intent_encoder", {}))
        encoder_structure = intent_encoder_cfg.get(
            "structure",
            model_cfg.get("encoder_structure", "dinov3_action_decoder"),
        )
        if encoder_structure not in {"dinov3_action_decoder", "vjepa2_masked_video", "vjepa2_action_query"}:
            raise ValueError(
                "v2 encoder_structure must be 'dinov3_action_decoder', "
                f"'vjepa2_masked_video' or 'vjepa2_action_query', got {encoder_structure!r}"
            )
        visual_cfg = dict(intent_encoder_cfg.get("visual_encoder", {}))
        visual_type = visual_cfg.get("type", "dinov3")
        if visual_type not in {"dinov3", "vjepa2_1"}:
            raise ValueError(f"Unsupported v2 visual encoder type: {visual_type!r}")
        if encoder_structure == "dinov3_action_decoder" and visual_type != "dinov3":
            raise ValueError("dinov3_action_decoder requires model.intent_encoder.visual_encoder.type: dinov3")
        if encoder_structure in {"vjepa2_masked_video", "vjepa2_action_query"} and visual_type != "vjepa2_1":
            raise ValueError(f"{encoder_structure} requires model.intent_encoder.visual_encoder.type: vjepa2_1")
        layer_aggregation_cfg = dict(visual_cfg.get("layer_aggregation", {}))
        if bool(layer_aggregation_cfg.get("enabled", False)):
            last_k = int(layer_aggregation_cfg.get("last_k", 1))
            if last_k <= 0:
                raise ValueError("model.intent_encoder.visual_encoder.layer_aggregation.last_k must be > 0")
            mode = str(layer_aggregation_cfg.get("mode", "sum")).lower()
            if mode != "sum":
                raise ValueError("model.intent_encoder.visual_encoder.layer_aggregation.mode must be 'sum'")
            scale = str(layer_aggregation_cfg.get("scale", "mean")).lower()
            if scale not in {"mean", "sqrt_k"}:
                raise ValueError(
                    "model.intent_encoder.visual_encoder.layer_aggregation.scale must be "
                    "'mean' or 'sqrt_k'"
                )
        fusion_cfg = dict(intent_encoder_cfg.get("fusion", {}))
        fusion_type = fusion_cfg.get("type", "cross_attention")
        shared_fusion_types = {"shared_query_cross_attention", "source_balanced_shared_query"}
        if fusion_type not in {"cross_attention", "action_query_cross_attention", *shared_fusion_types}:
            raise ValueError(
                "model.intent_encoder.fusion.type must be 'cross_attention', "
                "'action_query_cross_attention', 'shared_query_cross_attention', or 'source_balanced_shared_query', "
                f"got {fusion_type!r}"
            )
        if encoder_structure == "vjepa2_action_query" and fusion_type != "action_query_cross_attention":
            raise ValueError("vjepa2_action_query requires fusion.type: action_query_cross_attention")
        dit_cfg = dict(model_cfg.get("latent_dit_policy", {}))
        _normalize_dit_proprio_conditioning(dit_cfg.get("proprio_conditioning", "current"))
        action_generator_cfg = dict(model_cfg.get("action_generator", {}))
        action_generation_space = _normalize_action_generation_space(
            action_generator_cfg.get("predict_space", "latent")
        )
        if (
            action_generation_space == "latent"
            and stage in {"stage1_pretrain", "stage2_latent_policy"}
            and fusion_type in shared_fusion_types
            and "policy_tokens" in dit_cfg
        ):
            num_shared_queries = int(fusion_cfg.get("num_shared_queries", 32))
            configured_policy_tokens = dit_cfg["policy_tokens"]
            policy_tokens = (
                num_shared_queries
                if str(configured_policy_tokens).strip().lower() == "auto"
                else int(configured_policy_tokens)
            )
            if policy_tokens != num_shared_queries:
                raise ValueError(
                    "shared-query v2 config requires "
                    "model.latent_dit_policy.policy_tokens == "
                    "model.intent_encoder.fusion.num_shared_queries; "
                    f"got policy_tokens={policy_tokens}, num_shared_queries={num_shared_queries}"
                )
        training_cfg = dict(cfg.get("training", {}))
        branch_cfg = dict(
            training_cfg.get(
                "stage1_reconstruction_mask_schedule",
                training_cfg.get("stage1_branch_schedule", {}),
            )
        )
        if branch_cfg:
            if str(branch_cfg.get("unit", "batch")) != "batch":
                raise ValueError("training.stage1_reconstruction_mask_schedule.unit 仅支持 batch")
            if str(branch_cfg.get("mode", "quota_shuffle")) != "quota_shuffle":
                raise ValueError("training.stage1_reconstruction_mask_schedule.mode 仅支持 quota_shuffle")
            if int(branch_cfg.get("window_steps", 100)) <= 0:
                raise ValueError("training.stage1_reconstruction_mask_schedule.window_steps 必须大于 0")
            probabilities = dict(branch_cfg.get("probabilities", {}))
            values = [float(probabilities.get(name, 0.0)) for name in ("partial", "clean", "video_only")]
            if any(value < 0 for value in values) or abs(sum(values) - 1.0) > 1e-6:
                raise ValueError("Stage-1 partial/clean/video_only 分支概率必须非负且总和为 1")
            mask_ratios = dict(branch_cfg.get("mask_ratios", {}))
            if any(not 0.0 <= float(value) <= 1.0 for value in mask_ratios.values()):
                raise ValueError("Stage-1 重建 mask ratio 必须位于 [0, 1]")
        feature_source = visual_cfg.get("feature_source", "precomputed")
        if feature_source not in {"precomputed", "raw_video"}:
            raise ValueError(
                "model.intent_encoder.visual_encoder.feature_source must be "
                f"'precomputed' or 'raw_video', got {feature_source!r}"
            )
        allow_missing_weights = bool(visual_cfg.get("allow_missing_weights", False))
        if visual_type == "vjepa2_1" and feature_source == "raw_video" and not allow_missing_weights:
            weights_path = visual_cfg.get("weights_path")
            if not weights_path or not Path(weights_path).exists():
                raise FileNotFoundError(
                    "V-JEPA 2.1 requested, but model.intent_encoder.visual_encoder.weights_path "
                    "does not exist. Set allow_missing_weights: true while preparing the checkpoint, "
                    "or set feature_source: precomputed to consume cached features."
                )
        data_cfg = dict(cfg.get("data", {}))
        if stage == "stage1_pretrain":
            normalizer_representation = resolve_action_normalizer_representation(data_cfg)
            if normalizer_representation not in {
                "absolute_d324", "dexjoco_native44", "universal_raw52_v1"
            }:
                raise ValueError(
                    f"v2 {stage} data.action_normalizer.representation only supports "
                    "absolute_d324, dexjoco_native44, or universal_raw52_v1"
                )
            if normalizer_representation == "universal_raw52_v1":
                common_cfg = dict(cfg.get("common", {}))
                if int(common_cfg.get("action_dim", 0)) != 52:
                    raise ValueError("universal_raw52_v1 Stage-1 requires common.action_dim=52")
                if int(common_cfg.get("pred_horizon", 0)) != 30:
                    raise ValueError("universal_raw52_v1 Stage-1 requires common.pred_horizon=30")
                if str(data_cfg.get("dataset_variant", "")) != "universal_raw52_action_blocks":
                    raise ValueError(
                        "universal_raw52_v1 Stage-1 requires "
                        "data.dataset_variant=universal_raw52_action_blocks"
                    )
            if normalizer_representation == "dexjoco_native44":
                common_cfg = dict(cfg.get("common", {}))
                if int(common_cfg.get("action_dim", 0)) != 44:
                    raise ValueError("dexjoco_native44 Stage-1 requires common.action_dim=44")
                if int(common_cfg.get("pred_horizon", 0)) != 30:
                    raise ValueError("dexjoco_native44 Stage-1 requires common.pred_horizon=30")
                if str(data_cfg.get("dataset_variant", "")) != "dexjoco_native44_action_blocks":
                    raise ValueError(
                        "dexjoco_native44 Stage-1 requires "
                        "data.dataset_variant=dexjoco_native44_action_blocks"
                    )
                temporal = normalize_temporal_sampling_config(data_cfg.get("temporal_sampling"))
                if (
                    not temporal["enabled"]
                    or int(temporal.get("window_action_frames", 0)) != 30
                    or float(temporal.get("action_fps", 0.0)) != 30.0
                    or int(temporal.get("max_video_frames", 0)) != 4
                    or float(temporal.get("video_fps", 0.0)) != 4.0
                ):
                    raise ValueError(
                        "dexjoco_native44 Stage-1 requires a 30-step/30-Hz action window "
                        "paired with 4 video frames at 4 Hz"
                    )
                action_cfg = dict(intent_encoder_cfg.get("action_encoder", {}))
                if (
                    int(action_cfg.get("action_dim", 0)) != 44
                    or int(action_cfg.get("t_patch", 0)) != 1
                    or str(action_cfg.get("grouping", "")).lower()
                    != "native44_anatomical"
                ):
                    raise ValueError(
                        "dexjoco_native44 Stage-1 requires anatomical parts fused into "
                        "one token per step (action_dim=44, grouping=native44_anatomical, "
                        "t_patch=1)"
                    )
                bottleneck_cfg = dict(model_cfg.get("latent_bottleneck", {}))
                if not bool(bottleneck_cfg.get("enabled", False)) or int(
                    bottleneck_cfg.get("output_dim", 0)
                ) != 128:
                    raise ValueError(
                        "dexjoco_native44 Stage-1 requires an enabled 128-D latent bottleneck"
                    )
        if stage == "stage2_latent_policy":
            normalizer_representation = resolve_action_normalizer_representation(data_cfg)
            rtc_cfg = dict(training_cfg.get("rtc", {}))
            model_rtc_cfg = dict(dit_cfg.get("rtc", {}))
            if bool(rtc_cfg.get("enabled", False)):
                if action_generation_space != "latent":
                    raise ValueError("training.rtc requires latent action generation")
                delay_kind = str(rtc_cfg.get("delay_distribution", {}).get("kind", "uniform_integer"))
                if delay_kind != "uniform_integer":
                    raise ValueError("training.rtc currently supports delay_distribution.kind=uniform_integer only")
                max_delay = int(rtc_cfg.get("delay_distribution", {}).get("max_policy_steps", 12))
                min_delay = int(rtc_cfg.get("delay_distribution", {}).get("min_policy_steps", 0))
                if min_delay < 0 or min_delay > 12 or max_delay < min_delay or max_delay > 12:
                    raise ValueError("training.rtc delay max_policy_steps must be in [0, 12]")
                if not bool(model_rtc_cfg.get("prefix_conditioning", False)):
                    raise ValueError("training.rtc requires model.latent_dit_policy.rtc.prefix_conditioning=true")
                if str(rtc_cfg.get("loss_scope", "postfix_only")) != "postfix_only":
                    raise ValueError("training.rtc currently supports loss_scope=postfix_only only")
                if str(rtc_cfg.get("token_alignment", "full_tpatch_only")) != "full_tpatch_only":
                    raise ValueError("training.rtc currently supports token_alignment=full_tpatch_only only")
                if not bool(rtc_cfg.get("prefix_clean", True)):
                    raise ValueError("training.rtc currently requires prefix_clean=true")
                if str(rtc_cfg.get("prefix_latent_source", "")) != "action_only_known_prefix_v1":
                    raise ValueError(
                        "training.rtc requires prefix_latent_source=action_only_known_prefix_v1 "
                        "to prevent future visual/action leakage"
                    )
                if str(dit_cfg.get("action_position_encoding", "legacy_linear_rope")).lower() != "factorized_temporal_rope_group_embedding":
                    raise ValueError(
                        "training.rtc requires factorized_temporal_rope_group_embedding so delay masks map to t_patch tokens"
                    )
                prefix_flow_time = float(rtc_cfg.get("prefix_flow_time", 1.0))
                if abs(prefix_flow_time - 1.0) > 1e-8:
                    raise ValueError("training.rtc with prefix_clean=true requires prefix_flow_time=1.0")
            enable_repa = bool(dit_cfg.get("enable_repa", False))
            if enable_repa:
                dit_depth = int(dit_cfg.get("depth", 8))
                repa_layer_depth = int(dit_cfg.get("repa_layer_depth", 4))
                if not 1 <= repa_layer_depth <= dit_depth:
                    raise ValueError(
                        "model.latent_dit_policy.repa_layer_depth must be within the DiT blocks; "
                        f"got repa_layer_depth={repa_layer_depth}, depth={dit_depth}"
                    )
                flow_prediction = str(
                    dict(model_cfg.get("flow_matching", {})).get("prediction", "velocity")
                ).lower()
                if flow_prediction != "x":
                    raise ValueError(
                        "REPA requires model.flow_matching.prediction: x; "
                        f"got {flow_prediction!r}"
                    )
                if action_generation_space != "latent":
                    raise ValueError(
                        "REPA is only supported for the fused-latent Stage-2 route; "
                        f"got predict_space={action_generation_space!r}"
                    )
                repa_weight = float(dict(training_cfg.get("loss_weights", {})).get("repa", 0.5))
                if repa_weight <= 0.0:
                    raise ValueError("REPA training requires training.loss_weights.repa > 0")

            ig_cfg = dict(dict(cfg.get("guidance", {})).get("ig", {}))
            ig_scale = float(ig_cfg.get("scale", 1.0))
            ig_t_min = float(ig_cfg.get("t_min", 0.0))
            ig_t_max = float(ig_cfg.get("t_max", 0.9))
            if ig_scale < 1.0:
                raise ValueError(f"guidance.ig.scale must be >= 1.0, got {ig_scale}")
            if not 0.0 <= ig_t_min < ig_t_max <= 1.0:
                raise ValueError(
                    "guidance.ig requires 0.0 <= t_min < t_max <= 1.0, "
                    f"got t_min={ig_t_min}, t_max={ig_t_max}"
                )
            if ig_scale > 1.0 and not enable_repa:
                raise ValueError(
                    "REPA guidance scale > 1 requires model.latent_dit_policy.enable_repa: true"
                )

            target_mode = resolve_future_wrist_target_mode(
                data_cfg.get("future_wrist_target_mode", "absolute")
            )
            expected_target_mode = {
                "absolute_d324": "absolute",
                "relative_to_anchor": "residual_to_actor",
                "camera_delta_d324_v1": "camera_delta",
                "dexjoco_native44": "absolute",
            }[normalizer_representation]
            if target_mode != expected_target_mode and normalizer_representation == "relative_to_anchor":
                raise ValueError(
                    "action_normalizer.representation relative_to_anchor is not absolute_d324; "
                    "data.future_wrist_target_mode must be residual_to_actor"
                )
            if target_mode != expected_target_mode:
                raise ValueError(
                    "Stage-2 action representation 与 future target 不匹配："
                    f"{normalizer_representation} 要求 "
                    f"data.future_wrist_target_mode={expected_target_mode}"
                )
            actor_history_frames = int(data_cfg.get("actor_history_frames", 2))
            if actor_history_frames < 0:
                raise ValueError("data.actor_history_frames must be >= 0")
            if (
                not bool(data_cfg.get("load_target_visual", True))
                and action_generation_space != "normalized_action"
            ):
                raise ValueError(
                    "data.load_target_visual=false is only supported when "
                    "model.action_generator.predict_space=normalized_action"
                )
            visual_cache_cfg = dict(data_cfg.get("visual_feature_cache", {}))
            visual_cache_enabled = bool(visual_cache_cfg.get("enabled", False))
            if actor_conditioning_mode == "direct_proprio_current_image":
                if feature_source == "precomputed" and not visual_cache_enabled:
                    raise ValueError(
                        "direct_proprio_current_image with visual_encoder.feature_source=precomputed "
                        "requires data.visual_feature_cache.enabled=true"
                    )
                if feature_source == "raw_video" and visual_cache_enabled:
                    raise ValueError(
                        "direct_proprio_current_image with visual_encoder.feature_source=raw_video "
                        "conflicts with data.visual_feature_cache.enabled=true; "
                        "choose one visual source explicitly"
                    )
            stage1_cache_cfg = dict(data_cfg.get("stage1_latent_cache", {}))
            if (
                actor_conditioning_mode == "direct_proprio_current_image"
                and bool(stage1_cache_cfg.get("enabled", False))
                and bool(stage1_cache_cfg.get("use_windows", True))
            ):
                raise ValueError(
                    "direct_proprio_current_image requires actor visual history, but "
                    "data.stage1_latent_cache.use_windows=true only provides actor fused tokens. "
                    "Set data.stage1_latent_cache.use_windows=false; the configured intent cache "
                    "can remain enabled."
                )
            if action_generation_space == "normalized_action":
                pred_horizon = int(dict(cfg.get("common", {})).get("pred_horizon", 50))
                configured_policy_tokens = dit_cfg.get("policy_tokens", "auto")
                if str(configured_policy_tokens).strip().lower() != "auto":
                    if int(configured_policy_tokens) != pred_horizon:
                        raise ValueError(
                            "normalized_action generation requires "
                            "model.latent_dit_policy.policy_tokens == common.pred_horizon"
                        )
                loss_weights = dict(training_cfg.get("loss_weights", {}))
                if float(loss_weights.get("flow", 1.0)) <= 0.0:
                    raise ValueError(
                        "normalized_action generation requires training.loss_weights.flow > 0; "
                        "flow loss is the direct supervision in action space"
                    )
                for key in ("decode", "sample_decode"):
                    if float(loss_weights.get(key, 0.0)) != 0.0:
                        raise ValueError(
                            "normalized_action generation bypasses the action decoder; "
                            f"set training.loss_weights.{key}=0"
                        )
                stage2_training_cfg = dict(training_cfg.get("stage2", {}))
                if bool(stage2_training_cfg.get("train_decoder_last_layers", False)):
                    raise ValueError(
                        "normalized_action generation bypasses the action decoder; "
                        "set training.stage2.train_decoder_last_layers=false"
                    )
        temporal_cfg = normalize_temporal_sampling_config(data_cfg.get("temporal_sampling"))
        sequence_packing_cfg = dict(data_cfg.get("sequence_packing", {}))
        packing_enabled = bool(sequence_packing_cfg.get("enabled", False))
        if packing_enabled and not temporal_cfg["enabled"]:
            raise ValueError(
                "data.sequence_packing.enabled requires data.temporal_sampling.enabled"
            )
        if packing_enabled:
            packing_sampler = str(sequence_packing_cfg.get("sampler", "padded_budget_pack")).lower()
            if packing_sampler not in {"padded_budget", "padded_budget_pack", "fixed_frame_budget"}:
                raise ValueError(
                    "data.sequence_packing.sampler only supports 'padded_budget_pack' "
                    f"for the v2 padding-budget loader, got {packing_sampler!r}"
                )
        accumulation_mixing_cfg = dict(data_cfg.get("accumulation_mixing", {}))
        if bool(accumulation_mixing_cfg.get("enabled", False)):
            length_bins = int(accumulation_mixing_cfg.get("length_bins", 2))
            if length_bins < 1:
                raise ValueError("data.accumulation_mixing.length_bins must be >= 1")
            balance_keys = accumulation_mixing_cfg.get("balance_keys", ["dataset_name", "task_id"])
            if not isinstance(balance_keys, (list, tuple)):
                raise ValueError("data.accumulation_mixing.balance_keys must be a list")


def build_model_from_config(cfg: Mapping[str, Any]):
    """Build either the baseline runner or the v2 runner from one config."""
    validate_experiment_config(cfg)
    experiment = dict(cfg.get("experiment", {}))
    if experiment["method"] == "v3_action_representation":
        if experiment.get("stage") == "v3_stage2_latent_flow":
            return V3Stage2Runner(cfg)
        return DexterousMappingV3Runner(cfg)
    if experiment["method"] == "v2_latent_action":
        if experiment.get("policy_variant") == "native44_intent_actor_dp_t":
            return DexJoCoIntentActorDiffusionTransformerPolicy(cfg)
        if experiment.get("policy_variant") == "native_observation_latent_dit":
            return DexJoCoNativeObservationLatentPolicy(cfg)
        return DexterousMappingV2Runner(cfg)

    model_cfg = dict(cfg.get("model", {}))
    common_cfg = dict(cfg.get("common", {}))
    return DexterousMappingRunner(
        action_dim=int(common_cfg.get("action_dim", 324)),
        pred_horizon=int(common_cfg.get("pred_horizon", 50)),
        config=model_cfg,
        vision_dim=int(model_cfg.get("vision_dim", 768)),
        intent_cond_len=int(model_cfg.get("intent_cond_len", 32)),
        vision_cond_len=int(model_cfg.get("vision_cond_len", 196)),
        proprio_dim=int(model_cfg.get("proprio_dim", 324)),
    )
