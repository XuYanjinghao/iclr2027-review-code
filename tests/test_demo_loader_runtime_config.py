from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent))

from infer.policy.demo_loader import (  # noqa: E402
    LoadedDemo,
    _directory_demo_spec,
    _validate_lerobot_sample,
    _with_requested_task_filter,
)
from infer.policy.base import PolicyObservation  # noqa: E402
from infer.policy.v2_stage2 import (  # noqa: E402
    V2Stage2PolicyBackend,
    _raw_visual_history_layout,
    _require_checkpoint_normalizer_metadata,
    _resolve_stats_path,
    _runtime_model_config,
    _sample_step_history,
    _validate_visual_source,
)
from dex_runtime.windows_local.local_policy_client import DEFAULT_STATS  # noqa: E402
from dataset.action_preprocessing import (  # noqa: E402
    action_normalizer_metadata,
    legacy_action_normalizer_fingerprint_v1,
)
from dataset.stage2_cross_dataset import Stage2CrossCombinationDataset  # noqa: E402
from train.common.config import load_config  # noqa: E402


def test_demo_loader_accepts_dataset_prefixed_task_id_for_runtime_raw_task() -> None:
    sample = {
        "raw_task_id": "processed_data/pinch_tongs",
        "intent_action": torch.ones(2, 324),
        "intent_valid_mask": torch.ones(2, 324),
        "intent_vision_features": torch.ones(2, 3, 8, 8),
    }

    _validate_lerobot_sample(sample, requested_task_id="pinch_tongs")


def test_directory_demo_spec_leaves_split_to_checkpoint_pair_mode(tmp_path: Path) -> None:
    task_path = tmp_path / "hammer_nail"
    (task_path / "data").mkdir(parents=True)
    (task_path / "videos").mkdir()
    (task_path / "meta").mkdir()
    (task_path / "meta" / "info.json").touch()

    spec = _directory_demo_spec(tmp_path, "hammer_nail")

    assert "split" not in spec
    assert spec["sample_idx"] == 0
    assert spec["task_filter"] == ["hammer_nail"]


def test_runtime_demo_loads_intent_without_constructing_actor_window() -> None:
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)
    dataset.combinations = [
        {
            "intent_ep_idx": 0,
            "actor_ep_idx": 1,
            "actor_start_idx": 6,
            "task_id": "water_plant",
            "pair_type": "H_H",
        }
    ]
    dataset.episodes = [
        {"raw_task_id": "water_plant", "robot_id": "dexhand"},
        {"raw_task_id": "water_plant", "robot_id": "dexhand"},
    ]
    dataset._load_intent_episode = lambda ep_idx: {
        "vision": torch.ones(2, 3, 8, 8),
        "vision_attention_mask": torch.ones(2, dtype=torch.bool),
        "camera_valid_mask": torch.ones(1, dtype=torch.bool),
        "action": torch.ones(4, 324),
        "raw_action_abs": torch.ones(4, 324),
        "action_rel": torch.ones(4, 324),
        "anchor_state": torch.ones(324),
        "valid_mask": torch.ones(4, 324),
    }
    dataset._load_actor_episode = lambda *args, **kwargs: pytest.fail(
        "runtime demo loading must not construct an actor window"
    )

    sample = dataset.load_intent_sample(0)

    assert sample["intent_action"].shape == (4, 324)
    assert sample["raw_task_id"] == "water_plant"
    assert sample["actor_start_idx"] == 6
    _validate_lerobot_sample(sample, requested_task_id="water_plant")


def test_task_id_runtime_intent_bypasses_demo_encoder() -> None:
    class FakeTaskPromptModel:
        intent_conditioning_mode = "task_id"

        def encode_task_id_condition(self, task_ids, *, batch_size, device, dtype):
            assert task_ids == ["pick_bucket"]
            assert batch_size == 1
            return torch.ones(1, 1, 4, device=device, dtype=dtype), None

    backend = V2Stage2PolicyBackend.__new__(V2Stage2PolicyBackend)
    backend.model = FakeTaskPromptModel()
    backend.device = torch.device("cpu")
    demo = LoadedDemo(
        intent_vision_features=torch.empty(0),
        intent_action=torch.empty(0, 324),
        intent_valid_mask=None,
        metadata={"raw_task_id": "pick_bucket"},
    )

    tokens = backend._encode_intent(demo)

    assert tokens.shape == (1, 1, 4)


def test_runtime_demo_task_filter_overrides_training_source_filters() -> None:
    sources = [
        {
            "name": "DexJoCo-DexHand",
            "task_filter": ["click_mouse", "pinch_tongs"],
            "dataset_paths": [
                {
                    "path": "processed_data",
                    "task_filter": ["click_mouse", "pinch_tongs"],
                }
            ],
        }
    ]

    resolved = _with_requested_task_filter(sources, ["pinch_tongs"])

    assert resolved[0]["task_filter"] == ["pinch_tongs"]
    assert resolved[0]["dataset_paths"][0]["task_filter"] == ["pinch_tongs"]


def test_raw_video_policy_config_disables_stage1_latent_cache() -> None:
    repo_root = Path(__file__).parent.parent
    cfg = load_config(repo_root / "infer" / "configs" / "v2_stage2_direct_state_latent_space_raw_video.yaml")

    assert cfg["model"]["intent_encoder"]["visual_encoder"]["feature_source"] == "raw_video"
    assert cfg["data"]["stage1_latent_cache"]["enabled"] is False
    assert cfg["simulation"] == {
        "runner_mode": "v2_stage2",
        "visual_mode": "rgb",
        "rgb_key": "model",
    }


def test_encoded_repa_inference_config_keeps_guidance_separate() -> None:
    repo_root = Path(__file__).parent.parent
    cfg = load_config(
        repo_root
        / "infer"
        / "configs"
        / "v2_stage2_encoded_state_latent_space_REPA_raw_video.yaml"
    )

    assert cfg["experiment"]["actor_conditioning_mode"] == "encoded_actor"
    assert cfg["model"]["latent_dit_policy"]["enable_repa"] is True
    assert cfg["model"]["latent_dit_policy"]["repa_layer_depth"] == 4
    assert cfg["guidance"]["ig"] == {"scale": 1.0, "t_min": 0.0, "t_max": 0.9}
    assert cfg["model"]["intent_encoder"]["visual_encoder"]["feature_source"] == "raw_video"


def test_fixed_intent_inference_config_keeps_training_pairing() -> None:
    repo_root = Path(__file__).parent.parent
    training_cfg = load_config(
        repo_root
        / "configs"
        / "v2_stage2_encoded_state_latent_space_REPA_h50_fixed_intent_branch.yaml"
    )
    cfg = load_config(
        repo_root
        / "infer"
        / "configs"
        / "v2_stage2_encoded_state_latent_space_REPA_h50_fixed_intent_branch_raw_video.yaml"
    )

    assert cfg["data"]["mixing"]["pair_mode"] == "actor_window_fixed_intent"
    assert cfg["model"]["intent_encoder"]["visual_encoder"]["feature_source"] == "raw_video"
    assert cfg["data"]["visual_feature_cache"]["enabled"] is False
    assert cfg["data"]["stage1_latent_cache"]["enabled"] is False
    resolved = _runtime_model_config(cfg, training_cfg)
    assert resolved["data"]["mixing"]["pair_mode"] == "actor_window_fixed_intent"


def test_fixed_intent_demo_pairing_cannot_be_overridden() -> None:
    data_cfg = {"mixing": {"pair_mode": "actor_window_fixed_intent"}}

    assert _resolve_demo_pair_mode({}, data_cfg) == "actor_window_fixed_intent"
    assert _resolve_demo_pair_mode({"pair_mode": "fixed_intent"}, data_cfg) == "actor_window_fixed_intent"
    with pytest.raises(ValueError, match="requires actor_window_fixed_intent"):
        _resolve_demo_pair_mode({"pair_mode": "actor_window_random_intent"}, data_cfg)


def test_runtime_raw_video_history_matches_cached_tubelet_tokens() -> None:
    frame_count, stride, span = _raw_visual_history_layout(
        actor_history_length=2,
        tubelet_size=2,
        action_fps=20.0,
        video_fps=2.0,
    )

    assert (frame_count, stride, span) == (4, 10, 31)

    rows = np.arange(31, dtype=np.float32).reshape(31, 1)
    selected, valid = _sample_step_history(
        rows,
        current_step=30,
        desired_steps=[0, 10, 20, 30],
        fallback=rows[-1],
        row_steps=np.arange(31),
    )
    assert selected[:, 0].tolist() == [0.0, 10.0, 20.0, 30.0]
    assert valid.tolist() == [True, True, True, True]


def test_runtime_proprio_history_requires_exact_adjacent_control_steps() -> None:
    rows = np.asarray([[0.0], [4.0]], dtype=np.float32)
    selected, valid = _sample_step_history(
        rows,
        current_step=4,
        desired_steps=[3, 4],
        fallback=rows[-1],
        row_steps=np.asarray([0, 4]),
    )

    assert selected[:, 0].tolist() == [0.0, 4.0]
    assert valid.tolist() == [False, True]


def test_runtime_raw_rgb_backend_selects_four_video_rate_frames() -> None:
    backend = V2Stage2PolicyBackend.__new__(V2Stage2PolicyBackend)
    backend.device = torch.device("cpu")
    backend.model = SimpleNamespace(
        visual_encoder_cfg={"repo_path": "vjepa2", "weights_path": "vjepa.pt"}
    )
    backend.actor_history_frames = 1
    backend.actor_history_length = 2
    backend.raw_visual_history_length = 4
    backend.raw_visual_frame_stride = 10

    history = np.zeros((31, 8, 8, 3), dtype=np.uint8)
    for step in range(31):
        history[step].fill(step)
    observation = PolicyObservation(
        robot_id="dexhand",
        platform_id="test",
        step=30,
        proprio=np.zeros(324, dtype=np.float32),
        image_rgb=history[-1],
        image_rgb_history=history,
        history_valid_mask=np.ones(31, dtype=bool),
        history_steps=np.arange(31, dtype=np.int64),
    )

    visual, mask, camera_mask = backend._actor_visual_from_observation(observation)

    assert visual.shape == (1, 4, 3, 8, 8)
    assert visual[:, :, 0, 0, 0].tolist() == [[0, 10, 20, 30]]
    assert mask.tolist() == [[True, True, True, True]]
    assert camera_mask is None


@pytest.mark.parametrize(
    ("config_name", "actor_mode", "encoder_structure", "generation_space"),
    [
        (
            "v2_stage2_direct_state_latent_space_raw_video.yaml",
            "direct_proprio_current_image",
            "vjepa2_action_query",
            "latent",
        ),
        (
            "v2_stage2_encoded_state_latent_space_raw_video.yaml",
            "encoded_actor",
            "vjepa2_action_query",
            "latent",
        ),
        (
            "v2_stage2_direct_state_action_space_raw_video.yaml",
            "direct_proprio_current_image",
            "vjepa2_action_query",
            "normalized_action",
        ),
        (
            "v2_stage2_legacy_masked_video_raw_video.yaml",
            "encoded_actor",
            "vjepa2_masked_video",
            "latent",
        ),
    ],
)
def test_runtime_profiles_select_training_architecture(
    config_name: str,
    actor_mode: str,
    encoder_structure: str,
    generation_space: str,
) -> None:
    repo_root = Path(__file__).parent.parent
    cfg = load_config(repo_root / "infer" / "configs" / config_name)

    assert cfg["experiment"]["actor_conditioning_mode"] == actor_mode
    assert cfg["model"]["intent_encoder"]["structure"] == encoder_structure
    assert (
        cfg.get("model", {}).get("action_generator", {}).get("predict_space", "latent")
        == generation_space
    )
    assert cfg["model"]["intent_encoder"]["visual_encoder"]["feature_source"] == "raw_video"
    assert cfg["data"]["visual_feature_cache"]["enabled"] is False
    assert cfg["data"]["stage1_latent_cache"]["enabled"] is False


def test_runtime_uses_checkpoint_architecture_with_deployment_overrides() -> None:
    checkpoint_cfg = {
        "model": {
            "intent_encoder": {
                "structure": "vjepa2_masked_video",
                "visual_encoder": {
                    "feature_source": "precomputed",
                    "weights_path": "training.pt",
                    "visual_token_pooling": {"spatial_grid": 12},
                },
            },
            "latent_dit_policy": {
                "policy_tokens": 512,
                "enable_repa": True,
                "repa_layer_depth": 4,
            },
        },
        "data": {
            "actor_history_frames": 2,
            "stage1_latent_cache": {"enabled": True},
        },
    }
    runtime_cfg = {
        "guidance": {"ig": {"scale": 1.78, "t_min": 0.0, "t_max": 0.9}},
        "model": {
            "latent_dit_policy": {"enable_repa": False, "repa_layer_depth": 1},
            "intent_encoder": {
                "structure": "vjepa2_masked_video",
                "visual_encoder": {
                    "feature_source": "raw_video",
                    "weights_path": "local.pt",
                    "visual_token_pooling": {"spatial_grid": 8},
                },
            }
        },
        "data": {
            "actor_history_frames": 0,
            "stage1_latent_cache": {"enabled": False},
        },
    }

    resolved = _runtime_model_config(runtime_cfg, checkpoint_cfg)

    assert resolved["model"]["intent_encoder"]["structure"] == "vjepa2_masked_video"
    assert resolved["model"]["latent_dit_policy"]["policy_tokens"] == 512
    assert resolved["model"]["latent_dit_policy"]["enable_repa"] is True
    assert resolved["model"]["latent_dit_policy"]["repa_layer_depth"] == 4
    assert resolved["guidance"]["ig"]["scale"] == 1.78
    assert resolved["model"]["intent_encoder"]["visual_encoder"]["feature_source"] == "raw_video"
    assert resolved["model"]["intent_encoder"]["visual_encoder"]["weights_path"] == "local.pt"
    assert resolved["model"]["intent_encoder"]["visual_encoder"]["visual_token_pooling"] == {
        "spatial_grid": 12
    }
    assert resolved["data"]["stage1_latent_cache"]["enabled"] is False
    assert resolved["data"]["actor_history_frames"] == 0


def test_runtime_rejects_fixed_intent_config_checkpoint_pairing_mismatch() -> None:
    runtime_cfg = {
        "data": {"mixing": {"pair_mode": "actor_window_fixed_intent"}},
    }
    checkpoint_cfg = {
        "data": {"mixing": {"pair_mode": "actor_window_random_intent"}},
    }

    with pytest.raises(ValueError, match="fixed-intent pairing mismatch"):
        _runtime_model_config(runtime_cfg, checkpoint_cfg)


def test_runtime_model_config_rejects_encoder_route_checkpoint_conflict() -> None:
    runtime_cfg = {
        "model": {
            "intent_encoder": {"structure": "vjepa2_action_query"},
            "latent_dit_policy": {"proprio_conditioning": "current"},
        }
    }
    checkpoint_cfg = {
        "model": {
            "intent_encoder": {"structure": "vjepa2_masked_video"},
            "latent_dit_policy": {"proprio_conditioning": "current"},
        }
    }
    with pytest.raises(ValueError, match="intent_encoder.structure"):
        _runtime_model_config(runtime_cfg, checkpoint_cfg)


def test_runtime_model_config_rejects_actor_route_checkpoint_conflict() -> None:
    runtime_cfg = {
        "experiment": {"actor_conditioning_mode": "direct_proprio_current_image"},
        "model": {"latent_dit_policy": {"proprio_conditioning": "current"}},
    }
    checkpoint_cfg = {
        "experiment": {"actor_conditioning_mode": "encoded_actor"},
        "model": {"latent_dit_policy": {"proprio_conditioning": "current"}},
    }
    with pytest.raises(ValueError, match="actor_conditioning_mode"):
        _runtime_model_config(runtime_cfg, checkpoint_cfg)


def test_runtime_model_config_rejects_proprio_checkpoint_conflict() -> None:
    runtime_cfg = {
        "experiment": {"actor_conditioning_mode": "direct_proprio_current_image"},
        "model": {"latent_dit_policy": {"proprio_conditioning": "current"}},
    }
    checkpoint_cfg = {
        "experiment": {"actor_conditioning_mode": "direct_proprio_current_image"},
        "model": {"latent_dit_policy": {"proprio_conditioning": "null"}},
    }
    with pytest.raises(ValueError, match="proprio_conditioning"):
        _runtime_model_config(runtime_cfg, checkpoint_cfg)


def test_runtime_model_config_rejects_action_generation_checkpoint_conflict() -> None:
    runtime_cfg = {
        "model": {
            "latent_dit_policy": {"proprio_conditioning": "current"},
            "action_generator": {"predict_space": "normalized_action"},
        }
    }
    checkpoint_cfg = {
        "model": {
            "latent_dit_policy": {"proprio_conditioning": "current"},
            "action_generator": {"predict_space": "latent"},
        }
    }
    with pytest.raises(ValueError, match="action_generator.predict_space"):
        _runtime_model_config(runtime_cfg, checkpoint_cfg)


def test_checkpoint_normalizer_override_allows_only_sha256_mismatch(capsys) -> None:
    stats = {
        "statistics_version": "absolute_quantile_v1",
        "representation": "absolute_d324",
        "normalization": "quantile",
        "action_dim": 324,
        "q_low": 0.01,
        "q_high": 0.99,
        "action_q01": [-1.0] * 324,
        "action_q99": [1.0] * 324,
    }
    metadata = action_normalizer_metadata(stats)
    metadata["statistics_sha256"] = "checkpoint-sha256"

    with pytest.raises(ValueError, match="statistics_sha256"):
        _require_checkpoint_normalizer_metadata(
            stats,
            metadata,
            context="test checkpoint",
            allow_statistics_sha256_mismatch=False,
        )

    _require_checkpoint_normalizer_metadata(
        stats,
        metadata,
        context="test checkpoint",
        allow_statistics_sha256_mismatch=True,
    )

    assert "UNSAFE WARNING" in capsys.readouterr().out


def test_checkpoint_normalizer_override_keeps_semantics_strict() -> None:
    stats = {
        "statistics_version": "absolute_quantile_v1",
        "representation": "absolute_d324",
        "normalization": "quantile",
        "action_dim": 324,
        "q_low": 0.01,
        "q_high": 0.99,
        "action_q01": [-1.0] * 324,
        "action_q99": [1.0] * 324,
    }
    metadata = action_normalizer_metadata(stats)
    metadata["statistics_sha256"] = "checkpoint-sha256"
    metadata["normalization"] = "mean_std"

    with pytest.raises(ValueError, match="normalization"):
        _require_checkpoint_normalizer_metadata(
            stats,
            metadata,
            context="test checkpoint",
            allow_statistics_sha256_mismatch=True,
        )


def test_checkpoint_normalizer_accepts_matching_legacy_fingerprint(capsys) -> None:
    stats = {
        "statistics_version": "absolute_quantile_v1",
        "representation": "absolute_d324",
        "normalization": "quantile",
        "semantic_field": "action",
        "action_dim": 324,
        "q_low": 0.01,
        "q_high": 0.99,
        "action_q01": [-1.0] * 324,
        "action_q99": [1.0] * 324,
    }
    metadata = action_normalizer_metadata(stats)
    metadata["statistics_sha256"] = legacy_action_normalizer_fingerprint_v1(stats)

    _require_checkpoint_normalizer_metadata(
        stats,
        metadata,
        context="legacy checkpoint",
        allow_statistics_sha256_mismatch=False,
    )

    assert "matches the legacy v1 fingerprint" in capsys.readouterr().out


def test_runtime_model_config_keeps_deployment_normalizer_paths() -> None:
    runtime_cfg = {
        "data": {
            "statistics_path": "runtime-action.json",
            "state_statistics_path": "runtime-state.json",
        }
    }
    checkpoint_cfg = {
        "data": {
            "statistics_path": "training-action.json",
            "state_statistics_path": "training-state.json",
        }
    }

    resolved = _runtime_model_config(runtime_cfg, checkpoint_cfg)

    assert resolved["data"]["statistics_path"] == "runtime-action.json"
    assert resolved["data"]["state_statistics_path"] == "runtime-state.json"


def test_runtime_normalized_action_inference_uses_generation_dim_and_skips_decoder() -> None:
    class _Model:
        policy_tokens = 3
        generation_dim = 324
        action_generation_space = "normalized_action"
        num_inference_steps = 1
        x0_sigma = 0.0

        def _validate_actor_context(self, actor) -> None:
            return None

        def encode_actor_condition_with_mask(self, actor):
            return torch.zeros(1, 1, 4), None

        def _dit_proprio(self, proprio):
            return proprio

        def _dit_proprio_mask(self, valid_mask, proprio):
            return None

        def _flow_sampling_time_grid(self, num_steps, *, device, dtype):
            return torch.tensor([0.0, 1.0], device=device, dtype=dtype)

        def _forward_latent_dit(self, z, *args):
            return z

        def _apply_repa_guidance(self, policy_output, t):
            return policy_output

        def _flow_policy_output(self, policy_output, z, t):
            return torch.ones_like(z), policy_output

        def action_decoder(self, z):
            raise AssertionError("normalized_action inference must bypass action_decoder")

    fake_runner = SimpleNamespace(model=_Model())
    actor = SimpleNamespace(proprio=torch.zeros(1, 1, 324), valid_mask=None)
    result = V2Stage2PolicyBackend._predict_action_from_intent_tokens(
        fake_runner,
        torch.zeros(1, 2, 4),
        actor,
    )

    assert result.shape == (1, 3, 324)
    assert torch.all(result == 1)


def test_runtime_cached_training_config_still_accepts_raw_rgb_for_online_encoding() -> None:
    model = SimpleNamespace(
        visual_encoder_cfg={"repo_path": "vjepa2", "weights_path": "vjepa.pt"}
    )
    _validate_visual_source(
        model,
        torch.zeros(1, 1, 3, 8, 8),
        role="actor raw RGB",
    )

    missing_encoder = SimpleNamespace(visual_encoder_cfg={})
    with pytest.raises(ValueError, match="repo_path/weights_path"):
        _validate_visual_source(
            missing_encoder,
            torch.zeros(1, 1, 3, 8, 8),
            role="actor raw RGB",
        )


def test_local_runtime_default_prefers_policy_config_stats() -> None:
    assert DEFAULT_STATS == ""
    assert (
        _resolve_stats_path(
            "",
            {"statistics_path": "dataset/action_normalizer_absolute_quantile.json"},
            {"statistics_path": "dataset/action_normalizer_relative_quantile.json"},
        )
        == "dataset/action_normalizer_absolute_quantile.json"
    )


def test_local_runtime_falls_back_to_checkpoint_stats() -> None:
    assert (
        _resolve_stats_path(
            "",
            {},
            {"statistics_path": "dataset/action_normalizer_relative_quantile.json"},
        )
        == "dataset/action_normalizer_relative_quantile.json"
    )


def test_stage2_dataset_loads_absolute_quantile_stats_for_runtime_demo() -> None:
    dataset = Stage2CrossCombinationDataset.__new__(Stage2CrossCombinationDataset)

    stats = dataset._load_global_statistics("dataset/action_normalizer_absolute_quantile.json")

    assert stats is not None
    assert stats["statistics_version"] == "absolute_quantile_v1"
    assert stats["representation"] == "absolute_d324"
