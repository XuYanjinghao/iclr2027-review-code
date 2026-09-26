from pathlib import Path
from types import SimpleNamespace

import torch

from dataset.stage1_latent_cache import (
    normalize_stage1_latent_cache_config,
    source_dataset_slug,
    stage1_latent_cache_path,
    stage1_latent_manifest_path,
    with_stage1_latent_cache_namespace,
)
from dataset.vjepa_feature_cache import stable_json_hash
from scripts.ensure_stage1_latent_cache_stage2 import (
    _has_any_cache_for_role,
    _intent_cache_matches_config,
    _window_cache_matches_config as _checked_window_cache_matches_config,
)
from scripts.precompute_stage1_latents_stage2 import (
    _encode_visual_action_batch,
    _encode_online_actor_visual_batch,
    _window_cache_is_current,
    _window_starts,
)


class _RecordingTwoFrameEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.last_shape = None

    def forward(self, video, *, frame_validity=None, camera_validity=None):
        self.last_shape = tuple(video.shape)
        batch, _, cameras = video.shape[:3]
        return torch.ones(batch, cameras, 1, 2, 4, device=video.device)


class _RecordingVisualActionEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.probe = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.input_dtypes = None

    def encode_visual_action(self, visual, action, *, valid_mask, **kwargs):
        self.input_dtypes = (visual.dtype, action.dtype, valid_mask.dtype)
        return {
            "fused_tokens": torch.ones(visual.shape[0], 1, 2),
            "fused_token_validity": torch.ones(visual.shape[0], 1, dtype=torch.bool),
        }


def test_online_actor_encoder_receives_exactly_two_raw_frames():
    encoder = _RecordingTwoFrameEncoder()
    raw_batch = {
        "visual_features": torch.zeros(3, 2, 2, 3, 8, 8, dtype=torch.uint8),
        "vision_attention_mask": torch.ones(3, 2, dtype=torch.bool),
        "camera_valid_mask": torch.ones(3, 2, dtype=torch.bool),
    }

    features, token_mask, camera_mask = _encode_online_actor_visual_batch(
        raw_batch,
        encoder=encoder,
        pooler=torch.nn.Identity(),
        device=torch.device("cpu"),
        amp_dtype=torch.bfloat16,
        use_amp=False,
    )

    assert encoder.last_shape == (3, 2, 2, 3, 8, 8)
    assert tuple(features.shape) == (3, 2, 1, 2, 4)
    assert token_mask.tolist() == [[True], [True], [True]]
    assert camera_mask.shape == (3, 2)


def test_visual_action_cpu_fallback_casts_float_inputs_to_model_dtype():
    model = _RecordingVisualActionEncoder()

    _encode_visual_action_batch(
        model,
        device=torch.device("cpu"),
        amp_dtype=torch.bfloat16,
        use_amp=False,
        visual_features=torch.ones(1, 2, 3, dtype=torch.float16),
        action=torch.ones(1, 2, 324, dtype=torch.float16),
        valid_mask=torch.ones(1, 2, 324, dtype=torch.float16),
        vision_attention_mask=torch.ones(1, 2, dtype=torch.bool),
        camera_valid_mask=torch.ones(1, 1, dtype=torch.bool),
        store_dtype=torch.bfloat16,
    )

    assert model.input_dtypes == (torch.float32, torch.float32, torch.float32)


def test_window_cache_semantics_reject_stale_payload(tmp_path):
    cache_path = tmp_path / "window.pt"
    torch.save(
        {
            "cache_version": 3,
            "metadata": {"window_semantics_signature": "new_semantics"},
        },
        cache_path,
    )

    assert _window_cache_is_current(
        cache_path,
        cache_version=3,
        semantics_signature="new_semantics",
    )
    assert not _window_cache_is_current(
        cache_path,
        cache_version=2,
        semantics_signature="new_semantics",
    )
    assert not _window_cache_is_current(
        cache_path,
        cache_version=3,
        semantics_signature="old_semantics",
    )


def test_cache_checker_rejects_stale_normalizer_metadata(tmp_path):
    intent_path = tmp_path / "intent.pt"
    window_path = tmp_path / "window.pt"
    metadata = {
        "data_schema": "d324_state_action_v2",
        "action_statistics_version": "absolute_quantile_v1",
        "action_representation": "absolute_d324",
        "action_statistics_sha256": "old-action",
        "action_semantic_field": "action",
        "state_statistics_sha256": "old-state",
        "state_semantic_field": "state",
        "window_semantics_signature": "causal_v1",
    }
    torch.save({"metadata": metadata}, intent_path)
    torch.save({"cache_version": 3, "metadata": metadata}, window_path)
    expected = {
        "data_schema": "d324_state_action_v2",
        "action_statistics_sha256": "new-action",
        "action_semantic_field": "action",
    }

    assert not _intent_cache_matches_config(intent_path, expected)
    assert not _checked_window_cache_matches_config(
        window_path,
        {
            "required_window_cache_version": 3,
            "window_semantics_signature": "causal_v1",
        },
        {**expected, "state_statistics_sha256": "new-state"},
    )


def test_cache_checker_rejects_changed_encoder_or_stage1_checkpoint(tmp_path):
    cache_path = tmp_path / "intent.pt"
    torch.save(
        {
            "metadata": {
                "visual_encoder_fingerprint": "visual-old",
                "stage1_checkpoint_fingerprint": "stage1-old",
            }
        },
        cache_path,
    )

    assert _intent_cache_matches_config(
        cache_path,
        {
            "visual_encoder_fingerprint": "visual-old",
            "stage1_checkpoint_fingerprint": "stage1-old",
        },
    )
    assert not _intent_cache_matches_config(
        cache_path,
        {
            "visual_encoder_fingerprint": "visual-new",
            "stage1_checkpoint_fingerprint": "stage1-old",
        },
    )
    assert not _intent_cache_matches_config(
        cache_path,
        {
            "visual_encoder_fingerprint": "visual-old",
            "stage1_checkpoint_fingerprint": "stage1-new",
        },
    )


def test_cache_checker_accepts_legacy_empty_visual_fingerprint_in_namespace(tmp_path):
    cache_path = tmp_path / "intent.pt"
    torch.save(
        {
            "metadata": {
                "visual_encoder_fingerprint": stable_json_hash({}),
                "stage1_checkpoint_fingerprint": "stage1-current",
            }
        },
        cache_path,
    )

    assert _intent_cache_matches_config(
        cache_path,
        {
            "visual_encoder_fingerprint": "visual-current",
            "stage1_checkpoint_fingerprint": "stage1-current",
        },
    )


def test_stage1_cache_namespace_reuses_directory_after_a_b_a_switch(tmp_path):
    visual_weights = tmp_path / "visual.pt"
    checkpoint_a = tmp_path / "stage1_a.pth"
    checkpoint_b = tmp_path / "stage1_b.pth"
    visual_weights.write_bytes(b"visual")
    checkpoint_a.write_bytes(b"stage1-a")
    checkpoint_b.write_bytes(b"stage1-b")

    def normalized_cache(stage1_checkpoint: Path):
        full_config = {
            "model": {
                "intent_encoder": {
                    "visual_encoder": {
                        "type": "vjepa2_1",
                        "weights_path": str(visual_weights),
                    }
                }
            },
            "training": {
                "stage2": {"stage1_checkpoint": str(stage1_checkpoint)}
            },
        }
        namespaced = with_stage1_latent_cache_namespace(
            {"cache_dir": tmp_path / "latent_cache", "cache_layout": "global"},
            full_config,
            project_root=tmp_path,
        )
        return normalize_stage1_latent_cache_config(
            namespaced,
            project_root=tmp_path,
        )

    cache_a_first = normalized_cache(checkpoint_a)
    cache_b = normalized_cache(checkpoint_b)
    cache_a_again = normalized_cache(checkpoint_a)

    assert cache_a_first["cache_dir"] == cache_a_again["cache_dir"]
    assert cache_a_first["cache_namespace"] == cache_a_again["cache_namespace"]
    assert cache_a_first["cache_dir"] != cache_b["cache_dir"]
    assert cache_a_first["cache_dir"].parent.name == "by_encoder"


def test_quick_cache_check_honors_required_window_semantics(tmp_path):
    cache_dir = tmp_path / "cache"
    window_dir = cache_dir / "train" / "windows"
    window_dir.mkdir(parents=True)
    cache_path = window_dir / "episode_00000000_start_000000.pt"
    torch.save(
        {
            "cache_version": 2,
            "metadata": {"window_semantics_signature": "legacy"},
        },
        cache_path,
    )
    required = {
        "required_window_cache_version": 3,
        "window_semantics_signature": "causal_v1",
    }

    assert not _has_any_cache_for_role(
        cache_dir=cache_dir,
        cache_layout="global",
        split="train",
        role="windows",
        dataset_path=tmp_path / "dataset",
        cache_cfg=required,
    )

    torch.save(
        {
            "cache_version": 3,
            "metadata": {"window_semantics_signature": "causal_v1"},
        },
        cache_path,
    )
    assert _has_any_cache_for_role(
        cache_dir=cache_dir,
        cache_layout="global",
        split="train",
        role="windows",
        dataset_path=tmp_path / "dataset",
        cache_cfg=required,
    )


def test_precompute_window_starts_include_last_full_horizon_window():
    dataset = SimpleNamespace(
        episodes=[{"num_frames": 446}],
        pred_horizon=50,
    )

    starts = _window_starts(dataset, ep_idx=0, stride=2)

    assert starts[-1] == 396
    assert starts == list(range(0, 397, 2))


def test_stage1_latent_dataset_root_layout_uses_dataset_directory(tmp_path):
    task_path = tmp_path / "H2O" / "task_pick"
    cache_dir = Path("stage1_latent_cache/v2_stage2")

    intent_path = stage1_latent_cache_path(
        cache_dir,
        split="train",
        role="intent",
        cache_layout="dataset_root",
        global_ep_idx=99,
        source_dataset_path=task_path,
        source_episode_index=7,
    )
    window_path = stage1_latent_cache_path(
        cache_dir,
        split="train",
        role="window",
        cache_layout="dataset_root",
        global_ep_idx=99,
        source_dataset_path=task_path,
        source_episode_index=7,
        start_idx=12,
    )

    expected_slug = source_dataset_slug(task_path)
    expected_base = tmp_path / "H2O" / cache_dir / "train"
    assert intent_path == expected_base / "intent" / expected_slug / "episode_00000007.pt"
    assert window_path == expected_base / "windows" / expected_slug / "episode_00000007_start_000012.pt"


def test_stage1_latent_global_layout_keeps_legacy_global_episode_index(tmp_path):
    cfg = normalize_stage1_latent_cache_config(
        {"cache_layout": "global", "cache_dir": "cache/stage1"},
        project_root=tmp_path,
    )

    path = stage1_latent_cache_path(
        cfg["cache_dir"],
        split="val",
        role="window",
        cache_layout=cfg["cache_layout"],
        global_ep_idx=11,
        source_dataset_path=tmp_path / "dataset" / "task_demo",
        source_episode_index=3,
        start_idx=4,
    )

    assert path == tmp_path / "cache" / "stage1" / "val" / "windows" / "episode_00000011_start_000004.pt"


def test_stage1_latent_manifest_is_per_dataset_root(tmp_path):
    task_a = tmp_path / "A" / "task_one"
    task_b = tmp_path / "B" / "task_one"

    manifest_a = stage1_latent_manifest_path(
        "stage1_latent_cache/v2_stage2",
        split="train",
        cache_layout="dataset_root",
        source_dataset_path=task_a,
    )
    manifest_b = stage1_latent_manifest_path(
        "stage1_latent_cache/v2_stage2",
        split="train",
        cache_layout="dataset_root",
        source_dataset_path=task_b,
    )

    assert manifest_a == tmp_path / "A" / "stage1_latent_cache" / "v2_stage2" / "train" / "manifest.jsonl"
    assert manifest_b == tmp_path / "B" / "stage1_latent_cache" / "v2_stage2" / "train" / "manifest.jsonl"
    assert manifest_a != manifest_b


def test_stage1_latent_quick_check_accepts_dataset_root_manifest(tmp_path):
    dataset_root = tmp_path / "DexJoCo-Datasets-LeRobot-converted"
    manifest = dataset_root / "stage1_latent_cache" / "v2_stage2" / "train" / "manifest.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"role": "intent"}\n{"role": "window"}\n', encoding="utf-8")

    assert _has_any_cache_for_role(
        cache_dir=Path("stage1_latent_cache/v2_stage2"),
        cache_layout="dataset_root",
        split="train",
        role="intent",
        dataset_path=dataset_root,
    )
    assert _has_any_cache_for_role(
        cache_dir=Path("stage1_latent_cache/v2_stage2"),
        cache_layout="dataset_root",
        split="train",
        role="windows",
        dataset_path=dataset_root,
    )
