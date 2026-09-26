import numpy as np
import pytest
import torch
from torch.amp import GradScaler
from torch.optim.lr_scheduler import LambdaLR

from dataset.action_preprocessing import ACTION_DIM, action_normalizer_metadata
from models.v2.alignment import SigLIPVideoActionAlignment
from train.train import (
    V2StateDictEMA,
    _build_v2_ema_checkpoint,
    _is_v2_stage1_checkpoint_key,
    _load_v2_init_checkpoint,
    _load_v2_resume_checkpoint,
    _load_v2_stage1_checkpoint,
    _save_v2_checkpoint,
)


def test_v2_stage1_checkpoint_includes_latent_bottleneck_projection():
    assert _is_v2_stage1_checkpoint_key("latent_projection.0.weight")
    assert _is_v2_stage1_checkpoint_key("latent_projection.1.bias")


class TinyTrainableAndFrozenModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.trainable = torch.nn.Linear(2, 2)
        self.frozen = torch.nn.Linear(2, 2)
        for parameter in self.frozen.parameters():
            parameter.requires_grad = False


def test_v2_ema_tracks_only_trainable_state_and_materializes_full_checkpoint(tmp_path):
    model = TinyTrainableAndFrozenModel()
    ema = V2StateDictEMA(model, config={"enabled": True})

    assert ema.trainable_only
    assert set(ema.state_dict()) == {"trainable.weight", "trainable.bias"}

    # Old checkpoints stored a full-model EMA. The new trainable-only EMA must
    # accept that superset while discarding frozen entries.
    old_full_ema = {key: value.detach().clone() for key, value in model.state_dict().items()}
    ema.load_state_dict(old_full_ema, strict=True)
    assert set(ema.state_dict()) == {"trainable.weight", "trainable.bias"}

    with torch.no_grad():
        model.trainable.weight.fill_(0.75)
        model.trainable.bias.fill_(0.5)
        model.frozen.weight.fill_(0.25)
        model.frozen.bias.fill_(0.125)
    ema.step(model)

    checkpoint = _build_v2_ema_checkpoint(
        model=model,
        ema=ema,
        cfg={"experiment": {"method": "v2_latent_action"}},
        stage="stage1_pretrain",
        global_step=1,
        epoch=0,
        output_dir=tmp_path / "outputs",
        checkpoint_dir=tmp_path / "checkpoints",
    )
    state = checkpoint["model_state_dict"]
    assert set(state) == set(model.state_dict())
    assert torch.equal(state["trainable.weight"], ema.state_dict()["trainable.weight"])
    assert torch.equal(state["trainable.bias"], ema.state_dict()["trainable.bias"])
    assert torch.equal(state["frozen.weight"], model.frozen.weight)
    assert torch.equal(state["frozen.bias"], model.frozen.bias)
    assert checkpoint["ema_state_scope"] == "trainable_only"


class TinyRepaWarmStartModel(torch.nn.Module):
    def __init__(self, *, enable_repa: bool):
        super().__init__()
        self.latent_dit_policy = torch.nn.Module()
        self.latent_dit_policy.core = torch.nn.Linear(2, 2)
        if enable_repa:
            self.latent_dit_policy.repa_head = torch.nn.Linear(2, 2)


def test_v2_stage2_init_checkpoint_only_allows_missing_repa_head(tmp_path):
    old_model = TinyRepaWarmStartModel(enable_repa=False)
    checkpoint_path = tmp_path / "old_stage2.pth"
    torch.save(
        {"stage": "stage2_latent_policy", "model_state_dict": old_model.state_dict()},
        checkpoint_path,
    )
    new_model = TinyRepaWarmStartModel(enable_repa=True)

    result = _load_v2_init_checkpoint(
        checkpoint_path,
        model=new_model,
        stage="stage2_latent_policy",
        device=torch.device("cpu"),
    )

    assert result["missing_repa_keys"] == 2
    assert torch.equal(
        new_model.latent_dit_policy.core.weight,
        old_model.latent_dit_policy.core.weight,
    )

    broken_state = dict(old_model.state_dict())
    broken_state.pop("latent_dit_policy.core.bias")
    broken_path = tmp_path / "broken_stage2.pth"
    torch.save(
        {"stage": "stage2_latent_policy", "model_state_dict": broken_state},
        broken_path,
    )
    with pytest.raises(RuntimeError, match="仅 Stage-2 热启动允许缺失"):
        _load_v2_init_checkpoint(
            broken_path,
            model=TinyRepaWarmStartModel(enable_repa=True),
            stage="stage2_latent_policy",
            device=torch.device("cpu"),
        )


def test_v2_checkpoint_resume_restores_training_state(tmp_path):
    cfg = {"experiment": {"method": "v2_latent_action"}}
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda step: 1.0 / max(1, step + 1))
    scaler = GradScaler("cuda", enabled=False)

    with torch.no_grad():
        for param in model.parameters():
            param.fill_(0.25)
    loss = model(torch.ones(2, 2)).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()

    checkpoint_path = tmp_path / "checkpoint_epoch_2.pth"
    _save_v2_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        cfg=cfg,
        stage="stage1_pretrain",
        global_step=7,
        epoch=2,
        raw_micro_step=28,
        output_dir=tmp_path / "outputs",
        checkpoint_dir=tmp_path / "checkpoints",
    )

    restored_model = torch.nn.Linear(2, 1)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
    restored_scheduler = LambdaLR(restored_optimizer, lr_lambda=lambda step: 1.0 / max(1, step + 1))
    restored_scaler = GradScaler("cuda", enabled=False)

    state = _load_v2_resume_checkpoint(
        checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        scaler=restored_scaler,
        stage="stage1_pretrain",
        device=torch.device("cpu"),
    )

    assert state == {"global_step": 7, "completed_epochs": 2, "raw_micro_step": 28}
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored_model.state_dict()[key])
    assert restored_scheduler.state_dict()["last_epoch"] == scheduler.state_dict()["last_epoch"]
    assert restored_optimizer.state_dict()["state"].keys() == optimizer.state_dict()["state"].keys()


def test_v2_resume_can_reset_alignment_logits_and_optimizer_ema_state(tmp_path):
    cfg = {"experiment": {"method": "v2_latent_action"}}
    source_model = torch.nn.Module()
    source_model.global_alignment = SigLIPVideoActionAlignment(
        4,
        projection_dim=4,
        num_heads=1,
        logit_scale_init=10.0,
        logit_bias_init=-10.0,
    )
    source_optimizer = torch.optim.AdamW(source_model.parameters(), lr=1e-3)
    (source_model.global_alignment.logit_scale + source_model.global_alignment.logit_bias).backward()
    source_optimizer.step()
    source_ema = V2StateDictEMA(source_model, config={"enabled": True})

    checkpoint_path = tmp_path / "alignment_resume.pth"
    _save_v2_checkpoint(
        checkpoint_path,
        model=source_model,
        optimizer=source_optimizer,
        scaler=GradScaler("cuda", enabled=False),
        ema=source_ema,
        cfg=cfg,
        stage="stage1_pretrain",
        global_step=3,
        epoch=1,
        raw_micro_step=3,
        output_dir=tmp_path / "outputs",
        checkpoint_dir=tmp_path / "checkpoints",
    )

    target_bias = -float(np.log(15.0))
    target_model = torch.nn.Module()
    target_model.global_alignment = SigLIPVideoActionAlignment(
        4,
        projection_dim=4,
        num_heads=1,
        logit_scale_init=10.0,
        logit_bias_init=target_bias,
        num_negatives=15,
    )
    target_optimizer = torch.optim.AdamW(target_model.parameters(), lr=1e-3)
    target_ema = V2StateDictEMA(target_model, config={"enabled": True})
    _load_v2_resume_checkpoint(
        checkpoint_path,
        model=target_model,
        optimizer=target_optimizer,
        scheduler=None,
        scaler=GradScaler("cuda", enabled=False),
        ema=target_ema,
        stage="stage1_pretrain",
        device=torch.device("cpu"),
        reset_global_alignment_logits=True,
    )

    alignment = target_model.global_alignment
    assert torch.isclose(alignment.logit_scale.exp(), torch.tensor(10.0))
    assert torch.isclose(alignment.logit_bias, torch.tensor(target_bias))
    assert alignment.logit_scale not in target_optimizer.state
    assert alignment.logit_bias not in target_optimizer.state
    assert torch.equal(target_ema.state_dict()["global_alignment.logit_scale"], alignment.logit_scale)
    assert torch.equal(target_ema.state_dict()["global_alignment.logit_bias"], alignment.logit_bias)


class TinyV2StageModules(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_projector = torch.nn.Linear(2, 2, bias=False)
        self.visual_camera_embed = torch.nn.Embedding(1, 2)
        self.action_encoder = torch.nn.Linear(2, 2, bias=False)
        self.action_to_model = torch.nn.Linear(2, 2, bias=False)
        self.visual_action_fusion = torch.nn.Linear(2, 2, bias=False)
        self.action_decoder = torch.nn.Linear(2, 2, bias=False)
        self.visual_feature_decoder = torch.nn.Linear(2, 2, bias=False)
        self.latent_dit_policy = torch.nn.Linear(2, 2, bias=False)
        self.actor_condition_encoder = torch.nn.Linear(2, 2, bias=False)
        self.intent_qformer = torch.nn.Linear(2, 2, bias=False)
        self.actor_qformer = torch.nn.Linear(2, 2, bias=False)


def _absolute_action_normalizer_stats(semantic_field="action"):
    stats = {
        "statistics_version": "absolute_quantile_v1",
        "representation": "absolute_d324",
        "normalization": "quantile",
        "action_dim": ACTION_DIM,
        "q_low": 0.01,
        "q_high": 0.99,
        "action_q01": np.zeros(ACTION_DIM, dtype=np.float32),
        "action_q99": np.ones(ACTION_DIM, dtype=np.float32),
        "semantic_field": semantic_field,
    }
    stats["statistics_sha256"] = action_normalizer_metadata(stats)["statistics_sha256"]
    return stats


def test_v2_checkpoint_records_schema_and_separate_normalizers(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = tmp_path / "checkpoint.pth"
    _save_v2_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        cfg={"experiment": {"method": "v2_latent_action"}},
        stage="stage2_latent_policy",
        global_step=1,
        epoch=0,
        output_dir=tmp_path / "outputs",
        checkpoint_dir=tmp_path / "checkpoints",
        action_normalizer_stats=_absolute_action_normalizer_stats("action"),
        state_normalizer_stats=_absolute_action_normalizer_stats("state"),
    )

    checkpoint = torch.load(path, map_location="cpu")
    assert checkpoint["checkpoint_version"] == 3
    assert checkpoint["data_schema"] == "d324_state_action_v2"
    assert checkpoint["action_normalizer"]["semantic_field"] == "action"
    assert checkpoint["state_normalizer"]["semantic_field"] == "state"
    assert checkpoint["action_normalizer"]["statistics_sha256"] != (
        checkpoint["state_normalizer"]["statistics_sha256"]
    )


def test_v2_stage2_loads_only_stage1_shared_modules(tmp_path):
    source_model = TinyV2StageModules()
    target_model = TinyV2StageModules()
    with torch.no_grad():
        for name, param in source_model.named_parameters():
            param.fill_(0.75 if _is_v2_stage1_checkpoint_key(name) else 0.25)
        for param in target_model.parameters():
            param.zero_()

    checkpoint_path = tmp_path / "stage1_checkpoint.pth"
    torch.save(
        {
            "stage": "stage1_pretrain",
            "model_state_dict": source_model.state_dict(),
            "action_normalizer": action_normalizer_metadata(_absolute_action_normalizer_stats()),
        },
        checkpoint_path,
    )

    stats = _load_v2_stage1_checkpoint(
        checkpoint_path,
        model=target_model,
        device=torch.device("cpu"),
        action_normalizer_stats=_absolute_action_normalizer_stats(),
    )

    assert stats["loaded_keys"] > 0
    assert stats["skipped_keys"] > 0
    for name, param in target_model.named_parameters():
        expected = 0.75 if _is_v2_stage1_checkpoint_key(name) else 0.0
        assert torch.allclose(param, torch.full_like(param, expected))


def test_v2_stage2_accepts_mixed_stage1_schema_and_matching_dataset_normalizer(tmp_path):
    source_model = TinyV2StageModules()
    target_model = TinyV2StageModules()
    dexjoco_stats = _absolute_action_normalizer_stats()
    egodex_stats = _absolute_action_normalizer_stats()
    egodex_stats["action_q99"] = np.asarray(egodex_stats["action_q99"]) + 0.25
    egodex_stats["statistics_sha256"] = "egodex-distinct-fingerprint"
    checkpoint_path = tmp_path / "mixed_stage1_checkpoint.pth"
    torch.save(
        {
            "stage": "stage1_pretrain",
            "data_schema": "mixed",
            "data_schemas": ["d324_state_action_camera_v4", "d324_state_action_v2"],
            "model_state_dict": source_model.state_dict(),
            "action_normalizers": {
                "EgoDex": action_normalizer_metadata(egodex_stats),
                "DexJoCo": action_normalizer_metadata(dexjoco_stats),
            },
        },
        checkpoint_path,
    )

    result = _load_v2_stage1_checkpoint(
        checkpoint_path,
        model=target_model,
        device=torch.device("cpu"),
        action_normalizer_stats=dexjoco_stats,
        required_data_schema="d324_state_action_v2",
    )

    assert result["loaded_keys"] > 0


def test_v2_stage2_legacy_stage1_checkpoint_requires_explicit_normalizer_trust(tmp_path):
    source_model = TinyV2StageModules()
    target_model = TinyV2StageModules()
    with torch.no_grad():
        for name, param in source_model.named_parameters():
            param.fill_(0.5 if _is_v2_stage1_checkpoint_key(name) else 0.25)
        for param in target_model.parameters():
            param.zero_()

    checkpoint_path = tmp_path / "legacy_stage1_checkpoint.pth"
    torch.save(
        {
            "stage": "stage1_pretrain",
            "model_state_dict": source_model.state_dict(),
        },
        checkpoint_path,
    )

    normalizer_stats = _absolute_action_normalizer_stats()
    with pytest.raises(ValueError, match="缺少 action_normalizer metadata"):
        _load_v2_stage1_checkpoint(
            checkpoint_path,
            model=target_model,
            device=torch.device("cpu"),
            action_normalizer_stats=normalizer_stats,
        )

    stats = _load_v2_stage1_checkpoint(
        checkpoint_path,
        model=target_model,
        device=torch.device("cpu"),
        action_normalizer_stats=normalizer_stats,
        allow_missing_action_normalizer_metadata=True,
    )

    assert stats["loaded_keys"] > 0
    for name, param in target_model.named_parameters():
        expected = 0.5 if _is_v2_stage1_checkpoint_key(name) else 0.0
        assert torch.allclose(param, torch.full_like(param, expected))
