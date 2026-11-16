import json
from pathlib import Path
import pytest
from models.v3.release_paths import find_release_root, prepare_checkpoint, resolve_metadata


def test_historical_checkpoints_keep_their_original_paths(tmp_path):
    payload = {"config": {"unchanged": "assets/example"}}
    assert prepare_checkpoint(payload, tmp_path / "old.pth") is payload


def test_portable_normalizer_hash_keys_follow_bundle_relocation(tmp_path):
    root = tmp_path / "renamed_bundle"
    model = root / "main_multitask/model.pth"
    model.parent.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"format": "arpg_anonymous_weight_release_v1"}))
    assert find_release_root(model) == root
    metadata = {"action_normalizer_sha256": {"assets/normalizers/main.json": "unchanged-digest"}}
    resolved = resolve_metadata(metadata, root)
    assert resolved["action_normalizer_sha256"] == {str(root / "assets/normalizers/main.json"): "unchanged-digest"}
    assert "assets/normalizers/main.json" in metadata["action_normalizer_sha256"]


def test_asset_paths_cannot_escape_bundle(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        resolve_metadata("assets/../../outside", tmp_path)


def test_release_config_keeps_protocol_and_checkpoint_bound_normalizer(tmp_path):
    from scripts.prepare_released_evaluation import evaluation_config
    from dex_runtime.linux_loacl.run_batch_eval import EvaluationPlan, _evaluation_command
    (tmp_path / "manifest.json").write_text(json.dumps({"stage2_models": [dict(id="main_multitask", checkpoint="main_multitask/model.pth", config="main_multitask/config.json", training_step=120000)]}))
    cfg = evaluation_config(tmp_path, "main_multitask", tmp_path, tmp_path, [0])
    plan = EvaluationPlan(tmp_path / "model.pth", "main_multitask", tmp_path / "config.json", ("click_mouse",), (tmp_path / "click_mouse.yaml",), "release", tmp_path)
    command = _evaluation_command(cfg, plan, tmp_path / "click_mouse.yaml", tmp_path, "cuda", seed=0)
    assert len(cfg["tasks"]) == 11 and cfg["seeds"] == [0] and cfg["runs_per_seed"] == 50
    for flag, expected in (("--stats-path", ""), ("--controller-hz", "30.0"), ("--policy-hz", "30.0"), ("--official-replan-ratio", "0.6"), ("--execution-mode", "dexjoco_official")):
        assert command[command.index(flag) + 1] == expected
    assert "--official-fast-observations" in command
