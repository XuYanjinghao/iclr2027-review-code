from __future__ import annotations

from pathlib import Path

import pytest

from dex_runtime.linux_loacl.prepare_post_train_eval import (
    _parse_gpu_ids,
    select_policy_config,
)


def _config(*, target: str = "action_latent", tasks: list[str] | None = None, decode: float = 1.0):
    return {
        "experiment": {"stage": "v3_stage2_latent_flow"},
        "model": {"diffusion_target": target},
        "data": {"dataset_paths": [{"task_filter": tasks or ["click_mouse"]}]},
        "training": {"loss_weights": {"decode": decode, "smooth": 0.0}},
    }


def test_post_train_eval_selects_joint_v3_latent_runtime() -> None:
    selected = select_policy_config(_config(tasks=["click_mouse", "pick_bucket"]))
    assert selected.name == "v3_stage2_latent_flow_repa_randobj_decode_loss_raw_video.yaml"


def test_post_train_eval_selects_pick_bucket_runtime_by_loss_space() -> None:
    decoded = select_policy_config(_config(tasks=["pick_bucket"], decode=1.0))
    latent_only = select_policy_config(_config(tasks=["pick_bucket"], decode=0.0))
    assert decoded.name.endswith("pick_bucket_decode_loss_raw_video.yaml")
    assert latent_only.name.endswith("pick_bucket_raw_video.yaml")


def test_post_train_eval_selects_decoder_action_runtime() -> None:
    selected = select_policy_config(_config(target="decoder_action"))
    assert selected.name.endswith("raw_action_target_raw_video.yaml")

    selected = select_policy_config(_config(target="raw_action"))
    assert selected.name.endswith("raw_action_target_raw_video.yaml")


def test_post_train_eval_rejects_unsupported_target_and_bad_gpu_ids() -> None:
    with pytest.raises(ValueError, match="no automatic"):
        select_policy_config(_config(target="unsupported"))
    assert _parse_gpu_ids("0, 2,4") == [0, 2, 4]
    with pytest.raises(ValueError, match="unique"):
        _parse_gpu_ids("1,1")


def test_combined_entrypoint_chains_verified_train_and_eval() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts/one_click_train_v3_stage2_then_eval.sh"
    text = script.read_text(encoding="utf-8")
    assert "one_click_train_v3_stage2.sh" in text
    assert "prepare_post_train_eval" in text
    assert "run_batch_eval_verified.sh" in text
    assert "checkpoint_step_${EVAL_AT_STEP}.pth" in text
