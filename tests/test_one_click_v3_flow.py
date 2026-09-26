from __future__ import annotations

import copy
import json
import os
import subprocess
from pathlib import Path

import pytest

from scripts.precompute_vjepa_features import _load_precompute_config
from scripts.prepare_v2_normalizers import _is_valid
from scripts.validate_v3_pipeline import validate_pipeline
from train.common.config import load_config


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CONFIG = REPO_ROOT / "configs/train/v3_stage1_action_representation_cached.yaml"
PRECOMPUTE_CONFIG = REPO_ROOT / "configs/vjepa_extraction/vjepa_v3_dense_4fps_f4.yaml"


def test_v3_pipeline_contract_rejects_stale_cache_identity() -> None:
    train_cfg = load_config(TRAIN_CONFIG)
    precompute_cfg = _load_precompute_config(PRECOMPUTE_CONFIG)
    assert validate_pipeline(train_cfg, precompute_cfg) == "precomputed"

    changed = copy.deepcopy(train_cfg)
    changed["model"]["v3_encoder"]["visual"]["v3_cache_identity"]["video_fps"] = 8.0
    with pytest.raises(ValueError, match="v3_cache_identity.video_fps"):
        validate_pipeline(changed, precompute_cfg)


def test_v3_pipeline_treats_ibot_only_as_action_only() -> None:
    train_cfg = load_config(
        REPO_ROOT / "configs/train/v3_stage1_action_representation_ibot_only.yaml"
    )
    precompute_cfg = _load_precompute_config(PRECOMPUTE_CONFIG)
    assert validate_pipeline(train_cfg, precompute_cfg) == "action_only"


def test_v3_normalizer_audit_rejects_tampered_quantiles(tmp_path: Path) -> None:
    source = REPO_ROOT / "dataset/action_normalizer_egodex_absolute_d324_v1.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["action_q01"][0] += 1.0
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    valid, detail = _is_valid(
        tampered,
        field="action",
        required_data_schema="d324_state_action_camera_v4",
    )
    assert not valid
    assert "statistics_sha256" in detail


def _fake_python(path: Path, *, fail_pattern: str | None = None) -> Path:
    script = path / "fake-python"
    script.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "${FAKE_INVOCATION_LOG}"
if [[ "$*" == *"--print-feature-source"* ]]; then
  printf 'precomputed\n'
fi
if [[ "$*" == *"v3_pipeline_marker.py check"* ]]; then
  exit 3
fi
if [[ -n "${FAKE_FAIL_PATTERN:-}" && "$*" == *"${FAKE_FAIL_PATTERN}"* ]]; then
  exit 9
fi
if [[ -n "${FAKE_OOM_BATCH:-}" && "$*" == *"precompute_vjepa_features.py"* && "$*" == *"--resume-from-missing"* && "$*" == *"--batch-size ${FAKE_OOM_BATCH}"* ]]; then
  printf 'torch.OutOfMemoryError: CUDA out of memory\n' >&2
  exit 1
fi
if [[ -n "${FAKE_HOST_OOM_WORKERS:-}" && "$*" == *"precompute_vjepa_features.py"* && "$*" == *"--resume-from-missing"* && "$*" == *"--num-workers ${FAKE_HOST_OOM_WORKERS}"* ]]; then
  printf 'RuntimeError: DataLoader worker (pid 123) is killed by signal: Killed.\n' >&2
  exit 1
fi
exit 0
""",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def test_v3_one_click_always_verifies_cache_identity_when_generation_is_skipped(tmp_path: Path) -> None:
    invocation_log = tmp_path / "invocations.log"
    fake_python = _fake_python(tmp_path)
    env = {
        **os.environ,
        "PYTHON_BIN": str(fake_python),
        "FAKE_INVOCATION_LOG": str(invocation_log),
        "ASK_CONFIG": "0",
        "RUN_NORMALIZER": "0",
        "RUN_VJEPA_CACHE": "0",
        "START_TRAINING": "0",
    }
    result = subprocess.run(
        ["bash", "scripts/one_click_train_v3_encoder.sh"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    invocations = invocation_log.read_text(encoding="utf-8")
    assert "prepare_v2_normalizers.py --config" in invocations
    assert "--mode check" in invocations
    assert "--mode verify" in invocations
    assert invocations.index("--mode check") < invocations.index("--mode verify")
    assert "precompute_vjepa_features.py" in invocations
    assert "--verify-only --verify-identities" in invocations
    assert "preflight_v3_data.py" in invocations
    assert "-m train.train" in invocations and "--dry-run" in invocations


def test_v3_launcher_uses_large_batch_with_oom_only_backoff() -> None:
    launcher = (REPO_ROOT / "scripts/one_click_train_v3_encoder.sh").read_text(encoding="utf-8")
    assert 'VJEPA_CACHE_BATCH_SIZE:-64' in launcher
    assert 'VJEPA_CACHE_DECODE_BATCH_SIZE:-8' in launcher
    assert 'VJEPA_CACHE_NUM_WORKERS:-32' in launcher
    assert 'VJEPA_CACHE_PREFETCH_FACTOR:-4' in launcher
    assert 'VJEPA_CACHE_MIN_NUM_WORKERS:-4' in launcher
    assert 'VJEPA_CACHE_WRITER_WORKERS:-16' in launcher
    assert "CUDA out of memory|OutOfMemoryError|CUDA error: out of memory" in launcher
    assert "grep -Eqi" in launcher
    assert 'VJEPA_CACHE_WORKER_START_METHOD:-fork' in launcher
    assert "--resume-from-missing" in launcher
    assert "v3_pipeline_marker.py" in launcher
    assert "marker_current cache" in launcher
    assert "marker_current smoke" in launcher
    assert "marker_current dry-run" in launcher


def test_v3_launcher_offers_sharded_dynamic_batch_config() -> None:
    launcher = (REPO_ROOT / "scripts/one_click_train_v3_encoder.sh").read_text(encoding="utf-8")
    assert "2) HDD safetensors shards + calibrated dynamic batch" in launcher
    assert '2) CONFIG_PATH="configs/train/v3_stage1_action_representation_sharded.yaml"' in launcher
    assert '3) CONFIG_PATH="configs/train/v3_stage1_action_representation.yaml"' in launcher
    assert "4) Ablation: SigLIP only" in launcher
    assert '4) CONFIG_PATH="configs/train/v3_stage1_action_representation_siglip_only.yaml"' in launcher
    assert "5) Ablation: SigLIP only (human + DexJoCo)" in launcher
    assert '5) CONFIG_PATH="configs/train/v3_stage1_action_representation_siglip_only_all_human_dexjoco.yaml"' in launcher
    assert "6) Ablation: iBOT only (action-only input)" in launcher
    assert '6) CONFIG_PATH="configs/train/v3_stage1_action_representation_ibot_only.yaml"' in launcher
    assert "7) Custom config path" in launcher
    assert '"${FEATURE_SOURCE}" == "raw_video" || "${FEATURE_SOURCE}" == "action_only"' in launcher
    assert 'SHARDED_MANAGED_ROOT="${SHARDED_SETTINGS[3]:-0}"' in launcher


def test_v3_decoder_launcher_offers_last4_config() -> None:
    launcher = Path("scripts/one_click_train_v3_decoder.sh").read_text(encoding="utf-8")

    assert "4) last4：融合最后 4 层" in launcher
    assert '4) CONFIG_PATH="configs/train/v3_stage1_action_decoder_last4.yaml"' in launcher
    assert "请输入选项 [1-4，默认 1]" in launcher


def test_v3_launcher_halves_batch_after_cuda_oom_and_resumes(tmp_path: Path) -> None:
    invocation_log = tmp_path / "invocations.log"
    fake_python = _fake_python(tmp_path)
    env = {
        **os.environ,
        "PYTHON_BIN": str(fake_python),
        "FAKE_INVOCATION_LOG": str(invocation_log),
        "FAKE_OOM_BATCH": "64",
        "ASK_CONFIG": "0",
        "RUN_NORMALIZER": "0",
        "RUN_VJEPA_CACHE": "1",
        "START_TRAINING": "0",
        "LOG_DIR": str(tmp_path / "logs"),
    }
    result = subprocess.run(
        ["bash", "scripts/one_click_train_v3_encoder.sh"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    invocations = invocation_log.read_text(encoding="utf-8")
    assert "--batch-size 64" in invocations
    assert "--batch-size 32" in invocations
    assert "retrying from missing cache entries" in result.stderr


def test_v3_launcher_halves_workers_after_host_oom_and_resumes(tmp_path: Path) -> None:
    invocation_log = tmp_path / "invocations.log"
    fake_python = _fake_python(tmp_path)
    env = {
        **os.environ,
        "PYTHON_BIN": str(fake_python),
        "FAKE_INVOCATION_LOG": str(invocation_log),
        "FAKE_HOST_OOM_WORKERS": "32",
        "ASK_CONFIG": "0",
        "RUN_NORMALIZER": "0",
        "RUN_VJEPA_CACHE": "1",
        "START_TRAINING": "0",
        "LOG_DIR": str(tmp_path / "logs"),
    }
    result = subprocess.run(
        ["bash", "scripts/one_click_train_v3_encoder.sh"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    invocations = invocation_log.read_text(encoding="utf-8")
    assert "--num-workers 32" in invocations
    assert "--num-workers 16" in invocations
    assert "Host-memory/DataLoader OOM" in result.stderr


def test_v3_one_click_stops_before_training_when_cache_verify_fails(tmp_path: Path) -> None:
    invocation_log = tmp_path / "invocations.log"
    fake_python = _fake_python(tmp_path)
    env = {
        **os.environ,
        "PYTHON_BIN": str(fake_python),
        "FAKE_INVOCATION_LOG": str(invocation_log),
        "FAKE_FAIL_PATTERN": "--verify-identities",
        "ASK_CONFIG": "0",
        "RUN_NORMALIZER": "0",
        "RUN_VJEPA_CACHE": "0",
        "START_TRAINING": "1",
        "USE_WANDB": "0",
    }
    result = subprocess.run(
        ["bash", "scripts/one_click_train_v3_encoder.sh"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 9
    assert "Per-task sampled dense-cache identity verification" in result.stderr
    invocations = invocation_log.read_text(encoding="utf-8")
    assert "--verify-identities" in invocations
    assert "--verify-samples-per-task 3" in invocations
    assert "preflight_v3_data.py" not in invocations
    assert "-m train.train" not in invocations
