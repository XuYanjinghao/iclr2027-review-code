from __future__ import annotations

import os
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_first_run_resumes_incomplete_stage1_cache_then_continues(tmp_path: Path) -> None:
    """A first-run cache recheck returning 2 must resume instead of exiting."""

    fake_python = tmp_path / "fake-python"
    invocation_log = tmp_path / "invocations.log"
    check_count = tmp_path / "check-count"
    fake_python.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "${FAKE_INVOCATION_LOG}"

case "$*" in
    *ensure_stage1_latent_cache_stage2.py*)
        count=0
        if [[ -f "${FAKE_CHECK_COUNT}" ]]; then
            count="$(<"${FAKE_CHECK_COUNT}")"
        fi
        count=$((count + 1))
        printf '%s\n' "${count}" > "${FAKE_CHECK_COUNT}"
        # Initial check: missing. First postcompute check: still incomplete.
        # Second postcompute check: complete.
        if [[ "${count}" -lt 3 ]]; then
            exit 2
        fi
        exit 0
        ;;
    *precompute_stage1_latents_stage2.py*)
        exit 0
        ;;
    -c*)
        # Select the cached-VJEPA branch; the exact branch is irrelevant here.
        exit 1
        ;;
    *)
        exit 0
        ;;
esac
""",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)

    env = {
        **os.environ,
        "PYTHON_BIN": str(fake_python),
        "FAKE_INVOCATION_LOG": str(invocation_log),
        "FAKE_CHECK_COUNT": str(check_count),
        "CONFIG_PATH": "configs/train/v2_stage2_encoded_state_latent_space_REPA.yaml",
        "ASK_CONFIG": "0",
        "RUN_NORMALIZER": "0",
        "RUN_VJEPA_CACHE": "0",
        "RUN_STAGE1_LATENT_CACHE": "1",
        "RUN_DATA_PREFLIGHT": "0",
        "RUN_MODEL_PREFLIGHT": "0",
        "START_TRAINING": "0",
    }
    result = subprocess.run(
        ["bash", "scripts/one_click_train_v2_stage2.sh"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    invocations = invocation_log.read_text(encoding="utf-8")
    assert invocations.count("ensure_stage1_latent_cache_stage2.py") == 3
    assert invocations.count("precompute_stage1_latents_stage2.py") == 2
    assert "第 1/4 次" in result.stdout
    assert "第 2/4 次" in result.stdout
    assert "仍有缺失项，将自动 resume 补齐" in result.stdout
    assert "预计算与完整性校验通过，继续执行后续训练流水线" in result.stdout
    assert "[4/6] RUN_DATA_PREFLIGHT=0" in result.stdout
    assert "[6/6] START_TRAINING=0" in result.stdout


def test_incompatible_stage1_cache_is_rebuilt_with_overwrite(tmp_path: Path) -> None:
    fake_python = tmp_path / "fake-python"
    invocation_log = tmp_path / "invocations.log"
    check_count = tmp_path / "check-count"
    fake_python.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "${FAKE_INVOCATION_LOG}"

case "$*" in
    *ensure_stage1_latent_cache_stage2.py*)
        count=0
        if [[ -f "${FAKE_CHECK_COUNT}" ]]; then
            count="$(<"${FAKE_CHECK_COUNT}")"
        fi
        count=$((count + 1))
        printf '%s\n' "${count}" > "${FAKE_CHECK_COUNT}"
        [[ "${count}" -eq 1 ]] && exit 3
        exit 0
        ;;
    -c*) exit 1 ;;
    *) exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)

    env = {
        **os.environ,
        "PYTHON_BIN": str(fake_python),
        "FAKE_INVOCATION_LOG": str(invocation_log),
        "FAKE_CHECK_COUNT": str(check_count),
        "CONFIG_PATH": "configs/train/v2_stage2_encoded_state_latent_space_REPA.yaml",
        "ASK_CONFIG": "0",
        "RUN_NORMALIZER": "0",
        "RUN_VJEPA_CACHE": "0",
        "RUN_STAGE1_LATENT_CACHE": "1",
        "RUN_DATA_PREFLIGHT": "0",
        "RUN_MODEL_PREFLIGHT": "0",
        "START_TRAINING": "0",
    }
    result = subprocess.run(
        ["bash", "scripts/one_click_train_v2_stage2.sh"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    invocations = invocation_log.read_text(encoding="utf-8")
    precompute_lines = [
        line
        for line in invocations.splitlines()
        if "precompute_stage1_latents_stage2.py" in line
    ]
    assert len(precompute_lines) == 1
    assert "--overwrite" in precompute_lines[0]
    assert "检测到 metadata/normalizer 不兼容" in result.stdout
