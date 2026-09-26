from __future__ import annotations

import os
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stage1_one_click_menu_exposes_d324_action_blocks() -> None:
    launcher = (REPO_ROOT / "scripts" / "one_click_train_v2_stage1.sh").read_text(
        encoding="utf-8"
    )

    assert "6) D324 Action-Block + 198维动作解码（30步非重叠窗口）" in launcher
    assert '6) CONFIG_PATH="configs/train/v2_stage1_action_block_native44.yaml"' in launcher
    assert "D324 Action-Block + 198维动作解码" in launcher
    assert 'DEFAULT_RUN_NATIVE_ACTION_CACHE=1' not in launcher
    assert 'DEFAULT_RUN_VJEPA_CACHE=1' in launcher
    assert 'DEFAULT_VERIFY_VJEPA_CACHE=0' in launcher


def test_stage1_one_click_uses_python_bin_for_verify_and_training(tmp_path: Path) -> None:
    fake_python = tmp_path / "fake-python"
    invocation_log = tmp_path / "invocations.log"
    fake_python.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "${FAKE_INVOCATION_LOG}"
exit 0
""",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)

    env = {
        **os.environ,
        "PYTHON_BIN": str(fake_python),
        "FAKE_INVOCATION_LOG": str(invocation_log),
        "ASK_CONFIG": "0",
        "RUN_NORMALIZER": "0",
        "RUN_VJEPA_CACHE": "0",
        "VERIFY_VJEPA_CACHE": "1",
        "RUN_DATA_PREFLIGHT": "0",
        "RUN_MODEL_PREFLIGHT": "0",
        "START_TRAINING": "1",
        "USE_WANDB": "0",
    }
    result = subprocess.run(
        ["bash", "scripts/one_click_train_v2_stage1.sh"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    invocations = invocation_log.read_text(encoding="utf-8")
    assert "precompute_vjepa_features.py" in invocations
    assert "--verify-only" in invocations
    assert "-m train.train" in invocations
