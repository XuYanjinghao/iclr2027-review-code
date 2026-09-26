"""Architecture tests for the inference/runtime dependency boundary."""

from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).parent.parent


def _imports_under(root: Path) -> set[str]:
    imports: set[str] = set()
    for path in root.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
            elif isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
    return imports


def test_infer_does_not_depend_on_dex_runtime() -> None:
    forbidden = {
        name
        for name in _imports_under(REPO_ROOT / "infer")
        if name == "dex_runtime" or name.startswith("dex_runtime.")
    }
    assert not forbidden


def test_runtime_infra_reaches_models_only_through_infer() -> None:
    forbidden_roots = {"dataset", "models", "train"}
    direct = {
        name
        for name in _imports_under(REPO_ROOT / "dex_runtime" / "infra")
        if name.split(".", 1)[0] in forbidden_roots
    }
    assert not direct


def test_obsolete_runtime_bridge_package_is_absent() -> None:
    assert not (REPO_ROOT / "runtime_bridge").exists()


def test_inference_and_service_configs_have_separate_owners() -> None:
    infer_configs = {path.name for path in (REPO_ROOT / "infer" / "configs").glob("*.yaml")}
    runtime_configs = {
        path.name for path in (REPO_ROOT / "dex_runtime" / "infra" / "configs").glob("*.yaml")
    }
    assert "v2_stage2_direct_state_latent_space_raw_video.yaml" in infer_configs
    assert "dexjoco_vjepa_precompute.yaml" in infer_configs
    assert runtime_configs == {
        "server.yaml",
        "dexjoco_v2_stage2.yaml",
        "dexjoco_v2_stage2_raw_video.yaml",
        "dexjoco_v2_stage2_windows.yaml",
    }
