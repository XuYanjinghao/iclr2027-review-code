"""ASGI application entrypoint for the runtime bridge."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from fastapi import FastAPI
from infer.policy import PolicyBackendConfig, create_policy_backend

from dex_runtime.infra.contracts.action_contract import ActionContract
from dex_runtime.infra.runners.base import RunnerConfig, RuntimeRunner
from dex_runtime.infra.runners.dummy_runner import DummyRunner
from dex_runtime.infra.runners.policy_runner import PolicyRunner
from dex_runtime.infra.server.routes import create_router


def _load_yaml(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"bridge config not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _env(name: str, default: Any = None) -> Any:
    value = os.getenv(name)
    if value is not None:
        return value
    return default


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def build_runner(config_path: Optional[str] = None) -> RuntimeRunner:
    raw = _load_yaml(config_path or _env("DEX_RUNTIME_CONFIG"))
    server_cfg = dict(raw.get("server", {}))
    model_cfg = dict(raw.get("model", {}))
    action_cfg = dict(raw.get("action", {}))
    data_cfg = dict(raw.get("data", {}))

    mode = _env("DEX_RUNTIME_MODE", server_cfg.get("mode", "dummy"))
    contract = ActionContract(
        action_space=str(action_cfg.get("action_space", "mano_d324")),
        horizon=int(action_cfg.get("horizon", 50)),
        dof=int(action_cfg.get("dof", 324)),
        normalized=bool(action_cfg.get("normalized", False)),
    )
    stats_path = model_cfg.get("stats_path", data_cfg.get("statistics_path"))
    if stats_path is None and mode != "v2_stage2":
        stats_path = "dataset/preprocess_stats_stage2_residual.json"

    cfg = RunnerConfig(
        mode=mode,
        action_contract=contract,
        device=str(model_cfg.get("device", _env("DEX_RUNTIME_DEVICE", "cuda"))),
        dummy_pattern=str(server_cfg.get("dummy_pattern", "zero")),
        benchmark_id=str(server_cfg.get("benchmark_id", raw.get("benchmark_id", "unknown"))),
    )
    if mode == "dummy":
        return DummyRunner(cfg)
    backend = create_policy_backend(
        PolicyBackendConfig(
            mode=str(mode),
            device=cfg.device,
            config_path=str(model_cfg.get("config_path", "configs/train/stage2_vitra_config.yaml")),
            checkpoint_path=_env("DEX_RUNTIME_CHECKPOINT", model_cfg.get("checkpoint_path")),
            intent_checkpoint_path=model_cfg.get("intent_checkpoint_path"),
            stats_path=stats_path,
            use_amp=bool(model_cfg.get("use_amp", True)),
            allow_missing_action_normalizer_metadata=_as_bool(
                _env(
                    "DEX_RUNTIME_TRUST_LEGACY_CHECKPOINT_NORMALIZER",
                    model_cfg.get("trust_legacy_checkpoint_normalizer", False),
                )
            ),
            allow_mismatched_action_normalizer_metadata=_as_bool(
                _env(
                    "DEX_RUNTIME_ALLOW_MISMATCHED_CHECKPOINT_NORMALIZER",
                    model_cfg.get("allow_mismatched_checkpoint_normalizer", False),
                )
            ),
        )
    )
    return PolicyRunner(cfg, backend)


def create_app(runner: Optional[RuntimeRunner] = None) -> FastAPI:
    app = FastAPI(title="Dex Runtime Bridge", version="0.1.0")
    app.include_router(create_router(runner or build_runner()))
    return app


app = create_app()
