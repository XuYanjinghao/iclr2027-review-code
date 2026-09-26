"""DexJoCo benchmark 闭环验证入口。

该脚本运行在 Windows 仿真侧：它加载 DexJoCo 环境工厂，向 WSL bridge 请求
动作 chunk，并把动作通过 DexJoCoActionAdapter 后送回环境。
"""

from __future__ import annotations

import argparse
import importlib
import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Protocol

import numpy as np

from dex_runtime.remote_bridge.dexjoco.adapter import DexJoCoActionAdapter, DexJoCoActionAdapterConfig
from dex_runtime.remote_bridge.dexjoco.client import DexJoCoBridgeClient


class DexJoCoEnvProtocol(Protocol):
    def reset(self, **kwargs: Any) -> Any: ...

    def step(self, action: np.ndarray) -> Any: ...


@dataclass(frozen=True)
class ClosedLoopConfig:
    base_url: str
    demo_id: str
    demo_path: str
    robot_id: str
    task_id: Optional[str]
    episode_id: Optional[str]
    max_steps: int
    exec_horizon: int
    mode: str
    timeout: float


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行 DexJoCo benchmark 的 Windows<->WSL 闭环验证。")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--demo-id", default="dexjoco_demo_001")
    parser.add_argument("--demo-path", default="/path/to/workspace/processed_data_384/DexJoCo-Datasets-LeRobot-converted")
    parser.add_argument("--robot-id", default="dexhand")
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--episode-id", default=None)
    parser.add_argument("--env-factory", default=None, help="形如 package.module:create_env 的 DexJoCo 环境工厂")
    parser.add_argument("--env-kwargs", default=None, help="传给环境工厂的 JSON 字符串")
    parser.add_argument("--mode", choices=("infer", "zero", "sine", "print"), default="infer")
    parser.add_argument("--action-format", choices=("d324", "raw22", "raw44", "custom"), default="d324")
    parser.add_argument("--hand-mode", choices=("auto", "left", "right", "both"), default="auto")
    parser.add_argument("--exec-horizon", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--dry-run", action="store_true", help="不加载环境，只检查 bridge 和动作形状")
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = ClosedLoopConfig(
        base_url=args.base_url,
        demo_id=args.demo_id,
        demo_path=args.demo_path,
        robot_id=args.robot_id,
        task_id=args.task_id,
        episode_id=args.episode_id,
        max_steps=max(1, int(args.max_steps)),
        exec_horizon=max(1, int(args.exec_horizon)),
        mode=str(args.mode),
        timeout=float(args.timeout),
    )
    env = None if args.dry_run else _build_env(args.env_factory, args.env_kwargs)
    adapter = DexJoCoActionAdapter(
        DexJoCoActionAdapterConfig(
            action_format=args.action_format,
            hand_mode=args.hand_mode,
            max_delta=None,
            smoothing_alpha=1.0,
        )
    )
    client = DexJoCoBridgeClient(cfg.base_url, timeout=cfg.timeout)
    return run_closed_loop(env, client, adapter, cfg)


def run_closed_loop(
    env: Optional[DexJoCoEnvProtocol],
    client: DexJoCoBridgeClient,
    adapter: DexJoCoActionAdapter,
    cfg: ClosedLoopConfig,
) -> int:
    print("检查 WSL bridge health...")
    print(client.health())
    if cfg.mode in {"infer", "print"}:
        print(f"编码 demo: id={cfg.demo_id}, path={cfg.demo_path}")
        print(client.encode_demo(cfg.demo_id, cfg.demo_path, task_id=cfg.task_id, episode_id=cfg.episode_id))

    if env is not None:
        _reset_env(env, task_id=cfg.task_id, episode_id=cfg.episode_id)

    step = 0
    while step < cfg.max_steps:
        proprio = _get_proprio_d324(env)
        rgb = _get_rgb(env)
        action_chunk = _predict_action_chunk(cfg, client, proprio, rgb, step)
        print(f"step={step} mode={cfg.mode} action_chunk={action_chunk.shape}")

        for action_d324 in action_chunk[: cfg.exec_horizon]:
            target = adapter.adapt(action_d324)
            if env is not None and cfg.mode == "infer":
                env.step(target.action)
            elif cfg.mode == "print":
                print(
                    "target "
                    f"format={target.action_format} shape={target.action.shape} "
                    f"active_hands={target.metadata.get('active_hands')}"
                )
            step += 1
            if step >= cfg.max_steps or _env_done(env):
                break

        if _env_done(env):
            break

    metrics = _env_metrics(env)
    if metrics:
        print(f"DexJoCo metrics: {metrics}")
    return 0


def _predict_action_chunk(
    cfg: ClosedLoopConfig,
    client: DexJoCoBridgeClient,
    proprio: np.ndarray,
    rgb: Optional[np.ndarray],
    step: int,
) -> np.ndarray:
    if cfg.mode in {"infer", "print"}:
        return client.infer(
            robot_id=cfg.robot_id,
            step=step,
            proprio_d324=proprio,
            rgb=rgb,
            task_id=cfg.task_id,
            episode_id=cfg.episode_id,
        )
    if cfg.mode == "zero":
        return np.zeros((50, 324), dtype=np.float32)
    if cfg.mode == "sine":
        phase = step / 20.0
        values = 0.1 * np.sin(np.linspace(0.0, 2.0 * math.pi, 50 * 324, dtype=np.float32) + phase)
        return values.reshape(50, 324).astype(np.float32)
    raise ValueError(f"不支持的 mode: {cfg.mode}")


def _build_env(factory_spec: Optional[str], kwargs_json: Optional[str]) -> DexJoCoEnvProtocol:
    if not factory_spec:
        raise ValueError("需要 --env-factory package.module:create_env，或使用 --dry-run")
    module_name, sep, attr = factory_spec.partition(":")
    if not sep:
        raise ValueError("--env-factory 格式应为 package.module:create_env")
    kwargs = _loads_json(kwargs_json)
    factory: Callable[..., DexJoCoEnvProtocol] = getattr(importlib.import_module(module_name), attr)
    return factory(**kwargs)


def _loads_json(value: Optional[str]) -> dict[str, Any]:
    if not value:
        return {}
    import json

    data = json.loads(value)
    if not isinstance(data, dict):
        raise ValueError("--env-kwargs 必须是 JSON object")
    return data


def _reset_env(env: DexJoCoEnvProtocol, *, task_id: Optional[str], episode_id: Optional[str]) -> None:
    kwargs = {k: v for k, v in {"task_id": task_id, "episode_id": episode_id}.items() if v is not None}
    try:
        env.reset(**kwargs)
    except TypeError:
        env.reset()


def _get_proprio_d324(env: Optional[DexJoCoEnvProtocol]) -> np.ndarray:
    if env is None:
        return np.zeros(324, dtype=np.float32)
    for name in ("get_proprio_d324", "get_state_d324", "get_observation_state"):
        fn = getattr(env, name, None)
        if callable(fn):
            value = np.asarray(fn(), dtype=np.float32).reshape(-1)
            if value.shape == (324,):
                return value
    obs = getattr(env, "last_obs", None)
    if isinstance(obs, dict):
        for key in ("proprio_d324", "state_d324", "observation.state", "state"):
            if key in obs:
                value = np.asarray(obs[key], dtype=np.float32).reshape(-1)
                if value.shape == (324,):
                    return value
    raise ValueError("DexJoCo env 需要提供 324 维 proprio/state。可实现 get_proprio_d324()。")


def _get_rgb(env: Optional[DexJoCoEnvProtocol]) -> Optional[np.ndarray]:
    if env is None:
        return None
    for name in ("get_rgb", "render_rgb", "get_camera_rgb"):
        fn = getattr(env, name, None)
        if callable(fn):
            rgb = fn()
            if rgb is None:
                return None
            arr = np.asarray(rgb)
            if arr.ndim == 3 and arr.shape[-1] == 3:
                return arr.astype(np.uint8, copy=False)
    return None


def _env_done(env: Optional[DexJoCoEnvProtocol]) -> bool:
    if env is None:
        return False
    for name in ("is_done", "done"):
        value = getattr(env, name, None)
        if callable(value):
            return bool(value())
        if isinstance(value, bool):
            return value
    return False


def _env_metrics(env: Optional[DexJoCoEnvProtocol]) -> Any:
    if env is None:
        return None
    for name in ("metrics", "get_metrics", "evaluate"):
        value = getattr(env, name, None)
        if callable(value):
            return value()
        if value is not None:
            return value
    return None


if __name__ == "__main__":
    raise SystemExit(main())
