"""Run DexJoCo on Windows with either local or HTTP D324 policy inference."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Protocol

if platform.system() == "Windows":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import imageio
import numpy as np
import yaml

from dex_runtime.episode_ranges import episode_bounds, resume_episode_index, replay_reset_prefix
from .vendor import ensure_vendored_dexjoco

ensure_vendored_dexjoco()
from dexjoco_openpi_client.dexjoco_openpi_env import DexJoCoOpenPIEnv

from .d324_adapter import D324AdapterConfig, DexJoCoD324Adapter
from .demo_replay import load_replay_episode, slice_replay_vectors
from .http_policy_client import ACTION_DOF, ACTION_HORIZON, DexJoCoRequestSpec, DexJoCoWSLClient
from .local_policy_client import (
    DEFAULT_CHECKPOINT,
    DEFAULT_MODEL_CONFIG,
    DEFAULT_STATS,
    DexJoCoLocalPolicyClient,
)


VENDORED_SIM_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "dexjoco_sim"
DEFAULT_CONFIG = VENDORED_SIM_ROOT / "configs" / "rand_obj" / "water_plant.yaml"
DEFAULT_REMOTE_DEMO_PATH = "/path/to/DexJoCo-Datasets-LeRobot-converted"
DEFAULT_LOCAL_DEMO_PATH = str(Path(__file__).resolve().parents[2].parent / "processed_data")


class PolicyClient(Protocol):
    def validate_health(self) -> dict[str, Any]: ...

    def reset_episode(self) -> Any: ...

    def encode_demo(
        self,
        demo_id: str,
        demo_path: str | None,
        *,
        task_id: str,
        episode_id: str | None = None,
    ) -> Any: ...

    def act_strict(self, **kwargs: Any) -> Any: ...


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path, help="DexJoCo YAML under configs/rand_obj or rand_full.")
    parser.add_argument("--backend", choices=("local", "http"), default="local")
    parser.add_argument("--base-url", default="http://localhost:8000", help="HTTP bridge base URL when --backend=http.")
    parser.add_argument("--demo-id", default=None, help="Demo id sent to /encode_demo. Defaults to <task>_epNNN.")
    parser.add_argument(
        "--demo-path",
        default=None,
        help="Demo path. Local default is ../processed_data next to this repo; HTTP default is the WSL path.",
    )
    parser.add_argument("--robot-id", default="dexhand")
    parser.add_argument("--platform-id", default="dexjoco_windows")
    parser.add_argument(
        "--runner-mode",
        choices=("auto", "v2_stage2", "v3_stage2", "dexjoco_dp_t", "dummy"),
        default="auto",
        help="Local runner. 'auto' resolves it from the policy config simulation/experiment fields.",
    )
    parser.add_argument("--policy-config", default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--checkpoint-path", default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--stats-path",
        default=DEFAULT_STATS,
        help="Optional action normalizer override. Empty uses the policy config/checkpoint statistics_path.",
    )
    parser.add_argument(
        "--latent-stats-path",
        default=None,
        help="Optional V3 action-latent statistics override.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--visual-mode",
        choices=("auto", "synthetic", "rgb", "features"),
        default="auto",
        help="Policy visual input. 'auto' resolves it from the policy config simulation section.",
    )
    parser.add_argument("--infer-path", default="/infer")
    parser.add_argument("--act-path", default="/act")
    parser.add_argument("--observe-path", default="/observe")
    parser.add_argument("--strict-act-path", default="/act_strict")
    parser.add_argument("--strict-observe-path", default="/observe_strict")
    parser.add_argument("--health-path", default="/health")
    parser.add_argument("--reset-path", default="/reset_episode")
    parser.add_argument("--encode-demo-path", default="/encode_demo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-range", type=int, nargs=2, metavar=("START", "END"),
                        help="Evaluate zero-based global episode interval [START,END), preserving the base seed/reset stream.")
    parser.add_argument("--rand-full", action="store_true")
    parser.add_argument("--randomize-dynamics", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        help="Result directory. Defaults to outputs/simulation/<task>_d324_seed<seed>.",
    )
    parser.add_argument("--render-mode", choices=("rgb_array", "human"), default="rgb_array")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing episode_results.json without overwriting completed videos.",
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--exec-horizon",
        type=int,
        default=1,
        help=(
            "Actions executed between policy observations in infer/print mode. "
            "Default 1 preserves adjacent proprio and RGB history; use act-infer for buffered chunks."
        ),
    )
    parser.add_argument("--return-horizon", type=int, default=4)
    parser.add_argument(
        "--execution-mode",
        choices=("auto", "legacy", "strict_scheduler", "strict_rtc", "official_dp", "dexjoco_official"),
        default="legacy",
        help="'auto' selects strict_rtc when the backend supports differentiable PI RTC; otherwise strict_scheduler.",
    )
    parser.add_argument(
        "--official-replan-ratio", type=float, default=0.8,
        help="DexJoCo OpenPI buffer threshold: remaining actions < ratio * 30 (default 0.8).",
    )
    parser.add_argument("--official-overlap-mode", choices=("blend", "replace"), default="blend",
                        help="Official queue overlap: blend normally, or replace directly without fusion.")
    parser.add_argument("--official-blend-window", type=int, default=0,
                        help="Blend only the first N overlapping actions; 0 keeps the full official overlap.")
    parser.add_argument("--official-fast-observations", action="store_true",
                        help="Avoid unused proprio conversions and redundant RGB copies; preserve rendering, dense frames and environment pacing.")
    parser.add_argument("--controller-hz", type=float, default=50.0)
    parser.add_argument("--policy-hz", type=float, default=20.0)
    parser.add_argument("--latency-safety-margin-ms", type=float, default=40.0)
    parser.add_argument("--rtc-execute-horizon", type=int, default=12)
    parser.add_argument("--max-rtc-delay-steps", type=int, default=12)
    parser.add_argument(
        "--rtc-prefix-attention-schedule",
        choices=("exp", "linear", "ones", "zeros"),
        default="exp",
    )
    parser.add_argument("--rtc-max-guidance-weight", type=float, default=5.0)
    parser.add_argument(
        "--official-dp-replan-ratio",
        type=float,
        default=0.5,
        help="Official DexJoCo DP buffer threshold ratio (reference default: 0.5).",
    )
    parser.add_argument(
        "--action-start-offset",
        type=int,
        default=0,
        help="Skip this many predicted actions at the front of each returned chunk before execution.",
    )
    parser.add_argument("--max-steps-per-episode", type=int, default=0, help="0 means run until task termination.")
    parser.add_argument(
        "--action-interval-ms",
        type=float,
        default=0.0,
        help="Wall-clock interval between executed actions in milliseconds; 0 disables pacing.",
    )
    parser.add_argument(
        "--action-interpolation-steps",
        type=int,
        default=1,
        help="Number of execution segments per model target transition; 1 disables interpolation.",
    )
    parser.add_argument("--pad-state-dim46", action="store_true")
    parser.add_argument(
        "--rgb-key",
        default="auto",
        help=(
            "RGB source. 'model' builds the camera slots expected by the local v2 model; "
            "any other value keeps the legacy single-image key behavior."
        ),
    )
    parser.add_argument("--jpeg-quality", type=int, default=80, help="JPEG quality for RGB frames sent to HTTP bridge.")
    parser.add_argument(
        "--observe-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="每个 /observe 都发送多相机图像以维护连续历史；可用 --no-observe-images 关闭。",
    )
    parser.add_argument(
        "--zero-proprio",
        "--zero-propro",
        dest="zero_proprio",
        action="store_true",
        help="Send an all-zero D324 proprio vector to the policy during infer/act/observe requests.",
    )
    parser.add_argument(
        "--mode",
        choices=("infer", "print", "act-infer", "act-print", "zero", "sine", "demo-replay"),
        default="infer",
    )
    parser.add_argument(
        "--replay-episode-index",
        type=int,
        default=0,
        help="processed_data episode_index to replay when --mode=demo-replay. Additional --episodes increment it.",
    )
    parser.add_argument(
        "--replay-start-frame",
        type=int,
        default=0,
        help="First frame in the converted episode to feed to the simulator when --mode=demo-replay.",
    )
    parser.add_argument(
        "--replay-frame-stride",
        type=int,
        default=1,
        help="Use every Nth converted frame during --mode=demo-replay.",
    )
    parser.add_argument(
        "--replay-column",
        choices=("action", "observation.state"),
        default="action",
        help="Parquet D324 column to replay. Use action for converted control targets; observation.state for pose traces.",
    )
    parser.add_argument("--single-arm-side", choices=("right", "left"), default="right")
    parser.add_argument(
        "--hand-qpos-source",
        choices=("allegro_fk", "first16", "zeros"),
        default="allegro_fk",
        help="D162->Allegro hand conversion. Use allegro_fk for full evaluation; first16/zeros are smoke-test fallbacks.",
    )
    parser.add_argument(
        "--dual-arm-hand-mapping",
        choices=("canonical", "legacy_swapped"),
        default="canonical",
        help=(
            "Dual-arm D324<->DexJoCo raw hand mapping. canonical uses D324 [left|right] "
            "and raw44 [right|left]; legacy_swapped reproduces the previous swapped mapping for A/B diagnostics."
        ),
    )
    parser.add_argument(
        "--allegro-model-path",
        default=None,
        help="Path to the Wonik Allegro MJCF model folder. Defaults to assets/robots/wonik_allegro.",
    )
    parser.add_argument("--max-wrist-delta", type=float, default=None)
    parser.add_argument("--max-hand-delta", type=float, default=None)
    parser.add_argument(
        "--delta-limiter-config",
        default=str(Path(__file__).resolve().parents[2] / "configs" / "dex_runtime_delta_limits_d324_v2.json"),
        help="训练数据专家动作逐步差分生成的部署阈值 JSON。",
    )
    parser.add_argument(
        "--disable-delta-limiter",
        action="store_true",
        help="仅用于诊断；正式在线执行默认启用腕部与手指 delta limiter。",
    )
    parser.add_argument("--stop-after-completed-episodes", type=int, default=0,
                        help="Yield after N complete episodes, preserving the original episode budget for resume.")
    parser.add_argument("--official-legacy-delta-limiter", action="store_true",
                        help="Diagnostic only: apply the legacy limiter after official overlap blending.")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--video-episodes", type=int, default=0,
                        help="Record only the first N episodes; 0 records all unless --no-video.")
    parser.add_argument("--profile-timing", action="store_true", help="Print per-step timing breakdowns.")
    parser.add_argument("--profile-every", type=int, default=1, help="Print timing every N env steps when profiling.")
    parser.add_argument("--debug-wrist", action="store_true", help="Print D324 wrist current/target deltas before execution.")
    parser.add_argument("--debug-wrist-all-hands", action="store_true", help="With --debug-wrist, print both D324 hand halves.")
    parser.add_argument("--skip-healthcheck", action="store_true")
    parser.add_argument("--skip-policy-reset", "--skip-wsl-reset", dest="skip_policy_reset", action="store_true")
    parser.add_argument("--skip-encode-demo", action="store_true")
    parser.add_argument(
        "--trust-legacy-checkpoint-normalizer",
        "--trust_legacy_checkpoint_normalizer",
        action="store_true",
        help=(
            "Allow loading an old v2 Stage-2 checkpoint that lacks action_normalizer metadata. "
            "Use only after confirming it was trained with the current policy stats."
        ),
    )
    parser.add_argument(
        "--allow-synthetic-demo",
        "--allow-synthetic-inputs",
        dest="allow_synthetic_demo",
        action="store_true",
        help="Allow synthetic zero-intent demos or synthetic visual inputs for local smoke tests. Do not use for full evaluation.",
    )
    parser.add_argument(
        "--allow-mismatched-checkpoint-normalizer",
        "--allow_mismatched_checkpoint_normalizer",
        action="store_true",
        help=(
            "UNSAFE diagnostic override: allow only the checkpoint/action-normalizer "
            "SHA256 to differ. Representation and normalization semantics remain strict."
        ),
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args)


def _resolve_delta_limiter_args(args: argparse.Namespace) -> None:
    """优先使用显式 CLI，其次使用数据统计部署文件，最后使用保守安全默认值。"""
    if bool(getattr(args, "disable_delta_limiter", False)):
        args.max_wrist_delta = None
        args.max_hand_delta = None
        return

    config_values: dict[str, Any] = {}
    config_path = Path(str(getattr(args, "delta_limiter_config", ""))).expanduser()
    if config_path.is_file():
        config_values = json.loads(config_path.read_text(encoding="utf-8"))
        if config_values.get("data_schema") != "d324_state_action_v2":
            raise ValueError(
                f"delta limiter 配置 {config_path} 的 data_schema 不兼容: "
                f"{config_values.get('data_schema')!r}"
            )

    if args.max_wrist_delta is None:
        args.max_wrist_delta = float(config_values.get("max_wrist_delta", 0.03))
    if args.max_hand_delta is None:
        args.max_hand_delta = float(config_values.get("max_hand_delta", 0.15))


def run(args: argparse.Namespace) -> int:
    if not 0.0 < args.official_replan_ratio <= 1.0:
        raise ValueError("official_replan_ratio must be in (0, 1]")
    _resolve_policy_simulation_args(args)
    _resolve_delta_limiter_args(args)
    _configure_mujoco_gl(args.render_mode)
    _set_seed(args.seed)
    args.demo_path = args.demo_path or (
        DEFAULT_LOCAL_DEMO_PATH
        if args.backend == "local" or args.mode == "demo-replay"
        else DEFAULT_REMOTE_DEMO_PATH
    )
    _validate_demo_args(args)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    env_name = cfg["env_name"]
    _validate_local_demo_data(args, env_name)
    camera_mapping = cfg["camera_mapping"]
    dual_arm = cfg["robot_type"] == "dual_arm"
    output_dir = _make_output_dir(args.output, env_name, args.rand_full, args.seed)

    if args.episodes <= 0:
        print("No episodes requested; configuration and CLI wiring are valid.")
        return 0

    episode_start, episode_end = episode_bounds(args.episodes, getattr(args, "episode_range", None))
    client = _build_policy_client(args) if _mode_uses_policy(args.mode) else None
    if client is not None and (not args.skip_healthcheck or args.execution_mode == "auto"):
        health = client.validate_health()
        if args.execution_mode == "auto":
            args.execution_mode = (
                "strict_rtc" if bool(health.get("rtc_supported", False)) else "strict_scheduler"
            )
            print(
                "Automatic execution mode: "
                f"{args.execution_mode} (rtc_supported={bool(health.get('rtc_supported', False))})"
            )
        if not args.skip_healthcheck:
            print(f"Policy health: {health}")
    if client is not None and bool(getattr(args, "zero_proprio", False)):
        print("Policy proprio input: zeroed D324 vector")

    env = DexJoCoOpenPIEnv(
        env_name=env_name,
        camera_mapping=camera_mapping,
        seed=args.seed,
        rand_full=args.rand_full,
        randomize_dynamics=args.randomize_dynamics,
        dual_arm=dual_arm,
        prompt=cfg["prompt"],
        render_mode=args.render_mode,
        pad_state_dim46=args.pad_state_dim46,
        password=cfg.get("password"),
    )
    adapter = DexJoCoD324Adapter(
        D324AdapterConfig(
            single_arm_side=args.single_arm_side,
            hand_qpos_source=args.hand_qpos_source,
            dual_arm_hand_mapping=args.dual_arm_hand_mapping,
            allegro_model_path=args.allegro_model_path,
            max_wrist_delta=args.max_wrist_delta,
            max_hand_delta=args.max_hand_delta,
        )
    )

    env.start()
    try:
        results_path = output_dir / "episode_results.json"
        if args.resume and results_path.is_file():
            payload = json.loads(results_path.read_text(encoding="utf-8"))
            requested = int(payload.get("episodes_requested", args.episodes))
            if requested != int(args.episodes):
                raise ValueError(
                    f"resume episode budget mismatch: existing={requested}, requested={args.episodes}"
                )
            episode_results = list(payload.get("results", []))
            if len(episode_results) > int(args.episodes):
                raise ValueError("resume results contain more episodes than requested")
            successes = sum(int(result.get("success", False)) for result in episode_results)
            start_episode = resume_episode_index(episode_results, episode_start, episode_end, args.seed)
            print(f"恢复评测：已完成 {start_episode}/{args.episodes}，从下一回合继续", flush=True)
        else:
            successes = 0
            episode_results: list[dict[str, Any]] = []
            start_episode = episode_start
            _write_episode_results(output_dir, args.episodes, episode_results, episode_range=getattr(args,"episode_range",None))
        if getattr(args,"episode_range",None) is not None:
            print(f"Replaying {start_episode} scene resets for global episode range [{episode_start},{episode_end})",flush=True)
            replay_reset_prefix(env,start_episode)
        for episode in range(start_episode, episode_end):
            if args.stop_after_completed_episodes > 0 and episode >= args.stop_after_completed_episodes:
                print(f"Yielding after {episode} complete episodes for priority evaluation", flush=True)
                break
            print(f"开始回合 {episode + 1}/{args.episodes}", flush=True)
            scheduling_metrics: dict[str, Any] = {}
            episode_success = _run_episode(
                env=env,
                adapter=adapter,
                client=client,
                env_name=env_name,
                dual_arm=dual_arm,
                episode=episode,
                seed=args.seed + episode,
                args=args,
                output_dir=output_dir,
                scheduling_metrics=scheduling_metrics,
            )
            successes += int(episode_success)
            episode_results.append(
                {
                    "episode": episode + 1,
                    "seed": args.seed + episode,
                    "success": bool(episode_success),
                    "result": "success" if episode_success else "failure",
                    "execution_mode": args.execution_mode,
                    "scheduling": scheduling_metrics,
                }
            )
            _write_episode_results(output_dir, args.episodes, episode_results, episode_range=getattr(args,"episode_range",None))
            result_sequence_zh = "、".join(
                "成功" if result["success"] else "失败" for result in episode_results
            )
            completed_episodes = len(episode_results)
            current_rate = 100 * successes / completed_episodes
            print(
                f"当前进度 {completed_episodes}/{args.episodes}：{result_sequence_zh}；"
                f"成功率 {successes}/{completed_episodes} ({current_rate:.1f}%)",
                flush=True,
            )

        result_sequence_zh = "、".join(
            "成功" if result["success"] else "失败" for result in episode_results
        )
        print(f"\n最终逐回合结果：{result_sequence_zh}", flush=True)
        print(
            f"最终成功率：{successes}/{args.episodes} ({100 * successes / args.episodes:.1f}%)",
            flush=True,
        )
        marker = output_dir / f"success_rate_{successes}_{args.episodes}.txt"
        if marker.exists():
            marker = output_dir / f"success_rate_{successes}_{args.episodes}_{int(time.time())}.txt"
        try:
            marker.touch()
        except OSError as e:
            print(f"Warning: unable to write success marker {marker}: {e}")
    finally:
        env.close()

    return 0


def _resolve_policy_simulation_args(args: argparse.Namespace) -> None:
    """Resolve local simulation wiring from the same inherited policy YAML."""
    defaults = {
        "runner_mode": "v2_stage2",
        "visual_mode": "rgb",
        "rgb_key": "model",
        "native_robot_space": False,
        "native_proprio_space": False,
        "native_action_space": False,
    }
    policy_cfg: Mapping[str, Any] = {}
    if _mode_uses_policy(args.mode) and args.backend == "local":
        try:
            from train.common.config_loader import load_config

            policy_cfg = load_config(args.policy_config)
        except (FileNotFoundError, TypeError, ValueError) as exc:
            raise ValueError(f"Unable to resolve policy config {args.policy_config!r}: {exc}") from exc

        simulation_cfg = policy_cfg.get("simulation", {})
        if simulation_cfg is None:
            simulation_cfg = {}
        if not isinstance(simulation_cfg, Mapping):
            raise ValueError("policy config simulation must be a YAML mapping")
        defaults.update(
            {
                key: simulation_cfg[key]
                for key in defaults
                if key in simulation_cfg
            }
        )
        legacy_native = bool(defaults["native_robot_space"])
        defaults["native_proprio_space"] = (
            str(simulation_cfg.get("proprio_space", "")).lower()
            == "dexjoco_native_raw46"
            if "proprio_space" in simulation_cfg
            else legacy_native
        )
        defaults["native_action_space"] = (
            str(simulation_cfg.get("action_space", "")).lower()
            == "dexjoco_native_raw44"
            if "action_space" in simulation_cfg
            else legacy_native
        )

        experiment_cfg = policy_cfg.get("experiment", {})
        if not isinstance(experiment_cfg, Mapping):
            experiment_cfg = {}
        if "runner_mode" not in simulation_cfg:
            stage = str(experiment_cfg.get("stage", ""))
            if stage == "stage2_latent_policy":
                defaults["runner_mode"] = "v2_stage2"

    for key, fallback in defaults.items():
        if getattr(args, key, "auto") in {None, "", "auto"}:
            setattr(args, key, fallback)

    valid_values = {
        "runner_mode": {
            "v2_stage2",
            "v3_stage2",
            "dexjoco_dp_t",
            "dexjoco_dp_t_native44",
            "dummy",
        },
        "visual_mode": {"synthetic", "rgb", "features"},
    }
    for key, choices in valid_values.items():
        if getattr(args, key) not in choices:
            raise ValueError(
                f"policy config simulation.{key} must be one of {sorted(choices)}, "
                f"got {getattr(args, key)!r}"
            )

    if _mode_uses_policy(args.mode):
        print(
            "Simulation policy profile: "
            f"config={args.policy_config} runner={args.runner_mode} "
            f"visual={args.visual_mode} rgb_key={args.rgb_key}"
        )


def _build_policy_client(args: argparse.Namespace) -> PolicyClient:
    if args.backend == "http":
        return DexJoCoWSLClient(
            base_url=args.base_url,
            timeout=args.timeout,
            platform_id=args.platform_id,
            infer_path=args.infer_path,
            act_path=args.act_path,
            observe_path=args.observe_path,
            strict_act_path=args.strict_act_path,
            strict_observe_path=args.strict_observe_path,
            health_path=args.health_path,
            reset_path=args.reset_path,
            encode_demo_path=args.encode_demo_path,
            jpeg_quality=args.jpeg_quality,
        )
    # CUDA Graph trees created during main-thread warmup cannot be reused
    # safely by the official executor's inference thread on current PyTorch.
    # Retain compiled kernels, using the mode without CUDA Graph capture.
    compile_key = "DEXJOCO_V3_TORCH_COMPILE_MODE"
    previous_compile_mode = os.environ.get(compile_key)
    official = args.execution_mode == "dexjoco_official"
    if official:
        os.environ[compile_key] = "default"
        print("[dexjoco_official] torch.compile mode=default (no CUDA Graph capture)")
    try:
        return DexJoCoLocalPolicyClient(
            runner_mode=args.runner_mode,
            config_path=args.policy_config,
            checkpoint_path=args.checkpoint_path,
            stats_path=args.stats_path,
            latent_stats_path=args.latent_stats_path,
            device=args.device,
            use_amp=not args.no_amp,
            platform_id=args.platform_id,
            visual_mode=args.visual_mode,
            allow_synthetic_demo=args.allow_synthetic_demo,
            trust_legacy_checkpoint_normalizer=args.trust_legacy_checkpoint_normalizer,
            allow_mismatched_checkpoint_normalizer=(
                args.allow_mismatched_checkpoint_normalizer
            ),
            policy_hz=args.policy_hz,
            controller_hz=args.controller_hz,
            strict_safety_margin_ms=args.latency_safety_margin_ms,
            rtc_execute_horizon=args.rtc_execute_horizon,
            max_rtc_delay_steps=args.max_rtc_delay_steps,
            rtc_prefix_attention_schedule=args.rtc_prefix_attention_schedule,
            rtc_max_guidance_weight=args.rtc_max_guidance_weight,
            official_dp_replan_ratio=args.official_dp_replan_ratio,
        )
    finally:
        if official:
            if previous_compile_mode is None:
                os.environ.pop(compile_key, None)
            else:
                os.environ[compile_key] = previous_compile_mode



def _validate_demo_args(args: argparse.Namespace) -> None:
    if not _mode_uses_policy(args.mode):
        return
    if args.backend != "local":
        return
    if args.runner_mode != "dummy" and args.visual_mode == "synthetic" and not args.allow_synthetic_demo:
        raise ValueError(
            "Local full evaluation requires real actor visual input. "
            "Use --visual-mode rgb, or pass --allow-synthetic-demo only for smoke tests."
        )
    if args.runner_mode != "dummy" and args.hand_qpos_source != "allegro_fk" and not args.allow_synthetic_demo:
        raise ValueError(
            "Local full evaluation must use --hand-qpos-source allegro_fk so simulator states/actions match "
            "the D324 format used by dataset/converter. first16/zeros are only for explicit smoke tests."
        )
    if bool(getattr(args, "skip_encode_demo", False)):
        return
    demo_path = str(args.demo_path or "").strip().lower()
    if args.runner_mode != "dummy" and demo_path in {"synthetic", "smoke"} and not args.allow_synthetic_demo:
        raise ValueError(
            "Local full evaluation requires a real --demo-path. "
            "Synthetic/smoke intent is only allowed with --allow-synthetic-demo."
        )


def _validate_local_demo_data(args: argparse.Namespace, task_id: str) -> None:
    if not _mode_uses_policy(args.mode):
        return
    if args.backend != "local" or args.runner_mode == "dummy":
        return
    if bool(getattr(args, "skip_encode_demo", False)):
        return

    raw_demo_path = str(args.demo_path or "").strip()
    if not raw_demo_path or raw_demo_path.lower() in {"synthetic", "smoke"}:
        return

    demo_path = Path(raw_demo_path)
    if demo_path.suffix.lower() in {".npz", ".json"}:
        if demo_path.exists() and demo_path.stat().st_size <= 0:
            raise ValueError(f"demo_path file is empty: {demo_path}")
        return
    if not demo_path.is_dir():
        return

    task_dir = demo_path if _is_lerobot_task_dir(demo_path) else demo_path / task_id
    if not task_dir.exists():
        suggestions = _nonempty_lerobot_tasks(demo_path)
        suggestion_msg = f" Non-empty tasks under demo_path: {', '.join(suggestions)}." if suggestions else ""
        raise FileNotFoundError(
            f"demo_path {demo_path} does not contain task_id={task_id!r} at {task_dir}.{suggestion_msg}"
        )
    if not _is_lerobot_task_dir(task_dir):
        raise ValueError(
            f"demo task directory is not a valid LeRobot task: {task_dir}. "
            "Expected meta/info.json and data/."
        )

    empty_or_missing = _demo_task_integrity_problems(task_dir)
    if empty_or_missing:
        suggestions = _nonempty_lerobot_tasks(demo_path if demo_path != task_dir else task_dir.parent)
        suggestion_msg = (
            f" Non-empty tasks currently available: {', '.join(suggestions)}."
            if suggestions
            else ""
        )
        problems = "; ".join(empty_or_missing)
        raise ValueError(
            f"LeRobot demo data for task_id={task_id!r} is incomplete under {task_dir}: {problems}. "
            "Restore/reconvert this task's processed_data, or run a config whose task has non-empty data."
            f"{suggestion_msg}"
        )


def _is_lerobot_task_dir(path: Path) -> bool:
    return (path / "meta" / "info.json").is_file() and (path / "data").is_dir()


def _demo_task_integrity_problems(task_dir: Path) -> list[str]:
    required_files = [
        task_dir / "meta" / "info.json",
        task_dir / "meta" / "episodes.jsonl",
    ]
    problems = []
    for path in required_files:
        if not path.exists():
            problems.append(f"missing {path.relative_to(task_dir)}")
        elif path.stat().st_size <= 0:
            problems.append(f"empty {path.relative_to(task_dir)}")

    parquet_files = list((task_dir / "data").glob("**/*.parquet"))
    nonempty_parquet = [path for path in parquet_files if path.stat().st_size > 0]
    if not parquet_files:
        problems.append("missing data/*.parquet")
    elif not nonempty_parquet:
        problems.append("all data/*.parquet files are empty")
    return problems


def _nonempty_lerobot_tasks(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    tasks = []
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if child.is_dir() and _is_lerobot_task_dir(child) and not _demo_task_integrity_problems(child):
            tasks.append(child.name)
    return tasks


def _run_episode(
    *,
    env: DexJoCoOpenPIEnv,
    adapter: DexJoCoD324Adapter,
    client: PolicyClient | None,
    env_name: str,
    dual_arm: bool,
    episode: int,
    seed: int,
    args: argparse.Namespace,
    output_dir: Path,
    scheduling_metrics: dict[str, Any] | None = None,
) -> bool:
    adapter.reset()
    env.reset()
    if client is not None:
        if not args.skip_policy_reset:
            print(f"Policy reset: {client.reset_episode()}")
        if not args.skip_encode_demo:
            demo_id = args.demo_id or f"{env_name}_ep{episode:03d}"
            print(
                "Policy encode_demo: "
                f"{client.encode_demo(demo_id, args.demo_path, task_id=env_name, episode_id=f'{episode:06d}')}"
            )
    video_dir = output_dir / f"episode_{episode:02d}_temp"
    if args.resume and video_dir.exists():
        interrupted = video_dir.with_name(
            f"{video_dir.name}_interrupted_{int(time.time())}"
        )
        suffix = 2
        while interrupted.exists():
            interrupted = video_dir.with_name(f"{video_dir.name}_interrupted_{int(time.time())}_{suffix}")
            suffix += 1
        video_dir.rename(interrupted)
    record_this_episode = not args.no_video and (
        int(getattr(args, "video_episodes", 0)) == 0 or episode < args.video_episodes
    )
    video_writers = _open_video_writers(video_dir, env.get_raw_images()) if record_this_episode else None
    step = 0
    max_steps = int(args.max_steps_per_episode)
    exec_horizon = max(1, int(args.exec_horizon))
    action_pacer = _ActionPacer(float(getattr(args, "action_interval_ms", 0.0)))
    action_interpolator: _ActionInterpolator | None = None

    try:
        if args.execution_mode == "dexjoco_official" and _mode_uses_policy(args.mode):
            return _run_official_episode(
                env=env, adapter=adapter, client=client, env_name=env_name,
                dual_arm=dual_arm, episode=episode, args=args,
                video_writers=video_writers, metrics=scheduling_metrics,
            )
        if video_writers is not None:
            _append_video_frames(video_writers, env.get_raw_images())
        if args.execution_mode != "legacy" and args.mode in {"act-infer", "act-print"}:
            return _run_strict_episode(
                env=env,
                adapter=adapter,
                client=client,
                env_name=env_name,
                dual_arm=dual_arm,
                episode=episode,
                args=args,
                video_writers=video_writers,
                metrics=scheduling_metrics,
            )
        if args.mode in {"act-infer", "act-print"}:
            return _run_act_episode(
                env=env,
                adapter=adapter,
                client=client,
                env_name=env_name,
                dual_arm=dual_arm,
                episode=episode,
                args=args,
                video_writers=video_writers,
            )
        if args.mode == "demo-replay":
            return _run_demo_replay_episode(
                env=env,
                adapter=adapter,
                env_name=env_name,
                dual_arm=dual_arm,
                episode=episode,
                args=args,
                video_writers=video_writers,
        )

        while True:
            t0 = time.perf_counter()
            obs = env.get_obs()
            obs_ms = _elapsed_ms(t0)
            t0 = time.perf_counter()
            proprio_d324 = adapter.observation_to_proprio_d324(obs, dual_arm)
            proprio_ms = _elapsed_ms(t0)
            policy_proprio_d324 = _policy_proprio(args, obs, proprio_d324, dual_arm)
            if action_interpolator is None and not bool(
                getattr(args, "native_action_space", False)
            ):
                action_interpolator = _ActionInterpolator(
                    proprio_d324,
                    int(getattr(args, "action_interpolation_steps", 1)),
                )
            t0 = time.perf_counter()
            raw_images = env.get_raw_images()
            action_chunk = _get_action_chunk(
                mode=args.mode,
                client=client,
                obs=obs,
                raw_images=raw_images,
                proprio_d324=policy_proprio_d324,
                rgb_key=args.rgb_key,
                camera_mapping=getattr(env, "camera_mapping", {}),
                task_id=env_name,
                episode=episode,
                robot_id=args.robot_id,
                step=step,
                generic_wrist_side=None if dual_arm else args.single_arm_side,
            )
            action_chunk = _apply_action_start_offset(action_chunk, args.action_start_offset)
            action_ms = _elapsed_ms(t0)
            print(
                f"step={step} mode={args.mode} d324_chunk={action_chunk.shape} "
                f"min={float(action_chunk.min()):.4f} max={float(action_chunk.max()):.4f}"
            )
            if bool(getattr(args, "debug_wrist", False)) and action_chunk.shape[1] == 324 and action_chunk.shape[0] > 0:
                _print_wrist_debug(adapter, proprio_d324, action_chunk, dual_arm=dual_arm, step=step, args=args)
            if _should_profile(args, step):
                print(
                    f"[timing] step={step} phase=request "
                    f"obs={obs_ms:.1f}ms proprio={proprio_ms:.1f}ms action_request={action_ms:.1f}ms"
                )

            expanded_actions = (
                list(action_chunk[:exec_horizon])
                if action_interpolator is None
                else action_interpolator.expand_chunk(action_chunk[:exec_horizon])
            )
            for action_d324 in expanded_actions:
                step_start = time.perf_counter()
                t0 = time.perf_counter()
                env_action = _policy_action_to_env(args, adapter, action_d324, dual_arm)
                action_convert_ms = _elapsed_ms(t0)
                if args.mode == "print":
                    print(f"target env_action_shape={env_action.shape} d324_action_shape={action_d324.shape}")
                    t0 = time.perf_counter()
                    env.stay()
                    env_step_ms = _elapsed_ms(t0)
                else:
                    t0 = time.perf_counter()
                    env.step(env_action)
                    env_step_ms = _elapsed_ms(t0)
                action_pacer.wait()

                step += 1
                if video_writers is not None:
                    t0 = time.perf_counter()
                    _append_video_frames(video_writers, env.get_raw_images())
                    video_ms = _elapsed_ms(t0)
                else:
                    video_ms = 0.0
                if _should_profile(args, step):
                    print(
                        f"[timing] step={step} phase=execute "
                        f"action_convert={action_convert_ms:.1f}ms env_step={env_step_ms:.1f}ms "
                        f"video={video_ms:.1f}ms total={_elapsed_ms(step_start):.1f}ms"
                    )
                if env.is_done:
                    print("Success!" if env.is_success else "Failed")
                    return env.is_success
                if max_steps > 0 and step >= max_steps:
                    print(f"Stopped at max_steps_per_episode={max_steps}")
                    return env.is_success
    finally:
        _close_video_writers(video_writers)
        if record_this_episode:
            result = "success" if env.is_success else "failure"
            final_video_dir = output_dir / f"episode_{episode:02d}_{result}"
            if final_video_dir.exists():
                final_video_dir = output_dir / f"episode_{episode:02d}_{result}_{int(time.time())}"
            video_dir.rename(final_video_dir)


def _run_demo_replay_episode(
    *,
    env: DexJoCoOpenPIEnv,
    adapter: DexJoCoD324Adapter,
    env_name: str,
    dual_arm: bool,
    episode: int,
    args: argparse.Namespace,
    video_writers: dict | None,
) -> bool:
    action_pacer = _ActionPacer(float(getattr(args, "action_interval_ms", 0.0)))
    source_episode_index = int(args.replay_episode_index) + int(episode)
    loaded = load_replay_episode(
        args.demo_path,
        task_id=env_name,
        episode_index=source_episode_index,
        column=args.replay_column,
    )
    frame_indices, replay_actions = slice_replay_vectors(
        loaded,
        start_frame=args.replay_start_frame,
        max_steps=int(args.max_steps_per_episode),
        frame_stride=int(args.replay_frame_stride),
    )
    print(
        "Demo replay: "
        f"task={env_name} task_dir={loaded.task_dir} episode_index={source_episode_index} "
        f"column={loaded.column} frames={int(frame_indices[0])}:{int(frame_indices[-1])} "
        f"count={len(frame_indices)} stride={max(1, int(args.replay_frame_stride))}"
    )

    total_steps = len(replay_actions)
    for local_step, (frame_idx, action_d324) in enumerate(zip(frame_indices, replay_actions)):
        step_start = time.perf_counter()
        t0 = time.perf_counter()
        current_before = adapter.observation_to_proprio_d324(env.get_obs(), dual_arm)
        proprio_ms = _elapsed_ms(t0)
        t0 = time.perf_counter()
        env_action = adapter.action_d324_to_env_action(action_d324, dual_arm)
        action_convert_ms = _elapsed_ms(t0)
        t0 = time.perf_counter()
        env.step(env_action)
        env_step_ms = _elapsed_ms(t0)
        action_pacer.wait()
        if video_writers is not None:
            t0 = time.perf_counter()
            _append_video_frames(video_writers, env.get_raw_images())
            video_ms = _elapsed_ms(t0)
        else:
            video_ms = 0.0

        if _should_log_replay_step(local_step, total_steps):
            current_after = adapter.observation_to_proprio_d324(env.get_obs(), dual_arm)
            wrist_summary = _format_replay_wrist_summary(
                adapter,
                current_before,
                current_after,
                action_d324,
                dual_arm=dual_arm,
                include_all_hands=bool(getattr(args, "debug_wrist_all_hands", False)),
            )
            print(
                f"replay_step={local_step:03d}/{total_steps} frame={int(frame_idx):03d} "
                f"env_action_shape={env_action.shape} min={float(action_d324.min()):.4f} "
                f"max={float(action_d324.max()):.4f} {wrist_summary}"
            )

        if _should_profile(args, local_step):
            print(
                f"[timing] replay_step={local_step} "
                f"proprio={proprio_ms:.1f}ms action_convert={action_convert_ms:.1f}ms "
                f"env_step={env_step_ms:.1f}ms video={video_ms:.1f}ms total={_elapsed_ms(step_start):.1f}ms"
            )

        if env.is_done:
            print("Success!" if env.is_success else "Failed")
            return env.is_success

    print(f"Demo replay finished after {total_steps} steps; success={env.is_success}")
    return env.is_success


def _run_official_episode(
    *, env, adapter, client, env_name, dual_arm, episode, args,
    video_writers, metrics=None,
) -> bool:
    """Match upstream's receive -> step/stay -> video -> request ordering."""
    from collections import deque
    from dataclasses import replace
    from .official_chunk_executor import OfficialChunkExecutor

    # Blend in the same native xyz/rotvec/hand space as upstream. D324 needs
    # conversion first; optional execution delta limiters would alter that blend.
    conversion_adapter = DexJoCoD324Adapter(replace(
        adapter.config, max_wrist_delta=None, max_hand_delta=None,
    ))
    executor = OfficialChunkExecutor(
        client.infer,
        lambda row: _policy_action_to_env(args, conversion_adapter, row, dual_arm),
        dual_arm=dual_arm, replan_ratio=args.official_replan_ratio,
        overlap_mode=args.official_overlap_mode,
        blend_window=args.official_blend_window,
    )
    wall_started = time.perf_counter()
    step = 0
    staying = False
    stays = 0
    history_length = max(1, int(getattr(client, "required_observation_history_steps", 1)))
    image_history = deque(maxlen=history_length)
    latest_payload = None
    latest_obs = None
    latest_step = -1
    fast_observations = bool(getattr(args, "official_fast_observations", False))

    def capture_observation():
        nonlocal latest_payload, latest_step, latest_obs
        obs = _get_runtime_policy_obs(env, args=args, client=client)
        latest_obs = obs
        proprio = None if fast_observations else adapter.observation_to_proprio_d324(obs, dual_arm)
        rgb, mask = _extract_policy_rgb(
            obs, raw_images=env.get_raw_images(), preferred_key=args.rgb_key,
            client=client, camera_mapping=getattr(env, "camera_mapping", {}),
            generic_wrist_side=None if dual_arm else args.single_arm_side,
        )
        latest_payload = dict(
            spec=DexJoCoRequestSpec(
                task_id=env_name, episode_id=f"{episode:06d}",
                robot_id=args.robot_id, step=step,
            ),
            rgb=None if rgb is None else rgb.copy(),
            camera_valid_mask=None if mask is None else mask.copy(),
        )
        if not fast_observations:
            latest_payload["proprio_d324"] = _policy_proprio(args, obs, proprio, dual_arm).copy()
        if history_length > 1 and rgb is not None:
            # The snapshot is immutable after capture; history/request readers
            # never modify it. A request's stacked history still owns its data.
            image_history.append((step, latest_payload["rgb"] if fast_observations else rgb.copy()))

        latest_step = step

    def request_observation():
        if latest_step != step:
            capture_observation()
        payload = dict(latest_payload)
        if fast_observations:
            proprio = adapter.observation_to_proprio_d324(latest_obs, dual_arm)
            payload["proprio_d324"] = _policy_proprio(args, latest_obs, proprio, dual_arm).copy()
        if history_length > 1 and image_history:
            payload.update(
                image_rgb_history=np.stack([frame for _, frame in image_history]),
                history_steps=np.asarray([index for index, _ in image_history], dtype=np.int64),
                history_valid_mask=np.ones(len(image_history), dtype=bool),
            )
        executor.request(step, **payload)

    print("[dexjoco_official] upstream buffer/overlap, "
          f"overlap_mode={args.official_overlap_mode}, blend_window={args.official_blend_window}; "
          f"replan when remaining < {args.official_replan_ratio:g} * 30; "
          "environment owns step timing")
    try:
        request_observation()
        if video_writers is not None:
            _append_video_frames(video_writers, env.get_raw_images())
        while True:
            executor.receive(step)
            if executor.actions:
                item = executor.actions.popleft()
                assert item.timestamp == step
                if args.mode in {"act-print", "print"}:
                    env.stay(continue_stay=staying)
                    staying = True
                else:
                    target = item.action
                    if bool(getattr(args, "official_legacy_delta_limiter", False)):
                        target = adapter._limit_delta(target)
                    env.step(target)
                    staying = False
            else:
                env.stay(continue_stay=staying)
                staying = True
                stays += 1
            step += 1
            if video_writers is not None:
                _append_video_frames(video_writers, env.get_raw_images())
            # Keep the policy's trained visual context even between replans.
            # This changes observation packaging, not the upstream action queue.
            if history_length > 1:
                capture_observation()
            if executor.needs_observation:
                request_observation()
            if step % 30 == 0:
                print(f"[dexjoco_official] step={step} buffer={len(executor.actions)} "
                      f"requests={executor.requests} stay={stays}")
            if env.is_done or (args.max_steps_per_episode > 0 and step >= args.max_steps_per_episode):
                if metrics is not None:
                    metrics.update(
                        controller_ticks=step, official_replan_ratio=args.official_replan_ratio,
                        official_overlap_mode=args.official_overlap_mode,
                        official_blend_window=args.official_blend_window,
                        official_fast_observations=fast_observations,
                        wall_seconds=time.perf_counter()-wall_started,
                        actual_sim_steps_per_second=step/max(time.perf_counter()-wall_started,1e-9),
                        inference_p50_ms=float(np.percentile(executor.inference_ms,50)) if getattr(executor,'inference_ms',[]) else None,
                        inference_p95_ms=float(np.percentile(executor.inference_ms,95)) if getattr(executor,'inference_ms',[]) else None,
                        conversion_total_ms=sum(getattr(executor,'conversion_ms',[])),
                        official_threshold_horizon=30, inference_requests=executor.requests,
                        stale_discarded=executor.expired_actions, underflow_count=stays,
                        hold_last_count=stays,
                    )
                print("Success!" if env.is_success else "Failed")
                return env.is_success
    finally:
        executor.close()


def _run_strict_episode(
    *,
    env: DexJoCoOpenPIEnv,
    adapter: DexJoCoD324Adapter,
    client: PolicyClient | None,
    env_name: str,
    dual_arm: bool,
    episode: int,
    args: argparse.Namespace,
    video_writers: dict | None,
    metrics: dict[str, Any] | None = None,
) -> bool:
    """Run one controller tick at a time with independent policy/controller clocks."""
    if client is None or not hasattr(client, "act_strict"):
        raise ValueError("strict execution requires a policy client with act_strict")
    sim_step = 0
    max_steps = int(args.max_steps_per_episode)
    policy_hz = float(args.policy_hz)
    controller_hz = float(args.controller_hz)
    policy_step = 0
    tick_count = 0
    last_result = None
    action_pacer = _ActionPacer(
        float(args.action_interval_ms) if float(args.action_interval_ms) > 0 else 1000.0 / controller_hz
    )
    while True:
        obs = _get_runtime_policy_obs(env, args=args, client=client)
        # Keep adapter state seeded for the native-action rate limiter too.
        proprio = adapter.observation_to_proprio_d324(obs, dual_arm)
        policy_proprio = _policy_proprio(args, obs, proprio, dual_arm)
        rgb, camera_valid_mask = _extract_policy_rgb(
            obs,
            raw_images=env.get_raw_images(),
            preferred_key=args.rgb_key,
            client=client,
            camera_mapping=getattr(env, "camera_mapping", {}),
            generic_wrist_side=None if dual_arm else args.single_arm_side,
        )
        timestamp = float(sim_step) / controller_hz
        spec = DexJoCoRequestSpec(
            task_id=env_name,
            episode_id=f"{episode:06d}",
            robot_id=args.robot_id,
            step=policy_step,
            metadata={"controller_timestamp": timestamp, "sim_step": sim_step},
        )
        result = client.act_strict(
            spec=spec,
            sim_step=sim_step,
            execution_mode=args.execution_mode,
            proprio_d324=policy_proprio,
            rgb=rgb,
            camera_valid_mask=camera_valid_mask,
            return_horizon=0 if int(args.return_horizon) <= 0 else int(args.return_horizon),
            last_executed_sim_step=sim_step - 1,
            last_executed_policy_step=policy_step - 1,
        )
        tick_count += 1
        last_result = result
        policy_action = np.asarray(result.actions[0], dtype=np.float32)
        if result.source == "official_dp_stay":
            env.stay()
        elif args.mode == "act-print":
            env.stay()
        else:
            env_action = _policy_action_to_env(args, adapter, policy_action, dual_arm)
            env.step(env_action)
        action_pacer.wait()
        if video_writers is not None:
            _append_video_frames(video_writers, env.get_raw_images())
        if _should_profile(args, sim_step) or sim_step % max(1, int(round(controller_hz))) == 0:
            print(
                f"[strict] sim_step={sim_step} policy_step={policy_step} "
                f"observation_timestamp={timestamp:.6f} action_timestamp={float(result.action_timestamps[0]):.6f} "
                f"source={result.source} buffer={result.buffer_remaining} "
                f"latency_p95={result.latency_p95_ms}ms latency_ema={result.latency_ema_ms}ms "
                f"stale={result.stale_discarded} underflow={result.underflow_count} "
                f"hold_last={result.hold_last_count} prefetch_failures={result.prefetch_failures}"
            )
        sim_step += 1
        next_policy_step = int(np.floor(sim_step * policy_hz / controller_hz + 1e-9))
        policy_step = max(policy_step, next_policy_step)
        if env.is_done:
            if metrics is not None:
                _fill_strict_metrics(metrics, tick_count, last_result)
            print("Success!" if env.is_success else "Failed")
            return env.is_success
        if max_steps > 0 and sim_step >= max_steps:
            if metrics is not None:
                _fill_strict_metrics(metrics, tick_count, last_result)
            print(f"Stopped at max_steps_per_episode={max_steps}")
            return env.is_success


def _fill_strict_metrics(metrics: dict[str, Any], tick_count: int, result: Any) -> None:
    """Persist cumulative strict-scheduler quality counters with episode results."""
    metrics.update(
        {
            "controller_ticks": int(tick_count),
            "latency_p95_ms": getattr(result, "latency_p95_ms", None),
            "latency_ema_ms": getattr(result, "latency_ema_ms", None),
            "stale_discarded": int(getattr(result, "stale_discarded", 0)),
            "underflow_count": int(getattr(result, "underflow_count", 0)),
            "hold_last_count": int(getattr(result, "hold_last_count", 0)),
            "prefetch_failures": int(getattr(result, "prefetch_failures", 0)),
        }
    )


def _run_act_episode(
    *,
    env: DexJoCoOpenPIEnv,
    adapter: DexJoCoD324Adapter,
    client: PolicyClient | None,
    env_name: str,
    dual_arm: bool,
    episode: int,
    args: argparse.Namespace,
    video_writers: dict | None,
) -> bool:
    if client is None:
        raise ValueError(f"mode={args.mode} requires a policy client")
    step = 0
    max_steps = int(args.max_steps_per_episode)
    return_horizon = int(args.return_horizon)
    last_executed_step = -1
    action_pacer = _ActionPacer(float(getattr(args, "action_interval_ms", 0.0)))
    action_interpolator: _ActionInterpolator | None = None

    while True:
        loop_start = time.perf_counter()
        t0 = time.perf_counter()
        obs = env.get_obs()
        obs_ms = _elapsed_ms(t0)
        t0 = time.perf_counter()
        proprio_d324 = adapter.observation_to_proprio_d324(obs, dual_arm)
        proprio_ms = _elapsed_ms(t0)
        policy_proprio_d324 = _policy_proprio(args, obs, proprio_d324, dual_arm)
        if action_interpolator is None and not bool(
            getattr(args, "native_action_space", False)
        ):
            action_interpolator = _ActionInterpolator(
                proprio_d324,
                int(getattr(args, "action_interpolation_steps", 1)),
            )
        t0 = time.perf_counter()
        raw_images = env.get_raw_images()
        rgb, camera_valid_mask = _extract_policy_rgb(
            obs,
            raw_images=raw_images,
            preferred_key=args.rgb_key,
            client=client,
            camera_mapping=getattr(env, "camera_mapping", {}),
            generic_wrist_side=None if dual_arm else args.single_arm_side,
        )
        rgb_ms = _elapsed_ms(t0)
        spec = DexJoCoRequestSpec(
            task_id=env_name,
            episode_id=f"{episode:06d}",
            robot_id=args.robot_id,
            step=step,
        )
        t0 = time.perf_counter()
        result = client.act(
            spec=spec,
            proprio_d324=policy_proprio_d324,
            rgb=rgb,
            camera_valid_mask=camera_valid_mask,
            return_horizon=return_horizon,
            last_executed_step=last_executed_step,
        )
        act_ms = _elapsed_ms(t0)
        action_chunk = result.actions
        action_chunk = _apply_action_start_offset(action_chunk, args.action_start_offset)
        print(
            f"step={step} mode={args.mode} act_actions={action_chunk.shape} "
            f"source={result.source} buffer_remaining={result.buffer_remaining} "
            f"min={float(action_chunk.min()):.4f} max={float(action_chunk.max()):.4f}"
        )
        if bool(getattr(args, "debug_wrist", False)) and action_chunk.shape[1] == 324 and action_chunk.shape[0] > 0:
            _print_wrist_debug(adapter, proprio_d324, action_chunk, dual_arm=dual_arm, step=step, args=args)
        if _should_profile(args, step):
            server_ms = "n/a" if result.latency_ms is None else f"{result.latency_ms:.1f}ms"
            print(
                f"[timing] step={step} phase=act "
                f"obs={obs_ms:.1f}ms proprio={proprio_ms:.1f}ms rgb_pick={rgb_ms:.1f}ms "
                f"policy_act={act_ms:.1f}ms runner={server_ms} "
                f"loop_so_far={_elapsed_ms(loop_start):.1f}ms"
            )
        if result.message:
            print(f"Policy act message: {result.message}")

        expanded_actions = (
            [(row, True) for row in action_chunk]
            if action_interpolator is None
            else action_interpolator.expand_chunk_marked(action_chunk)
        )
        for action_d324, is_model_target in expanded_actions:
            step_start = time.perf_counter()
            t0 = time.perf_counter()
            env_action = _policy_action_to_env(args, adapter, action_d324, dual_arm)
            action_convert_ms = _elapsed_ms(t0)
            if args.mode == "act-print":
                print(f"target env_action_shape={env_action.shape} d324_action_shape={action_d324.shape}")
                t0 = time.perf_counter()
                env.stay()
                env_step_ms = _elapsed_ms(t0)
            else:
                t0 = time.perf_counter()
                env.step(env_action)
                env_step_ms = _elapsed_ms(t0)
            action_pacer.wait()

            step += 1
            last_executed_step = step - 1
            if video_writers is not None:
                t0 = time.perf_counter()
                _append_video_frames(video_writers, env.get_raw_images())
                video_ms = _elapsed_ms(t0)
            else:
                video_ms = 0.0

            # Intermediate interpolation points are execution-only. Updating
            # the policy history for each one adds avoidable observe latency.
            if not is_model_target:
                if env.is_done:
                    print("Success!" if env.is_success else "Failed")
                    return env.is_success
                if max_steps > 0 and step >= max_steps:
                    print(f"Stopped at max_steps_per_episode={max_steps}")
                    return env.is_success
                continue

            t0 = time.perf_counter()
            post_obs = env.get_obs()
            post_obs_ms = _elapsed_ms(t0)
            t0 = time.perf_counter()
            post_proprio_d324 = adapter.observation_to_proprio_d324(post_obs, dual_arm)
            post_proprio_ms = _elapsed_ms(t0)
            post_policy_proprio_d324 = _policy_proprio(args, post_obs, post_proprio_d324, dual_arm)
            observe_images = bool(getattr(args, "observe_images", False))
            if observe_images:
                t0 = time.perf_counter()
                post_rgb, post_camera_valid_mask = _extract_policy_rgb(
                    post_obs,
                    raw_images=env.get_raw_images(),
                    preferred_key=args.rgb_key,
                    client=client,
                    camera_mapping=getattr(env, "camera_mapping", {}),
                    generic_wrist_side=None if dual_arm else args.single_arm_side,
                )
                post_rgb_ms = _elapsed_ms(t0)
            else:
                post_rgb = None
                post_camera_valid_mask = None
                post_rgb_ms = 0.0
            t0 = time.perf_counter()
            observe_result = client.observe(
                spec=DexJoCoRequestSpec(
                    task_id=env_name,
                    episode_id=f"{episode:06d}",
                    robot_id=args.robot_id,
                    step=step,
                ),
                proprio_d324=post_policy_proprio_d324,
                rgb=post_rgb,
                camera_valid_mask=post_camera_valid_mask,
                last_executed_step=last_executed_step,
            )
            observe_ms = _elapsed_ms(t0)
            if _should_profile(args, step):
                print(
                    f"[timing] step={step} phase=execute "
                    f"action_convert={action_convert_ms:.1f}ms env_step={env_step_ms:.1f}ms "
                    f"video={video_ms:.1f}ms post_obs={post_obs_ms:.1f}ms "
                    f"post_proprio={post_proprio_ms:.1f}ms post_rgb_pick={post_rgb_ms:.1f}ms "
                    f"http_observe={observe_ms:.1f}ms total={_elapsed_ms(step_start):.1f}ms "
                    f"observe_image={observe_images} "
                    f"buffer_remaining={observe_result.buffer_remaining} "
                    f"prefetch_started={observe_result.prefetch_started} inflight={observe_result.inflight}"
                )
            if observe_result.message:
                print(
                    "Policy observe message: "
                    f"{observe_result.message} buffer_remaining={observe_result.buffer_remaining}"
                )

            if env.is_done:
                print("Success!" if env.is_success else "Failed")
                return env.is_success
            if max_steps > 0 and step >= max_steps:
                print(f"Stopped at max_steps_per_episode={max_steps}")
                return env.is_success


def _get_action_chunk(
    *,
    mode: str,
    client: PolicyClient | None,
    obs: dict[str, object],
    raw_images: Mapping[str, np.ndarray] | None,
    proprio_d324: np.ndarray,
    rgb_key: str,
    task_id: str,
    episode: int,
    robot_id: str,
    step: int,
    camera_mapping: Mapping[str, str] | None = None,
    generic_wrist_side: str | None = "right",
) -> np.ndarray:
    if mode in {"infer", "print"}:
        if client is None:
            raise ValueError(f"mode={mode} requires a policy client")
        spec = DexJoCoRequestSpec(
            task_id=task_id,
            episode_id=f"{episode:06d}",
            robot_id=robot_id,
            step=step,
        )
        rgb, camera_valid_mask = _extract_policy_rgb(
            obs,
            raw_images=raw_images,
            preferred_key=rgb_key,
            client=client,
            camera_mapping=camera_mapping,
            generic_wrist_side=generic_wrist_side,
        )
        return client.infer(
            spec=spec,
            proprio_d324=proprio_d324,
            rgb=rgb,
            camera_valid_mask=camera_valid_mask,
        )
    if mode == "zero":
        return np.zeros((ACTION_HORIZON, ACTION_DOF), dtype=np.float32)
    if mode == "sine":
        phase = step / 20.0
        values = 0.1 * np.sin(np.linspace(0.0, 2.0 * np.pi, ACTION_HORIZON * ACTION_DOF, dtype=np.float32) + phase)
        return values.reshape(ACTION_HORIZON, ACTION_DOF).astype(np.float32)
    raise ValueError(f"unsupported mode: {mode}")


def _mode_uses_policy(mode: str) -> bool:
    return mode in {"infer", "print", "act-infer", "act-print"}


def _policy_proprio_d324(args: argparse.Namespace, proprio_d324: np.ndarray) -> np.ndarray:
    proprio = np.asarray(proprio_d324, dtype=np.float32)
    if not bool(getattr(args, "zero_proprio", False)):
        return proprio
    return np.zeros_like(proprio, dtype=np.float32)


def _policy_proprio(
    args: argparse.Namespace,
    obs: Mapping[str, object],
    proprio_d324: np.ndarray,
    dual_arm: bool,
) -> np.ndarray:
    proprio = (
        _observation_to_native_raw46(obs, dual_arm)
        if bool(getattr(args, "native_proprio_space", False))
        else np.asarray(proprio_d324, dtype=np.float32)
    )
    return np.zeros_like(proprio) if bool(getattr(args, "zero_proprio", False)) else proprio


def _policy_action_to_env(
    args: argparse.Namespace,
    adapter: DexJoCoD324Adapter,
    action: np.ndarray,
    dual_arm: bool,
) -> np.ndarray:
    if bool(getattr(args, "native_action_space", False)):
        return adapter.native_action_to_env_action(action, dual_arm)
    return adapter.action_d324_to_env_action(action, dual_arm)


def _observation_to_native_raw46(obs: Mapping[str, object], dual_arm: bool) -> np.ndarray:
    """Pack simulator proprio into DP's native right-first raw46 layout."""
    state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
    if dual_arm:
        if state.size < 46:
            raise ValueError(f"dual-arm native proprio requires 46 values, got {state.size}")
        return state[:46].copy()
    if state.size < 23:
        raise ValueError(f"single-arm native proprio requires 23 values, got {state.size}")
    raw46 = np.zeros(46, dtype=np.float32)
    raw46[:7] = state[:7]
    raw46[14:30] = state[7:23]
    return raw46


def _apply_action_start_offset(action_chunk: np.ndarray, offset: int) -> np.ndarray:
    chunk = np.asarray(action_chunk, dtype=np.float32)
    offset = max(0, int(offset))
    if offset <= 0:
        return chunk
    if chunk.ndim != 2:
        raise ValueError(f"action chunk must be 2D [T,D], got {chunk.shape}")
    if offset >= chunk.shape[0]:
        raise ValueError(f"action_start_offset={offset} leaves no actions in chunk of length {chunk.shape[0]}")
    return chunk[offset:]


class _ActionPacer:
    """Pace action execution without changing the action targets."""

    def __init__(self, interval_ms: float) -> None:
        self._interval_s = max(0.0, float(interval_ms)) / 1000.0
        self._next_deadline: float | None = None

    def wait(self) -> None:
        if self._interval_s <= 0.0:
            return
        now = time.perf_counter()
        if self._next_deadline is None:
            self._next_deadline = now + self._interval_s
        else:
            remaining = self._next_deadline - now
            if remaining > 0.0:
                time.sleep(remaining)
                now = time.perf_counter()
            # If inference or rendering already exceeded the interval, avoid
            # catching up with a burst of actions; restart from the current time.
            self._next_deadline = max(self._next_deadline, now) + self._interval_s


class _ActionInterpolator:
    """Insert absolute-pose targets between consecutive model targets."""

    def __init__(self, initial: np.ndarray, segments: int) -> None:
        self._previous = np.asarray(initial, dtype=np.float32).reshape(-1).copy()
        self._segments = max(1, int(segments))

    def expand(self, target: np.ndarray) -> list[np.ndarray]:
        current = np.asarray(target, dtype=np.float32).reshape(-1)
        if current.shape != self._previous.shape:
            raise ValueError(
                f"interpolation target shape {current.shape} does not match "
                f"previous shape {self._previous.shape}"
            )
        values = [
            (self._previous + (current - self._previous) * (index / self._segments)).astype(
                np.float32
            )
            for index in range(1, self._segments + 1)
        ]
        self._previous = current.copy()
        return values

    def expand_chunk(self, targets: np.ndarray) -> list[np.ndarray]:
        expanded: list[np.ndarray] = []
        for target in np.asarray(targets, dtype=np.float32):
            expanded.extend(self.expand(target))
        return expanded

    def expand_chunk_marked(self, targets: np.ndarray) -> list[tuple[np.ndarray, bool]]:
        expanded: list[tuple[np.ndarray, bool]] = []
        for target in np.asarray(targets, dtype=np.float32):
            values = self.expand(target)
            expanded.extend((value, index == len(values) - 1) for index, value in enumerate(values))
        return expanded


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _should_profile(args: argparse.Namespace, step: int) -> bool:
    if not bool(getattr(args, "profile_timing", False)):
        return False
    every = max(1, int(getattr(args, "profile_every", 1)))
    return int(step) % every == 0


def _should_log_replay_step(step: int, total_steps: int) -> bool:
    if step < 5:
        return True
    if step == total_steps - 1:
        return True
    return step % 10 == 9


def _format_replay_wrist_summary(
    adapter: DexJoCoD324Adapter,
    current_before: np.ndarray,
    current_after: np.ndarray,
    action_d324: np.ndarray,
    *,
    dual_arm: bool,
    include_all_hands: bool,
) -> str:
    before_rows = adapter.describe_wrist_delta(
        current_before,
        action_d324,
        dual_arm,
        include_all_hands=include_all_hands,
    )
    after_rows = adapter.describe_wrist_delta(
        current_after,
        action_d324,
        dual_arm,
        include_all_hands=include_all_hands,
    )
    parts = []
    for before, after in zip(before_rows, after_rows):
        parts.append(
            f"{before['side']} target={_fmt_vec(before['target_pos'])} "
            f"before_delta={_fmt_vec(before['delta_pos'])} "
            f"after_delta={_fmt_vec(after['delta_pos'])}"
        )
    return " | ".join(parts)


def _print_wrist_debug(
    adapter: DexJoCoD324Adapter,
    current_d324: np.ndarray,
    action_chunk: np.ndarray,
    *,
    dual_arm: bool,
    step: int,
    args: argparse.Namespace,
) -> None:
    chunk = np.asarray(action_chunk, dtype=np.float32)
    if chunk.ndim == 1:
        labeled_actions = [("first", chunk)]
    elif chunk.ndim == 2 and chunk.shape[0] > 0:
        labeled_actions = [("first", chunk[0])]
        if chunk.shape[0] > 1:
            labeled_actions.append(("last", chunk[-1]))
    else:
        return

    include_all = bool(getattr(args, "debug_wrist_all_hands", False))
    for label, action_d324 in labeled_actions:
        for row in adapter.describe_wrist_delta(
            current_d324,
            action_d324,
            dual_arm,
            include_all_hands=include_all,
        ):
            print(
                "[wrist] "
                f"step={step} chunk={label} side={row['side']} "
                f"cur_pos={_fmt_vec(row['current_pos'])} "
                f"target_pos={_fmt_vec(row['target_pos'])} "
                f"delta_pos={_fmt_vec(row['delta_pos'])} "
                f"cur_rotvec={_fmt_vec(row['current_rotvec'])} "
                f"target_rotvec={_fmt_vec(row['target_rotvec'])} "
                f"rel_rotvec={_fmt_vec(row['relative_rotvec'])}"
            )


def _fmt_vec(value: object) -> str:
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    return "[" + ", ".join(f"{float(x):+.4f}" for x in arr) + "]"


def _extract_policy_rgb(
    obs: dict[str, object],
    *,
    raw_images: Mapping[str, np.ndarray] | None,
    preferred_key: str,
    client: PolicyClient | None,
    camera_mapping: Mapping[str, str] | None = None,
    generic_wrist_side: str | None = "right",
) -> tuple[np.ndarray | None, np.ndarray | None]:
    key = str(preferred_key or "model")
    if key.lower() == "model" and bool(getattr(client, "supports_multicamera_rgb", False)):
        frames = _camera_frame_mapping(
            obs,
            raw_images=raw_images,
            camera_mapping=camera_mapping,
            generic_wrist_side=generic_wrist_side,
        )
        camera_names = list(getattr(client, "expected_camera_names", []) or ["first_person"])
        rgb, mask = _stack_model_camera_frames(
            frames,
            camera_names,
            generic_wrist_side=generic_wrist_side,
        )
        if rgb is not None:
            return rgb, mask

    return _extract_rgb(obs, key), None


def _get_runtime_policy_obs(
    env: DexJoCoOpenPIEnv,
    *,
    args: argparse.Namespace,
    client: PolicyClient | None,
) -> dict[str, object]:
    """Skip resized-image deep copies when raw multicamera frames are used."""
    if (
        str(getattr(args, "rgb_key", "model")).lower() == "model"
        and bool(getattr(client, "supports_multicamera_rgb", False))
        and hasattr(env, "get_state_obs")
    ):
        return env.get_state_obs()
    return env.get_obs()


def _camera_frame_mapping(
    obs: Mapping[str, object],
    *,
    raw_images: Mapping[str, np.ndarray] | None,
    camera_mapping: Mapping[str, str] | None,
    generic_wrist_side: str | None,
) -> dict[str, np.ndarray]:
    frames: dict[str, np.ndarray] = {}
    if raw_images:
        for key, value in raw_images.items():
            _maybe_add_rgb_frame(frames, str(key), value)
    if camera_mapping:
        for policy_key, env_key in camera_mapping.items():
            # DexJoCo 官方单臂配置历史上把同一个 wrist 同时声明为左右槽位；
            # 按活动手过滤该兼容映射，避免重新引入重复图像。
            if str(env_key) == "wrist" and str(policy_key) in {"wrist_left", "wrist_right"}:
                if generic_wrist_side is None or str(policy_key) != f"wrist_{generic_wrist_side}":
                    continue
            if raw_images and str(env_key) in raw_images:
                _maybe_add_rgb_frame(frames, str(policy_key), raw_images[str(env_key)])
    generic_wrist = frames.get("wrist")
    if generic_wrist is None and "wrist" in obs:
        generic_candidate = np.asarray(obs["wrist"])
        if generic_candidate.ndim == 3 and generic_candidate.shape[-1] == 3 and generic_candidate.dtype == np.uint8:
            generic_wrist = generic_candidate
    for key, value in obs.items():
        if key in {"state", "prompt"}:
            continue
        if str(key) in {"wrist_left", "wrist_right"} and generic_wrist is not None:
            candidate = np.asarray(value)
            is_generic_copy = candidate.shape == generic_wrist.shape and np.array_equal(candidate, generic_wrist)
            if is_generic_copy and (
                generic_wrist_side is None or str(key) != f"wrist_{generic_wrist_side}"
            ):
                continue
        _maybe_add_rgb_frame(frames, str(key), value)
    return frames


def _maybe_add_rgb_frame(frames: dict[str, np.ndarray], key: str, value: object) -> None:
    try:
        image = np.asarray(value)
    except Exception:
        return
    if image.ndim == 3 and image.shape[-1] == 3 and image.dtype == np.uint8:
        frames.setdefault(key, np.ascontiguousarray(image))


_MODEL_CAMERA_ALIASES: dict[str, tuple[str, ...]] = {
    "first_person": ("first_person", "base", "front", "ego", "ego_right", "random_camera"),
    "wrist_left": ("wrist_left", "left_wrist", "handcam_rgb_left"),
    "wrist_right": ("wrist_right", "right_wrist", "handcam_rgb_right"),
    "exterior": ("exterior", "external", "side", "third_person"),
}


def _stack_model_camera_frames(
    frames_by_name: Mapping[str, np.ndarray],
    camera_names: Iterable[str],
    *,
    generic_wrist_side: str | None = "right",
) -> tuple[np.ndarray | None, np.ndarray | None]:
    available = {
        str(key): np.ascontiguousarray(value)
        for key, value in frames_by_name.items()
        if np.asarray(value).ndim == 3 and np.asarray(value).shape[-1] == 3 and np.asarray(value).dtype == np.uint8
    }
    template = next(iter(available.values()), None)
    if template is None:
        return None, None

    frames = []
    mask = []
    for name in [str(item) for item in camera_names]:
        frame = _lookup_model_camera_frame(
            available,
            name,
            generic_wrist_side=generic_wrist_side,
        )
        if frame is None:
            frames.append(np.zeros_like(template))
            mask.append(False)
        else:
            frames.append(frame)
            mask.append(True)
    return np.stack(frames, axis=0).astype(np.uint8, copy=False), np.asarray(mask, dtype=bool)


def _lookup_model_camera_frame(
    frames_by_name: Mapping[str, np.ndarray],
    camera_name: str,
    *,
    generic_wrist_side: str | None,
) -> np.ndarray | None:
    aliases = list(_MODEL_CAMERA_ALIASES.get(str(camera_name), ()))
    if generic_wrist_side in {"left", "right"} and camera_name == f"wrist_{generic_wrist_side}":
        aliases.append("wrist")
    for candidate in (camera_name, *aliases):
        if candidate in frames_by_name:
            return frames_by_name[candidate]
    return None


def _extract_rgb(obs: dict[str, object], preferred_key: str) -> np.ndarray | None:
    if preferred_key in obs:
        value = np.asarray(obs[preferred_key])
        if value.ndim == 3 and value.shape[-1] == 3 and value.dtype == np.uint8:
            return value
    for key, value in obs.items():
        if key in {"state", "prompt"}:
            continue
        image = np.asarray(value)
        if image.ndim == 3 and image.shape[-1] == 3 and image.dtype == np.uint8:
            return image
    return None


def _configure_mujoco_gl(render_mode: Literal["rgb_array", "human"]) -> None:
    if render_mode == "rgb_array":
        os.environ.setdefault("MUJOCO_GL", "glfw" if platform.system() == "Windows" else "egl")
    else:
        os.environ.setdefault("MUJOCO_GL", "glfw")


def _open_video_writers(video_dir: Path, raw_images: dict[str, np.ndarray]) -> dict[str, imageio.core.format.Writer]:
    video_dir.mkdir(parents=True, exist_ok=True)
    return {cam_name: imageio.get_writer(video_dir / f"{cam_name}.mp4", fps=30) for cam_name in raw_images}


def _append_video_frames(video_writers: dict | None, raw_images: dict[str, np.ndarray]) -> None:
    if video_writers is None:
        return
    for cam_name, writer in video_writers.items():
        writer.append_data(raw_images[cam_name])


def _close_video_writers(video_writers: dict | None) -> None:
    if video_writers is None:
        return
    for writer in video_writers.values():
        writer.close()


def _make_output_dir(output: Path | None, env_name: str, rand_full: bool, seed: int) -> Path:
    output_dir = output or (
        Path("outputs")
        / "simulation"
        / f"{env_name}{'_rand_full' if rand_full else ''}_d324_seed{seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _write_episode_results(
    output_dir: Path,
    episodes_requested: int,
    results: list[dict[str, Any]],
    *, episode_range: tuple[int,int] | list[int] | None = None,
) -> Path:
    """Atomically persist per-episode outcomes so partial runs remain inspectable."""
    results_path = output_dir / "episode_results.json"
    temporary_path = output_dir / "episode_results.json.tmp"
    payload = {
        "episodes_requested": episodes_requested,
        "episodes_completed": len(results),
        "successes": sum(int(result["success"]) for result in results),
        "results": results,
    }
    if episode_range is not None:
        payload["episode_range"] = list(episode_range)
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(results_path)
    return results_path


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)


if __name__ == "__main__":
    raise SystemExit(main())
