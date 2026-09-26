from __future__ import annotations

import dataclasses
import json
import signal
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .action_decoder import SafeActionDecoder
from .cameras import RealSenseRig
from .config import resolve_path
from .d324 import load_codec
from .hardware import DualRobotHardware, PhysicalState
from .local_policy import LocalStage2Policy


RISK_ACK = "I_HAVE_A_PHYSICAL_ESTOP"


def _next_seed(command: Any) -> PhysicalState:
    return PhysicalState(
        left_arm_q=np.asarray(command.left_arm_q),
        right_arm_q=np.asarray(command.right_arm_q),
        left_hand_deg=np.asarray(command.left_hand_deg),
        right_hand_deg=np.asarray(command.right_hand_deg),
        sampled_at=time.time(),
    )


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {key: _jsonable(item) for key, item in dataclasses.asdict(value).items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def run_local_policy(
    config: dict[str, Any], *, task_id: str, execute: bool, risk_ack: str
) -> None:
    control = config["control"]
    if execute and not bool(control.get("hardware_execution_enabled", False)):
        raise RuntimeError("hardware execution is disabled in configs/deployment.yaml")
    if execute and risk_ack != RISK_ACK:
        raise RuntimeError(f"physical execution requires --acknowledge-risk {RISK_ACK}")

    episode_id = f"real-{task_id}-{uuid.uuid4().hex[:10]}"
    log_dir = resolve_path(config, control.get("log_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{episode_id}.jsonl"
    stop = False

    def request_stop(*_: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    codec = load_codec(config)
    decoder = SafeActionDecoder(codec, config["safety"])
    policy = LocalStage2Policy(config)
    policy.start_episode(episode_id=episode_id, task_id=task_id)
    rate_hz = float(control.get("rate_hz", 30.0))
    horizon = int(control.get("execute_horizon", 8))
    if not 1 <= horizon <= 30:
        raise ValueError("control.execute_horizon must be in [1,30]")
    max_skew = float(control.get("max_camera_skew_s", 0.08))
    max_age = float(control.get("max_feedback_age_s", 0.25))

    print(
        f"episode={episode_id} mode={'EXECUTE' if execute else 'DRY-RUN'} log={log_path}",
        flush=True,
    )
    cameras = RealSenseRig(config["cameras"])
    hardware = DualRobotHardware(config, execute=execute)
    step = 0
    try:
        cameras.open()
        hardware.open()
        with log_path.open("a", encoding="utf-8", buffering=1) as log:
            while not stop:
                state = hardware.read_state()
                images, camera_diag = cameras.capture()
                if float(camera_diag["max_skew_s"]) > max_skew:
                    raise RuntimeError(f"camera skew exceeds limit: {camera_diag}")
                if time.time() - state.sampled_at > max_age:
                    raise RuntimeError("DexHand feedback is stale")
                state_d324 = decoder.state_to_d324(state)
                inference_started = time.monotonic()
                chunk = policy.predict(
                    step=step, state_d324=state_d324, rgb_by_camera=images
                )
                inference_s = time.monotonic() - inference_started

                seed = state
                for offset, action in enumerate(chunk[:horizon]):
                    if stop:
                        break
                    command, diagnostics = decoder.decode(action, seed)
                    hardware.send(command)
                    event = {
                        "time": time.time(),
                        "episode_id": episode_id,
                        "task_id": task_id,
                        "step": step,
                        "chunk_offset": offset,
                        "execute": execute,
                        "inference_s": inference_s,
                        "camera": camera_diag,
                        "state_d324": state_d324,
                        "action_d324": action,
                        "command": command,
                        "decode": diagnostics,
                    }
                    log.write(json.dumps(_jsonable(event), separators=(",", ":")) + "\n")
                    seed = _next_seed(command)
                    step += 1
                    deadline = time.monotonic() + 1.0 / rate_hz
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        time.sleep(remaining)
                if not execute:
                    print(
                        f"dry-run step={step} inference={inference_s:.3f}s "
                        f"camera_skew={camera_diag['max_skew_s']:.3f}s",
                        flush=True,
                    )
    except Exception:
        hardware.hold()
        raise
    finally:
        hardware.close()
        cameras.close()
        print(f"stopped; robot hold requested; log={log_path}", flush=True)
