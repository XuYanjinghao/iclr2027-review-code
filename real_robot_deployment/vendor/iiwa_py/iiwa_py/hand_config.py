from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml


DEFAULT_HAND_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "hand.yaml"


@dataclass(frozen=True)
class HandConfig:
    sdk_path: str
    sdk_paths: list[str]
    joint_names: list[str]
    joint_limits_deg: dict[str, tuple[float, float]]
    duration: float
    rate: float
    max_step_deg: float
    zero_current_ma: int
    zero_hold_duration: float
    control_mode: str
    use_broadcast: bool
    clear_errors_after_move: bool
    device_index: int
    device_type: str
    channel: int
    feedback_period_ms: int
    feedback_timeout: float
    hand_devices: dict[str, dict[str, Any]]


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} 必须是映射结构。")
    return value


def _require_list(value: Any, name: str, length: Optional[int] = None) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} 必须是列表。")
    if length is not None and len(value) != length:
        raise ValueError(f"{name} 必须包含 {length} 个元素。")
    return value


def load_hand_config(path: Any = DEFAULT_HAND_CONFIG_PATH) -> HandConfig:
    config_path = Path(path).expanduser()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"配置文件格式无效: {config_path}")

    joint_names = [str(name) for name in _require_list(raw.get("joint_names"), "joint_names", 12)]
    limits_raw = _require_mapping(raw.get("joint_limits_deg"), "joint_limits_deg")
    joint_limits: dict[str, tuple[float, float]] = {}
    for name in joint_names:
        pair = _require_list(limits_raw.get(name), f"joint_limits_deg.{name}", 2)
        joint_limits[name] = (float(pair[0]), float(pair[1]))

    defaults = _require_mapping(raw.get("defaults", {}), "defaults")
    hand_devices_raw = _require_mapping(raw.get("hand_devices", {}), "hand_devices")
    hand_devices = {str(name): _require_mapping(value, f"hand_devices.{name}") for name, value in hand_devices_raw.items()}
    sdk_path = str(raw["sdk_path"])
    sdk_paths_raw = raw.get("sdk_paths", [sdk_path])
    sdk_paths = [str(path) for path in _require_list(sdk_paths_raw, "sdk_paths")]
    if sdk_path not in sdk_paths:
        sdk_paths.insert(0, sdk_path)

    zero_current_ma = int(defaults.get("zero_current_ma", 40))
    if not 10 <= zero_current_ma <= 599:
        raise ValueError("defaults.zero_current_ma 必须在 [10, 599] mA 范围内。")
    zero_hold_duration = float(defaults.get("zero_hold_duration", 1.0))
    if zero_hold_duration < 0.0:
        raise ValueError("defaults.zero_hold_duration 不能小于 0 s。")

    return HandConfig(
        sdk_path=sdk_path,
        sdk_paths=sdk_paths,
        joint_names=joint_names,
        joint_limits_deg=joint_limits,
        duration=float(defaults.get("duration", 3.0)),
        rate=float(defaults.get("rate", 20.0)),
        max_step_deg=float(defaults.get("max_step_deg", 2.0)),
        zero_current_ma=zero_current_ma,
        zero_hold_duration=zero_hold_duration,
        control_mode=str(defaults.get("control_mode", "cascaded_pid")),
        use_broadcast=bool(defaults.get("use_broadcast", False)),
        clear_errors_after_move=bool(defaults.get("clear_errors_after_move", True)),
        device_index=int(defaults.get("device_index", 0)),
        device_type=str(defaults.get("device_type", "ZCAN_USBCANFD_100U")),
        channel=int(defaults.get("channel", 0)),
        feedback_period_ms=int(defaults.get("feedback_period_ms", 20)),
        feedback_timeout=float(defaults.get("feedback_timeout", 1.0)),
        hand_devices=hand_devices,
    )
