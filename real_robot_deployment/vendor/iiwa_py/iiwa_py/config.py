from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "iiwa.yaml"


@dataclass(frozen=True)
class ArmProfile:
    name: str
    joint_state_topic: str
    joint_command_topic: str
    joint_names: list[str]
    model_joint_names: list[str]
    site_name: str


@dataclass(frozen=True)
class DualArmProfile:
    name: str
    left: ArmProfile
    right: ArmProfile


@dataclass(frozen=True)
class SafetyConfig:
    joint_limits_rad: list[tuple[float, float]]
    max_step_rad: float
    default_duration: float
    default_rate: float
    subscriber_timeout: float
    joint_state_timeout: float


@dataclass(frozen=True)
class KinematicsConfig:
    model_path: str
    ik_max_iters: int
    ik_tolerance: float
    ik_step_scale: float
    ik_damping: float
    ik_max_step_rad: float


@dataclass(frozen=True)
class IiwaConfig:
    arm_profiles: dict[str, ArmProfile]
    dual_arm_profiles: dict[str, DualArmProfile]
    safety: SafetyConfig
    kinematics: KinematicsConfig

    def arm(self, name: str) -> ArmProfile:
        try:
            return self.arm_profiles[name]
        except KeyError as exc:
            valid = ", ".join(sorted(self.arm_profiles))
            raise KeyError(f"未知机械臂配置 '{name}'。可选配置: {valid}") from exc

    def dual_arm(self, name: str = "dual") -> DualArmProfile:
        try:
            return self.dual_arm_profiles[name]
        except KeyError as exc:
            valid = ", ".join(sorted(self.dual_arm_profiles))
            raise KeyError(f"未知双臂配置 '{name}'。可选配置: {valid}") from exc


def _require_list(value: Any, name: str, length: int | None = None) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} 必须是列表。")
    if length is not None and len(value) != length:
        raise ValueError(f"{name} 必须包含 {length} 个元素。")
    return value


def _load_arm_profile(name: str, values: dict[str, Any]) -> ArmProfile:
    if not isinstance(values, dict):
        raise ValueError(f"机械臂配置 {name} 必须是映射结构。")
    return ArmProfile(
        name=name,
        joint_state_topic=str(values["joint_state_topic"]),
        joint_command_topic=str(values["joint_command_topic"]),
        joint_names=[str(v) for v in _require_list(values["joint_names"], f"{name}.joint_names", 7)],
        model_joint_names=[
            str(v) for v in _require_list(values["model_joint_names"], f"{name}.model_joint_names", 7)
        ],
        site_name=str(values["site_name"]),
    )


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> IiwaConfig:
    config_path = Path(path).expanduser()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError(f"配置文件格式无效: {config_path}")

    profile_raw = raw.get("arm_profiles", {})
    if not isinstance(profile_raw, dict) or not profile_raw:
        raise ValueError("配置文件必须定义非空的 arm_profiles。")

    profiles: dict[str, ArmProfile] = {}
    for name, values in profile_raw.items():
        profiles[name] = _load_arm_profile(name, values)

    dual_profile_raw = raw.get("dual_arm_profiles", {})
    if not isinstance(dual_profile_raw, dict) or not dual_profile_raw:
        raise ValueError("配置文件必须定义非空的 dual_arm_profiles。")

    dual_profiles: dict[str, DualArmProfile] = {}
    for name, values in dual_profile_raw.items():
        if not isinstance(values, dict):
            raise ValueError(f"dual_arm_profiles.{name} 必须是映射结构。")
        dual_profiles[name] = DualArmProfile(
            name=name,
            left=_load_arm_profile(f"{name}.left", values["left"]),
            right=_load_arm_profile(f"{name}.right", values["right"]),
        )

    safety_raw = raw.get("safety", {})
    limits = _require_list(safety_raw.get("joint_limits_rad"), "safety.joint_limits_rad", 7)
    safety = SafetyConfig(
        joint_limits_rad=[(float(pair[0]), float(pair[1])) for pair in limits],
        max_step_rad=float(safety_raw.get("max_step_rad", 0.01)),
        default_duration=float(safety_raw.get("default_duration", 3.0)),
        default_rate=float(safety_raw.get("default_rate", 20.0)),
        subscriber_timeout=float(safety_raw.get("subscriber_timeout", 3.0)),
        joint_state_timeout=float(safety_raw.get("joint_state_timeout", 10.0)),
    )

    kin_raw = raw.get("kinematics", {})
    kinematics = KinematicsConfig(
        model_path=str(kin_raw["model_path"]),
        ik_max_iters=int(kin_raw.get("ik_max_iters", 100)),
        ik_tolerance=float(kin_raw.get("ik_tolerance", 1e-4)),
        ik_step_scale=float(kin_raw.get("ik_step_scale", 0.5)),
        ik_damping=float(kin_raw.get("ik_damping", 1e-4)),
        ik_max_step_rad=float(kin_raw.get("ik_max_step_rad", 0.05)),
    )

    return IiwaConfig(
        arm_profiles=profiles,
        dual_arm_profiles=dual_profiles,
        safety=safety,
        kinematics=kinematics,
    )
