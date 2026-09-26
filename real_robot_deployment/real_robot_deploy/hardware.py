from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .config import resolve_path
from .runtime import activate_vendor


@dataclass(frozen=True)
class PhysicalState:
    left_arm_q: np.ndarray
    right_arm_q: np.ndarray
    left_hand_deg: np.ndarray
    right_hand_deg: np.ndarray
    sampled_at: float


@dataclass(frozen=True)
class PhysicalCommand:
    left_arm_q: np.ndarray
    right_arm_q: np.ndarray
    left_hand_deg: np.ndarray
    right_hand_deg: np.ndarray


class DualRobotHardware:
    """Thin adapter around the proven iiwa_py ROS and DexHand clients."""

    def __init__(self, config: dict[str, Any], *, execute: bool) -> None:
        activate_vendor()
        from iiwa_py.config import load_config as load_iiwa_config
        from iiwa_py.hand_config import load_hand_config

        self.execute = bool(execute)
        robot = config["robot"]
        self.iiwa_config = load_iiwa_config(resolve_path(config, robot["iiwa_config_path"]))
        base_hand = load_hand_config(resolve_path(config, robot["hand_config_path"]))
        self.hand_configs = {}
        for side in ("left", "right"):
            device = base_hand.hand_devices[side]
            self.hand_configs[side] = replace(
                base_hand,
                device_index=int(device["device_index"]),
                device_type=str(device["device_type"]),
                channel=int(device.get("channel", base_hand.channel)),
            )
        self._arms: dict[str, Any] = {}
        self._hands: dict[str, Any] = {}
        self._publishers: dict[str, Any] = {}

    def open(self) -> None:
        from iiwa_py.hand_control import DexHandClient
        from iiwa_py.ros_client import IiwaRosClient
        from iiwa_py.teleop_runtime import FixedRateVectorPublisher

        profile = self.iiwa_config.dual_arm("dual")
        self._arms = {
            "left": IiwaRosClient(profile.left, self.iiwa_config.safety, "d324_local_policy"),
            "right": IiwaRosClient(profile.right, self.iiwa_config.safety, "d324_local_policy"),
        }
        for arm in self._arms.values():
            arm.wait_for_joint_state()
            if self.execute:
                arm.wait_for_subscriber()
        self._hands = {
            side: DexHandClient(side, self.hand_configs[side]) for side in ("left", "right")
        }
        for hand in self._hands.values():
            hand.open()
            hand.set_periodic_feedback(True)
            hand.wait_for_fresh_joint_angles()
        if self.execute:
            rate = float(self.iiwa_config.safety.default_rate)
            self._publishers = {
                side: FixedRateVectorPublisher(
                    arm.publish_joint_positions, rate, f"{side}_iiwa_policy_publisher"
                )
                for side, arm in self._arms.items()
            }
            initial = self.read_state()
            self._publishers["left"].set_target(initial.left_arm_q)
            self._publishers["right"].set_target(initial.right_arm_q)

    @staticmethod
    def _hand_vector(values: dict[str, float], names: list[str]) -> np.ndarray:
        return np.asarray([values[name] for name in names], dtype=np.float64)

    def read_state(self) -> PhysicalState:
        if not self._arms or not self._hands:
            raise RuntimeError("hardware is not open")
        left_arm = self._arms["left"].wait_for_joint_state().q.copy()
        right_arm = self._arms["right"].wait_for_joint_state().q.copy()
        left_hand, left_stamp = self._hands["left"].wait_for_fresh_joint_angles()
        right_hand, right_stamp = self._hands["right"].wait_for_fresh_joint_angles()
        return PhysicalState(
            left_arm_q=left_arm,
            right_arm_q=right_arm,
            left_hand_deg=self._hand_vector(left_hand, self.hand_configs["left"].joint_names),
            right_hand_deg=self._hand_vector(right_hand, self.hand_configs["right"].joint_names),
            sampled_at=min(float(left_stamp), float(right_stamp)),
        )

    def send(self, command: PhysicalCommand) -> None:
        if not self.execute:
            return
        self._publishers["left"].set_target(command.left_arm_q)
        self._publishers["right"].set_target(command.right_arm_q)
        for side, vector in (
            ("left", command.left_hand_deg), ("right", command.right_hand_deg)
        ):
            hand_config = self.hand_configs[side]
            target = dict(zip(hand_config.joint_names, np.asarray(vector, dtype=float)))
            self._hands[side].command_joint_angles(
                target,
                control_mode=hand_config.control_mode,
                use_broadcast=hand_config.use_broadcast,
                clear_error=False,
                request_feedback=False,
            )

    def hold(self) -> None:
        if not self.execute or not self._arms:
            return
        for side, arm in self._arms.items():
            latest = arm.get_latest_joint_state()
            if latest is not None:
                self._publishers[side].set_target(latest.q)

    def close(self) -> None:
        self.hold()
        time.sleep(0.05 if self.execute else 0.0)
        for publisher in self._publishers.values():
            publisher.close()
        self._publishers.clear()
        for hand in self._hands.values():
            try:
                hand.set_periodic_feedback(False)
            except Exception:
                pass
            hand.close()
        self._hands.clear()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()
