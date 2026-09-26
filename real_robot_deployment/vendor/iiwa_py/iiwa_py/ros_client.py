from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Iterable

import numpy as np

from .config import ArmProfile, SafetyConfig
from .safety import as_joint_vector, interpolate_joint_path, require_joint_limits


@dataclass(frozen=True)
class JointStateSnapshot:
    q: np.ndarray
    dq: np.ndarray | None
    stamp: object | None
    effort: np.ndarray | None = None
    recv_time: float | None = None
    sequence: int = 0
    recv_interval_s: float = float("nan")


class IiwaRosClient:
    def __init__(self, arm: ArmProfile, safety: SafetyConfig, node_name: str = "iiwa_py_client") -> None:
        import rospy
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray

        self.rospy = rospy
        self.JointState = JointState
        self.Float64MultiArray = Float64MultiArray
        self.arm = arm
        self.safety = safety
        self._latest: JointStateSnapshot | None = None
        self._state_count = 0

        if not rospy.core.is_initialized():
            rospy.init_node(node_name, anonymous=True, disable_signals=True)

        self._subscriber = rospy.Subscriber(arm.joint_state_topic, JointState, self._joint_state_callback, queue_size=1)
        self._publisher = rospy.Publisher(arm.joint_command_topic, Float64MultiArray, queue_size=10)

    def _joint_state_callback(self, msg) -> None:
        recv_time = time.time()
        name_to_index = {name: index for index, name in enumerate(msg.name)}
        if any(name not in name_to_index for name in self.arm.joint_names):
            return
        q = np.array([msg.position[name_to_index[name]] for name in self.arm.joint_names], dtype=float)
        dq = None
        if len(msg.velocity) >= len(msg.name):
            dq = np.array([msg.velocity[name_to_index[name]] for name in self.arm.joint_names], dtype=float)
        effort = None
        if len(msg.effort) >= len(msg.name):
            effort = np.array([msg.effort[name_to_index[name]] for name in self.arm.joint_names], dtype=float)
        recv_interval_s = (
            recv_time - self._latest.recv_time
            if self._latest is not None and self._latest.recv_time is not None
            else float("nan")
        )
        self._state_count += 1
        self._latest = JointStateSnapshot(
            q=q,
            dq=dq,
            stamp=getattr(msg.header, "stamp", None),
            effort=effort,
            recv_time=recv_time,
            sequence=self._state_count,
            recv_interval_s=recv_interval_s,
        )

    def wait_for_joint_state(self, timeout: float | None = None) -> JointStateSnapshot:
        timeout_sec = self.safety.joint_state_timeout if timeout is None else float(timeout)
        if self._latest is not None:
            return self._latest
        try:
            msg = self.rospy.wait_for_message(self.arm.joint_state_topic, self.JointState, timeout=timeout_sec)
            self._joint_state_callback(msg)
        except self.rospy.ROSException:
            pass
        if self._latest is None:
            raise RuntimeError(f"等待关节状态超时: {self.arm.joint_state_topic}。")
        return self._latest

    def get_latest_joint_state(self) -> JointStateSnapshot | None:
        return self._latest

    def wait_for_subscriber(self, timeout: float | None = None) -> None:
        timeout_sec = self.safety.subscriber_timeout if timeout is None else float(timeout)
        deadline = self.rospy.Time.now() + self.rospy.Duration.from_sec(timeout_sec)
        rate = self.rospy.Rate(20)
        while not self.rospy.is_shutdown():
            if self._publisher.get_num_connections() > 0:
                return
            if self.rospy.Time.now() > deadline:
                break
            rate.sleep()
        raise RuntimeError(f"命令 topic 没有检测到订阅者: {self.arm.joint_command_topic}。")

    def publish_joint_positions(self, q: Iterable[float]) -> None:
        q_array = require_joint_limits(q, self.safety.joint_limits_rad)
        msg = self.Float64MultiArray()
        msg.data = [float(value) for value in q_array]
        self._publisher.publish(msg)

    def move_joint_positions(
        self,
        q_target: Iterable[float],
        duration: float | None = None,
        rate_hz: float | None = None,
        execute: bool = False,
        q_start: Iterable[float] | None = None,
    ) -> list[np.ndarray]:
        target = require_joint_limits(q_target, self.safety.joint_limits_rad)
        start = as_joint_vector(q_start, "起始关节角 q_start") if q_start is not None else self.wait_for_joint_state().q
        require_joint_limits(start, self.safety.joint_limits_rad)

        move_duration = self.safety.default_duration if duration is None else float(duration)
        move_rate = self.safety.default_rate if rate_hz is None else float(rate_hz)
        path = interpolate_joint_path(start, target, move_duration, move_rate, self.safety.max_step_rad)

        if execute:
            self.wait_for_subscriber()
            ros_rate = self.rospy.Rate(move_rate)
            for q in path:
                if self.rospy.is_shutdown():
                    break
                self.publish_joint_positions(q)
                ros_rate.sleep()
        return path
