from __future__ import annotations

import importlib
import sys
import time
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

from .hand_config import HandConfig


HAND_CONTROL_MODES = {
    "zero_torque": "ZERO_TORQUE",
    "current": "CURRENT",
    "speed": "SPEED",
    "hall_position": "HALL_POSITION",
    "cascaded_pid": "CASCADED_PID",
    "protect_hall_position": "PROTECT_HALL_POSITION",
    "mit_torque": "MIT_TORQUE",
    "impedance_grasp": "IMPEDANCE_GRASP",
}


@dataclass(frozen=True)
class HandPlan:
    start: dict[str, float]
    target: dict[str, float]
    path: list[dict[str, float]]


def validate_hand_targets(target: dict[str, float], config: HandConfig) -> dict[str, float]:
    unknown = sorted(set(target) - set(config.joint_names))
    if unknown:
        raise ValueError(f"未知手关节: {', '.join(unknown)}。")
    validated: dict[str, float] = {}
    for name, value in target.items():
        angle = float(value)
        if not np.isfinite(angle):
            raise ValueError(f"{name} 目标角包含 NaN 或 Inf。")
        lower, upper = config.joint_limits_deg[name]
        if angle < lower or angle > upper:
            raise ValueError(f"{name}={angle:.3f} deg 超过限位 [{lower:.3f}, {upper:.3f}] deg。")
        validated[name] = angle
    return validated


def target_from_vector(values: Iterable[float], config: HandConfig) -> dict[str, float]:
    array = np.asarray(list(values), dtype=float)
    if array.shape != (len(config.joint_names),):
        raise ValueError(f"--target-deg 必须包含 {len(config.joint_names)} 个角度。")
    return validate_hand_targets(dict(zip(config.joint_names, array)), config)


def interpolate_hand_targets(
    start: dict[str, float],
    target: dict[str, float],
    duration: float,
    rate: float,
    max_step_deg: float,
) -> list[dict[str, float]]:
    steps = max(2, int(round(float(duration) * float(rate))))
    max_step = abs(float(max_step_deg))
    path: list[dict[str, float]] = []
    previous = dict(start)
    for index in range(steps):
        alpha = index / float(steps - 1)
        smooth = alpha * alpha * (3.0 - 2.0 * alpha)
        point: dict[str, float] = {}
        for name, target_angle in target.items():
            raw_value = start.get(name, 0.0) + (target_angle - start.get(name, 0.0)) * smooth
            if max_step > 0.0:
                delta = float(np.clip(raw_value - previous.get(name, 0.0), -max_step, max_step))
                point[name] = previous.get(name, 0.0) + delta
            else:
                point[name] = raw_value
        previous = point
        path.append(point)
    return path


def limit_hand_command_lead(
    command: np.ndarray,
    feedback: np.ndarray,
    target: np.ndarray,
    max_step_deg: float,
    max_lead_deg: float,
    lead_limit_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Advance toward target without increasing an already full feedback lead."""
    current = np.asarray(command, dtype=float)
    actual = np.asarray(feedback, dtype=float)
    desired = np.asarray(target, dtype=float)
    if current.shape != actual.shape or current.shape != desired.shape:
        raise ValueError("手指命令、反馈和目标维度必须一致。")

    step = abs(float(max_step_deg))
    delta = np.clip(desired - current, -step, step) if step > 0.0 else desired - current
    lead = abs(float(max_lead_deg))
    if lead <= 0.0 or not np.all(np.isfinite(actual)):
        return current + delta

    tracking_error = current - actual
    moving_away = tracking_error * delta > 0.0
    if lead_limit_mask is not None:
        mask = np.asarray(lead_limit_mask, dtype=bool)
        if mask.shape != current.shape:
            raise ValueError("手指反馈领先限制掩码维度必须与命令一致。")
        moving_away &= mask
    headroom = np.maximum(0.0, lead - np.abs(tracking_error))
    delta[moving_away] = np.sign(delta[moving_away]) * np.minimum(
        np.abs(delta[moving_away]), headroom[moving_away]
    )
    return current + delta


def build_hand_plan(
    target: dict[str, float],
    config: HandConfig,
    duration: float,
    rate: float,
    start: Optional[dict[str, float]] = None,
) -> HandPlan:
    validated = validate_hand_targets(target, config)
    start_angles = {name: 0.0 for name in validated} if start is None else validate_hand_targets(start, config)
    missing = sorted(set(validated) - set(start_angles))
    if missing:
        raise ValueError(f"起点缺少手关节: {', '.join(missing)}。")
    path = interpolate_hand_targets(start_angles, validated, duration, rate, config.max_step_deg)
    return HandPlan(start={name: start_angles[name] for name in validated}, target=validated, path=path)


class DexHandClient:
    def __init__(self, hand: str, config: HandConfig) -> None:
        if hand not in {"left", "right"}:
            raise ValueError("hand 必须是 left 或 right。")
        self.hand = hand
        self.config = config
        self._hand = None
        self._zcan = None
        self._sdk = None
        self.sdk_path_used: Optional[str] = None
        self._last_joint_sample_board_stamps: Optional[tuple[int, ...]] = None

    def _import_sdk(self):
        if self._sdk is not None:
            return self._sdk

        errors: list[str] = []
        for sdk_path in self.config.sdk_paths:
            if sdk_path and sdk_path not in sys.path:
                sys.path.insert(0, sdk_path)
            try:
                self._sdk = importlib.import_module("pyzlg_dexhand")
                self.sdk_path_used = sdk_path
                return self._sdk
            except (TypeError, ModuleNotFoundError) as exc:
                errors.append(f"{sdk_path}: {exc}")
                self._clear_partial_import()

        raise RuntimeError(
            "导入 pyzlg_dexhand 失败。已尝试 config/hand.yaml 中的 SDK 路径，但当前 Python 环境都不可用。"
            + "\n".join([""] + errors)
        )

    @staticmethod
    def _clear_partial_import() -> None:
        for name in list(sys.modules):
            if name == "pyzlg_dexhand" or name.startswith("pyzlg_dexhand."):
                del sys.modules[name]

    def open(self):
        sdk = self._import_sdk()
        self.open_zcan()
        hand_class = sdk.LeftDexHand if self.hand == "left" else sdk.RightDexHand
        self._hand = hand_class(zcan=self._zcan, auto_init=False)
        self._hand.config.channel = self.config.channel
        if not self._hand.init(device_index=self.config.device_index):
            raise RuntimeError(f"{self.hand} 手初始化失败。")
        return self._hand

    def open_zcan(self):
        if self._zcan is not None:
            return self._zcan
        sdk = self._import_sdk()
        zcan_module = importlib.import_module("pyzlg_dexhand.zcan")
        device_type = getattr(zcan_module.ZCANDeviceType, self.config.device_type)
        self._zcan = sdk.ZCANWrapper()
        if not self._zcan.open(device_type=device_type, device_index=self.config.device_index):
            raise RuntimeError(
                f"打开 ZCAN 失败: device_type={self.config.device_type}, "
                f"device_index={self.config.device_index}。"
            )
        return self._zcan

    def close(self) -> None:
        if self._hand is not None:
            self._hand.close()
            self._hand = None
        if self._zcan is not None:
            self._zcan.close()
            self._zcan = None
        self._last_joint_sample_board_stamps = None

    def get_joint_angles(self, require_valid: bool = True) -> dict[str, float]:
        if self._hand is None:
            self.open()
        feedback = self._hand.get_feedback()
        return self._angles_from_feedback(feedback, require_valid=require_valid)

    def _angles_from_feedback(self, feedback, *, require_valid: bool) -> dict[str, float]:
        angles: dict[str, float] = {}
        for name in self.config.joint_names:
            joint = feedback.joints.get(name)
            if joint is None:
                raise RuntimeError(f"{self.hand} 手反馈中缺少 {name}。")
            angle = float(joint.angle)
            if require_valid and not np.isfinite(angle):
                raise RuntimeError(f"{self.hand} 手 {name} 当前角度无效: {angle}。")
            angles[name] = angle
        return angles

    def get_joint_angles_with_sample_time(
        self, require_valid: bool = True
    ) -> tuple[dict[str, float], Optional[float]]:
        """Return a full-hand sample only after every CAN board has updated.

        The SDK's per-joint timestamp is generated when its cached feedback is
        queried, so it cannot establish physical freshness.  Its board feedback
        timestamps are USB-CAN device ticks, not Unix time; compare them for
        change and stamp an accepted sample with the host read-completion time.
        """
        if self._hand is None:
            self.open()
        feedback = self._hand.get_feedback()
        angles = self._angles_from_feedback(feedback, require_valid=require_valid)
        board_states = getattr(self._hand, "board_states", None)
        board_count = (len(self.config.joint_names) + 1) // 2
        if not isinstance(board_states, dict) or len(board_states) < board_count:
            raise RuntimeError(f"{self.hand} 手 SDK 未提供完整的 CAN 板反馈状态。")
        stamps: list[int] = []
        for board_index in range(board_count):
            board = board_states.get(board_index)
            stamp = getattr(board, "feedback_timestamp", 0)
            if not isinstance(stamp, (int, float)) or not np.isfinite(stamp) or stamp <= 0:
                return angles, None
            stamps.append(int(stamp))
        current = tuple(stamps)
        previous = self._last_joint_sample_board_stamps
        if previous is not None and not all(
            latest != earlier for latest, earlier in zip(current, previous)
        ):
            return angles, None
        self._last_joint_sample_board_stamps = current
        return angles, time.time()

    def set_periodic_feedback(self, enable: bool, period_ms: Optional[int] = None) -> None:
        if self._hand is None:
            self.open()
        commands_module = importlib.import_module("pyzlg_dexhand.dexhand_protocol.commands")
        feedback_mode = commands_module.FeedbackMode.PERIODIC
        period = self.config.feedback_period_ms if period_ms is None else int(period_ms)
        ok = self._hand.set_feedback_mode(feedback_mode, period, bool(enable))
        if not ok:
            state = "开启" if enable else "关闭"
            raise RuntimeError(f"{self.hand} 手{state}周期反馈失败。")

    def wait_for_joint_angles(
        self,
        timeout: Optional[float] = None,
        poll_period: float = 0.02,
    ) -> dict[str, float]:
        deadline = time.time() + (self.config.feedback_timeout if timeout is None else float(timeout))
        latest: dict[str, float] = {}
        while time.time() <= deadline:
            latest = self.get_joint_angles(require_valid=False)
            if all(np.isfinite(latest[name]) for name in self.config.joint_names):
                return latest
            time.sleep(float(poll_period))
        invalid = [name for name in self.config.joint_names if not np.isfinite(latest.get(name, float("nan")))]
        raise RuntimeError(f"{self.hand} 手等待有效反馈超时，无效关节: {', '.join(invalid)}。")

    def wait_for_fresh_joint_angles(
        self,
        timeout: Optional[float] = None,
        poll_period: float = 0.02,
    ) -> tuple[dict[str, float], float]:
        """Wait until every CAN board contributes to one new valid sample."""
        wait_timeout = (
            self.config.feedback_timeout if timeout is None else float(timeout)
        )
        deadline = time.monotonic() + wait_timeout
        last_error = "六块 CAN 板尚未全部更新"
        while time.monotonic() <= deadline:
            try:
                angles, sample_time = self.get_joint_angles_with_sample_time(
                    require_valid=True
                )
                if sample_time is not None:
                    return angles, sample_time
                last_error = "六块 CAN 板尚未全部更新"
            except RuntimeError as exc:
                # A board can be absent for one poll while CAN frames are being
                # re-established. Keep polling until the common deadline.
                last_error = str(exc)
            time.sleep(float(poll_period))
        raise RuntimeError(
            f"{self.hand} 手等待新鲜、完整反馈超时: {last_error}。"
        )

    def get_firmware_versions(self) -> dict[str, object]:
        if self._hand is None:
            self.open()
        return self._hand.get_firmware_versions()

    def clear_errors(self) -> None:
        if self._hand is None:
            self.open()
        if not self._hand.clear_errors(use_broadcast=False):
            raise RuntimeError(f"{self.hand} 手清除电机错误失败。")

    def command_joint_angles(
        self,
        target: dict[str, float],
        control_mode: str,
        use_broadcast: bool = False,
        clear_error: bool = False,
        request_feedback: bool = True,
        current_ma: Optional[int] = None,
    ) -> None:
        """Send one validated joint-position command.

        Unlike ``move_path``, this method does not sleep.  It is intended for a
        caller that owns a fixed-rate control loop (for example glove teleop).
        Angles are expressed in degrees, matching the DexHand SDK.
        """
        validated = validate_hand_targets(target, self.config)
        if self._hand is None:
            self.open()
        if control_mode not in HAND_CONTROL_MODES:
            valid = ", ".join(sorted(HAND_CONTROL_MODES))
            raise ValueError(f"未知 DexHand 控制模式 '{control_mode}'。可选: {valid}。")
        sdk = self._import_sdk()
        mode = getattr(sdk.ControlMode, HAND_CONTROL_MODES[control_mode])
        command = validated
        if current_ma is not None:
            current = int(current_ma)
            if not 10 <= current <= 599:
                raise ValueError("DexHand 电流必须在 [10, 599] mA 范围内。")
            command = {
                name: sdk.JointCommand(position=angle, current=current)
                for name, angle in validated.items()
            }
        ok = self._hand.move_joints(
            **command,
            control_mode=mode,
            use_broadcast=bool(use_broadcast),
            clear_error=bool(clear_error),
            request_feedback=bool(request_feedback),
        )
        if not ok:
            raise RuntimeError(f"{self.hand} 手 move_joints 返回失败。")

    def move_path(
        self,
        path: list[dict[str, float]],
        control_mode: str,
        rate: float,
        use_broadcast: bool,
        clear_errors_after_move: bool,
        request_feedback: bool = True,
        current_ma: Optional[int] = None,
    ) -> None:
        if self._hand is None:
            self.open()
        sdk = self._import_sdk()
        mode_attr = HAND_CONTROL_MODES[control_mode]
        mode = getattr(sdk.ControlMode, mode_attr)
        current = None if current_ma is None else int(current_ma)
        if current is not None and not 10 <= current <= 599:
            raise ValueError("DexHand 电流必须在 [10, 599] mA 范围内。")
        period = 1.0 / float(rate)
        for point in path:
            command = point
            if current is not None:
                command = {
                    name: sdk.JointCommand(position=angle, current=current)
                    for name, angle in point.items()
                }
            ok = self._hand.move_joints(
                **command,
                control_mode=mode,
                use_broadcast=use_broadcast,
                clear_error=False,
                request_feedback=bool(request_feedback),
            )
            if not ok:
                raise RuntimeError(f"{self.hand} 手 move_joints 返回失败。")
            if clear_errors_after_move:
                self._hand.clear_errors(use_broadcast=False)
            time.sleep(period)
