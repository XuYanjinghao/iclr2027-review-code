from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .d324 import split_d324
from .hardware import PhysicalCommand, PhysicalState


@dataclass(frozen=True)
class DecodeDiagnostics:
    right_arm_position_error_m: float
    right_arm_rotation_error_deg: float
    left_arm_position_error_m: float
    left_arm_rotation_error_deg: float
    left_hand_keypoint_rmse_mm: float
    right_hand_keypoint_rmse_mm: float


class SafeActionDecoder:
    """D324 inverse plus fail-closed physical safety gates."""

    def __init__(self, codec: Any, safety: dict[str, Any]) -> None:
        self.codec = codec
        self.safety = safety

    def state_to_d324(self, state: PhysicalState) -> np.ndarray:
        # Dataset/calibration contract: canonical left = right arm + left hand.
        left, _ = self.codec.pack("left", state.right_arm_q, state.left_hand_deg)
        right, _ = self.codec.pack("right", state.left_arm_q, state.right_hand_deg)
        value = np.concatenate([left, right]).astype(np.float32)
        if value.shape != (324,) or not np.all(np.isfinite(value)):
            raise RuntimeError("physical feedback could not be encoded as finite D324")
        return value

    def decode(self, action_d324: np.ndarray, seed: PhysicalState) -> tuple[PhysicalCommand, DecodeDiagnostics]:
        canonical_left, canonical_right = split_d324(action_d324)
        right_arm, right_diag = self.codec.solve_arm_ik(
            "left", canonical_left, seed.right_arm_q
        )
        left_hand, left_hand_diag = self.codec.decode_hand_d162(
            "left", canonical_left, seed.left_hand_deg
        )
        left_arm, left_diag = self.codec.solve_arm_ik(
            "right", canonical_right, seed.left_arm_q
        )
        right_hand, right_hand_diag = self.codec.decode_hand_d162(
            "right", canonical_right, seed.right_hand_deg
        )
        values = DecodeDiagnostics(
            right_arm_position_error_m=float(right_diag["position_error_m"]),
            right_arm_rotation_error_deg=float(right_diag["rotation_error_deg"]),
            left_arm_position_error_m=float(left_diag["position_error_m"]),
            left_arm_rotation_error_deg=float(left_diag["rotation_error_deg"]),
            left_hand_keypoint_rmse_mm=float(left_hand_diag["keypoint_rmse_mm"]),
            right_hand_keypoint_rmse_mm=float(right_hand_diag["keypoint_rmse_mm"]),
        )
        self._require_safe(
            left_arm, right_arm, left_hand, right_hand, seed, values
        )
        return PhysicalCommand(left_arm, right_arm, left_hand, right_hand), values

    def _require_safe(
        self,
        left_arm: np.ndarray,
        right_arm: np.ndarray,
        left_hand: np.ndarray,
        right_hand: np.ndarray,
        seed: PhysicalState,
        diagnostics: DecodeDiagnostics,
    ) -> None:
        arrays = (left_arm, right_arm, left_hand, right_hand)
        if not all(np.all(np.isfinite(value)) for value in arrays):
            raise RuntimeError("decoded command contains NaN or Inf")
        max_pos = float(self.safety["max_ik_position_error_m"])
        max_rot = float(self.safety["max_ik_rotation_error_deg"])
        if max(diagnostics.left_arm_position_error_m, diagnostics.right_arm_position_error_m) > max_pos:
            raise RuntimeError(f"IK position residual exceeds {max_pos} m: {diagnostics}")
        if max(diagnostics.left_arm_rotation_error_deg, diagnostics.right_arm_rotation_error_deg) > max_rot:
            raise RuntimeError(f"IK rotation residual exceeds {max_rot} deg: {diagnostics}")
        max_arm_jump = float(self.safety["max_arm_target_jump_rad"])
        arm_jump = max(
            float(np.max(np.abs(left_arm - seed.left_arm_q))),
            float(np.max(np.abs(right_arm - seed.right_arm_q))),
        )
        if arm_jump > max_arm_jump:
            raise RuntimeError(f"arm target jump {arm_jump:.4f} rad exceeds {max_arm_jump:.4f}")
        max_hand_jump = float(self.safety["max_hand_target_jump_deg"])
        hand_jump = max(
            float(np.max(np.abs(left_hand - seed.left_hand_deg))),
            float(np.max(np.abs(right_hand - seed.right_hand_deg))),
        )
        if hand_jump > max_hand_jump:
            raise RuntimeError(f"hand target jump {hand_jump:.3f} deg exceeds {max_hand_jump:.3f}")
