"""Action contract constants and helpers."""

from __future__ import annotations

from dataclasses import dataclass


MANO_D324 = "mano_d324"
ROBOT_DOF = "robot_dof"


@dataclass(frozen=True)
class ActionContract:
    action_space: str = MANO_D324
    horizon: int = 50
    dof: int = 324
    normalized: bool = False

    def shape(self) -> list[int]:
        return [self.horizon, self.dof]


DEFAULT_ACTION_CONTRACT = ActionContract()

