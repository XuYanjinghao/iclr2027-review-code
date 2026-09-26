"""Robot/platform metadata registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class RobotSpec:
    robot_id: str
    action_space: str = "mano_d324"
    dof: int = 324
    platform_id: str = "unknown"


DEFAULT_ROBOTS: Dict[str, RobotSpec] = {
    "hand12": RobotSpec(robot_id="hand12", platform_id="isaac_sim"),
    "real_arm": RobotSpec(robot_id="real_arm", platform_id="real_robot"),
}


def get_robot_spec(robot_id: str) -> RobotSpec:
    return DEFAULT_ROBOTS.get(robot_id, RobotSpec(robot_id=robot_id))

