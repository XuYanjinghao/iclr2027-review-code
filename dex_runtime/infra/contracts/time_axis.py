"""Explicit policy/controller time-axis contracts for strict runtime execution."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionTimeAxis:
    """A single strict-runtime observation position.

    ``policy_step`` is the 20 Hz model clock while ``sim_step`` is the
    controller/MuJoCo clock.  They are intentionally independent.
    """

    policy_step: int
    sim_step: int
    policy_timestamp: float
    controller_timestamp: float

    def __post_init__(self) -> None:
        if self.policy_step < 0 or self.sim_step < 0:
            raise ValueError("time-axis steps must be non-negative")
        if self.policy_timestamp < 0 or self.controller_timestamp < 0:
            raise ValueError("time-axis timestamps must be non-negative")


@dataclass(frozen=True)
class TimedActionChunk:
    """Policy-rate actions retained until controller-rate resampling."""

    start_policy_step: int
    start_timestamp: float
    policy_dt: float
    actions: object
    chunk_id: int
    model_actions: object | None = None

    @property
    def end_timestamp(self) -> float:
        count = len(self.actions)
        return self.start_timestamp + max(0, count - 1) * self.policy_dt

