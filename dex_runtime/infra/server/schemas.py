"""Pydantic schemas for the runtime bridge HTTP API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Literal

from pydantic import BaseModel, Field


class EncodeDemoRequest(BaseModel):
    demo_id: str
    demo_path: Optional[str] = None
    platform_id: str = "unknown"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EncodeDemoResponse(BaseModel):
    status: str
    demo_id: Optional[str] = None
    message: str = ""
    z_intent_ready: bool = False


class InferRequest(BaseModel):
    robot_id: str
    step: int
    proprio: List[float]
    platform_id: str = "unknown"
    image_b64: Optional[str] = None
    images_b64: Optional[List[str]] = None
    images_compacted: bool = False
    image_shape: Optional[List[int]] = None
    visual_features_b64: Optional[str] = None
    visual_feature_shape: Optional[List[int]] = None
    vision_attention_mask: Optional[List[bool]] = None
    camera_valid_mask: Optional[List[bool]] = None
    timestamp: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ObserveRequest(BaseModel):
    robot_id: str
    step: int
    proprio: List[float]
    platform_id: str = "unknown"
    image_b64: Optional[str] = None
    images_b64: Optional[List[str]] = None
    images_compacted: bool = False
    image_shape: Optional[List[int]] = None
    visual_features_b64: Optional[str] = None
    visual_feature_shape: Optional[List[int]] = None
    vision_attention_mask: Optional[List[bool]] = None
    camera_valid_mask: Optional[List[bool]] = None
    timestamp: Optional[float] = None
    last_executed_step: Optional[int] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ActRequest(ObserveRequest):
    return_horizon: int = 4


class StrictObserveRequest(ObserveRequest):
    """Strict API keeps policy and controller clocks explicit."""

    sim_step: int
    timestamp: float
    execution_mode: Literal["strict_scheduler", "strict_rtc", "official_dp"] = "strict_scheduler"
    last_executed_sim_step: Optional[int] = None
    last_executed_policy_step: Optional[int] = None


class StrictActRequest(StrictObserveRequest):
    return_horizon: int = 0


class ResetEpisodeResponse(BaseModel):
    status: str
    message: str = ""


class InferResponse(BaseModel):
    status: str
    robot_id: str
    platform_id: str
    step: int
    action_space: str
    normalized: bool
    horizon: int
    dof: int
    action_shape: List[int]
    action: Optional[List[List[float]]] = None
    message: str = ""
    latency_ms: Optional[float] = None
    runner_mode: str = "unknown"


class ObserveResponse(BaseModel):
    status: str
    robot_id: str
    platform_id: str
    step: int
    buffer_remaining: int
    prefetch_started: bool = False
    inflight: bool = False
    chunk_id: int = 0
    recommended_return_horizon: int = 4
    message: str = ""
    runner_mode: str = "unknown"


class ActResponse(BaseModel):
    status: str
    robot_id: str
    platform_id: str
    step: int
    action_space: str
    normalized: bool
    dof: int
    actions: Optional[List[List[float]]] = None
    action_shape: List[int]
    chunk_id: int = 0
    buffer_remaining: int = 0
    source: str = "unknown"
    latency_ms: Optional[float] = None
    recommended_return_horizon: int = 4
    message: str = ""
    runner_mode: str = "unknown"


class StrictObserveResponse(BaseModel):
    status: str
    robot_id: str
    platform_id: str
    policy_step: int
    sim_step: int
    buffer_remaining: int = 0
    chunk_id: int = 0
    recommended_return_horizon: int = 1
    latency_p95_ms: Optional[float] = None
    latency_ema_ms: Optional[float] = None
    stale_discarded: int = 0
    underflow_count: int = 0
    hold_last_count: int = 0
    prefetch_started: bool = False
    inflight: bool = False
    prefetch_failures: int = 0
    rtc_supported: bool = False
    rtc_used: bool = False
    message: str = ""
    runner_mode: str = "unknown"


class StrictActResponse(BaseModel):
    status: str
    robot_id: str
    platform_id: str
    policy_step: int
    sim_step: int
    action_space: str
    normalized: bool
    dof: int
    actions: Optional[List[List[float]]] = None
    action_shape: List[int]
    action_timestamps: List[float] = Field(default_factory=list)
    policy_target_timestamps: List[float] = Field(default_factory=list)
    controller_target_timestamps: List[float] = Field(default_factory=list)
    controller_steps: List[int] = Field(default_factory=list)
    chunk_id: int = 0
    buffer_remaining: int = 0
    source: str = "unknown"
    effective_return_horizon: int = 0
    recommended_return_horizon: int = 1
    latency_ms: Optional[float] = None
    latency_p95_ms: Optional[float] = None
    latency_ema_ms: Optional[float] = None
    stale_discarded: int = 0
    underflow_count: int = 0
    hold_last_count: int = 0
    prefetch_started: bool = False
    inflight: bool = False
    prefetch_failures: int = 0
    rtc_supported: bool = False
    rtc_used: bool = False
    chunk_start_timestamp: Optional[float] = None
    chunk_end_timestamp: Optional[float] = None
    message: str = ""
    runner_mode: str = "unknown"


class HealthResponse(BaseModel):
    status: str
    time: float
    runner_mode: str
    demo_encoded: bool
    demo_id: Optional[str] = None
    action_space: str
    horizon: int
    dof: int
    normalized: bool
    device: str = "unknown"
    rtc_supported: bool = False
