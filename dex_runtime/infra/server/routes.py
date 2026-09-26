"""FastAPI route wiring for the runtime bridge."""

from __future__ import annotations

from time import perf_counter, time

import numpy as np
from fastapi import APIRouter, HTTPException

from dex_runtime.infra.contracts.observation_contract import Observation
from dex_runtime.infra.io.feature_codec import decode_npy_b64
from dex_runtime.infra.io.image_codec import decode_image_b64, decode_images_b64
from dex_runtime.infra.io.proprio_codec import as_float32_vector
from dex_runtime.infra.runners.base import RuntimeRunner
from dex_runtime.infra.server.action_chunk_manager import ActionChunkManager
from dex_runtime.infra.server.official_dp_action_chunk_manager import OfficialDPActionChunkManager
from dex_runtime.infra.server.strict_action_chunk_manager import StrictActionChunkManager
from dex_runtime.infra.server.schemas import (
    ActRequest,
    ActResponse,
    EncodeDemoRequest,
    EncodeDemoResponse,
    HealthResponse,
    InferRequest,
    InferResponse,
    ObserveRequest,
    ObserveResponse,
    ResetEpisodeResponse,
    StrictActRequest,
    StrictActResponse,
    StrictObserveRequest,
    StrictObserveResponse,
)


def create_router(runner: RuntimeRunner) -> APIRouter:
    router = APIRouter()
    action_manager = ActionChunkManager(runner)
    strict_action_manager = StrictActionChunkManager(runner)
    official_dp_action_manager = (
        OfficialDPActionChunkManager(runner)
        if int(runner.config.action_contract.dof) in {22, 44}
        else None
    )

    @router.on_event("shutdown")
    def shutdown_action_manager() -> None:
        action_manager.shutdown()
        strict_action_manager.shutdown()
        if official_dp_action_manager is not None:
            official_dp_action_manager.shutdown()

    @router.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        h = runner.health()
        contract = h.action_contract
        return HealthResponse(
            status="ok",
            time=time(),
            runner_mode=h.mode,
            demo_encoded=h.demo_encoded,
            demo_id=h.demo_id,
            action_space=contract.action_space,
            horizon=contract.horizon,
            dof=contract.dof,
            normalized=contract.normalized,
            device=h.device,
            rtc_supported=bool(h.rtc_supported),
        )

    @router.post("/encode_demo", response_model=EncodeDemoResponse)
    def encode_demo(req: EncodeDemoRequest) -> EncodeDemoResponse:
        try:
            message = runner.encode_demo(
                demo_id=req.demo_id,
                demo_path=req.demo_path,
                metadata={"platform_id": req.platform_id, **req.metadata},
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        action_manager.reset()
        strict_action_manager.reset()
        if official_dp_action_manager is not None:
            official_dp_action_manager.reset()
        return EncodeDemoResponse(
            status="ok",
            demo_id=req.demo_id,
            message=message,
            z_intent_ready=True,
        )

    @router.post("/infer", response_model=InferResponse)
    def infer(req: InferRequest) -> InferResponse:
        start = perf_counter()
        try:
            obs = _observation_from_request(req)
            result = runner.infer(obs)
        except Exception as exc:
            h = runner.health()
            contract = h.action_contract
            return InferResponse(
                status="error",
                robot_id=req.robot_id,
                platform_id=req.platform_id,
                step=int(req.step),
                action_space=contract.action_space,
                normalized=contract.normalized,
                horizon=contract.horizon,
                dof=contract.dof,
                action_shape=contract.shape(),
                action=None,
                message=str(exc),
                runner_mode=h.mode,
                latency_ms=(perf_counter() - start) * 1000.0,
            )

        contract = result.action_contract
        return InferResponse(
            status="ok",
            robot_id=req.robot_id,
            platform_id=req.platform_id,
            step=int(req.step),
            action_space=contract.action_space,
            normalized=contract.normalized,
            horizon=contract.horizon,
            dof=contract.dof,
            action_shape=list(result.action.shape),
            action=result.action.tolist(),
            message=result.message,
            runner_mode=runner.health().mode,
            latency_ms=(perf_counter() - start) * 1000.0,
        )

    @router.post("/observe", response_model=ObserveResponse)
    def observe(req: ObserveRequest) -> ObserveResponse:
        try:
            obs = _observation_from_request(req)
            result = action_manager.observe(obs, last_executed_step=req.last_executed_step)
        except Exception as exc:
            return ObserveResponse(
                status="error",
                robot_id=req.robot_id,
                platform_id=req.platform_id,
                step=int(req.step),
                buffer_remaining=0,
                message=str(exc),
                runner_mode=runner.health().mode,
            )
        return ObserveResponse(
            status="ok",
            robot_id=req.robot_id,
            platform_id=req.platform_id,
            step=int(req.step),
            buffer_remaining=result.buffer_remaining,
            prefetch_started=result.prefetch_started,
            inflight=result.inflight,
            chunk_id=result.chunk_id,
            recommended_return_horizon=result.recommended_return_horizon,
            message=result.message,
            runner_mode=runner.health().mode,
        )

    @router.post("/act", response_model=ActResponse)
    def act(req: ActRequest) -> ActResponse:
        start = perf_counter()
        h = runner.health()
        contract = h.action_contract
        try:
            obs = _observation_from_request(req)
            result = action_manager.act(
                obs,
                return_horizon=req.return_horizon,
                last_executed_step=req.last_executed_step,
            )
        except Exception as exc:
            return ActResponse(
                status="error",
                robot_id=req.robot_id,
                platform_id=req.platform_id,
                step=int(req.step),
                action_space=contract.action_space,
                normalized=contract.normalized,
                dof=contract.dof,
                actions=None,
                action_shape=[int(req.return_horizon), contract.dof],
                message=str(exc),
                runner_mode=h.mode,
                latency_ms=(perf_counter() - start) * 1000.0,
            )
        return ActResponse(
            status="ok",
            robot_id=req.robot_id,
            platform_id=req.platform_id,
            step=int(req.step),
            action_space=contract.action_space,
            normalized=contract.normalized,
            dof=contract.dof,
            actions=result.actions.tolist(),
            action_shape=list(result.actions.shape),
            chunk_id=result.chunk_id,
            buffer_remaining=result.buffer_remaining,
            source=result.source,
            latency_ms=(perf_counter() - start) * 1000.0,
            recommended_return_horizon=result.recommended_return_horizon,
            message=result.message,
            runner_mode=h.mode,
        )

    @router.post("/observe_strict", response_model=StrictObserveResponse)
    def observe_strict(req: StrictObserveRequest) -> StrictObserveResponse:
        try:
            obs = _observation_from_request(req)
            manager = official_dp_action_manager if req.execution_mode == "official_dp" else strict_action_manager
            if manager is None:
                raise ValueError("official_dp requires native 22D/44D robot actions")
            result = manager.observe(
                obs,
                sim_step=req.sim_step,
                policy_step=req.step,
                timestamp=float(req.timestamp if req.timestamp is not None else time()),
                last_executed_sim_step=req.last_executed_sim_step,
                last_executed_policy_step=req.last_executed_policy_step,
                execution_mode=req.execution_mode,
            )
        except Exception as exc:
            return StrictObserveResponse(
                status="error",
                robot_id=req.robot_id,
                platform_id=req.platform_id,
                policy_step=int(req.step),
                sim_step=int(req.sim_step),
                message=str(exc),
                runner_mode=runner.health().mode,
            )
        return StrictObserveResponse(
            status="ok",
            robot_id=req.robot_id,
            platform_id=req.platform_id,
            policy_step=int(req.step),
            sim_step=int(req.sim_step),
            buffer_remaining=result.buffer_remaining,
            chunk_id=result.chunk_id,
            recommended_return_horizon=result.recommended_return_horizon,
            latency_p95_ms=result.latency_p95_ms,
            latency_ema_ms=result.latency_ema_ms,
            stale_discarded=result.stale_discarded,
            underflow_count=result.underflow_count,
            hold_last_count=result.hold_last_count,
            prefetch_started=result.prefetch_started,
            inflight=result.inflight,
            prefetch_failures=result.prefetch_failures,
            rtc_supported=result.rtc_supported,
            rtc_used=result.rtc_used,
            message=result.message,
            runner_mode=runner.health().mode,
        )

    @router.post("/act_strict", response_model=StrictActResponse)
    def act_strict(req: StrictActRequest) -> StrictActResponse:
        start = perf_counter()
        h = runner.health()
        contract = h.action_contract
        try:
            obs = _observation_from_request(req)
            manager = official_dp_action_manager if req.execution_mode == "official_dp" else strict_action_manager
            if manager is None:
                raise ValueError("official_dp requires native 22D/44D robot actions")
            result = manager.act(
                obs,
                sim_step=req.sim_step,
                policy_step=req.step,
                timestamp=float(req.timestamp if req.timestamp is not None else time()),
                return_horizon=req.return_horizon,
                last_executed_sim_step=req.last_executed_sim_step,
                last_executed_policy_step=req.last_executed_policy_step,
                execution_mode=req.execution_mode,
            )
        except Exception as exc:
            return StrictActResponse(
                status="error",
                robot_id=req.robot_id,
                platform_id=req.platform_id,
                policy_step=int(req.step),
                sim_step=int(req.sim_step),
                action_space=contract.action_space,
                normalized=contract.normalized,
                dof=contract.dof,
                actions=None,
                action_shape=[0, contract.dof],
                message=str(exc),
                runner_mode=h.mode,
                latency_ms=(perf_counter() - start) * 1000.0,
                rtc_supported=bool(h.rtc_supported),
            )
        return StrictActResponse(
            status="ok",
            robot_id=req.robot_id,
            platform_id=req.platform_id,
            policy_step=int(req.step),
            sim_step=int(req.sim_step),
            action_space=contract.action_space,
            normalized=contract.normalized,
            dof=contract.dof,
            actions=result.actions.tolist(),
            action_shape=list(result.actions.shape),
            action_timestamps=result.action_timestamps.tolist(),
            policy_target_timestamps=result.policy_target_timestamps.tolist(),
            controller_target_timestamps=result.controller_target_timestamps.tolist(),
            controller_steps=result.controller_steps.tolist(),
            chunk_id=result.chunk_id,
            buffer_remaining=result.buffer_remaining,
            source=result.source,
            effective_return_horizon=result.effective_return_horizon,
            recommended_return_horizon=result.recommended_return_horizon,
            latency_ms=result.latency_ms,
            latency_p95_ms=result.latency_p95_ms,
            latency_ema_ms=result.latency_ema_ms,
            stale_discarded=result.stale_discarded,
            underflow_count=result.underflow_count,
            hold_last_count=result.hold_last_count,
            prefetch_started=result.prefetch_started,
            inflight=result.inflight,
            prefetch_failures=result.prefetch_failures,
            rtc_supported=result.rtc_supported,
            rtc_used=result.rtc_used,
            chunk_start_timestamp=result.chunk_start_timestamp,
            chunk_end_timestamp=result.chunk_end_timestamp,
            runner_mode=h.mode,
        )

    @router.post("/reset_episode", response_model=ResetEpisodeResponse)
    def reset_episode() -> ResetEpisodeResponse:
        # Drain asynchronous inference before mutating shared runner/backend
        # episode state.  Running futures cannot be cancelled by Future.cancel.
        action_manager.reset()
        strict_action_manager.reset()
        if official_dp_action_manager is not None:
            official_dp_action_manager.reset()
        runner.reset_episode()
        return ResetEpisodeResponse(status="ok", message="episode state reset")

    return router


def _observation_from_request(req: InferRequest | ObserveRequest) -> Observation:
    image_rgb = decode_images_b64(req.images_b64)
    if req.images_compacted:
        if not req.image_shape or len(req.image_shape) != 4:
            raise ValueError("images_compacted=true requires image_shape=[V,H,W,3]")
        if req.camera_valid_mask is None:
            raise ValueError("images_compacted=true requires camera_valid_mask")
        camera_mask = as_float32_vector(req.camera_valid_mask).astype(bool)
        num_cameras = int(req.image_shape[0])
        if camera_mask.size != num_cameras:
            raise ValueError(
                f"camera_valid_mask length {camera_mask.size} != image slots {num_cameras}"
            )
        valid_count = int(camera_mask.sum())
        decoded_count = 0 if image_rgb is None else int(image_rgb.shape[0])
        if decoded_count != valid_count:
            raise ValueError(
                f"compacted JPEG count {decoded_count} != valid camera count {valid_count}"
            )
        if image_rgb is not None:
            expanded = np.zeros((num_cameras, *image_rgb.shape[1:]), dtype=np.uint8)
            expanded[camera_mask] = image_rgb
            image_rgb = expanded
    if image_rgb is None:
        image_rgb = decode_image_b64(req.image_b64)
    visual_features = decode_npy_b64(req.visual_features_b64)
    return Observation(
        robot_id=req.robot_id,
        platform_id=req.platform_id,
        step=int(req.step),
        proprio=as_float32_vector(req.proprio),
        image_rgb=image_rgb,
        visual_features=visual_features,
        vision_attention_mask=(
            None if req.vision_attention_mask is None else as_float32_vector(req.vision_attention_mask).astype(bool)
        ),
        camera_valid_mask=(
            None if req.camera_valid_mask is None else as_float32_vector(req.camera_valid_mask).astype(bool)
        ),
        timestamp=req.timestamp,
        metadata=dict(req.metadata),
    )
