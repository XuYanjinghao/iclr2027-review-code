"""HTTP client for the DexJoCo Windows <-> WSL runtime bridge protocol."""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any, Mapping
from urllib import request
from urllib.error import HTTPError, URLError

import numpy as np

from .image_codec import encode_rgb_to_jpeg_b64


ACTION_SPACE = "mano_d324"
ACTION_HORIZON = 50
ACTION_DOF = 324
PLATFORM_ID = "dexjoco_windows"
BENCHMARK_ID = "dexjoco"
DEFAULT_JPEG_QUALITY = 80


@dataclass(frozen=True)
class DexJoCoRequestSpec:
    """Metadata for one DexJoCo bridge inference request."""

    task_id: str
    step: int
    robot_id: str = "dexhand"
    episode_id: str | None = None
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ActResult:
    """Short D324 action sequence returned by the WSL-managed action buffer."""

    actions: np.ndarray
    chunk_id: int
    buffer_remaining: int
    source: str
    recommended_return_horizon: int
    message: str = ""
    latency_ms: float | None = None
    runner_mode: str = "unknown"


@dataclass(frozen=True)
class ObserveResult:
    """Status returned after sending a post-step observation to WSL."""

    buffer_remaining: int
    prefetch_started: bool
    inflight: bool
    chunk_id: int
    recommended_return_horizon: int
    message: str = ""
    runner_mode: str = "unknown"


@dataclass(frozen=True)
class StrictActResult:
    actions: np.ndarray
    action_timestamps: np.ndarray
    controller_steps: np.ndarray
    chunk_id: int
    buffer_remaining: int
    source: str
    effective_return_horizon: int
    recommended_return_horizon: int
    latency_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_ema_ms: float | None = None
    stale_discarded: int = 0
    underflow_count: int = 0
    hold_last_count: int = 0
    prefetch_started: bool = False
    inflight: bool = False
    prefetch_failures: int = 0
    rtc_supported: bool = False
    rtc_used: bool = False
    policy_target_timestamps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    controller_target_timestamps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    message: str = ""


class DexJoCoWSLClient:
    """Call the WSL-side runtime bridge using the DexJoCo D324 protocol."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 30.0,
        platform_id: str = PLATFORM_ID,
        benchmark_id: str = BENCHMARK_ID,
        infer_path: str = "/infer",
        act_path: str = "/act",
        observe_path: str = "/observe",
        strict_act_path: str = "/act_strict",
        strict_observe_path: str = "/observe_strict",
        health_path: str = "/health",
        reset_path: str = "/reset_episode",
        encode_demo_path: str = "/encode_demo",
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.platform_id = platform_id
        self.benchmark_id = benchmark_id
        self.jpeg_quality = _validate_jpeg_quality(jpeg_quality)
        self.infer_path = _normalize_path(infer_path)
        self.act_path = _normalize_path(act_path)
        self.observe_path = _normalize_path(observe_path)
        self.strict_act_path = _normalize_path(strict_act_path)
        self.strict_observe_path = _normalize_path(strict_observe_path)
        self.health_path = _normalize_path(health_path)
        self.reset_path = _normalize_path(reset_path)
        self.encode_demo_path = _normalize_path(encode_demo_path)
        self.action_horizon = ACTION_HORIZON
        self._health_validated = False

    def health(self) -> Any:
        return _request_json("GET", f"{self.base_url}{self.health_path}", timeout=self.timeout)

    def validate_health(self) -> dict[str, Any]:
        health = self.health()
        if not isinstance(health, dict):
            raise ValueError(f"health response must be a JSON object, got {type(health).__name__}")
        expected = {
            "status": "ok",
            "action_space": ACTION_SPACE,
            "dof": ACTION_DOF,
            "normalized": False,
        }
        for key, value in expected.items():
            if health.get(key) != value:
                raise ValueError(f"health[{key!r}] must be {value!r}, got {health.get(key)!r}")
        horizon = int(health.get("horizon", 0))
        if horizon < 1:
            raise ValueError(f"health['horizon'] must be positive, got {health.get('horizon')!r}")
        self.action_horizon = horizon
        self._health_validated = True
        return health

    def reset_episode(self) -> Any:
        return _request_json("POST", f"{self.base_url}{self.reset_path}", timeout=self.timeout)

    def encode_demo(
        self,
        demo_id: str,
        demo_path: str,
        *,
        task_id: str,
        episode_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Any:
        payload = {
            "demo_id": demo_id,
            "demo_path": demo_path,
            "platform_id": self.platform_id,
            "metadata": self._metadata(task_id=task_id, episode_id=episode_id, extra=metadata),
        }
        data = _request_json("POST", f"{self.base_url}{self.encode_demo_path}", payload=payload, timeout=self.timeout)
        if isinstance(data, dict):
            if data.get("status") == "error":
                raise RuntimeError(str(data.get("message", "encode_demo failed")))
            if data.get("status") == "ok" and data.get("z_intent_ready") is False:
                raise RuntimeError(f"encode_demo did not prepare z intent: {data}")
        return data

    def infer(
        self,
        *,
        spec: DexJoCoRequestSpec,
        proprio_d324: np.ndarray | list[float],
        rgb: np.ndarray | None = None,
        visual_features: np.ndarray | None = None,
        vision_attention_mask: np.ndarray | list[bool] | None = None,
        camera_valid_mask: np.ndarray | list[bool] | None = None,
    ) -> np.ndarray:
        payload = self._infer_payload(
            spec=spec,
            proprio_d324=proprio_d324,
            rgb=rgb,
            visual_features=visual_features,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
        )
        data = _request_json("POST", f"{self.base_url}{self.infer_path}", payload=payload, timeout=self.timeout)
        action = _parse_infer_response(
            data,
            expected_horizon=self.action_horizon if self._health_validated else None,
        )
        self.action_horizon = int(action.shape[0])
        self._health_validated = True
        return action

    def act(
        self,
        *,
        spec: DexJoCoRequestSpec,
        proprio_d324: np.ndarray | list[float],
        rgb: np.ndarray | None = None,
        visual_features: np.ndarray | None = None,
        vision_attention_mask: np.ndarray | list[bool] | None = None,
        camera_valid_mask: np.ndarray | list[bool] | None = None,
        return_horizon: int = 4,
        last_executed_step: int | None = None,
    ) -> ActResult:
        requested_horizon = _validate_return_horizon(return_horizon, max_horizon=self.action_horizon)
        payload = self._infer_payload(
            spec=spec,
            proprio_d324=proprio_d324,
            rgb=rgb,
            visual_features=visual_features,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
        )
        payload["return_horizon"] = requested_horizon
        if last_executed_step is not None:
            payload["last_executed_step"] = int(last_executed_step)
        data = _request_json("POST", f"{self.base_url}{self.act_path}", payload=payload, timeout=self.timeout)
        return _parse_act_response(data, expected_horizon=requested_horizon)

    def observe(
        self,
        *,
        spec: DexJoCoRequestSpec,
        proprio_d324: np.ndarray | list[float],
        rgb: np.ndarray | None = None,
        visual_features: np.ndarray | None = None,
        vision_attention_mask: np.ndarray | list[bool] | None = None,
        camera_valid_mask: np.ndarray | list[bool] | None = None,
        last_executed_step: int | None = None,
    ) -> ObserveResult:
        payload = self._infer_payload(
            spec=spec,
            proprio_d324=proprio_d324,
            rgb=rgb,
            visual_features=visual_features,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
        )
        if last_executed_step is not None:
            payload["last_executed_step"] = int(last_executed_step)
        data = _request_json("POST", f"{self.base_url}{self.observe_path}", payload=payload, timeout=self.timeout)
        return _parse_observe_response(data)

    def act_strict(
        self,
        *,
        spec: DexJoCoRequestSpec,
        sim_step: int,
        execution_mode: str,
        proprio_d324: np.ndarray | list[float],
        rgb: np.ndarray | None = None,
        visual_features: np.ndarray | None = None,
        vision_attention_mask: np.ndarray | list[bool] | None = None,
        camera_valid_mask: np.ndarray | list[bool] | None = None,
        return_horizon: int = 0,
        last_executed_sim_step: int | None = None,
        last_executed_policy_step: int | None = None,
    ) -> StrictActResult:
        payload = self._infer_payload(
            spec=spec, proprio_d324=proprio_d324, rgb=rgb,
            visual_features=visual_features,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
        )
        payload.update({"sim_step": int(sim_step), "execution_mode": execution_mode,
                        "return_horizon": int(return_horizon)})
        if last_executed_sim_step is not None:
            payload["last_executed_sim_step"] = int(last_executed_sim_step)
        if last_executed_policy_step is not None:
            payload["last_executed_policy_step"] = int(last_executed_policy_step)
        data = _request_json("POST", f"{self.base_url}{self.strict_act_path}", payload=payload, timeout=self.timeout)
        if data.get("status") == "error":
            raise RuntimeError(str(data.get("message", "strict act failed")))
        actions = np.asarray(data.get("actions"), dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != ACTION_DOF:
            raise ValueError(f"strict actions must be [H,{ACTION_DOF}], got {actions.shape}")
        return StrictActResult(
            actions=actions,
            action_timestamps=np.asarray(data.get("action_timestamps", []), dtype=np.float64),
            policy_target_timestamps=np.asarray(data.get("policy_target_timestamps", []), dtype=np.float64),
            controller_target_timestamps=np.asarray(data.get("controller_target_timestamps", []), dtype=np.float64),
            controller_steps=np.asarray(data.get("controller_steps", []), dtype=np.int64),
            chunk_id=int(data.get("chunk_id", 0)), buffer_remaining=int(data.get("buffer_remaining", 0)),
            source=str(data.get("source", "unknown")),
            effective_return_horizon=int(data.get("effective_return_horizon", actions.shape[0])),
            recommended_return_horizon=int(data.get("recommended_return_horizon", actions.shape[0])),
            latency_ms=data.get("latency_ms"), latency_p95_ms=data.get("latency_p95_ms"),
            latency_ema_ms=data.get("latency_ema_ms"),
            stale_discarded=int(data.get("stale_discarded", 0)),
            underflow_count=int(data.get("underflow_count", 0)),
            hold_last_count=int(data.get("hold_last_count", 0)),
            prefetch_started=bool(data.get("prefetch_started", False)),
            inflight=bool(data.get("inflight", False)),
            prefetch_failures=int(data.get("prefetch_failures", 0)),
            rtc_supported=bool(data.get("rtc_supported", False)), rtc_used=bool(data.get("rtc_used", False)),
            message=str(data.get("message", "")),
        )

    def observe_strict(self, *, spec: DexJoCoRequestSpec, sim_step: int, execution_mode: str,
                       proprio_d324, rgb=None, visual_features=None, vision_attention_mask=None,
                       camera_valid_mask=None, last_executed_sim_step=None,
                       last_executed_policy_step=None) -> dict[str, Any]:
        payload = self._infer_payload(
            spec=spec, proprio_d324=proprio_d324, rgb=rgb,
            visual_features=visual_features,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
        )
        payload.update({"sim_step": int(sim_step), "execution_mode": execution_mode})
        if last_executed_sim_step is not None:
            payload["last_executed_sim_step"] = int(last_executed_sim_step)
        if last_executed_policy_step is not None:
            payload["last_executed_policy_step"] = int(last_executed_policy_step)
        data = _request_json("POST", f"{self.base_url}{self.strict_observe_path}", payload=payload, timeout=self.timeout)
        if data.get("status") == "error":
            raise RuntimeError(str(data.get("message", "strict observe failed")))
        return data

    def _infer_payload(
        self,
        *,
        spec: DexJoCoRequestSpec,
        proprio_d324: np.ndarray | list[float],
        rgb: np.ndarray | None,
        visual_features: np.ndarray | None,
        vision_attention_mask: np.ndarray | list[bool] | None,
        camera_valid_mask: np.ndarray | list[bool] | None,
    ) -> dict[str, Any]:
        proprio = _validate_vector(proprio_d324, "proprio_d324", ACTION_DOF)
        payload: dict[str, Any] = {
            "robot_id": spec.robot_id,
            "platform_id": self.platform_id,
            "step": int(spec.step),
            "proprio": proprio.tolist(),
            "timestamp": float((spec.metadata or {}).get("controller_timestamp", time.time())),
            "metadata": self._metadata(task_id=spec.task_id, episode_id=spec.episode_id, extra=spec.metadata),
        }
        if rgb is not None:
            rgb_array = _validate_rgb(rgb)
            if rgb_array.ndim == 4:
                compact_mask = None
                if camera_valid_mask is not None:
                    compact_mask = np.asarray(camera_valid_mask, dtype=bool).reshape(-1)
                    if compact_mask.size != rgb_array.shape[0]:
                        raise ValueError(
                            "camera_valid_mask length must match multi-camera RGB slots: "
                            f"{compact_mask.size} != {rgb_array.shape[0]}"
                        )
                if compact_mask is not None and not bool(compact_mask.all()):
                    payload["images_b64"] = [
                        encode_rgb_to_jpeg_b64(frame, quality=self.jpeg_quality)
                        for frame in rgb_array[compact_mask]
                    ]
                    payload["images_compacted"] = True
                else:
                    payload["images_b64"] = [
                        encode_rgb_to_jpeg_b64(frame, quality=self.jpeg_quality)
                        for frame in rgb_array
                    ]
            else:
                payload["image_b64"] = encode_rgb_to_jpeg_b64(rgb_array, quality=self.jpeg_quality)
            payload["image_shape"] = list(rgb_array.shape)
        if visual_features is not None:
            features = np.asarray(visual_features, dtype=np.float32)
            payload["visual_features_b64"] = _encode_npy_to_b64(features)
            payload["visual_feature_shape"] = list(features.shape)
        if vision_attention_mask is not None:
            payload["vision_attention_mask"] = np.asarray(vision_attention_mask, dtype=bool).reshape(-1).tolist()
        if camera_valid_mask is not None:
            payload["camera_valid_mask"] = np.asarray(camera_valid_mask, dtype=bool).reshape(-1).tolist()
        return payload

    def _metadata(
        self,
        *,
        task_id: str,
        episode_id: str | None,
        extra: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {"benchmark_id": self.benchmark_id, "task_id": task_id}
        if episode_id is not None:
            metadata["episode_id"] = episode_id
        if extra:
            metadata.update(dict(extra))
        return metadata


def _parse_infer_response(data: Any, *, expected_horizon: int | None = None) -> np.ndarray:
    if isinstance(data, dict):
        if data.get("status") == "error":
            raise RuntimeError(str(data.get("message", "DexJoCo bridge infer failed")))
        if data.get("status") not in (None, "ok"):
            raise RuntimeError(f"unexpected infer status: {data.get('status')!r}")
        if data.get("action_space", ACTION_SPACE) != ACTION_SPACE:
            raise ValueError(f"infer action_space must be {ACTION_SPACE!r}, got {data.get('action_space')!r}")
        if data.get("normalized", False) is not False:
            raise ValueError("infer response must be normalized=false")
        if "action_shape" in data:
            declared_shape = tuple(int(value) for value in data["action_shape"])
            if len(declared_shape) != 2 or declared_shape[0] < 1 or declared_shape[1] != ACTION_DOF:
                raise ValueError(
                    f"infer action_shape must be [positive_horizon, {ACTION_DOF}], got {data['action_shape']}"
                )
            if expected_horizon is not None and declared_shape[0] != expected_horizon:
                raise ValueError(
                    f"infer action_shape horizon must match backend health {expected_horizon}, "
                    f"got {data['action_shape']}"
                )
        action = _extract_action_array(data)
    else:
        action = np.asarray(data, dtype=np.float32)

    if action.ndim != 2 or action.shape[0] < 1 or action.shape[1] != ACTION_DOF:
        raise ValueError(f"infer action must have shape [positive_horizon, {ACTION_DOF}], got {action.shape}")
    if expected_horizon is not None and action.shape[0] != expected_horizon:
        raise ValueError(
            f"infer action horizon must match backend health {expected_horizon}, got {action.shape}"
        )
    if not np.all(np.isfinite(action)):
        raise ValueError("infer action contains NaN or Inf")
    return action.astype(np.float32, copy=False)


def _parse_act_response(data: Any, *, expected_horizon: int) -> ActResult:
    if not isinstance(data, dict):
        raise ValueError(f"act response must be a JSON object, got {type(data).__name__}")
    if data.get("status") == "error":
        raise RuntimeError(str(data.get("message", "DexJoCo bridge act failed")))
    if data.get("status") not in (None, "ok"):
        raise RuntimeError(f"unexpected act status: {data.get('status')!r}")
    if data.get("action_space", ACTION_SPACE) != ACTION_SPACE:
        raise ValueError(f"act action_space must be {ACTION_SPACE!r}, got {data.get('action_space')!r}")
    if data.get("normalized", False) is not False:
        raise ValueError("act response must be normalized=false")
    if "dof" in data and int(data["dof"]) != ACTION_DOF:
        raise ValueError(f"act dof must be {ACTION_DOF}, got {data['dof']}")

    actions = np.asarray(data.get("actions"), dtype=np.float32)
    expected_shape = [expected_horizon, ACTION_DOF]
    if "action_shape" in data and list(data["action_shape"]) != expected_shape:
        raise ValueError(f"act action_shape must be {expected_shape}, got {data['action_shape']}")
    if actions.shape != (expected_horizon, ACTION_DOF):
        raise ValueError(f"act actions must have shape {expected_shape}, got {actions.shape}")
    if not np.all(np.isfinite(actions)):
        raise ValueError("act actions contain NaN or Inf")

    return ActResult(
        actions=actions.astype(np.float32, copy=False),
        chunk_id=int(data.get("chunk_id", 0)),
        buffer_remaining=int(data.get("buffer_remaining", 0)),
        source=str(data.get("source", "unknown")),
        recommended_return_horizon=int(data.get("recommended_return_horizon", expected_horizon)),
        message=str(data.get("message", "")),
        latency_ms=None if data.get("latency_ms") is None else float(data["latency_ms"]),
        runner_mode=str(data.get("runner_mode", "unknown")),
    )


def _parse_observe_response(data: Any) -> ObserveResult:
    if not isinstance(data, dict):
        raise ValueError(f"observe response must be a JSON object, got {type(data).__name__}")
    if data.get("status") == "error":
        raise RuntimeError(str(data.get("message", "DexJoCo bridge observe failed")))
    if data.get("status") not in (None, "ok"):
        raise RuntimeError(f"unexpected observe status: {data.get('status')!r}")
    return ObserveResult(
        buffer_remaining=int(data.get("buffer_remaining", 0)),
        prefetch_started=bool(data.get("prefetch_started", False)),
        inflight=bool(data.get("inflight", False)),
        chunk_id=int(data.get("chunk_id", 0)),
        recommended_return_horizon=int(data.get("recommended_return_horizon", 4)),
        message=str(data.get("message", "")),
        runner_mode=str(data.get("runner_mode", "unknown")),
    )


def _request_json(method: str, url: str, payload: Mapping[str, Any] | None = None, timeout: float = 30.0) -> Any:
    body = None
    headers = {"accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers["content-type"] = "application/json"

    req = request.Request(url, data=body, headers=headers, method=method)
    try:
        with request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {url} failed with HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"{method} {url} failed: {exc.reason}") from exc

    text = raw.decode("utf-8", errors="replace")
    try:
        return json.loads(text)
    except ValueError:
        return text


def _extract_action_array(data: Mapping[str, Any]) -> np.ndarray:
    for key in ("action", "actions", "action_pred", "prediction", "result"):
        if key in data:
            return np.asarray(data[key], dtype=np.float32)
    raise ValueError("infer response dict must contain one of: action, actions, action_pred, prediction, result")


def _validate_vector(value: np.ndarray | list[float], name: str, length: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape [{length}], got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _validate_return_horizon(value: int, *, max_horizon: int = ACTION_HORIZON) -> int:
    horizon = int(value)
    if horizon < 1 or horizon > int(max_horizon):
        raise ValueError(f"return_horizon must be between 1 and {int(max_horizon)}, got {value}")
    return horizon


def _validate_jpeg_quality(value: int) -> int:
    quality = int(value)
    if quality < 1 or quality > 100:
        raise ValueError(f"jpeg_quality must be between 1 and 100, got {value}")
    return quality


def _validate_rgb(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim not in {3, 4} or array.shape[-1] != 3:
        raise ValueError(f"rgb must have shape [H,W,3] or [V,H,W,3], got {array.shape}")
    if array.dtype != np.uint8:
        raise ValueError(f"rgb must have dtype uint8, got {array.dtype}")
    return np.ascontiguousarray(array)


def _encode_npy_to_b64(array: np.ndarray) -> str:
    with io.BytesIO() as buffer:
        np.save(buffer, np.asarray(array, dtype=np.float32), allow_pickle=False)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _normalize_path(path: str) -> str:
    path = path.strip()
    if not path:
        raise ValueError("path must not be empty")
    return path if path.startswith("/") else f"/{path}"
