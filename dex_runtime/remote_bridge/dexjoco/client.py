"""Windows DexJoCo 端调用 WSL runtime bridge 的 HTTP 客户端。"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
import requests

from dex_runtime.infra.io.feature_codec import encode_npy_to_b64
from dex_runtime.infra.io.image_codec import encode_image_to_b64


class DexJoCoBridgeClient:
    """面向 DexJoCo 闭环验证的小型 HTTP 客户端。"""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        timeout: float = 30.0,
        platform_id: str = "dexjoco_windows",
        benchmark_id: str = "dexjoco",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.platform_id = platform_id
        self.benchmark_id = benchmark_id
        self.session = requests.Session()
        self.session.trust_env = False

    def health(self) -> Any:
        response = self.session.get(f"{self.base_url}/health", timeout=self.timeout)
        response.raise_for_status()
        return _decode_response(response)

    def encode_demo(
        self,
        demo_id: str,
        demo_path: str,
        *,
        task_id: Optional[str] = None,
        episode_id: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        payload = {
            "demo_id": demo_id,
            "demo_path": demo_path,
            "platform_id": self.platform_id,
            "metadata": self._metadata(task_id=task_id, episode_id=episode_id, extra=metadata),
        }
        response = self.session.post(f"{self.base_url}/encode_demo", json=payload, timeout=self.timeout)
        response.raise_for_status()
        return _decode_response(response)

    def reset_episode(self) -> Any:
        response = self.session.post(f"{self.base_url}/reset_episode", timeout=self.timeout)
        response.raise_for_status()
        return _decode_response(response)

    def infer(
        self,
        *,
        robot_id: str,
        step: int,
        proprio_d324: np.ndarray | list[float],
        rgb: Optional[np.ndarray] = None,
        visual_features: Optional[np.ndarray] = None,
        vision_attention_mask: Optional[np.ndarray | list[bool]] = None,
        camera_valid_mask: Optional[np.ndarray | list[bool]] = None,
        task_id: Optional[str] = None,
        episode_id: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> np.ndarray:
        proprio = _validate_vector(proprio_d324, "proprio_d324", 324)
        payload: dict[str, Any] = {
            "robot_id": robot_id,
            "platform_id": self.platform_id,
            "step": int(step),
            "proprio": proprio.tolist(),
            "metadata": self._metadata(task_id=task_id, episode_id=episode_id, extra=metadata),
        }
        if rgb is not None:
            payload["image_b64"] = encode_image_to_b64(_validate_rgb(rgb))
            payload["image_shape"] = list(np.asarray(rgb).shape)
        if visual_features is not None:
            features = np.asarray(visual_features, dtype=np.float32)
            payload["visual_features_b64"] = encode_npy_to_b64(features)
            payload["visual_feature_shape"] = list(features.shape)
        if vision_attention_mask is not None:
            payload["vision_attention_mask"] = np.asarray(vision_attention_mask, dtype=bool).reshape(-1).tolist()
        if camera_valid_mask is not None:
            payload["camera_valid_mask"] = np.asarray(camera_valid_mask, dtype=bool).reshape(-1).tolist()

        response = self.session.post(f"{self.base_url}/infer", json=payload, timeout=self.timeout)
        response.raise_for_status()
        data = _decode_response(response)
        if isinstance(data, dict) and data.get("status") == "error":
            raise RuntimeError(str(data.get("message", "DexJoCo bridge infer failed")))
        action = _extract_action(data)
        expected_shape = data.get("action_shape") if isinstance(data, dict) else None
        if expected_shape is not None and action.shape != tuple(int(value) for value in expected_shape):
            raise ValueError(f"bridge action shape must be {tuple(expected_shape)}, got {action.shape}")
        if action.ndim != 2 or action.shape[0] < 1 or action.shape[1] != 324:
            raise ValueError(f"bridge action shape must be [positive_horizon, 324], got {action.shape}")
        return action

    def observe(
        self,
        *,
        robot_id: str,
        step: int,
        proprio_d324: np.ndarray | list[float],
        rgb: Optional[np.ndarray] = None,
        visual_features: Optional[np.ndarray] = None,
        vision_attention_mask: Optional[np.ndarray | list[bool]] = None,
        camera_valid_mask: Optional[np.ndarray | list[bool]] = None,
        task_id: Optional[str] = None,
        episode_id: Optional[str] = None,
        last_executed_step: Optional[int] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        payload = self._observation_payload(
            robot_id=robot_id,
            step=step,
            proprio_d324=proprio_d324,
            rgb=rgb,
            visual_features=visual_features,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
            task_id=task_id,
            episode_id=episode_id,
            metadata=metadata,
        )
        if last_executed_step is not None:
            payload["last_executed_step"] = int(last_executed_step)
        response = self.session.post(f"{self.base_url}/observe", json=payload, timeout=self.timeout)
        response.raise_for_status()
        data = _decode_response(response)
        if isinstance(data, dict) and data.get("status") == "error":
            raise RuntimeError(str(data.get("message", "DexJoCo bridge observe failed")))
        return dict(data)

    def act(
        self,
        *,
        robot_id: str,
        step: int,
        proprio_d324: np.ndarray | list[float],
        return_horizon: int = 4,
        rgb: Optional[np.ndarray] = None,
        visual_features: Optional[np.ndarray] = None,
        vision_attention_mask: Optional[np.ndarray | list[bool]] = None,
        camera_valid_mask: Optional[np.ndarray | list[bool]] = None,
        task_id: Optional[str] = None,
        episode_id: Optional[str] = None,
        last_executed_step: Optional[int] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        payload = self._observation_payload(
            robot_id=robot_id,
            step=step,
            proprio_d324=proprio_d324,
            rgb=rgb,
            visual_features=visual_features,
            vision_attention_mask=vision_attention_mask,
            camera_valid_mask=camera_valid_mask,
            task_id=task_id,
            episode_id=episode_id,
            metadata=metadata,
        )
        payload["return_horizon"] = int(return_horizon)
        if last_executed_step is not None:
            payload["last_executed_step"] = int(last_executed_step)
        response = self.session.post(f"{self.base_url}/act", json=payload, timeout=self.timeout)
        response.raise_for_status()
        data = _decode_response(response)
        if isinstance(data, dict) and data.get("status") == "error":
            raise RuntimeError(str(data.get("message", "DexJoCo bridge act failed")))
        if not isinstance(data, dict):
            raise ValueError("act 响应必须是 JSON object")
        actions = _extract_action(data)
        expected_shape = data.get("action_shape", [int(return_horizon), 324])
        expected = tuple(int(x) for x in expected_shape)
        if actions.shape != expected:
            raise ValueError(f"bridge act actions shape 应为 {expected}，实际为 {actions.shape}")
        out = dict(data)
        out["actions"] = actions
        return out

    def _metadata(
        self,
        *,
        task_id: Optional[str],
        episode_id: Optional[str],
        extra: Optional[Mapping[str, Any]],
    ) -> dict[str, Any]:
        out = {"benchmark_id": self.benchmark_id}
        if task_id is not None:
            out["task_id"] = task_id
        if episode_id is not None:
            out["episode_id"] = episode_id
        if extra:
            out.update(dict(extra))
        return out

    def _observation_payload(
        self,
        *,
        robot_id: str,
        step: int,
        proprio_d324: np.ndarray | list[float],
        rgb: Optional[np.ndarray],
        visual_features: Optional[np.ndarray],
        vision_attention_mask: Optional[np.ndarray | list[bool]],
        camera_valid_mask: Optional[np.ndarray | list[bool]],
        task_id: Optional[str],
        episode_id: Optional[str],
        metadata: Optional[Mapping[str, Any]],
    ) -> dict[str, Any]:
        proprio = _validate_vector(proprio_d324, "proprio_d324", 324)
        payload: dict[str, Any] = {
            "robot_id": robot_id,
            "platform_id": self.platform_id,
            "step": int(step),
            "proprio": proprio.tolist(),
            "metadata": self._metadata(task_id=task_id, episode_id=episode_id, extra=metadata),
        }
        if rgb is not None:
            payload["image_b64"] = encode_image_to_b64(_validate_rgb(rgb))
            payload["image_shape"] = list(np.asarray(rgb).shape)
        if visual_features is not None:
            features = np.asarray(visual_features, dtype=np.float32)
            payload["visual_features_b64"] = encode_npy_to_b64(features)
            payload["visual_feature_shape"] = list(features.shape)
        if vision_attention_mask is not None:
            payload["vision_attention_mask"] = np.asarray(vision_attention_mask, dtype=bool).reshape(-1).tolist()
        if camera_valid_mask is not None:
            payload["camera_valid_mask"] = np.asarray(camera_valid_mask, dtype=bool).reshape(-1).tolist()
        return payload


def _decode_response(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return response.text


def _validate_vector(value: np.ndarray | list[float], name: str, length: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (length,):
        raise ValueError(f"{name} shape 应为 [{length}]，实际为 {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 只能包含有限数值")
    return array


def _validate_rgb(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"rgb shape 应为 [H,W,3]，实际为 {array.shape}")
    if array.dtype != np.uint8:
        raise ValueError(f"rgb dtype 应为 uint8，实际为 {array.dtype}")
    return array


def _extract_action(data: Any) -> np.ndarray:
    if isinstance(data, dict):
        for key in ("action", "actions", "action_pred", "prediction", "result"):
            if key in data:
                return np.asarray(data[key], dtype=np.float32)
        raise ValueError("infer 响应缺少 action/actions 字段")
    return np.asarray(data, dtype=np.float32)
