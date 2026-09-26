from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from infer.policy import PolicyObservation, PolicyPrediction, PolicyStatus
from dex_runtime.infra.contracts.action_contract import ActionContract
from dex_runtime.infra.contracts.observation_contract import Observation
from dex_runtime.infra.io.feature_codec import decode_npy_b64, encode_npy_to_b64
from dex_runtime.infra.io.image_codec import decode_images_b64, encode_image_to_b64
from dex_runtime.infra.runners.base import InferenceResult, RunnerConfig, RunnerHealth
from dex_runtime.infra.runners.policy_runner import PolicyRunner
from dex_runtime.infra.server.action_chunk_manager import ActionChunkManager, ActionChunkManagerConfig
from dex_runtime.infra.server.routes import _observation_from_request
from dex_runtime.infra.server.schemas import InferRequest
from dex_runtime.remote_bridge.dexjoco.adapter import DexJoCoActionAdapter, DexJoCoActionAdapterConfig
from dex_runtime.remote_bridge.dexjoco.client import DexJoCoBridgeClient
from dex_runtime.windows_local.http_policy_client import (
    DexJoCoRequestSpec as WindowsRequestSpec,
    DexJoCoWSLClient,
    _parse_infer_response,
)


def test_feature_codec_roundtrip() -> None:
    array = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    encoded = encode_npy_to_b64(array)
    decoded = decode_npy_b64(encoded)
    assert decoded is not None
    assert decoded.shape == array.shape
    assert np.allclose(decoded, array)


def test_multicamera_jpeg_list_roundtrip() -> None:
    images = np.stack(
        [
            np.full((12, 10, 3), 32, dtype=np.uint8),
            np.full((12, 10, 3), 192, dtype=np.uint8),
        ],
        axis=0,
    )
    decoded = decode_images_b64(
        [encode_image_to_b64(image, quality=100) for image in images],
        size=None,
    )
    assert decoded is not None
    assert decoded.shape == images.shape
    assert np.max(np.abs(decoded.astype(np.int16) - images.astype(np.int16))) <= 1


def test_http_multicamera_payload_compacts_invalid_camera_slots() -> None:
    client = DexJoCoWSLClient(jpeg_quality=100)
    rgb = np.stack(
        [
            np.full((16, 16, 3), 20, dtype=np.uint8),
            np.zeros((16, 16, 3), dtype=np.uint8),
            np.full((16, 16, 3), 180, dtype=np.uint8),
        ],
        axis=0,
    )
    payload = client._infer_payload(
        spec=WindowsRequestSpec(task_id="pinch_tongs", step=2),
        proprio_d324=np.zeros(324, dtype=np.float32),
        rgb=rgb,
        visual_features=None,
        vision_attention_mask=None,
        camera_valid_mask=np.asarray([True, False, True]),
    )
    assert payload["images_compacted"] is True
    assert len(payload["images_b64"]) == 2

    observation = _observation_from_request(InferRequest.model_validate(payload))
    assert observation.image_rgb is not None
    assert observation.image_rgb.shape == (3, 224, 224, 3)
    assert np.all(observation.image_rgb[1] == 0)
    assert observation.camera_valid_mask.tolist() == [True, False, True]


def test_windows_http_client_accepts_backend_horizon_from_health(monkeypatch) -> None:
    client = DexJoCoWSLClient()
    monkeypatch.setattr(
        "dex_runtime.windows_local.http_policy_client._request_json",
        lambda *args, **kwargs: {
            "status": "ok",
            "action_space": "mano_d324",
            "horizon": 16,
            "dof": 324,
            "normalized": False,
        },
    )

    health = client.validate_health()

    assert health["horizon"] == 16
    assert client.action_horizon == 16
    with pytest.raises(ValueError, match="between 1 and 16"):
        client.act(
            spec=WindowsRequestSpec(task_id="pinch_tongs", step=0),
            proprio_d324=np.zeros(324, dtype=np.float32),
            return_horizon=17,
        )


def test_windows_http_infer_parser_accepts_dynamic_horizon() -> None:
    action = _parse_infer_response(
        {
            "status": "ok",
            "action_space": "mano_d324",
            "normalized": False,
            "action_shape": [16, 324],
            "action": np.zeros((16, 324), dtype=np.float32).tolist(),
        },
        expected_horizon=16,
    )

    assert action.shape == (16, 324)


def test_policy_runner_adapts_runtime_observations_and_results() -> None:
    contract = ActionContract(action_space="mano_d324", horizon=50, dof=324, normalized=False)
    backend = _FakePolicyBackend()
    runner = PolicyRunner(RunnerConfig(mode="fake", action_contract=contract, device="cpu"), backend)

    result = runner.infer(_obs(step=7, has_visual=True, proprio_value=2.0))

    assert result.action_contract == ActionContract(
        action_space="mano_d324", horizon=16, dof=324, normalized=False
    )
    assert runner.config.action_contract.horizon == 16
    assert runner.health().action_contract.horizon == 16
    assert result.action.shape == (16, 324)
    assert backend.last_observation is not None
    assert backend.last_observation.step == 7
    assert float(backend.last_observation.proprio[0]) == 2.0


def test_dexjoco_client_sends_metadata_and_features() -> None:
    client = DexJoCoBridgeClient("http://bridge.test", timeout=2.0)
    fake_session = _FakeSession()
    client.session = fake_session
    action = client.infer(
        robot_id="dexhand",
        step=3,
        proprio_d324=np.zeros(324, dtype=np.float32),
        visual_features=np.zeros((2, 4, 8), dtype=np.float32),
        vision_attention_mask=[True, True],
        task_id="bimanual_hanoi",
    )
    assert action.shape == (50, 324)
    assert fake_session.last_payload["metadata"]["benchmark_id"] == "dexjoco"
    assert fake_session.last_payload["metadata"]["task_id"] == "bimanual_hanoi"
    assert "visual_features_b64" in fake_session.last_payload
    assert fake_session.last_payload["visual_feature_shape"] == [2, 4, 8]


def test_dexjoco_client_accepts_dynamic_infer_horizon() -> None:
    client = DexJoCoBridgeClient("http://bridge.test", timeout=2.0)
    client.session = _FakeSession(action_horizon=16)

    action = client.infer(
        robot_id="dexhand",
        step=0,
        proprio_d324=np.zeros(324, dtype=np.float32),
    )

    assert action.shape == (16, 324)


def test_dexjoco_client_act_and_observe_payloads() -> None:
    client = DexJoCoBridgeClient("http://bridge.test", timeout=2.0)
    fake_session = _FakeSession()
    client.session = fake_session

    act_result = client.act(
        robot_id="dexhand",
        step=4,
        proprio_d324=np.zeros(324, dtype=np.float32),
        return_horizon=4,
        task_id="water_plant",
        last_executed_step=3,
    )
    assert act_result["actions"].shape == (4, 324)
    assert fake_session.last_payload["return_horizon"] == 4
    assert fake_session.last_payload["last_executed_step"] == 3
    assert fake_session.last_payload["metadata"]["task_id"] == "water_plant"

    observe_result = client.observe(
        robot_id="dexhand",
        step=5,
        proprio_d324=np.zeros(324, dtype=np.float32),
        last_executed_step=4,
    )
    assert observe_result["status"] == "ok"
    assert fake_session.last_payload["last_executed_step"] == 4


def test_dexjoco_adapter_d324_passthrough_and_raw22_requires_mapper() -> None:
    action = np.zeros(324, dtype=np.float32)
    action[162 + 96 : 162 + 99] = [1.0, 2.0, 3.0]

    adapter = DexJoCoActionAdapter(DexJoCoActionAdapterConfig(action_format="d324"))
    target = adapter.adapt(action)
    assert target.action.shape == (324,)
    assert target.action_format == "d324"
    assert "right" in target.hands

    raw_adapter = DexJoCoActionAdapter(DexJoCoActionAdapterConfig(action_format="raw22", hand_mode="right"))
    try:
        raw_adapter.adapt(action)
    except ValueError as exc:
        assert "hand_joint_mapper" in str(exc)
    else:
        raise AssertionError("raw22 without mapper should fail")


def test_dexjoco_adapter_raw44_uses_right_then_left_layout() -> None:
    action = np.zeros(324, dtype=np.float32)
    action[96:99] = [1.1, 1.2, 1.3]
    action[162 + 96 : 162 + 99] = [0.1, 0.2, 0.3]

    def mapper(side: str, _d162: np.ndarray) -> np.ndarray:
        value = 2.0 if side == "right" else 1.0
        return np.full(16, value, dtype=np.float32)

    adapter = DexJoCoActionAdapter(
        DexJoCoActionAdapterConfig(action_format="raw44", hand_mode="both"),
        hand_joint_mapper=mapper,
    )

    target = adapter.adapt(action)

    assert target.action.shape == (44,)
    np.testing.assert_allclose(target.action[0:3], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(target.action[6:22], np.full(16, 2.0, dtype=np.float32))
    np.testing.assert_allclose(target.action[22:25], [1.1, 1.2, 1.3])
    np.testing.assert_allclose(target.action[28:44], np.full(16, 1.0, dtype=np.float32))


def test_action_chunk_manager_reuses_buffer_without_reinfer() -> None:
    runner = _FakeRunner()
    manager = ActionChunkManager(
        runner,
        ActionChunkManagerConfig(usable_chunk_steps=12, prefetch_trigger_steps=0, blend_steps=0),
    )

    first = manager.act(_obs(step=0), return_horizon=4, last_executed_step=-1)
    assert first.source == "sync_infer"
    assert first.actions.shape == (4, 324)
    assert np.allclose(first.actions[:, 0], [100.0, 101.0, 102.0, 103.0])
    assert first.buffer_remaining == 8
    assert runner.infer_calls == 1

    second = manager.act(_obs(step=4), return_horizon=4, last_executed_step=3)
    assert second.source == "buffer"
    assert np.allclose(second.actions[:, 0], [104.0, 105.0, 106.0, 107.0])
    assert runner.infer_calls == 1


def test_action_chunk_manager_observe_without_current_visual_skips_prefetch() -> None:
    runner = _FakeRunner(require_visual=True)
    manager = ActionChunkManager(
        runner,
        ActionChunkManagerConfig(usable_chunk_steps=12, prefetch_trigger_steps=8, blend_steps=0),
    )
    result = manager.observe(_obs(step=0), last_executed_step=-1)
    assert result.prefetch_started is False
    assert result.inflight is False
    assert "prefetch skipped" in result.message
    assert runner.infer_calls == 0


def test_action_chunk_manager_observe_with_current_visual_starts_async_prefetch() -> None:
    runner = _FakeRunner(require_visual=True)
    manager = ActionChunkManager(
        runner,
        ActionChunkManagerConfig(
            async_prefetch_enabled=True,
            usable_chunk_steps=12,
            prefetch_trigger_steps=8,
            blend_steps=2,
        ),
    )
    try:
        result = manager.observe(
            _obs(step=0, has_visual=True, proprio_value=1.0),
            last_executed_step=-1,
        )
        assert result.prefetch_started is True
        assert result.inflight is True
    finally:
        manager.shutdown()


def test_action_chunk_manager_does_not_reuse_stale_visual_for_current_step() -> None:
    runner = _FakeRunner(require_visual=True)
    manager = ActionChunkManager(
        runner,
        ActionChunkManagerConfig(usable_chunk_steps=12, prefetch_trigger_steps=4, blend_steps=0),
    )

    first = manager.act(_obs(step=0, has_visual=True, proprio_value=1.0), return_horizon=4, last_executed_step=-1)
    assert first.source == "sync_infer"
    assert runner.infer_calls == 1

    result = manager.observe(_obs(step=8, has_visual=False, proprio_value=4.0), last_executed_step=7)
    assert result.prefetch_started is False
    assert result.inflight is False

    with pytest.raises(RuntimeError, match="visual input required"):
        manager.act(
            _obs(step=8, has_visual=False, proprio_value=4.0),
            return_horizon=8,
            last_executed_step=7,
        )
    assert runner.seen_visual_flags[-1] is False


def test_action_chunk_manager_passes_consecutive_history_snapshot() -> None:
    runner = _FakeRunner(require_visual=True)
    manager = ActionChunkManager(
        runner,
        ActionChunkManagerConfig(
            async_prefetch_enabled=False,
            observation_history_steps=2,
            usable_chunk_steps=12,
            prefetch_trigger_steps=8,
        ),
    )
    manager.observe(_obs(step=4, has_visual=True, proprio_value=4.0), last_executed_step=3)
    manager.act(
        _obs(step=5, has_visual=True, proprio_value=5.0),
        return_horizon=4,
        last_executed_step=4,
    )
    assert runner.seen_history_steps[-1].tolist() == [4, 5]
    assert runner.seen_history_validity[-1].tolist() == [True, True]
    np.testing.assert_allclose(runner.seen_proprio_histories[-1][:, 0], [4.0, 5.0])


def test_action_chunk_manager_uses_policy_required_history_by_default() -> None:
    runner = _FakeRunner(require_visual=True)
    runner.required_observation_history_steps = 31
    manager = ActionChunkManager(runner)
    try:
        assert manager.config.observation_history_steps == 31
    finally:
        manager.shutdown()


@pytest.mark.skip(reason="当前环境的 FastAPI TestClient 会阻塞后台 executor 退出；核心逻辑由 manager 单测覆盖")
def test_act_route_returns_short_action_chunk() -> None:
    fastapi_module = pytest.importorskip("fastapi")
    testclient_module = pytest.importorskip("fastapi.testclient")
    from dex_runtime.infra.server.routes import create_router

    FastAPI = fastapi_module.FastAPI
    TestClient = testclient_module.TestClient

    runner = _FakeRunner()
    app = FastAPI()
    app.include_router(create_router(runner))
    client = TestClient(app)
    try:
        response = client.post(
            "/act",
            json={
                "robot_id": "dexhand",
                "step": 0,
                "proprio": [0.0] * 324,
                "return_horizon": 4,
                "last_executed_step": -1,
            },
        )
    finally:
        for handler in app.router.on_shutdown:
            handler()
        client.close()
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["action_shape"] == [4, 324]
    assert data["source"] == "sync_infer"
    assert data["buffer_remaining"] == 8


class _FakeResponse:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        return

    def json(self) -> dict[str, Any]:
        return self._data


class _FakeSession:
    def __init__(self, *, action_horizon: int = 50) -> None:
        self.last_payload: dict[str, Any] = {}
        self.trust_env = False
        self.action_horizon = int(action_horizon)

    def post(self, url: str, *, json: dict[str, Any], timeout: float) -> _FakeResponse:
        self.last_payload = json
        if url.endswith("/act"):
            return _FakeResponse(
                {
                    "status": "ok",
                    "actions": np.zeros((4, 324), dtype=np.float32).tolist(),
                    "action_shape": [4, 324],
                    "source": "sync_infer",
                }
            )
        if url.endswith("/observe"):
            return _FakeResponse({"status": "ok", "buffer_remaining": 0})
        return _FakeResponse(
            {
                "action": np.zeros((self.action_horizon, 324), dtype=np.float32).tolist(),
                "action_shape": [self.action_horizon, 324],
            }
        )

    def get(self, url: str, *, timeout: float) -> _FakeResponse:
        return _FakeResponse({"status": "ok"})


class _FakeRunner:
    def __init__(self, *, require_visual: bool = False) -> None:
        self.contract = ActionContract(action_space="mano_d324", horizon=50, dof=324, normalized=False)
        self.infer_calls = 0
        self.require_visual = bool(require_visual)
        self.seen_visual_flags: list[bool] = []
        self.seen_proprio_values: list[float] = []
        self.seen_history_steps: list[np.ndarray] = []
        self.seen_history_validity: list[np.ndarray] = []
        self.seen_proprio_histories: list[np.ndarray] = []

    def health(self) -> RunnerHealth:
        return RunnerHealth(
            mode="fake",
            device="cpu",
            demo_encoded=True,
            demo_id="fake_demo",
            action_contract=self.contract,
        )

    def encode_demo(self, *, demo_id: str, demo_path: str | None, metadata: dict[str, Any]) -> str:
        return "ok"

    def infer(self, observation: Observation) -> InferenceResult:
        has_visual = observation.image_rgb is not None or observation.visual_features is not None
        self.seen_visual_flags.append(has_visual)
        self.seen_proprio_values.append(float(np.asarray(observation.proprio, dtype=np.float32).reshape(-1)[0]))
        if observation.history_steps is not None:
            self.seen_history_steps.append(np.asarray(observation.history_steps).copy())
            self.seen_history_validity.append(np.asarray(observation.history_valid_mask).copy())
            self.seen_proprio_histories.append(np.asarray(observation.proprio_history).copy())
        if self.require_visual and not has_visual:
            raise RuntimeError("visual input required")
        self.infer_calls += 1
        action = np.zeros((self.contract.horizon, self.contract.dof), dtype=np.float32)
        base = float(self.infer_calls * 100 + int(observation.step))
        action[:, :] = base + np.arange(self.contract.horizon, dtype=np.float32)[:, None]
        return InferenceResult(action=action, action_contract=self.contract)

    def reset_episode(self) -> None:
        return


class _FakePolicyBackend:
    def __init__(self) -> None:
        self.last_observation: PolicyObservation | None = None

    def health(self) -> PolicyStatus:
        return PolicyStatus(
            mode="fake",
            device="cpu",
            demo_encoded=True,
            demo_id="demo",
            action_horizon=16,
            action_dim=324,
        )

    def encode_demo(self, *, demo_id: str, demo_path: str | None, metadata: dict[str, Any]) -> str:
        return "ok"

    def predict(self, observation: PolicyObservation) -> PolicyPrediction:
        self.last_observation = observation
        return PolicyPrediction(action=np.zeros((16, 324), dtype=np.float32))

    def reset_episode(self) -> None:
        return


def _obs(step: int, *, has_visual: bool = False, proprio_value: float = 0.0) -> Observation:
    return Observation(
        robot_id="dexhand",
        platform_id="test",
        step=step,
        proprio=np.full(324, float(proprio_value), dtype=np.float32),
        visual_features=(
            np.ones((2, 4, 8), dtype=np.float32) if has_visual else None
        ),
        metadata={"task_id": "water_plant"},
    )
