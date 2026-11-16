from __future__ import annotations

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from dex_runtime.windows_local.official_chunk_executor import OfficialChunkExecutor
from dexjoco_openpi_client.eval_dexjoco_openpi import ActionChunk


def test_official_threshold_is_remaining_below_24_even_for_h50():
    executor = OfficialChunkExecutor(lambda: np.zeros((50, 22)), lambda row: row, dual_arm=False)
    try:
        executor.actions.extend(ActionChunk(np.zeros(22), i) for i in range(50))
        for _ in range(26):
            assert not executor.needs_observation
            executor.actions.popleft()
        assert len(executor.actions) == 24
        assert not executor.needs_observation
        executor.actions.popleft()
        assert executor.needs_observation
    finally:
        executor.close()


@pytest.mark.parametrize('dual_arm', [False, True])
def test_late_prefix_and_overlap_weights_match_official(dual_arm):
    dof = 44 if dual_arm else 22
    chunk = np.zeros((8, dof), dtype=np.float32)
    chunk[:, 0] = 10
    executor = OfficialChunkExecutor(lambda: chunk, lambda row: row, dual_arm=dual_arm)
    try:
        executor.actions.extend(ActionChunk(np.zeros(dof), i) for i in range(2, 6))
        executor.request(0)
        executor._pending.result(timeout=5)
        executor.receive(2)
        # Two expired prefix actions; four overlapping actions; two new tail actions.
        assert [item.timestamp for item in executor.actions] == list(range(2, 8))
        np.testing.assert_allclose([item.action[0] for item in executor.actions], [2, 4, 6, 8, 10, 10])
        assert executor.expired_actions == 2
    finally:
        executor.close()


def test_one_action_overlap_uses_midpoint():
    executor = OfficialChunkExecutor(lambda: np.full((2, 22), 10.), lambda row: row, dual_arm=False)
    try:
        executor.actions.append(ActionChunk(np.zeros(22), 0))
        executor.request(0)
        executor._pending.result(timeout=5)
        executor.receive(0)
        assert executor.actions[0].action[0] == 5
    finally:
        executor.close()


def test_pending_inference_does_not_block_or_duplicate_request():
    release = Event()
    def infer():
        assert release.wait(5)
        return np.zeros((30, 22))
    executor = OfficialChunkExecutor(infer, lambda row: row, dual_arm=False)
    try:
        executor.request(0)
        executor.receive(1)
        assert not executor.actions
        assert not executor.needs_observation
        with pytest.raises(RuntimeError):
            executor.request(1)
        release.set()
        executor._pending.result(timeout=5)
        executor.receive(31)
        assert not executor.actions  # Entire chunk expired during inference.
        assert executor.needs_observation
    finally:
        release.set()
        executor.close()


def test_inference_failure_surfaces():
    def fail():
        raise ValueError('broken policy')
    executor = OfficialChunkExecutor(fail, lambda row: row, dual_arm=False)
    try:
        executor.request(0)
        with pytest.raises(ValueError, match='broken policy'):
            executor._pending.result(timeout=5)
        with pytest.raises(ValueError, match='broken policy'):
            executor.receive(1)
    finally:
        executor.close()


def test_official_loop_requests_after_step_and_preserves_stay_state(monkeypatch):
    from dex_runtime.windows_local import run_eval
    events = []
    class ControlledExecutor:
        def __init__(self, *args, **kwargs):
            self.actions = __import__('collections').deque()
            self.requests = 0
            self.expired_actions = 0
        @property
        def needs_observation(self):
            return self.requests < 2
        def request(self, timestamp, **payload):
            events.append(('request', timestamp))
            self.requests += 1
        def receive(self, timestamp):
            if timestamp == 2:
                self.actions.append(ActionChunk(np.zeros(22), timestamp))
        def close(self):
            events.append(('close',))
    from dex_runtime.windows_local import official_chunk_executor
    monkeypatch.setattr(official_chunk_executor, 'OfficialChunkExecutor', ControlledExecutor)
    monkeypatch.setattr(run_eval, '_get_runtime_policy_obs', lambda *a, **kw: {})
    monkeypatch.setattr(run_eval, '_extract_policy_rgb', lambda *a, **kw: (None, None))
    monkeypatch.setattr(run_eval, '_policy_proprio', lambda *a: np.zeros(324))
    class Env:
        camera_mapping = {}
        is_done = False
        is_success = True
        def stay(self, continue_stay=False):
            events.append(('stay', continue_stay))
        def step(self, action):
            events.append(('step',))
            self.is_done = True
        def get_raw_images(self):
            return {}
    adapter = SimpleNamespace(
        config=run_eval.D324AdapterConfig(),
        observation_to_proprio_d324=lambda *a: np.zeros(324),
    )
    args = run_eval.build_parser().parse_args(['--execution-mode', 'dexjoco_official', '--mode', 'act-infer'])
    metrics = {}
    assert run_eval._run_official_episode(
        env=Env(), adapter=adapter, client=SimpleNamespace(infer=lambda **kw: None),
        env_name='test', dual_arm=False, episode=0, args=args,
        video_writers=None, metrics=metrics,
    )
    assert events == [('request', 0), ('stay', False), ('request', 1), ('stay', True), ('step',), ('close',)]
    assert metrics['underflow_count'] == 2


def test_linux_batch_forwards_official_mode_and_ratio(tmp_path):
    from dex_runtime.linux_loacl.run_batch_eval import _evaluation_command
    config = dict(demo_path='.', runs_per_task=1, execution_mode='dexjoco_official', official_replan_ratio=0.8)
    plan = SimpleNamespace(checkpoint=tmp_path/'model.pth', policy_config=tmp_path/'policy.yaml', latent_stats_path=None)
    command = _evaluation_command(config, plan, tmp_path/'task.yaml', tmp_path/'out', 'cuda')
    assert command[command.index('--execution-mode') + 1] == 'dexjoco_official'
    assert command[command.index('--official-replan-ratio') + 1] == '0.8'


@pytest.mark.parametrize('option', [
    ['--execution-mode', 'dexjoco_official'],
    ['--execution-mode=dexjoco_official'],
])
def test_linux_official_entry_skips_strict_environment_patches(monkeypatch, option):
    import sys
    from dex_runtime.linux_loacl import run_eval as linux_eval, runtime_patches
    from dex_runtime.windows_local import run_eval as shared_eval
    monkeypatch.setattr(sys, 'argv', ['run_eval', *option])
    monkeypatch.setattr(shared_eval, 'main', lambda: 7)
    def forbidden(*args):
        pytest.fail('official execution must preserve upstream environment pacing')
    monkeypatch.setattr(runtime_patches, 'install_linux_runtime_patches', forbidden)
    assert linux_eval.main() == 7


@pytest.mark.parametrize('dual_arm', [False, True])
def test_official_rotation_blend_takes_short_path(dual_arm):
    from scipy.spatial.transform import Rotation
    dof = 44 if dual_arm else 22
    old = np.zeros(dof)
    new = np.zeros(dof)
    rotations = [3, 25] if dual_arm else [3]
    for start in rotations:
        old[start + 2] = np.deg2rad(170)
        new[start + 2] = np.deg2rad(-170)
    executor = OfficialChunkExecutor(lambda: new[None], lambda row: row, dual_arm=dual_arm)
    try:
        executor.actions.append(ActionChunk(old, 0))
        executor.request(0)
        executor._pending.result(timeout=5)
        executor.receive(0)
        result = executor.actions[0].action
        for start in rotations:
            angle = np.linalg.norm(Rotation.from_rotvec(result[start:start+3]).as_rotvec())
            assert np.isclose(angle, np.pi, atol=1e-6)
    finally:
        executor.close()


def test_official_local_compile_override_is_scoped(monkeypatch):
    import os
    from dex_runtime.windows_local import run_eval
    key = 'DEXJOCO_V3_TORCH_COMPILE_MODE'
    monkeypatch.setenv(key, 'reduce-overhead')
    observed = []
    monkeypatch.setattr(run_eval, 'DexJoCoLocalPolicyClient', lambda **kw: observed.append(os.environ[key]))
    args = run_eval.build_parser().parse_args(['--execution-mode', 'dexjoco_official'])
    run_eval._build_policy_client(args)
    assert observed == ['default']
    assert os.environ[key] == 'reduce-overhead'
    args.execution_mode = 'strict_rtc'
    run_eval._build_policy_client(args)
    assert observed == ['default', 'reduce-overhead']


@pytest.mark.parametrize('strict', [False, True])
def test_v3_startup_warms_selected_inference_path(monkeypatch, strict):
    from collections import deque
    import torch
    from infer.policy.v3_stage2 import V3Stage2PolicyBackend
    calls = []
    store = SimpleNamespace(set_demo=lambda **kw: calls.append('demo'), reset=lambda: calls.append('reset'))
    backend = SimpleNamespace(
        _compile_warmup_strict=strict, _compile_input_image_size=384,
        _camera_frame_d324=False, model=SimpleNamespace(task_ids=[],num_cameras=3),
        store=store, proprio_dim=324, pred_horizon=30, action_dim=324, device='cpu',
        _rgb_history=deque(), predict=lambda obs: calls.append('predict'),
        predict_strict=lambda obs, **kw: calls.append('predict_strict'),
    )
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: None)
    V3Stage2PolicyBackend._warm_up_compiled_modules(backend)
    assert calls == ['demo', 'predict_strict' if strict else 'predict', 'reset']


def test_v3_dense_visual_history_preserves_required_frame():
    from collections import deque
    import torch
    from infer.policy.v3_stage2 import V3Stage2PolicyBackend
    from infer.policy.base import PolicyObservation
    backend = SimpleNamespace(model=SimpleNamespace(num_cameras=1), visual_frame_stride=8,
                              _rgb_history=deque(maxlen=9), device='cpu')
    for step in [0, 7, 14]:
        obs = PolicyObservation(robot_id='test', platform_id='test', step=step,
                                proprio=np.zeros(324), image_rgb=np.full((1,2,2,3),step,np.uint8))
        _, sparse_valid, _ = V3Stage2PolicyBackend._actor_images(backend, obs)
    assert sparse_valid.tolist() == [[False, True]]
    from dataclasses import replace
    obs = replace(obs,
        image_rgb_history=np.stack([np.full((1,2,2,3),t,np.uint8) for t in range(6,15)]),
        history_steps=np.arange(6,15), history_valid_mask=np.ones(9,bool))
    images, dense_valid, _ = V3Stage2PolicyBackend._actor_images(backend, obs)
    assert dense_valid.tolist() == [[True, True]]
    assert images[0,:,0,0,0,0].tolist() == [6,14]


def test_local_infer_forwards_dense_history_to_runner():
    from dex_runtime.windows_local.local_policy_client import DexJoCoLocalPolicyClient
    from dex_runtime.windows_local.http_policy_client import DexJoCoRequestSpec
    client = DexJoCoLocalPolicyClient(runner_mode='dummy', visual_mode='rgb', device='cpu')
    client.runner.encode_demo(demo_id='test', demo_path=None, metadata={})
    seen = []
    original = client.runner.infer
    def capture(observation):
        seen.append(observation)
        return original(observation)
    client.runner.infer = capture
    history = np.stack([np.full((1,2,2,3),t,np.uint8) for t in range(6,15)])
    client.infer(spec=DexJoCoRequestSpec(task_id='test',robot_id='test',step=14),
                 proprio_d324=np.zeros(324),rgb=history[-1],image_rgb_history=history,
                 history_steps=np.arange(6,15),history_valid_mask=np.ones(9,bool))
    assert seen[0].history_steps.tolist() == list(range(6,15))
    np.testing.assert_array_equal(seen[0].image_rgb_history, history)


@pytest.mark.parametrize("fast", [False, True])
def test_official_loop_retains_frames_between_sparse_replans(monkeypatch, fast):
    from collections import deque
    from dex_runtime.windows_local import run_eval, official_chunk_executor
    class Env:
        t = 0
        camera_mapping = {}
        is_success = True
        @property
        def is_done(self): return self.t >= 14
        def step(self, action): self.t += 1
        def stay(self, **kw): self.t += 1
        def get_raw_images(self): return {'rgb': np.full((1,2,2,3), self.t, np.uint8)}
    env = Env()
    payloads = {}
    class Executor:
        def __init__(self, *a, **kw):
            self.actions = deque(); self.requests = 0; self.expired_actions = 0
        @property
        def needs_observation(self): return env.t in {0,7,14} and env.t not in payloads
        def request(self, step, **payload): payloads[step] = payload; self.requests += 1
        def receive(self, step): self.actions.append(ActionChunk(np.zeros(22),step))
        def close(self): pass
    monkeypatch.setattr(official_chunk_executor, 'OfficialChunkExecutor', Executor)
    monkeypatch.setattr(run_eval, '_get_runtime_policy_obs', lambda *a, **kw: {})
    monkeypatch.setattr(run_eval, '_extract_policy_rgb', lambda *a, **kw: (kw['raw_images']['rgb'],np.ones(1,bool)))
    proprio_steps = []
    def make_proprio(*a):
        proprio_steps.append(env.t)
        return np.full(324, env.t, dtype=np.float32)
    adapter = SimpleNamespace(config=run_eval.D324AdapterConfig(), observation_to_proprio_d324=make_proprio)
    args = run_eval.build_parser().parse_args(['--execution-mode','dexjoco_official','--mode','act-infer'])
    args.official_fast_observations = fast
    run_eval._run_official_episode(env=env, adapter=adapter,
        client=SimpleNamespace(infer=None,required_observation_history_steps=9),
        env_name='test',dual_arm=False,episode=0,args=args,video_writers=None)
    assert set(payloads) == {0,7,14}
    assert payloads[14]['history_steps'].tolist() == list(range(6,15))
    assert payloads[14]['image_rgb_history'][:,0,0,0,0].tolist() == list(range(6,15))

    assert proprio_steps == ([0,7,14] if fast else list(range(15)))
    for step,payload in payloads.items():
        np.testing.assert_array_equal(payload['proprio_d324'],np.full(324,step))
        assert payload['spec'].step == step
        assert payload['rgb'][0,0,0,0] == step
        assert payload['camera_valid_mask'].tolist() == [True]


def test_record_first_episode_does_not_rename_missing_second_video(tmp_path, monkeypatch):
    from dex_runtime.windows_local import run_eval
    args = run_eval.build_parser().parse_args([
        '--execution-mode','dexjoco_official','--mode','act-infer','--video-episodes','1'])
    env = SimpleNamespace(reset=lambda: None,get_raw_images=lambda: {},is_success=True)
    adapter = SimpleNamespace(reset=lambda: None)
    def open_writers(path, frames):
        path.mkdir(parents=True)
        return {'fake': object()}
    monkeypatch.setattr(run_eval, '_open_video_writers', open_writers)
    monkeypatch.setattr(run_eval, '_close_video_writers', lambda writers: None)
    monkeypatch.setattr(run_eval, '_run_official_episode', lambda **kw: True)
    for episode in [0,1]:
        assert run_eval._run_episode(env=env,adapter=adapter,client=None,env_name='test',
            dual_arm=False,episode=episode,seed=0,args=args,output_dir=tmp_path)
    assert (tmp_path/'episode_00_success').is_dir()
    assert not (tmp_path/'episode_01_temp').exists()


@pytest.mark.parametrize('dual_arm',[False,True])
def test_replace_overlap_discards_late_prefix_and_uses_exact_new_targets(dual_arm):
    dof = 44 if dual_arm else 22
    raw = np.zeros((8,dof),np.float32)
    raw[:,0] = np.arange(8)+10
    raw[:,3:6] = [0.4,-0.2,1.1]
    executor=OfficialChunkExecutor(lambda:raw,lambda row:row,dual_arm=dual_arm,overlap_mode='replace')
    try:
        executor.actions.extend(ActionChunk(np.zeros(dof),t) for t in range(2,6))
        executor.request(0);executor._pending.result(timeout=5);executor.receive(2)
        assert [x.timestamp for x in executor.actions]==list(range(2,8))
        np.testing.assert_array_equal(np.stack([x.action for x in executor.actions]),raw[2:])
        assert executor.expired_actions==2
    finally: executor.close()


def test_replace_expired_chunk_keeps_valid_old_buffer():
    executor=OfficialChunkExecutor(lambda:np.ones((2,22)),lambda row:row,dual_arm=False,overlap_mode='replace')
    try:
        executor.request(0);executor._pending.result(timeout=5)
        executor.actions.extend(ActionChunk(np.zeros(22),t) for t in range(4,7))
        executor.receive(4)
        assert [x.timestamp for x in executor.actions]==[4,5,6]
        assert all(np.all(x.action==0) for x in executor.actions)
    finally: executor.close()


@pytest.mark.parametrize("ratio,steps", [(0.4, 19), (0.6, 13), (0.8, 7)])
def test_replan_ratio_controls_execution_interval(ratio, steps):
    executor = OfficialChunkExecutor(lambda: None, lambda row: row,
                                     dual_arm=False, replan_ratio=ratio)
    try:
        executor.actions.extend(ActionChunk(np.zeros(22), i) for i in range(30))
        for _ in range(steps):
            assert not executor.needs_observation
            executor.actions.popleft()
        assert executor.needs_observation
    finally:
        executor.close()


@pytest.mark.parametrize("dual_arm", [False, True])
@pytest.mark.parametrize("window", [2, 4, 8])
def test_short_blend_window_discards_late_prefix_and_uses_new_tail(dual_arm, window):
    dof = 44 if dual_arm else 22
    chunk = np.zeros((14, dof))
    chunk[:, 0] = 10
    chunk[:, 5] = np.pi / 2
    if dual_arm:
        chunk[:, 22] = 20
        chunk[:, 27] = np.pi / 2
    executor = OfficialChunkExecutor(lambda: chunk, lambda row: row,
                                     dual_arm=dual_arm, blend_window=window)
    try:
        executor.actions.extend(ActionChunk(np.zeros(dof), i) for i in range(2, 12))
        executor.request(0)
        executor._pending.result(timeout=5)
        executor.receive(2)
        weights = np.r_[np.arange(1, window+1)/(window+1), np.ones(12-window)]
        assert [item.timestamp for item in executor.actions] == list(range(2, 14))
        np.testing.assert_allclose([a.action[0] for a in executor.actions], 10*weights)
        np.testing.assert_allclose([a.action[5] for a in executor.actions], np.pi/2*weights)
        if dual_arm:
            np.testing.assert_allclose([a.action[22] for a in executor.actions], 20*weights)
            np.testing.assert_allclose([a.action[27] for a in executor.actions], np.pi/2*weights)
        assert executor.expired_actions == 2
    finally:
        executor.close()


@pytest.mark.parametrize("dual_arm", [False, True])
def test_transition_longer_than_overlap_matches_full_official_blend(dual_arm):
    dof = 44 if dual_arm else 22
    chunk = np.zeros((8, dof))
    chunk[:, 0] = 10
    executors = [OfficialChunkExecutor(lambda: chunk, lambda row: row,
                 dual_arm=dual_arm, blend_window=w) for w in [0, 8]]
    try:
        for executor in executors:
            executor.actions.extend(ActionChunk(np.zeros(dof), i) for i in range(2, 6))
            executor.request(0)
            executor._pending.result(timeout=5)
            executor.receive(2)
        np.testing.assert_allclose([a.action for a in executors[0].actions],
                                   [a.action for a in executors[1].actions])
    finally:
        for executor in executors:
            executor.close()


@pytest.mark.parametrize('dual_arm', [False,True])
def test_lazy_proprio_matches_dense_real_fk_conversion(dual_arm):
    from scipy.spatial.transform import Rotation
    from dex_runtime.windows_local.d324_adapter import DexJoCoD324Adapter
    dense,lazy=DexJoCoD324Adapter(),DexJoCoD324Adapter()
    rng=np.random.default_rng(23)
    for step in range(40):
        wrist=np.r_[rng.uniform(-.2,.2,3),Rotation.random(random_state=rng).as_quat(scalar_first=True)]
        if dual_arm:
            left=np.r_[rng.uniform(-.2,.2,3),Rotation.random(random_state=rng).as_quat(scalar_first=True)]
            state=np.r_[wrist,left,rng.uniform(0,.5,32)]
        else:state=np.r_[wrist,rng.uniform(0,.5,16)]
        obs={'state':state}
        expected=dense.observation_to_proprio_d324(obs,dual_arm)
        if step%13==0:
            actual=lazy.observation_to_proprio_d324(obs,dual_arm)
            np.testing.assert_array_equal(actual,expected)
            np.testing.assert_array_equal(lazy._previous_env_action,dense._previous_env_action)
