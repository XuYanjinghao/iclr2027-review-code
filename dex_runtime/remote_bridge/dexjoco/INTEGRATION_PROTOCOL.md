# DexJoCo 双端对接协议

本文档是 Windows DexJoCo 仿真端与 WSL Dex 模型推理端的协作契约。Windows 端代码可以不依赖本仓库实现细节，只要遵守这里的数据格式、调用顺序和错误处理，两端即可稳定联调。

## 1. 总体分工

Windows 端负责：

- 创建和推进 DexJoCo benchmark 环境。
- 读取当前仿真观测，包括机器人本体状态、RGB 图像或视觉特征。
- 调用 WSL 端 HTTP bridge。
- 将 WSL 返回的 `mano_d324` action chunk 转成 DexJoCo 环境真正执行的 action。
- 执行动作、统计成功率、保存 rollout 日志和视频。

WSL 端负责：

- 加载训练好的 checkpoint。
- 在 episode 开始时编码 demo intent。
- 每次收到当前观测后输出未来 action chunk。
- 返回已经反归一化的 absolute `mano_d324`，不做仿真关节限位和环境 step。

边界原则：

- WSL 不直接 import 或控制 DexJoCo 环境。
- Windows 不加载 Dex 模型 checkpoint。
- benchmark 差异只留在 Windows 端 env adapter；WSL bridge 保持可复用于其它 benchmark。

## 2. Episode 时序

每个 episode 必须按如下顺序调用：

1. Windows 创建或 reset DexJoCo 环境。
2. Windows 调 WSL `/reset_episode`，清掉上一条 episode 的缓存。
3. Windows 调 `/encode_demo`，让 WSL 编码 demo intent。
4. Windows 进入控制循环：
   - 读取当前 `proprio_d324`。
   - 读取 `rgb` 或 `visual_features`。
   - 调 `/infer` 获取 `[50, 324]` action chunk。
   - 执行 chunk 前 `exec_horizon` 步，例如 4 步。
   - 更新 step 计数。
5. Episode 结束后 Windows 记录 metrics，并开始下一条 episode。

推荐伪代码：

```python
client.reset_episode()
client.encode_demo(demo_id, demo_path, task_id=task_id)

obs = env.reset(task_id=task_id)
step = 0
while not done:
    proprio_d324 = adapter.get_proprio_d324(env, obs)
    rgb = adapter.get_rgb(env, obs)
    visual_features = adapter.get_visual_features(env, obs)  # 可选

    chunk = client.infer(
        robot_id="dexhand",
        step=step,
        proprio_d324=proprio_d324,
        rgb=rgb,
        visual_features=visual_features,
        task_id=task_id,
    )

    for action_d324 in chunk[:exec_horizon]:
        env_action = action_adapter(action_d324)
        obs, reward, done, info = env.step(env_action)
        step += 1
        if done:
            break
```

## 3. WSL 服务启动约定

WSL 端从项目根目录启动：

```bash
DEX_RUNTIME_CONFIG=dex_runtime/infra/configs/dexjoco_v2_stage2.yaml \
uvicorn dex_runtime.infra.server.app:app --host 0.0.0.0 --port 8000
```

默认 checkpoint：

```text
/path/to/workspace/checkpoints/v2_stage2/checkpoint_epoch_3.pth
```

如果要换权重：

```bash
DEX_RUNTIME_CHECKPOINT=/path/to/checkpoint.pth \
DEX_RUNTIME_CONFIG=dex_runtime/infra/configs/dexjoco_v2_stage2.yaml \
uvicorn dex_runtime.infra.server.app:app --host 0.0.0.0 --port 8000
```

Windows 优先访问：

```text
http://localhost:8000
```

如果 WSL 端口转发不可用，再用 WSL IP：

```bash
hostname -I
```

## 4. HTTP API 契约

### 4.1 GET `/health`

用途：检查服务是否存活、runner 类型和 action 契约。

响应必须包含：

```json
{
  "status": "ok",
  "runner_mode": "v2_stage2",
  "demo_encoded": false,
  "demo_id": null,
  "action_space": "mano_d324",
  "horizon": 50,
  "dof": 324,
  "normalized": false,
  "device": "cuda:0"
}
```

Windows 端检查项：

- `status == "ok"`
- `action_space == "mano_d324"`
- `horizon == 50`
- `dof == 324`
- `normalized == false`

### 4.2 POST `/reset_episode`

用途：清空 WSL 端缓存的 demo intent 和运行时历史。

请求体为空。

响应：

```json
{
  "status": "ok",
  "message": "episode state reset"
}
```

Windows 端应在每个新 episode 前调用一次。若不调用，上一条 demo intent 可能残留。

### 4.3 POST `/encode_demo`

用途：episode 开始时编码任务 demo。

请求：

```json
{
  "demo_id": "bimanual_hanoi_ep000",
  "demo_path": "/path/to/workspace/processed_data_384/DexJoCo-Datasets-LeRobot-converted",
  "platform_id": "dexjoco_windows",
  "metadata": {
    "benchmark_id": "dexjoco",
    "task_id": "bimanual_hanoi",
    "episode_id": "000000",
    "split": "val"
  }
}
```

字段说明：

- `demo_id`：Windows 自定义，要求同一次实验内可读且唯一。
- `demo_path`：WSL 可访问路径，不能传 Windows `C:\...` 路径。
- `platform_id`：固定推荐 `dexjoco_windows`。
- `metadata.benchmark_id`：固定 `dexjoco`。
- `metadata.task_id`：DexJoCo 任务名，例如 `bimanual_hanoi`。
- `metadata.episode_id`：可选，用于日志对齐。

响应：

```json
{
  "status": "ok",
  "demo_id": "bimanual_hanoi_ep000",
  "message": "demo bimanual_hanoi_ep000 encoded by v2_stage2 runner",
  "z_intent_ready": true
}
```

Windows 端检查项：

- `status == "ok"`
- `z_intent_ready == true`

### 4.4 POST `/infer`

用途：每个控制周期发送当前观测，获得未来 action chunk。

请求最小版本：

```json
{
  "robot_id": "dexhand",
  "platform_id": "dexjoco_windows",
  "step": 0,
  "proprio": [0.0],
  "image_b64": "...",
  "timestamp": 123.45,
  "metadata": {
    "benchmark_id": "dexjoco",
    "task_id": "bimanual_hanoi",
    "episode_id": "000000"
  }
}
```

请求含预计算视觉特征版本：

```json
{
  "robot_id": "dexhand",
  "platform_id": "dexjoco_windows",
  "step": 0,
  "proprio": [0.0],
  "visual_features_b64": "...",
  "visual_feature_shape": [3, 4, 144, 1024],
  "vision_attention_mask": [true, true, true],
  "camera_valid_mask": [true, true, true, false],
  "timestamp": 123.45,
  "metadata": {
    "benchmark_id": "dexjoco",
    "task_id": "bimanual_hanoi",
    "episode_id": "000000"
  }
}
```

响应成功：

```json
{
  "status": "ok",
  "robot_id": "dexhand",
  "platform_id": "dexjoco_windows",
  "step": 0,
  "action_space": "mano_d324",
  "normalized": false,
  "horizon": 50,
  "dof": 324,
  "action_shape": [50, 324],
  "action": [[0.0]],
  "message": "",
  "latency_ms": 42.0,
  "runner_mode": "v2_stage2"
}
```

响应错误：

```json
{
  "status": "error",
  "robot_id": "dexhand",
  "platform_id": "dexjoco_windows",
  "step": 0,
  "action_space": "mano_d324",
  "normalized": false,
  "horizon": 50,
  "dof": 324,
  "action_shape": [50, 324],
  "action": null,
  "message": "demo is not encoded. Call /encode_demo first.",
  "runner_mode": "v2_stage2",
  "latency_ms": 1.0
}
```

Windows 端检查项：

- `status == "ok"` 才能执行 action。
- `action_shape == [50, 324]`。
- `normalized == false`，表示不需要 Windows 端再反归一化。
- `action` 中不得包含 NaN 或 Inf。

## 5. 数据格式契约

### 5.1 `proprio`: absolute D324

`proprio` 必须是长度 324 的 `float32` 或可转为 float 的 list。

D324 布局：

```text
[0:162]     left hand D162
[162:324]   right hand D162
```

每只手 D162：

```text
[0:90]      hand/finger pose 6D
[90:96]     wrist rotation 6D
[96:99]     absolute wrist position
[99:162]    wrist-relative 21 keypoints, 21 * 3
```

要求：

- 坐标系必须与训练数据转换后的 DexJoCo D324 一致。
- 缺失手应全 0。
- 单手 DexJoCo 场景推荐右手写入 `[162:324]`，左手 `[0:162]` 置 0。
- 双手任务左右手都填。
- Windows 不要发送 normalized proprio。

### 5.2 `image_b64` / `images_b64`: RGB 图像

当 WSL 端做在线视觉编码时使用。

格式：

- JPEG bytes 再 base64。
- 原始数组语义为 `uint8 [H, W, 3]` RGB。
- 不要传 BGR。
- 单相机使用 `image_b64`；多相机按模型槽位顺序使用 `images_b64`。
- 当 `images_compacted=true` 时，`images_b64` 只包含 `camera_valid_mask=true` 的 JPEG，顺序与有效槽位顺序一致；`image_shape` 仍写完整 `[V,H,W,3]`。服务端会把无效槽位还原为零图像。
- DexJoCo 单臂通用 `wrist` 只对应活动的右臂槽位 `wrist_right`，左腕槽位应标记为无效，不能复制同一 JPEG。

注意：当前 v2 配置默认是 precomputed V-JEPA 特征路线。只传 `image_b64` 时，如果 WSL 配置没有切到 raw-video V-JEPA，会返回明确错误。

### 5.3 `visual_features_b64`: `.npy` 特征数组

当 Windows 端或其它进程已能提供 V-JEPA 特征时使用。

编码方式：

```python
buffer = io.BytesIO()
np.save(buffer, visual_features.astype(np.float32), allow_pickle=False)
visual_features_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
```

推荐 shape 取决于特征来源：

- 单相机 pooled/precomputed：`[T, P, D]`
- 多相机 pooled/precomputed：`[V, T, P, D]`
- 带 batch 也可，但 Windows 端通常不需要传 batch 维。

配套 mask：

- `vision_attention_mask`：长度为时间步 `T` 的 bool list。
- `camera_valid_mask`：长度为相机数 `V` 的 bool list。

### 5.4 `step`

`step` 是环境已经执行过的控制步编号，从 0 开始递增。

约定：

- 每执行一个 env action，`step += 1`。
- 如果每次请求 chunk 后执行 4 步，则下一次 `/infer.step` 应增加 4。
- 不建议用 wall-clock 时间替代 step。

## 6. Action 返回语义

WSL 永远返回：

```text
action: [50, 324]
action_space: mano_d324
normalized: false
```

含义：

- `action[t]` 是未来第 `t+1` 个控制目标。
- action 已经是 absolute D324。
- Windows 端可执行前 `exec_horizon` 步，推荐初始值为 4。

Windows 端必须做：

- NaN/Inf 检查。
- 关节限位。
- 速度/位置 delta 限制。
- 平滑。
- D324 到 DexJoCo env action 的转换。
- 急停和碰撞/越界保护。

Windows 端不要做：

- 不要再次使用训练 normalizer 反归一化。
- 不要把返回 action 当作 normalized residual。

## 7. DexJoCo env adapter 约定

因为 Windows 端 benchmark 代码不可见，推荐在 Windows 侧实现一个薄 adapter：

```python
class DexJoCoRuntimeAdapter:
    def reset(self, task_id: str | None = None, episode_id: str | None = None):
        ...

    def get_proprio_d324(self) -> np.ndarray:
        # return shape [324], absolute D324
        ...

    def get_rgb(self) -> np.ndarray | None:
        # return uint8 [H,W,3] RGB
        ...

    def get_visual_features(self) -> np.ndarray | None:
        # optional, return precomputed feature tensor
        ...

    def action_d324_to_env_action(self, action_d324: np.ndarray) -> np.ndarray:
        # D324 -> DexJoCo raw action or controller target
        ...

    def step(self, env_action: np.ndarray):
        ...

    def is_done(self) -> bool:
        ...

    def get_metrics(self) -> dict:
        ...
```

如果环境原生接受 D324，可以直接使用 D324。若环境接受 DexJoCo 源 raw action：

- 单手 raw22：`[wrist_pos(3), wrist_rotvec(3), allegro_qpos16]`
- 双手 raw44：`right_raw22 + left_raw22`

D162 到 Allegro `qpos16` 不是稳定闭式变换，建议 Windows 端基于自身控制器或 IK 实现，不建议在 WSL 端硬编码。

## 8. 日志与复现实验字段

Windows 每条 episode 建议记录：

- `run_id`
- `checkpoint_path`
- `dex_runtime_config`
- `task_id`
- `episode_id`
- `demo_id`
- `demo_path`
- `seed`
- `exec_horizon`
- 每次 `/infer` 的 `step`、`latency_ms`、`action_min/max`
- episode metrics，例如 success、return、length
- 错误信息和 HTTP payload 摘要

WSL 端建议记录：

- 启动命令。
- checkpoint path。
- `/health` 响应。
- `/encode_demo` 的 demo_id/task_id。
- `/infer` 平均延迟和错误。

## 9. 联调检查表

按这个顺序做，问题会更好定位：

1. WSL 启动 bridge。
2. Windows `GET /health`，确认 action 契约。
3. Windows 调 `/reset_episode`。
4. Windows 调 `/encode_demo`，确认 `z_intent_ready=true`。
5. Windows 用全 0 proprio 调 `/infer`，只打印 shape。
6. Windows 接真实 env proprio，但仍不执行 action。
7. Windows 执行 `mode=zero`，确认 DexJoCo 环境不崩。
8. Windows 执行 `mode=sine`，确认控制链路能动。
9. Windows 执行模型返回的 action，但只执行 1 步。
10. 将 `exec_horizon` 提到 4。
11. 跑完整 episode 并保存 metrics。

## 10. 常见错误约定

`demo is not encoded`：

- Windows 忘了先调用 `/encode_demo`，或 episode 中途调用了 `/reset_episode`。

`proprio dim` 相关错误：

- Windows 端没有传 324 维 D324。
- 单手 raw state 没有扩展到 D324。

`raw RGB` 与 `precomputed` 相关错误：

- 当前 WSL 配置需要 V-JEPA precomputed feature，但 Windows 只传了 `image_b64`。
- 解决：传 `visual_features_b64`，或把 WSL v2 配置切到 raw-video V-JEPA。

`/encode_demo` 返回 HTTP 400，WSL 日志显示“缺少离线 V-JEPA 特征缓存”：

- 这表示网络和 HTTP 服务已经通了，失败发生在 WSL 加载 demo intent 阶段。
- 当前 `DemoPath` 下没有 `vjepa_feature_cache/pooled/.../episode_xxxxxx.pt`。
- 解决路线 1：用 `dex_runtime/infra/configs/dexjoco_v2_stage2_raw_video.yaml` 启动 WSL，让 WSL 从 RGB 在线抽 V-JEPA。
- 解决路线 2：运行 `scripts/precompute_vjepa_features.py --config infer/configs/dexjoco_vjepa_precompute.yaml` 生成 cache，然后继续使用默认 `dexjoco_v2_stage2.yaml`。
- Windows 端如果把 UTF-8 错误消息按本地编码显示，可能会看到中文乱码；这不改变错误含义。

`action_shape` 不等于 `[50, 324]`：

- WSL 配置 action contract 错误，或 runner 返回异常。

Windows 执行动作后环境发散：

- 优先检查坐标系、左右手填充、D324 到 env action 的映射、速度限制和平滑。

## 11. 双方最小验收标准

WSL 端验收：

- `/health` 正常。
- `/encode_demo` 成功。
- `/infer` 返回 `[50, 324]`，无 NaN/Inf。

Windows 端验收：

- 可以从 env 读取 absolute D324。
- 可以把 RGB 或视觉特征按协议发给 WSL。
- 可以将 D324 action 安全转换为 env action。
- `zero`、`sine`、`infer` 三种模式都能跑通。

联合验收：

- 同一个 `task_id` 至少跑完 3 条 episode。
- 每条 episode 都有完整日志。
- HTTP 错误不会导致环境继续执行旧 action。
- 成功率/奖励/长度指标能稳定输出。

## 12. WSL Action Buffer 新接口

旧 `/infer` 接口继续保留：Windows 端请求一次，WSL 返回完整 `[50, 324]` 动作块，由 Windows 自己维护 chunk。

新推荐接口是 `/act` + `/observe`：WSL 端维护 action buffer、chunk id、后台预取和动作拼接；Windows 端只执行 WSL 返回的短动作序列。

### 12.1 `POST /act`

用途：Windows 端发送当前观测，请求接下来 `return_horizon` 步 D324 动作。

请求：

```json
{
  "robot_id": "dexhand",
  "platform_id": "dexjoco_windows",
  "step": 128,
  "proprio": [324],
  "image_b64": "...",
  "visual_features_b64": null,
  "return_horizon": 4,
  "last_executed_step": 127,
  "metadata": {
    "benchmark_id": "dexjoco",
    "task_id": "water_plant",
    "episode_id": "000001"
  }
}
```

响应：

```json
{
  "status": "ok",
  "robot_id": "dexhand",
  "platform_id": "dexjoco_windows",
  "step": 128,
  "action_space": "mano_d324",
  "normalized": false,
  "dof": 324,
  "actions": [[324], [324], [324], [324]],
  "action_shape": [4, 324],
  "chunk_id": 3,
  "buffer_remaining": 8,
  "source": "sync_infer",
  "latency_ms": 120.0,
  "recommended_return_horizon": 4,
  "message": "",
  "runner_mode": "v2_stage2"
}
```

`source` 可能值：

- `sync_infer`：本次请求触发了同步模型推理。
- `buffer`：直接从 WSL action buffer 返回。
- `prefetch`：使用了后台预取完成的 chunk。
- `fallback`：buffer 不足，使用上一动作 `hold_last` 补齐。

### 12.2 `POST /observe`

用途：Windows 每个 `env.step()` 后回传最新观测，让 WSL 维护连续 history 并在合适时机后台预取。

请求：

```json
{
  "robot_id": "dexhand",
  "platform_id": "dexjoco_windows",
  "step": 129,
  "proprio": [324],
  "image_b64": "...",
  "visual_features_b64": null,
  "last_executed_step": 128,
  "metadata": {
    "benchmark_id": "dexjoco",
    "task_id": "water_plant",
    "episode_id": "000001"
  }
}
```

响应：

```json
{
  "status": "ok",
  "robot_id": "dexhand",
  "platform_id": "dexjoco_windows",
  "step": 129,
  "buffer_remaining": 8,
  "prefetch_started": false,
  "inflight": true,
  "chunk_id": 3,
  "recommended_return_horizon": 4,
  "message": "",
  "runner_mode": "v2_stage2"
}
```

### 12.3 Windows 推荐循环

```text
reset_episode
encode_demo

while not done:
    obs = env.get_obs()
    actions = POST /act(obs, return_horizon=4, last_executed_step=...)

    for action_d324 in actions:
        env_action = adapter(action_d324)
        env.step(env_action)
        POST /observe(new_obs, last_executed_step=...)
```

注意：

- Windows 不再维护完整 `[50,324]` chunk。
- Windows 每次只执行 `/act` 返回的 `[return_horizon,324]`。
- `/observe` 推荐每步发送，但推荐只传低维 `proprio`，不要每步传图像或视觉特征。
- WSL 会缓存最近一次 `/act` 的视觉输入；下一次 `/act` 需要推理时会复用最新 proprio 和缓存视觉。
- 默认关闭后台 prefetch，推理只在 `/act` 发生；这样 `/observe` 不会被模型推理阻塞。
- `/observe` 只做轻量状态更新，不启动或等待后台推理。
- 如果 WSL 还没有视觉缓存，proprio-only `/observe` 仍只更新状态，不会触发缺图错误。
- `/reset_episode` 会清空 WSL 侧 action buffer、视觉缓存和后台预取状态。
