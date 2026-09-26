# DexJoCo 动作块调度设计

本文档设计 WSL 侧维护 action chunk / action buffer 的推理执行方式。目标是让 Windows 端尽量只做三件事：

- 采集当前仿真观测。
- 向 WSL 请求接下来要执行的动作。
- 把 WSL 返回的动作执行到 DexJoCo/MuJoCo 环境。

## 1. 参考实现结论

主流动作块策略大致分三类。

### 1.1 固定步长 chunk execution

openpi 的 remote inference 方式是：机器人端把当前观测发给远端 policy server，policy server 返回 action chunk；机器人端通常每 N 步请求一次策略，剩余步从预测 chunk 中 open-loop 执行。

这对应我们现在的 `ExecHorizon` 思路，但当前实现是 Windows 端维护 chunk。

### 1.2 预测长 horizon，只执行短 horizon

Diffusion Policy 会预测完整 `action_pred`，但只截取 `n_action_steps` 作为实际动作。也就是模型看得更远，但执行端只承诺短前缀。

这说明 `pred_horizon=50` 不代表应该执行满 50 步。更稳的是每次只执行短前缀，例如 4、8 或 12 步。

### 1.3 temporal aggregation / RTC

ACT 的 temporal aggregation 会保存多个历史 chunk 对同一时刻的预测，并做加权融合。RTC 则进一步强调异步执行：执行当前 chunk 的同时生成下一 chunk，并冻结已承诺动作，对剩余部分做 inpainting。

严格 RTC 需要模型支持 action-prefix conditioning 或 action-space inpainting。当前 v2 模型是在 latent token 上做 flow，再通过 action decoder 解码到 D324，不是直接在 D324 action chunk 上做 diffusion/flow。因此短期应先做 WSL 侧异步 action buffer，预留 RTC 接口。

## 2. 当前实现的主要问题

当前 DexJoCo bridge 的核心逻辑是：

```text
Windows 采集观测
Windows 调 /infer
WSL 返回 [50, 324]
Windows 执行前 ExecHorizon 步
Windows 丢弃剩余动作
Windows 再次请求 /infer
```

它可以工作，但有几个可以改进的地方：

- 每次请求都是同步阻塞，推理慢时 Windows 看起来会卡住。
- action buffer 在 Windows 端，不符合“模型相关状态放 WSL”的目标。
- `ExecHorizon > 1` 时，WSL runner 看到的 actor history 可能是稀疏帧，例如 `0,4,8`，而不是连续帧。
- chunk 边界没有平滑或重叠融合，可能出现动作跳变。
- 每次只执行 4 步时，大量 `[50,324]` 预测被丢弃，效率较低。

## 3. 推荐的 WSL Action Buffer 方案

新增一个 WSL 侧 `ActionChunkManager`，由它维护：

- `obs_history`：最近 K 帧观测，建议 K=3，对齐当前 actor history。
- `action_buffer`：已经生成但尚未被 Windows 执行的 D324 动作队列。
- `inflight_future`：后台正在生成的下一段 action chunk。
- `chunk_id`：动作块编号，用于日志和排错。
- `last_executed_step`：Windows 已经确认执行到的 step。
- `latency_ema_ms`：模型推理耗时的滑动平均，用于自适应调度。

新增接口建议叫：

```text
POST /act
```

请求示例：

```json
{
  "robot_id": "dexhand",
  "step": 128,
  "proprio": [324],
  "image_b64": "...",
  "return_horizon": 4,
  "last_executed_step": 127,
  "metadata": {
    "task_id": "water_plant",
    "episode_id": "000001"
  }
}
```

返回示例：

```json
{
  "status": "ok",
  "step": 128,
  "actions": [[324], [324], [324], [324]],
  "action_shape": [4, 324],
  "chunk_id": 3,
  "buffer_remaining": 16,
  "source": "buffer",
  "latency_ms": 120.0,
  "recommended_return_horizon": 4
}
```

Windows 端只需要：

```text
while not done:
    obs = env.get_obs()
    actions = wsl.act(obs, return_horizon=N)
    for action in actions:
        env.step(action)
```

## 4. 动作块调度策略

推荐先用下面这组默认值：

```yaml
return_horizon: 4
usable_chunk_steps: 12
prefetch_trigger_steps: 8
blend_steps: 2
max_stale_steps: 8
fallback: hold_last
latency_ema_alpha: 0.2
async_prefetch_enabled: true
```

含义：

- `return_horizon=4`：每次返回 4 步给 Windows 执行。
- `usable_chunk_steps=12`：模型仍预测完整 horizon，但 WSL 只保留前 12 步进入 buffer，避免过长 open-loop。
- `prefetch_trigger_steps=8`：buffer 剩余动作小于等于 8 步时，后台开始生成下一段 chunk。
- `blend_steps=2`：新 chunk 和旧 buffer 在前 2 步做平滑拼接。
- `max_stale_steps=8`：如果新观测来了但推理还没结束，最多继续使用旧 buffer 8 步。
- `fallback=hold_last`：buffer 耗尽且新 chunk 未完成时，短时间保持上一动作，比突然输出 0 更稳。
- `latency_ema_alpha=0.2`：用滑动平均记录推理延迟，给 Windows 返回推荐 `return_horizon`。
- `async_prefetch_enabled=true`：默认由携带当前多相机观测的 `/observe` 异步重规划；推理使用不可变的连续历史快照，不阻塞环境 step。

## 5. 每次请求时的具体流程

### 5.1 Windows 请求 `/act`

Windows 发来当前观测和 `last_executed_step`。

WSL 做三件事：

1. 丢弃 `global_step <= last_executed_step` 的旧动作。
2. 把当前观测加入 `obs_history`。
3. 根据 buffer 剩余量决定是否同步推理或后台预取。

### 5.2 如果 buffer 足够

直接弹出前 `return_horizon` 步返回给 Windows。

同时，如果 `buffer_remaining <= prefetch_trigger_steps` 且没有后台任务，就启动后台推理下一段 chunk。

### 5.3 如果 buffer 不够

优先等待已经在跑的后台推理结果，等待时间不超过一个短 deadline，例如：

```text
deadline_ms = min(0.5 * control_dt_ms * return_horizon, 80ms)
```

如果等到了，就把新 chunk 拼到 buffer 后返回。

如果没等到：

- buffer 还有动作：返回剩余动作，不足部分用 `hold_last` 填齐。
- buffer 已空：同步跑一次模型推理，拿到新 chunk 后返回。

## 6. 新旧 chunk 如何拼接

短期不做严格 RTC inpainting，而做动作空间的安全拼接：

```text
old_tail = 当前 buffer 的前 blend_steps 步
new_head = 新 chunk 的前 blend_steps 步
fused[i] = (1 - alpha[i]) * old_tail[i] + alpha[i] * new_head[i]
alpha[i] = (i + 1) / (blend_steps + 1)
```

然后：

```text
buffer = fused_overlap + new_chunk[blend_steps:max_buffer_steps]
```

这个做法不等于论文里的 RTC，但可以减少 chunk 边界跳变，且不需要改模型。

如果后续要借鉴 ACT 的 temporal aggregation，可以保存多个 chunk 对同一 global step 的预测，再按 chunk 年龄做指数加权：

```text
weight(age) = exp(-k * age)
```

初始 `k` 可设为 `0.01` 到 `0.05`。

## 7. 什么时候请求新 chunk

不要固定“执行完 4 步才开始推理”。推荐是：

```text
返回当前 4 步之后，立刻在 WSL 后台预取下一 chunk。
```

也就是说，时间线应为：

```text
t=0   Windows 请求 /act
t=0   WSL 返回 action[0:4]
t=0   WSL 后台开始生成下一 chunk
t=1-4 Windows 执行 action[0:4]
t=4   Windows 再请求 /act
```

如果 WSL 后台 chunk 已完成，第二次 `/act` 可以几乎立即返回。

如果模型推理耗时大于 Windows 执行 4 步的时间，就需要增大 `return_horizon`，例如 8 或 12。

## 8. `return_horizon` 如何选择

推荐按推理耗时自适应：

```text
needed_steps = ceil(latency_ema_ms / control_dt_ms) + safety_margin
recommended_return_horizon = clamp(needed_steps, min=4, max=12)
```

例如：

- 控制频率 20Hz，`control_dt=50ms`，模型推理 180ms，则 `ceil(180/50)+2=6`，可用 `return_horizon=6` 或 8。
- 控制频率 50Hz，`control_dt=20ms`，模型推理 180ms，则 `ceil(180/20)+2=11`，建议 `return_horizon=12`。

如果只是离线仿真且仿真本身慢，`return_horizon=4` 通常够用。

## 9. 观测历史必须避免稀疏

这是最重要的正确性问题。

如果 Windows 每 4 步才请求一次，并且每次只发当前帧，那么 WSL 看到的历史会是：

```text
0, 4, 8, 12
```

但训练时 actor history 更可能是：

```text
当前帧 + 前 1 帧 + 前 2 帧
```

因此推荐两种方案之一：

### 方案 A：Windows 每次 `/act` 发送最近 K 帧历史

请求里增加：

```json
{
  "proprio_history": [[324], [324], [324]],
  "image_history_b64": ["...", "...", "..."]
}
```

WSL 用这组连续历史构造 actor context。

### 方案 B：Windows 每步轻量上报观测

新增：

```text
POST /observe
```

Windows 每个仿真 step 调 `/observe`，WSL 只更新 history，不一定推理。Windows 每 N 步再调 `/act` 取动作。

方案 A 更简单，优先做方案 A。

## 10. 严格 RTC 的未来接口

严格 RTC 需要模型支持 prefix conditioning。预留接口：

```json
{
  "committed_actions": [[324], [324], [324], [324]],
  "committed_action_mask": [true, true, true, true],
  "inpaint_suffix": true
}
```

当模型未来支持后，WSL 推理应变成：

```text
冻结 committed prefix
对 suffix 做 latent/action inpainting
返回融合后的 chunk
```

当前 checkpoint 不支持这个能力，所以第一版不要把它标成严格 RTC。

## 11. 推荐落地顺序

1. 新增 `/act`，由 WSL 返回 `return_horizon` 步动作。
2. WSL 实现 `ActionChunkManager`，维护 buffer、chunk id、latency 统计。
3. 每次 `/act` 返回后立即后台预取下一 chunk。
4. 加 `blend_steps`，减少 chunk 边界跳变。
5. 扩展请求协议，支持 `proprio_history` / `image_history`，避免历史帧稀疏。
6. 根据 `latency_ema_ms` 给 Windows 返回 `recommended_return_horizon`。
7. 未来模型训练支持 prefix conditioning 后，再升级为严格 RTC。
