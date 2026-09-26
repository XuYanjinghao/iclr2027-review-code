# Windows 端 `/act` 接入说明

本文档用于指导 Windows 端 DexJoCo/MuJoCo 代码从旧的 `/infer` chunk 维护方式迁移到新的 WSL-managed action buffer。

## 1. 新旧职责变化

旧流程：

```text
Windows 调 /infer
WSL 返回 [50, 324]
Windows 自己维护 chunk
Windows 执行前 ExecHorizon 步
```

新流程：

```text
Windows 调 /act
WSL 返回 [ReturnHorizon, 324]
Windows 只执行返回动作
Windows 每个 env.step 后调 /observe 回传最新观测
```

也就是说，Windows 端不再保存完整 `[50, 324]` 动作块，只消费 WSL 已经调度好的短动作序列。

## 2. 推荐控制循环

Windows 端推荐实现一个新模式，例如 `Mode act-infer`：

```text
health
reset_episode
encode_demo

step = 0
last_executed_step = -1

while not done:
    obs = env.get_obs()

    response = POST /act {
        step: step,
        proprio: obs.proprio_d324,
        image_b64 或 visual_features_b64: obs.visual,
        return_horizon: ReturnHorizon,
        last_executed_step: last_executed_step,
        metadata: { task_id, episode_id }
    }

    actions = response.actions

    for action_d324 in actions:
        env_action = adapter(action_d324)
        env.step(env_action)
        step += 1
        last_executed_step = step - 1

        new_obs = env.get_obs()
        POST /observe {
            step: step,
            proprio: new_obs.proprio_d324,
            image_b64 或 visual_features_b64: new_obs.visual,
            last_executed_step: last_executed_step,
            metadata: { task_id, episode_id }
        }

        if done:
            break
```

## 3. `/act` 请求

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

字段说明：

- `step`：当前环境 step，即即将执行下一步动作的时间步。
- `proprio`：当前 324 维 D324 状态。
- `image_b64` / `visual_features_b64`：和旧 `/infer` 一样，根据 WSL 配置选择 RGB 或预计算视觉特征。
- `return_horizon`：希望 WSL 返回多少步动作，初始建议 `4`。
- `last_executed_step`：Windows 已经成功执行到的最后一步。初始为 `-1`。

## 4. `/act` 响应

```json
{
  "status": "ok",
  "step": 128,
  "actions": [[324], [324], [324], [324]],
  "action_shape": [4, 324],
  "chunk_id": 3,
  "buffer_remaining": 8,
  "source": "sync_infer",
  "latency_ms": 120.0,
  "recommended_return_horizon": 4,
  "message": ""
}
```

Windows 端只需要读取：

- `actions`：逐步执行。
- `action_shape`：确认是 `[ReturnHorizon, 324]`。
- `recommended_return_horizon`：后续可以用于自动调整 `ReturnHorizon`。
- `source`：用于日志。可能值包括 `sync_infer`、`buffer`、`prefetch`、`fallback`。

## 5. `/observe` 请求

`/observe` 不返回动作，只更新 WSL 侧连续观测历史，并帮助 WSL 后台预取下一段 chunk。

性能优化约定：`/observe` 推荐只传 `proprio`，不要每步传 `image_b64` 或 `visual_features_b64`。WSL 默认关闭后台 prefetch，`/observe` 只做轻量状态更新，不会启动或等待模型推理。下一次 `/act` 需要补充 buffer 时，会使用最新 proprio 和最近一次 `/act` 缓存的视觉输入进行同步推理。

```json
{
  "robot_id": "dexhand",
  "platform_id": "dexjoco_windows",
  "step": 129,
  "proprio": [324],
  "image_b64": "...",
  "last_executed_step": 128,
  "metadata": {
    "benchmark_id": "dexjoco",
    "task_id": "water_plant",
    "episode_id": "000001"
  }
}
```

推荐每个 `env.step()` 后都发送一次 `/observe`。如果暂时做不到，`/act` 也能独立工作，但 WSL 侧历史帧会更稀疏。

## 6. PowerShell 参数建议

Windows 端脚本建议新增：

```powershell
-Mode act-print
-Mode act-infer
-ReturnHorizon 4
```

推荐联调命令：

```powershell
.\run_dexjoco_wsl_eval.ps1 `
  -Mode act-print `
  -Episodes 1 `
  -ReturnHorizon 4 `
  -MaxStepsPerEpisode 4 `
  -NoVideo
```

短闭环：

```powershell
.\run_dexjoco_wsl_eval.ps1 `
  -Mode act-infer `
  -Episodes 1 `
  -ReturnHorizon 4 `
  -MaxStepsPerEpisode 20 `
  -NoVideo
```

完整 episode：

```powershell
.\run_dexjoco_wsl_eval.ps1 `
  -Mode act-infer `
  -Episodes 1 `
  -ReturnHorizon 4 `
  -NoVideo
```

## 7. 兼容旧模式

旧的 `/infer` 仍然保留：

- `Mode print` 可以继续用 `/infer` 做完整 `[50,324]` shape 测试。
- `Mode infer` 可以继续按旧逻辑跑。
- 新的 `Mode act-infer` 才使用 `/act` 和 `/observe`。

建议 Windows 端先保留两套路径，确认 `act-infer` 稳定后，再把默认 `infer` 切换到 `/act`。
