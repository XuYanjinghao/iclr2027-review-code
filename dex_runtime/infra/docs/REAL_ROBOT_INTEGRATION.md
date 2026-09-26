# 实机接入指南

实机端可以复用同一套 runtime bridge API，但控制闭环、安全策略和动作执行顺序不能照搬 Isaac Sim。

## 实机客户端职责

实机项目建议拆成：

```text
real_robot_client/
  dex_wsl_client.py
  camera_driver.py
  robot_state_adapter.py
  action_adapter.py
  safety_guard.py
  run_closed_loop.py
```

## 与 Isaac Sim 的主要差异

- 相机图像来自真实相机，需要处理曝光、畸变、时间戳和掉帧。
- proprio 来自真实机械臂/灵巧手编码器，需要转换为模型期望的 D324 actor state。
- action 执行必须经过安全层，不能直接发送模型输出。
- 控制周期可能低于仿真，需要监控 `/infer` 延迟并设置超时降级动作。
- 真实硬件必须有急停、速度上限、工作空间边界和碰撞保护。

## 推荐闭环

1. episode 开始前调用 `/encode_demo`。
2. 每个控制周期读取相机与机器人状态。
3. 调用 `/infer` 获取 `[50,324]` action chunk。
4. 只取前 `1-4` 步，具体数量由实机控制频率和网络延迟决定。
5. `action_adapter` 转换为硬件控制目标。
6. `safety_guard` 做限位、速度、加速度、工作空间和急停检查。
7. 发送到机器人控制器。
8. 记录 request、response、实际执行状态和异常。

## 安全默认值

- `/infer` 超时后保持上一安全目标或进入 hold pose。
- action 出现 NaN/Inf 时丢弃该 chunk。
- 任意关节目标越界时先 clamp，再记录 warning；严重越界直接进入安全停机。
- 视觉帧过旧或机器人状态时间戳过旧时跳过推理。
- 首次实机联调先用 dummy zero/sine runner，不直接接真实模型。
