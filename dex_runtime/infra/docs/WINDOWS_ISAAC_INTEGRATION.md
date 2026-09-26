# Windows Isaac Sim 接入指南

Windows 端负责仿真观测采集、调用 WSL runtime bridge、将 `mano_d324` 转换为 Isaac 控制命令，并推进仿真。

## 需要新增的模块

```text
windows_isaac_project/
  dex_wsl_client.py
  image_codec.py
  action_adapter.py
  run_isaac_closed_loop.py
```

## 客户端

`dex_wsl_client.py` 封装：

- `health()`
- `encode_demo(demo_id, demo_path)`
- `infer(robot_id, step, proprio, rgb=None)`

`infer` 中将 RGB `uint8 [H,W,3]` JPEG/base64 编码后放入 `image_b64`。

## Episode 流程

```python
client = WSLModelClient("http://localhost:8000")
client.encode_demo("demo_001", "/path/to/workspace/processed_data/H2O")

step = 0
while simulation_app.is_running():
    rgb = get_camera_rgb_from_isaac()
    proprio = get_robot_proprio_as_d324()
    action_pred = client.infer("hand12", step, proprio, rgb=rgb)

    for a_t in action_pred[:4]:
        sim_action = action_adapter(a_t)
        apply_action_to_robot(sim_action)
        sim.step()

    step += 4
```

## Action Adapter 职责

`action_adapter.py` 只做仿真控制相关工作：

- `mano_d324` 拆分为左右手 wrist pose、hand pose、joint/keypoint 表示。
- 根据 Isaac 机器人模型转换为 hand joint target。
- wrist target 进入 IK，得到 arm joint target。
- 应用关节限位、速度限制、平滑和 NaN 检查。
- 返回 Isaac articulation 可执行的控制目标。

## 调试顺序

1. Windows `curl /health`。
2. Windows `curl /encode_demo`。
3. Windows `curl /infer`，确认返回 `[50, 324]`。
4. Isaac 内只 print action shape，不执行。
5. 执行 dummy zero action，确认仿真不崩。
6. 将 dummy 改成 sine action，确认机器人链路能动。
7. 加入相机图像传输，确认 WSL 能 decode。
8. 切换 `stage2` runner。
9. 完成 `action_adapter` 的限位、平滑、IK。
