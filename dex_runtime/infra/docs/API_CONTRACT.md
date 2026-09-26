# 运行时桥接 API 契约

这份契约对 Windows Isaac Sim 和实机机械臂客户端都适用。平台差异通过 `platform_id`、`robot_id` 和客户端 action adapter 处理。

## GET `/health`

返回服务状态、runner 类型、当前 demo 缓存状态和 action 契约。

关键字段：

```json
{
  "status": "ok",
  "runner_mode": "dummy:zero",
  "demo_encoded": false,
  "demo_id": null,
  "action_space": "mano_d324",
  "horizon": 50,
  "dof": 324,
  "normalized": false
}
```

## POST `/encode_demo`

Episode 开始时调用一次。WSL 编码 human demo 并缓存 intent。

请求：

```json
{
  "demo_id": "demo_001",
  "demo_path": "/path/to/workspace/processed_data/H2O",
  "platform_id": "isaac_sim",
  "metadata": {}
}
```

真实模型模式下，`demo_path` 支持：

- processed_data 单个数据集目录
- JSON dataset spec
- NPZ smoke 文件，包含 `intent_vision_features`、`intent_action`、可选 `intent_valid_mask`

## POST `/infer`

每个控制步调用。WSL 使用 cached intent 和当前观测返回 action chunk。

请求：

```json
{
  "robot_id": "hand12",
  "platform_id": "isaac_sim",
  "step": 0,
  "proprio": [0.0, 0.0, 0.0],
  "image_b64": "...",
  "visual_features_b64": "...",
  "vision_attention_mask": [true],
  "camera_valid_mask": [true],
  "timestamp": 123.45
}
```

响应：

```json
{
  "status": "ok",
  "robot_id": "hand12",
  "platform_id": "isaac_sim",
  "step": 0,
  "action_space": "mano_d324",
  "normalized": false,
  "horizon": 50,
  "dof": 324,
  "action_shape": [50, 324],
  "action": [[0.0]],
  "runner_mode": "stage2"
}
```

约定：

- 第一版统一返回 `mano_d324`。
- `normalized=false` 表示 WSL 已反归一化，客户端不再使用训练统计量反归一化。
- `image_b64` 是 JPEG/base64 的 RGB 图像；`visual_features_b64` 是 `.npy` 数组再 base64，用于 v2/DexJoCo 这类可直接传 V-JEPA 特征的路径。
- Isaac/实机客户端只执行 action chunk 的前几步，例如 `action[:4]`。
- 关节限位、速度限制、平滑、IK、急停等安全逻辑属于平台客户端或独立 adapter。

## POST `/reset_episode`

清空 cached demo/intent。新 episode 开始前可以显式调用。
