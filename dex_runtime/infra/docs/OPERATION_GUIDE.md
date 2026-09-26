# 运行时桥接操作指南

这份文档描述 WSL 端 `Dex/dex_runtime` 和 Windows/Isaac 端 `isaac_lab_windows` 的调试与实际使用顺序。目标是让代码停在“可运行前最后一步”：WSL 服务、HTTP 协议、dummy action、Windows 客户端和 action adapter 都能验证；你只需要把 Isaac 的真实相机、机器人 proprio、action apply 三个连接点接进去。

## 1. 项目结构

WSL 端：

```text
Dex/dex_runtime/infra/
  server/       FastAPI API：/health、/encode_demo、/infer、/reset_episode
  runners/      dummy runner 与 infer.policy 通用适配器
  io/           image_b64、feature、proprio 传输编解码
  contracts/    统一 observation/action 契约
  adapters/     服务端保留的 adapter 钩子
  configs/      server.yaml 与 DexJoCo v2 配置
  docs/         API、Windows、实机和操作说明

Dex/infer/
  policy/       legacy/v2 模型 backend、demo 编码与推理状态
  configs/      模型、视觉编码和特征预计算配置
```

Windows/Isaac 端：

```text
isaac_lab_windows/
  windows_isaac_project/
    dex_wsl_client.py       HTTP 客户端
    image_codec.py          RGB -> JPEG/base64
    action_adapter.py       mano_d324 -> Isaac 控制目标的安全过滤框架
    run_isaac_closed_loop.py Isaac 闭环 skeleton
  tests/
    test_windows_isaac_project.py
```

## 2. WSL 服务参数

`dex_runtime/infra/configs/server.yaml`：

```yaml
server:
  mode: dummy          # dummy | stage2
  dummy_pattern: zero  # zero | sine

model:
  device: cuda
  config_path: configs/train/stage2_vitra_config.yaml
  checkpoint_path: null
  intent_checkpoint_path: null
  stats_path: dataset/preprocess_stats_stage2_residual.json
  use_amp: true

action:
  action_space: mano_d324
  horizon: 50
  dof: 324
  normalized: false
```

参数含义：

- `server.mode`: `dummy` 用于联调通信，`stage2` 用于真实模型。
- `server.dummy_pattern`: `zero` 返回全零动作，`sine` 返回小幅正弦动作。
- `model.config_path`: Dex Stage-2 推理配置。
- `model.checkpoint_path`: 真实模型 checkpoint；dummy 模式不需要。
- `model.stats_path`: Stage-2 反归一化统计文件。
- `action.normalized=false`: WSL 返回反归一化动作，Windows 不再做训练统计量反归一化。

环境变量会覆盖部分配置：

```bash
DEX_RUNTIME_MODE=stage2
DEX_RUNTIME_CHECKPOINT=/path/to/checkpoint.pth
DEX_RUNTIME_DEVICE=cuda
DEX_RUNTIME_CONFIG=dex_runtime/infra/configs/server.yaml
```

## 3. 推荐调试顺序

### Step A：WSL 启动 dummy 服务

```bash
cd /path/to/workspace/Dex
pip install -r dex_runtime/requirements.txt

DEX_RUNTIME_CONFIG=dex_runtime/infra/configs/server.yaml \
uvicorn dex_runtime.infra.server.app:app --host 0.0.0.0 --port 8000
```

另开一个 WSL 终端自检：

```bash
cd /path/to/workspace/Dex
python -m dex_runtime.remote_bridge.tools.smoke_client --base-url http://127.0.0.1:8000 --steps 2
```

期望看到：

```text
infer step=0 shape=(50, 324)
```

### Step B：Windows PowerShell 测 HTTP

```powershell
Invoke-RestMethod http://localhost:8000/health
```

如果 localhost 不通，在 WSL 查 IP：

```bash
hostname -I
```

然后 Windows 改用：

```powershell
Invoke-RestMethod http://WSL_IP:8000/health
```

### Step C：Windows 客户端测 dummy action

在 Windows/Isaac Python 环境中：

```powershell
cd C:\path\to\isaac_lab_windows
python -m unittest discover -s tests -v
```

然后运行 closed-loop skeleton 的安全模式：

```powershell
python -m windows_isaac_project.run_isaac_closed_loop --mode zero --max-steps 5 --headless
python -m windows_isaac_project.run_isaac_closed_loop --mode sine --max-steps 5 --headless
```

WSL dummy 服务开着时：

```powershell
python -m windows_isaac_project.run_isaac_closed_loop --mode print --max-steps 5 --base-url http://localhost:8000 --headless
```

`print` 模式会调用 WSL `/infer`，但只打印 `control_target`，不会真正控制机器人。

### Step D：接你负责的三个真实连接点

你需要在 `run_isaac_closed_loop.py` 里完成：

1. `get_camera_rgb_from_isaac()`：返回 `np.uint8 [H, W, 3]` RGB。
2. `get_robot_proprio_as_d324()`：返回 `np.float32 [324]`。
3. `apply_action_to_robot(target, mode)`：把 `IsaacControlTarget` 发送给真实 articulation。

完成后仍先用 WSL dummy 服务跑 `--mode print`，确认图像编码、proprio 维度和 action adapter 不报错。

### Step E：切真实 Stage-2

只有在 Step D 完成后再切真实模型：

```bash
cd /path/to/workspace/Dex

DEX_RUNTIME_MODE=stage2 \
DEX_RUNTIME_CHECKPOINT=/path/to/checkpoint_epoch_x.pth \
DEX_RUNTIME_CONFIG=dex_runtime/infra/configs/server.yaml \
uvicorn dex_runtime.infra.server.app:app --host 0.0.0.0 --port 8000
```

真实模型模式要求：

- `/encode_demo` 传真实 `demo_path`。
- `/infer` 必须传 `image_b64`。
- `proprio` 必须是 D324。

先跑 `--mode print`，只打印真实模型 action；确认没有 NaN/Inf、shape 是 `[50,324]` 后，再实现真实执行。

## 4. API 摘要

### `/health`

检查服务状态、runner 类型、action 契约。

### `/encode_demo`

episode 开始时调用一次。dummy 模式只设置缓存；stage2 模式会读取 demo 并缓存 `z_intent`。

### `/infer`

每个控制周期调用。请求核心字段：

- `robot_id`: 机器人 ID，如 `hand12`。
- `platform_id`: 调用平台，如 `isaac_sim`。
- `step`: 当前控制步。
- `proprio`: D324 本体状态。
- `image_b64`: JPEG/base64 RGB 图像；dummy 可省略，stage2 必须提供。

返回：

- `action_space=mano_d324`
- `normalized=false`
- `action_shape=[50,324]`
- `action`: 反归一化 action chunk。

## 5. 常见错误

### `ModuleNotFoundError: No module named fastapi`

当前 conda 环境没安装服务依赖：

```bash
pip install -r dex_runtime/requirements.txt
```

### Windows 客户端报 `proprio must have shape [324]`

Windows 端代码已经固定要求 D324，不要用 `[0] * 24` 测 `WSLModelClient.infer()`。

### stage2 报 `requires image_b64/image_rgb`

真实模型需要相机图像。先实现 `get_camera_rgb_from_isaac()`，或者继续用 dummy runner 调通信。

### Windows 访问不了 WSL

WSL 内：

```bash
hostname -I
```

Windows 用 `http://WSL_IP:8000` 替代 `localhost`。
