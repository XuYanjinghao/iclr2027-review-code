# DexJoCo 双端运行时桥接指南

这部分代码专门服务 DexJoCo benchmark 的闭环验证：Windows 端跑 DexJoCo 仿真，WSL 端只跑模型推理。

如果你只是想先跑起来，建议先看最小版入口：`dex_runtime/remote_bridge/dexjoco/QUICKSTART.md`。本文件保留更完整的参数说明、备用入口和排错信息。

如果要把 action chunk / action buffer 放到 WSL 端维护，请看 Windows 端改造说明：`dex_runtime/remote_bridge/dexjoco/WINDOWS_ACT_INTEGRATION.md`。旧 `/infer` 接口仍保留为兼容路径，新推荐接口是 `/act` + `/observe`。

完整双端对接契约见 `dex_runtime/remote_bridge/dexjoco/INTEGRATION_PROTOCOL.md`。如果 Windows 端代码在另一个仓库，优先把这份协议作为双方实现依据。

## 1. WSL 端启动模型服务

这一步只在 WSL 端运行，作用是把训练好的模型启动成一个 HTTP 服务。Windows 端不会直接加载模型，只会通过 `http://localhost:8000` 调用这个服务。

在项目根目录启动：

```bash
DEX_RUNTIME_CONFIG=dex_runtime/infra/configs/dexjoco_v2_stage2.yaml \
uvicorn dex_runtime.infra.server.app:app --host 0.0.0.0 --port 8000
```

这条命令可以这样理解：

- `DEX_RUNTIME_CONFIG=...`：告诉 WSL 服务使用哪份 bridge 配置。配置里会写 runner 类型、checkpoint 路径、动作维度、视觉输入路线等。
- `uvicorn dex_runtime.infra.server.app:app`：启动本仓库里的 FastAPI 服务。
- `--host 0.0.0.0`：允许 Windows 端通过 WSL 网络访问这个服务。
- `--port 8000`：服务端口。Windows 命令里的 `-BaseUrl` 必须和这里对应。

该配置默认加载：

```text
/path/to/workspace/checkpoints/v2_stage2/checkpoint_epoch_3.pth
```

也可以用 `DEX_RUNTIME_CHECKPOINT=/path/to/checkpoint.pth` 覆盖。

启动成功后，WSL 端应该能看到类似下面的日志：

```text
Application startup complete.
Uvicorn running on http://0.0.0.0:8000
```

如果 Windows 端随后访问成功，WSL 日志里还会出现：

```text
GET /health HTTP/1.1" 200 OK
POST /reset_episode HTTP/1.1" 200 OK
```

## 2. Windows 端推荐入口

如果 Windows 端仓库已经完成适配，优先使用 Windows 仓库里的评测脚本，而不是本目录下的通用骨架命令。

当前推荐入口：

```powershell
cd D:\isaac_lab_windows

.\run_dexjoco_wsl_eval.ps1 `
  -Config ".\Dexjoco\configs\rand_obj\water_plant.yaml" `
  -BaseUrl "http://localhost:8000" `
  -DemoPath "/path/to/workspace/processed_data_384/DexJoCo-Datasets-LeRobot-converted" `
  -Mode infer `
  -Episodes 1 `
  -ExecHorizon 4
```

PowerShell 里每行末尾的反引号 `` ` `` 是“这一条命令还没结束，下一行继续”的意思。它必须是行尾最后一个字符，后面不要加空格。觉得麻烦的话，也可以把命令写成一行：

```powershell
.\run_dexjoco_wsl_eval.ps1 -Config ".\Dexjoco\configs\rand_obj\water_plant.yaml" -BaseUrl "http://localhost:8000" -DemoPath "/path/to/workspace/processed_data_384/DexJoCo-Datasets-LeRobot-converted" -Mode infer -Episodes 1 -ExecHorizon 4
```

参数含义简表：

- `-Config`：Windows 端 DexJoCo 环境配置，决定跑哪个任务、物体、场景等。
- `-BaseUrl`：WSL 端推理服务地址，默认就是 `http://localhost:8000`。
- `-DemoPath`：WSL 端用来编码 demo intent 的数据目录，必须是 Linux 路径。
- `-Mode print`：只打印 WSL 返回的动作形状和数值范围，用来检查两端协议是否通。
- `-Mode infer`：真正执行模型动作，进入闭环仿真验证。
- `-Episodes`：跑多少个 episode。
- `-MaxStepsPerEpisode`：最多跑多少个环境 step，联调时可以设成 `1`，避免一出错就跑很久。
- `-ExecHorizon`：每次模型返回一段动作序列时，Windows 实际执行多少步后重新请求。当前推荐先用 `4`。
- `-NoVideo`：不保存视频，联调更快，也能先排除视频编码相关问题。

推荐联调顺序：

1. WSL 端先启动服务。

```bash
DEX_RUNTIME_CONFIG=dex_runtime/infra/configs/dexjoco_v2_stage2.yaml \
uvicorn dex_runtime.infra.server.app:app --host 0.0.0.0 --port 8000
```

保持这个 WSL 终端不要关闭。Windows 端后续所有请求都会打到这个服务。

2. Windows 端先 dry-run，只检查本地配置和脚本入口。

这一步不跑 episode，所以不会真的进仿真，也不会请求模型动作。它主要用于确认 PowerShell 脚本、conda 环境、参数解析没有问题。

```powershell
.\run_dexjoco_wsl_eval.ps1 -Episodes 0 -NoVideo
```

3. 用 `print` 模式联通 WSL，但尽量只跑 1 步，先不长时间执行模型动作。

这一步会访问 WSL 的 `/health`、`/reset_episode`、`/encode_demo`、`/infer`，并打印模型输出的 action chunk。因为 `-MaxStepsPerEpisode 1`，它只走 1 个环境 step，适合第一次端到端联通测试。

```powershell
.\run_dexjoco_wsl_eval.ps1 `
  -Mode print `
  -Episodes 1 `
  -MaxStepsPerEpisode 1 `
  -NoVideo
```

看到类似下面的输出就说明链路已经正常：

```text
WSL health: {'status': 'ok', ...}
WSL reset: {'status': 'ok', ...}
WSL encode_demo: {'status': 'ok', ..., 'z_intent_ready': True}
step=0 mode=print d324_chunk=(50, 324) ...
target env_action_shape=(22,) d324_action_shape=(324,)
Stopped at max_steps_per_episode=1
```

这里的 `Success rate: 0/1` 不代表联调失败。因为 `print` 模式加上只跑 1 步，本来就不是为了完成任务，只是检查通信、demo 编码、动作维度是否正确。

4. 最后用 `infer` 真正闭环验证。

这一步会把模型输出转换成 DexJoCo 环境动作并执行。只有这一步的 success rate 才开始有任务成功率意义。

```powershell
.\run_dexjoco_wsl_eval.ps1 `
  -Mode infer `
  -Episodes 1 `
  -ExecHorizon 4
```

如果这条命令可以跑完，但成功率还是 `0/1`，说明链路已经能闭环，接下来要排查的是模型效果、动作映射、任务配置、初始状态或 episode 长度，而不是 HTTP 连接问题。

注意：

- `DemoPath` 必须是 WSL 端能访问的 Linux 路径，不能传 Windows `D:\...` 路径。
- 如果 WSL v2 配置要求 `visual_features_b64`，但 Windows 端只传 RGB，WSL 会明确报错。此时需要把 WSL v2 配置切到 raw RGB/V-JEPA 在线编码路线，或让 Windows 端提供预计算视觉特征。

## 3. 通用备用入口

下面的命令只作为备用骨架：当 Windows 仓库没有自己的 DexJoCo 评测脚本时，才使用本仓库的 `dex_runtime.remote_bridge.dexjoco.run_closed_loop`。

先不接真实 DexJoCo 环境，只检查 HTTP 链路和 action shape：

```powershell
python -m dex_runtime.remote_bridge.dexjoco.run_closed_loop `
  --base-url http://localhost:8000 `
  --demo-path /path/to/workspace/processed_data_384/DexJoCo-Datasets-LeRobot-converted `
  --mode print `
  --dry-run `
  --max-steps 1
```

如果要用通用骨架接入 DexJoCo 环境，需要给脚本传一个环境工厂：

```powershell
python -m dex_runtime.remote_bridge.dexjoco.run_closed_loop `
  --base-url http://localhost:8000 `
  --env-factory your_dexjoco_pkg.envs:create_env `
  --env-kwargs "{\"task_id\":\"bimanual_hanoi\"}" `
  --demo-path /path/to/workspace/processed_data_384/DexJoCo-Datasets-LeRobot-converted `
  --task-id bimanual_hanoi `
  --mode infer
```

环境对象建议提供：

- `reset(task_id=..., episode_id=...)`
- `get_proprio_d324()`：返回 324 维 absolute D324 state
- `get_rgb()` 或 `render_rgb()`：返回 `uint8 [H,W,3]`
- `step(action)`：执行 adapter 输出的动作
- 可选 `is_done()`、`get_metrics()`

## 4. 动作格式

默认 `--action-format d324`，也就是把模型输出的 D324 交给环境或你的下游 adapter。

如果 DexJoCo 环境需要源 raw action：

- `raw22`：单手 `[wrist_pos(3), wrist_rotvec(3), allegro_qpos16]`
- `raw44`：`right_raw22 + left_raw22`，与 DexJoCo/OpenPI 双臂 raw action 顺序一致

`raw22/raw44` 需要给 `DexJoCoActionAdapter` 注入 `hand_joint_mapper(side, d162)`，因为训练数据中的 D162 是 Allegro FK 打包后的表示，反推出 qpos16 是 IK/拟合问题，不应该在默认代码里硬猜。

## 5. v2 视觉输入注意事项

当前 v2 配置是 V-JEPA precomputed 特征路线。在线仿真时有两种选择：

- Windows 端直接发送 `visual_features_b64`，WSL runner 直接用特征。
- 或把 v2 配置切到 raw-video V-JEPA，并提供本地 `repo_path`/`weights_path`，让 WSL 端从 RGB 在线编码。

如果只发送 `image_b64`，但配置仍是 precomputed 特征路线，runner 会明确报错，避免误把 RGB 当特征使用。

## 6. 常见错误：`/encode_demo` 返回 400

如果 WSL 日志出现类似：

```text
警告: 加载样本失败 ... 缺少离线 V-JEPA 特征缓存:
.../processed_data_384/DexJoCo-Datasets-LeRobot-converted/vjepa_feature_cache/pooled/...
POST /encode_demo HTTP/1.1" 400 Bad Request
```

这不是 Windows 脚本没连上 WSL。`/health` 和 `/reset_episode` 已经成功，真正失败点是 `/encode_demo`：当前 WSL 配置要求从 `DemoPath` 下读取离线 V-JEPA cache，但该目录还没有生成 cache。

Windows 端看到的中文乱码只是错误消息解码问题，本质错误就是上面的“缺少离线 V-JEPA 特征缓存”。

可选解决方案有两种。

### 方案 A：先走 raw-video 在线编码路线

如果 Windows 端当前只发送 RGB，建议先用这个配置启动 WSL：

```bash
DEX_RUNTIME_CONFIG=dex_runtime/infra/configs/dexjoco_v2_stage2_raw_video.yaml \
uvicorn dex_runtime.infra.server.app:app --host 0.0.0.0 --port 8000
```

这条路线会在 WSL 端在线调用 V-JEPA，从 RGB 抽视觉特征。它更适合先联通整条链路，但会更慢、更吃显存。

### 方案 B：生成 DexJoCo 离线 V-JEPA cache

如果要继续使用默认的 `dex_runtime/infra/configs/dexjoco_v2_stage2.yaml`，需要先生成 cache。

先 dry-run 检查将写入哪些路径：

```bash
python scripts/precompute_vjepa_features.py \
  --config infer/configs/dexjoco_vjepa_precompute.yaml \
  --dry-run \
  --max-samples 3
```

确认路径指向：

```text
/path/to/workspace/processed_data_384/DexJoCo-Datasets-LeRobot-converted/vjepa_feature_cache/pooled/...
```

再正式生成。第一次建议只跑 `val`，因为 `/encode_demo` 默认从 val split 取样：

```bash
python scripts/precompute_vjepa_features.py \
  --config infer/configs/dexjoco_vjepa_precompute.yaml \
  --resume-from-missing
```

生成完成后，再用默认配置启动 WSL：

```bash
DEX_RUNTIME_CONFIG=dex_runtime/infra/configs/dexjoco_v2_stage2.yaml \
uvicorn dex_runtime.infra.server.app:app --host 0.0.0.0 --port 8000
```

注意：即使 demo cache 生成好了，如果 Windows 端 `/infer` 仍只传 RGB，而 WSL 仍用默认 precomputed 配置，后续 `/infer` 仍会要求 `visual_features_b64`。因此：

- Windows 只传 RGB：用方案 A 的 raw-video 配置。
- Windows 能传 V-JEPA 特征：用方案 B 的 precomputed 配置。
