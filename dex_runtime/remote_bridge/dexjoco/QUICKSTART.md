# DexJoCo 快速开始

这个文件只保留最小运行流程。想看完整协议、参数含义和错误排查，再看 `dex_runtime/remote_bridge/dexjoco/README.md`。

如果 Windows 端已经适配新的 WSL action buffer，请优先看 `dex_runtime/remote_bridge/dexjoco/WINDOWS_ACT_INTEGRATION.md`，使用 `/act` + `/observe` 路线。下面的命令仍以兼容的旧 `/infer` 路线为主。

## 0. 先确认两件事

- Windows 端跑 DexJoCo 仿真。
- WSL 端只跑模型推理服务。

默认模型权重来自：

```text
/path/to/workspace/checkpoints/v2_stage2/checkpoint_epoch_3.pth
```

默认 demo 数据目录是：

```text
/path/to/workspace/processed_data_384/DexJoCo-Datasets-LeRobot-converted
```

## 1. WSL 端启动模型服务

在 WSL 的项目根目录运行：

```bash
DEX_RUNTIME_CONFIG=dex_runtime/infra/configs/dexjoco_v2_stage2.yaml \
uvicorn dex_runtime.infra.server.app:app --host 0.0.0.0 --port 8000
```

这个终端不要关。看到下面这类输出就说明服务启动了：

```text
Application startup complete.
Uvicorn running on http://0.0.0.0:8000
```

## 2. Windows 端先做最小联通测试

在 Windows PowerShell 里运行：

```powershell
cd D:\isaac_lab_windows

.\run_dexjoco_wsl_eval.ps1 `
  -Mode print `
  -Episodes 1 `
  -MaxStepsPerEpisode 1 `
  -NoVideo
```

这一步只检查链路，不看任务成功率。看到类似下面的输出就是正常：

```text
WSL health: {'status': 'ok', ...}
WSL encode_demo: {'status': 'ok', ..., 'z_intent_ready': True}
step=0 mode=print d324_chunk=(50, 324) ...
target env_action_shape=(22,) d324_action_shape=(324,)
```

这里即使出现 `Success rate: 0/1` 也没关系，因为只跑了 1 步，本来不是为了完成任务。

## 3. Windows 端跑一个短的真实闭环

确认上一步正常后，先跑一个有步数上限的 `infer`：

```powershell
.\run_dexjoco_wsl_eval.ps1 `
  -Mode infer `
  -Episodes 1 `
  -ExecHorizon 4 `
  -MaxStepsPerEpisode 20 `
  -NoVideo
```

这一步会真的把模型动作执行到 DexJoCo 环境里。`-MaxStepsPerEpisode 20` 是为了避免第一次测试时 episode 太长，看起来像 Windows 没反应。

如果 WSL 端持续打印下面这种日志，说明 Windows 正在请求模型动作，WSL 推理是正常的：

```text
POST /infer HTTP/1.1" 200 OK
POST /infer HTTP/1.1" 200 OK
```

## 4. 跑完整 episode

短闭环能正常结束后，再去掉步数限制：

```powershell
.\run_dexjoco_wsl_eval.ps1 `
  -Mode infer `
  -Episodes 1 `
  -ExecHorizon 4 `
  -NoVideo
```

如果这一步 Windows 端长时间没有新输出，但 WSL 端一直有 `/infer 200 OK`，通常表示仿真还在跑，并不是断连。

## 5. 最常见问题

如果 `/encode_demo` 报错缺少 V-JEPA cache，先改用 raw-video 配置启动 WSL：

```bash
DEX_RUNTIME_CONFIG=dex_runtime/infra/configs/dexjoco_v2_stage2_raw_video.yaml \
uvicorn dex_runtime.infra.server.app:app --host 0.0.0.0 --port 8000
```

如果 Windows 看起来没反应，优先加上：

```powershell
-MaxStepsPerEpisode 20
```

如果要换 DexJoCo 任务，显式传 `-Config`：

```powershell
.\run_dexjoco_wsl_eval.ps1 `
  -Config ".\Dexjoco\configs\rand_obj\water_plant.yaml" `
  -Mode infer `
  -Episodes 1 `
  -ExecHorizon 4 `
  -MaxStepsPerEpisode 20 `
  -NoVideo
```

## 6. 接入自己的 MuJoCo/DexJoCo 环境

如果你使用 Windows 端已经写好的 `run_dexjoco_wsl_eval.ps1`，通常不需要自己传 `--env-factory`，因为 Windows 端脚本已经负责创建 DexJoCo 环境、取观测、调用 WSL、执行动作。

只有在你想直接使用本仓库的通用闭环脚本时，才需要自己提供一个环境工厂。这个脚本应该在能访问 MuJoCo/DexJoCo 环境的一端运行，通常就是 Windows 端。

最小命令如下：

```powershell
python -m dex_runtime.remote_bridge.dexjoco.run_closed_loop `
  --base-url http://localhost:8000 `
  --env-factory your_mujoco_bridge:create_env `
  --env-kwargs "{\"task_id\":\"water_plant\"}" `
  --demo-path /path/to/workspace/processed_data_384/DexJoCo-Datasets-LeRobot-converted `
  --task-id water_plant `
  --mode infer `
  --max-steps 20
```

`--env-factory your_mujoco_bridge:create_env` 的意思是：Python 会导入 `your_mujoco_bridge.py`，然后调用里面的 `create_env(...)` 函数。

你的 `your_mujoco_bridge.py` 至少要提供一个这样的包装器：

```python
import numpy as np


class MyMuJoCoEnv:
    def __init__(self, task_id: str):
        self.task_id = task_id
        self.done = False
        self.last_obs = None
        # 在这里创建真实的 MuJoCo/DexJoCo 环境。

    def reset(self, task_id=None, episode_id=None):
        # 重置 MuJoCo/DexJoCo 环境。
        # 如果底层 reset 返回 obs，可以存在 self.last_obs。
        self.done = False
        return self.last_obs

    def get_proprio_d324(self):
        # 返回模型训练时使用的 324 维 absolute D324 状态。
        # 这里不能随便塞 MuJoCo qpos，必须和训练数据里的 D324 定义一致。
        return np.zeros(324, dtype=np.float32)

    def get_rgb(self):
        # 如果 WSL 使用 raw-video 配置，这里返回 uint8 [H, W, 3] 图像。
        # 如果你的 WSL 配置只吃预计算 visual_features，可以先返回 None。
        return None

    def step(self, action):
        # 默认 action 是模型输出的 D324 单步动作，shape 为 [324]。
        # 你需要在这里把 D324 转成 MuJoCo/DexJoCo 实际控制量，然后调用底层 env.step。
        self.last_obs = None
        return self.last_obs

    def is_done(self):
        return bool(self.done)

    def get_metrics(self):
        return {}


def create_env(task_id="water_plant"):
    return MyMuJoCoEnv(task_id=task_id)
```

最重要的是两个转换：

- 观测转换：`get_proprio_d324()` 必须返回训练时同定义的 324 维 D324 状态。
- 动作转换：`step(action)` 收到的是 324 维 D324 动作，你要把它转换成 MuJoCo 实际可执行的控制量。

如果你的 MuJoCo 环境本身直接吃 324 维 D324，那就可以直接在 `step()` 里传下去。

如果你的 MuJoCo 环境吃的是 benchmark 原生的 22 维或 44 维动作，不建议直接用这个通用脚本硬跑。因为 D324 到 Allegro qpos16 的转换需要你自己的 IK/拟合或关节映射函数。更稳的做法是在 Windows 端专用脚本里完成动作 adapter，或者写一个自定义 runner，显式给 `DexJoCoActionAdapter` 注入 `hand_joint_mapper`。
