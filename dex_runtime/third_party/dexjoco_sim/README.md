# dexjoco

本目录包含 DexJoCo 的核心运行包：MuJoCo 仿真环境、任务配置、演示数据录制与回放工具，以及用于策略 rollout 的 OpenPI 评测客户端。

在 `dex_runtime` 中，这份代码以 vendored 方式随仓库一起使用。Windows 本地仿真建议优先阅读：

```text
dex_runtime/windows_local/DEXJOCO_SIMULATION_GUIDE.md
```

## 包结构

| 路径 | 说明 |
| --- | --- |
| `dexjoco/tasks/` | 任务配置类与任务专属环境构造逻辑。 |
| `dexjoco/sim/` | MuJoCo 仿真封装、控制器和 XML/mesh 资源。 |
| `dexjoco/data/` | Zarr episode 存储、视频写入、深度图采集和 replay 工具。 |
| `dexjoco_openpi_client/` | DexJoCo 侧的 OpenPI 评测客户端。 |
| `openpi_client/` | OpenPI policy server 客户端和运行时辅助模块。 |
| `configs/` | `rand_obj`、`rand_full`、`multi_task`、`ipad_reasoning` 评测配置。 |

## 安装

如果只在本仓库中跑 Windows 本地 DexJoCo 仿真，使用仓库根目录的安装脚本：

```powershell
cd D:\code\Dex
powershell -ExecutionPolicy Bypass -File .\dex_runtime\windows_local\setup_env.ps1
```

该脚本会把本目录以 editable 方式安装到 `D:\conda_envs\dexjoco`。

如果单独使用原始 DexJoCo 项目，可在项目根目录创建 conda 环境：

```bash
conda env create -f environment-dexjoco.yaml
conda activate dexjoco
```

## 安装验证

交互式环境测试：

```bash
python scripts/test_envs.py
```

EGL 离屏渲染测试：

```bash
python scripts/test_headless_envs.py
```

这两个脚本会遍历已注册的 DexJoCo 任务配置，并用零动作 step 每个环境。headless 测试会把渲染视频写入 `test_headless_videos/`。

已注册任务名：

```text
bimanual_assembly
bimanual_hanoi
bimanual_microwave_cook
bimanual_photograph
bimanual_unlock_ipad
click_mouse
fold_glasses
hammer_nail
pick_bucket
pinch_tongs
water_plant
```

## 探索环境与采集演示

交互式遥操作采集：

```bash
python scripts/record_demos_zarr.py --exp_name water_plant
```

`--exp_name` 必须是已注册任务名。交互式采集会打开 MuJoCo viewer，并使用对应任务的 teleoperation wrapper。

回放已采集演示：

```bash
python scripts/replay_demos_zarr.py \
  --exp_name=water_plant \
  --input_dir=./demos \
  --out_dir=./replay_output \
  --randomize=True \
  --restore_state=True
```

Replay 会读取包含 `replay.zarr` 的输入目录，尽量恢复记录下来的初始桌面高度和物体位姿，执行保存的动作序列，并把回放后的 Zarr episode 与视频写到输出目录。开启 `--randomize=True` 时，可以使用预设相机、光照和纹理随机化生成 `rand_full` 视觉变体。

常用 replay 参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--exp_name` | `water_plant` | 选择用于 replay 的任务。 |
| `--input_dir` | `./` | 包含 demo 文件夹和 `replay.zarr` 的输入目录。 |
| `--out_dir` | `./replay_output` | replay 后的 Zarr episode 和视频输出目录。 |
| `--randomize` | `True` | 开启 replay-time `rand_full` 视觉随机化。 |
| `--restore_state` | `True` | 可用时从记录的 `state[0]` 恢复桌面高度与物体位姿。 |
| `--save_failed` | `False` | 即使环境未报告 success，也保存 replay 输出。 |
| `--save_depth` | `False` | 在 RGB 视频之外保存 depth 数组和 depth 视频。 |

## Headless 模式

Linux 离屏渲染通常设置 EGL：

```bash
export MUJOCO_GL=egl
```

构造 headless 环境时使用：

```python
TaskConfig.get_environment(policy_mode=True, render_mode="rgb_array", ...)
```

常用环境构造参数：

| 参数 | 说明 |
| --- | --- |
| `policy_mode=True` | 使用 policy action 接口，并关闭交互式遥操作。 |
| `render_mode="rgb_array"` | 启用离屏图像观测，用于自动评测。 |
| `render_mode="human"` | 打开交互式 MuJoCo viewer。 |
| `randomize=True` | 开启 `rand_full` 评测使用的视觉随机化。 |
| `randomize_dynamics=True` | 任务支持时开启动力学随机化。 |
| `seed=<int>` | 设置任务环境随机种子。 |

Windows 本地 `dex_runtime.windows_local.run_eval` 会在 `rgb_array` 下自动设置适合 Windows 的 MuJoCo GL 默认值。

## 策略评测

`dexjoco_openpi_client` 提供 DexJoCo 侧的 OpenPI policy 评测客户端。它会把 DexJoCo 的观测和动作适配到 OpenPI WebSocket policy 接口，包括相机映射、图像 resize、prompt 注入、state 切片，以及 rotation-vector/quaternion 动作转换。

### Rand Obj

该设置用于评测单任务策略，并随机化物体位置和桌面高度。

启动 policy server：

```bash
cd openpi
conda activate openpi
python scripts/serve_policy.py --port=8000 policy:checkpoint \
  --policy.config water_plant \
  --policy.dir ../checkpoints/pi05_ckpts/water_plant/<exp_name>/<step>
```

评测 policy：

```bash
conda activate dexjoco
dexjoco-openpi-eval \
  --config=./configs/rand_obj/water_plant.yaml \
  --seed=0 \
  --port=8000
```

配置示例：

```yaml
env_name: water_plant
camera_mapping:
  base: front
  wrist: wrist
prompt: "Grasp the watering can and apply water to the plant."
robot_type: single_arm
```

### Rand Full

该设置会同时随机化物体位置、桌面高度、相机位姿、光照和桌面纹理。

启动 policy server 时使用匹配的 `rand_full` policy config 和 checkpoint，例如 `water_plant_rand_full`。

评测：

```bash
dexjoco-openpi-eval \
  --config=./configs/rand_full/bimanual_microwave_cook.yaml \
  --seed=0 \
  --port=8000 \
  --rand-full
```

配置示例：

```yaml
env_name: water_plant
camera_mapping:
  base: random_camera
  wrist: wrist
prompt: "Grasp the watering can and apply water to the plant."
robot_type: single_arm
```

### Multi-Task

该设置用于评测在 DexJoCo 任务集合上联合训练的策略，观测和 state 表示是统一的。

单臂任务需要传 `--pad-state-dim46`，把 state 补齐到 multi-task 训练数据使用的 46 维双臂布局：

```bash
dexjoco-openpi-eval \
  --config=./configs/multi_task/water_plant.yaml \
  --seed=0 \
  --port=8000 \
  --pad-state-dim46
```

Multi-task 配置使用统一观测布局。对于单臂任务，`wrist_left` 和 `wrist_right` 都会映射到环境中的同一个 `wrist` 相机。

```yaml
env_name: water_plant
camera_mapping:
  base: front
  wrist_left: wrist
  wrist_right: wrist
prompt: "Grasp the watering can and apply water to the plant."
robot_type: single_arm
```

### iPad Reasoning

该设置用于评测语言条件下的 iPad 解锁行为，prompt 可以包含数字、英文单词或算术表达式。

评测时建议用 `--output` 区分不同 prompt 和 password 配置：

```bash
dexjoco-openpi-eval \
  --config=./configs/ipad_reasoning/2+2.yaml \
  --seed=0 \
  --port=8000 \
  --output=./outputs/simulation/ipad_reasoning_2_plus_2_seed0
```

配置示例：

```yaml
env_name: bimanual_unlock_ipad
camera_mapping:
  base: ego
  wrist_left: wrist_left
  wrist_right: wrist_right
prompt:
  "Grasp the iPad and enter the result of 2+2 as the password to unlock the
  device."
password: [4]
robot_type: dual_arm
```

`password` 只由 iPad unlock 环境使用。

## 评测输出与配置目录

评测视频和 success-rate 标记文件默认写入 `outputs/simulation/`。使用 `--output` 可以指定其他目录。

评测配置位于：

```text
configs/rand_obj/
configs/rand_full/
configs/multi_task/
configs/ipad_reasoning/
```

每个配置定义 DexJoCo 任务、相机映射、语言 prompt 和机器人布局。单臂配置使用 `robot_type: single_arm`，包含 `base` 相机和一个 wrist 相机；双臂配置使用 `robot_type: dual_arm`，包含 `base`、`wrist_left` 和 `wrist_right`。

`dexjoco-openpi-eval` 常用参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--config PATH` | 必填 | 评测 YAML，位于支持的 `configs/` 子目录下。 |
| `--seed INT` | `0` | NumPy 和 Python random 的随机种子。 |
| `--rand-full` | `False` | 开启 `rand_full` 视觉随机化。 |
| `--randomize-dynamics` | `False` | 开启动力学随机化。 |
| `--port INT` | `8000` | OpenPI WebSocket policy server 端口。 |
| `--host HOST` | `0.0.0.0` | OpenPI WebSocket client 使用的 host。 |
| `--output PATH` | 自动生成 | 视频与 success-rate 标记文件输出目录。 |
| `--render-mode {rgb_array,human}` | `rgb_array` | DexJoCo 渲染模式。 |
| `--replan-ratio FLOAT` | `0.8` | 执行多少比例的 OpenPI action horizon 后重新请求 action chunk。 |
| `--episodes INT` | `50` | 要运行的评测 episode 数。 |
| `--pad-state-dim46` | `False` | 为 multi-task 兼容性将 policy state 补齐到 46 维。 |
| `--record-pressed-digits BOOL` | 任务相关 | 控制是否在 episode 输出名中记录 iPad 输入数字。 |

## 致谢

- 本仿真栈最初基于 [Kevin Zakka](https://kzakka.com/) 的工作构建。
- DexJoCo 环境在该 Gymnasium 基础上进行了适配与扩展。

## 许可证

DexJoCo 自有代码使用 MIT License。`dexjoco/sim/envs/xmls` 下随包分发的第三方机器人和手部资源保留各自的许可证条款。
