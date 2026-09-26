# DexJoCo Windows 本地仿真操作指南

本文档面向 `dex_runtime` 内的 Windows 本地 DexJoCo 仿真流程。重点是说明本地入口、环境安装、任务/模式/参数，以及两类常用运行方式：本地策略闭环和 converted 数据回放。

## 1. 运行结构

当前推荐路径是：

```text
D:\code\Dex
  dex_runtime/
    windows_local/
      setup_env.ps1          安装 Windows DexJoCo conda 环境
      run_windows_local.ps1  PowerShell 包装入口
      run_batch_eval.ps1     无 GUI 的批量正式测试入口
      batch_eval_config.psd1 批量正式测试参数
      run_eval.py            仿真主入口
    infra/configs/           HTTP 服务与动作契约配置
    third_party/dexjoco_sim/
      configs/               DexJoCo 任务配置
      dexjoco/               MuJoCo 环境、任务和资源
      dexjoco_openpi_client/ DexJoCo/OpenPI 观测适配层
  infer/configs/             模型推理与视觉部署配置
```

`run_windows_local.ps1` 是日常入口：Windows 端负责本地启动 DexJoCo 仿真，策略相关的 checkpoint、policy config、stats 和 demo 数据路径通过参数传入。policy config 不再只是提供视觉权重路径，它会同时选择训练时的 actor 结构、动作生成空间以及仿真输入方式。只验证仿真环境时可以用 `zero` 或 `sine` 模式，它们不需要 checkpoint。

## 2. 安装环境

在仓库根目录运行：

```powershell
cd D:\code\Dex
powershell -ExecutionPolicy Bypass -File .\dex_runtime\windows_local\setup_env.ps1
```

默认安装到：

```text
D:\conda_envs\dexjoco
```

如果要安装 CPU 版 PyTorch：

```powershell
powershell -ExecutionPolicy Bypass -File .\dex_runtime\windows_local\setup_env.ps1 -CpuTorch
```

安装完成后可验证 import：

```powershell
conda run --no-capture-output -p D:\conda_envs\dexjoco python -c "import dex_runtime, dexjoco, dexjoco_openpi_client, openpi_client, torch; print(dexjoco.__file__); print(torch.__version__)"
```

确认 `dexjoco.__file__` 指向仓库内的：

```text
D:\code\Dex\dex_runtime\third_party\dexjoco_sim\...
```

## 3. 参数说明

任务配置位于：

```text
dex_runtime\third_party\dexjoco_sim\configs\
  rand_obj\
  rand_full\
  multi_task\
  ipad_reasoning\
```

常用任务名包括：

```text
water_plant
pinch_tongs
pick_bucket
hammer_nail
fold_glasses
click_mouse
bimanual_assembly
bimanual_hanoi
bimanual_microwave_cook
bimanual_photograph
bimanual_unlock_ipad
```

常用模式：

| 模式 | 是否需要策略 | 是否执行动作 | 用途 |
| --- | --- | --- | --- |
| `zero` | 否 | 执行全零动作 | 验证环境能启动和 step。 |
| `sine` | 否 | 执行小幅正弦动作 | 验证动作通路会动。 |
| `print` | 是 | 不执行策略动作，只 stay | 旧 `/infer` 路线 shape 检查。 |
| `infer` | 是 | 执行策略动作 | 旧 `/infer` 路线闭环。 |
| `act-print` | 是 | 不执行策略动作，只 stay | 新 `/act`/action buffer 路线 shape 检查。 |
| `act-infer` | 是 | 执行策略动作 | 新 `/act`/`/observe` 路线闭环。 |
| `demo-replay` | 否 | 执行 converted D324 动作 | 直接回放 `processed_data`，验证数据转换后的动作大趋势。 |

当前建议优先使用 `act-print`、`act-infer` 和 `demo-replay`。

严格调度路线通过 `--execution-mode` 选择：

| execution-mode | 时间轴与推理语义 |
| --- | --- |
| `legacy` | 保持旧 `/infer`、`/act`、`/observe` 和后置 blend，供历史实验复现。 |
| `auto` | 检查 backend 是否支持可微 flow/decoder；支持时使用 `strict_rtc`，否则使用 `strict_scheduler`。不读取 RTC 训练 metadata。 |
| `strict_scheduler` | policy 20 Hz、controller 50 Hz；按真实 timestamp 重采样，记录 stale/underflow/hold-last/prefetch。 |
| `strict_rtc` | PI 原始 inference-time RTC：指数 overlap soft mask、终点动作误差 VJP、PiGDM velocity correction 和 `beta=5` clipping。现有 baseline checkpoint 可直接使用。 |
| `official_dp` | DexJoCo 官方 DP 离散步协议：异步推理、buffer 低于 0.5 horizon 时重规划、迟到 action 裁剪、重叠 chunk 首旧尾新并对 rotvec 做 SO(3) 插值；推理未完成时执行 `env.stay()`。独立于 strict scheduler/RTC。 |

严格模式使用 `/act_strict` 与 `/observe_strict`，`step` 是 policy step，`sim_step` 是 controller step；中间 controller tick 不创建新的 policy history step。`return_horizon=0` 启用服务端按 latency p95 和 safety margin 推荐的 controller horizon。旧的后置线性 blend 仅作为 `naive_async` baseline，不等价于 RTC。详细字段和论文依据见 `dex_runtime/infra/docs/RTC_RUNTIME.md`。

官方 DP 模式应搭配 `infer/configs/dexjoco_dp_t_native44_official_dp.yaml`，并设置 `return_horizon=1`、`controller_hz=30`、`policy_hz=30`。该 profile 使用 16 次 denoising 和 15 步 action 输出；原有 native DP profile 保持 10 次/8 步不变。

latent-space checkpoint 的 RTC overlap error 在 decoder 输出的 normalized D324 空间计算，VJP 再穿过 decoder 回到 latent flow state。`rtc_execute_horizon` 对应论文中的 policy-space `s`，和 controller 的 `return_horizon` 不是同一个参数；runtime 强制检查 `d <= s <= H-d`。

`strict_rtc` 的 20 Hz→50 Hz 执行使用 zero-order hold：在下一个 policy timestamp 到来前重复当前动作，不做平移/qpos 线性插值，也不做 rotation SLERP。`strict_scheduler` 仍保留插值，作为单独的工程对照基线。

常用参数：

| 参数 | 建议值 | 说明 |
| --- | --- | --- |
| `--config` / `-Config` | `dex_runtime\third_party\dexjoco_sim\configs\rand_obj\water_plant.yaml` | 任务配置。换任务时主要改这个路径。 |
| `--mode` / `-Mode` | `act-print`、`act-infer`、`demo-replay` | 运行模式，见上表。 |
| `--backend` / `-Backend` | `local` | Windows 本地运行时使用 `local`。 |
| `--checkpoint-path` / `-CheckpointPath` | `D:\code\Dex\checkpoints\checkpoint_epoch_3.pth` | 策略 checkpoint。`zero`、`sine`、`demo-replay` 不需要。 |
| `--policy-config` / `-PolicyConfig` | `infer\configs\v2_stage2_direct_state_latent_space_raw_video.yaml` | 策略部署配置；切换该文件即可选择对应训练模型结构。 |
| `--runner-mode` / `-RunnerMode` | `auto` | 默认从 policy config 的 `simulation.runner_mode` 自动解析；命令行显式值优先。 |
| `--stats-path` / `-StatsPath` | 默认留空，使用 policy config | 当前 `v2_stage2_direct_state_latent_space_raw_video.yaml` 继承 `dataset\action_normalizer_absolute_quantile.json`，会按 absolute D324 解码。只有 checkpoint 确实按 relative stats 训练时才显式覆盖。 |
| `--trust-legacy-checkpoint-normalizer` / `-TrustLegacyCheckpointNormalizer` | 默认关闭 | 仅用于临时加载缺少 `action_normalizer` metadata 的旧 checkpoint；必须先确认该 checkpoint 训练时使用的 stats 与当前 policy config 一致。 |
| `--allow-mismatched-checkpoint-normalizer` / `-AllowMismatchedCheckpointNormalizer` | 默认关闭，仅限短诊断 | 临时忽略 checkpoint 与 runtime stats 的 SHA256 差异；representation、normalization 和其他语义仍严格校验。动作尺度可能错误。 |
| `--demo-path` / `-DemoPath` | `D:\code\processed_data` | converted demo 根目录或任务目录。 |
| `--episodes` / `-Episodes` | `1` 起步 | 跑多少个 episode。 |
| `--max-steps-per-episode` / `-MaxStepsPerEpisode` | `1`、`4`、`20` 或 `0` | 首次联调建议设小值；`0` 表示不额外限制。 |
| `--return-horizon` / `-ReturnHorizon` | 严格模式推荐 `0`，legacy 可用 `4`、`12` | `0` 由 strict scheduler 按延迟动态推荐 controller horizon。 |
| `--exec-horizon` / `-ExecHorizon` | `4` | 旧 `/infer` 路线每次执行 chunk 前几步。 |
| `--render-mode` / `-RenderMode` | `rgb_array`、`human` | 离屏评测用 `rgb_array`，交互查看用 `human`。 |
| `--output` / `-Output` | 默认留空 | 默认保存到 `outputs\simulation\<task>_d324_seed<seed>`；显式设置时使用指定目录。 |
| `--no-video` / `-NoVideo` | 联调时开启 | 关闭视频保存，减少编码干扰。 |
| `--visual-mode` / `-VisualMode` | `auto` | 默认由 policy config 解析为 `rgb`；`synthetic` 只用于显式 smoke。 |
| `--rgb-key` / `-RgbKey` | `auto` | 默认由 policy config 解析为 `model`，按模型的 `camera_names` 构造多相机槽位并传 `camera_valid_mask`；`base` 可回到旧的单图调试路径。 |
| `--zero-proprio` / `-ZeroProprio` | 默认关闭 | 推理和 action-buffer observe 时把送入策略的 D324 本体感受向量置零；仿真状态、动作执行和 wrist debug 仍使用真实状态，便于做 proprio ablation。 |
| `--hand-qpos-source` / `-HandQposSource` | `allegro_fk` | 完整评测使用 converter 同款 Allegro FK/D324 映射。 |
| `--dual-arm-hand-mapping` / `-DualArmHandMapping` | `canonical` | 双臂 D324/Raw 左右手映射；`legacy_swapped` 只用于 A/B 复现旧映射。 |
| `--replay-episode-index` / `-ReplayEpisodeIndex` | `0` | `demo-replay` 从 processed_data 中读取哪个 episode。 |
| `--replay-start-frame` / `-ReplayStartFrame` | `0` | `demo-replay` 从 episode 的第几帧开始。 |
| `--replay-frame-stride` / `-ReplayFrameStride` | `1` | `demo-replay` 每隔几帧取一次 D324 target。 |
| `--replay-column` / `-ReplayColumn` | `action` | `demo-replay` 读取 `action` 或 `observation.state`。 |
| `--profile-timing` / `-ProfileTiming` | 按需开启 | 打印观测、推理、动作转换和 env step 耗时。 |
| `--debug-wrist` / `-DebugWrist` | 排查方向时开启 | 打印 D324 wrist 当前值、模型目标值、位移 delta 和相对旋转。 |
| `--debug-wrist-all-hands` / `-DebugWristAllHands` | 排查左右半区时开启 | 同时打印 D324 左右半区，检查模型是否把动作写到另一半区。 |
| `--max-wrist-delta` / `-MaxWristDelta` | `0.03` 起试 | 限制每个 env step 的 wrist 位置/旋转 target 跳变量，用于排查动作过快。 |
| `--max-hand-delta` / `-MaxHandDelta` | `0.15` 起试 | 限制每个 env step 的 Allegro qpos target 跳变量，用于排查手指动作过快。 |
| `--action-interval-ms` | `0` | 执行动作之间的墙钟间隔；`0` 表示不额外等待。 |
| `--action-interpolation-steps` | `1` | 每个模型目标过渡拆分的执行段数；设为 `2` 会插入一个中间绝对位姿。 |

## 4. 按训练结构选择仿真配置

Windows 仿真使用“训练配置 + raw RGB 部署覆盖”的组合配置。部署覆盖只关闭离线 feature/latent cache，并启用仿真 RGB 在线编码；模型结构仍来自被继承的训练配置。当前提供三条正式路线，以及一条用于历史 checkpoint 的兼容路线：

| Policy config | 继承的训练结构 | 动作生成路线 |
| --- | --- | --- |
| `v2_stage2_direct_state_latent_space_raw_video.yaml` | `v2_stage2_direct_state_latent_space.yaml` | direct state + latent-space flow，经 action decoder |
| `v2_stage2_encoded_state_latent_space_raw_video.yaml` | `v2_stage2_encoded_state_latent_space.yaml` | encoded state + latent-space flow，经 action decoder |
| `v2_stage2_direct_state_action_space_raw_video.yaml` | `v2_stage2_direct_state_action_space.yaml` | direct state + normalized D324 action-space flow，绕过 action decoder |
| `v2_stage2_legacy_masked_video_raw_video.yaml` | checkpoint 内嵌的历史结构 | encoded state + masked-video encoder + latent-space flow，经 action decoder |

选择规则如下：

1. `-PolicyConfig` 决定期望的模型结构和仿真输入 profile。
2. checkpoint 内保存的训练 config 决定实际构图，避免后来修改 YAML 导致旧 checkpoint 无法严格加载。
3. runtime 会核对 actor conditioning、proprio conditioning、intent encoder structure 和 action generation space；policy config 与 checkpoint 不匹配时会在执行仿真前报错，不会静默混用。
4. `-RunnerMode`、`-VisualMode`、`-RgbKey` 保持 `auto` 即可；显式传参时命令行优先，适合临时 smoke/A-B。

如果增加新的 Stage-2 训练结构，新增一个很薄的部署 YAML 即可：文件名沿用训练配置基名并追加 `_raw_video`，先继承对应训练配置，再继承 `_v2_stage2_raw_video_override.yaml`。例如：

```yaml
extends:
  - ../../configs/my_stage2_experiment.yaml
  - _v2_stage2_raw_video_override.yaml
```

这样模型字段仍只有训练配置一处是真源，仿真侧不复制模型结构。

## 5. 本地策略测试

### 5.1 可视化评判效果

本地策略链路通常先用 `act-print` 检查策略加载、真实 demo 编码和动作 shape；确认没有 checkpoint、stats、CUDA 或 shape 错误后，再改成 `act-infer` 执行动作。下面给一个完整运行示例，具体任务、模式、步数、渲染和调试参数按第 3 节调整。

conda activate D:\conda_envs\dexjoco

```powershell
powershell -ExecutionPolicy Bypass -File .\dex_runtime\windows_local\run_windows_local.ps1 `
  -Config "dex_runtime\third_party\dexjoco_sim\configs\rand_obj\water_plant.yaml" `
  -Backend local `
  -Mode act-infer `
  -DemoPath "D:\code\DexJoCo-Datasets-LeRobot-converted" `
  -VisualMode rgb `
  -PolicyConfig "infer\configs\v2_stage2_encoded_state_latent_space_REPA_raw_video.yaml" `
  -CheckpointPath "D:\code\v2_stage2_encoded_state_latent_space_REPA_h50_20260804_003014_ema_checkpoint_step_60000\ema_checkpoint_step_60000.pth" `
  -Episodes 1 `
  -RenderMode human `
  -ReturnHorizon 4 `
  -MaxStepsPerEpisode 0 `
  -Seed 0 
```

当前 `D:\code\processed_data` 中只有部分任务可能具备完整真实数据；如果某个任务目录缺 parquet、video 或 meta，需要先补齐数据再做完整评测。

如果 `-DebugWrist` 中看到当前 `z≈1.5` 但模型 target `z≈0.4` 这类大幅下探，先确认实际加载的 `V2Stage2 stats` 是否和该 checkpoint 的训练 stats 一致。absolute checkpoint 应保持默认 stats 为空，让 policy config/checkpoint 加载 `dataset\action_normalizer_absolute_quantile.json`；不要为了这个现象改成 relative stats。

`-TrustLegacyCheckpointNormalizer` 只绕过旧 checkpoint 缺少 `action_normalizer` metadata 的保护，不会绕过 stats 类型校验。若 checkpoint 中已经写入 metadata 但与当前 stats 不一致，仍应停止并重新选择匹配的 checkpoint/stats。

`-AllowMismatchedCheckpointNormalizer` 只绕过已存在 metadata 中的 SHA256
差异，不会绕过 absolute/relative representation、quantile normalization、statistics
version 或 semantic field 校验。启用后会打印 `UNSAFE WARNING`；应先配合
`-Mode act-print -MaxStepsPerEpisode 1` 做诊断。若用于 `act-infer`，建议同时设置
`-MaxWristDelta 0.03 -MaxHandDelta 0.15`，并保持很短的 episode。

`checkpoint_step_5000.pth` 的 checkpoint config 记录为 `future_wrist_target_mode: residual_to_actor`，不能和当前 absolute D324 runtime 混用；即使加 `-TrustLegacyCheckpointNormalizer`，运行时也会拒绝加载。`-RgbKey model` 会把 runtime actor RGB 按 `[first_person, wrist_left, wrist_right, exterior]` 槽位送入，缺失槽位用 `camera_valid_mask=false` 标出。DexJoCo 单臂任务固定使用右臂，因此通用 `wrist` 只进入 `wrist_right`，不会复制到左槽位；若提供独立左右腕相机则优先使用独立图像。HTTP 多相机请求只编码有效槽位的 JPEG，并携带完整 mask 供服务端还原槽位布局。若需要 A/B 复现旧路径，可显式加 `-RgbKey base`。

动作看起来过快时，先用 `-MaxWristDelta 0.03 -MaxHandDelta 0.15` 做短闭环诊断。

如果要做本体感受 ablation，在同一条命令中加 `-ZeroProprio`。该开关只影响送给 policy 的 `proprio` 输入，不会把仿真器内部状态或 D324 target/action 置零。

若要仿真 encoded-state latent-space 或 direct-state action-space checkpoint，只替换上面命令的 `-PolicyConfig` 和匹配的 `-CheckpointPath`，其余自动配置无需修改。启动时会打印类似：

```text
Simulation policy profile: config=... runner=v2_stage2 visual=rgb rgb_key=model
V2Stage2 architecture: actor=direct_proprio_current_image encoder=vjepa2_action_query generation=latent
```

### 5.2 无 GUI 批量正式测试

正式测试使用：

```text
dex_runtime\windows_local\batch_eval_config.psd1  测试参数
dex_runtime\windows_local\run_batch_eval.ps1      批量测试入口
```

测试前编辑 `batch_eval_config.psd1`，至少确认以下字段。`.psd1` 中的路径使用单引号，可直接粘贴包含单反斜线的 Windows 路径，无需转义：

| 配置字段 | 说明 |
| --- | --- |
| `checkpoint_path` | 待测试的检查点权重文件路径或路径数组。多个路径会按配置顺序依次测试。 |
| `policy_config` | `auto` 根据检查点目录选择普通或固定意图分支的 REPA-H50 推理配置；其他模型可显式指定。 |
| `demo_path` | 转换后的 DexJoCo 数据集根目录。 |
| `config_set` | 任务 YAML 所在配置组：`rand_obj`、`rand_full`、`multi_task` 或 `ipad_reasoning`。 |
| `tasks` | 留空时自动识别六个 `randobj_<task>` 单任务检查点；非单任务检查点默认测试全部六项。也可显式指定任务列表。 |
| `runs_per_task` | 每个任务运行的回合数量。 |
| `record_video` | 是否保存离屏渲染视频；正式测试建议保持 `true`。 |
| `output_root` | 批量结果根目录，默认是 `outputs\simulation_batch`。 |

在仓库根目录只需执行一个脚本：

```powershell
cd D:\code\Dex
conda activate D:\conda_envs\dexjoco
powershell -ExecutionPolicy Bypass -File .\dex_runtime\windows_local\run_batch_eval.ps1
```

脚本固定使用 `act-infer` 和 `rgb_array`，因此不会打开 MuJoCo 图形界面。任务按配置文件中的顺序串行运行，当前任务编号、回合进度、策略输出和已完成任务的成功率表会直接显示在当前终端，同时写入日志，无需额外执行进度查看命令。

多个检查点可按以下方式配置。脚本会先检查全部路径和配置，然后逐个模型运行；自动任务模式下，每个单任务模型只运行其目录名对应的任务：

```powershell
checkpoint_path = @(
    'D:\code\模型一目录\ema_checkpoint_step_32000.pth'
    'D:\code\模型二目录\ema_checkpoint_step_48000.pth'
)
```

正式运行前可以只检查自动选择结果，不创建输出目录，也不启动仿真：

```powershell
powershell -ExecutionPolicy Bypass -File .\dex_runtime\windows_local\run_batch_eval.ps1 -ValidateOnly
```

每批结果输出到与 5.1 不同的目录；`batch_name` 留空时自动使用检查点文件的父目录名：

```text
outputs\simulation_batch\<batch_name 或检查点文件父目录名>\
  batch_config.resolved.json
  success_rates.csv
  success_rates.md
  logs\<task>.log
  <task>\episode_results.json
  <task>\episode_00_success\
  <task>\episode_01_failure\
  ...
```

`episode_results.json` 会在每个回合结束后立即更新，因此中途异常退出时也会保留已经完成的回合。`success_rates.md`、`success_rates.csv` 和终端最终汇总会列出每个任务逐回合的“成功、失败……”序列，以及成功次数、实际运行次数和成功率。

一次运行包含多个模型时，结果根目录还会生成 `batch_eval_summary_<运行时间>.csv` 和 `batch_eval_summary_<运行时间>.md`，其中通过 `Model` 列区分各权重的结果。某个模型测试失败不会阻止后续模型继续运行；全部模型测试结束后，脚本会根据总结果返回退出码。

## 6. 直接回放转换后的数据集

如果目的是验证 `D:\code\processed_data` 里的 DexJoCo 转换是否方向正确，可以不走策略，直接把 parquet 里的 D324 序列送进仿真器：

```powershell
powershell -ExecutionPolicy Bypass -File .\dex_runtime\windows_local\run_windows_local.ps1 `
  -Config "dex_runtime\third_party\dexjoco_sim\configs\rand_obj\pinch_tongs.yaml" `
  -Mode demo-replay `
  -DemoPath "D:\code\processed_data" `
  -ReplayEpisodeIndex 0 `
  -ReplayStartFrame 0 `
  -MaxStepsPerEpisode 0 `
  -RenderMode human
```

`demo-replay` 会按当前 `-Config` 的 `env_name` 读取：

```text
D:\code\processed_data\<env_name>\data\**\*.parquet
```

默认回放 `action` 列，也就是转换后的控制目标。若想回放记录姿态轨迹本身，改 `-ReplayColumn` 为 `observation.state`。这个支路主要用于看大趋势，例如手是否朝目标物体移动、夹爪是否朝预期方向闭合；它不会恢复源 episode 的完整物体初始状态。

## 7. 输出与视频

默认输出目录为：

```text
outputs\simulation\<task>_d324_seed<seed>\
outputs\simulation\<task>_rand_full_d324_seed<seed>\
```

`simulation` 子目录用于集中收纳仿真视频和成功率标记，避免这些结果直接散落在 `outputs` 根目录。显式传入 `--output` 或 `-Output` 时，仍使用指定的目录。

第 5.2 节的正式批量测试会显式传入 `--output`，因此输出到独立的：

```text
outputs\simulation_batch\<batch_name 或检查点文件父目录名>\<task>\
```

如果不加 `--no-video` 或 `-NoVideo`，每个回合会保存不同相机的视频，并按结果重命名为：

```text
episode_00_success\
episode_00_failure\
```

联调阶段建议先加 `-NoVideo`，确认链路稳定后再打开视频保存。
