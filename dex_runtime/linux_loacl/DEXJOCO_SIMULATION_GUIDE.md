# DexJoCo Linux 本地仿真操作指南

该目录只实现 Linux 本地化启动层，不修改 `windows_local`。仿真主循环、任务环境、
D324 动作适配、策略客户端和严格调度逻辑均复用：

```text
dex_runtime.windows_local.run_eval
```

## 1. 环境安装

默认复用当前服务器已有的 `dex_env` Conda 环境，并只补齐 DexJoCo 缺失依赖：

```bash
bash dex_runtime/linux_loacl/setup_env.sh
```

如需使用其他环境：

```bash
DEXJOCO_CONDA_ENV=my_env bash dex_runtime/linux_loacl/setup_env.sh
```

安装脚本会升级 PyOpenGL 并使用 NVIDIA EGL 做硬件离屏渲染。正式批量入口拒绝
`MUJOCO_GL=osmesa`，避免意外退回 CPU 软件渲染后仍按 50 Hz 解释结果。

Linux strict runtime 还会关闭任务环境内部的30Hz sleep，只保留外层50Hz controller
deadline；单臂任务只渲染策略实际消费的 front/wrist，并按20Hz policy时钟更新图像。
正式实时配置默认关闭同步 MP4 编码。需要视频时可设置 `record_video: true`，但该模式
不再保证墙钟控制周期。

## 2. 单次仿真

Linux 包装器接受原 Python 入口的全部参数。例如基础环境 smoke test：

```bash
bash dex_runtime/linux_loacl/run_linux_local.sh \
  --config dex_runtime/third_party/dexjoco_sim/configs/rand_obj/pick_bucket.yaml \
  --backend local \
  --mode zero \
  --episodes 1 \
  --max-steps-per-episode 1 \
  --render-mode rgb_array \
  --no-video \
  --output /tmp/dexjoco_linux_zero
```

策略模式同样复用原参数。当前批量配置明确启用 PI inference-time RTC：

```yaml
execution_mode: strict_rtc
rtc_strategy: pi_vjp
rtc_execute_horizon: 25
max_rtc_delay_steps: 25
rtc_prefix_attention_schedule: exp
rtc_max_guidance_weight: 5.0
```

其中 `rtc_execute_horizon` 是 PI 记号中的 policy-space 执行区间 `s`，不是
controller 返回长度 `return_horizon`。底层继续复用共享 runtime 的 overlap soft
mask、VJP、PiGDM velocity correction、guidance clipping 和 zero-order hold 实现。

## 3. 批量评测

### 严格一键评测（推荐）

正式运行优先使用带 fail-closed 预检的一键入口：

```bash
bash dex_runtime/linux_loacl/run_batch_eval_verified.sh \
  --config dex_runtime/linux_loacl/batch_eval_config_formal.yaml
```

该入口会先读取 checkpoint 内嵌训练配置，并只允许推理配置覆盖部署侧视觉 I/O。
正式任务启动前会严格核对：

- checkpoint stage、模型结构、任务列表、数据路径与 30 Hz 时间轴；
- 实际生效的 action/state normalizer、action codec、latent stats 和 V-JEPA 权重；
- normalizer 语义指纹、latent contract、encoder/decoder 配对及 encoder state SHA；
- `required_asset_sha256` 是否完整覆盖且只覆盖实际生效资产；
- GPU 对应 NUMA CPU affinity、CUDA、EGL、AMP 和 RTC 安全开关；
- 完整 CUDA 模型加载以及 runtime health contract。

缺少 action/state normalizer 时会按 checkpoint 内嵌配置自动计算。更新固定路径前，
旧文件会按自身统计指纹归档到同目录的 `normalizer_versions/<sha256>/`，不会丢失。

latent stats 缺失，或与 checkpoint 使用的 action encoder 不匹配时，会按完整训练
数据重新计算到 encoder 专属目录：

```text
runtime/v3_latent_stats/by_encoder/<encoder_state_sha256>/
  <原文件名>__normalizers-<action_normalizer_set_sha256>.pt
```

共享旧文件不会被覆盖；同一 encoder 和 normalizer 组合会稳定复用同一路径。生成后
会再次核对 latent contract、encoder state SHA、action normalizer SHA，并在
immutable verified YAML 中为每个 checkpoint 记录 `latent_stats_paths` 映射和文件
SHA256。新版本训练 checkpoint 还会保存训练时 latent stats 的文件 SHA；这类
checkpoint 只接受数值完全相同的统计文件。旧 checkpoint 没有历史文件 SHA 时，只能
证明重算统计与 encoder、normalizer、数据范围严格一致，无法密码学证明与训练当时被
覆盖前的文件逐字节相同。

codec、视觉权重等不可安全推导的资产缺失时直接停止，不会替换成近似文件。

仅检查整个一键流程而不启动任务：

```bash
bash dex_runtime/linux_loacl/run_batch_eval_verified.sh \
  --config dex_runtime/linux_loacl/batch_eval_config_formal.yaml \
  --validate-only
```
### 正式测试模式（3 seeds × 50 episodes）



给定一个 checkpoint 后，推荐直接使用正式测试模板，无需修改 YAML：

```bash
bash dex_runtime/linux_loacl/run_batch_eval.sh \
  --config dex_runtime/linux_loacl/batch_eval_config_formal.yaml
```

正式执行前可在命令末尾增加 `--validate-only`。DexJoCo 官方 evaluator 默认每次运行
50 episodes；本项目的正式协议在此基础上固定运行 3 个独立随机种子：
`seeds: [0, 1, 2]`，每个 seed 独立运行 50 episodes；配置成其他数量会直接报错，防止
结果被误当成正式结果。每个任务会生成 `seed_0/`、`seed_1/`、`seed_2/` 三个目录，
成功率表同时记录逐 seed 结果以及 `Seed=all` 的 150-episode 汇总。
汇总行还会给出三个 seed 成功率的均值和总体标准差。

`tasks: auto` 会读取 checkpoint 保存的训练 `task_filter`：单任务权重只测试该任务，
联合训练权重逐一测试其训练任务。若是没有保存训练配置的旧 checkpoint，务必在模板
中显式填写 `tasks`，不要依赖目录名回退来生成正式结果。

### 普通批量与执行协议

官方 Diffusion Policy 执行协议使用独立模板：

```text
dex_runtime/linux_loacl/batch_eval_config_official_dp.yaml
```

其中 `execution_mode: official_dp` 不进入 `strict_scheduler` 或 `strict_rtc`，默认按
官方 `replan_ratio=0.5`、30 Hz 单步执行、异步推理期间 `env.stay()`、迟到 action
裁剪和 overlap 插值运行。先替换模板中的 checkpoint，再执行与普通批量评测相同的
入口即可。

配置文件为：

```text
dex_runtime/linux_loacl/batch_eval_config.yaml
```

它与当前 Windows RTC `batch_eval_config.psd1` 字段一一对应，并已填入当前服务器
已有的 pick_bucket checkpoint 和 converted 数据路径。

只验证路径、任务、参数和输出计划：

```bash
bash dex_runtime/linux_loacl/run_batch_eval.sh --validate-only
```

正式评测：

```bash
bash dex_runtime/linux_loacl/run_batch_eval.sh
```

`checkpoint_path` 配置多个权重时，默认并行评测不同权重，并将每个权重的结果写入其
独立 `batch_name` 目录。`max_parallel_checkpoints: 0` 表示并行运行全部权重；可设置
为正整数限制并发数，设置为 `1` 则恢复串行。多个 worker 会共享同一 GPU，需根据
显存容量限制并发数；并行负载也会影响 strict RTC 的墙钟延迟指标。

`tasks: auto` 会从每个 checkpoint 保存的训练配置
`config.data.dataset_groups[*].task_filter` 中分别读取训练任务，因此多权重评测可以对
不同权重运行各自的任务。只有将 `tasks` 明确写成任务名或任务列表时，才会用该配置
统一覆盖所有 checkpoint；缺少训练任务元数据的旧权重会兼容地根据运行目录名推断。

输出包含逐任务日志、`episode_results.json`、CSV/Markdown 成功率表和严格调度指标。
单 checkpoint 运行的 `batch_eval_summary_<运行时间>.csv/.md` 会保存在该 checkpoint
的输出目录中。多 checkpoint 运行的总汇总会集中保存在
`batch_eval_<运行时间>` 目录中，输出根目录不再堆放零散汇总文件。

## 4. GPU 说明

正式 `strict_rtc` 配置固定使用 `device: cuda`。批处理会在创建输出目录前检查
PyTorch CUDA；如果 `/dev/nvidia*` 不可见，会直接失败，不会静默退回 CPU。

运行时每 50 个 controller tick 输出一次 `[linux-realtime]`。其中 `actual_hz`、
`mean_ms`、`p95_ms` 和 `deadline_misses_10pct` 是墙钟测量值，可用于判断是否接近
50 Hz（20 ms/tick）。完整评测应通过上述 shell 入口运行，以继承 EGL、Conda 和
Python 环境设置。
