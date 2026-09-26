# dex_runtime

`dex_runtime` 是 DexJoCo 仿真与策略服务联调入口。模型加载和推理由 `infer` 负责；本目录只维护 HTTP bridge、Windows 仿真脚本、动作块管理和 vendored DexJoCo 运行包。

## 目录结构

| 路径 | 作用 |
| --- | --- |
| `infra/` | 通用契约、编解码器、推理适配器、FastAPI 路由和 action buffer。 |
| `remote_bridge/` | 兼容旧 Windows/WSL 跨端流程的 HTTP bridge。 |
| `windows_local/` | Windows 本地策略推理 + Windows DexJoCo 仿真入口。 |
| `third_party/dexjoco_sim/` | 随仓库 vendored 的 DexJoCo 运行包、任务配置和 MuJoCo 资源。 |

Windows 本地路径必须从本仓库导入 DexJoCo，不要从外部 `D:\isaac_lab_windows\Dexjoco` 导入。

## 推荐阅读顺序

1. `windows_local/DEXJOCO_SIMULATION_GUIDE.md`：当前 DexJoCo 仿真部分的中文操作指南。
2. `third_party/dexjoco_sim/README.md`：DexJoCo 运行包、任务和评测命令说明。
3. `remote_bridge/dexjoco/QUICKSTART.md`：Windows 跑仿真、WSL 跑模型服务的最小闭环。
4. `remote_bridge/dexjoco/README.md`：DexJoCo 双端联调的完整参数和排错说明。
5. `infra/docs/API_CONTRACT.md`：HTTP bridge API 契约。

## 环境安装

在仓库根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\dex_runtime\windows_local\setup_env.ps1
```

脚本默认使用 `D:\conda_envs\dexjoco`，会把 `dex_runtime/third_party/dexjoco_sim` 以 editable 方式安装，并把 `D:\code\Dex` 写入该环境的 Python import path。

安装后验证：

```powershell
conda run --no-capture-output -p D:\conda_envs\dexjoco python -c "import dex_runtime, dexjoco, dexjoco_openpi_client, openpi_client, torch; print(dexjoco.__file__); print(torch.__version__)"
```

如果输出的 `dexjoco.__file__` 指向 `D:\code\Dex\dex_runtime\third_party\dexjoco_sim\...`，说明 vendored DexJoCo 已经生效。

## Windows 本地 DexJoCo 仿真

不接策略，只用零动作做一次最小仿真 smoke test：

```powershell
conda run --no-capture-output -p D:\conda_envs\dexjoco python -m dex_runtime.windows_local.run_eval --mode zero --episodes 1 --max-steps-per-episode 1 --no-video
```

使用默认 checkpoint 做本地策略链路检查，但不真正执行模型动作：

```powershell
conda run --no-capture-output -p D:\conda_envs\dexjoco python -m dex_runtime.windows_local.run_eval --backend local --mode act-print --episodes 1 --max-steps-per-episode 1 --no-video
```

也可以用 PowerShell 包装脚本：

```powershell
powershell -ExecutionPolicy Bypass -File .\dex_runtime\windows_local\run_windows_local.ps1 -NoVideo
```

默认 checkpoint：

```text
D:\code\Dex\checkpoints\checkpoint_epoch_3.pth
```

更多模式、参数和排错见 `dex_runtime/windows_local/DEXJOCO_SIMULATION_GUIDE.md`。

## Remote Bridge

启动 HTTP bridge：

```powershell
powershell -ExecutionPolicy Bypass -File .\dex_runtime\remote_bridge\run_remote_bridge.ps1
```

从 DexJoCo runner 调用该服务：

```powershell
conda run --no-capture-output -p D:\conda_envs\dexjoco python -m dex_runtime.windows_local.run_eval --backend http --base-url http://localhost:8000 --mode act-print --episodes 1 --max-steps-per-episode 1 --no-video
```

模型配置与统一 backend 接口位于 `infer/configs` 和 `infer/policy`；仿真代码通过该接口调用模型，不直接依赖模型实现。
