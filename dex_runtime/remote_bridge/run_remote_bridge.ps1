param(
    [string]$CondaEnvPath = "D:\conda_envs\dexjoco",
    [string]$Config = "dex_runtime\infra\configs\dexjoco_v2_stage2_windows.yaml",
    [string]$HostName = "0.0.0.0",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot
$env:PYTHONUNBUFFERED = "1"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

conda run --no-capture-output -p $CondaEnvPath python -m dex_runtime.remote_bridge.server `
    --config $Config `
    --host $HostName `
    --port $Port
