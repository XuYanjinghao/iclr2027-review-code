param(
    [string]$CondaEnvPath = "D:\conda_envs\dexjoco",
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu126",
    [switch]$CpuTorch
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$VendorRoot = Join-Path $RepoRoot "dex_runtime\third_party\dexjoco_sim"

if (-not (Test-Path $CondaEnvPath)) {
    conda create -y -p $CondaEnvPath python=3.11 pip
}

conda install -y -p $CondaEnvPath -c conda-forge `
    av glfw gymnasium=1.0.0 mujoco=3.4.0 numcodecs numpy=1.26.4 scipy "zarr<3" `
    pyyaml imageio imageio-ffmpeg pillow requests opencv tqdm pandas pyarrow

conda run --no-capture-output -p $CondaEnvPath python -m pip install --upgrade `
    fastapi uvicorn timm huggingface-hub einops safetensors transformers accelerate decord

if ($CpuTorch) {
    conda run --no-capture-output -p $CondaEnvPath python -m pip install --upgrade torch torchvision
} else {
    conda run --no-capture-output -p $CondaEnvPath python -m pip install --upgrade torch torchvision --index-url $TorchIndexUrl
}

conda run --no-capture-output -p $CondaEnvPath python -m pip uninstall -y dexjoco openpi-client
conda run --no-capture-output -p $CondaEnvPath python -m pip install -e $VendorRoot

$pthScriptPath = Join-Path ([System.IO.Path]::GetTempPath()) "dex_runtime_write_pth.py"
New-Item -ItemType Directory -Force -Path (Split-Path $pthScriptPath) | Out-Null
@"
import pathlib
import site

repo = pathlib.Path(r"$RepoRoot").resolve()
site_dirs = [pathlib.Path(p) for p in site.getsitepackages()]
site_dir = next((p for p in site_dirs if p.name == "site-packages"), site_dirs[0])
pth = site_dir / "dex_runtime_repo.pth"
pth.write_text(str(repo) + "\n", encoding="utf-8")
print(f"Added {repo} to {pth}")
"@ | Set-Content -Encoding UTF8 $pthScriptPath

conda run --no-capture-output -p $CondaEnvPath python $pthScriptPath

conda run --no-capture-output -p $CondaEnvPath python -c "import dex_runtime, dexjoco, dexjoco_openpi_client, openpi_client, torch; print('dex_runtime ok'); print(dexjoco.__file__); print(openpi_client.__file__); print(torch.__version__)"
