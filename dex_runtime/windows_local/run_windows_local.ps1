param(
    [string]$CondaEnvPath = "D:\conda_envs\dexjoco",
    [string]$Config = "dex_runtime\third_party\dexjoco_sim\configs\rand_obj\water_plant.yaml",
    [ValidateSet("local", "http")]
    [string]$Backend = "local",
    [ValidateSet("infer", "print", "act-infer", "act-print", "zero", "sine", "demo-replay")]
    [string]$Mode = "act-print",
    [ValidateSet("auto", "v2_stage2", "dummy")]
    [string]$RunnerMode = "auto",
    [string]$CheckpointPath = "",
    [string]$PolicyConfig = "infer\configs\v2_stage2_direct_state_latent_space_raw_video.yaml",
    [string]$StatsPath = "",
    [string]$BaseUrl = "http://localhost:8000",
    [string]$DemoPath = "",
    [ValidateSet("auto", "synthetic", "rgb", "features")]
    [string]$VisualMode = "auto",
    [ValidateSet("rgb_array", "human")]
    [string]$RenderMode = "rgb_array",
    [string]$RgbKey = "auto",
    [switch]$ZeroProprio,
    [int]$Episodes = 1,
    [int]$Seed = 0,
    [int]$ExecHorizon = 4,
    [int]$ReturnHorizon = 4,
    [int]$ActionStartOffset = 0,
    [int]$MaxStepsPerEpisode = 1,
    [int]$ReplayEpisodeIndex = 0,
    [int]$ReplayStartFrame = 0,
    [int]$ReplayFrameStride = 1,
    [ValidateSet("action", "observation.state")]
    [string]$ReplayColumn = "action",
    [string]$Output = "",
    [ValidateSet("allegro_fk", "first16", "zeros")]
    [string]$HandQposSource = "allegro_fk",
    [ValidateSet("canonical", "legacy_swapped")]
    [string]$DualArmHandMapping = "canonical",
    [string]$AllegroModelPath = "",
    [Nullable[double]]$MaxWristDelta = $null,
    [Nullable[double]]$MaxHandDelta = $null,
    [switch]$NoVideo,
    [switch]$ProfileTiming,
    [switch]$DebugWrist,
    [switch]$DebugWristAllHands,
    [switch]$AllowSyntheticDemo,
    [switch]$TrustLegacyCheckpointNormalizer,
    [switch]$AllowMismatchedCheckpointNormalizer
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot
$Utf8NoBom = [System.Text.UTF8Encoding]::new($false)
[Console]::InputEncoding = $Utf8NoBom
[Console]::OutputEncoding = $Utf8NoBom
$OutputEncoding = $Utf8NoBom
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

if (-not $CheckpointPath) {
    $CheckpointPath = Join-Path $RepoRoot "checkpoints\checkpoint_epoch_3.pth"
}

$argsList = @(
    "-u", "-m", "dex_runtime.windows_local.run_eval",
    "--config", $Config,
    "--backend", $Backend,
    "--mode", $Mode,
    "--runner-mode", $RunnerMode,
    "--checkpoint-path", $CheckpointPath,
    "--policy-config", $PolicyConfig,
    "--base-url", $BaseUrl,
    "--visual-mode", $VisualMode,
    "--render-mode", $RenderMode,
    "--rgb-key", $RgbKey,
    "--episodes", $Episodes,
    "--seed", $Seed,
    "--exec-horizon", $ExecHorizon,
    "--return-horizon", $ReturnHorizon,
    "--action-start-offset", $ActionStartOffset,
    "--max-steps-per-episode", $MaxStepsPerEpisode,
    "--replay-episode-index", $ReplayEpisodeIndex,
    "--replay-start-frame", $ReplayStartFrame,
    "--replay-frame-stride", $ReplayFrameStride,
    "--replay-column", $ReplayColumn,
    "--hand-qpos-source", $HandQposSource,
    "--dual-arm-hand-mapping", $DualArmHandMapping
)

if ($DemoPath) { $argsList += @("--demo-path", $DemoPath) }
if ($StatsPath) { $argsList += @("--stats-path", $StatsPath) }
if ($Output) { $argsList += @("--output", $Output) }
if ($AllegroModelPath) { $argsList += @("--allegro-model-path", $AllegroModelPath) }
if ($null -ne $MaxWristDelta) { $argsList += @("--max-wrist-delta", $MaxWristDelta) }
if ($null -ne $MaxHandDelta) { $argsList += @("--max-hand-delta", $MaxHandDelta) }
if ($ZeroProprio) { $argsList += "--zero-proprio" }
if ($NoVideo) { $argsList += "--no-video" }
if ($ProfileTiming) { $argsList += "--profile-timing" }
if ($DebugWrist) { $argsList += "--debug-wrist" }
if ($DebugWristAllHands) { $argsList += "--debug-wrist-all-hands" }
if ($AllowSyntheticDemo) { $argsList += "--allow-synthetic-demo" }
if ($TrustLegacyCheckpointNormalizer) { $argsList += "--trust-legacy-checkpoint-normalizer" }
if ($AllowMismatchedCheckpointNormalizer) { $argsList += "--allow-mismatched-checkpoint-normalizer" }

conda run --no-capture-output -p $CondaEnvPath python @argsList
exit $LASTEXITCODE
