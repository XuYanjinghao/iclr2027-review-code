param(
    [string]$ConfigPath = "",
    [switch]$ValidateOnly
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot
$Utf8NoBom = [System.Text.UTF8Encoding]::new($false)
[Console]::InputEncoding = $Utf8NoBom
[Console]::OutputEncoding = $Utf8NoBom
$OutputEncoding = $Utf8NoBom
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

if (-not $ConfigPath) {
    $ConfigPath = Join-Path $PSScriptRoot "batch_eval_config.psd1"
}
if (-not [System.IO.Path]::IsPathRooted($ConfigPath)) {
    $ConfigPath = Join-Path $RepoRoot $ConfigPath
}
if (-not (Test-Path -LiteralPath $ConfigPath -PathType Leaf)) {
    throw "Batch evaluation config does not exist: $ConfigPath"
}
$ResolvedConfigPath = (Resolve-Path -LiteralPath $ConfigPath).Path
$BatchConfig = Import-PowerShellDataFile -LiteralPath $ResolvedConfigPath

function Get-ConfigValue {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name,
        $DefaultValue
    )

    if (-not $BatchConfig.ContainsKey($Name) -or $null -eq $BatchConfig[$Name]) {
        return $DefaultValue
    }
    return $BatchConfig[$Name]
}

function Get-RequiredConfigValue {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name
    )

    $Value = Get-ConfigValue -Name $Name -DefaultValue $null
    if ($null -eq $Value -or ($Value -is [string] -and [string]::IsNullOrWhiteSpace($Value))) {
        throw "Required config field is missing or empty: $Name"
    }
    return $Value
}

function Resolve-InputPath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$PathValue,
        [Parameter(Mandatory = $true)]
        [string]$FieldName
    )

    $Candidate = if ([System.IO.Path]::IsPathRooted($PathValue)) {
        $PathValue
    } else {
        Join-Path $RepoRoot $PathValue
    }
    if (-not (Test-Path -LiteralPath $Candidate)) {
        throw "$FieldName does not exist: $Candidate"
    }
    return (Resolve-Path -LiteralPath $Candidate).Path
}

function Get-CheckpointRunName {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ResolvedCheckpointPath
    )

    return (Split-Path -Leaf (Split-Path -Parent $ResolvedCheckpointPath))
}

function Get-AutomaticTaskNames {
    param(
        [Parameter(Mandatory = $true)]
        [string]$CheckpointRunName,
        [Parameter(Mandatory = $true)]
        [array]$KnownTaskNames
    )

    $Matches = @($KnownTaskNames | Where-Object {
        $Marker = "_randobj_${_}"
        $CheckpointRunName.IndexOf($Marker, [System.StringComparison]::OrdinalIgnoreCase) -ge 0
    })
    if ($Matches.Count -gt 1) {
        throw "Checkpoint directory matches multiple tasks: $($Matches -join ', ')"
    }
    if ($Matches.Count -eq 1) {
        return $Matches
    }

    # Multi-task and older run names do not carry a task suffix.
    return @($KnownTaskNames)
}

function Get-AutomaticPolicyConfig {
    param(
        [Parameter(Mandatory = $true)]
        [string]$CheckpointRunName
    )

    if ($CheckpointRunName.IndexOf("fixed_intent_branch", [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
        return "infer\configs\v2_stage2_encoded_state_latent_space_REPA_h50_fixed_intent_branch_raw_video.yaml"
    }
    if ($CheckpointRunName.IndexOf("v2_stage2_encoded_state_latent_space_REPA_h50", [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
        return "infer\configs\v2_stage2_encoded_state_latent_space_REPA_h50_raw_video.yaml"
    }

    throw "Cannot select policy_config from checkpoint directory '$CheckpointRunName'. Set policy_config explicitly."
}

function Write-SummaryTables {
    param(
        [Parameter(Mandatory = $true)]
        [array]$Rows,
        [Parameter(Mandatory = $true)]
        [string]$CsvPath,
        [Parameter(Mandatory = $true)]
        [string]$MarkdownPath
    )

    @($Rows) | Export-Csv -Path $CsvPath -NoTypeInformation -Encoding UTF8
    $MarkdownRows = @($Rows | ForEach-Object {
        $SuccessesText = if ($null -eq $_.Successes) { "-" } else { [string]$_.Successes }
        $RunsText = if ($null -eq $_.Runs) { "-" } else { [string]$_.Runs }
        $RateText = if ($null -eq $_.SuccessRatePercent) { "-" } else { "$($_.SuccessRatePercent)%" }
        "| $($_.Task) | $($_.ExecutionMode) | $($_.EpisodeResults) | $SuccessesText | $RunsText | $RateText | $($_.LatencyP95Ms) | $($_.StaleDiscarded) | $($_.UnderflowCount) | $($_.HoldLastCount) | $($_.Status) |"
    })
    @(
        "| Task | Mode | Episode results | Successes | Runs | Success rate | latency p95 ms | stale | underflow | hold-last | Status |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    ) + $MarkdownRows | Set-Content -Path $MarkdownPath -Encoding UTF8
}

function Write-ConsoleSummary {
    param(
        [Parameter(Mandatory = $true)]
        [array]$Rows,
        [Parameter(Mandatory = $true)]
        [string]$Title
    )

    Write-Host $Title -ForegroundColor Green
    foreach ($Row in $Rows) {
        $RateText = if ($null -eq $Row.SuccessRatePercent) { "-" } else { "$($Row.SuccessRatePercent)%" }
        $CountText = if ($null -eq $Row.Successes -or $null -eq $Row.Runs) {
            "-"
        } else {
            "$($Row.Successes)/$($Row.Runs)"
        }
        Write-Host "$($Row.Task): $($Row.EpisodeResults)"
        Write-Host "  Success rate: $CountText ($RateText); status: $($Row.Status)"
    }
}

function Write-AggregateSummaryTables {
    param(
        [Parameter(Mandatory = $true)]
        [array]$Rows,
        [Parameter(Mandatory = $true)]
        [string]$CsvPath,
        [Parameter(Mandatory = $true)]
        [string]$MarkdownPath
    )

    @($Rows) | Select-Object Model, Task, ExecutionMode, EpisodeResults, Successes, Runs, `
        SuccessRatePercent, LatencyP95Ms, LatencyEmaMs, StaleDiscarded, UnderflowCount, HoldLastCount, PrefetchFailures, ExitCode, Status |
        Export-Csv -Path $CsvPath -NoTypeInformation -Encoding UTF8
    $MarkdownRows = @($Rows | ForEach-Object {
        $SuccessesText = if ($null -eq $_.Successes) { "-" } else { [string]$_.Successes }
        $RunsText = if ($null -eq $_.Runs) { "-" } else { [string]$_.Runs }
        $RateText = if ($null -eq $_.SuccessRatePercent) { "-" } else { "$($_.SuccessRatePercent)%" }
        "| $($_.Model) | $($_.Task) | $($_.ExecutionMode) | $($_.EpisodeResults) | $SuccessesText | $RunsText | $RateText | $($_.LatencyP95Ms) | $($_.StaleDiscarded) | $($_.UnderflowCount) | $($_.HoldLastCount) | $($_.Status) |"
    })
    @(
        "| Model | Task | Mode | Episode results | Successes | Runs | Success rate | latency p95 ms | stale | underflow | hold-last | Status |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    ) + $MarkdownRows | Set-Content -Path $MarkdownPath -Encoding UTF8
}

$CheckpointPaths = @((Get-RequiredConfigValue -Name "checkpoint_path") | ForEach-Object {
    ([string]$_).Trim()
} | Where-Object { $_ })
$ConfiguredPolicyConfig = [string](Get-ConfigValue -Name "policy_config" -DefaultValue "auto")
$DemoPath = [string](Get-RequiredConfigValue -Name "demo_path")
$ConfiguredTaskNames = @((Get-ConfigValue -Name "tasks" -DefaultValue @()) | ForEach-Object {
    ([string]$_).Trim()
} | Where-Object { $_ -and $_ -ne "auto" })
$RunsPerTask = [int](Get-RequiredConfigValue -Name "runs_per_task")

$CondaEnvPath = [string](Get-ConfigValue -Name "conda_env_path" -DefaultValue "D:\conda_envs\dexjoco")
$ConfigSet = [string](Get-ConfigValue -Name "config_set" -DefaultValue "rand_obj")
$StatsPath = [string](Get-ConfigValue -Name "stats_path" -DefaultValue "")
$Seed = [int](Get-ConfigValue -Name "seed" -DefaultValue 0)
$ReturnHorizon = [int](Get-ConfigValue -Name "return_horizon" -DefaultValue 0)
$ExecutionMode = [string](Get-ConfigValue -Name "execution_mode" -DefaultValue "strict_scheduler")
$ControllerHz = [double](Get-ConfigValue -Name "controller_hz" -DefaultValue 50)
$PolicyHz = [double](Get-ConfigValue -Name "policy_hz" -DefaultValue 20)
$RtcStrategy = [string](Get-ConfigValue -Name "rtc_strategy" -DefaultValue "pi_vjp")
$RtcExecuteHorizon = [int](Get-ConfigValue -Name "rtc_execute_horizon" -DefaultValue 12)
$MaxRtcDelaySteps = [int](Get-ConfigValue -Name "max_rtc_delay_steps" -DefaultValue 12)
$RtcPrefixAttentionSchedule = [string](Get-ConfigValue -Name "rtc_prefix_attention_schedule" -DefaultValue "exp")
$RtcMaxGuidanceWeight = [double](Get-ConfigValue -Name "rtc_max_guidance_weight" -DefaultValue 5.0)
$LatencySafetyMarginMs = [double](Get-ConfigValue -Name "latency_safety_margin_ms" -DefaultValue 40)
$ActionIntervalMs = [double](Get-ConfigValue -Name "action_interval_ms" -DefaultValue 0)
$ActionInterpolationSteps = [int](Get-ConfigValue -Name "action_interpolation_steps" -DefaultValue 1)
$MaxStepsPerEpisode = [int](Get-ConfigValue -Name "max_steps_per_episode" -DefaultValue 0)
$OutputRoot = [string](Get-ConfigValue -Name "output_root" -DefaultValue "outputs\simulation_batch")
$BatchName = [string](Get-ConfigValue -Name "batch_name" -DefaultValue "")
$RandomizeDynamics = [bool](Get-ConfigValue -Name "randomize_dynamics" -DefaultValue $false)
$ZeroProprio = [bool](Get-ConfigValue -Name "zero_proprio" -DefaultValue $false)
$RecordVideo = [bool](Get-ConfigValue -Name "record_video" -DefaultValue $true)
$TrustLegacyCheckpointNormalizer = [bool](
    Get-ConfigValue -Name "trust_legacy_checkpoint_normalizer" -DefaultValue $false
)
$AllowMismatchedCheckpointNormalizer = [bool](
    Get-ConfigValue -Name "allow_mismatched_checkpoint_normalizer" -DefaultValue $false
)

if ($CheckpointPaths.Count -eq 0) { throw "checkpoint_path must contain at least one path." }
$UniqueCheckpointPaths = @($CheckpointPaths | Select-Object -Unique)
if ($UniqueCheckpointPaths.Count -ne $CheckpointPaths.Count) {
    throw "checkpoint_path contains duplicate paths."
}
if ($RunsPerTask -le 0) { throw "runs_per_task must be greater than zero." }
if ($ReturnHorizon -lt 0) { throw "return_horizon cannot be negative; zero enables automatic strict scheduling." }
if ($ExecutionMode -notin @("auto", "legacy", "strict_scheduler", "strict_rtc")) {
    throw "execution_mode must be auto, legacy, strict_scheduler, or strict_rtc."
}
if ($ControllerHz -le 0 -or $PolicyHz -le 0 -or $ControllerHz -lt $PolicyHz) {
    throw "controller_hz and policy_hz must be positive, with controller_hz >= policy_hz."
}
if ($LatencySafetyMarginMs -lt 0) { throw "latency_safety_margin_ms cannot be negative." }
if ($ExecutionMode -eq "strict_rtc" -and $RtcStrategy -ne "pi_vjp") {
    throw "strict_rtc requires rtc_strategy=pi_vjp."
}
if ($RtcExecuteHorizon -le 0) { throw "rtc_execute_horizon must be positive." }
if ($MaxRtcDelaySteps -lt 0) { throw "max_rtc_delay_steps cannot be negative." }
if ($RtcPrefixAttentionSchedule -notin @("exp", "linear", "ones", "zeros")) {
    throw "rtc_prefix_attention_schedule must be exp, linear, ones, or zeros."
}
if ($RtcMaxGuidanceWeight -le 0) { throw "rtc_max_guidance_weight must be positive." }
if ($ActionIntervalMs -lt 0) { throw "action_interval_ms cannot be negative." }
if ($ActionInterpolationSteps -lt 1) { throw "action_interpolation_steps must be at least one." }
if ($MaxStepsPerEpisode -lt 0) { throw "max_steps_per_episode cannot be negative." }
$AllowedConfigSets = @("rand_obj", "rand_full", "multi_task", "ipad_reasoning")
if ($ConfigSet -notin $AllowedConfigSets) {
    throw "config_set must be one of: $($AllowedConfigSets -join ', ')"
}

$ResolvedDemoPath = Resolve-InputPath -PathValue $DemoPath -FieldName "demo_path"
$ResolvedCondaEnvPath = Resolve-InputPath -PathValue $CondaEnvPath -FieldName "conda_env_path"
$ResolvedStatsPath = if ($StatsPath) {
    Resolve-InputPath -PathValue $StatsPath -FieldName "stats_path"
} else {
    ""
}
$PythonExecutable = Join-Path $ResolvedCondaEnvPath "python.exe"
if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) {
    throw "Python executable does not exist in conda environment: $PythonExecutable"
}
$ResolvedOutputRoot = if ([System.IO.Path]::IsPathRooted($OutputRoot)) {
    $OutputRoot
} else {
    Join-Path $RepoRoot $OutputRoot
}
if ($BatchName -and $BatchName -notmatch '^[A-Za-z0-9_.\-]+$') {
    throw "batch_name may contain only letters, digits, underscore, dot, and hyphen."
}

$KnownRandObjTasks = @(
    "click_mouse",
    "fold_glasses",
    "hammer_nail",
    "pick_bucket",
    "pinch_tongs",
    "water_plant"
)
$ConfigRoot = Join-Path $RepoRoot "dex_runtime\third_party\dexjoco_sim\configs\$ConfigSet"
$SessionId = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$EvaluationPlans = @()
$UsedBatchNames = @{}
foreach ($CheckpointPath in $CheckpointPaths) {
    $ResolvedCheckpointPath = Resolve-InputPath -PathValue $CheckpointPath -FieldName "checkpoint_path"
    $CheckpointRunName = Get-CheckpointRunName -ResolvedCheckpointPath $ResolvedCheckpointPath
    [array]$TaskNames = if ($ConfiguredTaskNames.Count -gt 0) {
        $ConfiguredTaskNames
    } else {
        Get-AutomaticTaskNames -CheckpointRunName $CheckpointRunName -KnownTaskNames $KnownRandObjTasks
    }
    $UniqueTaskNames = @($TaskNames | Select-Object -Unique)
    if ($UniqueTaskNames.Count -ne $TaskNames.Count) {
        throw "tasks contains duplicate task names."
    }

    $PolicyConfig = $ConfiguredPolicyConfig
    if ([string]::IsNullOrWhiteSpace($PolicyConfig) -or $PolicyConfig -eq "auto") {
        $PolicyConfig = Get-AutomaticPolicyConfig -CheckpointRunName $CheckpointRunName
    }
    $ResolvedPolicyConfig = Resolve-InputPath -PathValue $PolicyConfig -FieldName "policy_config"

    $TaskConfigs = @()
    foreach ($TaskName in $TaskNames) {
        if ($TaskName -notmatch '^[A-Za-z0-9_+\-]+$') {
            throw "Invalid task name: $TaskName"
        }
        $TaskConfigPath = Join-Path $ConfigRoot "$TaskName.yaml"
        if (-not (Test-Path -LiteralPath $TaskConfigPath -PathType Leaf)) {
            throw "Task config does not exist: $TaskConfigPath"
        }
        $TaskConfigs += [pscustomobject]@{
            Name = $TaskName
            Config = (Resolve-Path -LiteralPath $TaskConfigPath).Path
        }
    }

    $SafeBatchName = if ($BatchName -and $CheckpointPaths.Count -gt 1) {
        "${BatchName}_${CheckpointRunName}"
    } elseif ($BatchName) {
        $BatchName
    } else {
        $CheckpointRunName
    }
    if ($UsedBatchNames.ContainsKey($SafeBatchName)) {
        $CheckpointFileName = [System.IO.Path]::GetFileNameWithoutExtension($ResolvedCheckpointPath)
        $SafeBatchName = "${SafeBatchName}_${CheckpointFileName}"
    }
    if ($UsedBatchNames.ContainsKey($SafeBatchName)) {
        throw "Multiple checkpoints resolve to the same batch output name: $SafeBatchName"
    }
    $UsedBatchNames[$SafeBatchName] = $true
    $BatchDir = Join-Path $ResolvedOutputRoot $SafeBatchName
    $BatchDirExists = Test-Path -LiteralPath $BatchDir
    if ($BatchDirExists -and -not $ValidateOnly) {
        if ($BatchName) {
            throw "Batch output directory already exists: $BatchDir"
        }
        $SafeBatchName = "${SafeBatchName}_${SessionId}"
        $BatchDir = Join-Path $ResolvedOutputRoot $SafeBatchName
        $BatchDirExists = Test-Path -LiteralPath $BatchDir
        if ($BatchDirExists) {
            throw "Automatically generated batch output directory already exists: $BatchDir"
        }
        $UsedBatchNames[$SafeBatchName] = $true
        Write-Warning "Batch output directory already exists; preserving it and using: $BatchDir"
    }

    $EvaluationPlans += [pscustomobject]@{
        CheckpointPath = $ResolvedCheckpointPath
        RunName = $CheckpointRunName
        PolicyConfig = $ResolvedPolicyConfig
        TaskNames = $TaskNames
        TaskConfigs = $TaskConfigs
        BatchName = $SafeBatchName
        BatchDir = $BatchDir
        BatchDirExists = $BatchDirExists
    }
}

if ($ValidateOnly) {
    Write-Host ""
    Write-Host "Batch evaluation plan validated." -ForegroundColor Green
    foreach ($Plan in $EvaluationPlans) {
        Write-Host "Model: $($Plan.RunName)"
        Write-Host "  Checkpoint: $($Plan.CheckpointPath)"
        Write-Host "  Policy config: $($Plan.PolicyConfig)"
        Write-Host "  Tasks: $($Plan.TaskNames -join ', ')"
        Write-Host "  Output: $($Plan.BatchDir)"
        if ($Plan.BatchDirExists) {
            if ($BatchName) {
                Write-Warning "  Output directory already exists; formal execution will refuse to overwrite an explicit batch_name."
            } else {
                Write-Warning "  Output directory already exists; formal execution will preserve it and append a timestamp."
            }
        }
    }
    exit 0
}

$AggregateCsvPath = Join-Path $ResolvedOutputRoot "batch_eval_summary_${SessionId}.csv"
$AggregateMarkdownPath = Join-Path $ResolvedOutputRoot "batch_eval_summary_${SessionId}.md"
$AllResults = @()
$ModelIndex = 0
foreach ($Plan in $EvaluationPlans) {
    $ModelIndex += 1
    $ResolvedCheckpointPath = $Plan.CheckpointPath
    $CheckpointRunName = $Plan.RunName
    $ResolvedPolicyConfig = $Plan.PolicyConfig
    [array]$TaskNames = $Plan.TaskNames
    [array]$TaskConfigs = $Plan.TaskConfigs
    $SafeBatchName = $Plan.BatchName
    $BatchDir = $Plan.BatchDir
    $LogDir = Join-Path $BatchDir "logs"
    $CsvPath = Join-Path $BatchDir "success_rates.csv"
    $MarkdownPath = Join-Path $BatchDir "success_rates.md"
    $ResolvedConfigOutputPath = Join-Path $BatchDir "batch_config.resolved.json"
    New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

[ordered]@{
    batch_name = $SafeBatchName
    started_at = (Get-Date).ToString("o")
    checkpoint_path = $ResolvedCheckpointPath
    policy_config = $ResolvedPolicyConfig
    stats_path = $ResolvedStatsPath
    demo_path = $ResolvedDemoPath
    tasks = $TaskNames
    runs_per_task = $RunsPerTask
    config_set = $ConfigSet
    seed = $Seed
    return_horizon = $ReturnHorizon
    execution_mode = $ExecutionMode
    controller_hz = $ControllerHz
    policy_hz = $PolicyHz
    rtc_strategy = $RtcStrategy
    rtc_execute_horizon = $RtcExecuteHorizon
    max_rtc_delay_steps = $MaxRtcDelaySteps
    rtc_prefix_attention_schedule = $RtcPrefixAttentionSchedule
    rtc_max_guidance_weight = $RtcMaxGuidanceWeight
    latency_safety_margin_ms = $LatencySafetyMarginMs
    action_interval_ms = $ActionIntervalMs
    action_interpolation_steps = $ActionInterpolationSteps
    max_steps_per_episode = $MaxStepsPerEpisode
    randomize_dynamics = $RandomizeDynamics
    zero_proprio = $ZeroProprio
    record_video = $RecordVideo
} | ConvertTo-Json -Depth 4 | Set-Content -Path $ResolvedConfigOutputPath -Encoding UTF8

Write-Host ""
Write-Host "DexJoCo batch evaluation" -ForegroundColor Cyan
Write-Host "Model: [$ModelIndex/$($EvaluationPlans.Count)] $CheckpointRunName"
Write-Host "Config: $ResolvedConfigPath"
Write-Host "Output: $BatchDir"
Write-Host "Tasks: $($TaskNames -join ', ')"
Write-Host "Runs per task: $RunsPerTask"
Write-Host ""

$Results = @()
$TaskIndex = 0
foreach ($Task in $TaskConfigs) {
    $TaskIndex += 1
    $TaskName = $Task.Name
    $TaskOutput = Join-Path $BatchDir $TaskName
    $TaskLog = Join-Path $LogDir "$TaskName.log"

    Write-Host "============================================================" -ForegroundColor DarkGray
    Write-Host "[$TaskIndex/$($TaskConfigs.Count)] Running task: $TaskName" -ForegroundColor Cyan
    Write-Host "Episode progress will be printed below."

    $ArgsList = @(
        "-u", "-m", "dex_runtime.windows_local.run_eval",
        "--config", $Task.Config,
        "--backend", "local",
        "--mode", "act-infer",
        "--checkpoint-path", $ResolvedCheckpointPath,
        "--policy-config", $ResolvedPolicyConfig,
        "--demo-path", $ResolvedDemoPath,
        "--episodes", $RunsPerTask,
        "--seed", $Seed,
        "--render-mode", "rgb_array",
        "--return-horizon", $ReturnHorizon,
        "--execution-mode", $ExecutionMode,
        "--controller-hz", $ControllerHz,
        "--policy-hz", $PolicyHz,
        "--latency-safety-margin-ms", $LatencySafetyMarginMs,
        "--rtc-execute-horizon", $RtcExecuteHorizon,
        "--max-rtc-delay-steps", $MaxRtcDelaySteps,
        "--rtc-prefix-attention-schedule", $RtcPrefixAttentionSchedule,
        "--rtc-max-guidance-weight", $RtcMaxGuidanceWeight,
        "--action-interval-ms", $ActionIntervalMs,
        "--action-interpolation-steps", $ActionInterpolationSteps,
        "--max-steps-per-episode", $MaxStepsPerEpisode,
        "--output", $TaskOutput
    )
    if ($ResolvedStatsPath) { $ArgsList += @("--stats-path", $ResolvedStatsPath) }
    if ($ConfigSet -eq "rand_full") { $ArgsList += "--rand-full" }
    if ($RandomizeDynamics) { $ArgsList += "--randomize-dynamics" }
    if ($ZeroProprio) { $ArgsList += "--zero-proprio" }
    if (-not $RecordVideo) { $ArgsList += "--no-video" }
    if ($TrustLegacyCheckpointNormalizer) { $ArgsList += "--trust-legacy-checkpoint-normalizer" }
    if ($AllowMismatchedCheckpointNormalizer) { $ArgsList += "--allow-mismatched-checkpoint-normalizer" }

    $ExitCode = -1
    $PreviousErrorActionPreference = $ErrorActionPreference
    try {
        # Windows PowerShell 5 wraps native stderr as error records. Keep those
        # records flowing so a Python traceback is logged in full.
        $ErrorActionPreference = "Continue"
        & $PythonExecutable @ArgsList 2>&1 | Tee-Object -FilePath $TaskLog
        $ExitCode = $LASTEXITCODE
    } catch {
        $_ | Out-String | Tee-Object -FilePath $TaskLog -Append
    } finally {
        $ErrorActionPreference = $PreviousErrorActionPreference
    }

    $Successes = $null
    $CompletedRuns = $null
    $SuccessRate = $null
    $EpisodeResultsText = "未记录"
    $EpisodeResults = @()
    $EpisodeResultsPath = Join-Path $TaskOutput "episode_results.json"
    if (Test-Path -LiteralPath $EpisodeResultsPath -PathType Leaf) {
        try {
            $EpisodeResultsData = Get-Content -LiteralPath $EpisodeResultsPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $EpisodeResults = @($EpisodeResultsData.results | Sort-Object episode)
            if ($EpisodeResults.Count -gt 0) {
                $EpisodeResultsText = @($EpisodeResults | ForEach-Object {
                    if ([bool]$_.success) { "成功" } else { "失败" }
                }) -join "、"
            }
        } catch {
            Write-Warning "Unable to read episode results for ${TaskName}: $_"
        }
    }

    $Status = if ($ExitCode -eq 0) { "marker_missing" } else { "failed" }
    $Marker = Get-ChildItem -Path $TaskOutput -Filter "success_rate_*_*.txt" `
        -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($null -ne $Marker -and $Marker.Name -match '^success_rate_(\d+)_(\d+)(?:_\d+)?\.txt$') {
        $Successes = [int]$Matches[1]
        $CompletedRuns = [int]$Matches[2]
        $SuccessRate = [math]::Round(100.0 * $Successes / $CompletedRuns, 2)
        $Status = if ($ExitCode -eq 0) { "completed" } else { "completed_nonzero_exit" }
        $EpisodeSuccesses = @($EpisodeResults | Where-Object { [bool]$_.success }).Count
        if ($EpisodeResults.Count -ne $CompletedRuns -or $EpisodeSuccesses -ne $Successes) {
            $Status = "episode_results_mismatch"
        }
    } elseif ($EpisodeResults.Count -gt 0) {
        $Successes = @($EpisodeResults | Where-Object { [bool]$_.success }).Count
        $CompletedRuns = $EpisodeResults.Count
        $SuccessRate = [math]::Round(100.0 * $Successes / $CompletedRuns, 2)
        $Status = if ($ExitCode -eq 0) { "incomplete" } else { "failed_partial" }
    }

    $SchedulingRows = @($EpisodeResults | ForEach-Object { $_.scheduling } | Where-Object { $null -ne $_ })
    $LatencyP95Values = @($SchedulingRows | ForEach-Object { $_.latency_p95_ms } | Where-Object { $null -ne $_ })
    $LatencyEmaValues = @($SchedulingRows | ForEach-Object { $_.latency_ema_ms } | Where-Object { $null -ne $_ })
    $LatencyP95 = if ($LatencyP95Values.Count) { [math]::Round((($LatencyP95Values | Measure-Object -Average).Average), 3) } else { $null }
    $LatencyEma = if ($LatencyEmaValues.Count) { [math]::Round((($LatencyEmaValues | Measure-Object -Average).Average), 3) } else { $null }
    $StaleDiscarded = [int](($SchedulingRows | ForEach-Object { [int]$_.stale_discarded } | Measure-Object -Sum).Sum)
    $UnderflowCount = [int](($SchedulingRows | ForEach-Object { [int]$_.underflow_count } | Measure-Object -Sum).Sum)
    $HoldLastCount = [int](($SchedulingRows | ForEach-Object { [int]$_.hold_last_count } | Measure-Object -Sum).Sum)
    $PrefetchFailures = [int](($SchedulingRows | ForEach-Object { [int]$_.prefetch_failures } | Measure-Object -Sum).Sum)

    $Results += [pscustomobject]@{
        Model = $CheckpointRunName
        Task = $TaskName
        ExecutionMode = $ExecutionMode
        EpisodeResults = $EpisodeResultsText
        Successes = $Successes
        Runs = $CompletedRuns
        SuccessRatePercent = $SuccessRate
        LatencyP95Ms = $LatencyP95
        LatencyEmaMs = $LatencyEma
        StaleDiscarded = $StaleDiscarded
        UnderflowCount = $UnderflowCount
        HoldLastCount = $HoldLastCount
        PrefetchFailures = $PrefetchFailures
        ExitCode = $ExitCode
        Status = $Status
    }
    Write-SummaryTables -Rows $Results -CsvPath $CsvPath -MarkdownPath $MarkdownPath

    Write-Host ""
    Write-ConsoleSummary -Rows $Results -Title "Completed-task summary:"
}

$FailedCount = @($Results | Where-Object { $_.Status -ne "completed" }).Count
$AllResults += $Results
Write-AggregateSummaryTables -Rows $AllResults -CsvPath $AggregateCsvPath `
    -MarkdownPath $AggregateMarkdownPath
Write-Host "============================================================" -ForegroundColor DarkGray
Write-Host "Model evaluation finished: $CheckpointRunName" -ForegroundColor Cyan
Write-ConsoleSummary -Rows $Results -Title "Final per-episode results:"
Write-Host "Success-rate table: $MarkdownPath"
Write-Host "CSV table: $CsvPath"
if ($FailedCount -gt 0) {
    Write-Error "$FailedCount task(s) did not complete cleanly. Check logs under $LogDir." -ErrorAction Continue
}
}

$TotalFailedCount = @($AllResults | Where-Object { $_.Status -ne "completed" }).Count
Write-Host "============================================================" -ForegroundColor DarkGray
Write-Host "All checkpoint evaluations finished." -ForegroundColor Cyan
Write-Host "Models: $($EvaluationPlans.Count); task evaluations: $($AllResults.Count)"
Write-Host "Aggregate Markdown: $AggregateMarkdownPath"
Write-Host "Aggregate CSV: $AggregateCsvPath"
if ($TotalFailedCount -gt 0) {
    Write-Error "$TotalFailedCount task evaluation(s) did not complete cleanly." -ErrorAction Continue
    exit 1
}
exit 0
