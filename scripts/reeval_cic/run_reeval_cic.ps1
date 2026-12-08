# ============================================================================
# CICIoT2023 ground-truth re-evaluation (labels = dataset labels, split by
# part file). Same stages as the DIAD2024 run (scripts\reeval_diad), with the
# CICIoT2023 data builder. Logs to experiments\reeval_cic\logs\run.log.
#
# Usage (PowerShell, from any folder):
#   powershell -ExecutionPolicy Bypass -File scripts\reeval_cic\run_reeval_cic.ps1 -Smoke
#       quick end-to-end check (about 10-20 minutes), writes experiments\reeval_cic_smoke
#   powershell -ExecutionPolicy Bypass -File scripts\reeval_cic\run_reeval_cic.ps1
#       full run, seeds 42,123,2026 (about 13 hours per seed on one GPU)
# Options:
#   -Seeds 42,123,2026        seeds to train (default)
#   -SkipData -SkipDetector   reuse data / detectors that are already built
#   -Cpu                      run on the CPU
#   $env:CIC_RAW = "<folder with part-*.csv>"   if the raw data are elsewhere
# Follow progress in another window:
#   Get-Content experiments\reeval_cic\logs\run.log -Wait
# A stopped run can be continued by running the same command again: existing
# data and detectors are reused automatically and training resumes from its
# checkpoints. Use -Rebuild to start from scratch. The script keeps Windows
# from sleeping while it runs.
# ============================================================================
param(
    [int[]]$Seeds = @(42, 123, 2026),
    [switch]$Smoke,
    [switch]$SkipData,
    [switch]$SkipDetector,
    [switch]$Rebuild,     # start from scratch: rebuild data, retrain detectors, clear seed folders
    [switch]$Cpu
)
# Keep Windows awake while the run is active (sleep pauses training).
Add-Type -Namespace W32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][W32.Power]::SetThreadExecutionState([uint32]"0x80000001")   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$ErrorActionPreference = "Stop"
$Here    = $PSScriptRoot
$Diad    = Join-Path (Split-Path $PSScriptRoot) "reeval_diad"
$Root    = Join-Path (Split-Path (Split-Path $PSScriptRoot)) "experiments\reeval_cic"
if ($Smoke) { $Root = "$Root`_smoke"; $Seeds = @(42) }
$Logs = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$RunLog = Join-Path $Logs "run.log"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
if ($Cpu) { $env:CUDA_VISIBLE_DEVICES = "-1" } else { Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue }

function Stage([string]$Name, [string[]]$PyArgs) {
    $t0 = Get-Date
    "==== [$($t0.ToString('yyyy-MM-dd HH:mm:ss'))] START $Name" | Tee-Object -FilePath $RunLog -Append
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & python @PyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $RunLog -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) {
        "==== FAILED $Name (exit $code)" | Tee-Object -FilePath $RunLog -Append
        exit $code
    }
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    "==== DONE  $Name in $mins min" | Tee-Object -FilePath $RunLog -Append
}

$SmokeFlag = @(); if ($Smoke) { $SmokeFlag = @("--smoke") }
"#### CICIoT2023 re-evaluation started $(Get-Date)  root=$Root  seeds=$($Seeds -join ',')  device=$(if ($Cpu) {'CPU'} else {'GPU'})" | Tee-Object -FilePath $RunLog -Append

# Re-running must not rebuild data or retrain detectors under existing agent
# checkpoints (that would mix artefacts of different detectors). Existing
# outputs are therefore reused unless -Rebuild is given, which also clears the
# seed folders so that no stale checkpoint is resumed.
$HaveData = Test-Path "$Root\data\manifest.json"
$HaveDet  = Test-Path "$Root\detectors\detector_report.json"
if ($Rebuild) {
    "#### -Rebuild: removing data, detectors and seed folders under $Root" | Tee-Object -FilePath $RunLog -Append
    Get-ChildItem $Root -Directory | Where-Object { $_.Name -in @("data", "detectors") -or $_.Name -like "seed_*" } |
        Remove-Item -Recurse -Force -Confirm:$false
    $HaveData = $false; $HaveDet = $false
}
if ($HaveData -and -not $SkipData) { "  data already built -> reused (use -Rebuild to rebuild)" | Tee-Object -FilePath $RunLog -Append; $SkipData = $true }
if ($HaveDet -and -not $SkipDetector) { "  detectors already trained -> reused (use -Rebuild to retrain)" | Tee-Object -FilePath $RunLog -Append; $SkipDetector = $true }
if (-not $SkipData) { Stage "1 build dataset (CICIoT2023)" (@("$Here\build_dataset_cic.py", "--out", "$Root\data") + $SmokeFlag) }
if (-not $SkipDetector) {
    $ep = if ($Smoke) { "2" } else { "20" }
    Stage "2 train detectors" @("$Diad\train_detectors.py", "--root", $Root, "--epochs", $ep)
}
foreach ($s in $Seeds) {
    # a seed that has been evaluated is finished: never retrain it on a re-run
    if (Test-Path "$Root\seed_$s\evaluation_test.json") {
        "  seed $s already evaluated -> skipped (use -Rebuild to redo)" | Tee-Object -FilePath $RunLog -Append
        continue
    }
    Stage "3 train agents (seed $s)" (@("$Diad\train_agents.py", "--root", $Root, "--seed", "$s") + $SmokeFlag)
    Stage "4 evaluate (seed $s)"     @("$Diad\evaluate.py", "--root", $Root, "--seed", "$s")
}
Stage "5 summarise all seeds" @("$Diad\summarise.py", $Root)
Stage "6 paper tables"        @("$Diad\paper_tables_gt.py", $Root)
"#### CICIoT2023 re-evaluation finished $(Get-Date)" | Tee-Object -FilePath $RunLog -Append
