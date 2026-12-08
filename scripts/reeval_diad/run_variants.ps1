# ============================================================================
# Matched B4 controls on both ground-truth re-evaluations (DIAD2024, CICIoT2023):
# 8 variants x 3 seeds x 2 datasets = 48 jobs, run -Parallel at a time.
# Finished jobs (evaluation_test.json present) are skipped, so the same command
# continues an interrupted queue. Keeps Windows from sleeping while it runs.
#
#   powershell -ExecutionPolicy Bypass -File scripts\reeval_diad\run_variants.ps1
#   options: -Parallel 4   -Roots reeval_diad,reeval_cic   -Seeds 42,123,2026
# Progress: experiments\variants_logs\queue.log (one line per started/finished job)
# ============================================================================
param(
    [int]$Parallel = 4,
    [string[]]$Roots = @("reeval_diad", "reeval_cic"),
    [int[]]$Seeds = @(42, 123, 2026),
    [string[]]$Variants = @("rules", "nofuzzy", "shuffled", "noL9", "full", "link_only", "pbrs", "scalar")
)
Add-Type -Namespace W32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][W32.Power]::SetThreadExecutionState([uint32]"0x80000001")
$Proj = Split-Path (Split-Path $PSScriptRoot)
$Logs = Join-Path $Proj "experiments\variants_logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$Q = Join-Path $Logs "queue.log"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"; $env:OMP_NUM_THREADS = "4"

$jobs = foreach ($v in $Variants) { foreach ($r in $Roots) { foreach ($s in $Seeds) { [pscustomobject]@{v=$v; r=$r; s=$s} } } }
$todo = @($jobs | Where-Object { -not (Test-Path "$Proj\experiments\$($_.r)\seed_$($_.s)\variants\$($_.v)\evaluation_test.json") })
"#### $(Get-Date -Format s) queue start: $($todo.Count) of $($jobs.Count) jobs to run, $Parallel in parallel" | Tee-Object -FilePath $Q -Append
$running = @()
foreach ($j in $todo) {
    while (@($running | Where-Object { -not $_.p.HasExited }).Count -ge $Parallel) { Start-Sleep 30 }
    foreach ($x in @($running | Where-Object { $_.p.HasExited -and -not $_.done })) {
        $x.done = $true; "$(Get-Date -Format s) END   $($x.name) exit=$($x.p.ExitCode)" | Tee-Object -FilePath $Q -Append
    }
    $name = "$($j.r)_seed$($j.s)_$($j.v)"
    $log = Join-Path $Logs "$name.log"
    $p = Start-Process python -ArgumentList @("`"$Proj\scripts\reeval_diad\run_variant.py`"", "--root", "`"$Proj\experiments\$($j.r)`"",
            "--seed", "$($j.s)", "--variant", $j.v) -RedirectStandardOutput $log -RedirectStandardError "$log.err" -NoNewWindow -PassThru
    $running += [pscustomobject]@{p=$p; name=$name; done=$false}
    "$(Get-Date -Format s) START $name" | Tee-Object -FilePath $Q -Append
}
while (@($running | Where-Object { -not $_.p.HasExited }).Count -gt 0) { Start-Sleep 30 }
foreach ($x in @($running | Where-Object { -not $_.done })) { "$(Get-Date -Format s) END   $($x.name) exit=$($x.p.ExitCode)" | Tee-Object -FilePath $Q -Append }
"#### $(Get-Date -Format s) queue finished" | Tee-Object -FilePath $Q -Append
