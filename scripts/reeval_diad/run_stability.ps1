# Assessment U4: stability and counterfactual consistency of the rule explanations.
# Runs scripts/reeval_diad/stability.py on both ground-truth roots (no training).
# Usage (from any folder):
#   powershell -ExecutionPolicy Bypass -File scripts\reeval_diad\run_stability.ps1
$ErrorActionPreference = "Continue"   # python warnings on stderr must not stop the run
$proj = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $proj
$logDir = Join-Path $proj "experiments\variants_logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
foreach ($r in "reeval_diad", "reeval_cic") {
    $log = Join-Path $logDir "stability_$r.log"
    Write-Host "$(Get-Date -Format s) START stability $r  (log: $log)"
    python -X utf8 "scripts\reeval_diad\stability.py" "experiments\$r" 2>&1 | Tee-Object -FilePath $log
    if ($LASTEXITCODE -ne 0) { Write-Host "$(Get-Date -Format s) FAILED $r (exit $LASTEXITCODE)"; exit 1 }
    Write-Host "$(Get-Date -Format s) END   stability $r"
}
Write-Host "Done: experiments\reeval_diad\stability.json and experiments\reeval_cic\stability.json"
