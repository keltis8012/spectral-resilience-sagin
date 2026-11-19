# run_all.ps1 -- reproduce the numerical results of the manuscript (Windows).
# Usage: powershell -ExecutionPolicy Bypass -File run_all.ps1 [-SkipFigures]
param(
    [switch]$SkipFigures
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

$log = "outputs/core/log_runall.txt"
New-Item -ItemType Directory -Force -Path "outputs/core" | Out-Null
Set-Content -Path $log -Value ""

function Invoke-Step {
    param([string]$Script)
    $msg = "[run_all] python $Script"
    $msg | Tee-Object -FilePath $log -Append
    python $Script 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { throw "$Script failed with exit code $LASTEXITCODE" }
}

# core theory pipeline
Invoke-Step "scripts/run_core.py"
Invoke-Step "scripts/verify_core.py"

# certification, decision and capacity experiments
Invoke-Step "apps/e6_certification.py"
Invoke-Step "apps/e7_decision.py"
Invoke-Step "apps/e7_curves_fixed.py"
Invoke-Step "apps/e7_restricted_check.py"
Invoke-Step "apps/e7_saturation_finalize.py"
Invoke-Step "apps/e8_capacity_threats.py"

# baseline audit and ordering statistics
Invoke-Step "baselines/build_graphs.py"
Invoke-Step "baselines/run_axioms.py"
Invoke-Step "baselines/run_metrics.py"
Invoke-Step "baselines/run_tau.py"
Invoke-Step "baselines/run_epochs.py"
Invoke-Step "baselines/run_witness.py"

if (-not $SkipFigures) {
    Invoke-Step "scripts/make_figures_core.py"
    Invoke-Step "apps/figs_apps.py"
    Invoke-Step "baselines/make_fig_f6.py"
    Invoke-Step "apps/make_tables.py"
}

"[run_all] done; log in $log" | Tee-Object -FilePath $log -Append
