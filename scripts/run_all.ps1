# SobrIA: one-command measurement night.
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1                  # compact profile, everything (~8 h)
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Profile full    # 20 HPO trials, 5 repetitions (~19 h)
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Step preflight  # only the 2-minute check
# Steps: preflight -> hpo -> main -> dataprep -> analysis. Every step is resumable: if the night is
# interrupted, run the same command again and finished work is skipped.
param(
    [ValidateSet("compact", "full")][string]$Profile = "compact",
    [ValidateSet("all", "preflight", "hpo", "main", "analysis", "hardware")][string]$Step = "all"
)

# "Continue", not "Stop": in Windows PowerShell 5.1, "Stop" aborts on the first stderr line of a
# redirected native command (CodeCarbon and LightGBM print warnings there). Exit codes are checked.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force "results\runs" | Out-Null
$log = "results\runs\night_{0}_{1}.log" -f $Profile, (Get-Date -Format "yyyyMMdd_HHmm")
$trials = if ($Profile -eq "compact") { 10 } else { 20 }
$idle = if ($Profile -eq "compact") { 30 } else { 60 }
$campaign = if ($Profile -eq "compact") { "configs\campaign_compact.yaml" } else { "configs\campaign_main.yaml" }

function Invoke-Step([string]$Name, [string[]]$Arguments) {
    $start = Get-Date
    Write-Host "=== $Name started $start"
    Add-Content -Path $log -Value "=== $Name started $start" -Encoding UTF8
    # cmd redirection writes the programs' UTF-8 output as is (PowerShell 5.1 ">>" writes UTF-16).
    cmd /c "uv run $($Arguments -join ' ') >> `"$log`" 2>&1"
    $code = $LASTEXITCODE
    $minutes = [int]((Get-Date) - $start).TotalMinutes
    Write-Host "=== $Name finished with exit code $code after $minutes min"
    Add-Content -Path $log -Value "=== $Name finished with exit code $code after $minutes min" -Encoding UTF8
    if ($code -ne 0) {
        Write-Host "Step '$Name' failed: see $log (last lines below). Fix, then run the same command again." -ForegroundColor Red
        Get-Content $log -Tail 25
        exit $code
    }
}

Write-Host "SobrIA measurement night: profile=$Profile step=$Step, log=$log"
if ($Step -eq "all") {
    Write-Host "Checklist: charger plugged in; Docker Desktop quit + 'wsl --shutdown'; Chrome, Notion, Teams,"
    Write-Host "OneDrive closed; Windows Update paused; laptop on a hard surface; do not touch it until the end."
    Write-Host "Sleep is prevented automatically. Starting in 30 s (Ctrl+C to abort)..."
    Start-Sleep -Seconds 30
}

if ($Step -in @("all", "preflight")) { Invoke-Step "preflight" @("python", "scripts\preflight.py") }
if ($Step -in @("all", "hpo")) {
    Invoke-Step "hpo" @("python", "-m", "sobria.hpo", "campaign", "--trials", "$trials",
                        "--threads", "4", "--cores", "P", "--idle-s", "$idle")
}
if ($Step -in @("all", "main")) {
    Invoke-Step "main campaign" @("python", "-m", "sobria.run", "campaign", $campaign)
    if (-not (Test-Path "results\runs\dataprep.jsonl")) {
        Invoke-Step "data preparation energy" @("python", "scripts\measure_dataprep.py")
    }
}
if ($Step -in @("all", "analysis")) {
    Invoke-Step "analysis" @("python", "-m", "sobria.analysis", "results\runs\main")
    Invoke-Step "notebook" @("jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                             "notebooks\analysis.ipynb")
}
if ($Step -eq "hardware") {
    Invoke-Step "hardware ablation [optional]" @("python", "-m", "sobria.run", "campaign", "configs\campaign_hardware.yaml")
}

Write-Host "`nDone. Now publish the results:" -ForegroundColor Green
Write-Host "  git add results configs\best_params.yaml notebooks\analysis.ipynb"
Write-Host "  git commit -m `"Measurement campaign results ($Profile)`""
Write-Host "  git push"
