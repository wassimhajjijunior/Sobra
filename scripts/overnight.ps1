# Overnight measurement nights. Start before leaving the laptop, charger plugged in.
#   powershell -ExecutionPolicy Bypass -File scripts\overnight.ps1 -Night 1   # HPO (~6-10 h)
#   powershell -ExecutionPolicy Bypass -File scripts\overnight.ps1 -Night 2   # main campaign (~8-10 h)
#   powershell -ExecutionPolicy Bypass -File scripts\overnight.ps1 -Night 3   # hardware ablation (~4-6 h)
# Every step is resumable: if the night is interrupted, run the same command again.
param([Parameter(Mandatory = $true)][ValidateSet(1, 2, 3)][int]$Night)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "results\runs\night$Night.log"
New-Item -ItemType Directory -Force "results\runs" | Out-Null

Write-Host "Checklist: charger plugged in, Wi-Fi off, apps closed, Windows Update paused, laptop on a hard surface."
Write-Host "Logging to $log. Starting in 30 s (Ctrl+C to abort)..."
Start-Sleep -Seconds 30

switch ($Night) {
    1 { uv run python -m sobria.hpo campaign --trials 20 --threads 4 --cores P *>> $log }
    2 { uv run python -m sobria.run campaign configs/campaign_main.yaml *>> $log
        uv run python scripts/measure_dataprep.py *>> $log
        uv run python -m sobria.analysis results/runs/main *>> $log }
    3 { uv run python -m sobria.run campaign configs/campaign_hardware.yaml *>> $log }
}
Write-Host "Night $Night finished. See $log"
