$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$runDir = Get-ChildItem -Path "training_runs\vits_personal\" -Directory -Filter "male_refine*" | Sort-Object LastWriteTime -Descending | Select-Object -First 1

if (-not $runDir) {
    Write-Host "No training run directory found"
    exit 1
}

$logFile = Join-Path $runDir.FullName "trainer_0_log.txt"

if (-not (Test-Path $logFile)) {
    Write-Host "Log file not found at $logFile"
    exit 1
}

Write-Host "Monitoring training log: $logFile"
Write-Host "Press Ctrl+C to exit" -ForegroundColor Yellow
Write-Host ""

while ($true) {
    Clear-Host
    Write-Host "Training Progress - Updated every 3 seconds (Press Ctrl+C to exit)" -ForegroundColor Green
    Write-Host ""
    Get-Content $logFile -Tail 40
    Write-Host ""
    Write-Host "Last updated: $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Gray
    Start-Sleep -Seconds 3
}
