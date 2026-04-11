$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$runDir = Join-Path $projectRoot "training_runs\vits_personal\male_refine_cleaned_lr5e5-April-05-2026_10+12PM-17d46f6"

if (-not (Test-Path $python)) {
    throw "Python venv not found at $python"
}

if (-not (Test-Path $runDir)) {
    throw "Run directory not found at $runDir"
}

Write-Host "Watching checkpoints under: $runDir"
Write-Host "Generating sample WAVs every 2000 steps on CPU."

& $python generate_checkpoint_samples.py `
    --run-dir $runDir `
    --every-steps 2000 `
    --watch `
    --poll-seconds 30 `
    --device cpu
