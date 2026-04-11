$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$logPath = Join-Path $projectRoot "training_runs\vits_personal\male_refine_cleaned_lr5e5_stderr.log"

if (-not (Test-Path $logPath)) {
    throw "Training log not found at $logPath"
}

Get-Content $logPath -Wait -Tail 80
