$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$runDir = Join-Path $projectRoot "training_runs\vits_personal\stable_finetune_best_gpu_pinned-April-04-2026_10+56PM-17d46f6"

if (-not (Test-Path $python)) {
    throw "Python venv not found at $python"
}

if (-not (Test-Path $runDir)) {
    throw "Run directory not found at $runDir"
}

$existing = Get-CimInstance Win32_Process |
    Where-Object {
        $_.Name -eq "python.exe" -and
        $_.CommandLine -like "*train_vits.py*" -and
        $_.ProcessId -ne $PID
    }

if ($existing) {
    throw "train_vits.py is already running. Stop the active training job before starting a new one."
}

$latestCheckpoint = Get-ChildItem -Path $runDir -File -Filter "checkpoint_*.pth" |
    Where-Object { $_.Length -gt 0 } |
    Sort-Object {
        if ($_.BaseName -match '^checkpoint_(\d+)$') { [int]$matches[1] } else { -1 }
    } |
    Select-Object -Last 1

if (-not $latestCheckpoint) {
    throw "No valid checkpoint_*.pth files found in $runDir"
}

Write-Host "Resuming from run directory: $runDir"
Write-Host "Latest checkpoint detected: $($latestCheckpoint.Name)"

& $python train_vits.py `
    --output-path training_runs\vits_personal `
    --run-name stable_finetune_best_gpu_pinned `
    --continue-path $runDir `
    --device-index 0 `
    --save-step 500 `
    --save-n-checkpoints 0 `
    --batch-size 2 `
    --grad-accum 1 `
    --workers 0 `
    --grad-clip 1.0 `
    --lr-gen 0.0001 `
    --lr-disc 0.0001
