$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$sourceRunDir = Join-Path $projectRoot "training_runs\vits_personal\stable_finetune_best_gpu_pinned-April-04-2026_10+56PM-17d46f6"
$restoreCheckpoint = Join-Path $sourceRunDir "best_model_48562.pth"

if (-not (Test-Path $python)) {
    throw "Python venv not found at $python"
}

if (-not (Test-Path $sourceRunDir)) {
    throw "Source run directory not found at $sourceRunDir"
}

if (-not (Test-Path $restoreCheckpoint)) {
    throw "Restore checkpoint not found at $restoreCheckpoint"
}

$existing = Get-CimInstance Win32_Process |
    Where-Object {
        $_.Name -eq "python.exe" -and
        $_.CommandLine -like "*train_vits.py*" -and
        $_.ProcessId -ne $PID
    }

if ($existing) {
    throw "train_vits.py is already running. Stop the active training job before starting a new refinement run."
}

Write-Host "Starting cleaned refinement from: $restoreCheckpoint"
Write-Host "Using cleaned splits: processed_dataset\\metadata_clean_train.csv and processed_dataset\\metadata_clean_val.csv"

& $python train_vits.py `
    --output-path training_runs\vits_personal `
    --run-name male_refine_cleaned_lr5e5 `
    --restore-path $restoreCheckpoint `
    --device-index 0 `
    --save-step 500 `
    --save-n-checkpoints 0 `
    --batch-size 2 `
    --grad-accum 1 `
    --workers 0 `
    --grad-clip 1.0 `
    --lr-gen 0.00005 `
    --lr-disc 0.00005
