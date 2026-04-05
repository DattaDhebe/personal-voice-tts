$ErrorActionPreference = "SilentlyContinue"

$targets = Get-CimInstance Win32_Process |
    Where-Object { $_.Name -eq "python.exe" -and $_.CommandLine -like "*train_vits.py*" }

if (-not $targets) {
    Write-Host "No active train_vits.py process found."
    exit 0
}

$targets | ForEach-Object {
    Write-Host "Stopping training process $($_.ProcessId)"
    Stop-Process -Id $_.ProcessId -Force
}

Write-Host "Training stopped."
