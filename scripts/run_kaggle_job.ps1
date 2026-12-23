param(
    [Parameter(Mandatory=$true)][string]$KernelDir,
    [Parameter(Mandatory=$true)][string]$KernelId,
    [Parameter(Mandatory=$false)][string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$env:KAGGLE_API_TOKEN = (Get-Content "$env:USERPROFILE\.kaggle\access_token" -Raw).Trim()

Write-Host "Pushing Kaggle kernel from $KernelDir ..."
& "$PSScriptRoot\..\.venv\Scripts\kaggle.exe" kernels push -p $KernelDir
if ($LASTEXITCODE -ne 0) {
    throw "kaggle kernels push failed with exit code $LASTEXITCODE"
}

Write-Host "Polling status for $KernelId ..."
while ($true) {
    $status = & "$PSScriptRoot\..\.venv\Scripts\kaggle.exe" kernels status $KernelId 2>&1 | Out-String
    Write-Host "$(Get-Date -Format 'HH:mm:ss') -> $($status.Trim())"
    if ($status -match "complete") {
        break
    }
    if ($status -match "error|cancel") {
        throw "Kaggle kernel failed: $status"
    }
    Start-Sleep -Seconds 30
}

if ($OutputDir -ne "") {
    New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
    Write-Host "Pulling outputs to $OutputDir ..."
    & "$PSScriptRoot\..\.venv\Scripts\kaggle.exe" kernels output $KernelId -p $OutputDir
}
