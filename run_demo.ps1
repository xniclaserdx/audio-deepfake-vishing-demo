[CmdletBinding()]
param(
    [ValidateSet("Auto", "Gpu", "Cpu")]
    [string]$Device = "Auto",
    [switch]$DownloadData,
    [switch]$RebuildDemo,
    [ValidateRange(3, 100)]
    [int]$SamplesPerClass = 8
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSCommandPath
Set-Location $repoRoot
$cacheRoot = Join-Path $env:LOCALAPPDATA "AudioDeepfakeVishingDemo\huggingface"
New-Item -ItemType Directory -Force -Path $cacheRoot | Out-Null
$env:HF_HOME = $cacheRoot

function Invoke-Checked {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )

    & $Executable @Arguments
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Executable $($Arguments -join ' ')"
    }
}

$venvPython = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    & (Join-Path $repoRoot "setup.ps1") -Device $Device -SkipModelDownload
}

if ($DownloadData) {
    & (Join-Path $repoRoot "download_data.ps1")
}

$demoData = Join-Path $repoRoot "demo_data"
$demoPredictions = Join-Path $repoRoot "demo_predictions"
$demoReady = (Test-Path (Join-Path $demoPredictions "predictions_clean.csv")) -and
             (Test-Path (Join-Path $demoPredictions "predictions_noise.csv")) -and
             (Test-Path (Join-Path $demoData "test_clean\real")) -and
             (Test-Path (Join-Path $demoData "test_clean\fake")) -and
             (Test-Path (Join-Path $demoData "test_noise\real")) -and
             (Test-Path (Join-Path $demoData "test_noise\fake"))
$dataReady = (Test-Path (Join-Path $repoRoot "data\real")) -and (Test-Path (Join-Path $repoRoot "data\fake"))

if (-not $demoReady -or $RebuildDemo) {
    if (-not $dataReady) {
        throw "No local demo data exists. Run: powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -DownloadData"
    }

    $cpuArgument = if ($Device -eq "Cpu") { @("--cpu") } else { @() }
    $buildArguments = @(
        "build_demo.py",
        "--data-dir", "data",
        "--samples-per-class", $SamplesPerClass
    ) + $cpuArgument
    Invoke-Checked $venvPython $buildArguments
}

Write-Host "Opening the listening game at http://127.0.0.1:5000"
Start-Job -ScriptBlock {
    Start-Sleep -Seconds 2
    Start-Process "http://127.0.0.1:5000"
} | Out-Null
Invoke-Checked $venvPython @("game_app.py")
