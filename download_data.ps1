[CmdletBinding()]
param(
    [string]$StorageRoot,
    [string]$DataDir,
    [ValidateRange(3, 100000)]
    [int]$LimitPerClass = 5000
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSCommandPath
Set-Location $repoRoot
$cacheRoot = Join-Path $env:LOCALAPPDATA "AudioDeepfakeVishingDemo\huggingface"
New-Item -ItemType Directory -Force -Path $cacheRoot | Out-Null
$env:HF_HOME = $cacheRoot

if ([string]::IsNullOrWhiteSpace($StorageRoot)) {
    $StorageRoot = Join-Path $repoRoot "downloads"
}
if ([string]::IsNullOrWhiteSpace($DataDir)) {
    $DataDir = Join-Path $repoRoot "data"
}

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
$hf = Join-Path $repoRoot ".venv\Scripts\hf.exe"
if (-not (Test-Path $venvPython) -or -not (Test-Path $hf)) {
    throw "Dependencies are missing. First run: powershell -ExecutionPolicy Bypass -File .\setup.ps1"
}

$mailabsRoot = Join-Path $StorageRoot "m-ailabs"
$mlaadRoot = Join-Path $StorageRoot "MLAAD"
$archivePath = Join-Path $mailabsRoot "de_DE.tgz"
New-Item -ItemType Directory -Force -Path $mailabsRoot, $mlaadRoot, $DataDir | Out-Null

$mailabsWav = Get-ChildItem -Path $mailabsRoot -Recurse -Filter *.wav -File -ErrorAction SilentlyContinue | Select-Object -First 1
$extracting = Join-Path $mailabsRoot ".extracting"
if ($null -eq $mailabsWav -or (Test-Path $extracting)) {
    if (-not (Test-Path $archivePath)) {
        Write-Host "Downloading M-AILABS German real-speech archive (about 20 GB)..."
        Invoke-Checked "curl.exe" @(
            "--fail", "-L", "--retry", "10", "-C", "-", "-o", "$archivePath.part",
            "https://ics.tau-ceti.space/data/Training/stt_tts/de_DE.tgz"
        )
        Rename-Item -LiteralPath "$archivePath.part" -NewName "de_DE.tgz"
    }

    Write-Host "Extracting M-AILABS..."
    New-Item -ItemType File -Force -Path $extracting | Out-Null
    Invoke-Checked "tar.exe" @("-xzf", $archivePath, "-C", $mailabsRoot)
    Remove-Item -LiteralPath $extracting
}

$mlaadWav = Get-ChildItem -Path (Join-Path $mlaadRoot "fake\de") -Recurse -Filter *.wav -File -ErrorAction SilentlyContinue | Select-Object -First 1
$downloading = Join-Path $mlaadRoot ".downloading"
if ($null -eq $mlaadWav -or (Test-Path $downloading)) {
    Write-Host "Checking Hugging Face login for MLAAD..."
    & $hf auth whoami
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Follow the Hugging Face login prompt."
        Invoke-Checked $hf @("auth", "login")
    }

    New-Item -ItemType File -Force -Path $downloading | Out-Null
    Invoke-Checked $venvPython @(
        "download_mlaad.py",
        "--output", $mlaadRoot,
        "--cache-dir", $cacheRoot
    )
    Remove-Item -LiteralPath $downloading
}

$realData = Get-ChildItem -Path (Join-Path $DataDir "real") -Filter *.wav -File -ErrorAction SilentlyContinue | Select-Object -First 1
$fakeData = Get-ChildItem -Path (Join-Path $DataDir "fake") -Filter *.wav -File -ErrorAction SilentlyContinue | Select-Object -First 1
$staging = Join-Path $DataDir ".staging"
if (($null -eq $realData) -xor ($null -eq $fakeData)) {
    if (-not (Test-Path $staging)) {
        throw "Only one class has audio in $DataDir. Choose an empty -DataDir to preserve those files."
    }
}
if ($null -eq $realData -or $null -eq $fakeData -or (Test-Path $staging)) {
    $storageDrive = (Split-Path -Qualifier (Resolve-Path $StorageRoot)).TrimEnd(':')
    $dataDrive = (Split-Path -Qualifier (Resolve-Path $DataDir)).TrimEnd(':')
    $mode = if ($storageDrive -eq $dataDrive) { "hardlink" } else { "copy" }

    Write-Host "Preparing a balanced local data layout ($LimitPerClass WAVs per class; mode=$mode)..."
    New-Item -ItemType File -Force -Path $staging | Out-Null
    Invoke-Checked $venvPython @(
        "prepare_data.py",
        "--real-root", $mailabsRoot,
        "--fake-root", (Join-Path $mlaadRoot "fake\de"),
        "--output", $DataDir,
        "--limit-per-class", $LimitPerClass,
        "--mode", $mode
    )
    Remove-Item -LiteralPath $staging
}

Write-Host "Data is ready in: $DataDir"
