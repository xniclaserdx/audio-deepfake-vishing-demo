[CmdletBinding()]
param(
    [ValidateSet("Auto", "Gpu", "Cpu")]
    [string]$Device = "Auto",
    [switch]$SkipModelDownload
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
if (Test-Path $venvPython) {
    Invoke-Checked $venvPython @(
        "-c",
        "import sys; assert sys.version_info >= (3, 11), 'This .venv needs Python 3.11 or newer'; print('Using existing Python', sys.version.split()[0])"
    )
} else {
    $pyLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($null -eq $pyLauncher) {
        $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    }
    if ($null -eq $pyLauncher) {
        throw "Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/ and run this script again."
    }

    $availablePythons = & $pyLauncher.Source -0p
    if ($LASTEXITCODE -ne 0) {
        throw "Could not inspect the installed Python runtimes."
    }
    $pythonSelector = if ($availablePythons -match "3\.11") { "-3.11" } else { "-3" }
    Invoke-Checked $pyLauncher.Source @(
        $pythonSelector,
        "-c",
        "import sys; assert sys.version_info >= (3, 11), 'Install Python 3.11 or newer'; print('Using Python', sys.version.split()[0])"
    )

    Write-Host "Creating .venv..."
    Invoke-Checked $pyLauncher.Source @($pythonSelector, "-m", "venv", ".venv")
}

Invoke-Checked $venvPython @("-m", "pip", "install", "--upgrade", "pip")

if ($Device -eq "Gpu") {
    $useGpu = $true
} elseif ($Device -eq "Cpu") {
    $useGpu = $false
} else {
    $useGpu = $null -ne (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)
}

$torchRequirements = if ($useGpu) {
    "requirements-torch-gpu.txt"
} else {
    "requirements-torch-cpu.txt"
}

Write-Host "Installing PyTorch runtime ($torchRequirements)..."
Invoke-Checked $venvPython @("-m", "pip", "install", "-r", $torchRequirements)

Write-Host "Installing project dependencies..."
Invoke-Checked $venvPython @("-m", "pip", "install", "-r", "requirements.txt")

Invoke-Checked $venvPython @(
    "-c",
    "import torch; print(f'PyTorch {torch.__version__}; CUDA available: {torch.cuda.is_available()}')"
)

if ($useGpu) {
    $cudaCheck = ((& $venvPython -c "import torch; print(torch.cuda.is_available())" | Select-Object -Last 1) -as [string]).Trim()
    if ($LASTEXITCODE -ne 0 -or $cudaCheck -ne "True") {
        Write-Warning "The GPU wheel is installed, but CUDA is not currently available. Check the NVIDIA driver or rerun with -Device Cpu."
    }
}

if (-not $SkipModelDownload) {
    Write-Host "Caching the Wav2Vec2 base model for offline-ready inference..."
    $downloadCommand = "from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model; name='facebook/wav2vec2-base'; Wav2Vec2FeatureExtractor.from_pretrained(name); Wav2Vec2Model.from_pretrained(name); print('Wav2Vec2 cache ready.')"
    $downloaded = $false
    for ($attempt = 1; $attempt -le 2; $attempt++) {
        & $venvPython -c $downloadCommand
        if ($LASTEXITCODE -eq 0) {
            $downloaded = $true
            break
        }
        if ($attempt -eq 1) {
            Write-Warning "Wav2Vec2 cache download was interrupted. Retrying once..."
            Start-Sleep -Seconds 3
        }
    }
    if (-not $downloaded) {
        throw "Could not cache facebook/wav2vec2-base. Check the internet connection and run setup.ps1 again."
    }
}

Write-Host "Setup complete. Start the demo with: powershell -ExecutionPolicy Bypass -File .\run_demo.ps1"
