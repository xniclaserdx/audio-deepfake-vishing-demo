$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$distDir = Join-Path $projectRoot 'dist'
$stagingDir = Join-Path $distDir 'submission-staging'
$zipPath = Join-Path $distDir 'Niclas_Erdmann_Deepfake_Trainer_Abgabe_2026-06-29.zip'

$excludedRootDirs = @(
  '.git',
  '.venv',
  '.vscode',
  '__pycache__',
  '.pytest_cache',
  '.mypy_cache',
  '.ruff_cache',
  '.cache',
  'data',
  'hf-cache',
  'dist'
)

$forbiddenExtensions = @(
  '.wav',
  '.mp3',
  '.flac',
  '.m4a',
  '.ogg',
  '.pyc',
  '.pyo'
)

$forbiddenRootFiles = @(
  'ps1.ps1',
  '.env',
  '.env.local'
)

New-Item -ItemType Directory -Force -Path $distDir | Out-Null

$distFullPath = [System.IO.Path]::GetFullPath($distDir)
$stagingFullPath = [System.IO.Path]::GetFullPath($stagingDir)
if (-not $stagingFullPath.StartsWith($distFullPath, [System.StringComparison]::OrdinalIgnoreCase)) {
  throw "Refusing to remove staging directory outside dist: $stagingFullPath"
}

if (Test-Path -LiteralPath $stagingDir) {
  Remove-Item -LiteralPath $stagingDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $stagingDir | Out-Null

Get-ChildItem -LiteralPath $projectRoot -Force | ForEach-Object {
  if ($excludedRootDirs -contains $_.Name) {
    return
  }

  if (-not $_.PSIsContainer -and $forbiddenRootFiles -contains $_.Name) {
    return
  }

  if (-not $_.PSIsContainer -and $forbiddenExtensions -contains $_.Extension.ToLowerInvariant()) {
    return
  }

  Copy-Item -LiteralPath $_.FullName -Destination $stagingDir -Recurse -Force
}

Get-ChildItem -LiteralPath $stagingDir -Recurse -File | Where-Object {
  $forbiddenExtensions -contains $_.Extension.ToLowerInvariant()
} | Remove-Item -Force

if (Test-Path -LiteralPath $zipPath) {
  Remove-Item -LiteralPath $zipPath -Force
}

Compress-Archive -Path (Join-Path $stagingDir '*') -DestinationPath $zipPath -Force
Remove-Item -LiteralPath $stagingDir -Recurse -Force

Write-Host "Created submission zip:"
Write-Host $zipPath
