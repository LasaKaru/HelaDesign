<#
.SYNOPSIS
  Installs the optional AI worker into its own Python environment. The models are downloaded later, from the app.
.EXAMPLE
  .\setup-ai.ps1 -Cuda cu128
#>
param(
    # The folder with worker.py. In an installed app this script lies next to it.
    [string]$Worker = (Join-Path $PSScriptRoot 'worker'),
    [string]$Cuda = ''
)
$ErrorActionPreference = 'Stop'
function Run($file) {
    & $file @args
    if ($LASTEXITCODE -ne 0) { throw "$file $args failed with code $LASTEXITCODE" }
}

$windows = [Environment]::OSVersion.Platform -eq 'Win32NT'
$venv = Join-Path $Worker '.venv'
if (-not (Test-Path $venv)) {
    if (Get-Command py -ErrorAction SilentlyContinue) { Run py -3.12 -m venv $venv }
    elseif (Get-Command python3 -ErrorAction SilentlyContinue) { Run python3 -m venv $venv }
    else { throw 'Python was not found. Install Python 3.12 from https://www.python.org.' }
}
$python = if ($windows) { Join-Path $venv 'Scripts/python.exe' } else { Join-Path $venv 'bin/python' }
Run $python -m pip install --upgrade pip
# PyTorch first: the normal package has no graphics card support on Windows.
if ($Cuda) { Run $python -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$Cuda" }
Run $python -m pip install -r (Join-Path $Worker 'requirements.txt')
Write-Host "`nThe AI worker is installed. Start LayerForge and click the AI text at the bottom right to download the models."
