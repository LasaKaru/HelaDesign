<#
.SYNOPSIS
  Prepares a source checkout: builds the PSD writer and, with -Ai, the Python AI worker.
.EXAMPLE
  scripts/setup.ps1
  scripts/setup.ps1 -Ai -Cuda cu128
#>
param(
    [switch]$Ai,
    # PyTorch build for your graphics card, for example cu128. See https://pytorch.org. Empty = processor only.
    [string]$Cuda = ''
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path $PSScriptRoot

function Need($command, $hint) {
    if (-not (Get-Command $command -ErrorAction SilentlyContinue)) { throw "$command was not found. $hint" }
}
# Windows PowerShell 5 does not stop when a program fails, so every call is checked.
function Run($file) {
    & $file @args
    if ($LASTEXITCODE -ne 0) { throw "$file $args failed with code $LASTEXITCODE" }
}

Need npm 'Install Node.js 22 or newer from https://nodejs.org.'
# On Windows, plain npm is a PowerShell script that loses its arguments when a function calls it.
$npm = if ([Environment]::OSVersion.Platform -eq 'Win32NT') { 'npm.cmd' } else { 'npm' }
Push-Location (Join-Path $root 'psd-writer')
try {
    Run $npm ci --no-fund --no-audit
    Run $npm run build
} finally { Pop-Location }

if ($Ai) {
    & (Join-Path $PSScriptRoot 'setup-ai.ps1') -Worker (Join-Path $root 'worker') -Cuda $Cuda
}
Write-Host "`nReady. Open LayerForge.sln, or run: dotnet run --project src/LayerForge.App"
