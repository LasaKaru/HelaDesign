<#
.SYNOPSIS
  Makes a folder and a zip that run on any 64-bit Windows 10 or 11 PC without installing anything.
#>
param([string]$Output = (Join-Path (Split-Path $PSScriptRoot) 'artifacts'))
$ErrorActionPreference = 'Stop'
function Run($file) {
    & $file @args
    if ($LASTEXITCODE -ne 0) { throw "$file $args failed with code $LASTEXITCODE" }
}

$root = Split-Path $PSScriptRoot
$app = Join-Path $Output 'LayerForge'
if (Test-Path $app) { Remove-Item $app -Recurse -Force }
New-Item $app -ItemType Directory -Force | Out-Null

& (Join-Path $PSScriptRoot 'setup.ps1')

# The command line tool is called lforge.exe, because Windows does not tell layerforge.exe from LayerForge.exe.
# It goes first: both share one .NET runtime, and the app needs the larger, desktop version of it.
Run dotnet publish (Join-Path $root 'src/LayerForge.Cli') -c Release -r win-x64 --self-contained -o $app
Run dotnet publish (Join-Path $root 'src/LayerForge.App') -c Release -r win-x64 --self-contained -o $app
Get-ChildItem $app -Filter *.pdb | Remove-Item
# OpenCV brings a video library that LayerForge never uses.
Get-ChildItem $app -Filter 'opencv_videoio_ffmpeg*' | Remove-Item

# PSD writer with its own Node.js. The checksum is from https://nodejs.org/dist/<version>/SHASUMS256.txt
$nodeVersion = 'v22.24.0'
$nodeHash = 'f691be7921d1e32d13307f3ed4ef16958d2ea36b69586c5a51043cbd220ca825'
$node = Join-Path $app 'node'
New-Item $node, (Join-Path $app 'psd-writer/dist') -ItemType Directory -Force | Out-Null
$ProgressPreference = 'SilentlyContinue' # the progress bar makes downloads many times slower
Invoke-WebRequest "https://nodejs.org/dist/$nodeVersion/win-x64/node.exe" -OutFile (Join-Path $node 'node.exe')
if ((Get-FileHash (Join-Path $node 'node.exe') -Algorithm SHA256).Hash -ne $nodeHash) { throw 'The downloaded node.exe has the wrong checksum.' }
Invoke-WebRequest "https://raw.githubusercontent.com/nodejs/node/$nodeVersion/LICENSE" -OutFile (Join-Path $node 'LICENSE')
Copy-Item (Join-Path $root 'psd-writer/dist/write-psd.cjs') (Join-Path $app 'psd-writer/dist')

# AI worker: only the scripts. Python and the models are several GB and stay optional.
$worker = Join-Path $app 'worker'
New-Item $worker -ItemType Directory -Force | Out-Null
Copy-Item (Join-Path $root 'worker/*.py'), (Join-Path $root 'worker/requirements.txt') $worker
Copy-Item (Join-Path $PSScriptRoot 'setup-ai.ps1') $app

$docs = Join-Path $app 'docs'
New-Item $docs -ItemType Directory -Force | Out-Null
Copy-Item (Join-Path $root 'docs/*.md') $docs
Copy-Item (Join-Path $root 'LICENSES') $app -Recurse

$zip = Join-Path $Output 'LayerForge-win-x64.zip'
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive $app $zip
Write-Host "`nFinished: $zip"
