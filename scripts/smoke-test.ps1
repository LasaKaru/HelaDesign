<#
.SYNOPSIS
  Checks a published LayerForge folder on Windows: analyses a picture, exports it, and starts the app with the result.
#>
param(
    [string]$App = (Join-Path (Split-Path $PSScriptRoot) 'artifacts/LayerForge'),
    [string]$Picture = (Join-Path (Split-Path $PSScriptRoot) 'docs/editor.png'),
    [string]$Output = (Join-Path (Split-Path $PSScriptRoot) 'artifacts/smoke')
)
$ErrorActionPreference = 'Stop'
New-Item $Output -ItemType Directory -Force | Out-Null
$files = 'psd', 'svg', 'png', 'lforge' | ForEach-Object { Join-Path $Output "smoke.$_" }

& (Join-Path $App 'lforge.exe') analyse $Picture @files --no-ai
if ($LASTEXITCODE -ne 0) { throw "lforge failed with code $LASTEXITCODE" }
foreach ($f in $files) { if ((Get-Item $f).Length -lt 1000) { throw "$f is empty" } }

$process = Start-Process (Join-Path $App 'LayerForge.exe') -ArgumentList "`"$($files[3])`"" -PassThru
try {
    $end = (Get-Date).AddSeconds(60)
    do {
        Start-Sleep 1
        $process.Refresh()
        if ($process.HasExited) { throw "LayerForge closed itself with code $($process.ExitCode)" }
    } until ($process.MainWindowTitle -like '*smoke*' -or (Get-Date) -gt $end)
    if ($process.MainWindowTitle -notlike '*smoke*') { throw "The project did not open. Window title: '$($process.MainWindowTitle)'" }
    Start-Sleep 3

    Add-Type -AssemblyName System.Windows.Forms, System.Drawing
    $screen = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
    $shot = New-Object System.Drawing.Bitmap $screen.Width, $screen.Height
    [System.Drawing.Graphics]::FromImage($shot).CopyFromScreen($screen.Location, [System.Drawing.Point]::Empty, $screen.Size)
    $shot.Save((Join-Path $Output 'app.png'))
} finally {
    if (-not $process.HasExited) { Stop-Process $process }
}
Write-Host 'LayerForge works on this PC.'
