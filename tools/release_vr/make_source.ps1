# Writes the source zip that goes with the package (build_kit.ps1 first; needs git). Plain ASCII.
param(
    [string]$KitRoot = '',     # the -Out folder of build_kit.ps1; default ct\release-out
    [string]$Out = '',         # where the zip goes; default: KitRoot
    [string]$Game = ''         # nothing identical to these files may be in the zip; default ct\game
)
$ErrorActionPreference = 'Stop'
$ct = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $KitRoot) { $KitRoot = Join-Path $ct 'release-out' }
if (-not $Out) { $Out = $KitRoot }
if (-not $Game) { $Game = Join-Path $ct 'game' }
$python = Join-Path $KitRoot 'kit\python\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "No kit in $KitRoot : run build_kit.ps1 first." }
& $python -B -u (Join-Path $PSScriptRoot 'make_source.py') --kit-root $KitRoot --out $Out --game $Game
if ($LASTEXITCODE -ne 0) { throw 'make_source failed' }
