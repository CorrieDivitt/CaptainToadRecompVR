# The launcher's check of the chosen copy: runs engine\romcheck.py with the kit's Python.
# -Path <folder or .wua>. Prints "@progress n text" lines, then one JSON line. Plain ASCII, Windows PowerShell 5.1.
#   -Kit / -Python: for tests only (default: the kit folder of the install folder).
param([Parameter(Mandatory)][string]$Path, [string]$Kit = '', [string]$Python = '')
try { [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false) } catch { }
function Refuse([string]$reason) {
    [Console]::Out.WriteLine(([ordered]@{ ok = $false; reason = $reason; region = ''; version = ''; kind = ''; title = ''; artDir = '' } | ConvertTo-Json -Compress))
    exit 0
}
$root = $env:TT_INSTALL_ROOT; if (-not $root) { $root = Split-Path $PSScriptRoot -Parent }
if (-not $Kit) { $Kit = Join-Path $root 'kit' }
if (-not $Python) { $Python = Join-Path $Kit 'python\python.exe' }
if (-not (Test-Path -LiteralPath $Python)) { Refuse 'A part of the launcher is missing (kit\python\python.exe). Unzip the whole launcher again; your antivirus may have removed it.' }
$env:PYTHONUTF8 = $null
$out = New-Object 'Collections.Generic.List[string]'
$ErrorActionPreference = 'Continue'
& $Python -I -B (Join-Path $PSScriptRoot 'engine\romcheck.py') --path $Path --kit $Kit 2>&1 | ForEach-Object { $l = "$_"; $out.Add($l); [Console]::Out.WriteLine($l); [Console]::Out.Flush() }
if ($LASTEXITCODE -ne 0 -or -not ($out | Where-Object { $_.StartsWith('{') })) { Refuse 'The check could not run. A part of the launcher may be missing or blocked by your antivirus: unzip the whole launcher again.' }
exit 0
