# The install engine: builds the game from the player's copy with the tools in <install folder>\kit. See KIT.md.
# -Game <folder or .wua>. TT_INSTALL_ROOT = the install folder. Prints @step / @progress lines.
# Exit 0 done, 1 failed, 2 this copy is not accepted. Plain ASCII, Windows PowerShell 5.1.
param([Parameter(Mandatory)][string]$Game)
try { [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false) } catch { }
function Stop-Early([string]$reason) {
    [Console]::Out.WriteLine("@step check fail 1 5 $reason")
    exit 1
}
$root = $env:TT_INSTALL_ROOT; if (-not $root) { $root = Split-Path $PSScriptRoot -Parent }
$python = Join-Path $root 'kit\python\python.exe'
if (-not (Test-Path -LiteralPath $python)) { Stop-Early 'A part of the launcher is missing (kit\python\python.exe). Unzip the whole launcher again; your antivirus may have removed it.' }
$ErrorActionPreference = 'Continue'
$said = $false
try {
    & $python -I -B (Join-Path $PSScriptRoot 'engine\install.py') --root $root --game $Game 2>&1 | ForEach-Object {
        $l = "$_"; if ($l.StartsWith('@step ')) { $said = $true }
        [Console]::Out.WriteLine($l); [Console]::Out.Flush()
    }
} catch { [Console]::Out.WriteLine($_.Exception.Message) }
$code = $LASTEXITCODE
if (-not $said) { Stop-Early 'The build tools could not start. Your antivirus may have removed or blocked a file in the kit folder: unzip the whole launcher again.' }
exit $code
