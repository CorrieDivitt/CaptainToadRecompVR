# Stand-in for install.ps1 (used only while that file is absent): follows the engine contract and builds nothing.
#   -Game <path>   -FailAt <step id>  (rom = exit 2, any other step = exit 1)   -Speed <n>  (times faster)
param([string]$Game = '', [string]$FailAt = '', [double]$Speed = 1)
try { [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false) } catch { }
if (-not $FailAt -and $env:TT_SIM_FAILAT) { $FailAt = $env:TT_SIM_FAILAT }
if ($env:TT_SIM_SPEED) { $Speed = [double]$env:TT_SIM_SPEED }
function Say($t) { [Console]::Out.WriteLine($t); [Console]::Out.Flush() }
$steps = @(
    @('rom', 'Checking your copy', 2), @('tools', 'Getting the build tools', 3), @('unpack', 'Reading the game', 3),
    @('translate', 'Turning the game into a PC program', 4), @('compile', 'Building the program', 6), @('finish', 'Finishing', 1))
Say "test engine: nothing is built (game: $Game)"
$sum = 0; foreach ($s in $steps) { $sum += $s[2] }
$done = 0; $n = 0
foreach ($s in $steps) {
    $n++
    Say "@step $($s[0]) start $n $($steps.Count) $($s[1])"
    foreach ($part in 1..($s[2] * 2)) {
        Start-Sleep -Milliseconds ([int](500 / [Math]::Max(0.01, $Speed)))
        Say "  $($s[0]) part $part"
        Say "@progress $([int](100 * ($done + $part / 2) / $sum)) $($s[1]): part $part of $($s[2] * 2)"
        if ($FailAt -eq $s[0] -and $part -ge $s[2]) {
            $why = $(if ($s[0] -eq 'rom') { 'This copy is not the version that is needed.' } else { "$($s[1]) did not work (test failure)." })
            Say "@step $($s[0]) fail $n $($steps.Count) $why"
            if ($s[0] -eq 'rom') { exit 2 }
            exit 1
        }
    }
    $done += $s[2]
    Say "@step $($s[0]) done $n $($steps.Count) $($s[1])"
}
Say '@progress 100 Done'
exit 0
