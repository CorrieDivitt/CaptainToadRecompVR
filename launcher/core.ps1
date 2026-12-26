# Launcher core: no UI. Dot-sourced by launcher.ps1 and selftest.ps1. Plain ASCII, Windows PowerShell 5.1.
# Start-Child / Read-ChildOutput / Stop-Child are adapted from launcher_core.ps1 of the Sky Odyssey beta launcher (MIT), which
# follows the app of ps2-native-recomp (MIT, Copyright (c) 2026 Samir Nuri, exoteric33). The name-hiding rules of Protect-Text
# follow New-HomePattern / Hide-Private there. See NOTICES.md.

$script:LogFile = ''
$script:ChildSeq = 0

# ------------------------------------------------------------------ app and paths
function Read-JsonFile([string]$path) {
    if (-not (Test-Path -LiteralPath $path)) { return $null }
    try { [IO.File]::ReadAllText($path) | ConvertFrom-Json } catch { $null }
}
function Write-TextAtomic([string]$path, [string]$text) {
    $dir = [IO.Path]::GetDirectoryName($path)
    [void][IO.Directory]::CreateDirectory($dir)
    $tmp = "$path.new"
    [IO.File]::WriteAllText($tmp, $text, (New-Object Text.UTF8Encoding($false)))
    if ([IO.File]::Exists($path)) { [IO.File]::Replace($tmp, $path, [NullString]::Value) } else { [IO.File]::Move($tmp, $path) }
}
function Write-JsonFile([string]$path, $obj) { Write-TextAtomic $path ($obj | ConvertTo-Json -Depth 6) }

function Get-AppInfo([string]$dir) {
    $a = Read-JsonFile (Join-Path $dir 'app.json')
    if (-not $a -or -not $a.name) { throw "app.json is missing or broken in $dir" }
    $a
}
function Get-Paths([string]$root, $app) {
    $data = Join-Path $root 'data'
    @{
        Root = $root; Data = $data
        User = Join-Path $data 'user'; Save = Join-Path $data 'save'; Art = Join-Path $data 'art'; Captures = Join-Path $data 'captures'
        Ini = Join-Path $data 'user\settings.ini'
        State = Join-Path $data 'launcher.json'; Marker = Join-Path $data 'launcher_install.json'; Engine = Join-Path $data 'engine.json'
        Logs = Join-Path $root 'logs'; Reports = Join-Path $root 'reports'
        Exe = Join-Path $root $app.exe
    }
}

# ------------------------------------------------------------------ hiding private things
function Protect-Text([string]$text, [string]$root = '') {
    if ([string]::IsNullOrEmpty($text)) { return $text }
    $o = [Text.RegularExpressions.RegexOptions]'IgnoreCase, CultureInvariant'
    $R = [Text.RegularExpressions.Regex]
    foreach ($pair in @(@($root, '<install>'), @($env:USERPROFILE, '~'))) {
        $h = ([string]$pair[0]).TrimEnd('\', '/')
        if ($h.Length -lt 4) { continue }
        $pat = (($h -split '[\\/]') | ForEach-Object { $R::Escape($_) }) -join '[\\/]{1,2}'
        $text = $R::Replace($text, $pat, $pair[1], $o)
    }
    $text = $R::Replace($text, '(?<![\w.~$\\/-])[a-z]:[\\/]{1,2}(?:users|documents and settings)[\\/]{1,2}[^\\/\r\n"''<>|:*?]+', '~', $o)
    $text = $R::Replace($text, 'OneDrive - [^\\/\r\n"''<>|:*?]+', 'OneDrive - <org>', $o)
    $text = $R::Replace($text, '[\w.+-]+@[\w-]+(\.[\w-]+)+', '<e-mail>', $o)
    # any other full path: only its last part stays
    $text = $R::Replace($text, '(?<![\w])[a-z]:[\\/]{1,2}(?:[^\\/\r\n"<>|*?:]+[\\/]{1,2})*([^\\/\r\n"<>|*?:\s,;)]*)', '<path>\$1', $o)
    $text = $R::Replace($text, '(?<![\w\\])\\\\[\w.$-]+\\[^\\\s"''<>|]+', '\\<server>\<share>', $o)
    foreach ($pair in @(@($env:USERNAME, '<user>'), @($env:USERDOMAIN, '<pc>'), @($env:COMPUTERNAME, '<pc>'))) {
        $word = [string]$pair[0]
        if ($word.Length -ge 3) { $text = $R::Replace($text, "(?<!\p{L})" + $R::Escape($word) + "(?!\p{L})", $pair[1], $o) }
    }
    $text
}

# ------------------------------------------------------------------ logs
function Limit-Log([string]$f, [int]$max = 200KB) {   # name.log -> name.1.log -> name.2.log
    try {
        if (-not (Test-Path -LiteralPath $f) -or (Get-Item -LiteralPath $f).Length -le $max) { return }
        $base = $f -replace '\.log$', ''
        if (Test-Path -LiteralPath "$base.2.log") { Remove-Item -LiteralPath "$base.2.log" -Force }
        if (Test-Path -LiteralPath "$base.1.log") { Move-Item -LiteralPath "$base.1.log" -Destination "$base.2.log" -Force }
        Move-Item -LiteralPath $f -Destination "$base.1.log" -Force
    } catch { }
}
function Write-LLog([string]$msg) {
    if (-not $script:LogFile) { return }
    $line = '{0} {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), (Protect-Text $msg)
    try { Add-Content -LiteralPath $script:LogFile -Value $line -Encoding UTF8 -ErrorAction Stop } catch { }
}

# ------------------------------------------------------------------ settings.ini (the game's own file)
# Key, Label, Help, Type (bool|choice), Def, Choices (value, text), Page (1|2), InMenu (also in the headset menu)
function Get-SettingDefs {
    $d = {
        param($key, $page, $label, $help, $def, $choices)
        [pscustomobject]@{ Key = $key; Page = $page; Label = $label; Help = $help; Def = $def
            Type = $(if ($choices) { 'choice' } else { 'bool' }); Choices = $choices; InMenu = $true }
    }
    @(
        (& $d 'resScale' 1 'Sharpness' 'Higher needs a stronger graphics card' '1' @(@('1', '1x'), @('1.5', '1.5x'), @('2', '2x'), @('3', '3x')))
        (& $d 'ct_vr_outpass' 1 'Sharper picture filter' 'Costs a little speed' '0' $null)
        (& $d 'ct_vr_course_size' 1 'Level size' 'How big each level stands in front of you' '1200' @(@('900', 'Large'), @('1200', 'Normal'), @('1600', 'Small')))
        (& $d 'ct_vr_follow' 1 'Follow Toad' 'The level glides along with him' '1' $null)
        (& $d 'ct_vr_follow_height' 1 'Follow him up and down' 'Stairs and towers' '1' $null)
        (& $d 'ct_vr_shake' 1 'Camera shake' 'Off is easier on the stomach' '0' $null)
        (& $d 'ct_vr_dof' 1 'Background blur' 'As on the TV' '0' $null)
        (& $d 'ct_vr_haptics' 1 'Controller vibration' '' '100' @(@('0', 'Off'), @('25', '25%'), @('50', '50%'), @('75', '75%'), @('100', '100%')))
        (& $d 'ct_vr_fp_turn' 2 'Turning' 'Right stick, in first person' 'toad' @(@('toad', 'Turn Toad'), @('cam', 'Turn the view'), @('0', 'No turning')))
        (& $d 'ct_vr_fp_turn_speed' 2 'Turning speed' '' '90' @(@('60', 'Slow'), @('90', 'Normal'), @('150', 'Fast')))
        (& $d 'ct_vr_fp_hide_model' 2 'Hide Toad in first person' '' '1' $null)
        (& $d 'ct_vr_cart_aim' 2 'Mine cart aiming' 'Where a turnip flies' 'pointer' @(@('pointer', 'Pointer'), @('gaze', 'Where you look'), @('game', 'As the game')))
        (& $d 'ct_vr_laser' 2 'Laser pointer' 'Hold the grip to point and touch' '1' $null)
        (& $d 'ct_vr_laser_hand' 2 'Pointing hand' '' 'right' @(@('right', 'Right'), @('left', 'Left')))
    )
}
function Read-Ini([string]$path) {
    $v = @{}
    if (Test-Path -LiteralPath $path) {
        foreach ($l in [IO.File]::ReadAllLines($path)) {
            if (-not $l -or $l[0] -eq '#') { continue }
            $i = $l.IndexOf('=')
            if ($i -gt 0) { $v[$l.Substring(0, $i)] = $l.Substring($i + 1) }
        }
    }
    $v
}
# the value to show for one setting: missing or empty = the shipped default (the game writes an empty value after its Reset)
function Get-SettingValue($ini, $def) {
    $s = [string]$ini[$def.Key]
    if ($s -eq '') { return $def.Def }
    $s
}
# Changes only the keys in $changes; every other line stays as it is. Temp file and rename.
function Save-Ini([string]$path, [hashtable]$changes) {
    $owned = @(Get-SettingDefs | ForEach-Object { $_.Key })
    foreach ($k in $changes.Keys) { if ($owned -cnotcontains $k) { throw "the launcher does not own the setting $k" } }
    $lines = New-Object 'Collections.Generic.List[string]'
    if (Test-Path -LiteralPath $path) { $lines.AddRange([string[]][IO.File]::ReadAllLines($path)) }
    foreach ($k in $changes.Keys) {
        $found = $false
        for ($i = 0; $i -lt $lines.Count; $i++) {
            if ($lines[$i].StartsWith("$k=", [StringComparison]::Ordinal)) { $lines[$i] = "$k=$($changes[$k])"; $found = $true }
        }
        if (-not $found) { $lines.Add("$k=$($changes[$k])") }
    }
    Write-TextAtomic $path (($lines -join "`r`n") + "`r`n")
}

# ------------------------------------------------------------------ child processes
function Format-Arg([string]$a) {   # quoting as the C runtime splits it
    if ($a -ne '' -and $a -notmatch '[\s"]') { return $a }
    $a = $a -replace '(\\*)"', '$1$1\"'
    $a = $a -replace '(\\+)$', '$1$1'
    '"' + $a + '"'
}
function Start-Child([string]$exe, [string[]]$arguments, [hashtable]$environment = @{}) {
    $psi = New-Object Diagnostics.ProcessStartInfo
    $psi.FileName = $exe
    $psi.Arguments = (@($arguments | ForEach-Object { Format-Arg $_ }) -join ' ')
    $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [Text.Encoding]::UTF8; $psi.StandardErrorEncoding = [Text.Encoding]::UTF8
    foreach ($k in $environment.Keys) { $psi.EnvironmentVariables[$k] = [string]$environment[$k] }
    $proc = New-Object Diagnostics.Process
    $proc.StartInfo = $psi
    $script:ChildSeq++
    $id = "ttchild$($script:ChildSeq)"
    [void](Register-ObjectEvent -InputObject $proc -EventName OutputDataReceived -SourceIdentifier "$id.out")
    [void](Register-ObjectEvent -InputObject $proc -EventName ErrorDataReceived -SourceIdentifier "$id.err")
    [void]$proc.Start()
    $proc.BeginOutputReadLine(); $proc.BeginErrorReadLine()
    @{ Process = $proc; Id = $id }
}
function Start-ScriptChild([string]$script, [string[]]$arguments, [hashtable]$environment = @{}) {
    $ps = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
    Start-Child $ps (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $script) + $arguments) $environment
}
function Read-ChildOutput($ch) {
    $lines = New-Object 'Collections.Generic.List[string]'
    $events = @(Get-Event -ErrorAction SilentlyContinue | Where-Object { $_.SourceIdentifier -like "$($ch.Id).*" } | Sort-Object EventIdentifier)
    foreach ($e in $events) {
        $data = $e.SourceEventArgs.Data
        Remove-Event -EventIdentifier $e.EventIdentifier -ErrorAction SilentlyContinue
        if ($null -ne $data) { $lines.Add($data) }
    }
    ,$lines
}
# $null while it runs; else @{ Code; Lines } once all output is in. Call Stop-Child afterwards.
function Receive-Child($ch) {
    $lines = Read-ChildOutput $ch
    $code = $null
    if ($ch.Process.HasExited) {
        $ch.Process.WaitForExit()   # flushes the redirected output
        Start-Sleep -Milliseconds 100
        $lines.AddRange((Read-ChildOutput $ch))
        $code = $ch.Process.ExitCode
    }
    @{ Code = $code; Lines = $lines }
}
function Stop-Child($ch) {   # kills the whole process tree
    if ($null -eq $ch) { return }
    try { if (-not $ch.Process.HasExited) { & "$env:SystemRoot\System32\taskkill.exe" /PID $ch.Process.Id /T /F 2>&1 | Out-Null } } catch { }
    foreach ($sub in @(Get-EventSubscriber -ErrorAction SilentlyContinue | Where-Object { $_.SourceIdentifier -like "$($ch.Id).*" })) { Unregister-Event -SubscriptionId $sub.SubscriptionId -ErrorAction SilentlyContinue }
    foreach ($e in @(Get-Event -ErrorAction SilentlyContinue | Where-Object { $_.SourceIdentifier -like "$($ch.Id).*" })) { Remove-Event -EventIdentifier $e.EventIdentifier -ErrorAction SilentlyContinue }
}

# ------------------------------------------------------------------ the engine contract
function ConvertFrom-EngineLine([string]$line) {
    if ($line -match '^@step (\S+) (start|done|fail) (\d+) (\d+)(?: (.*))?$') {
        return @{ Type = 'step'; Id = $Matches[1]; State = $Matches[2]; N = [int]$Matches[3]; Total = [int]$Matches[4]; Text = ([string]$Matches[5]).Trim() }
    }
    if ($line -match '^@progress (\d{1,3})(?: (.*))?$') {
        return @{ Type = 'progress'; Value = [Math]::Min(100, [int]$Matches[1]); Text = ([string]$Matches[2]).Trim() }
    }
    @{ Type = 'log'; Text = $line }
}
# the script the launcher runs: the real one when it is there, else the stand-in. TT_SIM=1: always the stand-in (tests, no kit needed)
function Get-EngineScript([string]$dir, [string]$real, [string]$standin) {
    $p = Join-Path $dir $real
    if ($env:TT_SIM -ne '1' -and (Test-Path -LiteralPath $p)) { return @{ Path = $p; Real = $true } }
    @{ Path = Join-Path $dir $standin; Real = $false }
}
# the JSON line of check_rom.ps1
function ConvertFrom-CheckOutput($lines) {
    for ($i = @($lines).Count - 1; $i -ge 0; $i--) {
        $l = ([string]@($lines)[$i]).Trim()
        if ($l.StartsWith('{')) {
            try { $j = $l | ConvertFrom-Json; if ($null -ne $j.ok) { return $j } } catch { }
        }
    }
    [pscustomobject]@{ ok = $false; reason = 'The check did not give an answer. The launcher log has the details.'; region = ''; version = ''; kind = ''; title = '' }
}

# ------------------------------------------------------------------ OpenXR
function Get-SteamVrRuntime {
    $dirs = @()
    $vr = Read-JsonFile (Join-Path $env:LOCALAPPDATA 'openvr\openvrpaths.vrpath')
    if ($vr) { $dirs += @($vr.runtime) }
    try {
        $steam = (Get-ItemProperty -LiteralPath 'HKCU:\Software\Valve\Steam' -ErrorAction Stop).SteamPath
        if ($steam) { $dirs += Join-Path $steam 'steamapps\common\SteamVR' }
    } catch { }
    if (${env:ProgramFiles(x86)}) { $dirs += Join-Path ${env:ProgramFiles(x86)} 'Steam\steamapps\common\SteamVR' }
    foreach ($d in $dirs) {
        if (-not $d) { continue }
        $f = Join-Path $d 'steamxr_win64.json'
        if (Test-Path -LiteralPath $f -ErrorAction SilentlyContinue) { return [IO.Path]::GetFullPath($f) }
    }
    ''
}
function Get-ActiveXrRuntime {
    try {
        $p = (Get-ItemProperty -LiteralPath 'HKLM:\SOFTWARE\Khronos\OpenXR\1' -ErrorAction Stop).ActiveRuntime
        if ($p -and (Test-Path -LiteralPath $p)) { return $p }
    } catch { }
    ''
}
function Get-XrName([string]$json) {
    if (-not $json) { return '' }
    if ($json -match 'steamxr') { return 'SteamVR' }
    if ($json -match 'virtual ?desktop') { return 'Virtual Desktop' }
    if ($json -match 'oculus|meta') { return 'Meta Quest Link' }
    'OpenXR'
}
# Which runtime the game gets. Set = value for XR_RUNTIME_JSON ('' = leave the variable alone). In this order:
#   1 XR_RUNTIME_JSON already set by the player: left alone.
#   2 the player chose SteamVR or the Windows default in Settings: that.
#   3 SteamVR is running (the player started it, as for a Steam Frame or Steam Link): SteamVR.
#   4 Windows has an active OpenXR runtime (Virtual Desktop, Quest Link, ...): nothing is set.
#   5 no active runtime but SteamVR is installed: SteamVR.
#   6 nothing: no headset play.
function Resolve-XrRuntime([string]$choice, [string]$envValue, [string]$active, [string]$steam, [bool]$steamRunning) {
    $r = { param($ok, $set, $name) @{ Ok = $ok; Set = $set; Name = $name } }
    if ($envValue) { return (& $r $true '' (Get-XrName $envValue)) }
    if ($choice -eq 'steamvr') { if ($steam) { return (& $r $true $steam 'SteamVR') }; return (& $r $false '' 'SteamVR') }
    if ($choice -eq 'system') { if ($active) { return (& $r $true '' (Get-XrName $active)) }; return (& $r $false '' '') }
    if ($steamRunning -and $steam) { return (& $r $true $steam 'SteamVR') }
    if ($active) { return (& $r $true '' (Get-XrName $active)) }
    if ($steam) { return (& $r $true $steam 'SteamVR') }
    & $r $false '' ''
}
function Get-XrState([string]$choice) {
    Resolve-XrRuntime $choice $env:XR_RUNTIME_JSON (Get-ActiveXrRuntime) (Get-SteamVrRuntime) ([bool](Get-Process -Name vrserver -ErrorAction SilentlyContinue))
}

# ------------------------------------------------------------------ built, running, play
function Test-GameBuilt($paths) {
    $m = Read-JsonFile $paths.Marker
    [bool]($m -and -not $m.sim -and (Test-Path -LiteralPath $paths.Exe))
}
function Test-GameRunning($paths) {
    [bool](Get-Process -Name ([IO.Path]::GetFileNameWithoutExtension($paths.Exe)) -ErrorAction SilentlyContinue)
}
# the folder the game reads: data\engine.json (written by the engine; gameDir may be relative to data) else the chosen folder
function Get-GameDir($paths) {
    $e = Read-JsonFile $paths.Engine
    $g = ''
    if ($e -and $e.gameDir) { $g = [string]$e.gameDir }
    else { $m = Read-JsonFile $paths.Marker; if ($m -and $m.kind -eq 'folder') { $g = [string]$m.game } }
    if (-not $g) { return '' }
    $full = $(if ([IO.Path]::IsPathRooted($g)) { $g } else { Join-Path $paths.Data $g })
    if (Test-Path -LiteralPath $full -PathType Container) { return $g }
    ''
}
# The folder to pass after --game. The game takes narrow (char) arguments. Its manifest sets the UTF-8 code page (Windows 10 1903 and
# later), but a folder name outside plain ASCII is still not passed on: inside data\ a relative name is used, elsewhere a junction
# data\gamelink that points to the folder. If no junction can be made (network share, FAT drive) the full path is passed.
function Get-GameArg($paths, [string]$gameDir) {
    $full = $(if ([IO.Path]::IsPathRooted($gameDir)) { [IO.Path]::GetFullPath($gameDir) } else { [IO.Path]::GetFullPath((Join-Path $paths.Data $gameDir)) })
    $data = [IO.Path]::GetFullPath($paths.Data).TrimEnd('\') + '\'
    if ($full.StartsWith($data, [StringComparison]::OrdinalIgnoreCase)) { $full = $full.Substring($data.Length) }
    if ($full -notmatch '[^\x20-\x7E]') { return $full }
    $full = $(if ([IO.Path]::IsPathRooted($full)) { $full } else { Join-Path $paths.Data $full })
    $link = Join-Path $paths.Data 'gamelink'
    try {
        if (Test-Path -LiteralPath $link) {
            $item = Get-Item -LiteralPath $link -Force
            if (-not ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) { return $full }   # a real folder: not ours to remove
            [IO.Directory]::Delete($link, $false)                                                   # the junction only, never its target
        }
        [void][IO.Directory]::CreateDirectory($paths.Data)
        # mklink, not New-Item: PowerShell 5.1 reads [ ] in a junction target as wildcards
        $psi = New-Object Diagnostics.ProcessStartInfo
        $psi.FileName = "$env:SystemRoot\System32\cmd.exe"
        $psi.Arguments = '/d /v:off /c mklink /J "%TT_LINK%" "%TT_TARGET%"'
        $psi.EnvironmentVariables['TT_LINK'] = $link; $psi.EnvironmentVariables['TT_TARGET'] = $full
        $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
        $p = [Diagnostics.Process]::Start($psi); $p.WaitForExit()
        if ($p.ExitCode -eq 0 -and (Test-Path -LiteralPath (Join-Path $link 'code'))) { return 'gamelink' }
    } catch { Write-LLog "no junction for the game folder: $($_.Exception.Message)" }
    $full
}

# the environment and arguments of a start, as tools\s15\run_s15e.ps1 does it. $null values = removed.
function Get-PlayPlan($paths, [string]$gameDir, [bool]$headset, $xr) {
    $environment = @{
        WWHD_LOG_FILE = '1'; WWHD_USER_DIR = $paths.User; WWHD_INSTALL_DIR = $null
        CT_VR = $(if ($headset) { '1' } else { $null })
    }
    if ($headset -and $xr.Set) { $environment.XR_RUNTIME_JSON = $xr.Set }
    # the working folder is data\: the game writes save\ct_vr_*.txt and captures\ relative to it
    @{ Exe = $paths.Exe; Dir = $paths.Data; Env = $environment; Args = @('--game', (Get-GameArg $paths $gameDir), '--save', 'save') }
}
function Start-Game($plan) {
    foreach ($d in 'save', 'user') { [void][IO.Directory]::CreateDirectory((Join-Path $plan.Dir $d)) }
    $psi = New-Object Diagnostics.ProcessStartInfo
    $psi.FileName = $plan.Exe; $psi.WorkingDirectory = $plan.Dir
    $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
    $psi.Arguments = (@($plan.Args | ForEach-Object { Format-Arg $_ }) -join ' ')
    foreach ($k in @($plan.Env.Keys)) {
        if ($null -eq $plan.Env[$k]) { if ($psi.EnvironmentVariables.ContainsKey($k)) { $psi.EnvironmentVariables.Remove($k) } }
        else { $psi.EnvironmentVariables[$k] = [string]$plan.Env[$k] }
    }
    [Diagnostics.Process]::Start($psi)
}
# the name of a crash made by a run that started at $since and ended with $code; '' = no crash
function Find-Crash($paths, [datetime]$since, [int]$code) {
    $c = Get-ChildItem -LiteralPath $paths.Captures -Filter 'crash-*.log' -ErrorAction SilentlyContinue | Where-Object { $_.LastWriteTime -ge $since } | Sort-Object LastWriteTime | Select-Object -Last 1
    if ($c) { return $c.Name }
    if ($code -ne 0) { return "exit-$code-$($since.ToString('yyyyMMddHHmmss'))" }
    ''
}

# ------------------------------------------------------------------ warnings before an install
function Get-DriveFacts([string]$path) {
    try {
        $d = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($path))
        @{ Format = $d.DriveFormat; FreeGB = $d.AvailableFreeSpace / 1GB }
    } catch { @{ Format = ''; FreeGB = -1 } }
}
function Get-InstallWarnings([string]$root, [double]$needGB, $facts = $null) {
    if (-not $facts) { $facts = Get-DriveFacts $root }
    $w = @()
    if ($root -match '\\OneDrive( - [^\\]+)?(\\|$)') { $w += 'This folder is inside OneDrive, which can lock files while they are being built. A folder such as C:\Games is safer.' }
    if ($root.Length -gt 80) { $w += 'The folder path is very long and the build may fail. Move the folder somewhere shorter, such as C:\Games.' }
    if ($facts.Format -eq 'FAT32') { $w += 'This drive is formatted as FAT32, which cannot hold large files. Use an NTFS drive.' }
    if ($facts.FreeGB -ge 0 -and $facts.FreeGB -lt $needGB) { $w += ('Not much free space: the build needs about {0} GB and this drive has {1:N0} GB.' -f $needGB, [Math]::Floor($facts.FreeGB)) }
    $w
}

# ------------------------------------------------------------------ report
function Read-Capped([string]$path, [int]$max = 1MB) {
    $fs = [IO.File]::Open($path, 'Open', 'Read', 'ReadWrite')
    try {
        $take = { param($from, $n) $b = New-Object byte[] $n; [void]$fs.Seek($from, 'Begin'); $got = $fs.Read($b, 0, $n); [Text.Encoding]::UTF8.GetString($b, 0, $got) }
        if ($fs.Length -le $max) { return (& $take 0 ([int]$fs.Length)) }
        $half = [int]($max / 2)
        (& $take 0 $half) + "`r`n[... the middle of this file was left out ...]`r`n" + (& $take ($fs.Length - $half) $half)
    } finally { $fs.Dispose() }
}
function Get-SystemText($paths) {
    $t = @()
    try { $os = Get-CimInstance Win32_OperatingSystem -OperationTimeoutSec 5; $t += "Windows: $($os.Caption) $($os.Version)"; $t += 'Memory: {0:N0} GB' -f ($os.TotalVisibleMemorySize / 1MB) } catch { }
    try { foreach ($g in Get-CimInstance Win32_VideoController -OperationTimeoutSec 5) { $t += "Graphics: $($g.Name), driver $($g.DriverVersion)" } } catch { }
    $t += "Active OpenXR runtime: $(Get-ActiveXrRuntime)"
    $t += "SteamVR runtime: $(Get-SteamVrRuntime)"
    $t += "Install folder length: $($paths.Root.Length)"
    $t += "Built: $(Test-GameBuilt $paths)"
    $t -join "`r`n"
}
# A zip of text files only (.log .txt .json .ini), every one with names and paths hidden. Never the save folder or game files.
function New-Report($paths, [string]$appLine) {
    Add-Type -AssemblyName System.IO.Compression
    [void][IO.Directory]::CreateDirectory($paths.Reports)
    $zip = Join-Path $paths.Reports ('report_{0}.zip' -f (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
    $files = @()
    $take = { param($dir, $filter, $n) @(Get-ChildItem -LiteralPath $dir -Filter $filter -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last $n) }
    foreach ($f in (& $take $paths.Logs '*.log' 8)) { $files += ,@("logs/$($f.Name)", $f.FullName) }
    foreach ($f in (& $take $paths.Logs 'launcher_stderr.txt' 1)) { $files += ,@("logs/$($f.Name)", $f.FullName) }
    foreach ($f in (& $take $paths.Captures 'captain-toad*.log' 2)) { $files += ,@("game/$($f.Name)", $f.FullName) }
    foreach ($f in (& $take $paths.Captures 'crash-*.log' 3)) { $files += ,@("game/$($f.Name)", $f.FullName) }
    foreach ($f in @($paths.Ini, (Join-Path $paths.User 'controls.json'), $paths.State, $paths.Marker, $paths.Engine)) {
        if (Test-Path -LiteralPath $f) { $files += ,@("settings/$([IO.Path]::GetFileName($f))", $f) }
    }
    $stream = [IO.File]::Open($zip, 'CreateNew')
    try {
        $za = New-Object IO.Compression.ZipArchive($stream, [IO.Compression.ZipArchiveMode]::Create)
        try {
            $add = { param($name, $text)
                $w = New-Object IO.StreamWriter($za.CreateEntry($name).Open(), (New-Object Text.UTF8Encoding($false)))
                try { $w.Write((Protect-Text $text $paths.Root)) } finally { $w.Dispose() } }
            & $add 'system.txt' ($appLine + "`r`n" + (Get-SystemText $paths))
            foreach ($f in $files) {
                if ($f[1] -notmatch '\.(log|txt|json|ini)$') { continue }
                try { & $add $f[0] (Read-Capped $f[1]) } catch { & $add ($f[0] + '.unreadable.txt') $_.Exception.Message }
            }
        } finally { $za.Dispose() }
    } finally { $stream.Dispose() }
    $zip
}

# ------------------------------------------------------------------ uninstall
# what would be deleted: only things inside the install folder's data, logs and reports
function Get-UninstallList($paths, [bool]$saves) {
    $list = @()
    foreach ($c in @(Get-ChildItem -LiteralPath $paths.Data -Force -ErrorAction SilentlyContinue)) {
        if ($c.Name -eq 'save' -and -not $saves) { continue }
        $list += $c.FullName
    }
    # launcher_stderr.txt stays: the Start file holds it open while the launcher runs
    foreach ($c in @(Get-ChildItem -LiteralPath $paths.Logs -Force -ErrorAction SilentlyContinue)) { if ($c.Name -ne 'launcher_stderr.txt') { $list += $c.FullName } }
    if (Test-Path -LiteralPath $paths.Reports) { $list += $paths.Reports }
    $list
}
function Remove-Tree([string]$path) {   # a link or junction is removed itself, never what it points to
    $item = Get-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
    if (-not $item) { return }
    if ($item.PSIsContainer) {
        if (-not ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            foreach ($c in @(Get-ChildItem -LiteralPath $path -Force)) { Remove-Tree $c.FullName }
        }
        [IO.Directory]::Delete($path, $false)
    } else {
        [IO.File]::SetAttributes($path, 'Normal')
        [IO.File]::Delete($path)
    }
}
# A shortcut to the start file, with our icon (a .cmd file cannot have one). $root holds the start file; the icon is next to this script.
function New-DesktopShortcut([string]$root, [string]$name, [string]$desktop) {
    $start = @(Get-ChildItem -LiteralPath $root -File -Filter 'Start *.cmd')[0]
    if (-not $start) { throw 'The start file is not in the game folder.' }
    $path = Join-Path $desktop "$name.lnk"
    $lnk = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
    $lnk.TargetPath = $start.FullName
    $lnk.WorkingDirectory = $root
    $lnk.IconLocation = (Join-Path $PSScriptRoot 'icon.ico') + ',0'
    $lnk.Save()
    $path
}
function Invoke-Uninstall($paths, [bool]$saves) {
    if ([IO.Path]::GetPathRoot($paths.Root).TrimEnd('\') -eq $paths.Root.TrimEnd('\')) { throw 'The launcher will not delete from the top of a drive.' }
    $failed = @()
    foreach ($p in (Get-UninstallList $paths $saves)) { try { Remove-Tree $p } catch { $failed += $p } }
    if ((Test-Path -LiteralPath $paths.Data) -and -not (Get-ChildItem -LiteralPath $paths.Data -Force)) { [IO.Directory]::Delete($paths.Data) }
    $failed
}
