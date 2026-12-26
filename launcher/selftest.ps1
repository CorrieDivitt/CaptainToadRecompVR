# Tests of the launcher's core and of the window's install flow. No window is shown, the game is never started, nothing outside -Work is written.
# powershell -NoProfile -STA -ExecutionPolicy Bypass -File selftest.ps1 [-Work <empty folder for test files>] [-Python <python.exe>]
# -Python is for the engine tests; default: kit\python beside the launcher, else the python on PATH.
param([string]$Work = (Join-Path $env:TEMP "launcher_selftest_$PID"), [string]$Python = '')
$ErrorActionPreference = 'Stop'
$mp = [Environment]::GetEnvironmentVariable('PSModulePath', 'Machine'); if ($mp) { $env:PSModulePath = $mp }
$here = $PSScriptRoot
. (Join-Path $here 'core.ps1')
. (Join-Path $here 'get_art.ps1') -Library
Add-Type -AssemblyName WindowsBase, PresentationCore, System.IO.Compression, System.IO.Compression.FileSystem
$clock = [Diagnostics.Stopwatch]::StartNew()
$script:Fails = 0; $script:Count = 0
function Check([string]$name, $ok) {
    $script:Count++
    if ($ok) { Write-Host "  ok    $name" } else { $script:Fails++; Write-Host "  FAIL  $name" }
}
function Throws([scriptblock]$b) { try { & $b | Out-Null; $false } catch { $true } }
# a folder name with a space, an apostrophe, accents and brackets (accents built from codes: this file is ASCII)
$odd = "it's a t{0}st {1}t{0} (x) & y" -f [char]0xE9, [char]0x00C9
$base = Join-Path ([IO.Path]::GetFullPath($Work)) $odd
if (Test-Path -LiteralPath $base) { Remove-Tree $base }
[void][IO.Directory]::CreateDirectory($base)
$app = Get-AppInfo $here
$root = Join-Path $base 'install'
$p = Get-Paths $root $app
foreach ($d in $p.User, $p.Save, $p.Captures, $p.Logs) { [void][IO.Directory]::CreateDirectory($d) }

Write-Host 'settings'
[IO.File]::WriteAllText($p.Ini, "# Captain Toad settings`r`nfoo=bar=baz`r`nct_vr_follow=1`r`nresScale=`r`nct_vr_menu_dist=1.7`r`n")
$defs = @(Get-SettingDefs)
$res = $defs | Where-Object { $_.Key -eq 'resScale' }
Check 'empty value shows the default' ((Get-SettingValue (Read-Ini $p.Ini) $res) -eq '1')
Save-Ini $p.Ini @{ ct_vr_follow = '0'; ct_vr_shake = '1' }
$lines = [IO.File]::ReadAllLines($p.Ini)
Check 'unknown keys, comment and order kept' ($lines[0] -eq '# Captain Toad settings' -and $lines[1] -eq 'foo=bar=baz' -and $lines[4] -eq 'ct_vr_menu_dist=1.7')
Check 'owned keys changed and added' ((Read-Ini $p.Ini).ct_vr_follow -eq '0' -and $lines[5] -eq 'ct_vr_shake=1' -and $lines.Count -eq 6)
Check 'no temp file left, no byte order mark' (-not (Test-Path -LiteralPath "$($p.Ini).new") -and [IO.File]::ReadAllBytes($p.Ini)[0] -eq 35)
Check 'refuses a key it does not own' (Throws { Save-Ini $p.Ini @{ foo = '1' } })
Check 'every default is one of its choices' (-not ($defs | Where-Object { $_.Type -eq 'choice' -and @($_.Choices | ForEach-Object { $_[0] }) -notcontains $_.Def }))

Write-Host 'engine lines'
$e = ConvertFrom-EngineLine '@step compile fail 5 6 It stopped: here'
Check 'step' ($e.Type -eq 'step' -and $e.Id -eq 'compile' -and $e.State -eq 'fail' -and $e.N -eq 5 -and $e.Total -eq 6 -and $e.Text -eq 'It stopped: here')
$e = ConvertFrom-EngineLine '@progress 250 too much'
Check 'progress is capped' ($e.Type -eq 'progress' -and $e.Value -eq 100 -and $e.Text -eq 'too much')
Check 'anything else is log' ((ConvertFrom-EngineLine '@step broken').Type -eq 'log' -and (ConvertFrom-EngineLine 'hello').Type -eq 'log')
Check 'a missing answer is a refusal' (-not (ConvertFrom-CheckOutput @('noise', '{bad')).ok)

Write-Host 'headset runtime rule'
$x = Resolve-XrRuntime 'auto' '' 'C:\v\virtualdesktop-openxr.json' 'C:\s\steamxr_win64.json' $false
Check 'active runtime is left alone' ($x.Ok -and $x.Set -eq '' -and $x.Name -eq 'Virtual Desktop')
Check 'SteamVR running wins' ((Resolve-XrRuntime 'auto' '' 'C:\v\virtualdesktop-openxr.json' 'C:\s\steamxr_win64.json' $true).Set -eq 'C:\s\steamxr_win64.json')
Check 'SteamVR when nothing is active' ((Resolve-XrRuntime 'auto' '' '' 'C:\s\steamxr_win64.json' $false).Set -ne '')
Check 'nothing found' (-not (Resolve-XrRuntime 'auto' '' '' '' $false).Ok)
Check 'a variable already set is left alone' ((Resolve-XrRuntime 'auto' 'C:\o.json' '' 'C:\s\steamxr_win64.json' $true).Set -eq '')
Check 'the choice in Settings wins' ((Resolve-XrRuntime 'system' '' 'C:\a.json' 'C:\s\steamxr_win64.json' $true).Set -eq '')

Write-Host 'masking'
$secret = "user $env:USERNAME on $env:COMPUTERNAME at $env:USERPROFILE\Documents\x.log, D:\Secret Stuff\roms\game.wua`r`nand C:/Users/Somebody Else/y.txt mail a.b@example.co.uk $root\data\z"
$m = Protect-Text $secret $root
Check 'no user name' ($env:USERNAME.Length -lt 3 -or $m -notmatch [regex]::Escape($env:USERNAME))
Check 'no PC name' ($m -notmatch [regex]::Escape($env:COMPUTERNAME))
Check 'no folders' ($m -notmatch 'Secret Stuff|Somebody|Documents\\x\.log.*Users' -and $m -notmatch [regex]::Escape($odd))
Check 'no e-mail' ($m -notmatch 'example\.co')
Check 'file names and install mark stay' ($m -match 'game\.wua' -and $m -match '<install>')

Write-Host 'art'
function New-Tga([string]$path, [int]$bpp, [bool]$rle, [int]$desc) {
    $w = 4; $h = 3; $n = $bpp / 8
    $b = New-Object 'Collections.Generic.List[byte]'
    $b.AddRange([byte[]](0, 0, $(if ($rle) { 10 } else { 2 }), 0, 0, 0, 0, 0, 0, 0, 0, 0, $w, 0, $h, 0, $bpp, $desc))
    for ($row = 0; $row -lt $h; $row++) {   # the picture: top-left pixel is (1,..), others (x, y)
        $y = $(if ($desc -band 32) { $row } else { $h - 1 - $row })
        $px = @()
        for ($col = 0; $col -lt $w; $col++) { $xx = $(if ($desc -band 16) { $w - 1 - $col } else { $col }); $q = [byte[]]($xx, $y, 7, 255)[0..($n - 1)]; $px += , $q }
        if ($rle) {   # one raw packet of 2, then a run packet would not fit these colours: single-pixel runs
            $b.Add(1); $b.AddRange($px[0]); $b.AddRange($px[1]); $b.Add(128); $b.AddRange($px[2]); $b.Add(128); $b.AddRange($px[3])
        } else { foreach ($q in $px) { $b.AddRange($q) } }
    }
    [IO.File]::WriteAllBytes($path, $b.ToArray())
}
$good = $true
foreach ($bpp in 24, 32) { foreach ($rle in $false, $true) { foreach ($desc in 0, 16, 32, 48) {
            $f = Join-Path $base 't.tga'; New-Tga $f $bpp $rle $desc
            $i = Read-Tga $f; $n = $bpp / 8
            for ($y = 0; $y -lt 3; $y++) { for ($xx = 0; $xx -lt 4; $xx++) { $o = ($y * 4 + $xx) * $n; if ($i.Pixels[$o] -ne $xx -or $i.Pixels[$o + 1] -ne $y -or $i.Pixels[$o + 2] -ne 7) { $good = $false } } }
        } } }
Check '24/32 bit, plain and RLE, all four origins' $good
[IO.File]::WriteAllBytes($f, [byte[]](0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 1, 0, 24, 32, 135, 1, 2, 3))
$i = Read-Tga $f
Check 'a long run' ($i.Pixels.Length -eq 24 -and $i.Pixels[21] -eq 1 -and $i.Pixels[23] -eq 3)
[IO.File]::WriteAllBytes($f, [byte[]](0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 3, 0, 24, 0, 1, 2))
Check 'a cut off file is an error' (Throws { Read-Tga $f })

# a made-up game folder
$game = Join-Path $base 'my game'
foreach ($d in 'code', 'content', 'meta') { [void][IO.Directory]::CreateDirectory((Join-Path $game $d)) }
[IO.File]::WriteAllText((Join-Path $game 'code\a.rpx'), 'x')
function Set-Meta([string]$id, [string]$ver) {
    [IO.File]::WriteAllText((Join-Path $game 'meta\meta.xml'), "<menu><title_version type=`"unsignedInt`">$ver</title_version><title_id type=`"hexBinary`">$id</title_id><longname_en type=`"string`">Test Game</longname_en></menu>")
}
Set-Meta '0005000010180700' '16'
New-Tga (Join-Path $game 'meta\bootTvTex.tga') 24 $false 0
New-Tga (Join-Path $game 'meta\iconTex.tga') 32 $true 8

function Invoke-Script([string]$script, [string[]]$arguments, [hashtable]$environment = @{}) {
    $c = Start-ScriptChild (Join-Path $here $script) $arguments $environment
    $all = New-Object 'Collections.Generic.List[string]'
    $limit = [Diagnostics.Stopwatch]::StartNew()
    do { Start-Sleep -Milliseconds 100; $r = Receive-Child $c; $all.AddRange($r.Lines) } while ($null -eq $r.Code -and $limit.Elapsed.TotalSeconds -lt 30)
    Stop-Child $c
    @{ Code = $r.Code; Lines = $all }
}
$art = Join-Path $base 'art out'
$r = Invoke-Script 'get_art.ps1' @('-GamePath', $game, '-OutDir', $art)
Check 'get_art in its own process, odd path' ($r.Code -eq 0 -and (Test-Path -LiteralPath (Join-Path $art 'title.png')) -and (Test-Path -LiteralPath (Join-Path $art 'icon.png')))
$r = Invoke-Script 'get_art.ps1' @('-GamePath', (Join-Path $base 'nothing'), '-OutDir', $art)
Check 'get_art never fails' ($r.Code -eq 0)

Write-Host 'rom check (stand-in)'
function Test-Rom([string]$path) { $r = Invoke-Script 'check_rom_basic.ps1' @('-Path', $path); ConvertFrom-CheckOutput $r.Lines }
$c = Test-Rom $game
Check 'right game' ($c.ok -and $c.region -eq 'Europe' -and $c.version -eq '16' -and $c.kind -eq 'folder')
Set-Meta '0005000010180600' '16'; Check 'wrong region refused' (-not (Test-Rom $game).ok)
Set-Meta '0005000010180700' '0'; Check 'without the update refused' (-not (Test-Rom $game).ok)
Set-Meta '0005000010180700' '16'
Check 'not a game folder refused' (-not (Test-Rom $base).ok)
$wua = Join-Path $base 'x y.wua'; [IO.File]::WriteAllText($wua, 'x'); Check '.wua accepted by name' ((Test-Rom $wua).kind -eq 'wua')

Write-Host 'engine (stand-in) and cancel'
$r = Invoke-Script 'install_sim.ps1' @('-Game', $game, '-Speed', '200')
$steps = @($r.Lines | ForEach-Object { ConvertFrom-EngineLine $_ } | Where-Object { $_.Type -eq 'step' })
Check 'full run: exit 0, 6 steps started and done' ($r.Code -eq 0 -and @($steps | Where-Object { $_.State -eq 'done' }).Count -eq 6 -and $steps.Count -eq 12)
$r = Invoke-Script 'install_sim.ps1' @('-Game', $game, '-Speed', '200', '-FailAt', 'compile'); Check 'failed step: exit 1' ($r.Code -eq 1)
$r = Invoke-Script 'install_sim.ps1' @('-Game', $game, '-Speed', '200', '-FailAt', 'rom'); Check 'refused copy: exit 2' ($r.Code -eq 2)
$tree = Join-Path $base 'tree.ps1'
[IO.File]::WriteAllText($tree, '$c = Start-Process "$env:SystemRoot\System32\ping.exe" -ArgumentList "-n 60 127.0.0.1" -WindowStyle Hidden -PassThru; [Console]::Out.WriteLine($c.Id); [Console]::Out.Flush(); Start-Sleep 60')
$c = Start-ScriptChild $tree @()
$grand = 0; $limit = [Diagnostics.Stopwatch]::StartNew()
while (-not $grand -and $limit.Elapsed.TotalSeconds -lt 15) { Start-Sleep -Milliseconds 100; foreach ($l in (Read-ChildOutput $c)) { if ($l -match '^\d+$') { $grand = [int]$l } } }
Stop-Child $c; Start-Sleep -Milliseconds 500
Check 'cancel kills the child and what it started' ($grand -and $c.Process.HasExited -and -not (Get-Process -Id $grand -ErrorAction SilentlyContinue))

Write-Host 'play plan, warnings, crash'
$plan = Get-PlayPlan $p 'game' $true @{ Set = 'C:\s\steamxr_win64.json' }
Check 'headset start' ($plan.Env.CT_VR -eq '1' -and $plan.Env.XR_RUNTIME_JSON -and $plan.Env.WWHD_USER_DIR -eq $p.User -and $plan.Env.WWHD_LOG_FILE -eq '1' -and $plan.Dir -eq $p.Data -and ($plan.Args -join ' ') -eq '--game game --save save')
$plan = Get-PlayPlan $p 'game' $false @{ Set = 'C:\s\steamxr_win64.json' }
Check 'screen start has no CT_VR' ($null -eq $plan.Env.CT_VR -and -not $plan.Env.ContainsKey('XR_RUNTIME_JSON'))
Check 'warnings' (@(Get-InstallWarnings 'C:\Users\a\OneDrive\g' 15 @{ Format = 'FAT32'; FreeGB = 2 }).Count -eq 3 -and @(Get-InstallWarnings ('C:\' + 'a' * 90) 15 @{ Format = 'NTFS'; FreeGB = 100 }).Count -eq 1 -and @(Get-InstallWarnings 'C:\Games\g' 15 @{ Format = 'NTFS'; FreeGB = 100 }).Count -eq 0)
$since = (Get-Date).AddSeconds(-2)
Check 'clean end is no crash' ((Find-Crash $p $since 0) -eq '')
[IO.File]::WriteAllText((Join-Path $p.Captures 'crash-1.log'), "crash in $env:USERPROFILE\a by $env:USERNAME")
Check 'a new crash log is a crash' ((Find-Crash $p $since 0) -eq 'crash-1.log')

Write-Host 'report'
[IO.File]::WriteAllText((Join-Path $p.Logs 'launcher.log'), $secret)
[IO.File]::WriteAllText((Join-Path $p.Save 'GameData.bin'), 'SAVE')
[IO.File]::WriteAllText((Join-Path $p.Save 'ct_vr_scale.txt'), 'SAVEDSCALE')
[IO.File]::WriteAllText((Join-Path $p.Captures 'picture.png'), 'PNG')
$zip = New-Report $p 'test'
$z = [IO.Compression.ZipFile]::OpenRead($zip)
$names = @($z.Entries | ForEach-Object { $_.FullName })
$all = ''; foreach ($en in $z.Entries) { $sr = New-Object IO.StreamReader($en.Open()); $all += $sr.ReadToEnd(); $sr.Dispose() }
$z.Dispose()
Check 'holds logs and settings' (($names -contains 'logs/launcher.log') -and ($names -contains 'settings/settings.ini') -and ($names -contains 'game/crash-1.log') -and ($names -contains 'system.txt'))
Check 'allowed types only, nothing from save' (-not ($names | Where-Object { $_ -notmatch '\.(log|txt|json|ini)$' }) -and $all -notmatch 'SAVEDSCALE' -and $names -notcontains 'save/GameData.bin')
Check 'contents are masked' ($all -notmatch 'Secret Stuff|example\.co' -and ($env:USERNAME.Length -lt 3 -or $all -notmatch [regex]::Escape($env:USERNAME)))

Write-Host 'uninstall'
$outside = Join-Path $base 'outside'; [void][IO.Directory]::CreateDirectory($outside); [IO.File]::WriteAllText((Join-Path $outside 'keep.txt'), 'k')
[void](New-Item -ItemType Junction -Path (Join-Path $p.Data 'link') -Target $outside)
[IO.File]::WriteAllText((Join-Path $root 'own.txt'), 'x')
$failed = @(Invoke-Uninstall $p $false)
Check 'data gone, saves and other files stay' (-not $failed.Count -and -not (Test-Path -LiteralPath $p.User) -and (Test-Path -LiteralPath (Join-Path $p.Save 'GameData.bin')) -and (Test-Path -LiteralPath (Join-Path $root 'own.txt')))
Check 'a junction is not followed' (Test-Path -LiteralPath (Join-Path $outside 'keep.txt'))
[void](Invoke-Uninstall $p $true)
Check 'saves go only when ticked' (-not (Test-Path -LiteralPath $p.Data))

Write-Host 'the folder given to the game'
$gp = Get-Paths (Join-Path $base 'play [1]') $app
$inData = Join-Path $gp.Data 'game'; [void][IO.Directory]::CreateDirectory($inData)
Check 'inside data: relative' ((Get-GameArg $gp 'game') -eq 'game' -and (Get-GameArg $gp $inData) -eq 'game')
Check 'plain ASCII outside: passed as it is' ((Get-GameArg $gp 'C:\Games\ct [v16]') -eq 'C:\Games\ct [v16]')
foreach ($name in @(("j {0} it's [a] & %TEMP%" -f [char]0xE9), ('k {0}' -f [char]0x0416))) {
    $far = Join-Path $base $name; [void][IO.Directory]::CreateDirectory((Join-Path $far 'code'))
    [IO.File]::WriteAllText((Join-Path $far 'code\mark'), $name, [Text.Encoding]::UTF8)
    $got = Get-GameArg $gp $far
    Check "outside ASCII: junction to the chosen folder" ($got -eq 'gamelink' -and [IO.File]::ReadAllText((Join-Path $gp.Data 'gamelink\code\mark')) -eq $name)
}
[void](Invoke-Uninstall $gp $true)
Check 'uninstall removes the junction, not the game' (-not (Test-Path -LiteralPath $gp.Data) -and (Test-Path -LiteralPath (Join-Path $far 'code\mark')))

Write-Host 'the real check and engine (made-up data)'
if (-not $Python) { $Python = Join-Path (Split-Path $here -Parent) 'kit\python\python.exe' }
if (-not (Test-Path -LiteralPath $Python)) { $Python = [string](Get-Command python.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source }
if (-not $Python) { Write-Host '  SKIPPED: no Python found (give -Python <python.exe>)' }
else {
    $ew = Join-Path $base 'engine'
    $lines = @(& $Python -I -B (Join-Path $here 'engine\selftest_engine.py') $ew)
    $lines | Where-Object { $_ -cmatch '^\s+FAIL' } | ForEach-Object { Write-Host $_ }
    Check "engine tests ($($lines[-1]))" ($LASTEXITCODE -eq 0)
    $r = Invoke-Script 'check_rom.ps1' @('-Path', (Join-Path $ew 'r1'), '-Kit', (Join-Path $ew 'kit'), '-Python', $Python)
    $c = ConvertFrom-CheckOutput $r.Lines
    Check 'check_rom.ps1 answers as the launcher expects' ($r.Code -eq 0 -and $c.ok -and $c.region -eq 'Europe' -and $c.kind -eq 'folder')
}
$env:TT_INSTALL_ROOT = Join-Path $base 'no kit'
$r = Invoke-Script 'install.ps1' @('-Game', $game)
Check 'install.ps1 without a kit: a plain message, exit 1' ($r.Code -eq 1 -and (@($r.Lines) -join ' ') -match '@step check fail .*missing')
$r = Invoke-Script 'check_rom.ps1' @('-Path', $game)
Check 'check_rom.ps1 without a kit: refused with a plain message' ((ConvertFrom-CheckOutput $r.Lines).reason -match 'missing')
$env:TT_INSTALL_ROOT = $null

Write-Host 'the window: check, build, settings (never shown)'
$wroot = Join-Path $base 'window install'
$env:TT_SIM = '1'; $env:TT_SIM_SPEED = '100'; $env:TT_SIM_FAILAT = ''
. (Join-Path $here 'launcher.ps1') -InstallRoot $wroot -Library
function Wait-Job2 { $limit = [Diagnostics.Stopwatch]::StartNew(); while (($script:S.Child -or $script:S.Art) -and $limit.Elapsed.TotalSeconds -lt 30) { Start-Sleep -Milliseconds 100; Update-Job } }
$fp = New-FolderPicker 'x' (Get-PickerStart)
$o = @($null); [void]$fp.Native.GetMethod('GetOptions', $fp.Any).Invoke($fp.Dialog, $o)
$fo = @($null); [void]$fp.Native.GetMethod('GetFolder', $fp.Any).Invoke($fp.Dialog, $fo)
$nm = @([Enum]::ToObject($fp.Assembly.GetType('System.Windows.Forms.FileDialogNative+SIGDN'), [int]0x80058000), $null)
[void]$fp.Assembly.GetType('System.Windows.Forms.FileDialogNative+IShellItem').GetMethod('GetDisplayName', $fp.Any).Invoke($fo[0], $nm)
Check 'modern folder picker, opens beside the launcher' (([int]$o[0] -band 0x20) -and $nm[1] -eq (Split-Path -Parent $here))
Initialize-State
Check 'starts on Install with nothing chosen' ($script:S.Install -eq 'norom' -and $script:Ui.TabInstall.IsChecked)
Start-Check $game; Wait-Job2
Check 'copy found, art made' ($script:S.Install -eq 'found' -and (Test-Path -LiteralPath (Join-Path $script:P.Art 'title.png')) -and $script:Ui.ArtImage.Source)
$env:TT_SIM_FAILAT = 'compile'; Start-Build; Wait-Job2
Check 'failed build shows the reason' ($script:S.Install -eq 'failed' -and $script:Ui.FailText.Text -match 'test failure')
$env:TT_SIM_FAILAT = ''; Start-Build; Wait-Job2
Check 'good build: done, marker, not playable' ($script:S.Install -eq 'done' -and (Test-Path -LiteralPath $script:P.Marker) -and -not (Test-GameBuilt $script:P))
$env:TT_SIM_SPEED = '1'; Start-Build; Start-Sleep -Milliseconds 800; Update-Job; $pidB = $script:S.Child.Process.Id; Stop-Build
Check 'stop: back to found, no process left' ($script:S.Install -eq 'found' -and -not (Get-Process -Id $pidB -ErrorAction SilentlyContinue))
[void][IO.Directory]::CreateDirectory($script:P.User)
[IO.File]::WriteAllText($script:P.Ini, "keep=me`r`nct_vr_fp_turn=cam`r`nct_vr_haptics=40`r`n")
Update-Settings
$turn = $script:S.SettingUi['ct_vr_fp_turn']; $hap = $script:S.SettingUi['ct_vr_haptics']
Check 'settings shown from the file, odd value kept as custom' ($turn.SelectedItem.Tag -eq 'cam' -and $hap.SelectedItem.Content -eq 'Custom (40)')
$turn.SelectedIndex = 0
$ini = Read-Ini $script:P.Ini
Check 'a change writes that key only' ($ini.ct_vr_fp_turn -eq 'toad' -and $ini.ct_vr_haptics -eq '40' -and $ini.keep -eq 'me' -and $ini.Count -eq 3)
$env:TT_SIM_SPEED = ''

Write-Host 'files'
$bad = @(Get-ChildItem -LiteralPath $here -File -Force -Recurse | Where-Object { $_.Extension -ne '.ico' -and [IO.File]::ReadAllText($_.FullName) -match '[^\x00-\x7F]|(?<!\r)\n' })
$sc = New-DesktopShortcut $here $app.name $base
$lnk = (New-Object -ComObject WScript.Shell).CreateShortcut($sc)
Check 'desktop shortcut: start file, folder, icon' ((Test-Path -LiteralPath $lnk.TargetPath) -and $lnk.WorkingDirectory -eq $here -and $lnk.IconLocation -like '*icon.ico,0')
Check 'window has the icon' ($null -ne $win.Icon)
Check 'all files plain ASCII with CRLF' (-not $bad.Count)
$named = @(Get-ChildItem -LiteralPath $here -File -Force -Recurse | Where-Object { $_.Name -ne 'app.json' -and [IO.File]::ReadAllText($_.FullName).Contains($app.name) })
Check 'product name only in app.json' (-not $named.Count)
Check 'no pictures or game data in the folder' (-not (Get-ChildItem -LiteralPath $here -Recurse -File | Where-Object { $_.Extension -match '\.(png|jpg|tga|rpx|wua|bin|dds|szs)$' }))

try { Remove-Tree $base } catch { }
Write-Host ('{0} checks, {1} failed, {2:N0} s' -f $script:Count, $script:Fails, $clock.Elapsed.TotalSeconds)
exit $(if ($script:Fails) { 1 } else { 0 })
