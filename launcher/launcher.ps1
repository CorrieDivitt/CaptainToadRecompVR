# The launcher window (Windows PowerShell 5.1 + WPF; both are part of Windows 10 and 11). Started by the Start file in the install folder.
# Plain ASCII. The product name comes from app.json only.
# Start-up guards (module path, restricted language, early log, visible errors) follow the Sky Odyssey beta launcher (MIT); the child
# process handling in core.ps1 follows ps2-native-recomp (MIT). See NOTICES.md.
#   -InstallRoot <folder>   the install folder (default: the folder above this one, if a Start*.cmd is there)
#   -Snapshot <png> [-Tab install|play|settings|help] [-State <name>] [-Scale 1.5] [-Screen 1366x768] [-ArtDir <folder>]
#       renders the window off screen (never shown) into a PNG. States: norom refused checking found building failed done ready
#       artmissing uninstall crash closebuild
#   -Library                defines everything and builds the window without showing it (tests)
param(
    [string]$InstallRoot = '',
    [string]$Snapshot = '', [string]$Tab = '', [string]$State = '', [double]$Scale = 1, [string]$Screen = '', [string]$ArtDir = '',
    [switch]$Library
)
$ErrorActionPreference = 'Stop'
$script:Dir = $PSScriptRoot
$script:Testing = [bool]($Snapshot -or $Library)

function Show-Fatal([string]$text) {
    [Console]::Error.WriteLine($text)
    if ($script:Testing -or $env:TT_NOBOX) { return }
    try { Add-Type -AssemblyName PresentationFramework; [void][Windows.MessageBox]::Show($text, 'Launcher', 'OK', 'Error') } catch { }
}
if ($ExecutionContext.SessionState.LanguageMode -ne 'FullLanguage') {
    Show-Fatal ("Windows runs PowerShell in a restricted mode here ({0}) and the launcher cannot work in it. This is a security setting of this PC (AppLocker, Device Guard or Smart App Control)." -f $ExecutionContext.SessionState.LanguageMode)
    exit 6
}
try {
    # a PSModulePath inherited from PowerShell 7 breaks Windows PowerShell's own modules
    $mp = [Environment]::GetEnvironmentVariable('PSModulePath', 'Machine'); if ($mp) { $env:PSModulePath = $mp }
    if ($script:Dir -match '\.zip\\') { throw 'The launcher was started from inside the zip file. Unzip the whole zip into a folder of its own first, then start it there.' }
    . (Join-Path $script:Dir 'core.ps1')
    $script:App = Get-AppInfo $script:Dir
    if (-not $InstallRoot) {
        $up = Split-Path $script:Dir -Parent
        if (-not (Get-ChildItem -LiteralPath $up -Filter 'Start*.cmd' -ErrorAction SilentlyContinue)) { throw 'Start the launcher with the Start file in the game folder (for tests: -InstallRoot <folder>).' }
        $InstallRoot = $up
    }
    $script:P = Get-Paths ([IO.Path]::GetFullPath($InstallRoot)) $script:App
    if (-not $script:Testing) {
        [void][IO.Directory]::CreateDirectory($script:P.Logs)
        $script:LogFile = Join-Path $script:P.Logs 'launcher.log'
        Limit-Log $script:LogFile
        Write-LLog "---- launcher $($script:App.version) starting, PowerShell $($PSVersionTable.PSVersion), Windows $([Environment]::OSVersion.Version)"
    }
    Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase, System.Windows.Forms
}
catch {
    Show-Fatal ("The launcher could not start.`r`n`r`n" + $_.Exception.Message)
    exit 1
}

# ------------------------------------------------------------------ the window
$script:Ui = @{}
$win = [Windows.Markup.XamlReader]::Parse([IO.File]::ReadAllText((Join-Path $script:Dir 'window.xaml')))
foreach ($m in [regex]::Matches([IO.File]::ReadAllText((Join-Path $script:Dir 'window.xaml')), 'x:Name="(\w+)"')) {
    $n = $m.Groups[1].Value; $c = $win.FindName($n); if ($c) { $script:Ui[$n] = $c }
}
$U = $script:Ui
$win.Title = "$($script:App.name) $($script:App.version)"
try { $win.Icon = [Windows.Media.Imaging.BitmapFrame]::Create((New-Object Uri((Join-Path $script:Dir 'icon.ico'))), 'None', 'OnLoad') } catch { }   # without it Windows shows a standard icon
$U.BrandName.Text = $script:App.name
$U.BrandVersion.Text = "   $($script:App.version)"
$U.ArtNameText.Text = $script:App.name

$script:Motion = [Windows.SystemParameters]::ClientAreaAnimation
$script:S = @{ Install = 'norom'; Game = ''; Check = $null; Reason = ''; Child = $null; Job = ''; Lines = $null; InstallLog = ''
    Engine = $null; FailText = ''; GameProc = $null; Since = $null; Loading = $false; SettingUi = @{}; SheetCancel = $null; Built = $false; Running = $false; Xr = $null }

function New-Brush([string]$c) { [Windows.Media.BrushConverter]::new().ConvertFromString($c) }
function Show-When($element, [bool]$on) { $element.Visibility = $(if ($on) { 'Visible' } else { 'Collapsed' }) }
function New-Text([string]$text, [string]$style = '') {
    $t = New-Object Windows.Controls.TextBlock
    if ($style) { $t.Style = $win.FindResource($style) }
    $t.TextWrapping = 'Wrap'; $t.Text = $text
    $t
}

function Invoke-Safe([string]$what, [scriptblock]$action) {
    try { & $action }
    catch {
        Write-LLog ("ERROR in ${what}: $($_.Exception.Message)`r`n" + $_.ScriptStackTrace)
        Show-Sheet 'Something went wrong' "$($_.Exception.Message)`r`n`r`nThe details are in the launcher log. A report (Help tab) includes it." @(@{ Text = 'Close' })
    }
}

# ---------------- the sheet (questions and notices inside the window)
function Show-Sheet([string]$title, [string]$text, $buttons, [string]$check = '') {
    $U.SheetTitle.Text = $title
    $U.SheetText.Text = $text
    Show-When $U.SheetCheck ($check -ne '')
    $U.SheetCheck.Content = $check
    $U.SheetCheck.IsChecked = $false
    $U.SheetButtons.Children.Clear()
    $first = $null
    foreach ($b in $buttons) {
        $btn = New-Object Windows.Controls.Button
        $btn.Style = $win.FindResource($(if ($b.Primary) { 'Primary' } else { 'Alt' }))
        $btn.Content = $b.Text; $btn.Margin = '12,0,0,8'; $btn.Tag = $b.Action
        $btn.Add_Click({ param($s, $e) $a = $s.Tag; $ticked = [bool]$U.SheetCheck.IsChecked; Close-Sheet; if ($a) { Invoke-Safe 'dialog' { & $a $ticked } } })
        [void]$U.SheetButtons.Children.Add($btn)
        if (-not $b.Primary -and -not $first) { $first = $btn }
    }
    if (-not $first) { $first = $U.SheetButtons.Children[0] }
    $U.Main.IsEnabled = $false
    $U.Sheet.Visibility = 'Visible'
    [void]$first.Focus()
}
function Close-Sheet { $U.Sheet.Visibility = 'Collapsed'; $U.Main.IsEnabled = $true }

# ---------------- art
function Get-Picture([string]$path) {
    if (-not (Test-Path -LiteralPath $path)) { return $null }
    try {
        $b = New-Object Windows.Media.Imaging.BitmapImage
        $b.BeginInit(); $b.CacheOption = 'OnLoad'; $b.CreateOptions = 'IgnoreImageCache'; $b.UriSource = New-Object Uri($path); $b.EndInit()
        $b
    } catch { $null }
}
function Update-Art([switch]$Fade) {
    $dir = $(if ($ArtDir) { $ArtDir } else { $script:P.Art })
    $title = Get-Picture (Join-Path $dir 'title.png')
    $U.ArtImage.Source = $title
    Show-When $U.ArtName ($null -eq $title)
    $icon = Get-Picture (Join-Path $dir 'icon.png')
    $U.FoundIcon.Source = $icon
    Show-When $U.FoundIcon ($null -ne $icon)
    if ($Fade -and $title -and $script:Motion -and -not $script:Testing) {
        $a = New-Object Windows.Media.Animation.DoubleAnimation(0, 1, (New-Object Windows.Duration([TimeSpan]::FromMilliseconds(600))))
        $U.ArtImage.BeginAnimation([Windows.UIElement]::OpacityProperty, $a)
    }
}

# ---------------- tabs
function Select-Tab([string]$name) {
    $names = @{ install = 'Install'; play = 'Play'; settings = 'Settings'; controls = 'Controls'; help = 'Help' }
    $n = $names[$name]
    $U["Tab$n"].IsChecked = $true
    Show-When $U.PagePlay ($n -eq 'Play')
    Show-When $U.ArtLayer ($n -eq 'Play')
    Show-When $U.Book ($n -ne 'Play')
    foreach ($p in 'Install', 'Settings', 'Controls', 'Help') { Show-When $U["Page$p"] ($n -eq $p) }
    if ($n -eq 'Play') { Update-Play }
    if ($n -eq 'Settings') { Update-Settings }
}

# ---------------- the Install tab
function New-Gem([string]$state) {
    $c = New-Object Windows.Controls.Canvas
    $c.Width = 46; $c.Height = 38; $c.Margin = '0,0,18,0'; $c.VerticalAlignment = 'Center'
    $g = New-Object Windows.Shapes.Polygon
    $g.Points = [Windows.Media.PointCollection]::Parse('11,2 35,2 44,14 23,36 2,14')
    $g.StrokeThickness = 2.5; $g.StrokeLineJoin = 'Round'
    switch ($state) {
        'done' { $g.Stroke = New-Brush '#8D77D8'; $g.Fill = New-Brush '#CFC3FF' }
        'now' { $g.Stroke = New-Brush '#DD2A32'; $g.Fill = New-Brush '#FFFFFF' }
        default { $g.Stroke = New-Brush '#B79F7C'; $g.StrokeDashArray = [Windows.Media.DoubleCollection]::Parse('1.7 1.2') }
    }
    [void]$c.Children.Add($g)
    if ($state -eq 'done') {
        $f = New-Object Windows.Shapes.Polygon
        $f.Points = [Windows.Media.PointCollection]::Parse('14,5 23,5 17,14 7,14'); $f.Fill = New-Brush '#EFEAFF'
        [void]$c.Children.Add($f)
    }
    $c
}
function Update-Steps([int]$current) {
    $U.Steps.Children.Clear()
    $all = @(@('Choose your game', 'A folder or Cemu archive'), @('Check it', 'Right game, region and version'), @('Build it', 'Once, then it is just Play'))
    for ($i = 0; $i -lt 3; $i++) {
        $state = $(if ($i -lt $current) { 'done' } elseif ($i -eq $current) { 'now' } else { 'later' })
        $row = New-Object Windows.Controls.DockPanel
        $gem = New-Gem $state; [void]$row.Children.Add($gem)
        $sp = New-Object Windows.Controls.StackPanel; $sp.VerticalAlignment = 'Center'
        $t = New-Text $all[$i][0]; $t.FontWeight = 'Bold'; $t.FontSize = 17
        [void]$sp.Children.Add($t)
        [void]$sp.Children.Add((New-Text $all[$i][1] 'P'))
        [void]$row.Children.Add($sp)
        $b = New-Object Windows.Controls.Border
        $b.BorderBrush = $win.FindResource('Line'); $b.BorderThickness = '0,0,0,2'; $b.Padding = '0,15'; $b.Child = $row
        [Windows.Automation.AutomationProperties]::SetName($b, "$($all[$i][0]): $(@{ done = 'done'; now = 'current step'; later = 'not yet' }[$state])")
        [void]$U.Steps.Children.Add($b)
    }
}
function Get-Warnings { Get-InstallWarnings $script:P.Root ([double]$script:App.diskSpaceGB) }
function Set-InstallState([string]$state) {
    $script:S.Install = $state
    $current = @{ norom = 0; refused = 0; checking = 1; found = 2; building = 2; failed = 2; done = 3 }[$state]
    Update-Steps $current
    Show-When $U.PanelChoose ($state -eq 'norom' -or $state -eq 'refused')
    Show-When $U.PanelChecking ($state -eq 'checking')
    Show-When $U.PanelFound ($state -eq 'found')
    Show-When $U.PanelBuilding ($state -eq 'building')
    Show-When $U.PanelFailed ($state -eq 'failed')
    Show-When $U.PanelDone ($state -eq 'done')
    Show-When $U.CardFound ($state -in 'found', 'building', 'failed', 'done' -and $null -ne $script:S.Check)
    Show-When $U.Refused ($state -eq 'refused')
    $U.Refused.Text = $script:S.Reason
    $U.RightTitle.Text = @{ norom = 'Where is your copy?'; refused = 'That one did not work'; checking = 'Checking your copy'; found = 'Found it'; building = 'Found it'; failed = 'Found it'; done = 'All done' }[$state]
    $U.FailText.Text = $script:S.FailText
    if ($script:S.Check) {
        $c = $script:S.Check
        $U.FoundTitle.Text = $(if ($c.title) { $c.title } else { $script:App.game })
        $U.FoundInfo.Text = $(if ($c.region) { "$($c.region), version $($c.version)" } else { $c.reason })
    }
    $U.Warnings.Children.Clear()
    if ($state -eq 'found') {
        foreach ($w in @(Get-Warnings)) {
            $b = New-Object Windows.Controls.Border
            $b.Background = New-Brush '#FFEBB5'; $b.CornerRadius = 8; $b.Padding = '12,8'; $b.Margin = '0,0,0,8'
            $b.Child = New-Text $w
            [void]$U.Warnings.Children.Add($b)
        }
    }
    if ($state -eq 'done') {
        $m = Read-JsonFile $script:P.Marker
        if ($m -and $m.sim) { $U.DoneTitle.Text = 'Test build finished'; $U.DoneText.Text = 'This was the test engine: no game program was made, so there is nothing to play yet.' }
        else { $U.DoneTitle.Text = 'Your game is ready'; $U.DoneText.Text = 'Building is a one-time job. From now on just press Play.' }
    }
}

function Stop-Work {
    if ($script:S.Child) { Stop-Child $script:S.Child }
    $script:S.Child = $null; $script:S.Job = ''
}
function Start-Check([string]$path) {
    Stop-Work
    $script:S.Game = $path; $script:S.Check = $null; $script:S.Reason = ''
    $tool = Get-EngineScript $script:Dir 'check_rom.ps1' 'check_rom_basic.ps1'
    Write-LLog "checking $path with $([IO.Path]::GetFileName($tool.Path))"
    $script:S.Lines = New-Object 'Collections.Generic.List[string]'
    $script:S.Child = Start-ScriptChild $tool.Path @('-Path', $path) @{ TT_INSTALL_ROOT = $script:P.Root }
    $script:S.Job = 'check'
    $U.CheckBar.Value = 5; $U.CheckText.Text = 'Checking...'
    Set-InstallState 'checking'
    Select-Tab 'install'
}
function Start-Art([string]$gameDir) {
    if (-not $gameDir -or -not (Test-Path -LiteralPath (Join-Path $gameDir 'meta'))) { return }
    if ($script:S.Art) { Stop-Child $script:S.Art }
    $script:S.Art = Start-ScriptChild (Join-Path $script:Dir 'get_art.ps1') @('-GamePath', $gameDir, '-OutDir', $script:P.Art)
}
function Start-Build {
    Stop-Work
    $tool = Get-EngineScript $script:Dir 'install.ps1' 'install_sim.ps1'
    $script:S.Engine = $tool
    [void][IO.Directory]::CreateDirectory($script:P.Logs)
    $script:S.InstallLog = Join-Path $script:P.Logs ('install_{0}.log' -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
    Write-LLog "build started with $([IO.Path]::GetFileName($tool.Path))"
    $script:S.FailText = ''
    $script:S.Child = Start-ScriptChild $tool.Path @('-Game', $script:S.Game) @{ TT_INSTALL_ROOT = $script:P.Root }
    $script:S.Job = 'build'
    $U.BuildBar.Value = 0; $U.BuildStep.Text = 'Starting'; $U.BuildText.Text = ''
    Set-InstallState 'building'
}
function Add-InstallLog($lines) {
    if (-not $lines.Count) { return }
    try {
        if ((Test-Path -LiteralPath $script:S.InstallLog) -and (Get-Item -LiteralPath $script:S.InstallLog).Length -gt 5MB) { return }
        Add-Content -LiteralPath $script:S.InstallLog -Value @($lines | ForEach-Object { Protect-Text $_ $script:P.Root }) -Encoding UTF8
    } catch { }
}
function Complete-Build([int]$code) {
    Write-LLog "build ended with exit code $code"
    switch ($code) {
        0 {
            $sim = -not $script:S.Engine.Real
            if (-not $sim -and -not (Test-Path -LiteralPath $script:P.Exe)) { $script:S.FailText = 'The build said it finished, but the game program is not there.'; Set-InstallState 'failed'; return }
            Write-JsonFile $script:P.Marker ([ordered]@{ game = $script:S.Game; kind = $script:S.Check.kind; region = $script:S.Check.region; version = $script:S.Check.version; title = $script:S.Check.title; launcher = $script:App.version; sim = $sim; built = (Get-Date -Format s) })
            Set-InstallState 'done'
            if (-not (Test-Path -LiteralPath (Join-Path $script:P.Art 'title.png'))) { $g = Get-GameDir $script:P; if ($g) { Start-Art $(if ([IO.Path]::IsPathRooted($g)) { $g } else { Join-Path $script:P.Data $g }) } }
        }
        2 { $script:S.Reason = $(if ($script:S.FailText) { $script:S.FailText } else { 'The build did not accept this copy.' }); $script:S.Check = $null; Set-InstallState 'refused' }
        3 { Set-InstallState 'found' }
        default { if (-not $script:S.FailText) { $script:S.FailText = "It ended unexpectedly (code $code). The log in the logs folder has the details." }; Set-InstallState 'failed' }
    }
}
function Update-Job {
    if ($script:S.Art) {
        $r = Receive-Child $script:S.Art
        foreach ($l in $r.Lines) { Write-LLog $l }
        if ($null -ne $r.Code) { Stop-Child $script:S.Art; $script:S.Art = $null; Update-Art -Fade }
    }
    if (-not $script:S.Child) { return }
    $r = Receive-Child $script:S.Child
    if ($script:S.Job -eq 'check') {
        foreach ($l in $r.Lines) {
            $script:S.Lines.Add($l)
            $e = ConvertFrom-EngineLine $l
            if ($e.Type -eq 'progress') { $U.CheckBar.Value = $e.Value; if ($e.Text) { $U.CheckText.Text = $e.Text } }
        }
        if ($null -eq $r.Code) { return }
        Stop-Work
        $c = ConvertFrom-CheckOutput $script:S.Lines
        Write-LLog "check result: ok=$($c.ok) $($c.reason)"
        if ($c.ok) {
            $script:S.Check = $c
            Set-InstallState 'found'
            # the real check names the folder that holds meta\ (a base + update choice has none of its own)
            if ($c.artDir) { Start-Art ([string]$c.artDir) } elseif (Test-Path -LiteralPath $script:S.Game -PathType Container) { Start-Art $script:S.Game }
        } else { $script:S.Reason = [string]$c.reason; Set-InstallState 'refused' }
        return
    }
    Add-InstallLog $r.Lines
    foreach ($l in $r.Lines) {
        $e = ConvertFrom-EngineLine $l
        if ($e.Type -eq 'step') {
            if ($e.State -eq 'start') { $U.BuildStep.Text = "Step $($e.N) of $($e.Total): $($e.Text)"; $U.BuildText.Text = '' }
            if ($e.State -eq 'fail') { $script:S.FailText = $e.Text }
        } elseif ($e.Type -eq 'progress') { $U.BuildBar.Value = $e.Value; $U.BuildText.Text = $e.Text }
    }
    if ($null -ne $r.Code) { Stop-Work; Complete-Build $r.Code }
}
function Stop-Build {
    Stop-Work
    Write-LLog 'build stopped by the player'
    Set-InstallState 'found'
}
# Both pickers are the normal Windows file browser and open in the folder that holds the launcher.
$script:PickerStart = Split-Path -Parent $PSScriptRoot
function Get-PickerStart { $script:PickerStart }
# The modern browser in "choose a folder" mode. Windows Forms has it only inside OpenFileDialog, hence the reflection
# (no Add-Type C#: compiling at run time is slow under a virus scanner).
function New-FolderPicker([string]$title, [string]$start) {
    $f = New-Object Windows.Forms.OpenFileDialog
    $f.Title = $title
    $f.InitialDirectory = $start
    $f.AddExtension = $false; $f.CheckFileExists = $false; $f.DereferenceLinks = $true
    $any = [Reflection.BindingFlags]'Instance,Static,Public,NonPublic'
    $asm = [Windows.Forms.FileDialog].Assembly
    $native = $asm.GetType('System.Windows.Forms.FileDialogNative+IFileDialog', $true)
    $dialog = [Windows.Forms.OpenFileDialog].GetMethod('CreateVistaDialog', $any).Invoke($f, @())
    [void][Windows.Forms.FileDialog].GetMethod('OnBeforeVistaDialog', $any).Invoke($f, @($dialog))
    $options = [uint32][Windows.Forms.FileDialog].GetMethod('GetOptions', $any).Invoke($f, @())
    $pick = [uint32]0x20 -bor [uint32]0x40      # FOS_PICKFOLDERS, FOS_FORCEFILESYSTEM
    $fos = $asm.GetType('System.Windows.Forms.FileDialogNative+FOS', $true)
    [void]$native.GetMethod('SetOptions', $any).Invoke($dialog, @([Enum]::ToObject($fos, ($options -bor $pick))))
    @{ Form = $f; Dialog = $dialog; Native = $native; Assembly = $asm; Any = $any }
}
function Show-FolderPicker($picker, [IntPtr]$owner) {
    $n = $picker.Native
    $ctor = $picker.Assembly.GetType('System.Windows.Forms.FileDialog+VistaDialogEvents', $true).GetConstructors($picker.Any)[0]
    $arg = New-Object 'object[]' 1; $arg[0] = $picker.Form.PSObject.BaseObject      # reflection needs the bare object
    $advise = New-Object 'object[]' 2; $advise[0] = $ctor.Invoke($arg).PSObject.BaseObject; $advise[1] = [uint32]0
    [void]$n.GetMethod('Advise', $picker.Any).Invoke($picker.Dialog, $advise)
    try {
        if ([int]$n.GetMethod('Show', $picker.Any).Invoke($picker.Dialog, @($owner)) -eq 0) { return $picker.Form.FileName }
    } finally { [void]$n.GetMethod('Unadvise', $picker.Any).Invoke($picker.Dialog, @($advise[1])) }
    $null
}
function Select-GameFolder {
    $title = 'Choose the game folder (the one that holds code, content and meta)'
    $picked = $null
    try {
        $picked = Show-FolderPicker (New-FolderPicker $title (Get-PickerStart)) (New-Object Windows.Interop.WindowInteropHelper($win)).Handle
    } catch {
        Write-LLog "modern folder picker failed, using the old one: $($_.Exception.Message)"
        $d = New-Object Windows.Forms.FolderBrowserDialog
        $d.Description = $title; $d.ShowNewFolderButton = $false; $d.SelectedPath = Get-PickerStart
        if ($d.ShowDialog() -eq 'OK') { $picked = $d.SelectedPath }
    }
    if ($picked) { Start-Check $picked }
}
function Select-GameFile {
    $d = New-Object Microsoft.Win32.OpenFileDialog
    $d.Filter = 'Cemu archive (*.wua)|*.wua'
    $d.Title = 'Choose your .wua file'
    $d.InitialDirectory = Get-PickerStart
    if ($d.ShowDialog($win)) { Start-Check $d.FileName }
}

# ---------------- the Settings tab
function Get-LauncherState {
    $s = Read-JsonFile $script:P.State
    $h = @{ mode = 'vr'; runtime = 'auto'; reportedCrash = '' }
    if ($s) { foreach ($k in @($h.Keys)) { if ($s.$k) { $h[$k] = [string]$s.$k } } }
    $h
}
function Set-LauncherState([string]$key, [string]$value) {
    $h = Get-LauncherState; $h[$key] = $value
    if (-not $script:Testing) { Write-JsonFile $script:P.State $h }
}
function Set-Setting([string]$key, [string]$value) {
    if ($script:S.Loading) { return }
    if ($key -eq 'runtime') { Set-LauncherState 'runtime' $value; return }
    if (Test-GameRunning $script:P) { Update-Settings; return }
    Save-Ini $script:P.Ini @{ $key = $value }
    Write-LLog "setting $key=$value"
}
function Add-SettingRow($panel, $def) {
    $dock = New-Object Windows.Controls.DockPanel
    if ($def.Type -eq 'bool') {
        $c = New-Object Windows.Controls.CheckBox
        $c.Style = $win.FindResource('Switch'); $c.Tag = $def.Key
        $c.Add_Click({ param($s, $e) Invoke-Safe 'setting' { Set-Setting $s.Tag $(if ($s.IsChecked) { '1' } else { '0' }) } })
    } else {
        $c = New-Object Windows.Controls.ComboBox
        $c.Style = $win.FindResource('Drop'); $c.Tag = $def.Key
        foreach ($ch in $def.Choices) { $i = New-Object Windows.Controls.ComboBoxItem; $i.Content = $ch[1]; $i.Tag = $ch[0]; $i.Padding = '10,5'; [void]$c.Items.Add($i) }
        $c.Add_SelectionChanged({ param($s, $e) if ($s.SelectedItem -and $null -ne $s.SelectedItem.Tag -and $s.SelectedItem.Tag -ne '?') { Invoke-Safe 'setting' { Set-Setting $s.Tag $s.SelectedItem.Tag } } })
    }
    [Windows.Automation.AutomationProperties]::SetName($c, $def.Label)
    [Windows.Controls.DockPanel]::SetDock($c, 'Right')
    $c.VerticalAlignment = 'Center'; $c.Margin = '16,0,3,0'
    [void]$dock.Children.Add($c)
    $sp = New-Object Windows.Controls.StackPanel; $sp.VerticalAlignment = 'Center'
    $t = New-Text $def.Label
    if ($def.InMenu) {
        $mark = New-Object Windows.Documents.Run('  VR'); $mark.FontSize = 10; $mark.FontWeight = 'Bold'; $mark.Foreground = New-Brush '#0F7F8C'; $mark.BaselineAlignment = 'Superscript'
        $t.Inlines.Add($mark)
    }
    [void]$sp.Children.Add($t)
    if ($def.Help) { $h = New-Text $def.Help 'P'; $h.FontSize = 12.5; $h.LineHeight = 17; [void]$sp.Children.Add($h) }
    [void]$dock.Children.Add($sp)
    $b = New-Object Windows.Controls.Border
    $b.BorderBrush = $win.FindResource('Line'); $b.BorderThickness = '0,0,0,2'; $b.Padding = '0,7'; $b.MinHeight = 52; $b.Child = $dock
    [void]$panel.Children.Add($b)
    $script:S.SettingUi[$def.Key] = $c
}
function Initialize-Settings {
    foreach ($d in Get-SettingDefs) { Add-SettingRow $(if ($d.Page -eq 1) { $U.SettingsLeft } else { $U.SettingsRight }) $d }
    Add-SettingRow $U.SettingsRight ([pscustomobject]@{ Key = 'runtime'; Label = 'Headset connection'; Help = 'Leave on Automatic unless Play picks the wrong one'; Type = 'choice'; InMenu = $false
            Choices = @(@('auto', 'Automatic'), @('steamvr', 'SteamVR'), @('system', 'Windows default')) })
    $U.SettingsNote.Text = 'Settings marked VR can also be changed in the headset menu.'
}
function Update-Settings {
    $script:S.Loading = $true
    try {
        $ini = Read-Ini $script:P.Ini
        $ls = Get-LauncherState
        $running = Test-GameRunning $script:P
        $defs = @(Get-SettingDefs) + @([pscustomobject]@{ Key = 'runtime'; Type = 'choice'; Def = 'auto' })
        foreach ($d in $defs) {
            $c = $script:S.SettingUi[$d.Key]
            $v = $(if ($d.Key -eq 'runtime') { $ls.runtime } else { Get-SettingValue $ini $d })
            if ($d.Type -eq 'bool') { $c.IsChecked = ($v -ne '0') }
            else {
                for ($i = $c.Items.Count - 1; $i -ge 0; $i--) { if ($c.Items[$i].Tag -eq '?') { $c.Items.RemoveAt($i) } }
                $hit = $null
                foreach ($it in $c.Items) { if ($it.Tag -eq $v) { $hit = $it } }
                if (-not $hit) {   # a value set in the headset menu that is not one of ours: shown, not changed
                    $hit = New-Object Windows.Controls.ComboBoxItem; $hit.Content = "Custom ($v)"; $hit.Tag = '?'; [void]$c.Items.Add($hit)
                }
                $c.SelectedItem = $hit
            }
            $c.IsEnabled = (-not $running -or $d.Key -eq 'runtime')
        }
        $U.SettingsBusy.Text = $(if ($running) { 'The game is running: close it to change settings here, or use the headset menu.' } else { '' })
    } finally { $script:S.Loading = $false }
}

# ---------------- the Play tab
function Set-PlayStatus([string]$state, [string]$detail, [bool]$canPlay) {
    $U.PlayState.Text = $state; $U.PlayDetail.Text = $detail; $U.BtnPlay.IsEnabled = $canPlay
}
function Update-Play {
    if ($script:S.GameProc) { Set-PlayStatus 'Playing' 'Close the game to come back here.' $false; return }
    if (-not (Test-GameBuilt $script:P)) { Set-PlayStatus 'Not built yet' 'Use the Install tab first.' $false; return }
    if (Test-GameRunning $script:P) { Set-PlayStatus 'Already running' 'Close the game first.' $false; return }
    if (-not (Get-GameDir $script:P)) { Set-PlayStatus 'Game files not found' 'They may have been moved. Build again on the Install tab.' $false; return }
    $m = Read-JsonFile $script:P.Marker
    $info = $(if ($m.region) { "$($m.region), version $($m.version)" } else { '' })
    if ($U.ModeFlat.IsChecked) { Set-PlayStatus 'Ready' "Plays in a window. $info" $true; return }
    $xr = Get-XrState (Get-LauncherState).runtime
    if (-not $xr.Ok) { Set-PlayStatus 'No headset software found' 'Start SteamVR or Virtual Desktop, or choose On this screen.' $false; return }
    Set-PlayStatus 'Ready' ("Headset through $($xr.Name). $info").Trim() $true
}
function Start-Play {
    Update-Play
    if (-not $U.BtnPlay.IsEnabled) { return }
    $headset = [bool]$U.ModeVr.IsChecked
    $xr = Get-XrState (Get-LauncherState).runtime
    $plan = Get-PlayPlan $script:P (Get-GameDir $script:P) $headset $xr
    Write-LLog "starting the game: headset=$headset runtime=$($xr.Name) override=$($xr.Set)"
    $script:S.Since = (Get-Date).AddSeconds(-2)
    $script:S.GameProc = Start-Game $plan
    Update-Play
}
function Update-Game {
    $p = $script:S.GameProc
    if (-not $p -or -not $p.HasExited) { return }
    $code = $p.ExitCode
    $script:S.GameProc = $null
    Write-LLog "the game ended with code $code"
    Update-Play
    if ($U.PageSettings.IsVisible) { Update-Settings }
    $crash = Find-Crash $script:P $script:S.Since $code
    if ($crash -and (Get-LauncherState).reportedCrash -ne $crash) { Set-LauncherState 'reportedCrash' $crash; Show-CrashOffer }
}
function Show-CrashOffer {
    Show-Sheet 'The game stopped unexpectedly' 'Would you like to make a report? It is a zip file on your PC with the logs and your settings. Nothing is sent by itself.' @(
        @{ Text = 'Not now' }, @{ Text = 'Make a report'; Primary = $true; Action = { Select-Tab 'help'; New-HelpReport } })
}

# ---------------- the Controls tab: the first two groups on the left page, the others on the right
function Initialize-Controls {
    $groups = @(
        @('Playing', @(@('Move Toad', 'Left stick'), @('Turn the camera', 'Right stick left / right'), @('Level bigger or smaller', 'Right stick up / down'),
                @('Level nearer or further', 'Hold left stick click + right stick up / down'), @('Follow Toad on or off', 'Click left stick'), @('Reset the game camera', 'Click right stick'),
                @('Raise or lower the view', 'R1 / L1'), @('First person', 'L2 (left trigger)'), @('Microphone platforms', 'Hold D-pad down'), @('Options in the headset', 'View / Minus button'))),
        @('With VR controllers', @(@('Point and touch', 'Hold right grip, right trigger taps'), @('Hold and move the level', 'Hold both grips'),
                @('Use the options menu', 'Point, trigger clicks'), @('Scroll the options', 'Point, right stick up / down'))),
        @('With Quest or Index controllers', @(@('Options in the headset', 'Left grip + Y'), @('Raise or lower the view', 'Left grip + right stick up / down'),
                @('Microphone platforms', 'Hold left grip + X'), @('Plus button', 'Left grip + B'), @('Switch options tabs', 'Right stick left / right'))),
        @('With a gamepad or keyboard', @(@('Touch cursor', 'Hold R2, right stick, A taps'), @('Recentre', 'F8'), @('Reset size and height', 'Home'), @('Settings window', 'Esc or F1'))))
    foreach ($g in $groups) {
        $panel = $(if ($g[0] -eq 'Playing' -or $g[0] -eq 'With VR controllers') { $U.ControlsLeft } else { $U.ControlsRight })
        $h = New-Text $g[0] 'H2'; $h.Margin = $(if ($panel.Children.Count) { '0,14,0,0' } else { '0' })
        [void]$panel.Children.Add($h)
        foreach ($row in $g[1]) {
            $grid = New-Object Windows.Controls.Grid
            foreach ($w in 1, 1) { $cd = New-Object Windows.Controls.ColumnDefinition; [void]$grid.ColumnDefinitions.Add($cd) }
            $a = New-Text $row[0]; $b = New-Text $row[1]; $b.FontWeight = 'Bold'; $b.TextAlignment = 'Right'; $b.Margin = '10,0,0,0'
            [Windows.Controls.Grid]::SetColumn($b, 1)
            [void]$grid.Children.Add($a); [void]$grid.Children.Add($b)
            $line = New-Object Windows.Controls.Border
            $line.BorderBrush = $win.FindResource('Line'); $line.BorderThickness = '0,0,0,2'; $line.Padding = '0,5'; $line.Child = $grid
            [void]$panel.Children.Add($line)
        }
    }
    $n = New-Text 'Quest and Index: "left grip" is the hand that does not point (the right grip if you point with the left). On Index, X and Y are the left A and B buttons.' 'P'
    $n.Margin = '0,12,0,0'; $n.FontSize = 13
    [void]$U.ControlsRight.Children.Add($n)
}

# ---------------- the Help tab
function New-HelpReport {
    $zip = New-Report $script:P "$($script:App.name) $($script:App.version)"
    Write-LLog "report made: $zip"
    $U.ReportDone.Text = "Saved: $zip`r`nNothing was sent. Attach this file to your message."
    Show-When $U.ReportDone $true
    if (-not $script:Testing) { Start-Process explorer.exe -ArgumentList "/select,`"$zip`"" }
}
function Add-Shortcut {
    $path = New-DesktopShortcut $script:P.Root $script:App.name ([Environment]::GetFolderPath('Desktop'))
    Write-LLog "shortcut made: $path"
    Show-Sheet 'Shortcut made' "`"$($script:App.name)`" is on your desktop and opens this launcher. If you move the game folder, make a new one." @(@{ Text = 'Close'; Primary = $true })
}
function Show-Uninstall {
    if (Test-GameRunning $script:P) { Show-Sheet 'Close the game first' 'The game is still running.' @(@{ Text = 'Close' }); return }
    if ($script:S.Job -eq 'build') { Show-Sheet 'The build is running' 'Stop the build first (Install tab).' @(@{ Text = 'Close' }); return }
    $list = @(Get-UninstallList $script:P $false | ForEach-Object { $r = $_.Substring($script:P.Root.Length).TrimStart('\'); if ($r -like 'logs\*') { '  logs\' } else { '  ' + $r } } | Select-Object -Unique)
    if (-not $list.Count) { $list = @('  (nothing has been built yet)') }
    $text = "These are deleted from the game folder:`r`n`r`n$($list -join "`r`n")`r`n`r`nYour own copy of the game and the launcher stay. Your saves (data\save) stay too, unless you tick the box."
    Show-Sheet 'Uninstall?' $text @(@{ Text = 'Cancel' }, @{ Text = 'Delete'; Primary = $true; Action = { param($saves) Invoke-DoUninstall $saves } }) 'Also delete my saves'
}
function Invoke-DoUninstall([bool]$saves) {
    Stop-Work
    Write-LLog "uninstall, saves too: $saves"
    $script:LogFile = ''   # the logs are being deleted
    $failed = @(Invoke-Uninstall $script:P $saves)
    $script:S.Check = $null; $script:S.Game = ''
    Set-InstallState 'norom'; Update-Art
    if ($failed.Count) { Show-Sheet 'Not everything was deleted' ("Windows would not delete:`r`n" + ($failed -join "`r`n")) @(@{ Text = 'Close' }) }
    else { Show-Sheet 'Deleted' 'The built game is gone. To remove the launcher as well, delete the game folder and the desktop shortcut if you made one.' @(@{ Text = 'Close' }) }
    [void][IO.Directory]::CreateDirectory($script:P.Logs)
    $script:LogFile = Join-Path $script:P.Logs 'launcher.log'
}

# ------------------------------------------------------------------ wiring
Initialize-Settings
Initialize-Controls
foreach ($n in 'Install', 'Play', 'Settings', 'Controls', 'Help') {
    $U["Tab$n"].Tag = $n.ToLowerInvariant()
    $U["Tab$n"].Add_Checked({ param($s, $e) Invoke-Safe 'tab' { Select-Tab $s.Tag } })
}
$U.BtnFolder.Add_Click({ Invoke-Safe 'choose folder' { Select-GameFolder } })
$U.BtnFile.Add_Click({ Invoke-Safe 'choose file' { Select-GameFile } })
$U.BtnBuild.Add_Click({ Invoke-Safe 'build' { Start-Build } })
$U.BtnRetry.Add_Click({ Invoke-Safe 'build' { Start-Build } })
$U.BtnOther.Add_Click({ Invoke-Safe 'other' { $script:S.Check = $null; Set-InstallState 'norom' } })
$U.BtnFailOther.Add_Click({ Invoke-Safe 'other' { $script:S.Check = $null; Set-InstallState 'norom' } })
$U.BtnRebuild.Add_Click({ Invoke-Safe 'rebuild' { $script:S.Check = $null; Set-InstallState 'norom' } })
$U.BtnStop.Add_Click({ Invoke-Safe 'stop' { Show-Sheet 'Stop building?' 'You can build again later.' @(@{ Text = 'Keep building' }, @{ Text = 'Stop'; Primary = $true; Action = { if ($script:S.Job -eq 'build') { Stop-Build } } }) } })
$U.BtnFailReport.Add_Click({ Invoke-Safe 'report' { Select-Tab 'help'; New-HelpReport } })
$U.BtnGoPlay.Add_Click({ Invoke-Safe 'go play' { Select-Tab 'play' } })
$U.BtnPlay.Add_Click({ Invoke-Safe 'play' { Start-Play } })
$U.ModeVr.Add_Checked({ Invoke-Safe 'mode' { if (-not $script:S.Loading) { Set-LauncherState 'mode' 'vr'; Update-Play } } })
$U.ModeFlat.Add_Checked({ Invoke-Safe 'mode' { if (-not $script:S.Loading) { Set-LauncherState 'mode' 'flat'; Update-Play } } })
$U.BtnReport.Add_Click({ Invoke-Safe 'report' { New-HelpReport } })
$U.BtnOpenFolder.Add_Click({ Invoke-Safe 'open folder' { Start-Process explorer.exe -ArgumentList "`"$($script:P.Root)`"" } })
foreach ($b in $U.BtnShortcut, $U.BtnShortcut2) { $b.Add_Click({ Invoke-Safe 'shortcut' { Add-Shortcut } }) }
$U.BtnUninstall.Add_Click({ Invoke-Safe 'uninstall' { Show-Uninstall } })
foreach ($pair in @(@('BtnProject', 'project'), @('BtnIssues', 'issues'))) {
    $url = [string]$script:App.links.($pair[1])
    if ($url -match '^https://') { Show-When $U[$pair[0]] $true; $U[$pair[0]].Tag = $url; $U[$pair[0]].Add_Click({ param($s, $e) Invoke-Safe 'link' { Start-Process $s.Tag } }) }
}

# the state the install folder is in
function Initialize-State {
    $script:S.Loading = $true
    if ((Get-LauncherState).mode -eq 'flat') { $U.ModeFlat.IsChecked = $true }
    $script:S.Loading = $false
    Show-When $U.TestNote (-not (Get-EngineScript $script:Dir 'install.ps1' 'install_sim.ps1').Real)
    $m = Read-JsonFile $script:P.Marker
    if ($m) {
        $script:S.Check = $m; $script:S.Game = [string]$m.game
        Set-InstallState 'done'
    } else { Set-InstallState 'norom' }
    Update-Art
    Select-Tab $(if (Test-GameBuilt $script:P) { 'play' } else { 'install' })
}

# the window's size inside a work area given in device independent units
function Get-WindowSize([double]$workW, [double]$workH) {
    $w = [Math]::Min(1176, $workW - 8); $h = [Math]::Min(759, $workH - 8)
    # keep the design's shape so that no wide empty borders appear
    $k = [Math]::Min(($w - 16) / 1160, ($h - 39) / 720)
    @{ W = [Math]::Floor(1160 * $k + 16); H = [Math]::Floor(720 * $k + 39) }
}

# ------------------------------------------------------------------ snapshot (never shows the window)
function Set-SnapshotState([string]$name) {
    $fake = [pscustomobject]@{ ok = $true; reason = ''; region = 'Europe'; version = '16'; kind = 'folder'; title = $script:App.game }
    $U.TestNote.Visibility = 'Collapsed'
    switch ($name) {
        'norom' { $script:S.Check = $null; Set-InstallState 'norom' }
        'artmissing' { $script:S.Check = $null; Set-InstallState 'norom' }
        'refused' { $script:S.Check = $null; $script:S.Reason = 'This is the Japanese version. The European or American version is needed.'; Set-InstallState 'refused' }
        'checking' { $script:S.Check = $null; Set-InstallState 'checking'; $U.CheckBar.Value = 60; $U.CheckText.Text = 'Reading the game information' }
        'found' { $script:S.Check = $fake; Set-InstallState 'found' }
        'building' { $script:S.Check = $fake; Set-InstallState 'building'; $U.BuildBar.Value = 62; $U.BuildStep.Text = 'Step 4 of 6: Turning the game into a PC program'; $U.BuildText.Text = '31 of 50 parts' }
        'failed' { $script:S.Check = $fake; $script:S.FailText = 'Building the program did not work: the compiler stopped with an error in part 17 of 50. This line is long on purpose to show that it wraps.'; Set-InstallState 'failed' }
        'done' { $script:S.Check = $fake; Set-InstallState 'done' }
        'ready' { Set-PlayStatus 'Ready' 'Headset through SteamVR. Europe, version 16' $true }
        'uninstall' { Show-Uninstall }
        'crash' { Show-CrashOffer }
        'closebuild' { Show-Sheet 'Stop building?' 'You can build again later.' @(@{ Text = 'Keep building' }, @{ Text = 'Stop'; Primary = $true }) }
        '' { }
        default { throw "unknown state $name" }
    }
}
function Save-Snapshot([string]$png, [double]$scale, [string]$screen) {
    $size = @{ W = 1176; H = 759 }
    if ($screen -match '^(\d+)x(\d+)$') { $size = Get-WindowSize ([double]$Matches[1] / $scale) ([double]$Matches[2] / $scale - 40) }
    $w = $size.W - 16; $h = $size.H - 39
    $root = $win.Content
    foreach ($i in 1, 2) {
        $root.Measure((New-Object Windows.Size($w, $h)))
        $root.Arrange((New-Object Windows.Rect(0, 0, $w, $h)))
        $root.UpdateLayout()
        [Windows.Threading.Dispatcher]::CurrentDispatcher.Invoke([Action] {}, [Windows.Threading.DispatcherPriority]::Background)
    }
    $bmp = New-Object Windows.Media.Imaging.RenderTargetBitmap([int][Math]::Round($w * $scale), [int][Math]::Round($h * $scale), (96 * $scale), (96 * $scale), [Windows.Media.PixelFormats]::Pbgra32)
    $bmp.Render($root)
    $enc = New-Object Windows.Media.Imaging.PngBitmapEncoder
    $enc.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($bmp))
    $fs = [IO.File]::Create($png)
    try { $enc.Save($fs) } finally { $fs.Dispose() }
}

if ($Snapshot) {
    try {
        Initialize-State
        if ($Tab) { Select-Tab $Tab.ToLowerInvariant() }
        Set-SnapshotState $State
        Save-Snapshot ([IO.Path]::GetFullPath($Snapshot)) $Scale $Screen
        Write-Host "snapshot: $Snapshot"
        exit 0
    } catch { [Console]::Error.WriteLine("snapshot failed: $($_.Exception.Message)`r`n$($_.ScriptStackTrace)"); exit 1 }
}
if ($Library) { return }

# ------------------------------------------------------------------ run
try {
    Initialize-State
    $wa = [Windows.SystemParameters]::WorkArea
    $size = Get-WindowSize $wa.Width $wa.Height
    $win.MinWidth = [Math]::Min($win.MinWidth, $size.W); $win.MinHeight = [Math]::Min($win.MinHeight, $size.H)
    $win.Width = $size.W; $win.Height = $size.H

    $timer = New-Object Windows.Threading.DispatcherTimer
    $timer.Interval = [TimeSpan]::FromMilliseconds(200)
    $script:Tick = 0
    $timer.Add_Tick({
            Invoke-Safe 'timer' {
                Update-Job
                Update-Game
                $script:Tick++
                if ($script:Tick % 15 -eq 0 -and $U.PagePlay.IsVisible) { Update-Play }
            } })
    $win.Add_Activated({ Invoke-Safe 'focus' { if ($U.PageSettings.IsVisible) { Update-Settings } elseif ($U.PagePlay.IsVisible) { Update-Play } } })
    $win.AllowDrop = $true
    $win.Add_PreviewDragOver({ param($s, $e)
            $ok = $e.Data.GetDataPresent([Windows.DataFormats]::FileDrop) -and $script:S.Install -in 'norom', 'refused', 'found', 'done' -and $U.PageInstall.IsVisible -and $U.Sheet.Visibility -ne 'Visible'
            $e.Effects = $(if ($ok) { [Windows.DragDropEffects]::Copy } else { [Windows.DragDropEffects]::None })
            $e.Handled = $true })
    $win.Add_Drop({ param($s, $e) Invoke-Safe 'drop' { $f = @($e.Data.GetData([Windows.DataFormats]::FileDrop)); if ($f.Count -and $script:S.Install -in 'norom', 'refused', 'found', 'done' -and $U.PageInstall.IsVisible) { Start-Check $f[0] } } })
    $win.Add_PreviewKeyDown({ param($s, $e)
            if ($e.Key -eq 'Escape' -and $U.Sheet.Visibility -eq 'Visible') { Close-Sheet; $e.Handled = $true }
            if ($e.Key -eq 'Tab' -and ([Windows.Input.Keyboard]::Modifiers -band [Windows.Input.ModifierKeys]::Control) -and $U.Sheet.Visibility -ne 'Visible') {
                $order = 'install', 'play', 'settings', 'help'
                $at = 0; for ($i = 0; $i -lt 4; $i++) { if ($U["Tab$($order[$i])"].IsChecked) { $at = $i } }
                $step = $(if ([Windows.Input.Keyboard]::Modifiers -band [Windows.Input.ModifierKeys]::Shift) { 3 } else { 1 })
                Invoke-Safe 'tab key' { Select-Tab $order[($at + $step) % 4] }
                $e.Handled = $true
            } })
    $win.Add_Closing({ param($s, $e)
            if ($script:S.Job -eq 'build') {
                $e.Cancel = $true
                Show-Sheet 'The build is still running' 'Closing now stops it.' @(@{ Text = 'Keep building' }, @{ Text = 'Stop and close'; Primary = $true; Action = { Stop-Work; $win.Close() } })
            } })
    $win.Add_Closed({ $timer.Stop(); Stop-Work; if ($script:S.Art) { Stop-Child $script:S.Art } })
    $win.Add_ContentRendered({
            Write-LLog 'window shown'
            if ($env:TT_FROM_CMD) {   # the console only matters when something fails: out of the way once the window is up
                try {
                    $api = Add-Type -Namespace TT -Name Win -PassThru -MemberDefinition '[DllImport("kernel32.dll")] public static extern System.IntPtr GetConsoleWindow(); [DllImport("user32.dll")] public static extern bool ShowWindow(System.IntPtr h, int c);'
                    [void]$api::ShowWindow($api::GetConsoleWindow(), 6)
                } catch { Write-LLog "(console not minimised: $($_.Exception.Message))" }
            } })
    [Windows.Threading.Dispatcher]::CurrentDispatcher.add_UnhandledException({ param($s, $a)
            Write-LLog ("ERROR (window): " + $a.Exception.ToString())
            $a.Handled = $true })
    $timer.Start()
    if ($env:TT_SMOKE) {   # test only: the window opens far off screen, checks the folder TT_SMOKE, and closes by itself
        $win.WindowStartupLocation = 'Manual'; $win.Left = -32000; $win.Top = -32000; $win.ShowInTaskbar = $false; $win.ShowActivated = $false
        Start-Check $env:TT_SMOKE
        $bye = New-Object Windows.Threading.DispatcherTimer
        $bye.Interval = [TimeSpan]::FromSeconds(5)
        $bye.Add_Tick({ $bye.Stop(); Write-LLog "smoke: state $($script:S.Install)"; $win.Close() })
        $bye.Start()
    }
    [void]$win.ShowDialog()
    Write-LLog 'launcher closed'
    exit 0
}
catch {
    Write-LLog ("FATAL: $($_.Exception.Message)`r`n" + $_.ScriptStackTrace)
    Show-Fatal ("The launcher stopped with an error.`r`n`r`n$($_.Exception.Message)`r`n`r`nThe log is in: $($script:P.Logs)")
    exit 1
}
