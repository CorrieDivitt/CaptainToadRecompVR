# Stand-in for check_rom.ps1 (used only while that file is absent). Same contract: -Path, optional "@progress n text" lines, then one JSON line.
# It reads meta\meta.xml of a game folder. A .wua file is accepted by its name only; the build has to check it.
param([Parameter(Mandatory)][string]$Path)
try { [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false) } catch { }
function Done($ok, $reason, $region = '', $version = '', $kind = '', $title = '') {
    [Console]::Out.WriteLine(([ordered]@{ ok = $ok; reason = $reason; region = $region; version = $version; kind = $kind; title = $title } | ConvertTo-Json -Compress))
    exit 0
}
try {
    [Console]::Out.WriteLine('@progress 20 Looking at what you chose')
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        if ([IO.Path]::GetExtension($Path) -ne '.wua') { Done $false 'That file is not a .wua archive. Choose the game folder or a .wua file.' }
        Done $true 'A Cemu archive. It is checked fully when the game is built.' '' '' 'wua' 'Cemu archive'
    }
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) { Done $false 'That folder or file cannot be found.' }
    foreach ($d in 'code', 'content', 'meta') {
        if (-not (Test-Path -LiteralPath (Join-Path $Path $d) -PathType Container)) { Done $false 'That folder is not a game folder: it needs the folders code, content and meta inside it.' }
    }
    [Console]::Out.WriteLine('@progress 60 Reading the game information')
    $meta = Join-Path $Path 'meta\meta.xml'
    if (-not (Test-Path -LiteralPath $meta)) { Done $false 'The file meta\meta.xml is missing, so the game cannot be identified.' }
    [xml]$x = [IO.File]::ReadAllText($meta)
    $id = ([string]$x.menu.title_id.'#text').ToUpperInvariant()
    $ver = [string]$x.menu.title_version.'#text'
    $title = ([string]$x.menu.longname_en.'#text') -replace '\s+', ' '
    $region = @{ '0005000010180700' = 'Europe'; '0005000010180600' = 'USA'; '0005000010180500' = 'Japan' }[$id]
    if (-not $region) { Done $false "This is a different game ($title)." '' $ver 'folder' $title }
    if ($region -ne 'Europe') { Done $false "This is the $region version. The European version is needed." $region $ver 'folder' $title }
    if ($ver -ne '16') { Done $false "This copy is version $ver. It needs update 16 merged into it." $region $ver 'folder' $title }
    if (-not (Get-ChildItem -LiteralPath (Join-Path $Path 'code') -Filter '*.rpx')) { Done $false 'The program file is missing from the code folder.' $region $ver 'folder' $title }
    Done $true 'This is the right game.' $region $ver 'folder' $title
} catch { Done $false "The game could not be read: $($_.Exception.Message)" }
