# Makes <OutDir>\title.png and icon.png from <GamePath>\meta\bootTvTex.tga and iconTex.tga. Never fails an install: exit code is always 0.
# Plain ASCII. -Library only defines the functions (for selftest.ps1).
param([string]$GamePath = '', [string]$OutDir = '', [switch]$Library)

# TGA type 2 (plain) or 10 (run length), 24 or 32 bit, origin at any corner. Returns top-down BGR or BGRA rows.
function Read-Tga([string]$path) {
    $b = [IO.File]::ReadAllBytes($path)
    if ($b.Length -lt 18) { throw 'not a TGA file' }
    $type = $b[2]; $w = $b[12] + 256 * $b[13]; $h = $b[14] + 256 * $b[15]; $bpp = $b[16]; $desc = $b[17]
    if (($type -ne 2 -and $type -ne 10) -or ($bpp -ne 24 -and $bpp -ne 32) -or $b[1] -ne 0) { throw "unsupported TGA (type $type, $bpp bit)" }
    if ($w -lt 1 -or $h -lt 1 -or $w -gt 4096 -or $h -gt 4096) { throw "unsupported TGA size ${w}x$h" }
    $n = [int]($bpp / 8); $total = $w * $h * $n; $pos = 18 + $b[0]
    $px = New-Object byte[] $total
    if ($type -eq 2) {
        if ($b.Length - $pos -lt $total) { throw 'truncated TGA' }
        [Array]::Copy($b, $pos, $px, 0, $total)
    } else {
        $at = 0
        while ($at -lt $total) {
            if ($pos -ge $b.Length) { throw 'truncated TGA' }
            $head = $b[$pos]; $pos++
            $len = (($head -band 127) + 1) * $n
            if ($at + $len -gt $total) { throw 'broken TGA run' }
            if ($head -band 128) {
                if ($pos + $n -gt $b.Length) { throw 'truncated TGA' }
                [Array]::Copy($b, $pos, $px, $at, $n); $pos += $n
                for ($done = $n; $done -lt $len; $done += $c) { $c = [Math]::Min($done, $len - $done); [Array]::Copy($px, $at, $px, $at + $done, $c) }
            } else {
                if ($pos + $len -gt $b.Length) { throw 'truncated TGA' }
                [Array]::Copy($b, $pos, $px, $at, $len); $pos += $len
            }
            $at += $len
        }
    }
    $stride = $w * $n
    if (-not ($desc -band 32)) {   # origin at the bottom: turn the rows over
        $flip = New-Object byte[] $total
        for ($y = 0; $y -lt $h; $y++) { [Array]::Copy($px, $y * $stride, $flip, ($h - 1 - $y) * $stride, $stride) }
        $px = $flip
    }
    if ($desc -band 16) {   # origin at the right: mirror each row
        $m = New-Object byte[] $total
        for ($y = 0; $y -lt $h; $y++) { for ($x = 0; $x -lt $w; $x++) { [Array]::Copy($px, $y * $stride + $x * $n, $m, $y * $stride + ($w - 1 - $x) * $n, $n) } }
        $px = $m
    }
    @{ Width = $w; Height = $h; Bytes = $n; Pixels = $px }
}
function Save-Png($img, [string]$path) {
    $fmt = $(if ($img.Bytes -eq 4) { [Windows.Media.PixelFormats]::Bgra32 } else { [Windows.Media.PixelFormats]::Bgr24 })
    $bmp = [Windows.Media.Imaging.BitmapSource]::Create($img.Width, $img.Height, 96, 96, $fmt, $null, [byte[]]$img.Pixels, $img.Width * $img.Bytes)
    $enc = New-Object Windows.Media.Imaging.PngBitmapEncoder
    $enc.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($bmp))
    $tmp = "$path.new"
    $fs = [IO.File]::Create($tmp)
    try { $enc.Save($fs) } finally { $fs.Dispose() }
    if ([IO.File]::Exists($path)) { [IO.File]::Delete($path) }
    [IO.File]::Move($tmp, $path)
}
if ($Library) { return }

try { [Console]::OutputEncoding = New-Object Text.UTF8Encoding($false) } catch { }
try {
    $mp = [Environment]::GetEnvironmentVariable('PSModulePath', 'Machine'); if ($mp) { $env:PSModulePath = $mp }
    Add-Type -AssemblyName WindowsBase, PresentationCore
    [void][IO.Directory]::CreateDirectory($OutDir)
    foreach ($pair in @(@('bootTvTex.tga', 'title.png'), @('iconTex.tga', 'icon.png'))) {
        $src = Join-Path $GamePath ('meta\' + $pair[0])
        try {
            if (-not (Test-Path -LiteralPath $src)) { [Console]::Out.WriteLine("art: no $($pair[0])"); continue }
            Save-Png (Read-Tga $src) (Join-Path $OutDir $pair[1])
            [Console]::Out.WriteLine("art: $($pair[1]) made")
        } catch { [Console]::Out.WriteLine("art: $($pair[0]) skipped: $($_.Exception.Message)") }
    }
} catch { [Console]::Out.WriteLine("art: failed: $($_.Exception.Message)") }
exit 0
