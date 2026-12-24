# Builds the release kit: <Out>\kit, <Out>\licences and <Out>\work (build folder, proof.txt, logs).
# The prebuilt runtime is made from the working patched tree against placeholder guest code; the player's PC
# translates and compiles only the game code. Works offline when the two downloads and the dependency sources
# are already here. Plain ASCII.
param(
    [string]$Out = '',                      # default: ct\release-out
    [string]$Downloads = '',                # llvm-mingw and embeddable Python zips; default <Out>\cache
    [string]$DependencySources = '',        # glslang-src, sdl3-src, ...; default ct\build\game-windows\_deps
    [string]$VulkanInclude = '',            # default: newest C:\VulkanSDK\<version>\Include
    [string]$CMakeRoot = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake',
    [string]$ProofGame = '',                # only searched for in the finished kit; default ct\game
    [int]$Jobs = 0
)
$ErrorActionPreference = 'Stop'
$ct = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Out) { $Out = Join-Path $ct 'release-out' }
if (-not $Downloads) { $Downloads = Join-Path $Out 'cache' }
if (-not $DependencySources) { $DependencySources = Join-Path $ct 'build\game-windows\_deps' }
if (-not $ProofGame) { $ProofGame = Join-Path $ct 'game' }
if (-not $Jobs) { $Jobs = [Environment]::ProcessorCount }
if (-not $VulkanInclude) {
    $sdk = Get-ChildItem 'C:\VulkanSDK' -Directory -ErrorAction SilentlyContinue | Sort-Object { [version]$_.Name } | Select-Object -Last 1
    if (-not $sdk) { throw 'No Vulkan SDK under C:\VulkanSDK: give -VulkanInclude.' }
    $VulkanInclude = Join-Path $sdk.FullName 'Include'
}

$pins = @(
    @{ Name = 'llvm-mingw-20261202-ucrt-x86_64.zip'; Sha = '89853ceeae5863c9e69b13576d0da910b586aff5b250a3a4c2951cd71b497158'
       Url = 'https://github.com/mstorsjo/llvm-mingw/releases/download/20261202/llvm-mingw-20261202-ucrt-x86_64.zip' },
    @{ Name = 'python-3.14.8-embed-amd64.zip'; Sha = 'a93abe456ab01bd96d7a085b3cdb6566b3063f4241360d114142fbdb07f0a310'
       Url = 'https://www.python.org/ftp/python/3.14.8/python-3.14.8-embed-amd64.zip' }
)
[void][IO.Directory]::CreateDirectory($Downloads)
foreach ($p in $pins) {
    $file = Join-Path $Downloads $p.Name
    if (-not (Test-Path -LiteralPath $file)) {
        Write-Output "Downloading $($p.Name)"
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -UseBasicParsing -Uri $p.Url -OutFile $file
    }
    $sha = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($sha -ne $p.Sha) { throw "$($p.Name): SHA-256 is $sha, expected $($p.Sha). Delete the file and run again." }
}

$python = Join-Path $Out 'kit\python'
if (Test-Path -LiteralPath $python) { Remove-Item -LiteralPath $python -Recurse -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::ExtractToDirectory((Join-Path $Downloads $pins[1].Name), $python)

& (Join-Path $python 'python.exe') -B -u (Join-Path $PSScriptRoot 'make_kit.py') --out $Out `
    --llvm-zip (Join-Path $Downloads $pins[0].Name) --downloads $Downloads --deps $DependencySources `
    --vulkan-include $VulkanInclude --cmake-root $CMakeRoot --proof-game $ProofGame --jobs $Jobs
if ($LASTEXITCODE -ne 0) { throw 'Building the kit failed' }
