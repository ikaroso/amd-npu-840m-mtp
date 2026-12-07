param(
    [string]$Source = (Join-Path $PSScriptRoot '..\.build\fastflowlm'),
    [string]$KernelRoot = (Join-Path $PSScriptRoot '..\.build\native-mtp-fast'),
    [string]$Output = (Join-Path $PSScriptRoot '..\.build\mtp-fast-switches'),
    [switch]$ReuseKernels
)

$ErrorActionPreference = 'Stop'
function Write-Utf8([string]$Path, [string]$Value) {
    $full = if ([System.IO.Path]::IsPathRooted($Path)) { $Path } else { Join-Path (Get-Location).Path $Path }
    [System.IO.File]::WriteAllText($full, $Value, [System.Text.UTF8Encoding]::new($false))
}

$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$revision = & git -C $sourcePath rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne '2a29fac1fafa02a3dc2ff659d0933663c9b60946') {
    throw 'The FastFlowLM source checkout must be at the pinned revision.'
}

$root = (New-Item -ItemType Directory -Path $Output -Force).FullName
$package = Join-Path $root 'apps'
$builder = Join-Path $PSScriptRoot 'build_text_kernel.ps1'

$apps = [ordered]@{
    delta = @{ Kernel='mtp-deltanet-four';  Dir=(Join-Path $KernelRoot 'mtp-deltanet-four');  Prj='deltanet_layer.mlir.prj'; Xclbin='deltanet_layer_4.xclbin' }
    attn  = @{ Kernel='mtp-attention-four'; Dir=(Join-Path $KernelRoot 'mtp-attention-four'); Prj='layer.mlir.prj';          Xclbin='attention_layer_4.xclbin' }
    lm    = @{ Kernel='mtp-lm-head-q4-four'; Dir=(Join-Path $KernelRoot 'mtp-lm-head-q4-four'); Prj='lm_head.mlir.prj';       Xclbin='lm_head_q4k_4.xclbin' }
    mtp   = @{ Kernel='mtp-draft-fast';     Dir=(Join-Path $KernelRoot 'mtp-draft-fast');     Prj='MTP_layer.mlir.prj';      Xclbin='MTP_layer_fast.xclbin' }
}

if (-not $ReuseKernels) {
    foreach ($name in $apps.Keys) {
        $a = $apps[$name]
        & $builder -Source $sourcePath -Kernel $a.Kernel -Output $a.Dir -GenerateTransaction
    }
}

foreach ($name in $apps.Keys) {
    $a = $apps[$name]
    $project = Join-Path $a.Dir $a.Prj
    $cores = @(Get-ChildItem -LiteralPath $project -Filter 'elfs_main_core_*.elf' -File -Recurse)
    if (-not $cores.Count) { throw "Core ELFs are missing from $project" }
    foreach ($core in $cores) {
        Copy-Item -LiteralPath $core.FullName -Destination (Join-Path $project $core.Name.Substring(10)) -Force
    }
}

$kit = Join-Path $sourcePath 'flm-dev-kit'
$launch = Join-Path $kit 'aie2p-launchlib\launchlib'
$generator = Join-Path $kit 'FLM_Xclbin\Qwen3_5\prefill_switches\switch_files.cpp'
$exe = Join-Path $root 'switch_files.exe'
$packager = Join-Path $root 'make_package.py'

$upstreamPackager = Get-Content -LiteralPath (Join-Path $launch 'tools\make_package.py') -Raw
$explicitPacketType = 'pkt_type = \d+, pkt_id'
if (-not $upstreamPackager.Contains($explicitPacketType)) { throw 'The control-packet parser changed upstream.' }
$winPackager = $upstreamPackager.Replace($explicitPacketType, '(?:pkt_type = \d+, )?pkt_id')
Write-Utf8 $packager $winPackager

$oldPath = $env:PATH
Push-Location -LiteralPath $root
try {
    $env:PATH = "$(Join-Path $env:PEANO_INSTALL_DIR 'bin');$oldPath"
    Get-Command llvm-objdump, cl -ErrorAction Stop | Out-Null
    $pkgArgs = @($packager, '-o', $package)
    foreach ($name in $apps.Keys) {
        $pkgArgs += "$name=$($apps[$name].Dir)"
    }
    & python @pkgArgs
    if ($LASTEXITCODE -ne 0) { throw 'AIE application packaging failed.' }
    foreach ($name in $apps.Keys) {
        $manifest = Join-Path $package "$name/manifest.txt"
        if (-not (Select-String -LiteralPath $manifest -Pattern '^tile \d+ \d+ \d+$' -Quiet) -or
            -not (Select-String -LiteralPath $manifest -Pattern '^census objdump$' -Quiet)) {
            throw "The $name package is missing controller routes or the core lock census."
        }
    }
    & cl /nologo /std:c++20 /EHsc /Zc:__cplusplus /utf-8 /O2 "/I$launch\include" "/I$kit\FLM_DLL\include" "/Fe:$exe" $generator
    if ($LASTEXITCODE -ne 0) { throw 'Compiling switch_files.exe failed.' }
    & $exe --package $package --out $root --apps delta,attn,lm,mtp --file qwen3_5_mtp.switches
    if ($LASTEXITCODE -ne 0) { throw 'Generating qwen3_5_mtp.switches failed.' }
} finally {
    $env:PATH = $oldPath
    Pop-Location
}

$hashes = [ordered]@{}
foreach ($name in $apps.Keys) {
    $a = $apps[$name]
    $x = Join-Path $a.Dir $a.Xclbin
    $hashes[$a.Xclbin] = (Get-FileHash -LiteralPath $x -Algorithm SHA256).Hash.ToLowerInvariant()
}
$hashes['qwen3_5_mtp.switches'] = (Get-FileHash -LiteralPath (Join-Path $root 'qwen3_5_mtp.switches') -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Utf8 (Join-Path $root 'mtp-switches.json') ($hashes | ConvertTo-Json)
Write-Output $root
