param(
    [string]$Source = (Join-Path $PSScriptRoot '..\.build\fastflowlm'),
    [string]$Output = (Join-Path $PSScriptRoot '..\.build\decode-switches-rebuilt'),
    [switch]$ReuseBuild
)

$ErrorActionPreference = 'Stop'
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$revision = & git -C $sourcePath rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne '2a29fac1fafa02a3dc2ff659d0933663c9b60946') {
    throw 'The FastFlowLM source checkout must be at the pinned revision.'
}
$root = if ($ReuseBuild) { (Resolve-Path -LiteralPath $Output).Path } else { (New-Item -ItemType Directory -Path $Output).FullName }
$layer = Join-Path $root 'layer'
$head = Join-Path $root 'lm'
$package = Join-Path $root 'apps'
$builder = Join-Path $PSScriptRoot 'build_text_kernel.ps1'
if (-not $ReuseBuild) {
    & $builder -Source $sourcePath -Kernel decoding -Output $layer -GenerateTransaction
    & $builder -Source $sourcePath -Kernel lm-head-q4 -Output $head -GenerateTransaction
}

$layerProject = Join-Path $layer 'layer.mlir.prj'
$layout = Get-Content -LiteralPath (Join-Path $layerProject 'input_with_addresses.mlir') -Raw
$rtps = [regex]::Matches($layout, 'address = (\d+) : i32, mem_bank = \d+ : i32, sym_name = "RTP_L_attn_(qk|kv)_core_([\d_]+)"')
if ($rtps.Count -ne 4) { throw 'Expected four attention RTP buffers.' }
$expected = @{ 'qk_2_3' = 53248; 'qk_4_3' = 53248; 'kv_3_3' = 53536; 'kv_5_3' = 53536 }
foreach ($rtp in $rtps) {
    $key = $rtp.Groups[2].Value + '_' + $rtp.Groups[3].Value
    if ($expected[$key] -ne [int]$rtp.Groups[1].Value) { throw "Unexpected RTP address for $key." }
    $expected.Remove($key)
}

foreach ($project in @($layerProject, (Join-Path $head 'lm_head.mlir.prj'))) {
    $cores = @(Get-ChildItem -LiteralPath $project -Filter 'elfs_main_core_*.elf' -File -Recurse)
    if (-not $cores.Count) { throw "Core ELFs are missing from $project" }
    foreach ($core in $cores) {
        Copy-Item -LiteralPath $core.FullName -Destination (Join-Path $project $core.Name.Substring(10))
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
# The Windows MLIR printer omits the default packet type from controller IDs.
$winPackager = $upstreamPackager.Replace($explicitPacketType, '(?:pkt_type = \d+, )?pkt_id')
Set-Content -LiteralPath $packager -Value $winPackager -Encoding utf8NoBOM -NoNewline
$oldPath = $env:PATH
Push-Location -LiteralPath $root
try {
    $env:PATH = "$(Join-Path $env:PEANO_INSTALL_DIR 'bin');$oldPath"
    Get-Command llvm-objdump, cl -ErrorAction Stop | Out-Null
    & python $packager -o $package "layer=$layer" "lm=$head"
    if ($LASTEXITCODE -ne 0) { throw 'AIE application packaging failed.' }
    foreach ($name in @('layer', 'lm')) {
        $manifest = Join-Path $package "$name/manifest.txt"
        if (-not (Select-String -LiteralPath $manifest -Pattern '^tile \d+ \d+ \d+$' -Quiet) -or
            -not (Select-String -LiteralPath $manifest -Pattern '^census objdump$' -Quiet)) {
            throw "The $name package is missing controller routes or the core lock census."
        }
    }
    & cl /nologo /std:c++20 /EHsc /Zc:__cplusplus /utf-8 /O2 "/I$launch\include" "/I$kit\FLM_DLL\include" "/Fe:$exe" $generator
    if ($LASTEXITCODE -ne 0) { throw 'Compiling the control-packet generator failed.' }
    & $exe --package $package --out $root --apps layer,lm --file qwen3_5_decode.switches
    if ($LASTEXITCODE -ne 0) { throw 'Generating decode control packets failed.' }
} finally {
    $env:PATH = $oldPath
    Pop-Location
}

$files = [ordered]@{}
foreach ($relative in @('layer/layer.xclbin', 'lm/lm_head_q4k.xclbin', 'qwen3_5_decode.switches')) {
    $files[$relative] = (Get-FileHash -LiteralPath (Join-Path $root $relative) -Algorithm SHA256).Hash.ToLowerInvariant()
}
$files | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $root 'decode-switches.json') -Encoding utf8NoBOM
Write-Output $root
