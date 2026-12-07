param(
    [string]$Output = (Join-Path $PSScriptRoot '..\.build\source-programs'),
    [string]$Source = (Join-Path $PSScriptRoot '..\.build\fastflowlm'),
    [string]$BuildRoot = (Join-Path $PSScriptRoot '..\.build\native-kernels'),
    [switch]$ReuseBuild,
    [switch]$ExperimentalQ4Head,
    [string]$DecodeSwitches
)

$ErrorActionPreference = 'Stop'
if ($DecodeSwitches -and $ExperimentalQ4Head) { throw 'The decode-switch bundle already provides a Q4 output head.' }
$units = [ordered]@{
    'attention' = 'attn'
    'convolution' = 'conv'
    'deltanet' = 'GateDeltaNet_prefill'
    'decoding' = 'layer'
    'lm-head' = 'lm_head'
    'matmul' = 'mm'
}
if ($ExperimentalQ4Head) { $units['lm-head-q4'] = 'lm_head_q4k' }

$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$revision = & git -C $sourcePath rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne '2a29fac1fafa02a3dc2ff659d0933663c9b60946') {
    throw 'The FastFlowLM source checkout must be at the pinned revision.'
}
$files = [ordered]@{}
foreach ($kernel in $units.Keys) {
    $stem = $units[$kernel]
    $directory = Join-Path $BuildRoot $stem
    if (-not $ReuseBuild) {
        & (Join-Path $PSScriptRoot 'build_text_kernel.ps1') -Kernel $kernel -Source $sourcePath -Output $directory
    }
    $file = (Resolve-Path -LiteralPath (Join-Path $directory "$stem.xclbin")).Path
    if ($kernel -eq 'deltanet') {
        . (Join-Path $PSScriptRoot 'deltanet_layout.ps1')
        $layout = Get-DeltaNetHostLayout $sourcePath
        $receiptPath = Join-Path $directory 'deltanet-layout.json'
        if (-not (Test-Path -LiteralPath $receiptPath -PathType Leaf)) {
            throw 'Rebuild DeltaNet to verify its RTP layout before packaging it.'
        }
        $receipt = Get-Content -LiteralPath $receiptPath -Raw | ConvertFrom-Json
        if ($receipt.revision -ne $revision -or $receipt.address -ne $layout.Address -or $receipt.lock -ne $layout.Lock -or
            $receipt.sha256 -ne (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash) {
            throw 'DeltaNet XCLBIN does not match its verified RTP layout.'
        }
    }
    $files["$stem.xclbin"] = $file
}

if ($DecodeSwitches) {
    $switchRoot = (Resolve-Path -LiteralPath $DecodeSwitches).Path
    $hashes = Get-Content -LiteralPath (Join-Path $switchRoot 'decode-switches.json') -Raw | ConvertFrom-Json -AsHashtable
    foreach ($relative in @('layer/layer.xclbin', 'lm/lm_head_q4k.xclbin', 'qwen3_5_decode.switches')) {
        $file = Join-Path $switchRoot $relative
        if ($hashes[$relative] -ne (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash) {
            throw "Decode-switch bundle hash mismatch for $relative."
        }
        $files[(Split-Path -Leaf $relative)] = $file
    }
}

$model = 'Qwen3.5-9B-NPU2'
$root = (New-Item -ItemType Directory -Path $Output -Force).FullName
$modelPrograms = Join-Path $root "xclbins\$model"
if (Test-Path -LiteralPath $modelPrograms) { throw "Program directory already exists: $modelPrograms" }
$target = (New-Item -ItemType Directory -Path $modelPrograms).FullName
$hashes = [ordered]@{}
foreach ($name in $files.Keys) {
    Copy-Item -LiteralPath $files[$name] -Destination (Join-Path $target $name)
    $hashes[$name] = (Get-FileHash -LiteralPath (Join-Path $target $name) -Algorithm SHA256).Hash.ToLowerInvariant()
}
[ordered]@{model=$model; revision=$revision; sha256=$hashes} | ConvertTo-Json -Depth 4 |
    Set-Content -LiteralPath (Join-Path $root 'source-kernels.json') -Encoding utf8NoBOM
Write-Output $root
