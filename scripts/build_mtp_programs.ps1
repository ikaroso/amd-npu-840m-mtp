param(
    [string]$Source = (Join-Path $PSScriptRoot '..\.build\fastflowlm'),
    [string]$BuildRoot = (Join-Path $PSScriptRoot '..\.build\native-mtp-kernels'),
    [string]$FastBuildRoot = (Join-Path $PSScriptRoot '..\.build\native-mtp-fast'),
    [string]$SwitchRoot = (Join-Path $PSScriptRoot '..\.build\mtp-fast-switches'),
    [string]$Output,
    [string]$PairedAttentionBuild,
    [switch]$ReuseBuild,
    [switch]$PairedVerifier,
    [switch]$FastMtp4
)

$ErrorActionPreference = 'Stop'
function Write-Utf8([string]$Path, [string]$Text) {
    [System.IO.File]::WriteAllText($Path, $Text, [System.Text.UTF8Encoding]::new($false))
}
if ($PairedVerifier -and $FastMtp4) {
    throw 'Cannot combine -PairedVerifier and -FastMtp4.'
}
if ($PairedAttentionBuild -and (-not $PairedVerifier -or -not $ReuseBuild -or -not $Output)) {
    throw 'Pairing an alternate attention build requires PairedVerifier, ReuseBuild and a separate Output directory.'
}
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$revision = & git -C $sourcePath rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne '2a29fac1fafa02a3dc2ff659d0933663c9b60946') {
    throw 'The FastFlowLM source checkout must be at the pinned revision.'
}
if (-not $Output) {
    $Output = Join-Path $PSScriptRoot $(if ($FastMtp4) { '..\.build\source-programs-mtp-fast' } elseif ($PairedVerifier) { '..\.build\source-programs-mtp-paired' } else { '..\.build\source-programs-mtp' })
}
$verifyRows = if ($FastMtp4) { 4 } elseif ($PairedVerifier) { 2 } else { 8 }
$units = [ordered]@{
    'mtp-attention' = 'attention_layer'
    'mtp-prefill-attention' = 'attention_prefill'
    'mtp-prefill-conv' = 'conv'
    'mtp-prefill-matmul' = 'dequant_mm'
    'mtp-prefill-deltanet' = 'GateDeltaNet_prefill'
    'mtp-deltanet' = 'deltanet_layer'
    'mtp-draft' = 'MTP_layer'
    'mtp-lm-head-one' = 'lm_head'
    'mtp-lm-head' = 'lm_head_8'
}
if ($PairedVerifier) {
    foreach ($original in @('mtp-attention', 'mtp-deltanet', 'mtp-lm-head')) { $units.Remove($original) }
    $units['mtp-attention-two'] = 'attention_layer_2'
    $units['mtp-deltanet-two'] = 'deltanet_layer_2'
    $units['mtp-lm-head-two'] = 'lm_head_2'
}
if ($FastMtp4) {
    foreach ($original in @('mtp-attention', 'mtp-deltanet', 'mtp-draft', 'mtp-lm-head-one', 'mtp-lm-head')) { $units.Remove($original) }
    $units['mtp-attention-four'] = 'attention_layer_4'
    $units['mtp-deltanet-four'] = 'deltanet_layer_4'
    $units['mtp-lm-head-q4-four'] = 'lm_head_q4k_4'
    $units['mtp-draft-fast'] = 'MTP_layer_fast'
}
$prefillLayouts = @{
    'mtp-prefill-attention' = @{Graph='attn'; Buffers=@{'L_begin_attn_core_'=61568; 'L_chunks_attn_core_'=11904; 'window_size_attn_core_'=61600}}
    'mtp-prefill-conv' = @{Graph='conv'; Buffers=@{'L_buffer_'=49664}}
    'mtp-prefill-matmul' = @{Graph='dequant_mm'; Buffers=@{'K_div_k_'=54784; 'rtp_act_'=54848}; OddRowShift=6912}
}

$files = [ordered]@{}
$hashes = [ordered]@{}
$fastKernels = @('mtp-attention-four', 'mtp-deltanet-four', 'mtp-lm-head-q4-four', 'mtp-draft-fast')
foreach ($kernel in $units.Keys) {
    $folder = if ($kernel -eq 'mtp-attention-two' -and $PairedAttentionBuild) {
        (Resolve-Path -LiteralPath $PairedAttentionBuild).Path
    } elseif ($kernel -in $fastKernels) {
        Join-Path $FastBuildRoot $kernel
    } else {
        Join-Path $BuildRoot $kernel
    }
    if (-not $ReuseBuild) {
        $genTxn = ($kernel -in $fastKernels)
        if ($genTxn) {
            & (Join-Path $PSScriptRoot 'build_text_kernel.ps1') -Kernel $kernel -Source $sourcePath -Output $folder -GenerateTransaction
        } else {
            & (Join-Path $PSScriptRoot 'build_text_kernel.ps1') -Kernel $kernel -Source $sourcePath -Output $folder
        }
    }
    $name = "$($units[$kernel]).xclbin"
    $file = (Resolve-Path -LiteralPath (Join-Path $folder $name)).Path
    $hash = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($kernel -in @('mtp-prefill-deltanet', 'mtp-attention', 'mtp-attention-two', 'mtp-attention-four', 'mtp-draft', 'mtp-draft-fast', 'mtp-lm-head-q4-four')) {
        $receiptName = if ($kernel -eq 'mtp-prefill-deltanet') { 'deltanet-layout.json' } elseif ($kernel -eq 'mtp-lm-head-q4-four') { 'lm-head-rtp-layout.json' } else { 'mtp-rtp-layout.json' }
        $receipt = Get-Content -LiteralPath (Join-Path $folder $receiptName) -Raw | ConvertFrom-Json
        if ($receipt.revision -ne $revision -or $receipt.sha256.ToLowerInvariant() -ne $hash) {
            throw "RTP layout receipt does not match $name."
        }
    }
    if ($prefillLayouts.ContainsKey($kernel)) {
        $contract = $prefillLayouts[$kernel]
        $mlir = Get-Content -LiteralPath (Join-Path $folder "$($contract.Graph).mlir.prj/input_with_addresses.mlir") -Raw
        foreach ($prefix in $contract.Buffers.Keys) {
            $tiles = [System.Collections.Generic.HashSet[string]]::new()
            $pattern = "aie.buffer\(%tile_([0-7])_([2-5])\)\s*\{address = (\d+) : i32[^\r\n]*?sym_name = `"$prefix"
            foreach ($match in [regex]::Matches($mlir, $pattern)) {
                $col = $match.Groups[1].Value
                $row = [int]$match.Groups[2].Value
                $want = $contract.Buffers[$prefix] + $contract.OddRowShift * ($row % 2)
                if ([int]$match.Groups[3].Value -ne $want -or -not $tiles.Add("$col,$row")) {
                    throw "RTP address mismatch for $prefix at ($col,$row) in $name."
                }
            }
            if ($tiles.Count -ne 32) { throw "Expected 32 $prefix buffers in $name." }
        }
    }
    $files[$name] = $file
    $hashes[$name] = $hash
}

if ($FastMtp4) {
    if (-not $ReuseBuild) {
        & (Join-Path $PSScriptRoot 'build_mtp_switches.ps1') -Source $sourcePath -KernelRoot $FastBuildRoot -Output $SwitchRoot -ReuseKernels
    }
    $swFile = (Resolve-Path -LiteralPath (Join-Path $SwitchRoot 'qwen3_5_mtp.switches')).Path
    $files['qwen3_5_mtp.switches'] = $swFile
    $hashes['qwen3_5_mtp.switches'] = (Get-FileHash -LiteralPath $swFile -Algorithm SHA256).Hash.ToLowerInvariant()
}

$model = 'Qwen3.5-9B-NPU2'
if (-not (Test-Path -LiteralPath $Output)) { New-Item -ItemType Directory -Path $Output -Force | Out-Null }
$root = (Resolve-Path -LiteralPath $Output).Path
$targetPath = Join-Path $root "xclbins/$model"
if (-not (Test-Path -LiteralPath $targetPath)) { New-Item -ItemType Directory -Path $targetPath -Force | Out-Null }
$target = (Resolve-Path -LiteralPath $targetPath).Path
foreach ($name in $files.Keys) {
    Copy-Item -LiteralPath $files[$name] -Destination $target -Force
    if ((Get-FileHash -LiteralPath (Join-Path $target $name) -Algorithm SHA256).Hash.ToLowerInvariant() -ne $hashes[$name]) {
        throw "Packaged hash mismatch for $name."
    }
}
$manifestJson = [ordered]@{model=$model; revision=$revision; verify_rows=$verifyRows; fast_mtp4=[bool]$FastMtp4; sha256=$hashes} | ConvertTo-Json -Depth 4
Write-Utf8 (Join-Path $root 'source-kernels.json') ($manifestJson + "`n")
Write-Output $root
