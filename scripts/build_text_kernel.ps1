param(
    [string]$Source = (Join-Path $PSScriptRoot '..\.build\fastflowlm'),
    [string]$Output,
    [ValidateSet('attention', 'convolution', 'lm-head', 'lm-head-q4', 'mtp-lm-head', 'mtp-lm-head-one', 'mtp-lm-head-two',
        'mtp-lm-head-q4-four', 'mtp-attention', 'mtp-attention-two', 'mtp-attention-four',
        'mtp-deltanet', 'mtp-deltanet-two', 'mtp-deltanet-four', 'mtp-draft', 'mtp-draft-fast',
        'mtp-prefill-attention', 'mtp-prefill-conv', 'mtp-prefill-deltanet', 'mtp-prefill-matmul',
        'matmul', 'decoding', 'deltanet')][string]$Kernel = 'attention',
    [switch]$GenerateTransaction,
    [switch]$MaskMtpAttentionTail
)

$ErrorActionPreference = 'Stop'
function Write-Utf8([string]$Path, [string]$Value) {
    $full = if ([System.IO.Path]::IsPathRooted($Path)) { $Path } else { Join-Path (Get-Location).Path $Path }
    [System.IO.File]::WriteAllText($full, $Value, [System.Text.UTF8Encoding]::new($false))
}
if ($MaskMtpAttentionTail -and $Kernel -ne 'mtp-attention-two') {
    throw 'MaskMtpAttentionTail is only available for the two-row MTP attention kernel.'
}
if (-not $env:MLIR_AIE_INSTALL_DIR -or -not $env:PEANO_INSTALL_DIR) {
    throw 'Activate the native Windows IRON toolchain first.'
}
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$revision = & git -C $sourcePath rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne '2a29fac1fafa02a3dc2ff659d0933663c9b60946') {
    throw 'The FastFlowLM source checkout must be at the pinned revision.'
}
if ($Kernel -in @('deltanet', 'mtp-prefill-deltanet')) {
    . (Join-Path $PSScriptRoot 'deltanet_layout.ps1')
    $deltaNetLayout = Get-DeltaNetHostLayout $sourcePath
}

$spec = @{
    'attention' = @{ Unit='gated_attention_prefill'; Design='attn'; Object='attn'; Model=''; Rtp=@{
        'L_begin_attn_core_' = 61568; 'L_chunks_attn_core_' = 11904; 'window_size_attn_core_' = 61600
    } }
    'convolution' = @{ Unit='conv1d_prefill'; Design='conv'; Object='conv'; Model=''; Rtp=@{
        'L_buffer_' = 49664
    } }
    'lm-head' = @{ Unit='lm_head_npu_bin'; Design='lm_head'; Object='qmm'; Model='QWEN3_5_9B' }
    'lm-head-q4' = @{ Unit='lm_head_npu_bin'; Design='lm_head'; Object='qmm'; Model='QWEN3_5_9B_Q4K'; Output='lm_head_q4k' }
    'mtp-lm-head' = @{ Unit='..\Qwen3_8\lm_head_8'; Design='lm_head'; Object='qmm'; Model='QWEN3_5_9B'; Output='lm_head_8' }
    'mtp-lm-head-one' = @{ Unit='..\Qwen3_8\lm_head_npu_bin'; Design='lm_head'; Object='qmm'; Model='QWEN3_5_9B' }
    'mtp-lm-head-two' = @{ Unit='..\Qwen3_8\lm_head_8'; Design='lm_head'; Object='qmm'; Model='QWEN3_5_9B'; Output='lm_head_2';
        TileFlags=@('-DL_TOKENS=2') }
    'mtp-lm-head-q4-four' = @{ Unit='..\Qwen3_8\lm_head_8'; Design='lm_head'; Object='qmm'; Model='QWEN3_5_9B'; Output='lm_head_q4k_4';
        TileFlags=@('-DL_TOKENS=4'); Rtp=@{ 'RTP_ROUNDS_' = 61440 } }
    'mtp-attention' = @{ Unit='..\Qwen3_8\gated_attention_verify'; Design='layer'; KernelDir='kernels'; Model='QWEN3_5_9B'; Output='attention_layer'; LegacyCore=$true; MtpLayer=$true; TileFlags=@('-DL_TOKENS=8') }
    'mtp-attention-two' = @{ Unit='..\Qwen3_8\gated_attention_verify'; Design='layer'; KernelDir='kernels'; Model='QWEN3_5_9B'; Output='attention_layer_2';
        LegacyCore=$true; MtpLayer=$true; VerifyRows=2; TileFlags=@('-DL_TOKENS=2', '-DQ4K_MAC_LEGACY') }
    'mtp-attention-four' = @{ Unit='..\Qwen3_8\gated_attention_verify'; Design='layer'; KernelDir='kernels'; Model='QWEN3_5_9B'; Output='attention_layer_4';
        LegacyCore=$true; MtpLayer=$true; VerifyRows=4; FastQ4=$true; SharedKv=$true; TileFlags=@('-DL_TOKENS=4') }
    'mtp-deltanet' = @{ Unit='..\Qwen3_8\gate_delta_net_verify'; Design='deltanet_layer'; KernelDir='kernels'; Model='QWEN3_5_9B'; LegacyCore=$true; MtpLayer=$true; TileFlags=@('-DL_TOKENS=8') }
    'mtp-deltanet-two' = @{ Unit='..\Qwen3_8\gate_delta_net_verify'; Design='deltanet_layer'; KernelDir='kernels'; Model='QWEN3_5_9B'; Output='deltanet_layer_2';
        LegacyCore=$true; MtpLayer=$true; VerifyRows=2; TileFlags=@('-DL_TOKENS=2', '-DQ4K_MAC_LEGACY') }
    'mtp-deltanet-four' = @{ Unit='..\Qwen3_8\gate_delta_net_verify'; Design='deltanet_layer'; KernelDir='kernels'; Model='QWEN3_5_9B'; Output='deltanet_layer_4';
        LegacyCore=$true; MtpLayer=$true; VerifyRows=4; FastQ4=$true; ExactDelta=$true; TileFlags=@('-DL_TOKENS=4') }
    'mtp-draft' = @{ Unit='..\Qwen3_8\MTP_decoding'; Design='MTP_layer'; KernelDir='kernels'; Model='QWEN3_5_9B'; LegacyCore=$true; MtpLayer=$true }
    'mtp-draft-fast' = @{ Unit='..\Qwen3_8\MTP_decoding'; Design='MTP_layer'; KernelDir='kernels'; Model='QWEN3_5_9B'; Output='MTP_layer_fast';
        LegacyCore=$true; MtpLayer=$true; FastDraft=$true }
    'mtp-prefill-attention' = @{ Unit='..\Qwen3_8\gated_attention_prefill'; Design='attn'; Object='attn'; Output='attention_prefill'; Rtp=@{
        'L_begin_attn_core_' = 61568; 'L_chunks_attn_core_' = 11904; 'window_size_attn_core_' = 61600
    } }
    'mtp-prefill-conv' = @{ Unit='..\Qwen3_8\conv1d_prefill'; Design='conv'; Object='conv'; Rtp=@{ 'L_buffer_' = 49664 } }
    'mtp-prefill-deltanet' = @{ Unit='..\Qwen3_8\gate_delta_net_prefill'; Design='GateDeltaNet_prefill'; LegacyCore=$true;
        Arguments=@('npu2','0','1120','128','128','128','4','8','128','16','32','2','1'); TileFlags=@('-DBIT_WIDTH=8') }
    'mtp-prefill-matmul' = @{ Unit='..\Qwen3_8\dequant_mm'; Design='dequant_mm'; Object=@('dequant_mm_e', 'dequant_mm_o'); Rtp=@{
        'K_div_k_' = 54784; 'rtp_act_' = 54848
    } }
    'matmul' = @{ Unit='..\dequant_mm_512x512x512'; Design='dequant_mm'; Object=@('dequant_mm_e', 'dequant_mm_o'); Model=''; Output='mm'; Rtp=@{
        'K_div_k_' = 54784; 'rtp_act_' = 54848
    } }
    'decoding' = @{ Unit='qwen3_5_decoding'; Design='layer'; KernelDir='kernels'; Model='QWEN3_5_9B'; LegacyCore=$true; Rtp=@{
        'RTP_L_attn_qk_core_' = 53248; 'RTP_L_attn_kv_core_' = 53536
    } }
    'deltanet' = @{ Unit='gate_delta_net_prefill\hostDeltaNetPrefill'; Design='GateDeltaNet_prefill'; LegacyCore=$true;
        Arguments=@('npu2','0','2048','128','128','128','4','8','128','16','32','2','1');
        TileFlags=@('-DGDN_CHUNK_MODE=0','-DBIT_WIDTH=8') }
}[$Kernel]
$unit = Join-Path $sourcePath "flm-dev-kit\FLM_Xclbin\Qwen3_5\$($spec.Unit)"
if ($Kernel -in @('mtp-attention', 'mtp-attention-two', 'mtp-attention-four', 'mtp-draft', 'mtp-draft-fast')) {
    $sequence = if ($Kernel -in @('mtp-draft', 'mtp-draft-fast')) { 'speculate/npu/mtp_sequence.hpp' } else { 'verify/npu/attn_sequence.hpp' }
    $hostLayout = Get-Content -LiteralPath (Join-Path $sourcePath "flm-dev-kit/FLM_DLL/detail/qwen3_8mtp_npu/$sequence") -Raw
    $spec.Rtp = @{}
    foreach ($kind in @('qk', 'kv')) {
        $address = [regex]::Match($hostLayout, "\b$kind\s*=\s*(\d+)\s*;")
        if (-not $address.Success) { throw "Missing $kind RTP address in $sequence." }
        $spec.Rtp["RTP_L_attn_${kind}_core_"] = [int]$address.Groups[1].Value
    }
}
$design = $spec.Design
$kernelDir = Join-Path $unit $(if ($spec.KernelDir) { $spec.KernelDir } else { 'kernel' })
$tileFiles = @{}
foreach ($tile in (Get-ChildItem -LiteralPath $kernelDir -Recurse -Filter '*.cc' -File)) {
    if ($tileFiles.ContainsKey($tile.BaseName)) { throw "Duplicate AIE object $($tile.BaseName)" }
    $tileFiles[$tile.BaseName] = $tile.FullName
}
$objects = if ($spec.Object) { @($spec.Object) } else { @($tileFiles.Keys | Sort-Object) }
$objects = @($objects)
$outputName = if ($spec.Output) { $spec.Output } else { $design }
$modelOptions = @($spec.Arguments | Where-Object { $_ })
$tileFlags = @($spec.TileFlags | Where-Object { $_ })
if ($spec.Model) {
    $modelOptions = @($spec.Model)
    $tileFlags += "-DMODEL_TYPE=$($spec.Model)"
}
if (-not $Output) {
    $Output = Join-Path $PSScriptRoot "..\.build\native-kernels\$outputName"
}
$include = Join-Path $env:MLIR_AIE_INSTALL_DIR 'include'
$peano = Join-Path $env:PEANO_INSTALL_DIR 'bin\clang++.exe'
$packer = Join-Path $env:XRT_ROOT 'xclbinutil.exe'
$outDir = (New-Item -ItemType Directory -Path $Output -Force).FullName
$pythonDir = (New-Item -ItemType Directory -Path (Join-Path $outDir 'iron') -Force).FullName
$pythonSource = Join-Path $unit 'iron'

if ($spec.MtpLayer) {
    # Clean previously staged directories so Copy-Item -Recurse never nests kernels/kernels
    # and aiecc never reuses stale objects or ELF artifacts from an earlier run.
    foreach ($stale in @('models', 'kernels', "$design.mlir.prj")) {
        $stalePath = Join-Path $outDir $stale
        if (Test-Path -LiteralPath $stalePath) {
            Remove-Item -LiteralPath $stalePath -Recurse -Force
        }
    }
    # Stage the headers next to the kernels, which include ../models/all_models.h.
    Copy-Item -LiteralPath (Join-Path $unit 'models') -Destination $outDir -Recurse -Force
    Copy-Item -LiteralPath $kernelDir -Destination $outDir -Recurse -Force
    $kernelDir = Join-Path $outDir 'kernels'
    $modelHeader = Join-Path $outDir 'models\qwen3.8-27b.h'
    $header = Get-Content -LiteralPath $modelHeader -Raw
    $header = $header -replace '(MODEL_DIM\s*=\s*)5120;', '${1}4096;'
    $header = $header -replace '(INTERMEDIATE_SIZE\s*=\s*)17408;', '${1}12288;'
    $header = $header -replace '(NUM_ATTN_HEADS\s*=\s*)24;', '${1}16;'
    $header = $header -replace '(L_V_HEADS\s*=\s*)48;', '${1}32;'
    Write-Utf8 $modelHeader ($header)
    foreach ($file in (Get-ChildItem -LiteralPath $kernelDir,(Join-Path $outDir 'models') -File -Recurse)) {
        $source = Get-Content -LiteralPath $file.FullName -Raw
        if ($source.Contains('QWEN3_8_27B')) {
            Write-Utf8 $file.FullName (($source.Replace('QWEN3_8_27B', 'QWEN3_5_9B')))
        }
        if ($file.Extension -eq '.cc') { $tileFiles[$file.BaseName] = $file.FullName }
    }
    if ($spec.VerifyRows -eq 2) {
        # IRON already emits one argument per row. Match that ABI in the tile
        # functions and use the row-major Q4 MAC path, which supports two rows.
        $kernels = @{
            'rms_residual' = @{
                Parameters='(?:,\r?\n    bf16 \*restrict h[2-7]){6}'
                Assertion='(?m)^static_assert\(L_TOKENS == 8,[\s\S]*?"\);\s*$'
                Buffers='{h0, h1, h2, h3, h4, h5, h6, h7}'
                Pair='{h0, h1}'
            }
        }
        if ($Kernel -eq 'mtp-attention-two') {
            $kernels['attn_qk'] = @{
                Parameters='(?:    bf16 \*__restrict q_[2-7],\r?\n){6}'
                Assertion='static_assert\(L_TOKENS == 8, [^\r\n]+;'
                Buffers='q_bufs[8] = {q_0, q_1, q_2, q_3, q_4, q_5, q_6, q_7}'
                Pair='q_bufs[L_TOKENS] = {q_0, q_1}'
            }
        }
        foreach ($name in $kernels.Keys) {
            $path = $tileFiles[$name]
            $contract = $kernels[$name]
            $source = Get-Content -LiteralPath $path -Raw
            if ([regex]::Matches($source, $contract.Parameters).Count -ne 1 -or
                [regex]::Matches($source, $contract.Assertion).Count -ne 1 -or -not $source.Contains($contract.Buffers)) {
                throw "The upstream token buffer ABI changed for $name."
            }
            $source = ($source -replace $contract.Parameters, '') -replace $contract.Assertion, 'static_assert(L_TOKENS == 2);'
            Write-Utf8 $path (($source.Replace($contract.Buffers, $contract.Pair)))
        }
    }
    if ($spec.VerifyRows -eq 4) {
        $path = $tileFiles['rms_residual']
        $source = Get-Content -LiteralPath $path -Raw
        $params = '(?:,\r?\n    bf16 \*restrict h[4-7]){4}'
        $assertion = '(?m)^static_assert\(L_TOKENS == 8,[\s\S]*?"\);\s*$'
        $buffers = '{h0, h1, h2, h3, h4, h5, h6, h7}'
        if ([regex]::Matches($source, $params).Count -ne 1 -or
            [regex]::Matches($source, $assertion).Count -ne 1 -or -not $source.Contains($buffers)) {
            throw 'The upstream rms_residual token buffer ABI changed.'
        }
        $source = ($source -replace $params, '') -replace $assertion, 'static_assert(L_TOKENS == 4);'
        Write-Utf8 $path (($source.Replace($buffers, '{h0, h1, h2, h3}')))
    }
    if ($spec.FastDraft) {
        # Upgrade MTP_decoding from slow aie::to_float nibble unpack to qwen3_5_decoding's _q4_biased_bf16.
        # Trim the trailing Q4_1 helpers since MTP_decoding's model_spec.h only declares q4k_block_t.
        $fastQ4Core = Join-Path $sourcePath 'flm-dev-kit\FLM_Xclbin\Qwen3_5\qwen3_5_decoding\kernels\q4_core.h'
        $q4Text = Get-Content -LiteralPath $fastQ4Core -Raw
        $q41Pos = $q4Text.IndexOf('void _Q41_x_bf16(')
        if ($q41Pos -lt 0) { throw 'Upstream qwen3_5_decoding q4_core.h layout changed.' }
        $q4Text = $q4Text.Substring(0, $q41Pos) + "`n#endif // __Q4_CORE_H__`n"
        Write-Utf8 (Join-Path $kernelDir 'q4_core.h') $q4Text
        $projPath = $tileFiles['proj_main']
        $projSrc = Get-Content -LiteralPath $projPath -Raw
        $projSrc = $projSrc.Replace(
            "q4k_accum_t c_accum_m;`r`n            _Q4K_zero(c_accum_s, c_accum_m);",
            "q4k_accum_t c_accum_m;`r`n            q4k_accum_t c_accum_b;`r`n            _Q4K_zero(c_accum_s, c_accum_m, c_accum_b);")
        $projSrc = $projSrc.Replace(
            "q4k_accum_t c_accum_m;`n            _Q4K_zero(c_accum_s, c_accum_m);",
            "q4k_accum_t c_accum_m;`n            q4k_accum_t c_accum_b;`n            _Q4K_zero(c_accum_s, c_accum_m, c_accum_b);")
        $projSrc = $projSrc.Replace(
            '_Q4K_x_bf16(c_accum_s, c_accum_m, x_using, w_using, b_col_reduce_add_ptr);',
            '_Q4K_x_bf16(c_accum_s, c_accum_m, c_accum_b, x_using, w_using, b_col_reduce_add_ptr);')
        $projSrc = $projSrc.Replace(
            '_Q4K_finalize(y_acc, c_accum_s, c_accum_m);',
            '_Q4K_finalize(y_acc, c_accum_s, c_accum_m, c_accum_b);')
        if (-not $projSrc.Contains('c_accum_b')) { throw 'Failed to patch MTP proj_main.cc for _q4_biased_bf16.' }
        Write-Utf8 $projPath ($projSrc)
    }
    if ($spec.FastQ4) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'aie/q4_core_fast_4.h') -Destination $kernelDir -Force
        $projPath = $tileFiles['proj_main']
        $projSrc = Get-Content -LiteralPath $projPath -Raw
        if (-not $projSrc.Contains('#include "q4_core.h"')) { throw 'proj_main.cc is missing q4_core.h include.' }
        $projSrc = $projSrc.Replace('#include "q4_core.h"', "#include `"q4_core.h`"`n#include `"q4_core_fast_4.h`"")
        $projSrc = $projSrc.Replace(
            'alignas(aie::vector_decl_align) static float c_accum_m[L_TOKENS * QXNX_ROW_BLOCK_SIZE];',
            "alignas(aie::vector_decl_align) static float c_accum_m[L_TOKENS * QXNX_ROW_BLOCK_SIZE];`nalignas(aie::vector_decl_align) static float c_accum_b[L_TOKENS * QXNX_ROW_BLOCK_SIZE];")
        $projSrc = $projSrc.Replace(
            'alignas(aie::vector_decl_align) static bf16 q_scratch[GGML_GROUP_SIZE * QXNX_ROW_BLOCK_SIZE];',
            '// q_scratch eliminated by _Q4K_x_bf16_L_fast')
        $projSrc = $projSrc.Replace(
            '_Q4K_zero_L<L>(c_accum_s, c_accum_m);',
            '_Q4K_zero_L_fast<L>(c_accum_s, c_accum_m, c_accum_b);')
        $projSrc = [regex]::Replace($projSrc,
            '_Q4K_x_bf16_L<L>\(c_accum_s,\s*c_accum_m,\s*acc_s_group,\s*x_using,\s*w_using,\s*b_col_reduce_add_ptr,\s*q_scratch\);',
            '_Q4K_x_bf16_L_fast<L>(c_accum_s, c_accum_m, c_accum_b, acc_s_group, x_using, w_using, b_col_reduce_add_ptr);')
        $projSrc = $projSrc.Replace(
            '_Q4K_finalize_L<L>(y_acc, c_accum_s, c_accum_m);',
            '_Q4K_finalize_L_fast<L>(y_acc, c_accum_s, c_accum_m, c_accum_b);')
        if (-not $projSrc.Contains('_Q4K_x_bf16_L_fast')) { throw 'Failed to patch proj_main.cc for _Q4K_x_bf16_L_fast.' }
        Write-Utf8 $projPath ($projSrc)
    }
    if ($spec.ExactDelta) {
        # Replace gate_delta_net_decode_128_128_128_32.cc with 3-limb conv_even FP32
        # recurrence + per-token S_out ping-pong writeback on MM2S ch1 for bit-exact NPU state.
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'aie/gate_delta_net_decode_sout4.cc') -Destination $tileFiles['gate_delta_net_decode_128_128_128_32'] -Force
    }
    if ($spec.SharedKv) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'aie/mtp_attention_causal_tail.hpp') -Destination $kernelDir -Force
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'aie/attn_qk_shared4.cc') -Destination $tileFiles['attn_qk'] -Force
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'aie/attn_kv_shared4.cc') -Destination $tileFiles['attn_kv'] -Force
        # Fix 2-credit race on gated_attn_out_buffer: upstream gate.cc gave both gate cores
        # 1 credit each from a single init=2 lock. With 1x shared KV replay, attn_kv emits all
        # 4 tokens back-to-back, so a faster attention column can acquire BOTH credits (tokens
        # 0 and 1) before the slower column finishes token 0, firing MM2S with stale half-0 SRAM!
        # Replace with a strict 3-lock chain (prod=4 init=1 -> helper -> mid=6 -> emitter -> cons=5 -> MM2S).
        $gatePath = $tileFiles['gate']
        $gateSrc = Get-Content -LiteralPath $gatePath -Raw
        $gateSrc = $gateSrc.Replace(
            'constexpr int gated_attn_out_cons_lock = 5;',
            "constexpr int gated_attn_out_cons_lock = 5;`nconstexpr int gated_attn_out_mid_lock = 6;")
        $gateSrc = $gateSrc.Replace(
            '        _lock_acquire(gated_attn_out_prod_lock, repeats);',
            '        _lock_acquire(gated_attn_out_mid_lock, repeats);')
        $gateSrc = $gateSrc.Replace(
            '        _up_lock_release(gated_attn_out_cons_lock, repeats);',
            '        _up_lock_release(gated_attn_out_mid_lock, repeats);')
        if (-not $gateSrc.Contains('gated_attn_out_mid_lock = 6') -or -not $gateSrc.Contains('        _lock_acquire(gated_attn_out_mid_lock, repeats);') -or -not $gateSrc.Contains('        _up_lock_acquire(gated_attn_out_prod_lock, repeats);') -or -not $gateSrc.Contains('        _up_lock_release(gated_attn_out_mid_lock, repeats);')) {
            throw 'Failed to patch gate.cc for 3-lock barrier.'
        }
        Write-Utf8 $gatePath $gateSrc
    }
    if ($MaskMtpAttentionTail) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'aie/mtp_attention_causal_tail.hpp') -Destination $kernelDir
        foreach ($name in @('attn_qk', 'attn_kv')) {
            $path = $tileFiles[$name]
            $source = Get-Content -LiteralPath $path -Raw
            $includeLine = '#include "aie_array_layout.h"'
            if (-not $source.Contains($includeLine)) { throw "$name is missing the attention layout include." }
            $source = $source.Replace($includeLine, "$includeLine`n#include `"mtp_attention_causal_tail.hpp`"")
            if ($name -eq 'attn_qk') {
                $anchor = 'aie::mask<16> mask = aie::le(idx, valid);'
                $replacement = @'
if (valid < 16) zero_attention_tail<16>(k, DH, valid);
        aie::mask<16> mask = aie::le(idx, valid);
'@
                if (-not $source.Contains($anchor)) { throw 'The QK causal mask changed.' }
                $source = $source.Replace($anchor, $replacement)
            } else {
                $anchor = 'const int n_chunks = (L[0] + 15) >> 4;'
                $replacement = @'
AIE_PERSIST_ZERO static int token = 0;
    const int l_max = L[0];
    const int keys = l_max - (L_TOKENS - 1) + token;
    token = (token + 1 == L_TOKENS) ? 0 : token + 1;
    const int n_chunks = (l_max + 15) >> 4;
'@
                if (-not $source.Contains($anchor)) { throw 'The KV chunk counter changed.' }
                $source = $source.Replace($anchor, $replacement)
                $call = 'attn_fv<DH / 8, GQA_R, GQA_S, GQA_T>(s, v, y, c);'
                $pattern = '(?m)^        calculate_l\(s, c, l\);\r?\n        ' + [regex]::Escape($call)
                if ([regex]::Matches($source, $pattern).Count -ne 1) { throw 'The KV attention call changed.' }
                $source = $source -replace $pattern, @'
        const int visible = keys - 16 * j;
        if (visible > 0) {
            if (visible < 8) zero_attention_tail<8>(v, DH, visible);
            if (visible < 16) zero_attention_tail<8>(v + 8 * DH, DH, visible > 8 ? visible - 8 : 0);
            calculate_l(s, c, l);
            attn_fv<DH / 8, GQA_R, GQA_S, GQA_T>(s, v, y, c);
        }
'@
            }
            Write-Utf8 $path ($source)
        }
    }
}

# These designs do not use their legacy trace imports. Stage only the
# Python DSL with the current SCF import so the pinned checkout stays pristine.
foreach ($file in (Get-ChildItem -LiteralPath $pythonSource -Recurse -Filter '*.py' -File)) {
    $text = Get-Content -LiteralPath $file.FullName -Raw
    $text = $text -replace 'aie\.helpers\.dialects\.ext\.scf', 'aie.helpers.dialects.scf'
    $text = $text -replace 'aie\.extras\.dialects\.ext\.', 'aie.extras.dialects.'
    $text = $text -replace '(?m)^from aie\.utils\.(trace|trace_events_enum) import .*\r?\n', ''
    if ($spec.LegacyCore) {
        $text = "from legacy_aie import legacy_core as onwx_core`n" +
            $text.Replace('aie.core(', 'onwx_core(').Replace('@core(', '@onwx_core(')
    } else {
        $text = $text -replace '\blink_with\s*=\s*"[^"]+\.o",\s*', ''
        $link = if ($objects.Count -eq 1) { '"' + $objects[0] + '.o"' } else { 'name + ".o"' }
        $text = $text.Replace('aie.external_func(name, inputs)', "aie.external_func(name, inputs, link_with=$link)")
    }
    $text = $text -replace 'channel_index\s*=', 'channel ='
    if ($text -match '\bdma_bd\(') {
        $text = "from legacy_aie import dma_bd as onwx_dma_bd`n" + ($text -replace '(?:\baie\.)?\bdma_bd\(', 'onwx_dma_bd(')
    }
    if ($text.Contains('aie.packetflow(')) {
        $text = "from legacy_aie import packetflow as onwx_packetflow`n" + $text.Replace('aie.packetflow(', 'onwx_packetflow(')
    }
    if ($spec.Rtp -and $Kernel -ne 'mtp-lm-head-q4-four' -and $file.Name -eq 'utils.py') {
        # The engine writes the RTP words at fixed per-tile addresses. Modern
        # aiecc can otherwise re-order them because its memory allocator changed.
        $rtpMap = $spec.Rtp | ConvertTo-Json -Compress
        $line = 'aie.buffer(tile.tile, dtype, name = name, use_write_rtp = use_write_rtp)'
        if ($Kernel -eq 'decoding' -or $spec.MtpLayer) {
            $line = 'use_address: int = None):'
            $replacement = $line + "`n        use_address = next((a for p, a in ONWX_RTP.items() if name.startswith(p)), use_address)"
        } else {
            $bankOffset = if ($Kernel -in @('matmul', 'mtp-prefill-matmul')) { ' + 6912 * (tile.row % 2)' } else { '' }
            $replacement = $line.TrimEnd(')') + ", address=next((a$bankOffset for p, a in ONWX_RTP.items() if name.startswith(p)), None))"
        }
        if (-not $text.Contains($line)) { throw 'The upstream RTP buffer declaration changed.' }
        $text = "ONWX_RTP = $rtpMap`n" + $text.Replace($line, $replacement)
    }
    if ($Kernel -eq 'lm-head-q4' -and $file.Name -eq 'lm_head_aie.py') {
        $text = $text.Replace('ModelArch.QWEN3_5_4B_Q4K: 2560', 'ModelArch.QWEN3_5_9B_Q4K: 4096')
        $text = $text.Replace('QWEN3_5_4B_Q4K', 'QWEN3_5_9B_Q4K')
    }
    if ($Kernel -in @('mtp-lm-head', 'mtp-lm-head-one', 'mtp-lm-head-two', 'mtp-lm-head-q4-four') -and $file.Name -eq 'lm_head_aie.py') {
        if (-not $text.Contains('ModelArch.QWEN3_8_27B: 5120')) { throw 'The MTP IRON model table changed.' }
        $text = $text.Replace('ModelArch.QWEN3_8_27B: 5120', 'ModelArch.QWEN3_5_9B: 4096')
        $text = $text.Replace('QWEN3_8_27B', 'QWEN3_5_9B')
        if ($Kernel -eq 'mtp-lm-head-two') {
            if (-not $text.Contains('L_TOKENS = 8')) { throw 'The MTP IRON token width changed.' }
            $text = $text.Replace('L_TOKENS = 8', 'L_TOKENS = 2')
        }
        if ($Kernel -eq 'mtp-lm-head-q4-four') {
            if (-not $text.Contains('L_TOKENS = 8')) { throw 'The MTP IRON token width changed.' }
            $text = $text.Replace('L_TOKENS = 8', 'L_TOKENS = 4')
            $text = $text.Replace(
                'W_BLOCK_SIZE = int(Q4NX_COL_BLOCK_SIZE * Q4NX_ROW_BLOCK_SIZE * 8.5 // 8 // 2)',
                'W_BLOCK_SIZE = 2368')
            $text = $text.Replace(
                "mctx.func(`"qmm`", [mctx.y_ty, mctx.y_ty, mctx.w_ty, mctx.w_ty, mctx.x_ty, mctx.x_ty])",
                "mctx.data_ty('rtp_ty', (1,), np.dtype[np.int32])`n            mctx.func(`"qmm`", [mctx.y_ty, mctx.y_ty, mctx.w_ty, mctx.w_ty, mctx.x_ty, mctx.x_ty, mctx.rtp_ty])")
        }
    }
    if ($Kernel -eq 'mtp-lm-head-q4-four' -and $file.Name -eq 'q4k_mm.py') {
        if (-not $text.Contains('UNITS_PER_SLOT_A = 2')) { throw 'The lm_head_8 UNITS_PER_SLOT_A constant changed.' }
        $text = $text.Replace('UNITS_PER_SLOT_A = 2', 'UNITS_PER_SLOT_A = 4')
        $text = $text.Replace(
            'y_buffer_1 = aie.buffer(tile = ct, datatype = y_ty, name = f"y_1_{ct_row}_{ct_col}")',
            "y_buffer_1 = aie.buffer(tile = ct, datatype = y_ty, name = f`"y_1_{ct_row}_{ct_col}`")`n    rtp_rounds = aie.buffer(tile = ct, datatype = mctx.rtp_ty, name = f`"RTP_ROUNDS_{ct_row}_{ct_col}`", address = 61440)")
        $text = $text.Replace(
            'qmm(y_buffer_0, y_buffer_1, w_buffer_0, w_buffer_1, x_buffer_0, x_buffer_1)',
            'qmm(y_buffer_0, y_buffer_1, w_buffer_0, w_buffer_1, x_buffer_0, x_buffer_1, rtp_rounds)')
        $text = $text.Replace(
            'x_prod_lock = aie.lock(mt, lock_id = 11, init = 1)',
            'x_prod_lock = aie.lock(mt, lock_id = 11, init = 2)')
        $text = $text.Replace(
            "xa_ring = [(x_buffer, 0, None, x_prod_lock, x_cons_lock)]`r`n    for i in range(SLOTS_PER_ROUND_A):`r`n        xa_ring.append((w_a[i % W_SLOTS_A], 0, None, (wa_prod_lock, U), (wa_cons_lock_0, U)))",
            "xa_ring = [(x_buffer, 0, None, (x_prod_lock, 2), (x_cons_lock, 2))]`n    for _r in range(2):`n        for i in range(SLOTS_PER_ROUND_A):`n            xa_ring.append((w_a[i % W_SLOTS_A], 0, None, (wa_prod_lock, U), (wa_cons_lock_0, U)))")
        $text = $text.Replace(
            "xa_ring = [(x_buffer, 0, None, x_prod_lock, x_cons_lock)]`n    for i in range(SLOTS_PER_ROUND_A):`n        xa_ring.append((w_a[i % W_SLOTS_A], 0, None, (wa_prod_lock, U), (wa_cons_lock_0, U)))",
            "xa_ring = [(x_buffer, 0, None, (x_prod_lock, 2), (x_cons_lock, 2))]`n    for _r in range(2):`n        for i in range(SLOTS_PER_ROUND_A):`n            xa_ring.append((w_a[i % W_SLOTS_A], 0, None, (wa_prod_lock, U), (wa_cons_lock_0, U)))")
    }
    if ($spec.ExactDelta -and $file.Name -eq 'Gated_Delta.py') {
        $text = $text.Replace(
            'self.CT_S_IN_prod_lock = aie.lock(self.ct, lock_id=0, init=2)',
            'self.CT_S_IN_prod_lock = aie.lock(self.ct, lock_id=0, init=1)')
        $text = $text.Replace(
            'self.CT_S_O_out_prod_lock = aie.lock(self.ct, lock_id=8, init=1)',
            "self.CT_S_O_out_prod_lock = aie.lock(self.ct, lock_id=8, init=1)`n        self.CT_S_OUT_prod_lock = aie.lock(self.ct, lock_id=9, init=2)`n        self.CT_S_OUT_con_lock = aie.lock(self.ct, lock_id=10, init=0)")
        $text = [regex]::Replace($text,
            'self\.CT_S_chunk_in_buffer = \[aie\.buffer\(self\.ct, self\.CT_S_ty\),\r?\n\s+aie\.buffer\(self\.ct, self\.CT_S_ty\)\]\r?\n\s+self\.CT_s_chunk_out_buffer = aie\.buffer\(self\.ct, self\.CT_S_ty\)',
            "self.CT_S_chunk_in_buffer = [aie.buffer(self.ct, self.CT_S_ty)]`n        self.CT_s_chunk_out_buffer = [aie.buffer(self.ct, self.CT_S_ty), aie.buffer(self.ct, self.CT_S_ty)]")
        $text = [regex]::Replace($text,
            'self\.CT_S_chunk_in_buffer\[0\],\r?\n\s+self\.CT_S_chunk_in_buffer\[1\],\r?\n\s+self\.CT_s_chunk_out_buffer,',
            "self.CT_S_chunk_in_buffer[0],`n                    self.CT_s_chunk_out_buffer[0],`n                    self.CT_s_chunk_out_buffer[1],")
        $text = [regex]::Replace($text,
            's0 = aie\.dma_start\(aie\.DMAChannelDir\.S2MM, 0, dest = block\[1\], chain = block\[3\]\)\r?\n\s+with block\[1\]:\r?\n\s+lock_acquire\(self\.CT_S_IN_prod_lock, 1\)\r?\n\s+onwx_dma_bd\(self\.CT_S_chunk_in_buffer\[0\]\)\r?\n\s+lock_release\(self\.CT_S_IN_con_lock, 1\)\r?\n\s+aie\.next_bd\(block\[2\]\)\r?\n\s+with block\[2\]:\r?\n\s+lock_acquire\(self\.CT_S_IN_prod_lock, 1\)\r?\n\s+onwx_dma_bd\(self\.CT_S_chunk_in_buffer\[1\]\)\r?\n\s+lock_release\(self\.CT_S_IN_con_lock, 1\)\r?\n\s+aie\.next_bd\(block\[1\]\)',
            "s0 = aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest = block[1], chain = block[3])`n            with block[1]:`n                lock_acquire(self.CT_S_IN_prod_lock, 1)`n                onwx_dma_bd(self.CT_S_chunk_in_buffer[0])`n                lock_release(self.CT_S_IN_con_lock, 1)`n                aie.next_bd(block[2])`n            with block[2]:`n                lock_acquire(self.CT_S_IN_prod_lock, 1)`n                onwx_dma_bd(self.CT_S_chunk_in_buffer[0])`n                lock_release(self.CT_S_IN_con_lock, 1)`n                aie.next_bd(block[1])")
        $text = [regex]::Replace($text,
            'with block\[12\]:\r?\n\s+aie\.EndOp\(\)',
            "with block[12]:`n                s3 = aie.dma_start(aie.DMAChannelDir.MM2S, 1, dest=block[13], chain=block[15])`n            with block[13]:`n                lock_acquire(self.CT_S_OUT_con_lock, 1)`n                onwx_dma_bd(self.CT_s_chunk_out_buffer[0])`n                lock_release(self.CT_S_OUT_prod_lock, 1)`n                aie.next_bd(block[14])`n            with block[14]:`n                lock_acquire(self.CT_S_OUT_con_lock, 1)`n                onwx_dma_bd(self.CT_s_chunk_out_buffer[1])`n                lock_release(self.CT_S_OUT_prod_lock, 1)`n                aie.next_bd(block[13])`n            with block[15]:`n                aie.EndOp()")
        $text = $text.Replace(
            'def route(self, qkv_in_port: dma_port):',
            'def route(self, qkv_in_port: dma_port, s_out_ports = None):')
        $text = $text.Replace(
            'connect_port(ct.MM2S[0], self.mt.S2MM[i + 1])',
            "connect_port(ct.MM2S[0], self.mt.S2MM[i + 1])`n            if s_out_ports is not None:`n                connect_port(ct.MM2S[1], s_out_ports[i])")
        if (-not $text.Contains('CT_S_OUT_prod_lock') -or -not $text.Contains('aie.DMAChannelDir.MM2S, 1') -or -not $text.Contains('s_out_ports[i]')) {
            throw 'Failed to patch Gated_Delta.py for 4-channel S_out writeback.'
        }
    }
    if ($spec.ExactDelta -and $file.Name -eq 'deltanet_layer_aie.py') {
        $text = $text.Replace(
            '_delta_net_column.route(IT[4].MM2S[1])',
            '_delta_net_column.route(IT[4].MM2S[1], [IT[3].S2MM[0], IT[2].S2MM[0], IT[2].S2MM[1], IT[4].S2MM[0]])')
        if (-not $text.Contains('IT[3].S2MM[0]')) {
            throw 'Failed to patch deltanet_layer_aie.py for 4-channel S_out writeback.'
        }
    }
    if ($spec.SharedKv -and $file.Name -eq 'attn.py') {
        $text = $text.Replace(
            'self.attn_o_ty = np.ndarray[(self.DH * self.NQ_PER_CU_PADDED, ), self.dtype]',
            "self.attn_o_ty = np.ndarray[(self.DH * self.NQ_PER_CU, ), self.dtype]`n        self.attn_y_ty = np.ndarray[(self.NQ_PER_CU * self.DH,), np.dtype[np.float32]]")
        $text = $text.Replace(
            'self.attn_kv = ctx.func("attn_kv", [self.attn_s_ty, self.attn_s_ty, self.attn_v_ty, self.attn_v_ty, self.attn_o_ty, self.attn_o_ty, self.L_ty])',
            'self.attn_kv = ctx.func("attn_kv", [self.attn_s_ty, self.attn_s_ty, self.attn_v_ty, self.attn_v_ty, self.attn_o_ty, self.attn_o_ty, self.L_ty] + [self.attn_y_ty] * L_TOKENS)')
        $text = $text.Replace(
            'self.o_buffer_1 = ctx.buffer(tile = self.located_tile, dtype = self.attn_o_ty, name = f"o_1_{self.ct_row}_{self.ct_col}")',
            "self.o_buffer_1 = ctx.buffer(tile = self.located_tile, dtype = self.attn_o_ty, name = f`"o_1_{self.ct_row}_{self.ct_col}`")`n        self.y_buffers = [ctx.buffer(tile = self.located_tile, dtype = self.attn_y_ty, name = f`"y_{t}_{self.ct_row}_{self.ct_col}`") for t in range(L_TOKENS)]")
        $text = $text.Replace(
            'self.attn_kv(self.s_buffer_0, self.s_buffer_1, self.v_buffer_0, self.v_buffer_1, self.o_buffer_0, self.o_buffer_1, self.L_buffer)',
            'self.attn_kv(self.s_buffer_0, self.s_buffer_1, self.v_buffer_0, self.v_buffer_1, self.o_buffer_0, self.o_buffer_1, self.L_buffer, *self.y_buffers)')
    }
    if ($spec.SharedKv -and $file.Name -eq 'gate.py') {
        $text = $text.Replace(
            'self.halves = 2',
            'self.halves = 1')
        $text = $text.Replace(
            'self.gated_attn_out_cons_lock = aie.lock(self.ct, lock_id = 5, init = 0)',
            "self.gated_attn_out_cons_lock = aie.lock(self.ct, lock_id = 5, init = 0)`n        self.gated_attn_out_mid_lock = aie.lock(self.ct, lock_id = 6, init = 0)")
    }
    if ($spec.MtpLayer) {
        $text = $text.Replace('QWEN3_8_27B', 'QWEN3_5_9B')
        if ($file.Name -eq 'qwen38.py') {
            $text = $text.Replace('name = "qwen38_27b"', 'name = "qwen35_9b"')
            $text = $text.Replace('hidden_size = 5120', 'hidden_size = 4096')
            $text = $text.Replace('intermediate_size = 17408', 'intermediate_size = 12288')
            $text = $text.Replace('num_heads = 24', 'num_heads = 16')
            $text = $text.Replace('linear_num_heads = 48', 'linear_num_heads = 32')
        }
    }
    if ($Kernel -in @('mtp-draft', 'mtp-draft-fast') -and $file.Name -eq 'constants.py') {
        if (-not $text.Contains('to_residual = 32')) { throw 'The draft residual packet route changed.' }
        # The residual travels north from MT[2], alongside host packet IDs 0 and 1.
        # ID 8 is distinct on that ingress; projection ID 8 travels south into MT[2].
        $text = $text.Replace('**Bit 5, and not a small id.**', '**Bit 3.**').Replace('to_residual = 32', 'to_residual = 8')
    }
    if ($Kernel -in @('deltanet', 'mtp-prefill-deltanet')) {
        $text = $text -replace '(?m)^from (?:pyparsing|sympy) import .*\r?\n', ''
        $text = $text -replace '(?ms)^from aie\.extras\.dialects\.memref import \(.*?^\)\s*', ''
        $text = $text -replace 'shim_dma_allocation\(([^,]+), (DMAChannelDir\.\w+), (\d+), SHIM_COL_IDX\)',
            'shim_dma_allocation($1, shimtile_core, $2, $3)'
        $text = $text -replace '(?m)^\s+memref\.global_\((?:S_IN_SHM_Str|QKV_ALPHA_BETA_IN_SHM_Str|O_S_OUTPUT_SHM_Str),.*\r?\n', ''
        if ($file.Name -eq 'GateDeltaNet_prefill_CT.py') {
            $rtp = 'buffer(CT_core, datatype=rtp_config_ty, name=rtp_config_buffer_str, use_write_rtp=True)'
            if (-not $text.Contains($rtp)) { throw 'The DeltaNet RTP declaration changed.' }
            $text = $text.Replace($rtp, $rtp.TrimEnd(')') + ", address=$($deltaNetLayout.Address))")
        }
    }
    $pythonSourceFull = (Resolve-Path -LiteralPath $pythonSource).Path
    $relative = $file.FullName.Substring($pythonSourceFull.Length).TrimStart('\', '/')
    $destination = Join-Path $pythonDir $relative
    New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force | Out-Null
    Write-Utf8 $destination ($text)
}
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'legacy_aie.py') -Destination $pythonDir
$tileSource = $tileFiles[$objects[0]]
if ($Kernel -eq 'lm-head-q4') {
    $text = Get-Content -LiteralPath $tileSource -Raw
    $variant = '(?m)(#elif MODEL_TYPE == QWEN3_5_4B_Q4K\s+constexpr int MODEL_DIM\s+= )2560;'
    if ([regex]::Matches($text, $variant).Count -ne 1) {
        throw 'The upstream source no longer matches the Q4 output head adaptation.'
    }
    $text = ($text -replace $variant, '${1}4096;').Replace('QWEN3_5_4B_Q4K', 'QWEN3_5_9B_Q4K')
    $tileSource = Join-Path $outDir 'qmm.cc'
    Write-Utf8 $tileSource ($text)
}
if ($Kernel -in @('mtp-lm-head', 'mtp-lm-head-one', 'mtp-lm-head-two')) {
    $text = Get-Content -LiteralPath $tileSource -Raw
    if (-not $text.Contains('constexpr int MODEL_DIM  = 5120;')) { throw 'The MTP projection geometry changed.' }
    $text = $text.Replace('constexpr int MODEL_DIM  = 5120;', 'constexpr int MODEL_DIM  = 4096;').Replace('QWEN3_8_27B', 'QWEN3_5_9B')
    $tileSource = Join-Path $outDir 'qmm.cc'
    Write-Utf8 $tileSource ($text)
}
if ($Kernel -eq 'mtp-lm-head-q4-four') {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'aie/q4_core_fast_4.h') -Destination $outDir -Force
    $tileSource = Join-Path $outDir 'qmm.cc'
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'aie/lm_head_q4k_4_qmm.cc') -Destination $tileSource -Force
}

Push-Location -LiteralPath $outDir
$previousPythonPath = $env:PYTHONPATH
$previousChess = $env:ENABLE_CHESSCC
$previousTokenRows = $env:L_TOKENS
try {
    $env:PYTHONPATH = "$outDir;$previousPythonPath"
    # The decoding design reserves 2048-byte attention stacks for Peano.
    $env:ENABLE_CHESSCC = '0'
    if ($spec.MtpLayer) {
        $env:L_TOKENS = if ($spec.VerifyRows) { [string]$spec.VerifyRows } elseif ($Kernel -in @('mtp-draft', 'mtp-draft-fast')) { '1' } else { '8' }
    }
    $mlir = "$design.mlir"
    $xclbin = "$outputName.xclbin"
    $mlirLines = & python -B (Join-Path $pythonDir "${design}_aie.py") @modelOptions; Write-Utf8 $mlir (($mlirLines -join "`n") + "`n")
    if ($LASTEXITCODE -ne 0) { throw "Generating $Kernel MLIR failed." }
    foreach ($object in $objects) {
        $file = if ($objects.Count -eq 1) { $tileSource } else { $tileFiles[$object] }
        & $peano -O2 '-std=c++20' '--target=aie2p-none-unknown-elf' -DNDEBUG -DNPU2 `
            -Wno-deprecated-declarations `
            -D__AIE_API_AIE_ADF_HPP__ -ffunction-sections -fdata-sections -fstack-size-section `
            -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 -I $include -I $kernelDir -I $outDir `
            @tileFlags -c $file -o "$object.o"
        if ($LASTEXITCODE -ne 0) { throw "Compiling the $Kernel tile $object failed." }
    }
    $linkOptions = @('--no-progress', '--dump-intermediates', '--get-xclbin', "--xclbin-name=$xclbin", '--output-dir=.',
        "--xclbinutil-path=$packer")
    if ($GenerateTransaction) { $linkOptions += @('--get-txn', '--txn-name=configure.mlir') }
    & aiecc @linkOptions $mlir
    if ($LASTEXITCODE -ne 0) { throw "Linking the $Kernel XCLBIN failed." }
    $kernelHash = Get-FileHash -LiteralPath $xclbin -Algorithm SHA256
    if ($Kernel -in @('mtp-attention', 'mtp-attention-two', 'mtp-attention-four', 'mtp-draft', 'mtp-draft-fast')) {
        $layout = Get-Content -LiteralPath "$mlir.prj/input_with_addresses.mlir" -Raw
        foreach ($prefix in $spec.Rtp.Keys) {
            $expected = $spec.Rtp[$prefix]
            $buffers = [regex]::Matches($layout, "aie.buffer\(%tile_([45])_([2345])\)\s*\{address = (\d+) : i32[^\r\n]*?sym_name = `"$prefix(\d+)_(\d+)`"")
            if ($buffers.Count -ne 4) { throw "Expected four buffers for $prefix." }
            $coordinates = [System.Collections.Generic.HashSet[string]]::new()
            foreach ($buffer in $buffers) {
                $col, $row, $address, $symRow, $symCol = $buffer.Groups[1..5].Value
                $expectedRows = if ($prefix.Contains('_qk_')) { @('2','4') } else { @('3','5') }
                if ($row -notin $expectedRows -or $row -ne $symRow -or $col -ne $symCol -or
                    [int]$address -ne $expected -or -not $coordinates.Add("$col,$row")) {
                    throw "RTP layout mismatch for $prefix at ($col,$row)."
                }
            }
        }
        [ordered]@{revision=$revision; sha256=$kernelHash.Hash; addresses=$spec.Rtp} |
            ConvertTo-Json | ForEach-Object { Write-Utf8 'mtp-rtp-layout.json' $_ }
    }
    if ($Kernel -eq 'mtp-lm-head-q4-four') {
        $layout = Get-Content -LiteralPath "$mlir.prj/input_with_addresses.mlir" -Raw
        $expected = $spec.Rtp['RTP_ROUNDS_']
        $buffers = [regex]::Matches($layout, 'aie.buffer\(%tile_([0-7])_([2-5])\)\s*\{address = (\d+) : i32[^\r\n]*?sym_name = "RTP_ROUNDS_(\d+)_(\d+)"')
        if ($buffers.Count -ne 32) { throw "Expected 32 RTP_ROUNDS buffers, found $($buffers.Count)." }
        $coordinates = [System.Collections.Generic.HashSet[string]]::new()
        foreach ($buffer in $buffers) {
            $col, $row, $address, $symRow, $symCol = $buffer.Groups[1..5].Value
            if ($row -ne $symRow -or $col -ne $symCol -or [int]$address -ne $expected -or -not $coordinates.Add("$col,$row")) {
                throw "RTP_ROUNDS layout mismatch at ($col,$row): got $address expected $expected."
            }
        }
        [ordered]@{revision=$revision; sha256=$kernelHash.Hash; addresses=$spec.Rtp} |
            ConvertTo-Json | ForEach-Object { Write-Utf8 'lm-head-rtp-layout.json' $_ }
    }
    if ($Kernel -in @('deltanet', 'mtp-prefill-deltanet')) {
        Assert-DeltaNetLayout "$mlir.prj/input_with_addresses.mlir" $deltaNetLayout
        [ordered]@{ revision=$revision; sha256=$kernelHash.Hash; address=$deltaNetLayout.Address; lock=$deltaNetLayout.Lock } |
            ConvertTo-Json | ForEach-Object { Write-Utf8 'deltanet-layout.json' $_ }
    }
    $kernelHash
} finally {
    $env:PYTHONPATH = $previousPythonPath
    $env:ENABLE_CHESSCC = $previousChess
    $env:L_TOKENS = $previousTokenRows
    Pop-Location
}
