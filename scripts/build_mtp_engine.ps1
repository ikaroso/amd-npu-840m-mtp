param(
    [string]$Source = (Join-Path $PSScriptRoot '..\.build\fastflowlm'),
    [string]$Output,
    [string]$Xrt = 'C:\Xilinx\XRT',
    [string]$Generator = 'Visual Studio 18 2026',
    [switch]$LegacyRunlist,
    [switch]$DecodeProfile,
    [switch]$PairedVerifier,
    [switch]$FastMtp4,
    [ValidateRange(1, 16)][int]$Jobs = 3
)

$ErrorActionPreference = 'Stop'
if ($PairedVerifier -and $FastMtp4) {
    throw 'Cannot combine -PairedVerifier and -FastMtp4.'
}
function Write-Utf8([string]$Path, [string]$Text) {
    [System.IO.File]::WriteAllText($Path, $Text, [System.Text.UTF8Encoding]::new($false))
}
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$xrtPath = (Resolve-Path -LiteralPath $Xrt).Path
$revision = & git -C $sourcePath rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne '2a29fac1fafa02a3dc2ff659d0933663c9b60946') {
    throw 'The FastFlowLM source checkout must be at the pinned revision.'
}
$kit = Join-Path $sourcePath 'flm-dev-kit\FLM_DLL'
$verifyRows = if ($FastMtp4) { 4 } elseif ($PairedVerifier) { 2 } else { 8 }
if (-not $Output) {
    $Output = Join-Path $PSScriptRoot $(if ($FastMtp4) { '..\.build\mtp-host-fast4' } elseif ($PairedVerifier) { '..\.build\mtp-host-paired' } else { '..\.build\mtp-host' })
}
$root = (New-Item -ItemType Directory -Path $Output -Force).FullName
foreach ($dir in @('detail', 'build/lib')) {
    New-Item -ItemType Directory -Path (Join-Path $root $dir) -Force | Out-Null
}
foreach ($dir in @('include', 'cmake', 'detail/vision_common', 'detail/qwen3_8mtp_npu')) {
    $destination = Join-Path $root (Split-Path -Parent $dir)
    Copy-Item -LiteralPath (Join-Path $kit $dir) -Destination $destination -Recurse -Force
}
foreach ($name in @('q4_npu_eXpress', 'dequant', 'gemm', 'mha', 'lm_head')) {
    foreach ($extension in @('lib', 'dll')) {
        $file = Join-Path $kit "build/lib/$name.$extension"
        Copy-Item -LiteralPath $file -Destination (Join-Path $root 'build/lib') -Force
    }
}

$engine = Join-Path $root 'detail/qwen3_8mtp_npu'
function Update-Source([string]$Content, [string]$Old, [string]$New) {
    if (-not $Content.Contains($Old)) { throw "The pinned MTP source no longer contains: $Old" }
    return $Content.Replace($Old, $New)
}

$geometry = Join-Path $engine 'common/cpu_ref_common.hpp'
$header = Get-Content -LiteralPath $geometry -Raw
$dimensions = [ordered]@{
    MODEL_DIM = @(5120, 4096)
    NUM_HIDDEN_LAYERS = @(64, 32)
    INTERMEDIATE_SIZE = @(17408, 12288)
    NUM_ATTN_HEADS = @(24, 16)
    L_V_HEADS = @(48, 32)
}
foreach ($name in $dimensions.Keys) {
    $old, $new = $dimensions[$name]
    $pattern = "(\b$name\s*=\s*)$old;"
    if ([regex]::Matches($header, $pattern).Count -ne 1) { throw "The MTP source constant $name changed." }
    $header = $header -replace $pattern, ('${1}' + $new + ';')
}
$header = Update-Source $header '#include <vector>' "#include <vector>`n#include <memory>"
$header = Update-Source $header 'bool has(const std::string& name) const { return tensors_.count(name) != 0; }' @'
void load_mtp(const std::string& path) { mtp_ = std::make_unique<safetensors>(path); }

    bool has(const std::string& name) const {
        return tensors_.contains(name) || (mtp_ && mtp_->has(name));
    }
'@
$header = Update-Source $header 'auto it = tensors_.find(name);' @'
auto it = tensors_.find(name);
        if (it == tensors_.end() && mtp_) return mtp_->info(name);
'@
$header = Update-Source $header 'return payload_ + info(name).off0;' @'
if (!tensors_.contains(name) && mtp_) return mtp_->raw(name);
        return payload_ + info(name).off0;
'@
$header = Update-Source $header 'const uint8_t* p = payload_ + t.off0;' 'const uint8_t* p = raw(name);'
$header = Update-Source $header 'std::memcpy(out.data(), payload_ + t.off0, n * 4);' 'std::memcpy(out.data(), raw(name), n * 4);'
$header = Update-Source $header 'std::map<std::string, tensor_info> tensors_;' "std::map<std::string, tensor_info> tensors_;`n    std::unique_ptr<safetensors> mtp_;"
Write-Utf8 $geometry $header

$hostFile = Join-Path $engine 'qwen3_8mtp_npu.cpp'
$hostSource = Get-Content -LiteralPath $hostFile -Raw
if ($PairedVerifier) {
    foreach ($name in @('attention_layer', 'deltanet_layer', 'lm_head_8')) {
        $paired = if ($name -eq 'lm_head_8') { 'lm_head_2' } else { "${name}_2" }
        $hostSource = Update-Source $hostSource "$name.xclbin" "$paired.xclbin"
    }
    $hostSource = Update-Source $hostSource 'if (!draft_dir.empty()) {' @'
if constexpr (q38npu::npu_lm_head_8::ROWS != qwen38::dflash2_draft::ROWS) {
            if (!draft_dir.empty())
                throw std::runtime_error("the two-row verifier requires the model's MTP drafter");
        } else if (!draft_dir.empty()) {
'@
    $hostSource = Update-Source $hostSource 'const int k = std::min(max_draft, spec_mod->max_steps());' `
        'const int k = std::min({max_draft, spec_mod->max_steps(), q38npu::npu_lm_head_8::ROWS - 1});'
    $stackFile = Join-Path $engine 'common/layer_stack.hpp'
    $stackSource = Get-Content -LiteralPath $stackFile -Raw
    $stackSource = Update-Source $stackSource 'attn_layout::build(max_len, /*L=*/8)' "attn_layout::build(max_len, /*L=*/$verifyRows)"
    $stackSource = Update-Source $stackSource 'delta_verify_layout::build(desc.delta, /*L=*/8)' "delta_verify_layout::build(desc.delta, /*L=*/$verifyRows)"
    Write-Utf8 $stackFile $stackSource
    $sequenceFile = Join-Path $engine 'common/npu/lm_head8_sequence.hpp'
    $sequenceSource = Get-Content -LiteralPath $sequenceFile -Raw
    $sequenceSource = Update-Source $sequenceSource 'constexpr int L_TOKENS = 8;' "constexpr int L_TOKENS = $verifyRows;"
    Write-Utf8 $sequenceFile $sequenceSource
}
Write-Utf8 (Join-Path $root 'include/onwx_mtp_build.hpp') "#pragma once`ninline constexpr int onwx_mtp_verify_rows = $verifyRows;`n"
$hostSource = Update-Source $hostSource 'weights = std::make_unique<cpu_ref::safetensors>(desc.q4nx_path);' @'
weights = std::make_unique<cpu_ref::safetensors>(desc.q4nx_path);
    const auto draft_path = utils::path_join(config.model_path, "model.mtp.q4nx");
    if (std::filesystem::is_regular_file(draft_path)) weights->load_mtp(draft_path);
'@
$hostSource = Update-Source $hostSource '// Before the batch: once the 48 delta-net layers have folded these tokens' @'
const char* exact = std::getenv("ONWX_MTP_EXACT_VERIFY");
    if (exact && std::strcmp(exact, "1") == 0) {
        if (spec_chooser)
            throw std::runtime_error("exact MTP verification requires greedy decoding");
        out_argmax.clear();
        out_argmax.reserve(L);
        const auto vocab_size = static_cast<size_t>(desc.vocab_size);
        spec_exact_logits.clear();
        spec_exact_logits.reserve(static_cast<size_t>(L) * vocab_size);
        std::vector<int> one(1);
        int accepted = 0;
        for (int i = 0; i < L; ++i) {
            // Only feed the next draft after the base model predicted it.
            // This is the same one-row forward and BF16 argmax as greedy decoding.
            one.front() = verify_ids[i];
            const auto row = this->_verify_window(one);
            const auto best = std::max_element(row.data(), row.data() + vocab_size,
                [](bf16 a, bf16 b) { return static_cast<float>(a) < static_cast<float>(b); });
            const int token = static_cast<int>(best - row.data());
            std::transform(row.data(), row.data() + vocab_size, std::back_inserter(spec_exact_logits),
                [](bf16 value) { return static_cast<float>(value); });
            out_argmax.push_back(token);
            if (i == L - 1 || token != drafts[i]) break;
            ++accepted;
            if (_first_stop(out_argmax, accepted - 1) >= 0) break;
        }
        spec_last_commit = static_cast<int>(out_argmax.size());
        spec_last_replay_us = 0;
        if (spec_mod) spec_mod->crop(current_context_length - 1);
        return accepted;
    }

    // Before the batch: once the 24 delta-net layers have folded these tokens
'@
$hostSource = Update-Source $hostSource 'if (commit < L) {' @'
const char* diagnostic = std::getenv("ONWX_MTP_SERIAL_REPLAY");
    const bool serial_replay = diagnostic && std::strcmp(diagnostic, "1") == 0;
    if (serial_replay || commit < L) {
'@
$hostSource = Update-Source $hostSource 'if (verify_mod->can_commit_prefix()) {' 'if (!serial_replay && verify_mod->can_commit_prefix()) {'
$hostSource = Update-Source $hostSource 'out_argmax      = verify_mod->run(ids, input_idx.data());' @'
const char* trace = std::getenv("ONWX_MTP_TRACE_LAYERS");
    const char* replay = std::getenv("ONWX_MTP_SERIAL_REPLAY");
    const bool trace_layers = trace && std::strcmp(trace, "1") == 0 &&
                              replay && std::strcmp(replay, "1") == 0 && !df;
    if (trace_layers) {
        verify_batch_taps.D = verify_serial_taps.D = static_cast<int>(desc.D);
        verify_batch_taps.layers.resize(desc.num_hidden_layers);
        for (uint32_t layer = 0; layer < desc.num_hidden_layers; ++layer)
            verify_batch_taps.layers[layer] = static_cast<int>(layer);
        verify_serial_taps.layers = verify_batch_taps.layers;
        verify_mod->set_taps(&verify_batch_taps);
    }
    out_argmax = verify_mod->run(ids, input_idx.data());
    if (trace_layers) verify_mod->set_taps(&verify_serial_taps);
'@
$hostSource = Update-Source $hostSource 'this->_prefill_with_mm(keep, nullptr);' @'
if (serial_replay) {
                for (int i = 0; i < commit; ++i) {
                    std::vector<int> one(1, keep[i]);
                    const auto row = this->_verify_window(one);
                    const auto best = std::max_element(row.data(), row.data() + desc.vocab_size,
                        [](bf16 a, bf16 b) { return static_cast<float>(a) < static_cast<float>(b); });
                    const int serial_id = static_cast<int>(best - row.data());
                    if (trace_layers) {
                        const bf16* batch = verify_batch_taps.row(i);
                        const bf16* serial = verify_serial_taps.row(0);
                        std::string errors;
                        for (uint32_t layer = 0; layer < desc.num_hidden_layers; ++layer) {
                            float maximum = 0.0f;
                            size_t differing = 0;
                            const size_t base = static_cast<size_t>(layer) * desc.D;
                            for (uint32_t d = 0; d < desc.D; ++d) {
                                const float delta = std::abs(static_cast<float>(batch[base + d]) -
                                                             static_cast<float>(serial[base + d]));
                                differing += delta != 0.0f;
                                maximum = std::max(maximum, delta);
                            }
                            if (differing) errors += " " + std::to_string(layer) + ":" +
                                std::to_string(differing) + "/" + std::to_string(maximum);
                        }
                        header_print("onwx-mtp", "context " + std::to_string(ctx_before + i) +
                            ", lane " + std::to_string(i) + ", BF16 differences by layer (count/max)" +
                            (errors.empty() ? " none" : errors));
                    }
                    if (serial_id != out_argmax[i]) {
                        const float margin = static_cast<float>(row.data()[serial_id]) -
                                             static_cast<float>(row.data()[out_argmax[i]]);
                        throw std::runtime_error("MTP batch/serial mismatch at context " +
                            std::to_string(ctx_before + i) + ": batch " + std::to_string(out_argmax[i]) +
                            ", serial " + std::to_string(serial_id) + ", draft " + std::to_string(drafts.front()) +
                            ", serial winner margin " + std::to_string(margin));
                    }
                }
                header_print("onwx-mtp", "serial replay matched at context " + std::to_string(ctx_before) +
                    ", accepted " + std::to_string(r.accepted) + ", draft " + std::to_string(drafts.front()));
                if (trace_layers) verify_mod->set_taps(nullptr);
            }
            else {
                this->_prefill_with_mm(keep, nullptr);
            }
'@
$hostSource = Update-Source $hostSource 'spec_logit_rows = 0;' "spec_logit_rows = 0;`n    spec_exact_logits.clear();"
$hostSource = Update-Source $hostSource 'spec_verify_rows += (uint64_t)verify_ids.size();' `
    'spec_verify_rows += spec_exact_logits.empty() ? verify_ids.size() : static_cast<size_t>(commit);'
$hostSource = Update-Source $hostSource 'int verify_rows = 0;' @'
if (!impl->spec_exact_logits.empty()) {
        rows = impl->spec_logit_rows;
        vocab = static_cast<int>(impl->desc.vocab_size);
        return impl->spec_exact_logits.data();
    }
    int verify_rows = 0;
'@
$singleHeadBlock = '(?m)^    \{\r?\n        const std::string lm_head_xclbin ='
if ([regex]::Matches($hostSource, $singleHeadBlock).Count -ne 1) { throw 'The single-row LM head construction changed.' }
$hostSource = $hostSource -replace $singleHeadBlock, @'
    if (const char* shared = std::getenv("ONWX_MTP_SHARED_HEAD");
        !shared || std::strcmp(shared, "1") != 0) {
        const std::string lm_head_xclbin =
'@
$hostSource = Update-Source $hostSource 'prefill_attn_xclbin, proj_xclbin, lm_head_npu.get());' @'
prefill_attn_xclbin, proj_xclbin, lm_head_npu.get(), lm_head8_npu.get());
'@
$hostSource = Update-Source $hostSource 'const bf16* lg = lm_head_npu->run(hidden_row, final_norm_w.data());' @'
if (!lm_head_npu) {
        const float* row = lm_head8_npu->run_one(hidden_row, final_norm_w.data());
        for (size_t i = 0; i < desc.vocab_size; ++i) logits.data()[i] = (bf16)row[i];
        return logits;
    }
    const bf16* lg = lm_head_npu->run(hidden_row, final_norm_w.data());
'@
$hostSource = $hostSource.Replace('rows, 64 layers', 'rows, 32 layers')
Write-Utf8 $hostFile $hostSource

$detailFile = Join-Path $engine 'qwen3_8mtp_npu_detail.hpp'
$detailSource = Get-Content -LiteralPath $detailFile -Raw
$detailSource = Update-Source $detailSource 'int spec_logit_rows = 0;' @'
int spec_logit_rows = 0;
    std::vector<float> spec_exact_logits;
    qwen38::tap_buffer verify_batch_taps, verify_serial_taps;
'@
Write-Utf8 $detailFile $detailSource

if (-not $FastMtp4) {
    $headFile = Join-Path $engine 'common/npu/lm_head8_op.hpp'
    $headSource = Get-Content -LiteralPath $headFile -Raw
    $headSource = Update-Source $headSource 'int vocab()        const { return vocab_; }' @'
const float* run_one(const float* x, const float* norm_w) {
        single_logits_.resize(vocab_);
        run(x, 1, norm_w, 1, single_logits_.data());
        return single_logits_.data();
    }

    int vocab()        const { return vocab_; }
'@
    $headSource = Update-Source $headSource 'buffer<bf16> x_, y_;' "buffer<bf16> x_, y_;`n    std::vector<float> single_logits_;"
    Write-Utf8 $headFile $headSource
}

$draftFile = Join-Path $engine 'speculate/speculate_npu.hpp'
$draftSource = Get-Content -LiteralPath $draftFile -Raw
$draftSource = Update-Source $draftSource '#include "common/npu/lm_head_op.hpp"' "#include `"common/npu/lm_head_op.hpp`"`n#include `"common/npu/lm_head8_op.hpp`""
$draftSource = Update-Source $draftSource 'q38npu::npu_lm_head* head_npu)' 'q38npu::npu_lm_head* head_npu, q38npu::npu_lm_head_8* shared_head)'
$draftSource = Update-Source $draftSource 'head_npu_(head_npu),' 'head_npu_(head_npu), shared_head_(shared_head),'
$draftSource = Update-Source $draftSource 'if (!head_npu_)' 'if (!head_npu_ && !shared_head_)'
$draftSource = Update-Source $draftSource 'if (head_npu_->dim() != (int)desc_->D ||' @'
const int head_dim = head_npu_ ? head_npu_->dim() : shared_head_->dim();
        const int head_vocab = head_npu_ ? head_npu_->vocab() : shared_head_->vocab();
        if (head_dim != (int)desc_->D ||
'@
$draftSource = $draftSource.Replace('head_npu_->vocab() !=', 'head_vocab !=').Replace('std::to_string(head_npu_->vocab())', 'std::to_string(head_vocab)').Replace('std::to_string(head_npu_->dim())', 'std::to_string(head_dim)')
$draftSource = Update-Source $draftSource 'const bf16* lg  = head_npu_->run(h2_.data(), out_norm_.data());' @'
int tok;
            if (head_npu_) {
                const bf16* row = head_npu_->run(h2_.data(), out_norm_.data());
                tok = head_npu_->argmax(row);
            } else {
                const float* row = shared_head_->run_one(h2_.data(), out_norm_.data());
                tok = static_cast<int>(std::max_element(row, row + shared_head_->vocab()) - row);
            }
'@
$draftSource = Update-Source $draftSource '            const int   tok = head_npu_->argmax(lg);' ''
$draftSource = Update-Source $draftSource 'head_npu_;   ///< borrowed; never null' "head_npu_;`n    q38npu::npu_lm_head_8* shared_head_;"
Write-Utf8 $draftFile $draftSource

$embeddingFile = Join-Path $engine 'common/embedding.hpp'
$embeddingSource = Get-Content -LiteralPath $embeddingFile -Raw
$embeddingSource = Update-Source $embeddingSource ': w_(get_q4nx(q4nx, name)) {' @'
{
        const auto& shape = q4nx.info(name).shape;
        if (q4nx.info(name).dtype == "BF16") {
            if (shape.size() != 2 || shape[0] != 248320 || shape[1] != q38::MODEL_DIM ||
                q4nx.nbytes(name) != static_cast<size_t>(shape[0] * shape[1] * 2)) {
                throw std::runtime_error("embed_tokens: invalid BF16 embedding shape");
            }
            bf16_ = reinterpret_cast<const uint16_t*>(q4nx.raw(name));
            w_.rows = static_cast<int>(shape[0]);
            w_.cols = static_cast<int>(shape[1]);
            return;
        }
        w_ = get_q4nx(q4nx, name);
'@
$embeddingSource = Update-Source $embeddingSource 'const int rb = token / Q4NX_ROW_BLOCK;' @'
if (bf16_) {
            const uint16_t* row = bf16_ + static_cast<size_t>(token) * w_.cols;
            for (int c = 0; c < w_.cols; ++c) out[c] = bf16_to_f32(row[c]);
            return;
        }
        const int rb = token / Q4NX_ROW_BLOCK;
'@
$embeddingSource = Update-Source $embeddingSource 'q4nx_tensor w_;' "q4nx_tensor w_{};`n    const uint16_t* bf16_ = nullptr;"
Write-Utf8 $embeddingFile $embeddingSource

if ($FastMtp4) {
    $devKit = Join-Path $sourcePath 'flm-dev-kit'
    $fastSrc = Join-Path $PSScriptRoot '..\native\mtp_fast4'
    & python (Join-Path $PSScriptRoot 'apply_fast_mtp4_patch.py') --root $root --kit $devKit --fast4-src $fastSrc
    if ($LASTEXITCODE -ne 0) { throw 'Applying FastMtp4 host patches failed.' }
}

$include = Join-Path $xrtPath 'include'
$lib = Join-Path $xrtPath 'lib'
if (-not (Test-Path -LiteralPath (Join-Path $lib 'aiebu_static.lib') -PathType Leaf)) {
    throw 'The XRT SDK must supply aiebu_static.lib.'
}
$xrtCmake = Join-Path $root 'cmake/flm_xrt_win.cmake'
$locations = Get-Content -LiteralPath $xrtCmake -Raw
$original = 'get_filename_component(FLM_AIEBU_LIB_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../src/lib/xrt" ABSOLUTE)'
if (-not $locations.Contains($original)) { throw 'The FastFlowLM aiebu lookup changed upstream.' }
$locations = $locations.Replace($original, 'set(FLM_AIEBU_LIB_DIR "${XRT_LIB_DIR}")')
Write-Utf8 $xrtCmake $locations
$flags = '/Zc:__cplusplus /utf-8 /EHsc'
if ($DecodeProfile) { $flags += ' /DQWEN3_8MTP_DECODE_PROFILE' }
if ($LegacyRunlist) {
    $compat = (Resolve-Path -LiteralPath (Join-Path $sourcePath '..\xrt-compat\xrt-runlist.hpp')).Path
    $forcedInclude = '/FI' + $compat.Replace('\', '/')
    $cmPath = Join-Path $engine 'CMakeLists.txt'
    $cmText = Get-Content -LiteralPath $cmPath -Raw
    Write-Utf8 $cmPath ($cmText + "`ntarget_compile_options(qwen3_8mtp_npu PRIVATE `"$forcedInclude`")`n")
}
$build = Join-Path $root 'build/qwen3_8mtp_npu'
& cmake -S $engine -B $build -G $Generator -A x64 '-DFLM_USE_HRX=OFF' "-DXRT_INCLUDE_DIR=$include" "-DXRT_LIB_DIR=$lib" `
    "-DFLM_BOOST_INCLUDE_DIR=$include" "-DCMAKE_CXX_FLAGS=$flags"
if ($LASTEXITCODE -ne 0) { throw 'MTP engine configuration failed.' }
& cmake --build $build --config Release --parallel $Jobs -- /nr:false
if ($LASTEXITCODE -ne 0) { throw 'MTP engine compilation failed.' }
Get-FileHash -LiteralPath (Join-Path $root 'build/lib/qwen3_8mtp_npu.dll') -Algorithm SHA256
