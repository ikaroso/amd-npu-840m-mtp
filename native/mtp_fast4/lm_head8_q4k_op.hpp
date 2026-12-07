// Copyright (c) 2026 onwx-open-source contributors. Apache-2.0 License.
#ifndef __QWEN3_8MTP_NPU_LM_HEAD8_OP_HPP__
#define __QWEN3_8MTP_NPU_LM_HEAD8_OP_HPP__

/// \file lm_head8_q4k_op.hpp
/// \brief Unified 4-row Q4_K LM Head operator (lm_head_q4k_4.xclbin) supporting:
///        - Full-vocabulary verification (244 rounds = 248,320 vocab, ~11 ms)
///        - Truncated-vocabulary fast drafting (default 32 rounds = 32,768 vocab, ~1.5 ms)
///        - Direct BF16 hidden-state input and direct BF16 argmax (zero scatter)
///        - Shared single-hw_context execution via qwen3_5_mtp.switches

#include "common/cpu_ref_common.hpp"
#include "common/cpu_simd.hpp"
#include "common/host_par.hpp"
#include "common/npu/decode_prof.hpp"
#include "common/npu/fast_mtp4_runtime.hpp"
#include "common/npu/lm_head8_sequence.hpp"
#include "common/npu/lm_head_q4k.hpp"
#include "common/npu/lm_head_weights.hpp"

#include "npu_utils/npu_utils.hpp"
#include "buffer.hpp"
#include "typedef.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace q38npu {

inline size_t lm_head_block_offset_q4k(int rb, int cb, int ncb) {
    const int V    = LM_HEAD_VERTICAL_BLOCKS;
    const int half = (rb % V) / (V / 2);
    const int i    = (rb % V) % (V / 2);
    const size_t group = (size_t)(rb / V);
    const size_t slot  = ((group * 2 + (size_t)half) * (size_t)ncb +
                          (size_t)cb) * (size_t)(V / 2) + (size_t)i;
    return slot * lm_head8_tiles::Q4K_BLOCK_BYTES;
}

class npu_lm_head_8 {
public:
    static constexpr int ROWS = lm_head8_tiles::L_TOKENS;

    npu_lm_head_8(npu_app_manager* mgr, mtp_switch_hub* hub,
                  const cpu_ref::safetensors& w,
                  const std::string& name = "lm_head.weight")
        : mgr_(mgr), hub_(hub) {
        if (!mgr_) throw std::runtime_error("npu_lm_head_8: null app manager");
        const cpu_ref::q4nx_tensor q = cpu_ref::get_q4nx(w, name);
        if (q.fmt != cpu_ref::q4nx_format::q8_0 || q.block_bytes != cpu_ref::Q80_BLOCK_BYTES) {
            throw std::runtime_error("npu_lm_head_8: expected Q8_0 lm_head.weight for Q4_K staging");
        }
        vocab_       = q.rows;
        D_           = q.cols;
        full_rounds_ = lm_head_q4k_rounds_for(vocab_);
        padded_      = full_rounds_ * lm_head8_tiles::M_PER_ROUND;

        // Draft vocabulary truncation (default 32768 = 32 rounds, ~1.5 ms on NPU).
        // Set ONWX_MTP_DRAFT_VOCAB=0 for full vocabulary drafting.
        int draft_req = 32768;
        if (const char* env = std::getenv("ONWX_MTP_DRAFT_VOCAB")) {
            if (env[0]) draft_req = std::atoi(env);
        }
        if (draft_req <= 0 || draft_req >= vocab_) {
            draft_rounds_ = full_rounds_;
        } else {
            draft_rounds_ = std::min(full_rounds_, lm_head_q4k_rounds_for(draft_req));
        }
        draft_vocab_ = std::min(vocab_, draft_rounds_ * lm_head8_tiles::M_PER_ROUND);

        app_full_  = mgr_->create_app();
        app_draft_ = mgr_->create_app();
        attach_fast_elf_writer(app_full_);
        attach_fast_elf_writer(app_draft_);

        gen_lm_head8_q4k_seq(app_full_.seq(),  full_rounds_,  (uint32_t)D_);
        gen_lm_head8_q4k_seq(app_draft_.seq(), draft_rounds_, (uint32_t)D_);

        const int padded_nrb = padded_ / cpu_ref::Q4NX_ROW_BLOCK;
        const size_t w_bytes = (size_t)padded_nrb * (size_t)q.ncb * lm_head8_tiles::Q4K_BLOCK_BYTES;

        weights_ = app_full_.create_bo_buffer<u8>(w_bytes);
        y_       = app_full_.create_bo_buffer<bf16>((size_t)ROWS * (size_t)padded_);
        x_       = app_full_.create_bo_buffer<bf16>((size_t)lm_head8_tiles::X_LANES * (size_t)D_);

        y_.memset((bf16)0.0f);
        x_.memset((bf16)0.0f);
        y_.sync_to_device();
        x_.sync_to_device();

        _stage_q4k_weights(q, padded_nrb);
        weights_.sync_to_device();

        // Pre-build reusable runs / switched runlists.
#if !defined(FLM_USE_HRX)
        if (hub_ && hub_->active()) {
            rl_full_ = hub_->build_guest_runlist(
                "delta_then_lm", app_full_.create_run(y_, weights_, x_), "lm_then_delta");
            rl_draft_ = hub_->build_guest_runlist(
                "delta_then_lm", app_draft_.create_run(y_, weights_, x_), "lm_then_delta");
            use_switch_ = true;
        } else {
            run_full_  = app_full_.create_run(y_, weights_, x_);
            run_draft_ = app_draft_.create_run(y_, weights_, x_);
            use_switch_ = false;
        }
#endif
    }

    int vocab()        const { return vocab_; }
    int vocab_padded() const { return padded_; }
    int draft_vocab()  const { return draft_vocab_; }
    int dim()          const { return D_; }

    buffer<u8>& weight_bo() { return weights_; }

    const float* run_one(const float* x, const float* norm_w) {
        single_logits_.resize((size_t)vocab_);
        run(x, 1, norm_w, 1, single_logits_.data());
        return single_logits_.data();
    }

    void run(const float* x, int L, const float* norm_w, int keep,
             float* logits, float eps = cpu_ref::q38::RMS_EPS) {
        if (!x || !norm_w || !logits)
            throw std::runtime_error("npu_lm_head_8::run: null input");
        if (keep <= 0 || keep > L || keep > ROWS)
            throw std::runtime_error("npu_lm_head_8::run: invalid keep=" + std::to_string(keep));

        _upload_x_f32(x, L, norm_w, keep, eps);
        DPROF_T(head_dispatch_us, _exec_full());
        y_.sync_from_device();
        scatter_last_logits(logits, keep);
    }

    /// Direct BF16 verify projection: packs h_bf16[0..keep-1] + norm_w_bf16,
    /// runs full-vocab Q4_K LM head, and computes exact BF16 argmax per row
    /// without scattering into float[keep][vocab].
    std::vector<int> run_verify_bf16(const bf16* h_bf16, int keep,
                                     const bf16* norm_w_bf16) {
        if (!h_bf16 || !norm_w_bf16 || keep <= 0 || keep > ROWS)
            throw std::runtime_error("npu_lm_head_8::run_verify_bf16: invalid args");

        _upload_x_bf16(h_bf16, keep, norm_w_bf16);
        DPROF_T(head_dispatch_us, _exec_full());
        y_.sync_from_device();
        return _argmax_y(keep, full_rounds_, vocab_);
    }

    /// Fast truncated-vocabulary draft projection: runs draft_rounds_ (default 32 = 32768 vocab),
    /// ranged-syncs only the written prefix of y_, and returns lane-0 argmax directly.
    int run_draft_argmax(const float* h2, const float* norm_w) {
        if (!h2 || !norm_w)
            throw std::runtime_error("npu_lm_head_8::run_draft_argmax: null input");

        _upload_x_f32(h2, 1, norm_w, 1, cpu_ref::q38::RMS_EPS);
        DPROF_T(head_dispatch_us, _exec_draft());
        return sync_and_argmax_draft();
    }

#if !defined(FLM_USE_HRX)
    /// Create a full-vocab xrt::run reading row-major [4 rows | model_norm_w] directly from `x_bo`
    /// via 4D shim DMA transpose (for fusing onto the tail of layer_stack's verify runlist).
    xrt::run create_full_run_with_x(buffer<bf16>& x_bo) {
        if (!full_rm_ready_) {
            app_full_rm_ = mgr_->create_app();
            attach_fast_elf_writer(app_full_rm_);
            gen_lm_head8_q4k_seq(app_full_rm_.seq(), full_rounds_, (uint32_t)D_, 0, /*row_major_x=*/true);
            full_rm_ready_ = true;
        }
        return app_full_rm_.create_run(y_, weights_, x_bo);
    }

    /// Create a truncated-vocab draft xrt::run reading row-major [h2, 0, 0, 0, mtp_norm_w]
    /// directly from `x_bo` starting at `x_offset_bf16` via 4D shim DMA transpose.
    xrt::run create_draft_run_with_x(buffer<bf16>& x_bo, uint32_t x_offset_bf16) {
        if (!draft_off_ready_ || draft_off_ != x_offset_bf16) {
            app_draft_off_ = mgr_->create_app();
            attach_fast_elf_writer(app_draft_off_);
            gen_lm_head8_q4k_seq(app_draft_off_.seq(), draft_rounds_, (uint32_t)D_,
                                 x_offset_bf16, /*row_major_x=*/true);
            draft_off_ = x_offset_bf16;
            draft_off_ready_ = true;
        }
        return app_draft_off_.create_run(y_, weights_, x_bo);
    }
#endif

    /// Sync full y_ after a fused verify+lm_head runlist and return argmax for rows [0..keep-1].
    std::vector<int> sync_and_argmax_full(int keep) {
        y_.sync_from_device();
        return _argmax_y(keep, full_rounds_, vocab_);
    }

    /// Sync the written draft prefix of y_ and return lane-0 argmax.
    int sync_and_argmax_draft() {
        const size_t rx_elems = (size_t)draft_rounds_ * (size_t)lm_head8_tiles::M_PER_ROUND * (size_t)ROWS;
        y_.sync_from_device(rx_elems);
        return _argmax_lane0(draft_rounds_, draft_vocab_);
    }

    /// On-demand scatter of the last full-vocab dispatch into float[keep][vocab_].
    void scatter_last_logits(float* logits, int keep) const {
        const int    BLOCKS = lm_head8_tiles::M_PER_ROUND / lm_head8_tiles::M;
        const int64_t rounds = (int64_t)full_rounds_;
        const bf16*  src    = y_.data();

#pragma omp parallel for schedule(static) \
        if ((size_t)keep * (size_t)vocab_ >= q38npu::host_par_min())
        for (int64_t r = 0; r < rounds; r++) {
            for (int blk = 0; blk < BLOCKS; blk++) {
                const size_t base = (size_t)r * lm_head8_tiles::M_PER_ROUND +
                                    (size_t)blk * lm_head8_tiles::M;
                if (base >= (size_t)vocab_) continue;
                const int n = (base + lm_head8_tiles::M <= (size_t)vocab_)
                                  ? lm_head8_tiles::M
                                  : (int)((size_t)vocab_ - base);
                for (int t = 0; t < keep; t++) {
                    const bf16* in =
                        src + ((((size_t)r * (size_t)BLOCKS + (size_t)blk) *
                                (size_t)ROWS + (size_t)t) * lm_head8_tiles::M);
                    float* out = logits + (size_t)t * (size_t)vocab_ + base;
                    q38simd::bf16_to_f32(out, in, (size_t)n);
                }
            }
        }
    }

    float top2_margin(const float* row) const {
        float best = row[0], second = -1e30f;
        for (int i = 1; i < vocab_; i++) {
            const float v = row[i];
            if (v > best)        { second = best; best = v; }
            else if (v > second) { second = v; }
        }
        return best - second;
    }

private:
    void _stage_q4k_weights(const cpu_ref::q4nx_tensor& q, int padded_nrb) {
        namespace lq = qwen3_5vl_lm_head_q4k;
        uint8_t* dst = weights_.data();

        // Convert all real Q8_0 blocks directly into their reordered Q4_K BO slots.
#pragma omp parallel for schedule(dynamic, 16)
        for (int rb = 0; rb < q.nrb; ++rb) {
            for (int cb = 0; cb < q.ncb; ++cb) {
                const uint8_t* src = q.blocks + ((size_t)rb * (size_t)q.ncb + (size_t)cb) * lq::Q80_BLOCK;
                lq::q80_to_q4k(src, dst + lm_head_block_offset_q4k(rb, cb, q.ncb));
            }
        }

        // Fill padded tail row blocks with converted block (0, 0) so cores never see garbage.
        const uint8_t* pad_src = dst + lm_head_block_offset_q4k(0, 0, q.ncb);
        for (int rb = q.nrb; rb < padded_nrb; ++rb) {
            for (int cb = 0; cb < q.ncb; ++cb) {
                std::memcpy(dst + lm_head_block_offset_q4k(rb, cb, q.ncb),
                            pad_src, lm_head8_tiles::Q4K_BLOCK_BYTES);
            }
        }
    }

    void _upload_x_f32(const float* x, int L, const float* norm_w, int keep, float eps) {
        if (std::fabs(eps - cpu_ref::q38::RMS_EPS) > 1e-9f)
            throw std::runtime_error("npu_lm_head_8: unsupported RMS_EPS");
        const int K_BLOCKS = D_ / lm_head8_tiles::K_CHUNK;
        const int C        = lm_head8_tiles::K_CHUNK;
        const int LANES    = lm_head8_tiles::X_LANES;
        const int off      = L - keep;
        bf16* dst = x_.data();

        for (int k = 0; k < K_BLOCKS; ++k) {
            for (int t = 0; t < ROWS; ++t) {
                const int src_row = (t < keep) ? (off + t) : off;
                const float* in = x + (size_t)src_row * (size_t)D_ + (size_t)k * C;
                bf16* out = dst + ((size_t)k * LANES + (size_t)t) * C;
                q38simd::f32_to_bf16(out, in, (size_t)C);
            }
            const float* nw = norm_w + (size_t)k * C;
            bf16* out = dst + ((size_t)k * LANES + (size_t)ROWS) * C;
            q38simd::f32_to_bf16(out, nw, (size_t)C);
        }
        x_.sync_to_device();
    }

    void _upload_x_bf16(const bf16* h_bf16, int keep, const bf16* norm_w_bf16) {
        const int K_BLOCKS = D_ / lm_head8_tiles::K_CHUNK;
        const int C        = lm_head8_tiles::K_CHUNK;
        const int LANES    = lm_head8_tiles::X_LANES;
        bf16* dst = x_.data();

        for (int k = 0; k < K_BLOCKS; ++k) {
            for (int t = 0; t < ROWS; ++t) {
                const int src_row = (t < keep) ? t : 0;
                const bf16* in = h_bf16 + (size_t)src_row * (size_t)D_ + (size_t)k * C;
                bf16* out = dst + ((size_t)k * LANES + (size_t)t) * C;
                std::memcpy(out, in, (size_t)C * sizeof(bf16));
            }
            const bf16* nw = norm_w_bf16 + (size_t)k * C;
            bf16* out = dst + ((size_t)k * LANES + (size_t)ROWS) * C;
            std::memcpy(out, nw, (size_t)C * sizeof(bf16));
        }
        x_.sync_to_device();
    }

    int _exec_full() {
#if !defined(FLM_USE_HRX)
        if (use_switch_) {
            qwen3_5vl_array_lock lock(true);
            rl_full_.execute();
            flm::npu::wait_for_completion(rl_full_, "lm_head_q4k_full");
            return 0;
        }
        run_full_.start();
        flm::npu::wait_for_completion(run_full_, "lm_head_q4k_full");
        return 0;
#else
        app_full_(y_, weights_, x_);
        return 0;
#endif
    }

    int _exec_draft() {
#if !defined(FLM_USE_HRX)
        if (use_switch_) {
            qwen3_5vl_array_lock lock(true);
            rl_draft_.execute();
            flm::npu::wait_for_completion(rl_draft_, "lm_head_q4k_draft");
            return 0;
        }
        run_draft_.start();
        flm::npu::wait_for_completion(run_draft_, "lm_head_q4k_draft");
        return 0;
#else
        app_draft_(y_, weights_, x_);
        return 0;
#endif
    }

    std::vector<int> _argmax_y(int keep, int rounds, int limit) const {
        const int BLOCKS = lm_head8_tiles::M_PER_ROUND / lm_head8_tiles::M;
        const bf16* src  = y_.data();
        std::vector<int>   best_id(keep, 0);
        std::vector<float> best_val(keep, -1e38f);
#if defined(QWEN3_8MTP_CPU_SIMD)
        __m512 vbest[ROWS];
        for (int t = 0; t < keep; ++t) vbest[t] = _mm512_set1_ps(best_val[t]);
#endif

        for (int r = 0; r < rounds; ++r) {
            for (int blk = 0; blk < BLOCKS; ++blk) {
                const int base = r * lm_head8_tiles::M_PER_ROUND + blk * lm_head8_tiles::M;
                if (base >= limit) return best_id;
                const int n = std::min(lm_head8_tiles::M, limit - base);
                const size_t blk_off = ((size_t)r * (size_t)BLOCKS + (size_t)blk) * (size_t)ROWS * (size_t)lm_head8_tiles::M;
                for (int t = 0; t < keep; ++t) {
                    const bf16* in = src + blk_off + (size_t)t * (size_t)lm_head8_tiles::M;
#if defined(QWEN3_8MTP_CPU_SIMD)
                    if (n == 32) {
                        const __m512 f0 = q38simd::_cvt_bf16_f32(_mm256_loadu_si256((const __m256i*)(in)));
                        const __m512 f1 = q38simd::_cvt_bf16_f32(_mm256_loadu_si256((const __m256i*)(in + 16)));
                        const __m512 mx = _mm512_max_ps(f0, f1);
                        if (_mm512_cmp_ps_mask(mx, vbest[t], _CMP_GT_OQ) == 0) continue;
                        alignas(64) float tmp[32];
                        _mm512_store_ps(tmp,      f0);
                        _mm512_store_ps(tmp + 16, f1);
                        float bv = best_val[t];
                        int   bi = best_id[t];
                        for (int i = 0; i < 32; ++i) {
                            if (tmp[i] > bv) { bv = tmp[i]; bi = base + i; }
                        }
                        best_val[t] = bv;
                        best_id[t]  = bi;
                        vbest[t]    = _mm512_set1_ps(bv);
                        continue;
                    }
#endif
                    float bv = best_val[t];
                    int   bi = best_id[t];
                    for (int i = 0; i < n; ++i) {
                        const float v = (float)in[i];
                        if (v > bv) { bv = v; bi = base + i; }
                    }
                    best_val[t] = bv;
                    best_id[t]  = bi;
#if defined(QWEN3_8MTP_CPU_SIMD)
                    vbest[t]    = _mm512_set1_ps(bv);
#endif
                }
            }
        }
        return best_id;
    }

    int _argmax_lane0(int rounds, int limit) const {
        const int BLOCKS = lm_head8_tiles::M_PER_ROUND / lm_head8_tiles::M;
        const bf16* src  = y_.data();
        float bv = -1e38f;
        int   bi = 0;
#if defined(QWEN3_8MTP_CPU_SIMD)
        __m512 vbest = _mm512_set1_ps(bv);
#endif

        for (int r = 0; r < rounds; ++r) {
            for (int blk = 0; blk < BLOCKS; ++blk) {
                const int base = r * lm_head8_tiles::M_PER_ROUND + blk * lm_head8_tiles::M;
                if (base >= limit) return bi;
                const int n = std::min(lm_head8_tiles::M, limit - base);
                const bf16* in = src + ((size_t)r * (size_t)BLOCKS + (size_t)blk) *
                                       (size_t)ROWS * (size_t)lm_head8_tiles::M;
#if defined(QWEN3_8MTP_CPU_SIMD)
                if (n == 32) {
                    const __m512 f0 = q38simd::_cvt_bf16_f32(_mm256_loadu_si256((const __m256i*)(in)));
                    const __m512 f1 = q38simd::_cvt_bf16_f32(_mm256_loadu_si256((const __m256i*)(in + 16)));
                    const __m512 mx = _mm512_max_ps(f0, f1);
                    if (_mm512_cmp_ps_mask(mx, vbest, _CMP_GT_OQ) == 0) continue;
                    alignas(64) float tmp[32];
                    _mm512_store_ps(tmp,      f0);
                    _mm512_store_ps(tmp + 16, f1);
                    for (int i = 0; i < 32; ++i) {
                        if (tmp[i] > bv) { bv = tmp[i]; bi = base + i; }
                    }
                    vbest = _mm512_set1_ps(bv);
                    continue;
                }
#endif
                for (int i = 0; i < n; ++i) {
                    const float v = (float)in[i];
                    if (v > bv) { bv = v; bi = base + i; }
                }
#if defined(QWEN3_8MTP_CPU_SIMD)
                vbest = _mm512_set1_ps(bv);
#endif
            }
        }
        return bi;
    }

    npu_app_manager* mgr_ = nullptr;
    mtp_switch_hub*  hub_ = nullptr;
    npu_app          app_full_, app_draft_, app_full_rm_, app_draft_off_;
    uint32_t         draft_off_ = 0;
    bool             full_rm_ready_ = false;
    bool             draft_off_ready_ = false;
#if !defined(FLM_USE_HRX)
    xrt::runlist     rl_full_, rl_draft_;
    xrt::run         run_full_, run_draft_;
    bool             use_switch_ = false;
#endif
    int              vocab_ = 0, padded_ = 0, D_ = 0;
    int              full_rounds_ = 0, draft_rounds_ = 0, draft_vocab_ = 0;
    buffer<u8>       weights_;
    buffer<bf16>     x_, y_;
    std::vector<float> single_logits_;
};

} // namespace q38npu

#endif // __QWEN3_8MTP_NPU_LM_HEAD8_OP_HPP__
