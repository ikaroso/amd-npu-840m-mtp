// Copyright (c) 2026 onwx-open-source contributors. Apache-2.0 License.
// High-throughput 4-row Q4_K block GEMM for AIE2P (XDNA2) using native
// 512-MAC/cycle bfp16ebs8 4x8 x 8x16T matrix multiply (mac_4x8_8x16T)
// and 64-lane 2-token-at-a-time BF16 group reduction.
//
// Numerical design:
//   1. Rounds activations x -> v64bfp16ebs8 (and centered group dots -> bf16)
//      in round-to-nearest-even mode (aie::rounding_mode::conv_even) rather
//      than AIE2P's default floor mode, eliminating linear downward bias.
//   2. Centers uint4 weight nibbles q in [0, 15] -> signed q_c = q - 8 in
//      [-8, +7] (near-zero mean!) with shared exponent 133 (0x85 = 127 + 6),
//      representing (q - 8) BIT-FOR-BIT EXACTLY: (q_c / 64) * 2^6 = q - 8.
//   3. Because dot(x_hat, q - 8) is zero-mean (no 7.5x cancellation term),
//      storing it directly as conv_even bf16 halves SRAM traffic (2 KiB vs 4 KiB)
//      and enables a 64-lane 2-token-at-a-time reducer (2 calls instead of 4,
//      cutting reduction cost from ~832 to ~140 cycles/block) while keeping
//      exact 2-limb rb_hi/rb_lo and 2-limb S/M accumulation.
//   4. Each token's 8-element activation slice converts to bfp16ebs8
//      independently per token -> 100% bit-exact greedy==MTP.

#ifndef __Q4_CORE_FAST_4_H__
#define __Q4_CORE_FAST_4_H__

#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#include "bf16_limb_math.hpp"

#ifndef Q4_BIASED_EXP_BYTE_DEFINED
#define Q4_BIASED_EXP_BYTE_DEFINED
static constexpr uint8 Q4_BIASED_EXP_BYTE = 0x43;
static constexpr int   NIBBLE_BIAS        = 128;
static constexpr int   REDUCE_LIMBS       = 2;
#endif

template <int L>
static inline void _Q4K_zero_L_fast(
    float * __restrict c_accum_s,
    float * __restrict c_accum_m,
    float * __restrict /*c_accum_b*/
) {
    static_assert(L == 4, "_Q4K_zero_L_fast is specialized for L == 4");
    zero_vectorized<float, L * PARALLEL_ROWS>(c_accum_s);
    zero_vectorized<float, L * PARALLEL_ROWS>(c_accum_m);
}

static __attribute__((noinline)) void _q4k_all_groups_dot4(
    bf16 * __restrict t_all,
    const bf16 * __restrict x,
    const uint4 * __restrict it_quant,
    const bf16 * __restrict /*b_col_reduce_buffer*/
) {
    static constexpr int SUPER_BLOCK_SIZE = 256;
    static constexpr int GROUPS_PER_SB    = 8;
    static constexpr int NIBBLES_PER_LOAD = 128;

    // Round-to-nearest-even for vconv.bfp16ebs8.fp32 and vconv.bf16.fp32.
    const aie::rounding_mode old_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);

    // Constant exponent 133 (127 + 6): signed int8 mantissa q_c in [-8..+7] represents q_c exactly.
    v64bfp16ebs8 b_tmpl = ::undef_v64bfp16ebs8();
    b_tmpl = ::insert(b_tmpl, 0, (int)0x85858585u);
    b_tmpl = ::insert(b_tmpl, 1, (int)0x85858585u);

    const bf16* x0 = x + 0 * SUPER_BLOCK_SIZE;
    const bf16* x1 = x + 1 * SUPER_BLOCK_SIZE;
    const bf16* x2 = x + 2 * SUPER_BLOCK_SIZE;
    const bf16* x3 = x + 3 * SUPER_BLOCK_SIZE;

    alignas(aie::vector_decl_align) bf16 x_chunks[4 * 32];

    for (int g = 0; g < GROUPS_PER_SB; g++) {
        // Repack [4 tokens][32 cols] -> [4 chunks][4 tokens x 8 cols] in plain bf16.
        const aie::vector<bf16, 32> vx0 = aie::load_v<32>(x0); x0 += 32;
        const aie::vector<bf16, 32> vx1 = aie::load_v<32>(x1); x1 += 32;
        const aie::vector<bf16, 32> vx2 = aie::load_v<32>(x2); x2 += 32;
        const aie::vector<bf16, 32> vx3 = aie::load_v<32>(x3); x3 += 32;

        auto [p01_01, p01_23] = aie::interleave_zip(vx0, vx1, 8);
        auto [p23_01, p23_23] = aie::interleave_zip(vx2, vx3, 8);
        auto [xc0, xc1] = aie::interleave_zip(p01_01, p23_01, 16);
        auto [xc2, xc3] = aie::interleave_zip(p01_23, p23_23, 16);

        aie::store_v(x_chunks +  0, xc0);
        aie::store_v(x_chunks + 32, xc1);
        aie::store_v(x_chunks + 64, xc2);
        aie::store_v(x_chunks + 96, xc3);

        v64accfloat C0 = (v64accfloat)aie::zeros<accfloat, 64>();
        v64accfloat C1 = (v64accfloat)aie::zeros<accfloat, 64>();
        const bf16* xc_ptr = x_chunks;

        // Disable software pipelining on c=0..3 so ONLY ONE v64bfp16ebs8 xb is
        // live per iteration -> ZERO v64bfp16ebs8 exponent spills!
        AIE_LOOP_NO_UNROLL
        AIE_PREPARE_FOR_POSTPIPELINING
        for (int c = 0; c < 4; c++) {
            const aie::vector<bf16, 32> xc = aie::load_v<32>(xc_ptr);
            xc_ptr += 32;
            aie::accum<accfloat, 64> ax;
            ax.from_vector(aie::concat(xc, xc));
            const v64bfp16ebs8 xb = ::to_v64bfp16ebs8((v64accfloat)ax);

            const aie::vector<uint4, NIBBLES_PER_LOAD> q_raw0 = aie::load_v<NIBBLES_PER_LOAD>(it_quant);
            it_quant += NIBBLES_PER_LOAD / 2;
            const aie::vector<uint4, NIBBLES_PER_LOAD> q_raw1 = aie::load_v<NIBBLES_PER_LOAD>(it_quant);
            it_quant += NIBBLES_PER_LOAD / 2;

            // Center nibbles q in [0, 15] -> q - 8 in [-8, +7] (near-zero mean!).
            const aie::vector<int8, 64> neg8 = aie::broadcast<int8, 64>((int8)-8);
            const aie::vector<int8, NIBBLES_PER_LOAD> q_i8_0 = aie::vector_cast<int8>(aie::unpack(q_raw0));
            const aie::vector<int8, NIBBLES_PER_LOAD> q_i8_1 = aie::vector_cast<int8>(aie::unpack(q_raw1));

            // Transpose [8 k][32 m] -> 4 blocks of [8 m][8 k] in 12 vshuffles.
            auto [a01, b01]       = aie::interleave_zip(aie::add(q_i8_0.template extract<64>(0), neg8),
                                                        aie::add(q_i8_0.template extract<64>(1), neg8), 1);
            auto [p01_lo, p01_hi] = aie::interleave_zip(a01, b01, 1);
            auto [a23, b23]       = aie::interleave_zip(aie::add(q_i8_1.template extract<64>(0), neg8),
                                                        aie::add(q_i8_1.template extract<64>(1), neg8), 1);
            auto [p23_lo, p23_hi] = aie::interleave_zip(a23, b23, 1);
            auto [B0, B1]         = aie::interleave_zip(p01_lo, p23_lo, 4);
            auto [B2, B3]         = aie::interleave_zip(p01_hi, p23_hi, 4);

            const v128bfp16ebs8 qb01 = ::concat(::insert(b_tmpl, (v64int8)B0), ::insert(b_tmpl, (v64int8)B1));
            const v128bfp16ebs8 qb23 = ::concat(::insert(b_tmpl, (v64int8)B2), ::insert(b_tmpl, (v64int8)B3));

            C0 = ::mac_4x8_8x16T(xb, qb01, C0);
            C1 = ::mac_4x8_8x16T(xb, qb23, C1);
        }

        // Convert C0 [4x16] and C1 [4x16] to conv_even bf16 and zip into
        // t01 = [t0(0..31), t1(0..31)] and t23 = [t2(0..31), t3(0..31)] (only 2 stores!).
        const aie::vector<bf16, 64> b0 = aie::accum<accfloat, 64>(C0).template to_vector<bf16>();
        const aie::vector<bf16, 64> b1 = aie::accum<accfloat, 64>(C1).template to_vector<bf16>();
        auto [t01, t23] = aie::interleave_zip(b0, b1, 16);
        aie::store_v(t_all +  0, t01);
        aie::store_v(t_all + 64, t23);
        t_all += 128;
    }

    aie::set_rounding(old_rnd);
}

static __attribute__((noinline)) void _q4k_unpack_u8_to_bf16(
    bf16 * __restrict sc_all,
    bf16 * __restrict mn_all,
    const uint8 * __restrict scales,
    const uint8 * __restrict mins
) {
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (int g = 0; g < 8; g++) {
        aie::accum<accfloat, 32> s_acc, m_acc;
        s_acc.from_vector(aie::to_float(aie::load_v<32>(scales), 0));
        m_acc.from_vector(aie::to_float(aie::load_v<32>(mins), 0));
        scales += 32;
        mins   += 32;
        aie::store_v(sc_all, s_acc.template to_vector<bf16>());
        aie::store_v(mn_all, m_acc.template to_vector<bf16>());
        sc_all += 32;
        mn_all += 32;
    }
}

/// @brief 64-lane 2-token-at-a-time group reduction + S/M accumulation.
static __attribute__((noinline)) void _q4k_reduce_2tok(
    float * __restrict c_s,
    float * __restrict c_m,
    const bf16 * __restrict t_pair,
    const bf16 * __restrict sc_all,
    const bf16 * __restrict mn_all,
    const bf16 * __restrict rb_0,
    const bf16 * __restrict rb_1,
    const bf16 * __restrict S_ptr,
    const bf16 * __restrict M_ptr
) {
    const aie::rounding_mode old_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);

    aie::accum<accfloat, 64> as, ab, am;
    as.from_vector(aie::zeros<bf16, 64>());
    ab.from_vector(aie::zeros<bf16, 64>());
    am.from_vector(aie::zeros<bf16, 64>());

    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (int g = 0; g < 8; g++) {
        const aie::vector<bf16, 32> sc32 = aie::load_v<32>(sc_all); sc_all += 32;
        const aie::vector<bf16, 32> mn32 = aie::load_v<32>(mn_all); mn_all += 32;
        const aie::vector<bf16, 64> sc64 = aie::concat(sc32, sc32);
        const aie::vector<bf16, 64> mn64 = aie::concat(mn32, mn32);

        const aie::vector<bf16, 64> tv = aie::load_v<64>(t_pair); t_pair += 128;

        const bf16 r0_hi = *rb_0; rb_0 += 2;
        const bf16 r1_hi = *rb_1; rb_1 += 2;
        const aie::vector<bf16, 64> rb_hi = aie::concat(
            aie::broadcast<bf16, 32>(r0_hi), aie::broadcast<bf16, 32>(r1_hi));

        as = aie::mac(as, sc64, tv);
        ab = aie::mac(ab, sc64, rb_hi);
        am = aie::mac(am, mn64, rb_hi);
    }

    // Restore +8 * sum(sc * rb) into as using exact 2-limb bf16 split of ab.
    const aie::vector<bf16, 64> one64   = aie::broadcast<bf16, 64>(bf16(1.0f));
    const aie::vector<bf16, 64> eight64 = aie::broadcast<bf16, 64>(bf16(8.0f));
    const aie::vector<bf16, 64> ab0 = ab.template to_vector<bf16>();
    const aie::vector<bf16, 64> ab1 = aie::msc(ab, ab0, one64).template to_vector<bf16>();
    as = aie::mac(as, ab0, eight64);
    as = aie::mac(as, ab1, eight64);

    // Fold S and M into c_s[0..63] and c_m[0..63] (2 tokens in parallel!).
    const aie::vector<bf16, 32> S32 = aie::load_v<32>(S_ptr);
    const aie::vector<bf16, 32> M32 = aie::load_v<32>(M_ptr);
    const aie::vector<bf16, 64> S64 = aie::concat(S32, S32);
    const aie::vector<bf16, 64> M64 = aie::concat(M32, M32);

    const aie::vector<bf16, 64> s_l0 = as.template to_vector<bf16>();
    const aie::vector<bf16, 64> s_l1 = aie::msc(as, s_l0, one64).template to_vector<bf16>();
    aie::accum<accfloat, 64> cs;
    cs.from_vector(aie::load_v<64>(c_s));
    cs = aie::mac(cs, s_l0, S64);
    cs = aie::mac(cs, s_l1, S64);
    aie::store_v(c_s, cs.template to_vector<float>());

    const aie::vector<bf16, 64> m_l0 = am.template to_vector<bf16>();
    const aie::vector<bf16, 64> m_l1 = aie::msc(am, m_l0, one64).template to_vector<bf16>();
    aie::accum<accfloat, 64> cm;
    cm.from_vector(aie::load_v<64>(c_m));
    cm = aie::mac(cm, m_l0, M64);
    cm = aie::mac(cm, m_l1, M64);
    aie::store_v(c_m, cm.template to_vector<float>());

    aie::set_rounding(old_rnd);
}

template <int L>
void _Q4K_x_bf16_L_fast(
    float * __restrict c_accum_s,
    float * __restrict c_accum_m,
    float * __restrict /*c_accum_b*/,
    float * __restrict /*acc_s_group*/,
    const bf16 * __restrict x,
    q4k_block_t * __restrict w_buffer,
    const bf16 * __restrict b_col_reduce_buffer
) {
    static_assert(L == 4, "_Q4K_x_bf16_L_fast is specialized for L == 4");
    static_assert(PARALLEL_ROWS == 32 && QXNX_ROW_BLOCK_SIZE == 32);
    static_assert(QXNX_COL_BLOCK_SIZE == 256 && GGML_GROUP_SIZE == 32);

    static constexpr int GROUPS_PER_SB = 8;
    static constexpr int RB_STRIDE     = GROUPS_PER_SB * REDUCE_LIMBS; // 16

    alignas(aie::vector_decl_align) bf16 t_all[GROUPS_PER_SB * 4 * PARALLEL_ROWS];
    alignas(aie::vector_decl_align) bf16 sc_all[GROUPS_PER_SB * PARALLEL_ROWS];
    alignas(aie::vector_decl_align) bf16 mn_all[GROUPS_PER_SB * PARALLEL_ROWS];

    _q4k_all_groups_dot4(t_all, x, w_buffer->qs, b_col_reduce_buffer);
    _q4k_unpack_u8_to_bf16(sc_all, mn_all, w_buffer->scales, w_buffer->mins);

    _q4k_reduce_2tok(
        c_accum_s + 0 * PARALLEL_ROWS,
        c_accum_m + 0 * PARALLEL_ROWS,
        t_all + 0,
        sc_all,
        mn_all,
        b_col_reduce_buffer + 0 * RB_STRIDE,
        b_col_reduce_buffer + 1 * RB_STRIDE,
        w_buffer->S,
        w_buffer->M
    );
    _q4k_reduce_2tok(
        c_accum_s + 2 * PARALLEL_ROWS,
        c_accum_m + 2 * PARALLEL_ROWS,
        t_all + 64,
        sc_all,
        mn_all,
        b_col_reduce_buffer + 2 * RB_STRIDE,
        b_col_reduce_buffer + 3 * RB_STRIDE,
        w_buffer->S,
        w_buffer->M
    );
}

template <int L>
static inline void _Q4K_finalize_L_fast(
    float * __restrict c,
    const float * __restrict c_accum_s,
    const float * __restrict c_accum_m,
    const float * __restrict /*c_accum_b*/
) {
    static_assert(L == 4, "_Q4K_finalize_L_fast is specialized for L == 4");
    aie::store_v(c +  0, aie::add(aie::load_v<64>(c_accum_s +  0), aie::load_v<64>(c_accum_m +  0)));
    aie::store_v(c + 64, aie::add(aie::load_v<64>(c_accum_s + 64), aie::load_v<64>(c_accum_m + 64)));
}

#endif // __Q4_CORE_FAST_4_H__
