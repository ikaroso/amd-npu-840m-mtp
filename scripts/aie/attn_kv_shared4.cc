// Copyright (c) 2026 onwx-open-source contributors. Apache-2.0 License.
// 4-token Attention KV core with 1x Shared KV Replay, 4-real-head compact y
// accumulators (16 KiB total for Qwen3.5-9B), and monotonic causal tail masking.
//
// Peano AIE2P codegen notes:
//   - Keep tail zeroing, Y rescaling, and FV MAC in separate noinline helpers so
//     Peano never clobbers loop-carried constants (r6/r10) across branches or
//     sinks vector shuffles / offset registers across if(need_correct).
//   - Use an additive chunk_base += 16 counter instead of j * 16 shift.
//   - Keep attn_fv_mac_compact4 100% branchless with direct fp32 accumulator load.

#include "lut_based_ops.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "mtp_attention_causal_tail.hpp"

typedef float y_acc_dtype;

__attribute__((noinline)) void calculate_l(bf16 *__restrict pS, float *__restrict c, float *__restrict l);

template <unsigned colQ>
__attribute__((noinline)) void rescale_y_compact4(y_acc_dtype *__restrict pY, float *__restrict c);

template <unsigned colQ, unsigned r, unsigned s, unsigned t>
__attribute__((noinline)) void attn_fv_mac_compact4(bf16 *__restrict pS, bf16 *__restrict pV, y_acc_dtype *__restrict pY);

template <unsigned colQ, unsigned r, unsigned s, unsigned t>
__attribute__((noinline)) void attn_fv_mac_packed2(bf16 *__restrict pS, bf16 *__restrict pV, y_acc_dtype *__restrict pY_hi, y_acc_dtype *__restrict pY_lo);

template <unsigned N>
__attribute__((noinline)) void scale_div_compact4(bf16 *a, bf16 *o, float *l);

__attribute__((noinline)) static void zero_v_tail_compact4(bf16 *__restrict v, int visible) {
    if (visible < 8)  zero_attention_tail<8>(v, DH, visible);
    if (visible < 16) zero_attention_tail<8>(v + 8 * DH, DH, visible > 8 ? visible - 8 : 0);
}

constexpr int s_prod_lock = 4;
constexpr int s_cons_lock = 5;
constexpr int v_prod_lock = 2;
constexpr int v_cons_lock = 3;
constexpr int o_prod_lock = 0;
constexpr int o_cons_lock = 1;
constexpr int l_cons_lock = 7;

// In-place fp32 -> bf16 conversion for compact 4-head accumulator (4 * DH floats -> 4 * DH bf16).
template <int N>
__attribute__((noinline)) bf16 *to_bf16_in_place(y_acc_dtype *y) {
    bf16 *out = reinterpret_cast<bf16 *>(y);
    for (int i = 0; i < N; i += 16) {
        aie::accum<accfloat, 16> acc;
        acc.from_vector(aie::load_v<16>(y + i));
        aie::store_v(out + i, acc.template to_vector<bf16>());
    }
    return out;
}

extern "C" {

void attn_kv(
    bf16 *__restrict s_ping,
    bf16 *__restrict s_pong,
    bf16 *__restrict v_ping,
    bf16 *__restrict v_pong,
    bf16 *__restrict o_ping,
    bf16 *__restrict o_pong,
    int* L,
    y_acc_dtype *__restrict y_0,
    y_acc_dtype *__restrict y_1,
    y_acc_dtype *__restrict y_2,
    y_acc_dtype *__restrict y_3
) {
    static_assert(L_TOKENS == 4, "attn_kv_shared4 requires L_TOKENS == 4");
    static_assert(Q_HEADS_PER_GROUP == 4, "compact 4-head y layout requires Q_HEADS_PER_GROUP == 4 (Qwen3.5-9B)");

    y_acc_dtype *const y_bufs[4] = {y_0, y_1, y_2, y_3};
    alignas(aie::vector_decl_align) static float l[4][16] = {};
    alignas(aie::vector_decl_align) static float l_packed[2][16] = {};
    const aie::vector<float, 16> zero = aie::broadcast<float, 16>(0.0f);

    // Peano's CDO loader does not zero .bss; keep ping/pong selectors in .data.
    AIE_PERSIST_ZERO static bool is_v_ping = false;
    AIE_PERSIST_ZERO static bool is_s_ping = false;
    AIE_PERSIST_ZERO static bool is_o_ping = false;

    for (int t = 0; t < 4; t++) {
        zero_vectorized<y_acc_dtype, 4 * DH>(y_bufs[t]);
        aie::store_v(l[t], zero);
    }
    aie::store_v(l_packed[0], zero);
    aie::store_v(l_packed[1], zero);

    _down_lock_acquire(l_cons_lock);
    const int l_max = *reinterpret_cast<volatile int*>(L);
    const int n_chunks = (l_max + 15) >> 4;
    const int n_full = (l_max >= 3) ? ((l_max - 3) >> 4) : 0;

    // Full chunks: 2 packed token pairs per chunk: (t=3, t=2) and (t=1, t=0).
    if (n_full > 0) {
        for (AIE_LOCK_LOOP_CTR j = 0; j < n_full; j++)
        chess_loop_range(1, ) {
            _lock_acquire(v_cons_lock);
            is_v_ping = !is_v_ping;
            bf16 *v = is_v_ping ? v_ping : v_pong;

            // Pair 0: hi = t=3, lo = t=2
            _down_lock_acquire(s_cons_lock);
            is_s_ping = !is_s_ping;
            {
                bf16 *s = is_s_ping ? s_ping : s_pong;
                float *c = (float *)(s + Q_HEADS_PADDED_PER_CU * 16);
                calculate_l(s, c, l_packed[0]);
                rescale_y_compact4<DH / 8>(y_3, c);
                rescale_y_compact4<DH / 8>(y_2, c + 4);
                attn_fv_mac_packed2<DH / 8, GQA_R, GQA_S, GQA_T>(s, v, y_3, y_2);
            }
            _down_lock_release(s_prod_lock);

            // Pair 1: hi = t=1, lo = t=0
            _down_lock_acquire(s_cons_lock);
            is_s_ping = !is_s_ping;
            {
                bf16 *s = is_s_ping ? s_ping : s_pong;
                float *c = (float *)(s + Q_HEADS_PADDED_PER_CU * 16);
                calculate_l(s, c, l_packed[1]);
                rescale_y_compact4<DH / 8>(y_1, c);
                rescale_y_compact4<DH / 8>(y_0, c + 4);
                attn_fv_mac_packed2<DH / 8, GQA_R, GQA_S, GQA_T>(s, v, y_1, y_0);
            }
            _down_lock_release(s_prod_lock);

            _lock_release(v_prod_lock);
        }

        for (int h = 0; h < 4; ++h) {
            l[3][h] = l_packed[0][h];
            l[2][h] = l_packed[0][4 + h];
            l[1][h] = l_packed[1][h];
            l[0][h] = l_packed[1][4 + h];
        }
    }

    int chunk_base = n_full << 4;
    for (AIE_LOCK_LOOP_CTR j = n_full; j < n_chunks; j++)
    chess_loop_range(1, ) {
        _lock_acquire(v_cons_lock);
        is_v_ping = !is_v_ping;
        bf16 *v = is_v_ping ? v_ping : v_pong;

        // Match attn_qk's reverse token order so in-place tail zeroing of V is monotonic.
        for (int t = 3; t >= 0; t--) {
            _down_lock_acquire(s_cons_lock);
            is_s_ping = !is_s_ping;
            bf16 *s = is_s_ping ? s_ping : s_pong;
            float *c = (float *)(s + Q_HEADS_PADDED_PER_CU * 16);

            const int keys = l_max - 3 + t;
            const int visible = keys - chunk_base;
            if (visible > 0) {
                if (visible < 16) zero_v_tail_compact4(v, visible);
                calculate_l(s, c, l[t]);
                rescale_y_compact4<DH / 8>(y_bufs[t], c);
                attn_fv_mac_compact4<DH / 8, GQA_R, GQA_S, GQA_T>(s, v, y_bufs[t]);
            }
            _down_lock_release(s_prod_lock);
        }

        _lock_release(v_prod_lock);
        chunk_base += 16;
    }

    // Emit finished outputs in forward token order (t = 0, 1, 2, 3).
    for (int t = 0; t < 4; t++) {
        bf16 *y_bf16 = to_bf16_in_place<4 * DH>(y_bufs[t]);
        is_o_ping = !is_o_ping;
        bf16 *o = is_o_ping ? o_ping : o_pong;
        _lock_acquire(o_prod_lock);
        scale_div_compact4<4 * DH>(y_bf16, o, l[t]);
        _lock_release(o_cons_lock);
    }
}

} // extern "C"

__attribute__((noinline))
void calculate_l(bf16 *__restrict pS, float *__restrict c, float *__restrict l) {
    using MMUL = aie::mmul<GQA_R, GQA_S, GQA_T, bf16, bf16, accfloat>;
    bf16 *__restrict pS1 = pS;

    aie::vector<bf16, 64> S_up = aie::load_v<64>(pS1);
    pS1 += 64;
    aie::vector<bf16, 64> S_down = aie::load_v<64>(pS1);

    aie::vector<bf16, 32> S10 = aie::filter_even(S_up, 8);
    aie::vector<bf16, 32> S11 = aie::filter_odd(S_up, 8);
    aie::vector<bf16, 32> S20 = aie::filter_even(S_down, 8);
    aie::vector<bf16, 32> S21 = aie::filter_odd(S_down, 8);

    aie::vector<bf16, MMUL::size_A> S0 = aie::concat(S10, S20);
    aie::vector<bf16, MMUL::size_A> S1 = aie::concat(S11, S21);
    aie::vector<bf16, MMUL::size_B> ones = aie::broadcast<bf16, MMUL::size_B>(1);

    MMUL C00(aie::zeros<bf16, MMUL::size_C>());
    C00.mac(S0, ones);
    C00.mac(S1, ones);

    aie::vector<float, MMUL::size_C> sumf = C00.template to_vector<float>();
    auto sum03 = aie::filter_even(sumf, 4);
    auto sum02 = aie::filter_even(sum03, 2);
    auto sum01 = aie::filter_even(sum02, 1);
    auto sum00 = aie::concat(sum01, sum01);
    aie::accum<accfloat, 16> sum;
    sum.from_vector(sum00);

    aie::vector<float, 8> c_float32 = aie::load_v<8>(c);
    aie::vector<float, 16> c_in = aie::concat(c_float32, c_float32);

    aie::vector<float, 8> l_float32 = aie::load_v<8>(l);
    aie::vector<float, 16> l_in = aie::concat(l_float32, l_float32);

    aie::accum<accfloat, 16> l_out = mac_elem_16_accuracy_safe(l_in, c_in, sum, 0, 0, 0);
    aie::store_v(l, l_out.template to_vector<float>());
}

// Rescale compact 4-head Y accumulator by softmax correction factors c[0..3].
// Isolated in its own noinline function so no S0/S1 vectors are live across the branch.
template <unsigned colQ>
__attribute__((noinline))
void rescale_y_compact4(y_acc_dtype *__restrict pY, float *__restrict c) {
    const float c0 = c[0];
    const float c1 = c[1];
    const float c2 = c[2];
    const float c3 = c[3];
    if (c0 == 1.0f && c1 == 1.0f && c2 == 1.0f && c3 == 1.0f) {
        return;
    }
    aie::vector<y_acc_dtype, 32> CORRECT = aie::concat(
        aie::broadcast<float, 8>(c0), aie::broadcast<float, 8>(c1),
        aie::broadcast<float, 8>(c2), aie::broadcast<float, 8>(c3));
    for (unsigned j = 0; j < colQ; j += 1) {
        y_acc_dtype *__restrict pYc = pY + j * 32;
        aie::store_v(pYc, aie::mul(CORRECT, aie::load_v<32>(pYc)).template to_vector<y_acc_dtype>());
    }
}

// Branchless compact 4-head FV MAC: Y += S @ V in exact fp32 accumulator lanes.
template <unsigned colQ, unsigned r, unsigned s, unsigned t>
__attribute__((noinline))
void attn_fv_mac_compact4(bf16 *__restrict pS, bf16 *__restrict pV, y_acc_dtype *__restrict pY) {
    using MMUL = aie::mmul<r, s, t, bf16, bf16, accfloat>;

    aie::vector<bf16, 64> S_up = aie::load_v<64>(pS);
    aie::vector<bf16, 64> S_down = aie::load_v<64>(pS + 64);
    aie::vector<bf16, MMUL::size_A> S0 = aie::concat(aie::filter_even(S_up, 8), aie::filter_even(S_down, 8));
    aie::vector<bf16, MMUL::size_A> S1 = aie::concat(aie::filter_odd(S_up, 8), aie::filter_odd(S_down, 8));

    const aie::accum<accfloat, 32> z32 = aie::zeros<accfloat, 32>();
    for (unsigned j = 0; j < colQ; j += 1) {
        y_acc_dtype *__restrict pYc = pY + j * 32;
        bf16 *__restrict pVc = pV + j * MMUL::size_B;
        aie::accum<accfloat, 32> y_lo(aie::load_v<32>(pYc));
        MMUL Y(aie::concat(y_lo, z32));
        Y.mac(S0, aie::load_v<MMUL::size_B>(pVc));
        Y.mac(S1, aie::load_v<MMUL::size_B>(pVc + MMUL::size_B * colQ));
        aie::store_v(pYc, Y.template to_vector<y_acc_dtype>().template extract<32>(0));
    }
}

// Branchless 2-token packed FV MAC: updates both pY_hi (rows 0..3) and pY_lo (rows 4..7)
// in a single 8x8x8 MMUL pass over V.
template <unsigned colQ, unsigned r, unsigned s, unsigned t>
__attribute__((noinline))
void attn_fv_mac_packed2(bf16 *__restrict pS, bf16 *__restrict pV,
                         y_acc_dtype *__restrict pY_hi, y_acc_dtype *__restrict pY_lo) {
    using MMUL = aie::mmul<r, s, t, bf16, bf16, accfloat>;

    aie::vector<bf16, 64> S_up = aie::load_v<64>(pS);
    aie::vector<bf16, 64> S_down = aie::load_v<64>(pS + 64);
    aie::vector<bf16, MMUL::size_A> S0 = aie::concat(aie::filter_even(S_up, 8), aie::filter_even(S_down, 8));
    aie::vector<bf16, MMUL::size_A> S1 = aie::concat(aie::filter_odd(S_up, 8), aie::filter_odd(S_down, 8));

    for (unsigned j = 0; j < colQ; j += 1) {
        y_acc_dtype *__restrict pYh = pY_hi + j * 32;
        y_acc_dtype *__restrict pYl = pY_lo + j * 32;
        bf16 *__restrict pVc = pV + j * MMUL::size_B;
        aie::accum<accfloat, 32> y_hi(aie::load_v<32>(pYh));
        aie::accum<accfloat, 32> y_lo(aie::load_v<32>(pYl));
        MMUL Y(aie::concat(y_hi, y_lo));
        Y.mac(S0, aie::load_v<MMUL::size_B>(pVc));
        Y.mac(S1, aie::load_v<MMUL::size_B>(pVc + MMUL::size_B * colQ));
        aie::vector<y_acc_dtype, 64> y_out = Y.template to_vector<y_acc_dtype>();
        aie::store_v(pYh, y_out.template extract<32>(0));
        aie::store_v(pYl, y_out.template extract<32>(1));
    }
}

// Compact 4-head scale_div: reads [dim_block][4 heads][8 dims] (32 bf16 per block)
// and writes [dim_block][4 heads][8 dims] directly into o (matching o_out_order!).
template <unsigned N>
__attribute__((noinline))
void scale_div_compact4(bf16 *a, bf16 *o, float *l) {
    constexpr int vec_factor = 32;
    bf16 *pA1 = a;
    bf16 *pO1 = o;
    aie::vector<bf16, 32> L = aie::concat(
        aie::broadcast<bf16, 8>((bf16)getInvBf16(l[0])),
        aie::broadcast<bf16, 8>((bf16)getInvBf16(l[1])),
        aie::broadcast<bf16, 8>((bf16)getInvBf16(l[2])),
        aie::broadcast<bf16, 8>((bf16)getInvBf16(l[3])));

    for (int d = 0; d < N / vec_factor; d++) {
        aie::vector<bf16, 32> A0 = aie::load_v<32>(pA1);
        aie::accum<accfloat, 32> AL = aie::mul(A0, L);
        aie::store_v(pO1, AL.template to_vector<bf16>());
        pA1 += 32;
        pO1 += 32;
    }
}
