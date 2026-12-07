// Copyright (c) 2026 onwx-open-source contributors. Apache-2.0 License.
// 4-token Attention QK core with 1x Shared KV Replay and monotonic causal tail masking.
//
// Reads the entire KV cache ONCE per pass (n_chunks chunks) and scores all
// L_TOKENS = 4 query rows against each K chunk in reverse token order
// (t = 3, 2, 1, 0). Because valid_3 >= valid_2 >= valid_1 >= valid_0,
// zero_attention_tail<16>() masks out invisible tail K rows in place without
// ever clobbering a key visible to a later token in the same chunk loop.

#include "lut_based_ops.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "mtp_attention_causal_tail.hpp"

inline aie::vector<bf16, 16> update(bf16* m, float* c, aie::vector<bf16, 16>& out, aie::mask<16>& mask);
template <unsigned colQ, unsigned r, unsigned s, unsigned t>
__attribute__((noinline))
void _attn_qk(bf16 *__restrict pQ, bf16 *__restrict pK, bf16 *__restrict pY, bf16 *__restrict m, float *__restrict c, aie::mask<16>& mask);
template <unsigned colQ, unsigned r, unsigned s, unsigned t>
__attribute__((noinline))
void _attn_qk_packed2(bf16 *__restrict pQ, bf16 *__restrict pK, bf16 *__restrict pY, bf16 *__restrict m_hi, bf16 *__restrict m_lo, float *__restrict c);

__attribute__((noinline)) static void zero_k_tail_compact4(bf16 *__restrict k, int valid) {
    zero_attention_tail<16>(k, DH, valid);
}

// Pack 4 real Q heads from src_lo (rows 0..3) into the unused bottom 4 padded rows
// (rows 4..7) of dst_hi across all DH/8 = 32 8x8 blocks. Leaves src_lo untouched
// and leaves dst_hi's top 4 rows untouched so tail chunks remain bit-identical.
__attribute__((noinline)) static void pack_q_pair_compact4(bf16 *__restrict dst_hi, const bf16 *__restrict src_lo) {
    for (int i = 0; i < DH / 8; ++i) {
        aie::store_v(dst_hi + i * 64 + 32, aie::load_v<32>(src_lo + i * 64));
    }
}

constexpr int q_prod_lock = 0;
constexpr int q_cons_lock = 1;
constexpr int k_prod_lock = 2;
constexpr int k_cons_lock = 3;
constexpr int s_prod_lock = 4;
constexpr int s_cons_lock = 5;
constexpr int l_cons_lock = 7;

extern "C" {

void attn_qk(
    bf16 *__restrict q_0,
    bf16 *__restrict q_1,
    bf16 *__restrict q_2,
    bf16 *__restrict q_3,
    bf16 *__restrict k_ping,
    bf16 *__restrict k_pong,
    bf16 *__restrict s_ping,
    bf16 *__restrict s_pong,
    int* L
) {
    static_assert(L_TOKENS == 4, "attn_qk_shared4 requires L_TOKENS == 4");
    bf16 *const q_bufs[4] = {q_0, q_1, q_2, q_3};

    // Peano's CDO loader does not zero .bss; keep ping/pong selectors in .data.
    AIE_PERSIST_ZERO static bool is_k_ping = false;
    AIE_PERSIST_ZERO static bool is_s_ping = false;
    alignas(aie::vector_decl_align) static bf16 m[4][16] = {};
    alignas(aie::vector_decl_align) static float c_local[8] = {};

    // Wait for all 4 tokens' Q rows to arrive from RoPE before starting KV replay.
    {
        const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
        for (int t = 0; t < 4; t++) {
            _lock_acquire(q_cons_lock);
            aie::store_v(m[t], neg_inf);
        }
    }

    const int l_max = *reinterpret_cast<volatile int*>(L);
    const int n_chunks = (l_max + 15) >> 4;
    const int n_full = (l_max >= 3) ? ((l_max - 3) >> 4) : 0;
    _lock_release(l_cons_lock);

    if (n_full > 0) {
        pack_q_pair_compact4(q_3, q_2);
        pack_q_pair_compact4(q_1, q_0);

        // Full chunks: all 4 tokens see all 16 keys (unmasked), so pack 2 tokens per
        // 8x8x8 MMUL: pair 0 = (t=3, t=2) in q_3, pair 1 = (t=1, t=0) in q_1.
        // Cuts QK MMUL cycles, softmax exp LUT calls, and s-buffer handoffs in half!
        for (AIE_LOCK_LOOP_CTR j = 0; j < n_full; j++)
        chess_loop_range(1, ) {
            _lock_acquire(k_cons_lock);
            is_k_ping = !is_k_ping;
            bf16 *k = is_k_ping ? k_ping : k_pong;

            // Pair 0: hi = t=3, lo = t=2
            _lock_acquire(s_prod_lock);
            is_s_ping = !is_s_ping;
            {
                bf16 *s = is_s_ping ? s_ping : s_pong;
                float *c = (float *)(s + Q_HEADS_PADDED_PER_CU * 16);
                _attn_qk_packed2<DH / 8, GQA_R, GQA_S, GQA_T>(q_3, k, s, m[3], m[2], c_local);
                aie::store_v(c, aie::load_v<8>(c_local));
            }
            _lock_release(s_cons_lock);

            // Pair 1: hi = t=1, lo = t=0
            _lock_acquire(s_prod_lock);
            is_s_ping = !is_s_ping;
            {
                bf16 *s = is_s_ping ? s_ping : s_pong;
                float *c = (float *)(s + Q_HEADS_PADDED_PER_CU * 16);
                _attn_qk_packed2<DH / 8, GQA_R, GQA_S, GQA_T>(q_1, k, s, m[1], m[0], c_local);
                aie::store_v(c, aie::load_v<8>(c_local));
            }
            _lock_release(s_cons_lock);

            _lock_release(k_prod_lock);
        }
    }

    // Tail chunks (at most 2 chunks): per-token causal masking in reverse token order
    // so in-place tail zeroing of K is strictly monotonic.
    alignas(aie::vector_decl_align) static const int idx_data[16] = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
    };
    int chunk_base = n_full << 4;
    for (AIE_LOCK_LOOP_CTR j = n_full; j < n_chunks; j++)
    chess_loop_range(1, ) {
        _lock_acquire(k_cons_lock);
        is_k_ping = !is_k_ping;
        bf16 *k = is_k_ping ? k_ping : k_pong;

        for (int t = 3; t >= 0; t--) {
            _lock_acquire(s_prod_lock);
            is_s_ping = !is_s_ping;
            bf16 *s = is_s_ping ? s_ping : s_pong;
            float *c = (float *)(s + Q_HEADS_PADDED_PER_CU * 16);

            const int keys = l_max - 3 + t;
            const int rem = keys - chunk_base;
            const int valid = (rem > 16) ? 16 : ((rem > 0) ? rem : 0);

            if (valid > 0) {
                if (valid < 16) zero_k_tail_compact4(k, valid);
                aie::mask<16> mask = aie::le(aie::load_v<16>(idx_data), valid);
                _attn_qk<DH / 8, GQA_R, GQA_S, GQA_T>(q_bufs[t], k, s, m[t], c_local, mask);
                aie::store_v(c, aie::load_v<8>(c_local));
            }
            // When valid == 0, attn_kv skips this (j, t) without reading s/c.
            _lock_release(s_cons_lock);
        }

        _lock_release(k_prod_lock);
        chunk_base += 16;
    }

    for (int t = 0; t < 4; t++) {
        _lock_release(q_prod_lock);
    }
}

} // extern "C"

inline aie::vector<bf16, 16> update(bf16* m, float* c, aie::vector<bf16, 16>& out, aie::mask<16>& mask) {
    aie::vector<bf16, 16> masked_vm = aie::select((bf16)(-0x1.FEp127f), out, mask);
    bf16 vm = aie::reduce_max(masked_vm);
    bf16 vmax = aie::max(vm, (bf16)*m);
    aie::vector<bf16, 16> Vecsub = aie::sub(out, vmax);

    constexpr int min_clamp = -87.0f;
    constexpr int max_clamp = 88.0f;
    aie::vector<bf16, 16> min_value = aie::broadcast<bf16, 16>(min_clamp);
    aie::vector<bf16, 16> max_value = aie::broadcast<bf16, 16>(max_clamp);

    aie::vector<bf16, 16> Vec = aie::clamp(Vecsub, min_value, max_value);
    aie::accum<accfloat, 16> Outvec = getExpBf16(Vec);
    Vec = Outvec.template to_vector<bf16>(0);
    Vec = aie::select((bf16)0, Vec, mask);

    bf16 correct = aie::sub((bf16)*m, vmax);
    aie::vector<bf16, 16> correct_vec = aie::broadcast<bf16, 16>(correct);
    correct_vec = aie::clamp(correct_vec, min_value, max_value);
    aie::accum<accfloat, 16> correct_acc = getExpBf16(correct_vec);
    aie::vector<float, 16> correct_float = correct_acc.template to_vector<float>();

    *m = (float)vmax;
    *c = (float)correct_float.get(0);
    return Vec;
}

template <unsigned colQ, unsigned r, unsigned s, unsigned t>
void _attn_qk(bf16 *__restrict pQ, bf16 *__restrict pK, bfloat16 *__restrict pY, bf16 *__restrict m, float *__restrict c, aie::mask<16>& mask) {
    using MMUL = aie::mmul<r, s, t, bf16, bf16, accfloat>;

    bfloat16 *__restrict pY1 = pY;
    bf16 *__restrict pK1 = pK;
    bf16 *__restrict pK2 = pK + 1 * MMUL::size_B;
    {
        bf16 *__restrict pQ1 = pQ;
        aie::vector<bf16, MMUL::size_A> A0 = aie::load_v<MMUL::size_A>(pQ1);
        pQ1 += MMUL::size_A;
        aie::vector<bf16, MMUL::size_B> B00 = aie::load_v<MMUL::size_B>(pK1);
        aie::vector<bf16, MMUL::size_B> B0 = aie::transpose(B00, 8, 8);
        pK1 += MMUL::size_B * 2;
        aie::vector<bf16, MMUL::size_B> B01 = aie::load_v<MMUL::size_B>(pK2);
        aie::vector<bf16, MMUL::size_B> B1 = aie::transpose(B01, 8, 8);
        pK2 += MMUL::size_B * 2;

        aie::vector<bf16, MMUL::size_C> acc_C00 = aie::zeros<bf16, MMUL::size_C>();
        aie::vector<bf16, MMUL::size_C> acc_C01 = aie::zeros<bf16, MMUL::size_C>();

        MMUL C00(acc_C00);
        MMUL C01(acc_C01);

        C00.mac(A0, B0);
        C01.mac(A0, B1);

        for (unsigned i = 1; i < colQ; ++i)
        chess_prepare_for_pipelining chess_loop_range(7, ) {
            A0 = aie::load_v<MMUL::size_A>(pQ1);
            pQ1 += MMUL::size_A;

            B00 = aie::load_v<MMUL::size_B>(pK1);
            B0 = aie::transpose(B00, 8, 8);
            pK1 += MMUL::size_B * 2;
            B01 = aie::load_v<MMUL::size_B>(pK2);
            B1 = aie::transpose(B01, 8, 8);
            pK2 += MMUL::size_B * 2;

            C00.mac(A0, B0);
            C01.mac(A0, B1);
        }
        auto mout0 = aie::interleave_zip(C00.template to_vector<bf16>(), C01.template to_vector<bf16>(), 8);

        aie::vector<bf16, 64> mout2 = aie::mul(mout0.first, (bf16)ATTN_SCALE).template to_vector<bf16>(0);
        aie::vector<bf16, 64> mout3 = aie::mul(mout0.second, (bf16)ATTN_SCALE).template to_vector<bf16>(0);

        aie::vector<bf16, 16> out[8];
        out[0] = mout2.extract<16>(0);
        out[1] = mout2.extract<16>(1);
        out[2] = mout2.extract<16>(2);
        out[3] = mout2.extract<16>(3);
        out[4] = mout3.extract<16>(0);
        out[5] = mout3.extract<16>(1);
        out[6] = mout3.extract<16>(2);
        out[7] = mout3.extract<16>(3);

        for (int h = 0; h < Q_HEADS_PER_CU; h++) {
            aie::vector<bf16, 16> vec = update(m + h, c + h, out[h], mask);
            aie::store_v(pY1, vec);
            pY1 += 16;
        }
        // Zero padded score rows (heads Q_HEADS_PER_CU..7) so attn_kv's mmul sees clean zeros.
        const aie::vector<bf16, 16> zero16 = aie::zeros<bf16, 16>();
        for (int h = Q_HEADS_PER_CU; h < Q_HEADS_PADDED_PER_CU; h++) {
            aie::store_v(pY1, zero16);
            c[h] = 1.0f;
            pY1 += 16;
        }
    }
}

template <unsigned colQ, unsigned r, unsigned s, unsigned t>
void _attn_qk_packed2(
    bf16 *__restrict pQ,
    bf16 *__restrict pK,
    bfloat16 *__restrict pY,
    bf16 *__restrict m_hi,
    bf16 *__restrict m_lo,
    float *__restrict c
) {
    using MMUL = aie::mmul<r, s, t, bf16, bf16, accfloat>;

    bfloat16 *__restrict pY1 = pY;
    bf16 *__restrict pK1 = pK;
    bf16 *__restrict pK2 = pK + 1 * MMUL::size_B;
    bf16 *__restrict pQ1 = pQ;

    aie::vector<bf16, MMUL::size_A> A0 = aie::load_v<MMUL::size_A>(pQ1);
    pQ1 += MMUL::size_A;
    aie::vector<bf16, MMUL::size_B> B00 = aie::load_v<MMUL::size_B>(pK1);
    aie::vector<bf16, MMUL::size_B> B0 = aie::transpose(B00, 8, 8);
    pK1 += MMUL::size_B * 2;
    aie::vector<bf16, MMUL::size_B> B01 = aie::load_v<MMUL::size_B>(pK2);
    aie::vector<bf16, MMUL::size_B> B1 = aie::transpose(B01, 8, 8);
    pK2 += MMUL::size_B * 2;

    aie::vector<bf16, MMUL::size_C> acc_C00 = aie::zeros<bf16, MMUL::size_C>();
    aie::vector<bf16, MMUL::size_C> acc_C01 = aie::zeros<bf16, MMUL::size_C>();

    MMUL C00(acc_C00);
    MMUL C01(acc_C01);

    C00.mac(A0, B0);
    C01.mac(A0, B1);

    for (unsigned i = 1; i < colQ; ++i)
    chess_prepare_for_pipelining chess_loop_range(7, ) {
        A0 = aie::load_v<MMUL::size_A>(pQ1);
        pQ1 += MMUL::size_A;

        B00 = aie::load_v<MMUL::size_B>(pK1);
        B0 = aie::transpose(B00, 8, 8);
        pK1 += MMUL::size_B * 2;
        B01 = aie::load_v<MMUL::size_B>(pK2);
        B1 = aie::transpose(B01, 8, 8);
        pK2 += MMUL::size_B * 2;

        C00.mac(A0, B0);
        C01.mac(A0, B1);
    }

    auto mout0 = aie::interleave_zip(C00.template to_vector<bf16>(), C01.template to_vector<bf16>(), 8);
    aie::vector<bf16, 64> mout2 = aie::mul(mout0.first, (bf16)ATTN_SCALE).template to_vector<bf16>(0);
    aie::vector<bf16, 64> mout3 = aie::mul(mout0.second, (bf16)ATTN_SCALE).template to_vector<bf16>(0);

    aie::vector<bf16, 16> out[8];
    out[0] = mout2.extract<16>(0);
    out[1] = mout2.extract<16>(1);
    out[2] = mout2.extract<16>(2);
    out[3] = mout2.extract<16>(3);
    out[4] = mout3.extract<16>(0);
    out[5] = mout3.extract<16>(1);
    out[6] = mout3.extract<16>(2);
    out[7] = mout3.extract<16>(3);

    constexpr int min_clamp = -87.0f;
    constexpr int max_clamp = 88.0f;
    const aie::vector<bf16, 16> min_value = aie::broadcast<bf16, 16>(min_clamp);
    const aie::vector<bf16, 16> max_value = aie::broadcast<bf16, 16>(max_clamp);
    aie::vector<bf16, 16> corr_vec = aie::zeros<bf16, 16>();

    for (int h = 0; h < 4; ++h) {
        bf16 m_old = m_hi[h];
        bf16 vm = aie::reduce_max(out[h]);
        bf16 vmax = aie::max(vm, m_old);
        aie::vector<bf16, 16> vec = aie::clamp(aie::sub(out[h], vmax), min_value, max_value);
        aie::accum<accfloat, 16> exp_acc = getExpBf16(vec);
        aie::store_v(pY1, exp_acc.to_vector<bf16>(0));
        pY1 += 16;
        m_hi[h] = vmax;
        corr_vec.set(aie::sub(m_old, vmax), h);
    }
    for (int h = 0; h < 4; ++h) {
        bf16 m_old = m_lo[h];
        bf16 vm = aie::reduce_max(out[4 + h]);
        bf16 vmax = aie::max(vm, m_old);
        aie::vector<bf16, 16> vec = aie::clamp(aie::sub(out[4 + h], vmax), min_value, max_value);
        aie::accum<accfloat, 16> exp_acc = getExpBf16(vec);
        aie::store_v(pY1, exp_acc.to_vector<bf16>(0));
        pY1 += 16;
        m_lo[h] = vmax;
        corr_vec.set(aie::sub(m_old, vmax), 4 + h);
    }

    // Batch all 8 softmax rescaling factors c[0..7] into ONE getExpBf16 LUT call!
    corr_vec = aie::clamp(corr_vec, min_value, max_value);
    aie::accum<accfloat, 16> corr_acc = getExpBf16(corr_vec);
    aie::vector<float, 16> corr_f = corr_acc.to_vector<float>();
    aie::store_v(c, corr_f.extract<8>(0));
}
