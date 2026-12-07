// Copyright (c) 2026 onwx-open-source contributors. Apache-2.0 License.
// Unified 4-row Q4_K LM Head kernel with runtime n_rounds RTP.
//
// Serves BOTH:
//   - Verify mode (n_rounds = 244, full 248,320 vocab, 4 tokens in ~10.5 ms)
//   - Draft mode  (n_rounds = 32,  top 32,768 vocab at offset 0, ~1.5 ms)
//
// Uses _Q4K_x_bf16_L_fast<4> (byte-placed biased bf16 + 64-lane dual-token vmac.f)
// and caches per-group 2-limb sums of (x * norm_w) on round 0 for all subsequent rounds.

#include <aie_api/aie.hpp>
#include "common.h"
#include "aie_kernel_utils.h"
#include "q8_core.h"
#include "flm_rsqrt.h"

#if !defined(__chess__) && !defined(AIE_FSUB)
extern "C" float __subsf3(float, float);
#define AIE_FSUB(a, b) __subsf3((a), (b))
#endif

typedef struct {
    uint8 scales[QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE];
    uint8 mins[QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE];
    uint4 qs[QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE / 2];
    bf16 S[QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE / 256];
    bf16 M[QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE / 256];
} q4k_block_t;

#include "q4_core_fast_4.h"

constexpr int MODEL_DIM        = 4096;
constexpr int L                = 4;
constexpr int X_LANES          = L + 1; // 4 token rows + model.norm.weight
constexpr int K_BLOCKS         = MODEL_DIM / QXNX_COL_BLOCK_SIZE; // 16
constexpr int GROUPS_PER_BLOCK = QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE; // 8

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;

static inline void accumulate_ss_4(aie::accum<accfloat, 16>* ss, const bf16* x) {
    constexpr int F = QXNX_COL_BLOCK_SIZE / 16;
    AIE_LOOP_UNROLL_FULL
    for (int t = 0; t < L; t++) {
        const bf16* it = x + t * QXNX_COL_BLOCK_SIZE;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(F, F)
        for (int i = 0; i < F; i++)
            ss[t] = aie::mac_square(ss[t], aie::load_v<16>(it + i * 16));
    }
}

/// Multiply each token's 256-wide block by lane 4 (model.norm.weight) into xw[4][256].
static inline void apply_norm_w_4(bf16 * __restrict xw, const bf16 * __restrict x_in) {
    const bf16* nw = x_in + L * QXNX_COL_BLOCK_SIZE;
    constexpr int V = 32;
    constexpr int F = QXNX_COL_BLOCK_SIZE / V;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(F, F)
    for (int i = 0; i < F; i++) {
        const int off = i * V;
        aie::vector<bf16, V> nw_v = aie::load_v<V>(nw + off);
        AIE_LOOP_UNROLL_FULL
        for (int t = 0; t < L; t++) {
            aie::accum<accfloat, V> prod = aie::mul(aie::load_v<V>(x_in + t * QXNX_COL_BLOCK_SIZE + off), nw_v);
            aie::store_v(xw + t * QXNX_COL_BLOCK_SIZE + off, prod.template to_vector<bf16>());
        }
    }
}

/// Compute 2-limb group sums of xw[4][256] once on round 0 for K-block k.
static inline void compute_reduce_4(bf16 * __restrict dst, const bf16 * __restrict xw) {
    for (int t = 0; t < L; t++) {
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_UNROLL_FULL
        for (int g = 0; g < GROUPS_PER_BLOCK; g++) {
            aie::accum<accfloat, GGML_GROUP_SIZE> x_acc;
            x_acc.from_vector(aie::load_v<GGML_GROUP_SIZE>(xw + t * QXNX_COL_BLOCK_SIZE + g * GGML_GROUP_SIZE));
            float sum = aie::reduce_add(x_acc.template to_vector<float>());
            bf16 hi = bf16(sum);
            bf16* p = dst + (t * GROUPS_PER_BLOCK + g) * REDUCE_LIMBS;
            p[0] = hi;
            p[1] = bf16(AIE_FSUB(sum, float(hi)));
        }
    }
}

static inline void copy_y_scaled_4(bf16 * __restrict y, const float * __restrict y_acc, const float * __restrict scale) {
    AIE_LOOP_UNROLL_FULL
    for (int t = 0; t < L; t++) {
        for (int i = 0; i < QXNX_ROW_BLOCK_SIZE / 16; i++) {
            aie::vector<float, 16> y_vec = aie::load_v<16>(y_acc + t * QXNX_ROW_BLOCK_SIZE + i * 16);
            aie::vector<bf16, 16> o_vec = aie::mul(y_vec, scale[t]);
            aie::store_v(y + t * QXNX_ROW_BLOCK_SIZE + i * 16, o_vec);
        }
    }
}

// Static scratch in tile SRAM (total ~4.5 KiB — leaves ~40 KiB free on tile!).
alignas(aie::vector_decl_align) static float c_accum_s[L * QXNX_ROW_BLOCK_SIZE];
alignas(aie::vector_decl_align) static float c_accum_m[L * QXNX_ROW_BLOCK_SIZE];
alignas(aie::vector_decl_align) static float c_accum_b[L * QXNX_ROW_BLOCK_SIZE];
alignas(aie::vector_decl_align) static float acc_s_group[L * QXNX_ROW_BLOCK_SIZE];
alignas(aie::vector_decl_align) static float y_acc[L * QXNX_ROW_BLOCK_SIZE];
alignas(aie::vector_decl_align) static bf16  xw_buf[L * QXNX_COL_BLOCK_SIZE];
// 16 K-blocks * 4 tokens * 8 groups * 2 limbs = 1024 bf16 = 2 KiB
alignas(aie::vector_decl_align) static bf16  b_col_reduce_cache[K_BLOCKS * L * GROUPS_PER_BLOCK * REDUCE_LIMBS];

extern "C" {
void qmm(
    bf16* y_ping, bf16* y_pong,
    q4k_block_t* w_ping, q4k_block_t* w_pong,
    bf16* x_ping, bf16* x_pong,
    int* rtp_rounds
) {
#if !defined(__chess__)
    __attribute__((section(".data")))
#endif
    static bool is_y_ping = false;
#if !defined(__chess__)
    __attribute__((section(".data")))
#endif
    static bool is_w_ping = false;
#if !defined(__chess__)
    __attribute__((section(".data")))
#endif
    static bool is_x_ping = false;

    alignas(aie::vector_decl_align) aie::accum<accfloat, 16> ss[L];
    float scale[L];
    AIE_LOOP_UNROLL_FULL
    for (int t = 0; t < L; t++) {
        ss[t].from_vector(aie::broadcast<float, 16>(0.0f));
        scale[t] = 1.0f;
    }

    constexpr float ONE_OVER_D = 1.0f / (float)MODEL_DIM;
    constexpr float RMS_EPS    = 1e-6f;
    constexpr int   REDUCE_STRIDE = L * GROUPS_PER_BLOCK * REDUCE_LIMBS;

    int n_rounds = 244;

    for (int r = 0; r < n_rounds; r++) {
        _Q4K_zero_L_fast<L>(c_accum_s, c_accum_m, c_accum_b);

        for (int k = 0; k < K_BLOCKS; k++) {
            _lock_acquire(x_cons_lock);
            is_x_ping = !is_x_ping;
            bf16* x_using = is_x_ping ? x_ping : x_pong;

            // Read RTP_ROUNDS ONLY AFTER x_cons_lock arrives for round 0, block 0
            // so the host's pre-dispatch write32 is guaranteed visible.
            if (r == 0 && k == 0) {
                n_rounds = *reinterpret_cast<volatile int*>(rtp_rounds);
            }

            if (r == 0) accumulate_ss_4(ss, x_using);
            apply_norm_w_4(xw_buf, x_using);
            _lock_release(x_prod_lock);

            bf16* reduce_ptr = b_col_reduce_cache + k * REDUCE_STRIDE;
            if (r == 0) compute_reduce_4(reduce_ptr, xw_buf);

            _lock_acquire(w_cons_lock);
            is_w_ping = !is_w_ping;
            q4k_block_t* w_using = is_w_ping ? w_ping : w_pong;

            _Q4K_x_bf16_L_fast<L>(c_accum_s, c_accum_m, c_accum_b, acc_s_group,
                                  xw_buf, w_using, reduce_ptr);

            _lock_release(w_prod_lock);
        }

        _Q4K_finalize_L_fast<L>(y_acc, c_accum_s, c_accum_m, c_accum_b);

        if (r == 0) {
            AIE_LOOP_UNROLL_FULL
            for (int t = 0; t < L; t++) {
                const float ms = AIE_FMUL(aie::reduce_add(ss[t].template to_vector<float>()), ONE_OVER_D);
                scale[t] = flm_rsqrt(AIE_FADD(ms, RMS_EPS));
            }
        }

        _lock_acquire(y_prod_lock);
        is_y_ping = !is_y_ping;
        bf16* y_using = is_y_ping ? y_ping : y_pong;
        copy_y_scaled_4(y_using, y_acc, scale);
        _lock_release(y_cons_lock);
    }
}
} // extern "C"
