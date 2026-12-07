// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Modified for 4-token speculative verify with 3-limb conv_even FP32 arithmetic
// and per-token S_out ping-pong writeback on MM2S ch1 for bit-exact NPU state.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>

#include <aie_api/aie.hpp>
#include "model_spec.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "bf16_limb_math.hpp"

constexpr int CT_S_IN_prod_lock    = 0;
constexpr int CT_S_IN_con_lock     = 1;

constexpr int CT_Q_prod_lock       = 2;
constexpr int CT_Q_con_lock        = 3;

constexpr int CT_K_prod_lock       = 4;
constexpr int CT_K_con_lock        = 5;

constexpr int CT_V_prod_lock       = 6;
constexpr int CT_V_con_lock        = 7;

constexpr int CT_S_O_out_prod_lock = 8;
constexpr int CT_S_OUT_prod_lock   = 9;
constexpr int CT_S_OUT_con_lock    = 10;
constexpr int CT_S_O_out_con_lock  = 11;

template<typename T>
static inline T* determine_ping_pong_buffer(
    T* ping_buffer, T* pong_buffer,
    int* ping_pong_flag
) {
    if (*ping_pong_flag == 0) {
        *ping_pong_flag = 1;
        return ping_buffer;
    } else {
        *ping_pong_flag = 0;
        return pong_buffer;
    }
}

extern "C" {

    constexpr int dK = L_Q_HEAD_DIM;
    constexpr int dV = L_V_HEAD_DIM;
    constexpr int dQ = L_Q_HEAD_DIM;
    constexpr int V_chunk = dV / 4;

    static_assert((L_TOKENS & 1) == 0, "S_out ping-pong requires even L_TOKENS");

    void gate_delta_net_decode_128_128_128_32(
        float* S_in_chunk,
        float* S_out_ping,
        float* S_out_pong,
        bfloat16* Q_ping, bfloat16* Q_pong,
        bfloat16* K_ping, bfloat16* K_pong,
        bfloat16* V_ping, bfloat16* V_pong,
        bfloat16* out_vec,
        int chunk_idx,
        int* ping_pong_flag
    ) {
        aie::set_rounding(aie::rounding_mode::conv_even);
        AIE_PERSIST_ZERO static int pp_flag[5] = {0, 0, 0, 0, 0};
        ping_pong_flag = pp_flag;
        constexpr int vec_len = 32;
        static_assert(V_chunk % vec_len == 0, "V_chunk must be divisible by vec_len");

        _lock_acquire(CT_S_IN_con_lock, 1);
        _lock_acquire(CT_S_O_out_prod_lock, 1);

        for (int t = 0; t < L_TOKENS; t++) {
            _lock_acquire(CT_K_con_lock, 1);
            _lock_acquire(CT_V_con_lock, 1);
            _lock_acquire(CT_Q_con_lock, 1);
            _lock_acquire(CT_S_OUT_prod_lock, 1);

            bfloat16* cur_Q_buffer = determine_ping_pong_buffer(Q_ping, Q_pong, &ping_pong_flag[1]);
            bfloat16* cur_K_buffer = determine_ping_pong_buffer(K_ping, K_pong, &ping_pong_flag[2]);
            bfloat16* cur_V_buffer = determine_ping_pong_buffer(V_ping, V_pong, &ping_pong_flag[3]);
            bfloat16* cur_out_buffer = out_vec + t * V_chunk;

            const float* __restrict S_src = (t == 0) ? S_in_chunk : ((t & 1) ? S_out_ping : S_out_pong);
            float* __restrict       S_dst = (t & 1) ? S_out_pong : S_out_ping;

            float* alpha_ptr = (float*)(cur_K_buffer + dK);
            float* beta_ptr  = (float*)(cur_V_buffer + dV);

            aie::vector<float, vec_len> alpha_vec = aie::broadcast<float, vec_len>(*alpha_ptr);
            aie::vector<float, vec_len> beta_vec  = aie::broadcast<float, vec_len>(*beta_ptr);

            aie::accum<accfloat, vec_len> intermediate_acc[V_chunk / vec_len];
            aie::accum<accfloat, vec_len> o_acc[V_chunk / vec_len];
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_UNROLL_FULL
            for (int row_idx = 0; row_idx < V_chunk; row_idx += vec_len) AIE_LOOP_FLATTEN {
                intermediate_acc[row_idx / vec_len] = aie::zeros<accfloat, vec_len>();
                o_acc[row_idx / vec_len]            = aie::zeros<accfloat, vec_len>();
            }

            aie::accum<accfloat, vec_len> ia_1[V_chunk / vec_len], ia_2[V_chunk / vec_len];
            AIE_LOOP_UNROLL_FULL
            for (int r = 0; r < V_chunk; r += vec_len) AIE_LOOP_FLATTEN {
                ia_1[r / vec_len] = aie::zeros<accfloat, vec_len>();
                ia_2[r / vec_len] = aie::zeros<accfloat, vec_len>();
            }
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(dK, dK)
            for (int col = 0; col < dK; col++) {
                aie::vector<bfloat16, vec_len> k_bf = aie::broadcast<bfloat16, vec_len>(cur_K_buffer[col]);
                AIE_LOOP_UNROLL_FULL
                for (int row = 0; row < V_chunk; row += vec_len) AIE_LOOP_FLATTEN {
                    aie::vector<float, vec_len> res = aie::load_v<vec_len>(S_src + col * V_chunk + row);
                    bf16_limb::mac_f32_bf16_safe(intermediate_acc[row / vec_len], ia_1[row / vec_len], ia_2[row / vec_len], res, k_bf);
                }
            }
            AIE_LOOP_UNROLL_FULL
            for (int r = 0; r < V_chunk; r += vec_len) AIE_LOOP_FLATTEN {
                intermediate_acc[r / vec_len] = bf16_limb::reduce(intermediate_acc[r / vec_len], ia_1[r / vec_len], ia_2[r / vec_len]);
            }

            aie::vector<float, vec_len> beta_alpha_vec =
#if defined(__chess__)
                aie::broadcast<float, vec_len>((*beta_ptr) * (*alpha_ptr));
#else
                aie::broadcast<float, vec_len>(AIE_FMUL(*beta_ptr, *alpha_ptr));
#endif
            const bf16_limb::limbs3<vec_len> beta_l       = bf16_limb::split_f32_3(beta_vec);
            const bf16_limb::limbs3<vec_len> beta_alpha_l = bf16_limb::split_f32_3(beta_alpha_vec);
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_UNROLL_FULL
            for (int row = 0; row < V_chunk; row += vec_len) AIE_LOOP_FLATTEN {
                aie::vector<bfloat16, vec_len> v_vec = aie::load_v<vec_len>(cur_V_buffer + chunk_idx * V_chunk + row);
                aie::accum<accfloat, vec_len> u = aie::zeros<accfloat, vec_len>();
                u = bf16_limb::mac_limbs_bf16(u, beta_l, v_vec);
                u = bf16_limb::msc_limbs3_f32_tri(
                        u, beta_alpha_l, intermediate_acc[row / vec_len].template to_vector<float>());
                intermediate_acc[row / vec_len] = u;
            }

            bf16_limb::limbs3<vec_len> inter_l[V_chunk / vec_len];
            AIE_LOOP_UNROLL_FULL
            for (int r = 0; r < V_chunk; r += vec_len) AIE_LOOP_FLATTEN {
                inter_l[r / vec_len] = bf16_limb::split_f32_3(intermediate_acc[r / vec_len].template to_vector<float>());
            }
            const bf16_limb::limbs3<vec_len> alpha_l = bf16_limb::split_f32_3(alpha_vec);
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(dK, dK)
            for (int col = 0; col < dK; col++) {
                bfloat16 q_scalar = cur_Q_buffer[col];
                aie::vector<bfloat16, vec_len> k_bf = aie::broadcast<bfloat16, vec_len>(cur_K_buffer[col]);
                AIE_LOOP_UNROLL_FULL
                for (int row = 0; row < V_chunk; row += vec_len) AIE_LOOP_FLATTEN {
                    aie::vector<float, vec_len> S_res = aie::load_v<vec_len>(S_src + col * V_chunk + row);
                    aie::accum<accfloat, vec_len> nS = aie::zeros<accfloat, vec_len>();
                    nS = bf16_limb::mac_limbs_bf16(nS, inter_l[row / vec_len], k_bf);
                    nS = bf16_limb::mac_limbs3_f32_tri(nS, alpha_l, S_res);
                    aie::store_v(S_dst + col * V_chunk + row, nS.template to_vector<float>());
                    o_acc[row / vec_len] = aie::mac(o_acc[row / vec_len], q_scalar, nS.template to_vector<bfloat16>());
                }
            }

            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_UNROLL_FULL
            for (int row_idx = 0; row_idx < V_chunk / vec_len; row_idx++) AIE_LOOP_FLATTEN {
                aie::store_v(cur_out_buffer + row_idx * vec_len, o_acc[row_idx].template to_vector<bfloat16>());
            }

            // Free S_in right after t=0 so the next head's S_in streams in while t=1..3 run.
            if (t == 0) {
                _lock_release(CT_S_IN_prod_lock, 1);
            }
            // Hand S_dst to MM2S ch1 immediately (overlapped with t+1 reading S_dst read-only).
            _lock_release(CT_S_OUT_con_lock, 1);
            _lock_release(CT_K_prod_lock, 1);
            _lock_release(CT_V_prod_lock, 1);
            _lock_release(CT_Q_prod_lock, 1);
        }

        _lock_release(CT_S_O_out_con_lock, 1);
    }
} // extern "C"
