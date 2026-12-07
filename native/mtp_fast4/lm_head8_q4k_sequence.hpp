// Copyright (c) 2026 onwx-open-source contributors. Apache-2.0 License.
#ifndef __QWEN3_8MTP_NPU_LM_HEAD8_SEQUENCE_HPP__
#define __QWEN3_8MTP_NPU_LM_HEAD8_SEQUENCE_HPP__

/// \file lm_head8_q4k_sequence.hpp
/// \brief Instruction sequence for the unified 4-row Q4_K lm_head_q4k_4.xclbin
///        with runtime RTP_ROUNDS (serves both 244-round verify and 32-round draft).

#include "common/npu/lm_head_sequence.hpp"

#include "npu_utils/npu_utils.hpp"
#include "typedef.hpp"

#include <cstddef>
#include <cstdint>

namespace q38npu {

namespace lm_head8_tiles {

constexpr int L_TOKENS = 4;
constexpr int X_LANES  = L_TOKENS + 1;   // 4 token rows + model.norm.weight
constexpr int K_CHUNK  = 256;

constexpr int M           = lm_head_tiles::M;            // 32
constexpr int COLUMNS     = lm_head_tiles::COLUMNS;      // 8
constexpr int M_PER_COL   = lm_head_tiles::M_PER_COL;    // 128
constexpr int M_PER_ROUND = lm_head_tiles::M_PER_ROUND;  // 1024

constexpr int LOOKAHEAD = 2;

/// Q4_K block bytes for a 32x256 tile (4736 B = 2368 bf16 elements).
constexpr size_t Q4K_BLOCK_BYTES = 4736;

/// Verified RTP_ROUNDS_{row}_{col} core address across all 32 compute tiles.
constexpr uint32_t RTP_ROUNDS_ADDR = 61440;

static_assert(M_PER_ROUND == 32 * 32, "lm_head round must cover 1024 vocab rows");

} // namespace lm_head8_tiles

/// Round vocabulary up to an EVEN number of 1024-row rounds (required by
/// lm_head_q4k_4.xclbin's 2-round x-reuse memtile ring).
inline int lm_head_q4k_rounds_for(int vocab) {
    const int R = lm_head8_tiles::M_PER_ROUND;
    int rounds = (vocab + R - 1) / R;
    if (rounds < 2) rounds = 2;
    if (rounds & 1) rounds += 1;
    return rounds;
}

/// Emit the Q4_K 4-row lm_head sequence for `n_rounds` (must be even, >= 2).
/// When `row_major_x == true`, the shim DMA reads `[5 rows][D]` starting at `x_offset`
/// and re-tiles it in hardware to `[D/256 k-blocks][5 rows][256]` (zero-copy fusion
/// directly from layer_stack::h_buf_ or npu_mtp_layer::x!).
void gen_lm_head8_q4k_seq(npu_sequence* seq, int n_rounds, uint32_t D,
                          uint32_t x_offset = 0, bool row_major_x = false);

/// Legacy signature forwarded to gen_lm_head8_q4k_seq.
inline void gen_lm_head8_seq(npu_sequence* seq, uint32_t vocab_padded, uint32_t D) {
    gen_lm_head8_q4k_seq(seq, (int)(vocab_padded / (uint32_t)lm_head8_tiles::M_PER_ROUND), D);
}

} // namespace q38npu

#endif // __QWEN3_8MTP_NPU_LM_HEAD8_SEQUENCE_HPP__
