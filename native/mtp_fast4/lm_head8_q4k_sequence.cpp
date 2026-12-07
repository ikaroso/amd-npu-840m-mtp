// Copyright (c) 2026 onwx-open-source contributors. Apache-2.0 License.

/// \file lm_head8_q4k_sequence.cpp
/// \brief Instruction sequence generator for lm_head_q4k_4.xclbin.
///
/// Hardware contract (verified against mtp-lm-head-q4-four/iron/q4k_mm.py and
/// lm-head-rtp-layout.json):
///   - L_TOKENS = 4, X_LANES = 5, K_BLOCKS = 16 (D = 4096), W_BLOCK_SIZE = 2368 bf16.
///   - Every compute tile CT[row][col] (row=2..5, col=0..7) reads volatile int at
///     RTP_ROUNDS_ADDR = 61440 after acquiring round-0 block-0 x_cons_lock.
///   - MT S2MM 0 (fed by IT[col] MM2S ch1) runs a 2-round ring:
///       [x_buffer (20480 bf16), 4x w_a (round 2k), 4x w_a (round 2k+1)]
///     So x is sent ONLY on even rounds (r % 2 == 0), and n_rounds MUST be even.

#include "common/npu/lm_head8_sequence.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace q38npu {

using namespace lm_head8_tiles;

namespace {

constexpr npu_tiles IT[COLUMNS] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

constexpr int y_arg_id = 0;
constexpr int w_arg_id = 1;
constexpr int x_arg_id = 2;

constexpr int W_PKT_ID = 1;
constexpr int NO_PKT   = -1;

} // namespace

void gen_lm_head8_q4k_seq(npu_sequence* seq, int n_rounds, uint32_t D,
                          uint32_t x_offset, bool row_major_x) {
    if (!seq) throw std::runtime_error("gen_lm_head8_q4k_seq: no sequence");
    if (n_rounds < 2 || (n_rounds & 1) != 0)
        throw std::runtime_error(
            "gen_lm_head8_q4k_seq: n_rounds=" + std::to_string(n_rounds) +
            " must be a positive even integer for the 2-round x-reuse memtile ring");
    if (D == 0 || D % (uint32_t)K_CHUNK != 0)
        throw std::runtime_error(
            "gen_lm_head8_q4k_seq: D=" + std::to_string(D) +
            " is not a multiple of " + std::to_string(K_CHUNK));

    // Sizes in bf16 elements (descriptor element size = sizeof(bf16) = 2).
    const size_t k_blocks     = (size_t)(D / (uint32_t)K_CHUNK);
    const size_t blocks_col   = (size_t)(M_PER_COL / M) * k_blocks; // 4 * 16 = 64
    const size_t w_block_bf16 = Q4K_BLOCK_BYTES / sizeof(bf16);     // 2368
    const size_t W_PER_COL    = blocks_col * w_block_bf16;          // 151,552
    const size_t W_PER_ROUND  = W_PER_COL * (size_t)COLUMNS;        // 1,212,416
    const size_t W_PER_STREAM = W_PER_COL / 2;                      // 75,776
    const uint32_t X_ELEMS    = (uint32_t)X_LANES * D;              // 20,480

    seq->clear_cmds();

    // Write RTP_ROUNDS to all 32 compute tiles BEFORE any shim DMA begins.
    // The kernels read RTP_ROUNDS after acquiring round-0 block-0 x_cons_lock.
    for (uint32_t col = 0; col < (uint32_t)COLUMNS; ++col) {
        for (uint32_t row = 2; row < 6; ++row) {
            seq->rtp_write(get_tile(row, col), RTP_ROUNDS_ADDR, (uint32_t)n_rounds);
        }
    }

    for (int r = 0; r < n_rounds; ++r) {
        const int bd_offset = (r % (LOOKAHEAD + 1)) * 4;
        const npu_bd_id bd_x  = npu_bd_id(bd_0 + bd_offset);
        const npu_bd_id bd_y  = npu_bd_id(bd_1 + bd_offset);
        const npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
        const npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);

        const bool send_x = ((r & 1) == 0);

        for (int col = 0; col < COLUMNS; ++col) {
            if (send_x) {
                if (row_major_x) {
                    // Hardware 4D shim DMA transpose: [5 rows][16 k-blocks][256] -> [16 k-blocks][5 rows][256].
                    seq->npu_dma_memcpy_nd(
                        sizeof(bf16),
                        x_arg_id,
                        MM2S,
                        IT[col],
                        bd_x,
                        it_channel_1,
                        {0, 0, 0, x_offset},
                        {1, (uint32_t)k_blocks, (uint32_t)X_LANES, (uint32_t)K_CHUNK},
                        {0, (uint32_t)K_CHUNK, D, 1},
                        NO_PKT, 0, false, no_cache
                    );
                } else {
                    seq->npu_dma_memcpy_nd(
                        sizeof(bf16),
                        x_arg_id,
                        MM2S,
                        IT[col],
                        bd_x,
                        it_channel_1,
                        {0, 0, 0, x_offset},
                        {1, 1, 1, X_ELEMS},
                        {0, 0, 0, 1},
                        NO_PKT, 0, false, no_cache
                    );
                }
            }

            const size_t w_col_offset = (size_t)r * W_PER_ROUND + (size_t)col * W_PER_COL;
            const uint32_t y_offset = (uint32_t)((size_t)L_TOKENS *
                ((size_t)r * (size_t)M_PER_ROUND + (size_t)col * (size_t)M_PER_COL));

            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                y_arg_id,
                S2MM,
                IT[col],
                bd_y,
                it_channel_0,
                {0, 0, 0, y_offset},
                {1, 1, 1, (uint32_t)((size_t)L_TOKENS * (size_t)M_PER_COL)},
                {0, 0, 0, 1},
                NO_PKT, 0, true, aggressive_cache
            );

            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_arg_id,
                MM2S,
                IT[col],
                bd_wa,
                it_channel_1,
                {0, 0, 0, (uint32_t)w_col_offset},
                {1, 1, 1, (uint32_t)W_PER_STREAM},
                {0, 0, 0, 1},
                NO_PKT, 0, false, aggressive_cache
            );

            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_arg_id,
                MM2S,
                IT[col],
                bd_wb,
                it_channel_0,
                {0, 0, 0, (uint32_t)(w_col_offset + W_PER_STREAM)},
                {1, 1, 1, (uint32_t)W_PER_STREAM},
                {0, 0, 0, 1},
                col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache
            );

            if (r > LOOKAHEAD - 1)
                seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        }
    }

    const int drain = std::min(n_rounds, LOOKAHEAD);
    for (int col = 0; col < COLUMNS; ++col)
        for (int i = 0; i < drain; ++i)
            seq->npu_dma_wait(IT[col], S2MM, it_channel_0);

    seq->cmds2seq();
}

} // namespace q38npu
