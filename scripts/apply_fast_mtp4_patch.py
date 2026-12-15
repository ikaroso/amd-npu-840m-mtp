"""Apply reproducible FastMtp4 (L=4 single-context + Q4_K LM head + deferred DeltaNet fold) patches
to a staged copy of FLM_DLL/detail/qwen3_8mtp_npu."""

import argparse
from pathlib import Path
import shutil


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{path}: expected 1 occurrence of anchor, found {count}:\n{old[:160]!r}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8", newline="")


def patch_delta_sequence(engine: Path) -> None:
    hpp = engine / "verify/npu/delta_sequence.hpp"
    replace_once(
        hpp,
        """    size_t conv_words     = 0;
    size_t s_offset       = 0;
    size_t s_words        = 0;   ///< one full recurrent state, f32 in bf16 words
    size_t conv_out_offset = 0;
    /// The window coming *out*, which is larger. At dispatch time nobody knows
    /// how many drafted tokens will survive verification, so one window is not
    /// enough: accept-j needs the last conv_kernel_size - 1 pre-conv rows as of
    /// token j. Those runs overlap, so their union is one contiguous
    /// L_TOKENS + conv_kernel_size - 2 row block and the host just indexes.
    size_t conv_out_words = 0;
    size_t kv_cache_words = 0;   ///< total size of the arg-4 BO""",
        """    size_t conv_words      = 0;
    size_t conv_out_offset = 0;
    size_t conv_out_words  = 0;
    size_t arena_words     = 0;  ///< v_heads_padded * L * arena_block
    size_t kv_arena_offset = 0;  ///< arena inside arg-4 BO for shared ping-pong h_buf
    size_t s_offset        = 0;  ///< base of 2*L_TOKENS alternating S banks (in bf16 words, even)
    size_t s_words         = 0;  ///< one full recurrent state, f32 in bf16 words
    int    s_num_slots     = 0;  ///< 2 * L_TOKENS alternating banks for NPU S_out writeback
    size_t kv_cache_words  = 0;  ///< total size of the arg-4 BO

    size_t s_slot_offset(int slot) const {
        return s_offset + (size_t)slot * s_words;
    }""",
    )
    replace_once(
        hpp,
        """void gen_delta_layer_seq(npu_sequence* seq, const delta_verify_layout& t,
                         int stages = -1);""",
        """void gen_delta_layer_seq_io(npu_sequence* seq, const delta_verify_layout& t,
                            size_t x_in_offset, size_t h2_out_offset,
                            bool arena_in_kv, int stages = -1,
                            int s_in_slot = 0);

void gen_delta_layer_seq(npu_sequence* seq, const delta_verify_layout& t,
                         int stages = -1);""",
    )

    cpp = engine / "verify/npu/delta_sequence.cpp"
    replace_once(
        cpp,
        """    // f32 counted in bf16 words, hence the * 2. The conv window is bf16
    // pre-conv rows, so it is not doubled.
    t.conv_words      = (size_t)(t.conv_kernel_size - 1) * (size_t)t.conv_dim;
    t.s_offset        = t.conv_words;
    t.s_words         = (size_t)t.v_heads * (size_t)t.v_head_dim *
                        (size_t)t.qk_head_dim * 2;
    t.conv_out_offset = t.s_offset + t.s_words;
    t.conv_out_words  = (size_t)(L + t.conv_kernel_size - 2) * (size_t)t.conv_dim;
    t.kv_cache_words  = t.conv_out_offset + t.conv_out_words;""",
        """    // f32 counted in bf16 words, hence the * 2. Place conv/arena first (~284 KB)
    // followed by 2 * L_TOKENS alternating S banks (8 x 2 MB = 16 MB) for direct
    // 4-channel NPU S_out writeback (0 CPU fold, bit-exact greedy == MTP).
    t.conv_words      = (size_t)(t.conv_kernel_size - 1) * (size_t)t.conv_dim;
    t.conv_out_offset = t.conv_words;
    t.conv_out_words  = (size_t)(L + t.conv_kernel_size - 2) * (size_t)t.conv_dim;
    t.kv_arena_offset = t.conv_out_offset + t.conv_out_words;
    t.arena_words     = (size_t)t.arena_heads * (size_t)L * (size_t)t.arena_block;
    t.s_offset        = t.kv_arena_offset + t.arena_words;
    t.s_words         = (size_t)t.v_heads * (size_t)t.v_head_dim *
                        (size_t)t.qk_head_dim * 2;
    t.s_num_slots     = 2 * L;
    t.kv_cache_words  = t.s_offset + (size_t)t.s_num_slots * t.s_words;""",
    )
    replace_once(
        cpp,
        """    if (t.arena_offset % 2 || t.triplet_stride % 2 || t.arena_block % 2)
        bad("an arena offset or stride is not an even bf16 word");""",
        """    if (t.arena_offset % 2 || t.kv_arena_offset % 2 || t.triplet_stride % 2 || t.arena_block % 2)
        bad("an arena offset or stride is not an even bf16 word");""",
    )
    replace_once(
        cpp,
        """void _send_hidden_states(npu_sequence* seq, const delta_verify_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        MM2S,
        xyr_tile,
        bd_0,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)((size_t)t.L_TOKENS * t.D)},
        {0, 0, 0, 1},
        0, 0, false, aggressive_cache
    );
}""",
        """void _send_hidden_states(npu_sequence* seq, const delta_verify_layout& t, size_t x_in_offset) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        MM2S,
        xyr_tile,
        bd_0,
        it_channel_0,
        {0, 0, 0, (uint32_t)x_in_offset},
        {1, 1, 1, (uint32_t)((size_t)t.L_TOKENS * t.D)},
        {0, 0, 0, 1},
        0, 0, false, no_cache
    );
}""",
    )
    replace_once(
        cpp,
        """void _receive_ab(npu_sequence* seq, const delta_verify_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        S2MM,
        conv_tile,
        bd_11,
        it_channel_1,
        {0, 0, 0, (uint32_t)(t.arena_offset + t.v_head_dim)},""",
        """void _receive_ab(npu_sequence* seq, const delta_verify_layout& t, bool arena_in_kv) {
    const int arg = arena_in_kv ? kv_cache_arg_id : x_arg_id;
    const size_t base = arena_in_kv ? t.kv_arena_offset : t.arena_offset;
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        arg,
        S2MM,
        conv_tile,
        bd_11,
        it_channel_1,
        {0, 0, 0, (uint32_t)(base + t.v_head_dim)},""",
    )
    replace_once(
        cpp,
        """void _receive_arena(npu_sequence* seq, const delta_verify_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        S2MM,
        arena_in_tile,
        bd_4,
        it_channel_0,
        {0, 0, 0, (uint32_t)t.arena_offset},""",
        """void _receive_arena(npu_sequence* seq, const delta_verify_layout& t, bool arena_in_kv) {
    const int arg = arena_in_kv ? kv_cache_arg_id : x_arg_id;
    const size_t base = arena_in_kv ? t.kv_arena_offset : t.arena_offset;
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        arg,
        S2MM,
        arena_in_tile,
        bd_4,
        it_channel_0,
        {0, 0, 0, (uint32_t)base},""",
    )
    replace_once(
        cpp,
        """void _send_arena_to_delta(npu_sequence* seq, const delta_verify_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        MM2S,
        state_tile,
        bd_4,
        it_channel_1,
        {0, 0, 0, (uint32_t)t.arena_offset},""",
        """void _send_arena_to_delta(npu_sequence* seq, const delta_verify_layout& t, bool arena_in_kv) {
    const int arg = arena_in_kv ? kv_cache_arg_id : x_arg_id;
    const size_t base = arena_in_kv ? t.kv_arena_offset : t.arena_offset;
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        arg,
        MM2S,
        state_tile,
        bd_4,
        it_channel_1,
        {0, 0, 0, (uint32_t)base},""",
    )
    replace_once(
        cpp,
        """void _receive_layer_out(npu_sequence* seq, const delta_verify_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        S2MM,
        xyr_tile,
        bd_9,
        it_channel_1,
        {0, 0, 0, (uint32_t)t.layer_out_offset},""",
        """void _receive_layer_out(npu_sequence* seq, const delta_verify_layout& t, size_t h2_out_offset) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        S2MM,
        xyr_tile,
        bd_9,
        it_channel_1,
        {0, 0, 0, (uint32_t)h2_out_offset},""",
    )
    replace_once(
        cpp,
        """void _move_s(npu_sequence* seq, const delta_verify_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_id,
        MM2S,
        state_tile,
        bd_2,
        it_channel_0,
        {0, 0, 0, (uint32_t)t.s_offset},
        {1, 1, 1, (uint32_t)t.s_words},
        {0, 0, 0, 1},
        -1, 0, false, no_cache
    );
}""",
        """void _move_s(npu_sequence* seq, const delta_verify_layout& t, size_t s_in_words_off) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_id,
        MM2S,
        state_tile,
        bd_2,
        it_channel_0,
        {0, 0, 0, (uint32_t)s_in_words_off},
        {1, 1, 1, (uint32_t)t.s_words},
        {0, 0, 0, 1},
        -1, 0, false, no_cache
    );
}

constexpr npu_tiles      s_out_tiles[4] = {IT3, IT2, IT2, IT4};
constexpr npu_it_channel s_out_ch[4]    = {it_channel_0, it_channel_0, it_channel_1, it_channel_0};
constexpr npu_bd_id      s_out_bd[4]    = {bd_10, bd_0, bd_1, bd_5};

/// Receive per-token S_out[0..L_TOKENS-1] from the 4 DeltaNet cores in parallel
/// directly into [t][h][dk][dv] layout matching S_in (0 CPU fold, 0 memcpy).
void _receive_s_out(npu_sequence* seq, const delta_verify_layout& t, size_t s_out_base_words) {
    const size_t s_out_base_floats = s_out_base_words / 2;
    const uint32_t dv_chunk     = (uint32_t)(t.v_head_dim / 4);
    const uint32_t head_floats  = (uint32_t)((size_t)t.qk_head_dim * (size_t)t.v_head_dim);
    const uint32_t state_floats = (uint32_t)((size_t)t.v_heads * head_floats);
    for (int r = 0; r < 4; ++r) {
        seq->npu_dma_memcpy_nd(
            sizeof(float),
            kv_cache_arg_id,
            S2MM,
            s_out_tiles[r],
            s_out_bd[r],
            s_out_ch[r],
            {0, 0, 0, (uint32_t)(s_out_base_floats + (size_t)r * dv_chunk)},
            {(uint32_t)t.v_heads, (uint32_t)t.L_TOKENS, (uint32_t)t.qk_head_dim, dv_chunk},
            {head_floats, state_floats, (uint32_t)t.v_head_dim, 1},
            -1, 0, true, no_cache
        );
    }
}""",
    )
    replace_once(
        cpp,
        """void _move_alpha_beta_weights(npu_sequence* seq, const delta_verify_layout& t) {
    const int      m            = 32;
    const int      k            = 256;
    const uint32_t block_size   = (uint32_t)(q80_bytes(m * k) / sizeof(bf16));
    const uint32_t total_blocks = 1 + (uint32_t)(((size_t)t.ab_out / m) *
                                                 ((size_t)t.D / k));
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        proj_arg_id,
        MM2S,
        conv_tile,
        npu_bd_id(bd_13),
        it_channel_0,
        {0, 0, 0, (uint32_t)t.w.w_ab_bias_words()},
        {1, 1, 1, block_size * total_blocks},
        {0, 0, 0, 1},
        -1, 0, true, aggressive_cache
    );
    seq->npu_dma_wait(conv_tile, MM2S, it_channel_0);
}""",
        """void _move_alpha_beta_weights_all(npu_sequence* seq, const delta_verify_layout& t) {
    const int      m            = 32;
    const int      k            = 256;
    const uint32_t block_size   = (uint32_t)(q80_bytes(m * k) / sizeof(bf16));
    const uint32_t total_blocks = 1 + (uint32_t)(((size_t)t.ab_out / m) *
                                                 ((size_t)t.D / k));
    // Single repeating linear BD (iter = L_TOKENS), non-blocking so ab_proj runs
    // in parallel with qkv on the 16 proj_main cores; drained via _receive_ab S2MM wait.
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        proj_arg_id,
        MM2S,
        conv_tile,
        npu_bd_id(bd_13),
        it_channel_0,
        {0, 0, 0, (uint32_t)t.w.w_ab_bias_words()},
        {(uint32_t)t.L_TOKENS, 1, 1, block_size * total_blocks},
        {0, 0, 0, 1},
        -1, 0, false, aggressive_cache
    );
}""",
    )
    replace_once(
        cpp,
        """void gen_delta_layer_seq(npu_sequence* seq, const delta_verify_layout& t,
                         int stages) {
    seq->clear_cmds();""",
        """void gen_delta_layer_seq_io(npu_sequence* seq, const delta_verify_layout& t,
                            size_t x_in_offset, size_t h2_out_offset,
                            bool arena_in_kv, int stages, int s_in_slot) {
    seq->clear_cmds();

    const int s_out_bank = (s_in_slot < t.L_TOKENS) ? 1 : 0;
    const size_t s_in_words_off   = t.s_slot_offset(s_in_slot);
    const size_t s_out_base_words = t.s_slot_offset(s_out_bank * t.L_TOKENS);""",
    )
    replace_once(
        cpp,
        """    DELTA_STEP(); _send_hidden_states(seq, t);
    DELTA_STEP(); _send_rms_weights(seq, t);
    DELTA_STEP(); _receive_ab(seq, t);
    DELTA_STEP(); _receive_arena(seq, t);
    DELTA_STEP(); _receive_layer_out(seq, t);
    // The conv window out. Like S, independent of the arena, so it is posted
    // with the other reads; MT[5] holds it back until the L token rows land.
    DELTA_STEP(); _receive_conv_out(seq, t);
    // S in. Independent of the arena too: MT[4] fills its state buffers
    // straight away and the cores park on their k/v/q locks until the read-back
    // starts. The cores need S_0 streamed in every pass -- it is only the
    // write-back that is gone.
    DELTA_STEP(); _move_s(seq, t);
    // Prime MT[5] before the projection engine starts pushing qkv at it.
    DELTA_STEP(); _send_conv_weights(seq, t);
    DELTA_STEP(); _move_conv_cache(seq, t);
    for (int tok = 0; tok < t.L_TOKENS; tok++) {
        DELTA_STEP(); _move_alpha_beta_weights(seq, t);
    }
    DELTA_STEP(); _move_weights(seq, t, t.qkv_out, t.D, t.w.w_qkv_words());
    DELTA_STEP(); _move_weights(seq, t, t.z_out,   t.D, t.w.w_z_words());
    // The arena is complete once the conv dump and the a/b scatter have both
    // drained. Everything that feeds them has been issued above, so neither
    // wait can deadlock.
    DELTA_STEP(); seq->npu_dma_wait(arena_in_tile, S2MM, it_channel_0);
    DELTA_STEP(); seq->npu_dma_wait(conv_tile,     S2MM, it_channel_1);
    DELTA_STEP(); _send_arena_to_delta(seq, t);""",
        """    DELTA_STEP(); _send_hidden_states(seq, t, x_in_offset);
    DELTA_STEP(); _send_rms_weights(seq, t);
    DELTA_STEP(); _receive_ab(seq, t, arena_in_kv);
    DELTA_STEP(); _receive_arena(seq, t, arena_in_kv);
    DELTA_STEP(); _receive_layer_out(seq, t, h2_out_offset);
    DELTA_STEP(); _receive_conv_out(seq, t);
    DELTA_STEP(); _receive_s_out(seq, t, s_out_base_words);
    DELTA_STEP(); _move_s(seq, t, s_in_words_off);
    DELTA_STEP(); _send_conv_weights(seq, t);
    DELTA_STEP(); _move_conv_cache(seq, t);
    DELTA_STEP(); _move_alpha_beta_weights_all(seq, t);
    DELTA_STEP(); _move_weights(seq, t, t.qkv_out, t.D, t.w.w_qkv_words());
    // Wait for arena immediately after qkv and launch DeltaNet scan BEFORE z,
    // overlapping DeltaNet recurrence + 4-channel S_out with z on proj_main.
    DELTA_STEP(); seq->npu_dma_wait(arena_in_tile, S2MM, it_channel_0);
    DELTA_STEP(); seq->npu_dma_wait(conv_tile,     S2MM, it_channel_1);
    DELTA_STEP(); _send_arena_to_delta(seq, t, arena_in_kv);
    DELTA_STEP(); _move_weights(seq, t, t.z_out,   t.D, t.w.w_z_words());""",
    )
    replace_once(
        cpp,
        """    // h2, the end of the pass.
    DELTA_STEP(); seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);

#undef DELTA_STEP
    seq->cmds2seq();
}""",
        """    // h2 and 4-channel S_out writeback completion.
    DELTA_STEP(); seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
    for (int r = 0; r < 4; ++r) {
        DELTA_STEP(); seq->npu_dma_wait(s_out_tiles[r], S2MM, s_out_ch[r]);
    }

#undef DELTA_STEP
    seq->cmds2seq();
}

void gen_delta_layer_seq(npu_sequence* seq, const delta_verify_layout& t,
                         int stages) {
    gen_delta_layer_seq_io(seq, t, 0, t.layer_out_offset, /*arena_in_kv=*/true, stages);
}""",
    )


def patch_attn_sequence(engine: Path) -> None:
    hpp = engine / "verify/npu/attn_sequence.hpp"
    replace_once(
        hpp,
        """void gen_attn_layer_seq(npu_sequence* seq, const attn_layout& t,
                        int context_offset, const attn_rtp_addresses& rtp);""",
        """void gen_attn_layer_seq_io(npu_sequence* seq, const attn_layout& t,
                           int context_offset, const attn_rtp_addresses& rtp,
                           size_t x_in_offset, size_t h2_out_offset,
                           bool shared_kv_replay = true);

void gen_attn_layer_seq(npu_sequence* seq, const attn_layout& t,
                        int context_offset, const attn_rtp_addresses& rtp);""",
    )

    cpp = engine / "verify/npu/attn_sequence.cpp"
    replace_once(
        cpp,
        """void _send_hidden_states(npu_sequence* seq, const attn_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        MM2S,
        xyr_tile,
        bd_0,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)(t.L_TOKENS * t.D)},
        {0, 0, 0, 1},
        0, 0, false, aggressive_cache
    );
}""",
        """void _send_hidden_states(npu_sequence* seq, const attn_layout& t, size_t x_in_offset) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        MM2S,
        xyr_tile,
        bd_0,
        it_channel_0,
        {0, 0, 0, (uint32_t)x_in_offset},
        {1, 1, 1, (uint32_t)(t.L_TOKENS * t.D)},
        {0, 0, 0, 1},
        0, 0, false, no_cache
    );
}""",
    )
    replace_once(
        cpp,
        """void _receive_h2(npu_sequence* seq, const attn_layout& t) {
    const uint32_t inner = (uint32_t)(t.D / 4);
    assert(t.D % 4 == 0 && inner <= 2048 &&
           "a BD dimension is 10 bits, and bf16 sizes are halved");
    assert(t.L_TOKENS <= 1024);

    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        S2MM,
        xyr_tile,
        bd_6,
        it_channel_1,
        {0, 0, 0, (uint32_t)t.h2_offset},""",
        """void _receive_h2(npu_sequence* seq, const attn_layout& t, size_t h2_out_offset) {
    const uint32_t inner = (uint32_t)(t.D / 4);
    assert(t.D % 4 == 0 && inner <= 2048 &&
           "a BD dimension is 10 bits, and bf16 sizes are halved");
    assert(t.L_TOKENS <= 1024);

    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        S2MM,
        xyr_tile,
        bd_6,
        it_channel_1,
        {0, 0, 0, (uint32_t)h2_out_offset},""",
    )
    replace_once(
        cpp,
        """void _replay_kv_cache(npu_sequence* seq, const attn_layout& t, int context_offset) {""",
        """void _replay_kv_cache(npu_sequence* seq, const attn_layout& t, int context_offset,
                      bool shared_kv_replay) {""",
    )
    replace_once(
        cpp,
        """    for (int c = 0; c < 2; c++) {
        const uint32_t head_off = (uint32_t)(c * t.kv_heads_per_column * t.DH);
        seq->npu_dma_memcpy_nd(
            sizeof(bf16),
            kv_cache_arg_id,
            MM2S,
            attn_col_tiles[c],
            bd_0,
            it_channel_0,
            {0, 0, 0, (uint32_t)t.k_at(0) + head_off},
            {(uint32_t)t.L_TOKENS, chunks,         (uint32_t)L_CHUNK, width},
            {0,                    k_chunk_stride, k_row_stride,      1},
            // no_cache: these are rows the append wrote earlier in this same
            // sequence, so a cached read can serve the pre-append contents.
            -1, 0, false, no_cache
        );
        seq->npu_dma_memcpy_nd(
            sizeof(bf16),
            kv_cache_arg_id,
            MM2S,
            attn_col_tiles[c],
            bd_1,
            it_channel_1,
            {0, 0, 0, (uint32_t)t.v_at(0) + head_off},
            {(uint32_t)t.L_TOKENS, chunks,         (uint32_t)L_CHUNK, width},
            {0,                    v_chunk_stride, v_row_stride,      1},
            -1, 0, false, no_cache
        );
    }""",
        """    const uint32_t repeat = shared_kv_replay ? 1u : (uint32_t)t.L_TOKENS;
    for (int c = 0; c < 2; c++) {
        const uint32_t head_off = (uint32_t)(c * t.kv_heads_per_column * t.DH);
        seq->npu_dma_memcpy_nd(
            sizeof(bf16),
            kv_cache_arg_id,
            MM2S,
            attn_col_tiles[c],
            bd_0,
            it_channel_0,
            {0, 0, 0, (uint32_t)t.k_at(0) + head_off},
            {repeat, chunks,         (uint32_t)L_CHUNK, width},
            {0,      k_chunk_stride, k_row_stride,      1},
            -1, 0, false, no_cache
        );
        seq->npu_dma_memcpy_nd(
            sizeof(bf16),
            kv_cache_arg_id,
            MM2S,
            attn_col_tiles[c],
            bd_1,
            it_channel_1,
            {0, 0, 0, (uint32_t)t.v_at(0) + head_off},
            {repeat, chunks,         (uint32_t)L_CHUNK, width},
            {0,      v_chunk_stride, v_row_stride,      1},
            -1, 0, false, no_cache
        );
    }""",
    )
    replace_once(
        cpp,
        """void gen_attn_layer_seq(npu_sequence* seq, const attn_layout& t,
                        int context_offset, const attn_rtp_addresses& rtp) {""",
        """void gen_attn_layer_seq_io(npu_sequence* seq, const attn_layout& t,
                           int context_offset, const attn_rtp_addresses& rtp,
                           size_t x_in_offset, size_t h2_out_offset,
                           bool shared_kv_replay) {""",
    )
    replace_once(
        cpp,
        """    _send_hidden_states(seq, t);
    _send_rms_weights(seq, t);
    _send_rope_weights(seq, t);
    _receive_kv_cache(seq, t, context_offset);
    _receive_h2(seq, t);""",
        """    _send_hidden_states(seq, t, x_in_offset);
    _send_rms_weights(seq, t);
    _send_rope_weights(seq, t);
    _receive_kv_cache(seq, t, context_offset);
    _receive_h2(seq, t, h2_out_offset);""",
    )
    replace_once(
        cpp,
        """    _move_weights(seq, t.qkv_out, t.D, 0);
    _move_weights(seq, t.DQ, t.D, t.w_z_words());

    // The append, waited on per column **and per plane**. This only orders the
    // replay because both are on these same two shims -- npu_dma_wait does not
    // reach across shim tiles, which is why the k|v sink was moved here from
    // IT3. Everything after this point may assume the cache holds
    // context_offset + L_TOKENS valid rows.
    //
    // Two channels each: k lands on S2MM ch0 and v on ch1 (iron/RoPE.py stamps
    // them with different packet ids). Waiting only on ch0 would order the
    // replay against the k plane alone and leave v racing -- the same class of
    // bug as waiting on the wrong shim, and just as quiet, since the CUs use
    // the v they computed rather than the v they read back.
    for (int c = 0; c < 2; c++) {
        seq->npu_dma_wait(attn_col_tiles[c], S2MM, it_channel_0);   // k
        seq->npu_dma_wait(attn_col_tiles[c], S2MM, it_channel_1);   // v
    }

    _replay_kv_cache(seq, t, context_offset);""",
        """    _move_weights(seq, t.qkv_out, t.D, 0);

    // Wait for k/v append immediately after qkv and start KV cache replay BEFORE z,
    // overlapping attention replay with z on the 16 proj_main cores.
    for (int c = 0; c < 2; c++) {
        seq->npu_dma_wait(attn_col_tiles[c], S2MM, it_channel_0);   // k
        seq->npu_dma_wait(attn_col_tiles[c], S2MM, it_channel_1);   // v
    }

    _replay_kv_cache(seq, t, context_offset, shared_kv_replay);
    _move_weights(seq, t.DQ, t.D, t.w_z_words());""",
    )
    replace_once(
        cpp,
        """    seq->cmds2seq();
}""",
        """    seq->cmds2seq();
}

void gen_attn_layer_seq(npu_sequence* seq, const attn_layout& t,
                        int context_offset, const attn_rtp_addresses& rtp) {
    gen_attn_layer_seq_io(seq, t, context_offset, rtp, 0, t.h2_offset, /*shared_kv_replay=*/true);
}""",
    )


def patch_attn_layer(engine: Path) -> None:
    hpp = engine / "verify/npu/attn_layer.hpp"
    replace_once(
        hpp,
        """#include "verify/npu/attn_sequence.hpp\"""",
        """#include "common/npu/fast_mtp4_runtime.hpp"
#include "verify/npu/attn_sequence.hpp\"""",
    )
    replace_once(
        hpp,
        """struct attn_engine {
    npu_app            app;
    attn_layout        t;
    attn_rtp_addresses rtp;
    buffer<bf16>       x;      ///< arg 0: x in, o / down scratch, h2 out
    int                ctx = 0;

    attn_engine(npu_app a, const attn_layout& layout,
                const attn_rtp_addresses& r = attn_rtp_addresses{})
        : app(std::move(a)), t(layout), rtp(r) {
        x = app.create_bo_buffer<bf16>(t.x_words);
        x.memset((bf16)0);          // the o / down regions are never written
        x.sync_to_device();
        gen_attn_layer_seq(app.seq(), t, ctx, rtp);
    }

    /// Keys already in the cache when the next pass starts. Baked into the
    /// sequence, so changing it regenerates ~1000 descriptors -- once per pass,
    /// not once per layer, since all 16 enter a pass at the same length.
    void set_ctx(int n) {
        if (n == ctx) return;
        // The pass writes L_TOKENS rows from here and replays through them,
        // whatever L the caller asked for -- so the WHOLE of it has to fit, not
        // just its first row. The cache has no apron to absorb the overhang.
        if (n < 0 || n + t.L_TOKENS > t.MAX_L)
            throw std::runtime_error("attn_engine::set_ctx(" + std::to_string(n) +
                                     "): a pass from here writes through " +
                                     std::to_string(n + t.L_TOKENS) +
                                     ", outside a cache of MAX_L " +
                                     std::to_string(t.MAX_L));
        ctx = n;
        gen_attn_layer_seq(app.seq(), t, ctx, rtp);
    }

    /// Grow the layout. Never shrinks. Each layer then regrows its own cache BO.
    void grow(int max_len) {
        // The cache's alignment, not the replay's: PREFILL_CHUNK is what
        // attn_layout::build() requires, and it covers L_CHUNK. A request from
        // anywhere therefore lands on a legal buffer size.
        const int chunk = attn_cache::PREFILL_CHUNK;
        max_len = (max_len + chunk - 1) / chunk * chunk;
        if (max_len <= t.MAX_L) return;
        t = attn_layout::build(max_len, t.L_TOKENS);
        gen_attn_layer_seq(app.seq(), t, ctx, rtp);
    }
};""",
        """struct attn_engine {
    npu_app            app;
    npu_app            app_ba;   ///< ping-pong: reads slot_B (L*D), writes slot_A (0)
    mtp_switch_hub*    hub = nullptr;
    attn_layout        t;
    attn_rtp_addresses rtp;
    buffer<bf16>       x;        ///< arg 0 for single-layer fallback
    int                ctx = -1;
    int                ctx_ba = -1;

    attn_engine(npu_app_manager* mgr, mtp_switch_hub* sw_hub,
                const attn_layout& layout,
                const attn_rtp_addresses& r = attn_rtp_addresses{})
        : app(mgr->create_app()), app_ba(mgr->create_app()), hub(sw_hub), t(layout), rtp(r) {
        attach_fast_elf_writer(app);
        attach_fast_elf_writer(app_ba);
        x = app.create_bo_buffer<bf16>(t.x_words);
        x.memset((bf16)0);
        x.sync_to_device();
        set_ctx_ba(0);
    }

    void _check_ctx(int n) const {
        if (n < 0 || n + t.L_TOKENS > t.MAX_L)
            throw std::runtime_error("attn_engine::set_ctx(" + std::to_string(n) +
                                     "): a pass from here writes through " +
                                     std::to_string(n + t.L_TOKENS) +
                                     ", outside a cache of MAX_L " +
                                     std::to_string(t.MAX_L));
    }

    void set_ctx(int n) {
        if (n == ctx) return;
        _check_ctx(n);
        ctx = n;
        gen_attn_layer_seq_io(app.seq(), t, ctx, rtp, 0, t.h2_offset, /*shared_kv_replay=*/true);
    }

    void set_ctx_ba(int n) {
        if (n == ctx_ba) return;
        _check_ctx(n);
        ctx_ba = n;
        // Ping-pong h_buf layout: [slot_A (4*D) | model.norm.weight (1*D) | slot_B (4*D)].
        const size_t slot_b = (size_t)(t.L_TOKENS + 1) * (size_t)t.D;
        gen_attn_layer_seq_io(app_ba.seq(), t, ctx_ba, rtp, slot_b, 0, /*shared_kv_replay=*/true);
    }

    void grow(int max_len) {
        const int chunk = attn_cache::PREFILL_CHUNK;
        max_len = (max_len + chunk - 1) / chunk * chunk;
        if (max_len <= t.MAX_L) return;
        t = attn_layout::build(max_len, t.L_TOKENS);
        const int prev = ctx >= 0 ? ctx : 0;
        const int prev_ba = ctx_ba >= 0 ? ctx_ba : 0;
        ctx = -1;
        ctx_ba = -1;
        set_ctx(prev);
        set_ctx_ba(prev_ba);
    }
};""",
    )
    replace_once(
        hpp,
        """            const ert_cmd_state st = DPROF_T(attn_dispatch_us,
                eng_->app(eng_->x, proj_, rms_, rope_, cache_));
            if (st != ERT_CMD_STATE_COMPLETED)
                throw std::runtime_error(
                    "npu_attn_layer(" + std::to_string(layer_) +
                    "): dispatch state " + std::to_string((int)st) +
                    " -- a timeout is a sequence bug or a stale RTP address");""",
        """            if (eng_->hub && eng_->hub->active()) {
                eng_->hub->run_guest_single(
                    "delta_then_attn",
                    eng_->app.create_run(eng_->x, proj_, rms_, rope_, cache_),
                    "attn_then_delta",
                    "npu_attn_layer::forward");
            } else {
                const ert_cmd_state st = DPROF_T(attn_dispatch_us,
                    eng_->app(eng_->x, proj_, rms_, rope_, cache_));
                if (st != ERT_CMD_STATE_COMPLETED)
                    throw std::runtime_error(
                        "npu_attn_layer(" + std::to_string(layer_) +
                        "): dispatch state " + std::to_string((int)st) +
                        " -- a timeout is a sequence bug or a stale RTP address");
            }""",
    )
    replace_once(
        hpp,
        """    buffer<bf16>& cache() { return cache_; }""",
        """    buffer<bf16>& cache() { return cache_; }
    buffer<bf16>& rms_bo() { return rms_; }
    buffer<bf16>& rope_bo() { return rope_; }

    /// Stage cos/sin for n rows (padded to L_TOKENS) into rope_ BO and ranged-sync.
    void stage_rope_fast(const float* cos, const float* sin, int n) {
        const attn_layout& t = eng_->t;
        const size_t R = (size_t)t.ROPE_DIM_, half = R / 2;
        bf16* rp = rope_.data();
        for (int r = 0; r < t.L_TOKENS; ++r) {
            const int src = std::min(r, n - 1);
            for (size_t j = 0; j < half; ++j) {
                rp[r * R + j]        = (bf16)cos[src * R + j];
                rp[r * R + half + j] = (bf16)sin[src * R + j];
            }
        }
        rope_.sync_to_device((size_t)t.L_TOKENS * R);
    }

    void set_seen_fast(int n) { seen_ = n; }""",
    )


def patch_delta_verify_layer(engine: Path) -> None:
    hpp = engine / "verify/npu/delta_verify_layer.hpp"
    replace_once(
        hpp,
        """#include "verify/npu/delta_sequence.hpp\"""",
        """#include "common/npu/fast_mtp4_runtime.hpp"
#include "verify/npu/delta_sequence.hpp\"""",
    )
    replace_once(
        hpp,
        """struct delta_engine {
    npu_app             app;
    delta_verify_layout t;
    /// Whether the S replay runs on a worker. False costs ~2-9 ms per layer per
    /// window; it exists so a suspected race can be ruled out in one run.
    bool                overlap = true;

    delta_engine(npu_app a, const delta_verify_layout& layout)
        : app(std::move(a)), t(layout) {
        const char* env = std::getenv("FLM_Q38_DELTA_SYNC");
        overlap = !(env && env[0] == '1');
        gen_delta_layer_seq(app.seq(), t);
    }
};""",
        """struct delta_engine {
    npu_app              app;      ///< single-layer fallback (0 -> layer_out_offset, s_in_slot=0)
    std::vector<npu_app> app_ab;   ///< ping-pong even: slot_A -> slot_B, indexed by s_in_slot [0..2*L-1]
    std::vector<npu_app> app_ba;   ///< ping-pong odd:  slot_B -> slot_A, indexed by s_in_slot [0..2*L-1]
    mtp_switch_hub*      hub = nullptr;
    delta_verify_layout  t;
    bool                 overlap = true;

    delta_engine(npu_app_manager* mgr, mtp_switch_hub* sw_hub,
                 const delta_verify_layout& layout)
        : app(mgr->create_app()), hub(sw_hub), t(layout) {
        const char* env = std::getenv("FLM_Q38_DELTA_SYNC");
        overlap = !(env && env[0] == '1');
        attach_fast_elf_writer(app);
        const size_t slot_b = (size_t)(t.L_TOKENS + 1) * (size_t)t.D;
        gen_delta_layer_seq_io(app.seq(), t, 0, t.layer_out_offset, /*arena_in_kv=*/true, -1, 0);
        app_ab.reserve((size_t)t.s_num_slots);
        app_ba.reserve((size_t)t.s_num_slots);
        for (int s = 0; s < t.s_num_slots; ++s) {
            app_ab.push_back(mgr->create_app());
            app_ba.push_back(mgr->create_app());
            attach_fast_elf_writer(app_ab.back());
            attach_fast_elf_writer(app_ba.back());
            gen_delta_layer_seq_io(app_ab.back().seq(), t, 0,      slot_b, /*arena_in_kv=*/true, -1, s);
            gen_delta_layer_seq_io(app_ba.back().seq(), t, slot_b, 0,      /*arena_in_kv=*/true, -1, s);
        }
    }
};""",
    )
    replace_once(
        hpp,
        """            // The next window of the SAME layer starts from the state this
            // layer's last window is still folding. Overlap is across layers,
            // never within one -- so the join is here and not at the top.
            DPROF_V(delta_join_us, _join());

            DPROF_V(delta_write_x_us, _write_x(x + (size_t)base * D, n));
            DPROF_V(delta_state_us,   _write_state_in());
            DPROF_COUNT(delta_passes);

            const ert_cmd_state st = DPROF_T(delta_dispatch_us,
                eng_->app(x_, w_->weights(), rms_, aux_, kv_));
            if (st != ERT_CMD_STATE_COMPLETED)
                throw std::runtime_error(
                    "npu_delta_layer(" + std::to_string(layer_) +
                    "): dispatch state " + std::to_string((int)st) +
                    " -- a timeout is a sequence bug, not a numerical one");

            DPROF_V(delta_read_us, x_.sync_from_device(); kv_.sync_from_device());

            const bf16* h2 = x_.data() + t.layer_out_offset;
            float* yi = y + (size_t)base * D;
            DPROF_V(delta_widen_us, q38simd::bf16_to_f32(yi, h2, (size_t)n * D));

            DPROF_V(delta_carry_us, _carry_conv(n); _stage_arena(); cpu_.advance(n));

            // Everything the fold reads is now off the BOs: the arena is in
            // arena_stage_ and S_0 is cpu_'s own heap. So the next layer may
            // dispatch immediately, and this layer's BOs are not touched again
            // until its own next window.
            if (eng_->overlap)
                replay_ = std::async(std::launch::async,
                                     [this, n] { _replay(n); });
            else
                _replay(n);""",
        """            DPROF_V(delta_join_us, _join());
            _sync_s_to_cpu();

            DPROF_V(delta_write_x_us, _write_x(x + (size_t)base * D, n));
            DPROF_V(delta_state_us,   _write_state_in());
            DPROF_COUNT(delta_passes);

            if (eng_->hub && eng_->hub->active()) {
                eng_->hub->run_base_single(
                    eng_->app.create_run(x_, w_->weights(), rms_, aux_, kv_),
                    "npu_delta_layer::forward");
            } else {
                const ert_cmd_state st = DPROF_T(delta_dispatch_us,
                    eng_->app(x_, w_->weights(), rms_, aux_, kv_));
                if (st != ERT_CMD_STATE_COMPLETED)
                    throw std::runtime_error(
                        "npu_delta_layer(" + std::to_string(layer_) +
                        "): dispatch state " + std::to_string((int)st) +
                        " -- a timeout is a sequence bug, not a numerical one");
            }

            const size_t s_out_off = t.s_slot_offset(t.L_TOKENS + (n - 1));
            DPROF_V(delta_read_us,
                x_.sync_range_from_device_exact(t.layer_out_offset * sizeof(bf16),
                                                (size_t)t.L_TOKENS * D * sizeof(bf16));
                kv_.sync_range_from_device_exact(t.conv_out_offset * sizeof(bf16),
                                                 t.conv_out_words * sizeof(bf16));
                kv_.sync_range_from_device_exact(s_out_off * sizeof(bf16),
                                                 t.s_words * sizeof(bf16)));
            kv_dirty_ = true;
            s_on_device_only_ = false;
            active_s_slot_ = 0;

            const bf16* h2 = x_.data() + t.layer_out_offset;
            float* yi = y + (size_t)base * D;
            DPROF_V(delta_widen_us, q38simd::bf16_to_f32(yi, h2, (size_t)n * D));

            DPROF_V(delta_carry_us,
                _carry_conv(n);
                std::memcpy(cpu_.recurrent_state_mut().data(),
                            kv_.data() + s_out_off, t.s_words * sizeof(bf16));
                cpu_.advance(n));""",
    )
    replace_once(
        hpp,
        """    void reset() override { _join(); cpu_.reset(); last_window_ = -1; }""",
        """    void reset() override { _join(); cpu_.reset(); last_window_ = -1; kv_dirty_ = true; s_on_device_only_ = false; active_s_slot_ = 0; }""",
    )
    replace_once(
        hpp,
        """    void save_state(qwen38::state_slot slot) override {
        _join();
        cpu_.save_state(shadow_[qwen38::slot_index(slot)].data());
        _mark_saved(slot);
    }
    void restore_state(qwen38::state_slot slot) override {
        _join();
        _check_saved(slot, "npu_delta_layer");
        cpu_.load_state(shadow_[qwen38::slot_index(slot)].data());
    }""",
        """    void save_state(qwen38::state_slot slot) override {
        _join();
        _sync_s_to_cpu();
        cpu_.save_state(shadow_[qwen38::slot_index(slot)].data());
        _mark_saved(slot);
    }
    void restore_state(qwen38::state_slot slot) override {
        _join();
        _check_saved(slot, "npu_delta_layer");
        cpu_.load_state(shadow_[qwen38::slot_index(slot)].data());
        kv_dirty_ = true;
        s_on_device_only_ = false;
        active_s_slot_ = 0;
    }""",
    )
    replace_once(
        hpp,
        """    void export_blob(void* dst) override { _join(); cpu_.save_state(dst); }
    void import_blob(const void* src) override {
        _join();
        cpu_.load_state(src);
        last_window_ = -1;   // no forward() has produced an arena for this state
    }""",
        """    void export_blob(void* dst) override { _join(); _sync_s_to_cpu(); cpu_.save_state(dst); }
    void import_blob(const void* src) override {
        _join();
        cpu_.load_state(src);
        last_window_ = -1;
        kv_dirty_ = true;
        s_on_device_only_ = false;
        active_s_slot_ = 0;
    }""",
    )
    replace_once(
        hpp,
        """        _join();
        cpu_.load_state(shadow_[qwen38::slot_index(slot)].data());
        if (accept_len == 0) return;          // exactly restore_state()

        _carry_conv(accept_len);
        cpu_.advance(accept_len);
        if (eng_->overlap)
            replay_ = std::async(std::launch::async,
                                 [this, accept_len] { _replay(accept_len); });
        else
            _replay(accept_len);""",
        """        _join();
        cpu_.load_state(shadow_[qwen38::slot_index(slot)].data());
        kv_dirty_ = true;
        s_on_device_only_ = false;
        active_s_slot_ = 0;
        if (accept_len == 0) return;

        const size_t s_out_off = t.s_slot_offset(t.L_TOKENS + (accept_len - 1));
        kv_.sync_range_from_device_exact(t.conv_out_offset * sizeof(bf16), t.conv_out_words * sizeof(bf16));
        kv_.sync_range_from_device_exact(s_out_off * sizeof(bf16), t.s_words * sizeof(bf16));
        _carry_conv(accept_len);
        std::memcpy(cpu_.recurrent_state_mut().data(),
                    kv_.data() + s_out_off, t.s_words * sizeof(bf16));
        cpu_.advance(accept_len);""",
    )
    replace_once(
        hpp,
        """    cpu_ref::delta_net_layer& inner() { _join(); return cpu_; }""",
        """    cpu_ref::delta_net_layer& inner() { _join(); _sync_s_to_cpu(); kv_dirty_ = true; return cpu_; }""",
    )
    replace_once(
        hpp,
        """    buffer<bf16>& hidden_states() { return x_; }
    buffer<bf16>& kv_cache()      { return kv_; }""",
        """    buffer<bf16>& hidden_states() { return x_; }
    buffer<bf16>& kv_cache()      { return kv_; }
    buffer<bf16>& rms_bo()        { return rms_; }
    buffer<bf16>& aux_bo()        { return aux_; }

    void mark_kv_dirty() { kv_dirty_ = true; }
    bool is_kv_dirty() const { return kv_dirty_; }
    int  active_s_slot() const { return active_s_slot_; }

    /// Ensure kv_ conv_in + S slot 0 matches cpu_ on device before the 32-layer runlist.
    void ensure_state_staged_fast() {
        _join();
        if (!kv_dirty_) return;
        _write_state_in();
        kv_dirty_ = false;
    }

    /// Fast commit after run_verify_fast: NPU already wrote exact S_out[0..L-1] into
    /// the alternate bank of kv_, so we only carry the 60 KB conv window and advance
    /// active_s_slot_ (0 CPU fold, 0 S memcpy, 0 S sync -> bit-exact greedy == MTP).
    void fold_and_stage_fast(int commit) {
        const delta_verify_layout& t = eng_->t;
        if (commit <= 0) return;
        kv_.sync_range_from_device_exact(
            t.conv_out_offset * sizeof(bf16),
            t.conv_out_words * sizeof(bf16));
        _carry_conv(commit);
        const bf16* src_conv = kv_.data() + t.conv_out_offset + t.conv_out_at(commit);
        std::memcpy(kv_.data(), src_conv, t.conv_words * sizeof(bf16));
        kv_.sync_range_to_device_exact(0, t.conv_words * sizeof(bf16));
        const int next_bank = (active_s_slot_ < t.L_TOKENS) ? t.L_TOKENS : 0;
        active_s_slot_ = next_bank + (commit - 1);
        cpu_.advance(commit);
        kv_dirty_ = false;
        s_on_device_only_ = true;
    }""",
    )
    replace_once(
        hpp,
        """    void _write_state_in() {
        const delta_verify_layout& t = eng_->t;
        const std::vector<float>& S = cpu_.recurrent_state();
        const size_t sf = (size_t)t.v_heads * t.qk_head_dim * t.v_head_dim;
        if (S.size() != sf)
            throw std::runtime_error("npu_delta_layer: the CPU layer's state is "
                                     "not [v_heads][qk_head_dim][v_head_dim]");
        std::memcpy(reinterpret_cast<float*>(kv_.data() + t.s_offset),
                    S.data(), sf * sizeof(float));

        // Taps k = 0 .. conv_kernel_size - 2 are contiguous on both sides -- the
        // device's row k is the CPU's row k + 1 and neither is strided -- so the
        // whole shift is one vectorised narrow, not a nest.
        const std::vector<float>& win = cpu_.conv_window();
        const size_t CD = (size_t)t.conv_dim;
        q38simd::f32_to_bf16(kv_.data(), win.data() + CD,
                             (size_t)(t.conv_kernel_size - 1) * CD);

        kv_.sync_to_device();
    }""",
        """    void _sync_s_to_cpu() {
        if (!s_on_device_only_) return;
        const delta_verify_layout& t = eng_->t;
        const size_t off = t.s_slot_offset(active_s_slot_);
        kv_.sync_range_from_device_exact(off * sizeof(bf16), t.s_words * sizeof(bf16));
        std::memcpy(cpu_.recurrent_state_mut().data(),
                    kv_.data() + off, t.s_words * sizeof(bf16));
        s_on_device_only_ = false;
    }

    void _write_state_in() {
        const delta_verify_layout& t = eng_->t;
        const std::vector<float>& S = cpu_.recurrent_state();
        const size_t sf = (size_t)t.v_heads * t.qk_head_dim * t.v_head_dim;
        if (S.size() != sf)
            throw std::runtime_error("npu_delta_layer: the CPU layer's state is "
                                     "not [v_heads][qk_head_dim][v_head_dim]");
        const size_t s0_off = t.s_slot_offset(0);
        std::memcpy(reinterpret_cast<float*>(kv_.data() + s0_off),
                    S.data(), sf * sizeof(float));

        const std::vector<float>& win = cpu_.conv_window();
        const size_t CD = (size_t)t.conv_dim;
        q38simd::f32_to_bf16(kv_.data(), win.data() + CD,
                             (size_t)(t.conv_kernel_size - 1) * CD);

        kv_.sync_range_to_device_exact(0, t.conv_words * sizeof(bf16));
        kv_.sync_range_to_device_exact(s0_off * sizeof(bf16), t.s_words * sizeof(bf16));
        active_s_slot_ = 0;
        s_on_device_only_ = false;
    }""",
    )
    replace_once(
        hpp,
        """    void _stage_arena() {
        const delta_verify_layout& t = eng_->t;
        std::memcpy(arena_stage_.data(), x_.data() + t.arena_offset,
                    arena_stage_.size() * sizeof(bf16));
    }""",
        """    void _stage_arena() {
        const delta_verify_layout& t = eng_->t;
        std::memcpy(arena_stage_.data(), kv_.data() + t.kv_arena_offset,
                    arena_stage_.size() * sizeof(bf16));
    }""",
    )
    replace_once(
        hpp,
        """        x_.sync_from_device();
        const bf16* blk = x_.data() + t.arena_offset + t.arena_at(head, tok);""",
        """        kv_.sync_range_from_device_exact(t.kv_arena_offset * sizeof(bf16),
                                         t.arena_words * sizeof(bf16));
        const bf16* blk = kv_.data() + t.kv_arena_offset + t.arena_at(head, tok);""",
    )
    replace_once(
        hpp,
        """    int                   last_window_ = -1;""",
        """    int                   last_window_      = -1;
    bool                  kv_dirty_         = true;
    int                   active_s_slot_    = 0;
    bool                  s_on_device_only_ = false;""",
    )


def patch_layer_stack(engine: Path) -> None:
    hpp = engine / "common/layer_stack.hpp"
    replace_once(
        hpp,
        """#include "verify/npu/delta_verify_layer.hpp\"""",
        """#include "common/npu/fast_mtp4_runtime.hpp"
#include "common/npu/lm_head8_op.hpp"
#include "verify/npu/delta_verify_layer.hpp"
#include <chrono>
#include <future>
#include <omp.h>""",
    )
    replace_once(
        hpp,
        """    ~layer_stack() { layers_.clear(); }""",
        """    ~layer_stack() { join_pending_fold(); layers_.clear(); }""",
    )
    replace_once(
        hpp,
        """        if (!npu) throw std::runtime_error("layer_stack::build: no device");
        npu_app_manager* mgr = npu->register_xclbin(xclbin_path);
        attn_eng_ = std::make_unique<q38npu::attn_engine>(
            mgr->create_app(),
            q38npu::attn_layout::build(max_len, /*L=*/8),
            q38npu::attn_rtp_addresses{});

        layers_.reserve(desc.layer_types.size());
        npu_attn_.assign(desc.layer_types.size(), nullptr);
        attn_halves_.resize(desc.layer_types.size());
        delta_halves_.assign(desc.layer_types.size(), nullptr);
        npu_delta_.assign(desc.layer_types.size(), nullptr);

        // Before the loop, and this is the one ordering constraint in build():
        // a delta-net layer's 212 MB projection BO is a *constructor argument*
        // to the NPU form of that layer, so it has to exist before the layer
        // does. Staging one per layer inside the loop instead would be the same
        // 10.66 GB a second time.
        _build_delta_proj(w, desc, npu, proj_xclbin_path);
        _build_delta_verify(desc, npu, delta_verify_xclbin_path);""",
        """        if (!npu) throw std::runtime_error("layer_stack::build: no device");
        join_pending_fold();

        // Register deltanet_layer_4 first as the base hw_context for qwen3_5_mtp.switches.
        if (!std::filesystem::exists(delta_verify_xclbin_path))
            throw std::runtime_error("layer_stack: missing " + delta_verify_xclbin_path);
        npu_app_manager* delta_mgr = npu->register_xclbin(delta_verify_xclbin_path);
        const std::string xclbin_dir = std::filesystem::path(delta_verify_xclbin_path).parent_path().string();
        switch_hub_.init(delta_mgr, xclbin_dir, npu->is_preemption_enabled());

        npu_app_manager* attn_mgr = switch_hub_.active()
            ? switch_hub_.base_mgr
            : npu->register_xclbin(xclbin_path);

        attn_eng_ = std::make_unique<q38npu::attn_engine>(
            attn_mgr, &switch_hub_,
            q38npu::attn_layout::build(max_len, /*L=*/4),
            q38npu::attn_rtp_addresses{});

        layers_.reserve(desc.layer_types.size());
        npu_attn_.assign(desc.layer_types.size(), nullptr);
        attn_halves_.resize(desc.layer_types.size());
        delta_halves_.assign(desc.layer_types.size(), nullptr);
        npu_delta_.assign(desc.layer_types.size(), nullptr);

        _build_delta_proj(w, desc, npu, proj_xclbin_path);
        delta_verify_eng_ = std::make_unique<q38npu::delta_engine>(
            delta_mgr, &switch_hub_,
            q38npu::delta_verify_layout::build(desc.delta, /*L=*/4));

        // Shared 72 KiB ping-pong hidden-state BO:
        //   [slot_A (4*D) | model.norm.weight (1*D) | slot_B (4*D)].
        // Placing model.norm.weight right after slot_A allows lm_head_q4k_4 to fuse
        // directly onto the tail of layer 31 via attn_then_lm with zero host copy.
        h_buf_ = delta_mgr->create_bo_buffer<bf16>((size_t)(2 * 4 + 1) * (size_t)desc.D);
        h_buf_.memset((bf16)0);
        if (w.has("model.norm.weight")) {
            const std::vector<float> nw = w.f32("model.norm.weight");
            if (nw.size() == (size_t)desc.D) {
                q38simd::f32_to_bf16(h_buf_.data() + (size_t)4 * (size_t)desc.D, nw.data(), (size_t)desc.D);
                has_norm_in_hbuf_ = true;
            }
        }
        h_buf_.sync_to_device();""",
    )
    replace_once(
        hpp,
        """        _build_prefill_attn(w, npu, prefill_xclbin_path);
        _build_prefill_proj(npu, proj_xclbin_path);
        _build_delta_net(desc, npu, deltanet_xclbin_path, conv_xclbin_path);
    }""",
        """        _build_prefill_attn(w, npu, prefill_xclbin_path);
        _build_prefill_proj(npu, proj_xclbin_path);
        _build_delta_net(desc, npu, deltanet_xclbin_path, conv_xclbin_path);

        // Verify ping-pong parity: even layers must be DeltaNet (A->B), odd layers B->A,
        // and total layer count must be even so final output lands in slot_A (offset 0).
        can_fast_runlist_ = (!layers_.empty() && (layers_.size() % 2 == 0));
        for (size_t i = 0; i < layers_.size(); ++i) {
            if ((i % 2 == 0) && npu_attn_[i] != nullptr) can_fast_runlist_ = false;
            if (npu_attn_[i] == nullptr && npu_delta_[i] == nullptr) can_fast_runlist_ = false;
        }
        delta_indices_.clear();
        attn_indices_.clear();
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (npu_delta_[i]) delta_indices_.push_back((int)i);
            if (npu_attn_[i])  attn_indices_.push_back((int)i);
        }
    }

    q38npu::mtp_switch_hub* switch_hub() { return &switch_hub_; }
    bool can_fast_runlist() const { return can_fast_runlist_; }
    const bf16* fast_hidden_bf16() const { return h_buf_.data(); }

    void join_pending_fold() const {
        if (pending_fold_.valid()) pending_fold_.get();
    }

    /// Execute all 32 layers (and optionally fuse lm_head_q4k_4 onto layer 31 via attn_then_lm)
    /// in chunked shared-context xrt::runlists (default 16 layers/chunk to stay well within
    /// Windows WDDM NPU page-in residency limits).
    /// Leaves h_buf_ slot_A holding [L][D] BF16 final hidden states and widens them into y_out [L][D] FP32.
    /// Does NOT advance attention seen_ or mutate DeltaNet state until commit_verify_fast*() is called.
    void run_verify_fast(const float* x_in, int L, const float* cos, const float* sin, float* y_out,
                         q38npu::npu_lm_head_8* fused_lm = nullptr,
                         std::vector<int>* fused_tokens = nullptr) {
        const bool timing = _env_timing();
        using clk = std::chrono::steady_clock;
        auto us = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto t0 = clk::now();
        join_pending_fold();
        const auto t1 = clk::now();

        const int L_TOK = 4;
        const size_t D = (size_t)attn_eng_->t.D;
        const int ctx = attention_cache_len();
        if (ctx < 0 || ctx + L_TOK > attn_eng_->t.MAX_L)
            throw std::runtime_error("layer_stack::run_verify_fast: KV cache overflow at ctx=" + std::to_string(ctx));

        // 1. Stage input embeddings into h_buf_ slot_A (padded by repeating row L-1).
        bf16* xd = h_buf_.data();
        q38simd::f32_to_bf16(xd, x_in, (size_t)L * D);
        for (int r = L; r < L_TOK; ++r)
            std::memcpy(xd + (size_t)r * D, xd + (size_t)(L - 1) * D, D * sizeof(bf16));
        h_buf_.sync_to_device((size_t)L_TOK * D);

        // 2. Stage RoPE cos/sin for all 8 attention layers and update attn_ba sequence once.
        for (int idx : attn_indices_)
            npu_attn_[idx]->stage_rope_fast(cos, sin, L);
        attn_eng_->set_ctx_ba(ctx);

        // 3. Stage any dirty DeltaNet layers' conv_in+S_in (0 ms on steady-state cycles).
        bool any_dirty = false;
        for (int idx : delta_indices_) {
            if (npu_delta_[idx]->is_kv_dirty()) {
                any_dirty = true;
                break;
            }
        }
        if (any_dirty) {
            const int nd = (int)delta_indices_.size();
#pragma omp parallel for schedule(dynamic, 1)
            for (int k = 0; k < nd; ++k) {
                npu_delta_[delta_indices_[k]]->ensure_state_staged_fast();
            }
        }
        const auto t2 = clk::now();

        // 4. Execute all 32 layers on NPU (and optionally fuse lm_head onto layer 31 via attn_then_lm).
        bool did_fuse_lm = false;
#if !defined(FLM_USE_HRX)
        if (switch_hub_.active()) {
            static const bool allow_fuse = [] {
                const char* e = std::getenv("ONWX_MTP_NO_FUSE");
                return !(e && e[0] == '1');
            }();
            const bool fuse_lm = allow_fuse && has_norm_in_hbuf_ && fused_lm != nullptr &&
                                 fused_tokens != nullptr && !layers_.empty() &&
                                 npu_attn_[layers_.size() - 1] != nullptr;
            qwen3_5vl_array_lock lock(true);
            static const size_t CHUNK_LAYERS = [] {
                if (const char* e = std::getenv("ONWX_MTP_CHUNK_LAYERS")) {
                    int v = std::atoi(e);
                    if (v >= 4 && v <= 32 && (v % 4) == 0) return (size_t)v;
                }
                return (size_t)16;
            }();
            for (size_t base = 0; base < layers_.size(); base += CHUNK_LAYERS) {
                const size_t end = std::min(base + CHUNK_LAYERS, layers_.size());
                xrt::runlist rl = switch_hub_.base_mgr->create_runlist();
                rl.add(switch_hub_.sw.make_run("cold_delta"));
                for (size_t i = base; i < end; ++i) {
                    if (npu_delta_[i]) {
                        auto* dl = npu_delta_[i];
                        const int slot = dl->active_s_slot();
                        npu_app& a = (i % 2 == 0) ? delta_verify_eng_->app_ab[slot] : delta_verify_eng_->app_ba[slot];
                        rl.add(a.create_run(h_buf_, dl->delta_weights()->weights(),
                                            dl->rms_bo(), dl->aux_bo(), dl->kv_cache()));
                    } else {
                        auto* al = npu_attn_[i];
                        rl.add(switch_hub_.sw.make_run("delta_then_attn"));
                        rl.add(attn_eng_->app_ba.create_run(h_buf_, al->weights(),
                                                            al->rms_bo(), al->rope_bo(), al->cache()));
                        if (fuse_lm && i + 1 == layers_.size()) {
                            rl.add(switch_hub_.sw.make_run("attn_then_lm"));
                            rl.add(fused_lm->create_full_run_with_x(h_buf_));
                            rl.add(switch_hub_.sw.make_run("lm_then_delta"));
                            did_fuse_lm = true;
                        } else {
                            rl.add(switch_hub_.sw.make_run("attn_then_delta"));
                        }
                    }
                }
                rl.execute();
                flm::npu::wait_for_completion(rl, "verify_chunk_runlist");
            }
        } else {
            for (size_t i = 0; i < layers_.size(); ++i) {
                if (npu_delta_[i]) {
                    auto* dl = npu_delta_[i];
                    const int slot = dl->active_s_slot();
                    npu_app& a = (i % 2 == 0) ? delta_verify_eng_->app_ab[slot] : delta_verify_eng_->app_ba[slot];
                    a(h_buf_, dl->delta_weights()->weights(),
                      dl->rms_bo(), dl->aux_bo(), dl->kv_cache());
                } else {
                    auto* al = npu_attn_[i];
                    attn_eng_->app_ba(h_buf_, al->weights(),
                                      al->rms_bo(), al->rope_bo(), al->cache());
                }
            }
        }
#else
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (npu_delta_[i]) {
                auto* dl = npu_delta_[i];
                const int slot = dl->active_s_slot();
                npu_app& a = (i % 2 == 0) ? delta_verify_eng_->app_ab[slot] : delta_verify_eng_->app_ba[slot];
                a(h_buf_, dl->delta_weights()->weights(),
                  dl->rms_bo(), dl->aux_bo(), dl->kv_cache());
            } else {
                auto* al = npu_attn_[i];
                attn_eng_->app_ba(h_buf_, al->weights(),
                                  al->rms_bo(), al->rope_bo(), al->cache());
            }
        }
#endif
        const auto t3 = clk::now();

        // 5. Read back slot_A (32 KiB) and widen L rows to FP32 for last_hidden/mtp_hist.
        h_buf_.sync_from_device((size_t)L_TOK * D);
        q38simd::bf16_to_f32(y_out, h_buf_.data(), (size_t)L * D);
        if (did_fuse_lm && fused_lm && fused_tokens) {
            *fused_tokens = fused_lm->sync_and_argmax_full(L);
        }
        const auto t4 = clk::now();

        if (timing) {
            header_print("onwx-timing",
                "verify32(L=" << L << ",ctx=" << ctx << ",sw=" << (switch_hub_.active() ? 1 : 0)
                << ",fuse=" << (did_fuse_lm ? 1 : 0)
                << "): join=" << us(t0, t1) << "ms stage=" << us(t1, t2)
                << "ms npu32=" << us(t2, t3) << "ms read=" << us(t3, t4) << "ms");
        }
    }

    void commit_verify_fast_from(int base_ctx, int commit) {
        join_pending_fold();
        for (int idx : attn_indices_)
            npu_attn_[idx]->set_seen_fast(base_ctx + commit);
        if (commit <= 0) return;

        auto do_fold = [this, commit]() {
            const int nd = (int)delta_indices_.size();
            const int nt = std::max(1, omp_get_max_threads() - 1);
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
            for (int k = 0; k < nd; ++k) {
                npu_delta_[delta_indices_[k]]->fold_and_stage_fast(commit);
            }
        };
        if (delta_verify_eng_->overlap) {
            pending_fold_ = std::async(std::launch::async, do_fold);
        } else {
            do_fold();
        }
    }

    void rollback_verify_fast(int base_ctx) {
        join_pending_fold();
        for (int idx : attn_indices_)
            npu_attn_[idx]->set_seen_fast(base_ctx);
    }""",
    )
    replace_once(
        hpp,
        """        if (npu_delta_[(size_t)i]) return &npu_delta_[(size_t)i]->inner();""",
        """        join_pending_fold();
        if (npu_delta_[(size_t)i]) return &npu_delta_[(size_t)i]->inner();""",
    )
    replace_once(
        hpp,
        """    void reset() { for (auto& l : layers_) l->reset(); }""",
        """    void reset() { join_pending_fold(); for (auto& l : layers_) l->reset(); }""",
    )
    replace_once(
        hpp,
        """    void save_state(state_slot s)    { for (auto& l : layers_) l->save_state(s); }
    void restore_state(state_slot s) { for (auto& l : layers_) l->restore_state(s); }""",
        """    void save_state(state_slot s)    { join_pending_fold(); for (auto& l : layers_) l->save_state(s); }
    void restore_state(state_slot s) { join_pending_fold(); for (auto& l : layers_) l->restore_state(s); }""",
    )
    replace_once(
        hpp,
        """        delta_verify_eng_ = std::make_unique<q38npu::delta_engine>(
            mgr->create_app(),
            q38npu::delta_verify_layout::build(desc.delta, /*L=*/8));""",
        """        delta_verify_eng_ = std::make_unique<q38npu::delta_engine>(
            mgr, &switch_hub_,
            q38npu::delta_verify_layout::build(desc.delta, /*L=*/4));""",
    )
    replace_once(
        hpp,
        """    std::vector<cpu_ref::delta_net_layer*>                 delta_halves_;
};""",
        """    std::vector<cpu_ref::delta_net_layer*>                 delta_halves_;
    q38npu::mtp_switch_hub                                 switch_hub_;
    buffer<bf16>                                           h_buf_;
    bool                                                   has_norm_in_hbuf_ = false;
    bool                                                   can_fast_runlist_ = false;
    std::vector<int>                                       delta_indices_;
    std::vector<int>                                       attn_indices_;
    mutable std::future<void>                              pending_fold_;

    static bool _env_timing() {
        static const bool on = [] {
            const char* e = std::getenv("ONWX_MTP_TIMING");
            return e && std::strcmp(e, "1") == 0;
        }();
        return on;
    }
};""",
    )


def patch_verify_cpu(engine: Path) -> None:
    hpp = engine / "verify/verify_cpu.hpp"
    replace_once(
        hpp,
        """#include <cstdlib>
#include <string>""",
        """#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>""",
    )
    replace_once(
        hpp,
        """        if (head_ && head_->vocab() != (int)desc_->vocab_size)
            throw std::runtime_error(
                "verify: the host lm_head projects " + std::to_string(head_->vocab()) +
                " tokens but the config says " +
                std::to_string(desc_->vocab_size));
    }

    void snapshot() override {
        stack_->save_state(state_slot::speculative);
        held_ = true;
    }

    void rollback() override {
        if (!held_) throw std::runtime_error("verify: rollback without snapshot");
        stack_->restore_state(state_slot::speculative);
        held_ = false;
    }

    void discard() override { held_ = false; }""",
        """        if (head_ && head_->vocab() != (int)desc_->vocab_size)
            throw std::runtime_error(
                "verify: the host lm_head projects " + std::to_string(head_->vocab()) +
                " tokens but the config says " +
                std::to_string(desc_->vocab_size));
        norm_w_bf16_.resize(desc_->D);
        q38simd::f32_to_bf16(norm_w_bf16_.data(), norm_w_->data(), desc_->D);
    }

    void snapshot() override {
        if (_use_fast_path()) {
            saved_ctx_ = stack_->attention_cache_len();
            pending_fast_rows_ = 0;
            held_ = true;
            fast_held_ = true;
            return;
        }
        stack_->save_state(state_slot::speculative);
        held_ = true;
        fast_held_ = false;
    }

    void rollback() override {
        if (!held_) throw std::runtime_error("verify: rollback without snapshot");
        if (fast_held_) {
            stack_->rollback_verify_fast(saved_ctx_);
            pending_fast_rows_ = 0;
            held_ = false;
            fast_held_ = false;
            return;
        }
        stack_->restore_state(state_slot::speculative);
        held_ = false;
    }

    void discard() override {
        if (fast_held_) {
            if (pending_fast_rows_ > 0)
                stack_->commit_verify_fast_from(saved_ctx_, pending_fast_rows_);
            pending_fast_rows_ = 0;
            held_ = false;
            fast_held_ = false;
            return;
        }
        held_ = false;
    }""",
    )
    replace_once(
        hpp,
        """    void commit_prefix(int accept_len) override {
        if (!held_)
            throw std::runtime_error("verify: commit_prefix without snapshot");
        stack_->commit_prefix(state_slot::speculative, accept_len);
        held_ = false;
    }""",
        """    void commit_prefix(int accept_len) override {
        if (!held_)
            throw std::runtime_error("verify: commit_prefix without snapshot");
        if (fast_held_) {
            stack_->commit_verify_fast_from(saved_ctx_, accept_len);
            pending_fast_rows_ = 0;
            held_ = false;
            fast_held_ = false;
            return;
        }
        stack_->commit_prefix(state_slot::speculative, accept_len);
        held_ = false;
    }""",
    )
    replace_once(
        hpp,
        """        float* x = bufs_.x.data();
        float* y = bufs_.y.data();
        const bool tapping = taps_ && taps_->enabled();
        if (tapping) taps_->begin(L);
        for (uint32_t i = 0; i < desc_->num_hidden_layers; i++) {
            decoder_layer& layer = (*stack_)[(int)i];
            if (layer.is_full_attention()) attn_block_.forward(layer, x, L, y);
            else                           linear_block_.forward(layer, x, L, y);
            std::memcpy(x, y, (size_t)L * desc_->D * sizeof(float));
            if (tapping) taps_->capture((int)i, x, L);
        }
        rows_ = L;""",
        """        float* x = bufs_.x.data();
        float* y = bufs_.y.data();
        const bool tapping = taps_ && taps_->enabled();
        if (!tapping && _use_fast_path() && L <= q38npu::npu_lm_head_8::ROWS) {
            const int ctx_before = stack_->attention_cache_len();
            std::vector<int> out;
            stack_->run_verify_fast(x, L, bufs_.cos.data(), bufs_.sin.data(), x, head8_, &out);
            rows_ = L;

            if (out.empty()) {
                const auto lm_t0 = std::chrono::steady_clock::now();
                out = head8_->run_verify_bf16(
                    stack_->fast_hidden_bf16(), L, norm_w_bf16_.data());
                const auto lm_t1 = std::chrono::steady_clock::now();
                if (_env_timing()) {
                    const double lm_ms = std::chrono::duration<double, std::milli>(lm_t1 - lm_t0).count();
                    header_print("onwx-timing", "lm_verify(L=" << L << "): " << lm_ms << "ms");
                }
            }
            logits_scattered_ = false;

            if (held_ && fast_held_) {
                pending_fast_rows_ = L;
            } else {
                stack_->commit_verify_fast_from(ctx_before, L);
            }
            DPROF_REPORT(pass, "verify fast pass, " + std::to_string(L) + " rows");
            return out;
        }

        if (tapping) taps_->begin(L);
        for (uint32_t i = 0; i < desc_->num_hidden_layers; i++) {
            decoder_layer& layer = (*stack_)[(int)i];
            if (layer.is_full_attention()) attn_block_.forward(layer, x, L, y);
            else                           linear_block_.forward(layer, x, L, y);
            std::memcpy(x, y, (size_t)L * desc_->D * sizeof(float));
            if (tapping) taps_->capture((int)i, x, L);
        }
        rows_ = L;
        logits_scattered_ = true;""",
    )
    replace_once(
        hpp,
        """    const float* logits(int& rows, int& vocab) const override {
        rows  = rows_;
        vocab = (int)desc_->vocab_size;
        return rows_ ? logits_.data() : nullptr;
    }""",
        """    const float* logits(int& rows, int& vocab) const override {
        rows  = rows_;
        vocab = (int)desc_->vocab_size;
        if (!rows_) return nullptr;
        if (!logits_scattered_) {
            logits_.resize((size_t)rows_ * desc_->vocab_size);
            head8_->scatter_last_logits(logits_.data(), rows_);
            logits_scattered_ = true;
        }
        return logits_.data();
    }""",
    )
    replace_once(
        hpp,
        """    std::vector<float>  logits_;
    int                 rows_ = 0;
    bool                held_ = false;
    bool                fast_rollback_ = _env_fast_rollback();

    static bool _env_fast_rollback() {
        const char* e = std::getenv("FLM_Q38_FAST_ROLLBACK");
        return !(e && e[0] == '0');
    }""",
        """    mutable std::vector<float> logits_;
    mutable bool               logits_scattered_ = true;
    std::vector<bf16>          norm_w_bf16_;
    int                        rows_ = 0;
    int                        saved_ctx_ = 0;
    int                        pending_fast_rows_ = 0;
    bool                       held_ = false;
    bool                       fast_held_ = false;
    bool                       fast_rollback_ = _env_fast_rollback();
    bool                       force_slow_path_ = _env_force_slow_path();

    bool _use_fast_path() const {
        return !force_slow_path_ && stack_->can_fast_runlist();
    }

    static bool _env_fast_rollback() {
        const char* e = std::getenv("FLM_Q38_FAST_ROLLBACK");
        return !(e && e[0] == '0');
    }

    static bool _env_force_slow_path() {
        const char* nr = std::getenv("ONWX_MTP_NO_RUNLIST");
        const char* tr = std::getenv("ONWX_MTP_TRACE_LAYERS");
        return (nr && std::strcmp(nr, "1") == 0) || (tr && std::strcmp(tr, "1") == 0);
    }

    static bool _env_timing() {
        static const bool on = [] {
            const char* e = std::getenv("ONWX_MTP_TIMING");
            return e && std::strcmp(e, "1") == 0;
        }();
        return on;
    }""",
    )


def patch_mtp_draft(engine: Path) -> None:
    # 1. Defensive BF16 / F32 norm staging in mtp_weights.hpp
    w_hpp = engine / "speculate/npu/mtp_weights.hpp"
    replace_once(
        w_hpp,
        """    for (int i = 0; i < 4; i++) {
        if (f.nbytes(s[i]) < n)
            throw std::runtime_error(s[i] + " is shorter than D bf16");
        std::memcpy(dst + (size_t)i * t.D, f.raw(s[i]), n);
    }""",
        """    for (int i = 0; i < 4; i++) {
        if (f.info(s[i]).dtype == "F32") {
            const std::vector<float> tmp = f.f32(s[i]);
            if (tmp.size() < (size_t)t.D)
                throw std::runtime_error(s[i] + " is shorter than D f32");
            for (int c = 0; c < t.D; ++c) {
                uint32_t u;
                std::memcpy(&u, &tmp[(size_t)c], sizeof(u));
                u += 0x7FFFu + ((u >> 16) & 1u);
                dst[(size_t)i * t.D + c] = (uint16_t)(u >> 16);
            }
        } else {
            if (f.nbytes(s[i]) < n)
                throw std::runtime_error(s[i] + " is shorter than D bf16");
            std::memcpy(dst + (size_t)i * t.D, f.raw(s[i]), n);
        }
    }""",
    )
    replace_once(
        w_hpp,
        """    if (f.nbytes(pl + "self_attn.q_norm.weight") < n ||
        f.nbytes(pl + "self_attn.k_norm.weight") < n)
        throw std::runtime_error("an mtp q/k norm gain is shorter than head_dim bf16");
    std::memcpy(rope_tail,        f.raw(pl + "self_attn.q_norm.weight"), n);
    std::memcpy(rope_tail + t.DH, f.raw(pl + "self_attn.k_norm.weight"), n);""",
        """    const std::string qk[2] = {pl + "self_attn.q_norm.weight", pl + "self_attn.k_norm.weight"};
    for (int i = 0; i < 2; ++i) {
        if (f.info(qk[i]).dtype == "F32") {
            const std::vector<float> tmp = f.f32(qk[i]);
            if (tmp.size() < (size_t)t.DH)
                throw std::runtime_error(qk[i] + " is shorter than head_dim f32");
            for (int c = 0; c < t.DH; ++c) {
                uint32_t u;
                std::memcpy(&u, &tmp[(size_t)c], sizeof(u));
                u += 0x7FFFu + ((u >> 16) & 1u);
                rope_tail[(size_t)i * t.DH + c] = (uint16_t)(u >> 16);
            }
        } else {
            if (f.nbytes(qk[i]) < n)
                throw std::runtime_error(qk[i] + " is shorter than head_dim bf16");
            std::memcpy(rope_tail + (size_t)i * t.DH, f.raw(qk[i]), n);
        }
    }""",
    )

    # 2. Shared switch hub + fast ELF writer + fused Draft+LM runlist in mtp_layer.hpp / mtp_sequence.cpp
    seq_cpp = engine / "speculate/npu/mtp_sequence.cpp"
    replace_once(
        seq_cpp,
        """            bds[half],
            it_channel_0,
            {0, 0, 0, (uint32_t)((size_t)half * t.D)},
            {1, 1, 1, (uint32_t)t.D},
            {0, 0, 0, 1},
            -1, 0, false, aggressive_cache""",
        """            bds[half],
            it_channel_0,
            {0, 0, 0, (uint32_t)((size_t)half * t.D)},
            {1, 1, 1, (uint32_t)t.D},
            {0, 0, 0, 1},
            -1, 0, false, no_cache""",
    )
    replace_once(
        seq_cpp,
        """    _move_weights(seq, (size_t)t.D,       (size_t)t.FC_IN, t.w_fc_words());
    _move_weights(seq, (size_t)t.qkv_out, (size_t)t.D,     t.w_qkv_words());
    _move_weights(seq, (size_t)t.DQ,      (size_t)t.D,     t.w_gate_words());

    // --- phase 4: attention -------------------------------------------------
    // The append, waited on per column. This only orders the replay because
    // both are on these same two shims -- npu_dma_wait does not reach across
    // shim tiles. Everything after this point may assume the cache holds
    // context_offset + 1 valid rows.
    //
    // The append is two transfers per column, k on channel 0 and v on channel
    // 1, so both have to be drained. A wait is per shim *and* per channel:
    // waiting only on channel 0 would let the replay start with v still in
    // flight, and the damage would be a plausible-looking output rather than a
    // hang -- and, since the next pass replays the row, drift across dispatches
    // rather than one wrong answer.
    for (int c = 0; c < t.num_attn_columns; c++) {
        seq->npu_dma_wait(attn_col_tiles[c], S2MM, it_channel_0);   // k
        seq->npu_dma_wait(attn_col_tiles[c], S2MM, it_channel_1);   // v
    }

    _move_kv_cache(seq, t, context_offset);""",
        """    _move_weights(seq, (size_t)t.D,       (size_t)t.FC_IN, t.w_fc_words());
    _move_weights(seq, (size_t)t.qkv_out, (size_t)t.D,     t.w_qkv_words());

    // Wait for k/v append immediately after qkv and launch KV replay BEFORE gate (z),
    // overlapping attention replay with gate projection on the 16 proj_main cores.
    for (int c = 0; c < t.num_attn_columns; c++) {
        seq->npu_dma_wait(attn_col_tiles[c], S2MM, it_channel_0);   // k
        seq->npu_dma_wait(attn_col_tiles[c], S2MM, it_channel_1);   // v
    }

    _move_kv_cache(seq, t, context_offset);
    _move_weights(seq, (size_t)t.DQ,      (size_t)t.D,     t.w_gate_words());""",
    )
    l_hpp = engine / "speculate/npu/mtp_layer.hpp"
    replace_once(
        l_hpp,
        """#include "common/cpu_simd.hpp"   // the vectorised fp32 <-> bf16 marshalling
#include "common/npu/decode_prof.hpp"   // DPROF_*, no-ops without DECODE_PROFILE=1
#include "common/rope.hpp"
#include "speculate/npu/mtp_sequence.hpp\"""",
        """#include "common/cpu_simd.hpp"   // the vectorised fp32 <-> bf16 marshalling
#include "common/embedding.hpp"
#include "common/npu/decode_prof.hpp"   // DPROF_*, no-ops without DECODE_PROFILE=1
#include "common/rope.hpp"
#include "common/npu/fast_mtp4_runtime.hpp"
#include "common/npu/lm_head8_op.hpp"
#include "speculate/npu/mtp_sequence.hpp\"""",
    )
    replace_once(
        l_hpp,
        """    npu_mtp_layer(npu_app app, const mtp_layout& layout,
                  const cpu_ref::safetensors& q4nx,
                  const mtp_rtp_addresses& rtp = mtp_rtp_addresses{})
        : app_(std::move(app)), t_(layout), rtp_(rtp) {""",
        """    npu_mtp_layer(npu_app app, const mtp_layout& layout,
                  const cpu_ref::safetensors& q4nx,
                  const mtp_rtp_addresses& rtp = mtp_rtp_addresses{},
                  mtp_switch_hub* hub = nullptr)
        : app_(std::move(app)), hub_(hub), t_(layout), rtp_(rtp) {
        attach_fast_elf_writer(app_);""",
    )
    replace_once(
        l_hpp,
        """        gen_mtp_layer_seq(app_.seq(), t_, ctx_, rtp_);
    }""",
        """        gen_mtp_layer_seq(app_.seq(), t_, ctx_, rtp_);
        e_tmp_.resize((size_t)t_.D);

#if !defined(FLM_USE_HRX)
        if (hub_ && hub_->active() && q4nx.has("model.mtp.norm.weight")) {
            const std::vector<float> mtp_nw = q4nx.f32("model.mtp.norm.weight");
            if (mtp_nw.size() == (size_t)t_.D) {
                const size_t x_sz = std::max(t_.x_words, t_.layer_out_offset + (size_t)5 * (size_t)t_.D);
                for (int s = 0; s < MAX_BATCH_SLOTS; ++s) {
                    auto& sl = slots_[s];
                    sl.app = hub_->base_mgr->create_app();
                    attach_fast_elf_writer(sl.app);
                    sl.x = sl.app.create_bo_buffer<bf16>(x_sz);
                    sl.x.memset((bf16)0);
                    q38simd::f32_to_bf16(sl.x.data() + t_.layer_out_offset + (size_t)4 * (size_t)t_.D,
                                         mtp_nw.data(), (size_t)t_.D);
                    sl.x.sync_to_device();
                    sl.rope = sl.app.create_bo_buffer<bf16>(t_.rope_words);
                    std::memcpy(sl.rope.data(), rope_.data(), t_.rope_words * sizeof(bf16));
                    sl.rope.sync_to_device();
                    sl.seq_ctx = -1;
                    sl.rope_pos = -1;
                }
                slots_ready_ = true;
            }
        }
#endif
    }

    static constexpr int MAX_BATCH_SLOTS = 4;

    bool can_fuse_draft() const {
#if !defined(FLM_USE_HRX)
        return slots_ready_ && hub_ && hub_->active();
#else
        return false;
#endif
    }

    /// Execute `width` (1..4) sequential MTP draft rows AND the truncated-vocab LM head
    /// in ONE single xrt::runlist:
    ///   cold_delta -> delta_then_mtp -> mtp(0..width-1) -> mtp_then_lm -> lm_draft -> lm_then_delta
    int forward_batch_with_lm(const std::vector<int32_t>& ids,
                              const cpu_ref::embedding_table* embed,
                              const float* hidden, int width, int pos0,
                              float* h2_out, npu_lm_head_8* lm_head) {
#if !defined(FLM_USE_HRX)
        if (!can_fuse_draft() || !lm_head || !embed)
            throw std::runtime_error("npu_mtp_layer::forward_batch_with_lm: fusion unavailable");
        if (width < 1 || width > MAX_BATCH_SLOTS)
            throw std::runtime_error("npu_mtp_layer::forward_batch_with_lm: invalid width");
        if (ctx_ + width > t_.MAX_L)
            throw std::runtime_error("npu_mtp_layer: MTP KV cache overflow");

        const size_t D = (size_t)t_.D;
        const int half = t_.ROPE_DIM_ / 2;
        for (int r = 0; r < width; ++r) {
            auto& sl = slots_[r];
            const int c = ctx_ + r;
            if (sl.seq_ctx != c) {
                gen_mtp_layer_seq(sl.app.seq(), t_, c, rtp_);
                sl.seq_ctx = c;
            }
            const int p = pos0 + r;
            if (sl.rope_pos != p) {
                std::vector<float> cos, sin;
                cpu_ref::text_rope_tables(p, 1, cos, sin);
                bf16* rp = sl.rope.data();
                for (int j = 0; j < half; ++j) {
                    rp[j]        = (bf16)cos[j];
                    rp[half + j] = (bf16)sin[j];
                }
                sl.rope.sync_to_device((size_t)t_.ROPE_DIM_);
                sl.rope_pos = p;
            }
            embed->embed_row(ids[(size_t)r], e_tmp_.data());
            bf16* xd = sl.x.data();
            q38simd::f32_to_bf16(xd,     e_tmp_.data(),        D);
            q38simd::f32_to_bf16(xd + D, hidden + (size_t)r * D, D);
            sl.x.sync_to_device(2 * D);
        }

        {
            qwen3_5vl_array_lock lock(true);
            xrt::runlist rl = hub_->base_mgr->create_runlist();
            rl.add(hub_->sw.make_run("cold_delta"));
            rl.add(hub_->sw.make_run("delta_then_mtp"));
            for (int r = 0; r < width; ++r) {
                auto& sl = slots_[r];
                rl.add(sl.app.create_run(sl.x, proj_, rms_, sl.rope, cache_));
            }
            rl.add(hub_->sw.make_run("mtp_then_lm"));
            rl.add(lm_head->create_draft_run_with_x(
                slots_[width - 1].x, (uint32_t)t_.layer_out_offset));
            rl.add(hub_->sw.make_run("lm_then_delta"));
            rl.execute();
            flm::npu::wait_for_completion(rl, "npu_mtp_layer::forward_batch_with_lm");
        }

        ctx_ += width;
        hw_ = std::max(hw_, ctx_ + 8);

        auto& last = slots_[width - 1];
        last.x.sync_range_from_device_exact(t_.layer_out_offset * sizeof(bf16), D * sizeof(bf16));
        q38simd::bf16_to_f32(h2_out, last.x.data() + t_.layer_out_offset, D);
        return lm_head->sync_and_argmax_draft();
#else
        (void)ids; (void)embed; (void)hidden; (void)width; (void)pos0; (void)h2_out; (void)lm_head;
        throw std::runtime_error("npu_mtp_layer::forward_batch_with_lm: unsupported under HRX");
#endif
    }""",
    )
    replace_once(
        l_hpp,
        """        x_.sync_to_device();
        DPROF_E(host, mtp_host_us);

        const ert_cmd_state st = DPROF_T(mtp_dispatch_us,
            app_(x_, proj_, rms_, rope_, cache_));
        if (st != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error(
                "npu_mtp_layer: dispatch state " + std::to_string((int)st) +
                " at cache row " + std::to_string(ctx_) + ", position " +
                std::to_string(position) +
                " -- a timeout is a sequence bug or a stale RTP address");

        DPROF_B(read);
        x_.sync_from_device();""",
        """        x_.sync_to_device(2 * D);
        DPROF_E(host, mtp_host_us);

        if (hub_ && hub_->active()) {
            hub_->run_guest_single(
                "delta_then_mtp",
                app_.create_run(x_, proj_, rms_, rope_, cache_),
                "mtp_then_delta",
                "npu_mtp_layer::forward");
        } else {
            const ert_cmd_state st = DPROF_T(mtp_dispatch_us,
                app_(x_, proj_, rms_, rope_, cache_));
            if (st != ERT_CMD_STATE_COMPLETED)
                throw std::runtime_error(
                    "npu_mtp_layer: dispatch state " + std::to_string((int)st) +
                    " at cache row " + std::to_string(ctx_) + ", position " +
                    std::to_string(position) +
                    " -- a timeout is a sequence bug or a stale RTP address");
        }

        DPROF_B(read);
        x_.sync_range_from_device_exact(t_.layer_out_offset * sizeof(bf16), D * sizeof(bf16));""",
    )
    replace_once(
        l_hpp,
        """        gen_mtp_layer_seq(app_.seq(), t_, ctx_, rtp_);
        seq_ctx_ = ctx_;""",
        """        gen_mtp_layer_seq(app_.seq(), t_, ctx_, rtp_);
        seq_ctx_ = ctx_;
        for (int s = 0; s < MAX_BATCH_SLOTS; ++s) slots_[s].seq_ctx = -1;""",
    )
    replace_once(
        l_hpp,
        """        rope_.sync_to_device();
        rope_pos_ = position;""",
        """        rope_.sync_to_device((size_t)t_.ROPE_DIM_);
        rope_pos_ = position;""",
    )
    replace_once(
        l_hpp,
        """    npu_app           app_;""",
        """    npu_app           app_;
    mtp_switch_hub*   hub_ = nullptr;""",
    )
    replace_once(
        l_hpp,
        """    int hw_       = 0;     ///< highest row written since the cache was last zero (see zero_stale())""",
        """    struct BatchSlot {
        npu_app      app;
        buffer<bf16> x;
        buffer<bf16> rope;
        int          seq_ctx  = -1;
        int          rope_pos = -1;
    };
    BatchSlot          slots_[MAX_BATCH_SLOTS];
    bool               slots_ready_ = false;
    std::vector<float> e_tmp_;

    int hw_       = 0;     ///< highest row written since the cache was last zero (see zero_stale())""",
    )

    # 3. speculate_npu.hpp: accept hub, use fused Draft+LM runlist when available
    s_hpp = engine / "speculate/speculate_npu.hpp"
    replace_once(
        s_hpp,
        """#include <cstdint>""",
        """#include <chrono>
#include <cstdint>""",
    )
    replace_once(
        s_hpp,
        """q38npu::npu_lm_head* head_npu, q38npu::npu_lm_head_8* shared_head)""",
        """q38npu::npu_lm_head* head_npu, q38npu::npu_lm_head_8* shared_head,
                  q38npu::mtp_switch_hub* hub = nullptr)""",
    )
    replace_once(
        s_hpp,
        """        npu_app_manager* mgr = npu->register_xclbin(xclbin_path);
        layer_ = std::make_unique<q38npu::npu_mtp_layer>(
            mgr->create_app(), q38npu::mtp_layout::build(max_len), w,
            q38npu::mtp_rtp_addresses{});""",
        """        npu_app_manager* mgr = (hub && hub->active())
            ? hub->base_mgr
            : npu->register_xclbin(xclbin_path);
        layer_ = std::make_unique<q38npu::npu_mtp_layer>(
            mgr->create_app(), q38npu::mtp_layout::build(max_len), w,
            q38npu::mtp_rtp_addresses{}, hub);""",
    )
    replace_once(
        s_hpp,
        """        for (int s = 0; s < k; s++) {
            if (_use_prefill(width)) {
                // Step 0, the prefill shape: ONE attn.xclbin dispatch for the
                // whole window, with the CPU reference's own halves around it.
                _prefill_step(step_ids, hidden.data(), width, pos);
            }
            else {
                // The decode bitstream moves exactly one row per dispatch, so a
                // width-T window is T sequential dispatches. That is exact and
                // not an approximation of the wide CPU step: each dispatch
                // appends its own k|v before the next one replays the cache, so
                // row r attends to rows 0..r just as the block-causal mask
                // would have. At width 1 -- every step but the first -- it is
                // also the only shape there is.
                for (int r = 0; r < width; r++) {
                    embed_->embed_row(step_ids[(size_t)r], e_.data());
                    layer_->forward(e_.data(), hidden.data() + (size_t)r * D,
                                    pos + r, h2_.data());
                }
            }

            // One row per step, even on the wide priming step: the reference
            // projects norm_out[:, -1:, :] regardless of window width, and
            // h2_ already holds only the last row.
            //
            // The host norm runs either way. The NPU kernel norms the row
            // itself from `h2_` -- so it is handed the PRE-norm state -- but
            // the next step consumes `norm_out_` as its hidden input, and
            // taking that from the host keeps the MTP layer chain
            // bit-identical to the CPU path. 5120 flops to confine the
            // device's influence to the token choice alone.
            cpu_ref::rms_norm(h2_.data(), out_norm_.data(), (int)D, norm_out_.data());

            int tok;
            if (head_npu_) {
                const bf16* row = head_npu_->run(h2_.data(), out_norm_.data());
                tok = head_npu_->argmax(row);
            } else {
                const float* row = shared_head_->run_one(h2_.data(), out_norm_.data());
                tok = static_cast<int>(std::max_element(row, row + shared_head_->vocab()) - row);
            }""",
        """        static const bool allow_fuse = [] {
            const char* e = std::getenv("ONWX_MTP_NO_FUSE");
            return !(e && e[0] == '1');
        }();
        for (int s = 0; s < k; s++) {
            int tok = -1;
            const bool fused_step = allow_fuse && !_use_prefill(width) &&
                                    !head_npu_ && shared_head_ != nullptr &&
                                    layer_->can_fuse_draft() &&
                                    width >= 1 && width <= q38npu::npu_mtp_layer::MAX_BATCH_SLOTS;
            if (fused_step) {
                const auto ft0 = std::chrono::steady_clock::now();
                tok = layer_->forward_batch_with_lm(step_ids, embed_, hidden.data(),
                                                    width, pos, h2_.data(), shared_head_);
                cpu_ref::rms_norm(h2_.data(), out_norm_.data(), (int)D, norm_out_.data());
                const auto ft1 = std::chrono::steady_clock::now();
                if (const char* te = std::getenv("ONWX_MTP_TIMING"); te && std::strcmp(te, "1") == 0) {
                    const double ms = std::chrono::duration<double, std::milli>(ft1 - ft0).count();
                    header_print("onwx-timing", "draft_fused(s=" << s << ",w=" << width << "): " << ms << "ms");
                }
            } else {
                if (_use_prefill(width)) {
                    _prefill_step(step_ids, hidden.data(), width, pos);
                } else {
                    for (int r = 0; r < width; r++) {
                        const auto mt0 = std::chrono::steady_clock::now();
                        embed_->embed_row(step_ids[(size_t)r], e_.data());
                        layer_->forward(e_.data(), hidden.data() + (size_t)r * D,
                                        pos + r, h2_.data());
                        const auto mt1 = std::chrono::steady_clock::now();
                        if (const char* te = std::getenv("ONWX_MTP_TIMING"); te && std::strcmp(te, "1") == 0) {
                            const double ms = std::chrono::duration<double, std::milli>(mt1 - mt0).count();
                            header_print("onwx-timing", "mtp_layer(s=" << s << ",r=" << r << "): " << ms << "ms");
                        }
                    }
                }

                cpu_ref::rms_norm(h2_.data(), out_norm_.data(), (int)D, norm_out_.data());

                if (head_npu_) {
                    const bf16* row = head_npu_->run(h2_.data(), out_norm_.data());
                    tok = head_npu_->argmax(row);
                } else {
                    const auto dt0 = std::chrono::steady_clock::now();
                    tok = shared_head_->run_draft_argmax(h2_.data(), out_norm_.data());
                    const auto dt1 = std::chrono::steady_clock::now();
                    if (const char* te = std::getenv("ONWX_MTP_TIMING"); te && std::strcmp(te, "1") == 0) {
                        const double ms = std::chrono::duration<double, std::milli>(dt1 - dt0).count();
                        header_print("onwx-timing", "lm_draft(s=" << s << "): " << ms << "ms");
                    }
                }
            }""",
    )


def patch_engine_cpp(engine: Path) -> None:
    cpp = engine / "qwen3_8mtp_npu.cpp"
    replace_once(
        cpp,
        """    const std::string attn_xclbin =
        utils::path_join(xclbin_dir, "attention_layer.xclbin");""",
        """    const std::string attn_xclbin =
        utils::path_join(xclbin_dir, "attention_layer_4.xclbin");""",
    )
    replace_once(
        cpp,
        """    const std::string delta_verify_xclbin =
        utils::path_join(xclbin_dir, "deltanet_layer.xclbin");""",
        """    const std::string delta_verify_xclbin =
        utils::path_join(xclbin_dir, "deltanet_layer_4.xclbin");""",
    )
    # Never load the redundant 1.35 GB Q8_0 L=1 lm_head.xclbin in FastMtp4;
    # lm_head8_npu (lm_head_q4k_4.xclbin) handles prefill, verify, and draft!
    replace_once(
        cpp,
        """    if (const char* shared = std::getenv("ONWX_MTP_SHARED_HEAD");
        !shared || std::strcmp(shared, "1") != 0) {""",
        """    if (false) {""",
    )
    replace_once(
        cpp,
        """        const std::string lm_head8_xclbin =
            utils::path_join(xclbin_dir, "lm_head_8.xclbin");
        if (!std::filesystem::exists(lm_head8_xclbin))
            throw std::runtime_error("no lm_head_8.xclbin (" + lm_head8_xclbin +
                                     ") -- module 3's projection has no host "
                                     "path");
        npu_app_manager* mgr = npu->register_xclbin(lm_head8_xclbin);
        lm_head8_npu = std::make_unique<q38npu::npu_lm_head_8>(
            mgr->create_app(), *weights);""",
        """        const std::string lm_head8_xclbin =
            utils::path_join(xclbin_dir, "lm_head_q4k_4.xclbin");
        if (!std::filesystem::exists(lm_head8_xclbin))
            throw std::runtime_error("no lm_head_q4k_4.xclbin (" + lm_head8_xclbin +
                                     ") -- module 3's projection has no host "
                                     "path");
        q38npu::mtp_switch_hub* hub = stack.switch_hub();
        npu_app_manager* mgr = (hub && hub->active())
            ? hub->base_mgr
            : npu->register_xclbin(lm_head8_xclbin);
        lm_head8_npu = std::make_unique<q38npu::npu_lm_head_8>(
            mgr, hub, *weights);""",
    )
    replace_once(
        cpp,
        """        spec_mod = std::make_unique<qwen38::speculate_npu>(
            *weights, &desc, embedding.get(), (int)MAX_L, npu,
            utils::path_join(xclbin_dir, "MTP_layer.xclbin"),
            prefill_attn_xclbin, proj_xclbin, lm_head_npu.get(), lm_head8_npu.get());""",
        """        spec_mod = std::make_unique<qwen38::speculate_npu>(
            *weights, &desc, embedding.get(), (int)MAX_L, npu,
            utils::path_join(xclbin_dir, "MTP_layer_fast.xclbin"),
            prefill_attn_xclbin, proj_xclbin, lm_head_npu.get(), lm_head8_npu.get(),
            stack.switch_hub());""",
    )
    replace_once(
        cpp,
        """if (!draft_dir.empty()) {""",
        """if constexpr (q38npu::npu_lm_head_8::ROWS != qwen38::dflash2_draft::ROWS) {
            if (!draft_dir.empty())
                throw std::runtime_error("the 4-row verifier requires the model's MTP drafter");
        } else if (!draft_dir.empty()) {""",
    )
    replace_once(
        cpp,
        """const int k = std::min(max_draft, spec_mod->max_steps());""",
        """const int k = std::min({max_draft, spec_mod->max_steps(), q38npu::npu_lm_head_8::ROWS - 1});""",
    )
    # Parallelize final-layer RMSNorm capture into mtp_hist over the whole prompt window.
    replace_once(
        cpp,
        """    for (int t = 0; t < n; t++)
        cpu_ref::rms_norm(pre_norm + (size_t)t * D, final_norm_w.data(),
                          (int)D, mtp_hist.data() + at + (size_t)t * D,
                          desc.rms_eps);""",
        """#pragma omp parallel for schedule(static) if ((size_t)n * D >= q38npu::host_par_min())
    for (int t = 0; t < n; t++)
        cpu_ref::rms_norm(pre_norm + (size_t)t * D, final_norm_w.data(),
                          (int)D, mtp_hist.data() + at + (size_t)t * D,
                          desc.rms_eps);""",
    )


def patch_prefill_fast(engine: Path) -> None:
    """Accelerate FastMtp4 prefill with ZERO floating-point arithmetic changes (100% bit-identical):
    1. Enable multi-threaded host marshalling/norms by default on Windows (MSVC OpenMP).
    2. Overlap per-tile alpha_beta + gates behind DeltaNet qkv_z NPU tiles, and per-tile
       q_norm/k_norm/RoPE behind Attention qkv_z NPU tiles (keeping 512-row slices hot in L3 cache).
    3. Hide MLP unweave bubbles behind the next tile's upgate dispatch (3-deep single-stream pipeline).
    4. Skip redundant L<=8064 zz_c_/core_c_ memcpy and use ranged KV cache sync in append_rows.
    """
    # 1. common/host_par.hpp: enable host threading by default on Windows.
    host_par = engine / "common/host_par.hpp"
    replace_once(
        host_par,
        """        const bool passive = (wp && (wp[0] == 'p' || wp[0] == 'P')) ||
                             (sc && std::strcmp(sc, "0") == 0);
        return passive ? ON : OFF;""",
        """#ifdef _WIN32
        (void)wp;
        (void)sc;
        return ON;
#else
        const bool passive = (wp && (wp[0] == 'p' || wp[0] == 'P')) ||
                             (sc && std::strcmp(sc, "0") == 0);
        return passive ? ON : OFF;
#endif""",
    )

    # 2. speculate/npu/proj_op.hpp: run_tiles_overlap for per-tile CPU/NPU overlap.
    proj_op_h = engine / "speculate/npu/proj_op.hpp"
    replace_once(
        proj_op_h,
        """    template <class Consume>
    void run_tiles(const float* x, int L, buffer<u8>& w, Consume&& consume) {
        if (L <= 0) return;""",
        """    template <class Consume, class DuringTile>
    void run_tiles_overlap(const float* x, int L, buffer<u8>& w,
                           Consume&& consume, DuringTile&& during_tile) {
        if (L <= 0) return;
        if (L <= ROWS || !pipeline_enabled()) {
            for (int t = 0; t < L; t += ROWS) {
                const int rows = (L - t) < ROWS ? (L - t) : ROWS;
                _stage_rows(x + (size_t)t * Din_, rows);
                dispatch_staged(rows, w);
                during_tile(t, rows);
                consume(finish(), rows, t);
            }
            return;
        }

        _ensure_pipelined();
        const int first = ROWS < L ? ROWS : L;
        _stage_rows(x, first);
        dispatch_staged(first, w);

        for (int t = 0; t < L; t += ROWS) {
            const int rows = (L - t) < ROWS ? (L - t) : ROWS;
            const int nt   = t + ROWS;
            const int next = nt < L ? ((L - nt) < ROWS ? (L - nt) : ROWS) : 0;

            during_tile(t, rows);
            if (next) _stage_rows(x + (size_t)nt * Din_, next);

            const bf16* out = finish();
            if (next) dispatch_staged(next, w);

            consume(out, rows, t);
        }
    }

    template <class Consume>
    void run_tiles(const float* x, int L, buffer<u8>& w, Consume&& consume) {
        if (L <= 0) return;""",
    )

    # 3. common/cpu_ref_delta_net_layer.{hpp,cpp}: per-tile alpha_beta_gates_slice (bit-identical).
    dn_h = engine / "common/cpu_ref_delta_net_layer.hpp"
    replace_once(
        dn_h,
        """    /// beta = sigmoid(bb); alpha = exp(ssm_a * softplus(aa + dt_bias)).
    /// \\param alpha,beta [L][v_heads] out, resized here
    void gates(const float* aa, const float* bb, int L,
               std::vector<float>& alpha, std::vector<float>& beta) const;""",
        """    /// beta = sigmoid(bb); alpha = exp(ssm_a * softplus(aa + dt_bias)).
    /// \\param alpha,beta [L][v_heads] out, resized here
    void gates(const float* aa, const float* bb, int L,
               std::vector<float>& alpha, std::vector<float>& beta) const;

    /// Per-tile alpha_beta + gates writing directly into caller-provided [L][v_heads] slices.
    void alpha_beta_gates_slice(const float* xn, int L,
                                std::vector<float>& aa, std::vector<float>& bb,
                                float* alpha_out, float* beta_out) const;""",
    )
    dn_c = engine / "common/cpu_ref_delta_net_layer.cpp"
    replace_once(
        dn_c,
        """void delta_net_layer::gates(const float* aa, const float* bb, int L,
                            std::vector<float>& alpha,
                            std::vector<float>& beta) const {
    const int NV = g_.v_heads;
    alpha.resize(static_cast<size_t>(L) * NV);   // the (t, h) loop covers both
    beta .resize(static_cast<size_t>(L) * NV);
    // The narrowest of the three: NV is the v-head count, so this is `L x 32`
    // where the norms are `L x 5120`. The shared gate therefore keeps it serial
    // at every window length the runtime actually chunks at, which is the right
    // answer -- the pragma is here so it scales with the others if NV or the
    // chunk size moves, not because it is currently worth anything.
#pragma omp parallel for schedule(static) \\
    if (static_cast<size_t>(L) * NV >= q38npu::host_par_min())
    for (int t = 0; t < L; t++)
        for (int h = 0; h < NV; h++) {
            const size_t i = static_cast<size_t>(t) * NV + h;
            beta[i]  = sigmoidf_(bb[i]);
            alpha[i] = std::exp(w_.ssm_a[h] * softplusf_(aa[i] + w_.dt_bias[h]));
        }
}""",
        """void delta_net_layer::gates(const float* aa, const float* bb, int L,
                            std::vector<float>& alpha,
                            std::vector<float>& beta) const {
    const int NV = g_.v_heads;
    alpha.resize(static_cast<size_t>(L) * NV);   // the (t, h) loop covers both
    beta .resize(static_cast<size_t>(L) * NV);
#pragma omp parallel for schedule(static) \\
    if (static_cast<size_t>(L) * NV >= q38npu::host_par_min())
    for (int t = 0; t < L; t++)
        for (int h = 0; h < NV; h++) {
            const size_t i = static_cast<size_t>(t) * NV + h;
            beta[i]  = sigmoidf_(bb[i]);
            alpha[i] = std::exp(w_.ssm_a[h] * softplusf_(aa[i] + w_.dt_bias[h]));
        }
}

void delta_net_layer::alpha_beta_gates_slice(const float* xn, int L,
                                             std::vector<float>& aa,
                                             std::vector<float>& bb,
                                             float* alpha_out,
                                             float* beta_out) const {
    const int D  = g_.model_dim;
    const int NV = g_.v_heads;
    aa.resize(static_cast<size_t>(L) * NV);
    bb.resize(static_cast<size_t>(L) * NV);
    dense_matmul(w_.alpha_w.data(), NV, D, xn, L, aa.data());
    dense_matmul(w_.beta_w .data(), NV, D, xn, L, bb.data());
#pragma omp parallel for schedule(static) \\
    if (static_cast<size_t>(L) * NV >= q38npu::host_par_min())
    for (int t = 0; t < L; t++)
        for (int h = 0; h < NV; h++) {
            const size_t i = static_cast<size_t>(t) * NV + h;
            beta_out[i]  = sigmoidf_(bb[i]);
            alpha_out[i] = std::exp(w_.ssm_a[h] * softplusf_(aa[i] + w_.dt_bias[h]));
        }
}""",
    )

    # 4. common/cpu_ref_attention_layer.hpp: per-tile qkv_post_rope_slice (bit-identical).
    attn_ref = engine / "common/cpu_ref_attention_layer.hpp"
    replace_once(
        attn_ref,
        """    void qkv_post_rope(const float* qg, float* kk, int L,
                       const float* cos, const float* sin,
                       std::vector<float>& qh) const {
        // DQ == NUM_ATTN_HEADS * HEAD_DIM, so the per-head rms_norm below
        // covers every element of every row.
        qh.resize((size_t)L * DQ);
        // `kk` is normed and rotated in place, but strictly within row `t` --
        // no iteration reads another's row, so this is as independent as the
        // three stages that write a fresh output.
#pragma omp parallel for schedule(static) \\
    if ((size_t)L * DQ >= q38npu::host_par_min())
        for (int t = 0; t < L; t++) {
            for (int h = 0; h < NUM_ATTN_HEADS; h++)
                rms_norm(qg + (size_t)t * 2 * DQ + h * HEAD_DIM,
                         w_.q_norm.data(), HEAD_DIM,
                         qh.data() + (size_t)t * DQ + h * HEAD_DIM);
            for (int h = 0; h < NUM_KV_HEADS; h++) {
                float tmp[HEAD_DIM];
                float* dst = kk + (size_t)t * DKV + h * HEAD_DIM;
                rms_norm(dst, w_.k_norm.data(), HEAD_DIM, tmp);
                std::memcpy(dst, tmp, sizeof tmp);
            }
            for (int h = 0; h < NUM_ATTN_HEADS; h++)
                rope(qh.data() + (size_t)t * DQ + h * HEAD_DIM,
                     cos + (size_t)t * ROPE_DIM, sin + (size_t)t * ROPE_DIM);
            for (int h = 0; h < NUM_KV_HEADS; h++)
                rope(kk + (size_t)t * DKV + h * HEAD_DIM,
                     cos + (size_t)t * ROPE_DIM, sin + (size_t)t * ROPE_DIM);
        }
    }""",
        """    void qkv_post_rope_slice(const float* qg, float* kk, int L,
                             const float* cos, const float* sin,
                             float* qh) const {
#pragma omp parallel for schedule(static) \\
    if ((size_t)L * DQ >= q38npu::host_par_min())
        for (int t = 0; t < L; t++) {
            for (int h = 0; h < NUM_ATTN_HEADS; h++)
                rms_norm(qg + (size_t)t * 2 * DQ + h * HEAD_DIM,
                         w_.q_norm.data(), HEAD_DIM,
                         qh + (size_t)t * DQ + h * HEAD_DIM);
            for (int h = 0; h < NUM_KV_HEADS; h++) {
                float tmp[HEAD_DIM];
                float* dst = kk + (size_t)t * DKV + h * HEAD_DIM;
                rms_norm(dst, w_.k_norm.data(), HEAD_DIM, tmp);
                std::memcpy(dst, tmp, sizeof tmp);
            }
            for (int h = 0; h < NUM_ATTN_HEADS; h++)
                rope(qh + (size_t)t * DQ + h * HEAD_DIM,
                     cos + (size_t)t * ROPE_DIM, sin + (size_t)t * ROPE_DIM);
            for (int h = 0; h < NUM_KV_HEADS; h++)
                rope(kk + (size_t)t * DKV + h * HEAD_DIM,
                     cos + (size_t)t * ROPE_DIM, sin + (size_t)t * ROPE_DIM);
        }
    }

    void qkv_post_rope(const float* qg, float* kk, int L,
                       const float* cos, const float* sin,
                       std::vector<float>& qh) const {
        qh.resize((size_t)L * DQ);
        qkv_post_rope_slice(qg, kk, L, cos, sin, qh.data());
    }""",
    )

    # 5. prefill/npu/delta_proj.hpp: qkv_z_to_bo_overlap + zero-bubble 3-deep MLP pipeline.
    dproj = engine / "prefill/npu/delta_proj.hpp"
    replace_once(
        dproj,
        """    void qkv_z_to_bo(const float* xn, int L, buffer<u8>& w,
                     buffer<bf16>& dst, size_t dst_row_offset,
                     std::vector<float>& zz) {""",
        """    template <class DuringTile>
    void qkv_z_to_bo_overlap(const float* xn, int L, buffer<u8>& w,
                             buffer<bf16>& dst, size_t dst_row_offset,
                             std::vector<float>& zz, DuringTile&& during_tile) {
        const size_t W  = (size_t)t_.QKVZ_OUT();
        const size_t CD = (size_t)t_.conv_dim, DV = (size_t)t_.DV;
        if (dst.size() < (dst_row_offset + (size_t)L) * CD)
            throw std::runtime_error(
                "delta_proj::qkv_z_to_bo: destination holds " +
                std::to_string(dst.size()) + " elements, " +
                std::to_string((dst_row_offset + (size_t)L) * CD) +
                " needed -- qkv_in() was called with a different L");

        PROF8_Z0();
        zz.resize((size_t)L * DV);
        PROF8_Z1();
        qkvz_->run_tiles_overlap(xn, L, w, [&](const bf16* y, int rows, int t) {
            PROF8_S0();
#pragma omp parallel for schedule(static) if ((size_t)rows * W >= host_par_min())
            for (int r = 0; r < rows; r++) {
                const bf16* yr = y + (size_t)r * W;
                std::memcpy(dst.data() + (dst_row_offset + t + r) * CD, yr,
                            CD * sizeof(bf16));
                float* zr = zz.data() + (size_t)(t + r) * DV;
                q38simd::bf16_to_f32(zr, yr + CD, DV);
            }
            PROF8_S1();
        }, std::forward<DuringTile>(during_tile));
    }

    void qkv_z_to_bo(const float* xn, int L, buffer<u8>& w,
                     buffer<bf16>& dst, size_t dst_row_offset,
                     std::vector<float>& zz) {""",
    )
    mlp_pipe_old = """        upgate_->_ensure_pipelined();
        const int first = R < L ? R : L;
        upgate_->_stage_rows(hn, first);
        upgate_->dispatch_staged(first, w);

        for (int t = 0; t < L; t += R) {
            const int rows = (L - t) < R ? (L - t) : R;
            const int nt   = t + R;
            const int next = nt < L ? ((L - nt) < R ? (L - nt) : R) : 0;

            const bf16* u = upgate_->finish();          // upgate(t) lands
            unweave(u, down_->stage(rows), rows);       // device idle: the dep
            down_->dispatch_staged(rows, w);            // device: down(t)

            // upgate(t+1)'s x staging, under down(t).
            if (next) upgate_->_stage_rows(hn + (size_t)nt * D, next);

            const bf16* dy = down_->finish();           // down(t) lands
            if (next) upgate_->dispatch_staged(next, w);  // device: upgate(t+1)

            // down(t)'s widen, under upgate(t+1).
            down_->_widen(dy, rows, y + (size_t)t * D,
                          resid ? resid + (size_t)t * D : nullptr);
        }"""
    mlp_pipe_new = """        // 3-deep single-stream pipeline: dispatch upgate(tile+1) BEFORE unweaving tile,
        // hiding both widen(tile-1) and unweave(tile) under upgate(tile+1) with zero extra BOs.
        upgate_->_ensure_pipelined();
        const int n_tiles = (L + R - 1) / R;
        auto tile_rows = [&](int tile) -> int {
            const int rem = L - tile * R;
            return rem < R ? rem : R;
        };
        const int rows0 = tile_rows(0);
        const int rows1 = tile_rows(1);
        upgate_->_stage_rows(hn, rows0);
        upgate_->dispatch_staged(rows0, w);
        upgate_->_stage_rows(hn + (size_t)R * D, rows1);
        const bf16* u0 = upgate_->finish();
        upgate_->dispatch_staged(rows1, w);
        unweave(u0, down_->stage(rows0), rows0);

        for (int tile = 0; tile < n_tiles; tile++) {
            const int rows  = tile_rows(tile);
            const int rowsN = (tile + 1 < n_tiles) ? tile_rows(tile + 1) : 0;
            const int rows2 = (tile + 2 < n_tiles) ? tile_rows(tile + 2) : 0;

            const bf16* u_next = rowsN ? upgate_->finish() : nullptr;
            down_->dispatch_staged(rows, w);

            if (rows2) upgate_->_stage_rows(hn + (size_t)(tile + 2) * R * D, rows2);

            const bf16* dy = down_->finish();
            if (rows2) upgate_->dispatch_staged(rows2, w);

            down_->_widen(dy, rows, y + (size_t)tile * R * D,
                          resid ? resid + (size_t)tile * R * D : nullptr);
            if (rowsN) unweave(u_next, down_->stage(rowsN), rowsN);
        }"""
    replace_once(dproj, mlp_pipe_old, mlp_pipe_new)

    # 6. prefill/npu/prefill_proj.hpp: qkv_z_post + zero-bubble 3-deep MLP pipeline.
    pproj = engine / "prefill/npu/prefill_proj.hpp"
    replace_once(
        pproj,
        """    void qkv_z(const float* xn, int L, buffer<u8>& w,
               std::vector<float>& kk, std::vector<float>& vv,
               std::vector<float>& qg) {""",
        """    template <class PostTile>
    void qkv_z_post(const float* xn, int L, buffer<u8>& w,
                    std::vector<float>& kk, std::vector<float>& vv,
                    std::vector<float>& qg, PostTile&& post_tile) {
        const size_t W  = (size_t)QKVZ_OUT();
        const size_t DQ = (size_t)t_.DQ, DK = (size_t)t_.DK, DV = (size_t)t_.DV;

        PROF8_Z0();
        kk.resize((size_t)L * DK);
        vv.resize((size_t)L * DV);
        qg.resize((size_t)L * 2 * DQ);
        PROF8_Z1();

        qkvz_->run_tiles(xn, L, w, [&](const bf16* y, int rows, int t) {
            PROF8_S0();
#pragma omp parallel for schedule(static) if ((size_t)rows * W >= host_par_min())
            for (int r = 0; r < rows; r++) {
                const bf16* src = y + (size_t)r * W;
                const size_t row = (size_t)(t + r);
                float* qgr = qg.data() + row * 2 * DQ;
                float* kr  = kk.data() + row * DK;
                float* vr  = vv.data() + row * DV;
                q38simd::bf16_to_f32(qgr,      src,                     DQ);
                q38simd::bf16_to_f32(kr,       src + DQ,                DK);
                q38simd::bf16_to_f32(vr,       src + DQ + DK,           DV);
                q38simd::bf16_to_f32(qgr + DQ, src + DQ + DK + DV,      DQ);
            }
            PROF8_S1();
            post_tile(t, rows);
        });
    }

    void qkv_z(const float* xn, int L, buffer<u8>& w,
               std::vector<float>& kk, std::vector<float>& vv,
               std::vector<float>& qg) {""",
    )
    replace_once(pproj, mlp_pipe_old, mlp_pipe_new)

    # 7. prefill/prefill_cpu.hpp: per-tile overlap for both attention (qkv_post_rope) and
    #    DeltaNet (alpha_beta + gates), plus zero-copy DN_WINDOW path.
    pcpu = engine / "prefill/prefill_cpu.hpp"
    replace_once(
        pcpu,
        """        proj->qkv_z(xn_.data(), L, w, kk_, vv_, qg_);

        half->qkv_post_rope(qg_.data(), kk_.data(), L, bufs->cos.data(),
                            bufs->sin.data(), qh_);""",
        """        qh_.resize((size_t)L * DQ);
        proj->qkv_z_post(xn_.data(), L, w, kk_, vv_, qg_, [&](int tile_t, int rows) {
            half->qkv_post_rope_slice(
                qg_.data() + (size_t)tile_t * 2 * DQ,
                kk_.data() + (size_t)tile_t * cpu_ref::q38::DKV,
                rows,
                bufs->cos.data() + (size_t)tile_t * cpu_ref::q38::ROPE_DIM,
                bufs->sin.data() + (size_t)tile_t * cpu_ref::q38::ROPE_DIM,
                qh_.data() + (size_t)tile_t * DQ);
        });""",
    )
    replace_once(
        pcpu,
        """        // Both gate stages are pure and whole-window, and on the device path
        // alpha and beta are dispatch *inputs* -- so they have to be ready
        // before the first conv pass, not computed between the two host stages.
        half->alpha_beta(xn_.data(), L, aa_, bb_);
        PREFILL8_PROF_TICK("linear:alpha_beta");

        half->gates(aa_.data(), bb_.data(), L, alpha_, beta_);
        PREFILL8_PROF_TICK("linear:gates");

        const size_t DV = (size_t)half->geometry().dv();
        const size_t NV = (size_t)half->geometry().v_heads;

        // ---- the projection and the recurrence, on three bitstreams ---------
        // One pass for any window up to DN_WINDOW, which is every window this
        // engine actually sees; the loop is what keeps a longer one on the
        // device instead of handing it back. The projection is re-driven per
        // pass because it writes straight into the conv's staging BO, and that
        // BO is sized by the pass.
        // The pass loop covers [0, L) with disjoint consecutive slices, so both
        // of these are written in full and neither needs zeroing.
        zz_  .resize((size_t)L * DV);
        core_.resize((size_t)L * DV);
        for (int t = 0; t < L; t += DN_WINDOW) {
            const int n = (L - t) < DN_WINDOW ? (L - t) : DN_WINDOW;

            proj->qkv_z_to_bo(xn_.data() + (size_t)t * D, n, w,
                              dn->qkv_in(n), (size_t)dn->qkv_in_row(), zz_c_);
            PREFILL8_PROF_TICK("linear:qkv_z");

            dn->run(half, n, ssm->conv_w(),
                    alpha_.data() + (size_t)t * NV,
                    beta_ .data() + (size_t)t * NV, core_c_);
            PREFILL8_PROF_TICK("linear:delta_net");

            std::memcpy(zz_  .data() + (size_t)t * DV, zz_c_  .data(),
                        (size_t)n * DV * sizeof(float));
            std::memcpy(core_.data() + (size_t)t * DV, core_c_.data(),
                        (size_t)n * DV * sizeof(float));
        }

        half->gated_rmsnorm(core_.data(), zz_.data(), L);
        PREFILL8_PROF_TICK("linear:gated_rmsnorm");""",
        """        const size_t DV = (size_t)half->geometry().dv();
        const size_t NV = (size_t)half->geometry().v_heads;
        alpha_.resize((size_t)L * NV);
        beta_ .resize((size_t)L * NV);

        if (L <= DN_WINDOW) {
            proj->qkv_z_to_bo_overlap(
                xn_.data(), L, w,
                dn->qkv_in(L), (size_t)dn->qkv_in_row(), zz_,
                [&](int tile_t, int rows) {
                    half->alpha_beta_gates_slice(
                        xn_.data() + (size_t)tile_t * D, rows, aa_, bb_,
                        alpha_.data() + (size_t)tile_t * NV,
                        beta_ .data() + (size_t)tile_t * NV);
                });
            PREFILL8_PROF_TICK("linear:qkv_z+alpha_beta");

            dn->run(half, L, ssm->conv_w(), alpha_.data(), beta_.data(), core_);
            PREFILL8_PROF_TICK("linear:delta_net");
        } else {
            zz_  .resize((size_t)L * DV);
            core_.resize((size_t)L * DV);
            for (int t = 0; t < L; t += DN_WINDOW) {
                const int n = (L - t) < DN_WINDOW ? (L - t) : DN_WINDOW;
                proj->qkv_z_to_bo_overlap(
                    xn_.data() + (size_t)t * D, n, w,
                    dn->qkv_in(n), (size_t)dn->qkv_in_row(), zz_c_,
                    [&](int tile_t, int rows) {
                        const size_t abs_t = (size_t)(t + tile_t);
                        half->alpha_beta_gates_slice(
                            xn_.data() + abs_t * D, rows, aa_, bb_,
                            alpha_.data() + abs_t * NV,
                            beta_ .data() + abs_t * NV);
                    });
                PREFILL8_PROF_TICK("linear:qkv_z+alpha_beta");

                dn->run(half, n, ssm->conv_w(),
                        alpha_.data() + (size_t)t * NV,
                        beta_ .data() + (size_t)t * NV, core_c_);
                PREFILL8_PROF_TICK("linear:delta_net");

                std::memcpy(zz_  .data() + (size_t)t * DV, zz_c_  .data(),
                            (size_t)n * DV * sizeof(float));
                std::memcpy(core_.data() + (size_t)t * DV, core_c_.data(),
                            (size_t)n * DV * sizeof(float));
            }
        }

        half->gated_rmsnorm(core_.data(), zz_.data(), L);
        PREFILL8_PROF_TICK("linear:gated_rmsnorm");""",
    )

    # 8. verify/npu/attn_layer.hpp: parallelize append_rows + ranged KV cache sync.
    attn_h = engine / "verify/npu/attn_layer.hpp"
    replace_once(
        attn_h,
        """#include "common/npu/fast_mtp4_runtime.hpp\"""",
        """#include "common/host_par.hpp"
#include "common/npu/fast_mtp4_runtime.hpp\"""",
    )
    replace_once(
        attn_h,
        """        for (int r = 0; r < n; r++) {
            q38simd::f32_to_bf16(cache_.data() + t.k_at(seen_ + r),
                                 k + (size_t)r * DKV, DKV);
            q38simd::f32_to_bf16(cache_.data() + t.v_at(seen_ + r),
                                 v + (size_t)r * DKV, DKV);
        }
        cache_.sync_to_device();""",
        """        const size_t n_elems = (size_t)n * DKV;
#pragma omp parallel for schedule(static) if (n_elems >= q38npu::host_par_min())
        for (int r = 0; r < n; r++) {
            q38simd::f32_to_bf16(cache_.data() + t.k_at(seen_ + r),
                                 k + (size_t)r * DKV, DKV);
            q38simd::f32_to_bf16(cache_.data() + t.v_at(seen_ + r),
                                 v + (size_t)r * DKV, DKV);
        }
        if (n > 0) {
            const size_t bytes = n_elems * sizeof(bf16);
            cache_.sync_range_to_device_exact(t.k_at(seen_) * sizeof(bf16), bytes);
            cache_.sync_range_to_device_exact(t.v_at(seen_) * sizeof(bf16), bytes);
        }""",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Staged FLM_DLL root (.build/mtp-host-fast4)")
    parser.add_argument("--kit", type=Path, required=True, help="Pinned flm-dev-kit directory")
    parser.add_argument("--fast4-src", type=Path, required=True, help="native/mtp_fast4 source directory")
    args = parser.parse_args()

    engine = args.root / "detail/qwen3_8mtp_npu"
    npu_dir = engine / "common/npu"

    # 1. Copy upstream qwen3_5vl launch + q4k lm_head helpers and aie2p-launchlib headers.
    q35 = args.kit / "FLM_DLL/detail/qwen3_5vl_npu"
    for name in ("qwen3_5vl_launch.hpp", "lm_head_q4k.hpp"):
        shutil.copy2(q35 / name, npu_dir / name)

    launch_dst = args.root / "include/launch"
    if launch_dst.exists():
        shutil.rmtree(launch_dst)
    shutil.copytree(args.kit / "aie2p-launchlib/launchlib/include/launch", launch_dst)

    # 2. Copy our clean standalone FastMtp4 C++ files.
    shutil.copy2(args.fast4_src / "fast_mtp4_runtime.hpp", npu_dir / "fast_mtp4_runtime.hpp")
    shutil.copy2(args.fast4_src / "lm_head8_q4k_sequence.hpp", npu_dir / "lm_head8_sequence.hpp")
    shutil.copy2(args.fast4_src / "lm_head8_q4k_sequence.cpp", npu_dir / "lm_head8_sequence.cpp")
    shutil.copy2(args.fast4_src / "lm_head8_q4k_op.hpp", npu_dir / "lm_head8_op.hpp")

    # 3. Apply surgical patches to staged sources.
    patch_delta_sequence(engine)
    patch_attn_sequence(engine)
    patch_attn_layer(engine)
    patch_delta_verify_layer(engine)
    patch_layer_stack(engine)
    patch_verify_cpu(engine)
    patch_mtp_draft(engine)
    patch_engine_cpp(engine)
    patch_prefill_fast(engine)
    print("Applied FastMtp4 host patches successfully.")


if __name__ == "__main__":
    main()
