#pragma once

// The attention DMAs tile each head into eight-dimension blocks. Zero the
// invisible time rows before the BFP16 MMUL groups compute their exponents.
template<int Rows>
void zero_attention_tail(bfloat16* tiles, int head_width, int visible) {
    constexpr int Columns = 8;
    const auto zero = aie::zeros<bfloat16, Columns>();
    for (int tile = 0; tile < head_width / Columns; ++tile) {
        bfloat16* rows = tiles + tile * Rows * Columns;
        for (int row = visible; row < Rows; ++row) {
            aie::store_v(rows + row * Columns, zero);
        }
    }
}
