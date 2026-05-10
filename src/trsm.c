#include <linalg.h>

extern void s_trsm_rlt_16x16_th16(f32* L_diag, f32* P_slice, f32* L_slice, u64 nb, u64 TS);
extern void s_rank16_update(f32* B_slice, f32* X_slice, f32* L_slice, u64 nbx, u64 nbl, u64 Ts);
extern void d_trsm_rlt_8x8_th8(f64* L_diag, f64* P_slice, f64* L_slice, u64 nb, u64 TS);
extern void d_rank8_update(f64* B_slice, f64* X_slice, f64* L_slice, u64 nbx, u64 nbl, u64 Ts);
extern void s_trsm_rlt_th16_solve_block_edge(f32* B, f32* X, f32* L, u64 n, u64 m, u64 row_start, u64 row_end, u64 col_start, u64 width);
extern void s_trsm_rlt_th16_update_edges(f32* B, f32* X, f32* L, u64 n, u64 m, u64 n_full, u64 col_start, u64 next_col, u64 m_full);
extern void s_trsm_rlt_th16_solve_tail_edge(f32* B, f32* X, f32* L, u64 n, u64 m, u64 col_start, u64 width);
extern void d_trsm_rlt_th8_solve_block_edge(f64* B, f64* X, f64* L, u64 n, u64 m, u64 row_start, u64 row_end, u64 col_start, u64 width);
extern void d_trsm_rlt_th8_update_edges(f64* B, f64* X, f64* L, u64 n, u64 m, u64 n_full, u64 col_start, u64 next_col, u64 m_full);
extern void d_trsm_rlt_th8_solve_tail_edge(f64* B, f64* X, f64* L, u64 n, u64 m, u64 col_start, u64 width);

// Solves the linear system X L' = B
void s_trsm_rlt_th16(f32* B, f32* X, f32* L, u64 n, u64 m) {
    const u64 TH = 16;
    if (n == 0 || m == 0) return;

    u64 m_bar = m >> 4; // m_bar = m / 16
    u64 n_bar = n >> 4; // Number of full tiles in X, B
    u64 TS = m << 4; // Size of tile is 16 * m

    if ((n & (TH - 1)) == 0 && (m & (TH - 1)) == 0) {
        for (u64 i = 0; i < m_bar - 1; i++) {
            // Solve for the current column
            // Below, (i << 8) skips on 16x16 block
            s_trsm_rlt_16x16_th16(L, B, X, n_bar, TS);

            // Update the right hand size
            L += TS; // Move L to the block beneath the diagonal
            B += 16*16; // Move B to the next block horizontally
            s_rank16_update(B, X, L, n_bar, m_bar - 1 - i, TS);

            L += 16*16; // Move L to the next diagonal block
            X += 16*16; // Move X to the next block horizontally
        }

        // Solve for the last column
        s_trsm_rlt_16x16_th16(L, B, X, n_bar, TS);
        return;
    }

    f32* B_base = B;
    f32* X_base = X;
    f32* L_base = L;
    u64 n_full = n_bar << 4;
    u64 m_full = m_bar << 4;
    u64 m_tail = m - m_full;

    for (u64 ib = 0; ib < m_bar; ib++) {
        u64 col_start = ib << 4;
        f32* L_diag = L_base + ib * TS + col_start * TH;
        f32* B_panel = B_base + col_start * TH;
        f32* X_panel = X_base + col_start * TH;

        if (n_bar > 0) {
            s_trsm_rlt_16x16_th16(L_diag, B_panel, X_panel, n_bar, TS);
        }
        if (n_full < n) {
            s_trsm_rlt_th16_solve_block_edge(B_base, X_base, L_base, n, m,
                                              n_full, n, col_start, TH);
        }

        u64 remaining_full_blocks = m_bar - ib - 1;
        if (n_bar > 0 && remaining_full_blocks > 0) {
            s_rank16_update(B_panel + TH * TH,
                            X_panel,
                            L_diag + TS,
                            n_bar,
                            remaining_full_blocks,
                            TS);
        }
        if (n_full < n) {
            s_trsm_rlt_th16_update_edges(B_base, X_base, L_base, n, m,
                                          n_full, col_start, col_start + TH, m_full);
        }
    }

    if (m_tail != 0) {
        s_trsm_rlt_th16_solve_tail_edge(B_base, X_base, L_base, n, m,
                                         m_full, m_tail);
    }
}

// Solves the linear system X L' = B (TH=8, f64)
// NOTE: this routine does not quite match the target of
// 50% performance compared to the single precision version.
// This is because d_rank8_update has about 4x worse arithmetic
// intensity than s_rank16_update, where in addition to the usual
// 2x penalty due to higher precision, we incur another 2x penalty
// due to the fact that arithmetic intensity is essentially proportional
// to TH (inner dimension of the rank update). This is particularly
// relevant because arithmetic intensity is already lower compared to 
// other matmul-like routines due the fact that rankX_update has
// arithmetic intensity, again, equal to TH, which is in general lower
// than the inner dimension of a matmul.
// TODO: on armv8 the gap is too significant to be explained by the above.
void d_trsm_rlt_th8(f64* B, f64* X, f64* L, u64 n, u64 m) {
    const u64 TH = 8;
    if (n == 0 || m == 0) return;

    u64 m_bar = m >> 3; // m / 8
    u64 n_bar = n >> 3; // number of tiles in X,B
    u64 TS = m << 3;    // tile stride in elements (8 * m)

    if ((n & (TH - 1)) == 0 && (m & (TH - 1)) == 0) {
        for (u64 i = 0; i < m_bar - 1; i++) {
            d_trsm_rlt_8x8_th8(L, B, X, n_bar, TS);

            L += TS;     // move below current diagonal block
            B += 8 * 8;  // move to next block-column of RHS
            d_rank8_update(B, X, L, n_bar, m_bar - 1 - i, TS);

            L += 8 * 8;  // move to next diagonal block
            X += 8 * 8;  // move to next solved block-column
        }

        d_trsm_rlt_8x8_th8(L, B, X, n_bar, TS);
        return;
    }

    f64* B_base = B;
    f64* X_base = X;
    f64* L_base = L;
    u64 n_full = n_bar << 3;
    u64 m_full = m_bar << 3;
    u64 m_tail = m - m_full;

    for (u64 ib = 0; ib < m_bar; ib++) {
        u64 col_start = ib << 3;
        f64* L_diag = L_base + ib * TS + col_start * TH;
        f64* B_panel = B_base + col_start * TH;
        f64* X_panel = X_base + col_start * TH;

        if (n_bar > 0) {
            d_trsm_rlt_8x8_th8(L_diag, B_panel, X_panel, n_bar, TS);
        }
        if (n_full < n) {
            d_trsm_rlt_th8_solve_block_edge(B_base, X_base, L_base, n, m,
                                             n_full, n, col_start, TH);
        }

        u64 remaining_full_blocks = m_bar - ib - 1;
        if (n_bar > 0 && remaining_full_blocks > 0) {
            d_rank8_update(B_panel + TH * TH,
                           X_panel,
                           L_diag + TS,
                           n_bar,
                           remaining_full_blocks,
                           TS);
        }
        if (n_full < n) {
            d_trsm_rlt_th8_update_edges(B_base, X_base, L_base, n, m,
                                         n_full, col_start, col_start + TH, m_full);
        }
    }

    if (m_tail != 0) {
        d_trsm_rlt_th8_solve_tail_edge(B_base, X_base, L_base, n, m,
                                        m_full, m_tail);
    }
}
