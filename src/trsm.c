#include <linalg.h>

extern void s_trsm_right_lower_t_16x16_th16(f32* L_diag, f32* P_slice, f32* L_slice, u64 nb, u64 TS);
extern void s_rank16_update(f32* B_slice, f32* X_slice, f32* L_slice, u64 nbx, u64 nbl, u64 Ts);
extern void d_trsm_right_lower_t_8x8_th8(f64* L_diag, f64* P_slice, f64* L_slice, u64 nb, u64 TS);
extern void d_rank8_update(f64* B_slice, f64* X_slice, f64* L_slice, u64 nbx, u64 nbl, u64 Ts);

// Solves the linear system X L' = B
void s_trsm_right_lower_t_th16(f32* B, f32* X, f32* L, u64 n, u64 m) {
    u64 m_bar = m >> 4; // m_bar = m / 16
    u64 n_bar = n >> 4; // Number of tiles in X, B
    u64 TS = m << 4; // Size of tile is 16 * m

    for (u64 i = 0; i < m_bar - 1; i++) {
        // Solve for the current column
        // Below, (i << 8) skips on 16x16 block
        s_trsm_right_lower_t_16x16_th16(L, B, X, n_bar, TS); 

        // Update the right hand size
        L += TS; // Move L to the block beneath the diagonal
        B += 16*16; // Move B to the next block horizontally
        s_rank16_update(B, X, L, n_bar, m_bar - 1 - i, TS);

        L += 16*16; // Move L to the next diagonal block
        X += 16*16; // Move X to the next block horizontally
    }

    // Solve for the last column
    s_trsm_right_lower_t_16x16_th16(L, B, X, n_bar, TS); 
}

// Solves the linear system X L' = B (TH=8, f64)
// TODO: a few percentage points off the performance target
// (at least on avx2).
void d_trsm_right_lower_t_th8(f64* B, f64* X, f64* L, u64 n, u64 m) {
    u64 m_bar = m >> 3; // m / 8
    u64 n_bar = n >> 3; // number of tiles in X,B
    u64 TS = m << 3;    // tile stride in elements (8 * m)

    for (u64 i = 0; i < m_bar - 1; i++) {
        d_trsm_right_lower_t_8x8_th8(L, B, X, n_bar, TS);

        L += TS;     // move below current diagonal block
        B += 8 * 8;  // move to next block-column of RHS
        d_rank8_update(B, X, L, n_bar, m_bar - 1 - i, TS);

        L += 8 * 8;  // move to next diagonal block
        X += 8 * 8;  // move to next solved block-column
    }

    d_trsm_right_lower_t_8x8_th8(L, B, X, n_bar, TS);
}
