#include <linalg.h>

extern void s_trsm_right_lower_t_16x16_th16(f32* L_diag, f32* P_slice, f32* L_slice, u64 nb, u64 TS);
extern void s_rank16_update(f32* B_slice, f32* X_slice, f32* L_slice, u64 nbx, u64 nbl, u64 Ts);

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