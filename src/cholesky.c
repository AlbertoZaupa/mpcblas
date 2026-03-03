#include <defs.h>
#include <math.h>

extern void s_trsm_cholesky_th8(f32* Li, f32* Pi, u64 nb, u64 TS);
extern void s_cholesky_rank8_update(f32* Li, f32* Pi, u64 nb, u64 TS);
extern void s_cholesky_asm_8x8(f32* L, f32* P);
extern void d_cholesky_asm_8x8(f64* L, f64* P);
extern void d_cholesky_blocked_8x8(f64* L, f64* P);
extern void d_trsm_right_lower_t_8x8_th8(f64* L_diag, f64* P_panel, f64* L_panel, u64 nb, u64 TS);
extern void d_cholesky_rank8_update(f64* Li, f64* Pi, u64 nb, u64 TS);

// TH=16 Routines (ASM + Intrinsics)
extern void s_cholesky_blocked_16x16(f32* L, f32* P);
extern void s_trsm_right_lower_t_16x16_th16(f32* L_diag, f32* P_panel, f32* L_panel, u64 nb, u64 TS);
extern void s_cholesky_rank16_update(f32* L, f32* P, u64 nb, u64 TS);

void s_cholesky_th8(f32* L, f32* P, u64 n) {
    u64 TS = n << 3; // Tile size = n * 8
    u64 n_bar = n >> 3; // n / 8

    // Loop n_bar - 1 times. The last iteration
    // only involves computing the diagonal cholesky
    // factor.
    for (u64 i=0; i < n_bar - 1; ++i) {
        // Compute diagonal 8x8 factor
        s_cholesky_asm_8x8(L, P);
        
        P += TS; // Move P pointer vertically of one block.
        u64 nb = n_bar - i - 1; // Number of blocks beneath the diag.
        // Compute the remaining part of the block column.
        s_trsm_cholesky_th8(L, P, nb, TS);

        P += 8*8; // Move P to the next diagonal block
        L += TS; // Move L pointer vertically of one block.
        s_cholesky_rank8_update(L, P, nb, TS);

        L += 8*8; // Move L to the next diagonal block
    }

    // Compute the last diagonal 8x8 factor.
    s_cholesky_asm_8x8(L, P);
}

void s_cholesky_th16(f32* L, f32* P, u64 n) {
    u64 TS = n << 4; // Tile size
    u64 n_bar = n >> 4; // n / 16

    for (u64 i=0; i < n_bar - 1; ++i) {
        // 1. Diagonal Factor
        s_cholesky_blocked_16x16(L, P);
        
        P += TS; // Move P pointer vertically of one block.
        f32* L_diag = L;
        f32* L_panel = L + TS; // Next tile of L
        u64 nb = n_bar - i - 1; 
        s_trsm_right_lower_t_16x16_th16(L_diag, P, L_panel, nb, TS);

        // 3. Rank Update
        P += 16*16; // Move P to the next diagonal block
        L += TS; // Move L pointer vertically of one block
        s_cholesky_rank16_update(L, P, nb, TS);

        L += 16*16; // Move L to the next diagonal block
    }

    // Compute the last diagonal 16x16 factor
    s_cholesky_blocked_16x16(L, P);
}

void d_cholesky_th8(f64* L, f64* P, u64 n) {
    u64 TS = n << 3; // Tile size = n * 8
    u64 n_bar = n >> 3; // n / 8

    for (u64 i = 0; i < n_bar - 1; ++i) {
        // Compute diagonal 8x8 factor
        d_cholesky_blocked_8x8(L, P);

        P += TS; // Move P pointer vertically of one block.
        u64 nb = n_bar - i - 1; // Number of blocks beneath the diag.
        // Compute the remaining part of the block column.
        d_trsm_right_lower_t_8x8_th8(L, P, L + TS, nb, TS);

        P += 8 * 8; // Move P to the next diagonal block
        L += TS; // Move L pointer vertically of one block.
        d_cholesky_rank8_update(L, P, nb, TS);

        L += 8 * 8; // Move L to the next diagonal block
    }

    // Compute the last diagonal 8x8 factor.
    d_cholesky_blocked_8x8(L, P);
}
