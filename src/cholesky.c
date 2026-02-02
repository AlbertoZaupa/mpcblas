#include <defs.h>
#include <math.h>
#include <common.h>

extern void trsm_cholesky_th8(f32* Li, f32* Pi, u32 nb, u32 TS);
extern void cholesky_rank8_update(f32* Li, f32* Pi, u32 nb, u32 TS);
extern void cholesky_asm_8x8(f32* L, f32* P);

// TH=16 Routines (ASM + Intrinsics)
extern void cholesky_intrin_16x16(f32* L, f32* P);
extern void cholesky_blocked_16x16(f32* L, f32* P);
extern void cholesky_asm_16x16(f32* L, f32* P);
extern void trsm_cholesky_th16(f32* L_diag, f32* P_panel, f32* L_panel, u32 nb, u32 TS);
extern void trsm_cholesky_blocked_16(f32* L_diag, f32* P_panel, f32* L_panel, u32 nb, u32 TS);
extern void trsm_asm_cholesky_th16(f32* L_diag, f32* P_panel, f32* L_panel, u32 nb, u32 TS);
extern void cholesky_rank16_update(f32* L, f32* P, u32 nb, u32 TS);
extern void cholesky_rank16_update_asm(f32* L, f32* P, u32 nb, u32 TS);

void cholesky_th8(f32* L, f32* P, u32 n) {
    u32 TS = n << 3; // Tile size = n * 8
    u32 n_bar = n >> 3; // n / 8

    // Loop n_bar - 1 times. The last iteration
    // only involves computing the diagonal cholesky
    // factor.
    for (u32 i=0; i < n_bar - 1; ++i) {
        // Compute diagonal 8x8 factor
        cholesky_asm_8x8(L, P);
        
        P += TS; // Move P pointer vertically of one block.
        u32 nb = n_bar - i - 1; // Number of blocks beneath the diag.
        // Compute the remaining part of the block column.
        trsm_cholesky_th8(L, P, nb, TS);

        P += 8*8; // Move P to the next diagonal block
        L += TS; // Move L pointer vertically of one block.
        cholesky_rank8_update(L, P, nb, TS);

        L += 8*8; // Move L to the next diagonal block
    }

    // Compute the last diagonal 8x8 factor.
    cholesky_asm_8x8(L, P);
}

void cholesky_th16(f32* L, f32* P, u32 n) {
    u32 TS = n << 4; // Tile size
    u32 n_bar = n >> 4; // n / 16

    for (u32 i=0; i < n_bar - 1; ++i) {
        // 1. Diagonal Factor
        cholesky_blocked_16x16(L, P);
        // 2. TRSM
        // P moves to next block in column (strip i, block i+1?)
        // Wait, logic in th8:
        // P += TS; // Move P vertically of one block?
        //   In th8, P += TS moves to next strip (row+8).
        //   Wait. "Move P pointer vertically of one block".
        //   Vertical blocks are in DIFFERENT strips.
        //   So P += TS is correct (next strip).
        // But P is input to TRSM.
        
        P += TS; 
        // L also needs to point to result location.
        // In th8 `trsm` takes `L, P`. `L` is diag. 
        // My trsm_16 takes `L_diag, P_panel, L_panel`.
        // So I need:
        f32* L_diag = L;
        f32* P_panel = P;
        f32* L_panel = L + TS; // Write to next strip in L
        
        u32 nb = n_bar - i - 1; 
        trsm_asm_cholesky_th16(L_diag, P_panel, L_panel, nb, TS);

        // 3. Rank Update
        // Update P_trailing..
        P += 16*16; 
        
        // L moves to start of panel used for update.
        L += TS; 
        cholesky_rank16_update_asm(L, P, nb, TS);

        // Advance L to next diagonal loop
        L += 16*16; // Move from L panel start (col i) to L diagonal (col i+1).
    }

    // Last diagonal
    cholesky_blocked_16x16(L, P);
}

void cholesky_looped_8x8(f32* L, f32* P) {
    for (u32 i=0; i<8; i++) {
        L[i*8+i] = 1 / sqrt(P[i*8+i]);
        for (u32 j=i+1; j<8; j++) L[i*8+j] = L[i*8+i] * P[i*8+j];
        for (u32 j=i+1; j<8; j++)
            for (u32 k=i+1; k<=j; k++) P[k*8+j] -= L[i*8+j] * L[i*8+k];
    }
}

void ltrs_looped_8x8(f32* L, f32* B) {
    for (u32 i=0; i<8; i++) {
        for (u32 j=0; j<8; j++) {
            B[j*8 + i] *= L[i*8 + i];
            for (u32 k=i+1; k<8; k++) B[j*8 + k] -= B[j*8 + i] * L[i*8 + k];
        }
    }
}