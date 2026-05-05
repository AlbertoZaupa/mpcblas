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

typedef f32 f32x4 __attribute__((vector_size(16), may_alias));
typedef f64 f64x2 __attribute__((vector_size(16), may_alias));

static void s_solve_edge_panel(f32* L, f32* P, u64 n, u64 th, u64 diag0, u64 edge0, u64 edge_rows) {
    u64 th_shift = th == 16 ? 4 : 3;
    u64 tile_stride = th * n;
    u64 diag_base = (diag0 >> th_shift) * tile_stride + diag0 * th;
    u64 edge_base = (edge0 >> th_shift) * tile_stride;
    f32* L_diag = L + diag_base;

    if (th == 8) {
        for (u64 j = 0; j < 8; ++j) {
            f32 inv_diag = L_diag[j * 8 + j];
            f32* P_col = P + edge_base + (diag0 + j) * 8;
            f32* L_col = L + edge_base + (diag0 + j) * 8;
            u64 r = 0;
            for (; r + 4 <= edge_rows; r += 4) {
                f32x4 acc = *(f32x4*)(P_col + r);
                for (u64 k = 0; k < j; ++k) {
                    acc -= *(f32x4*)(L + edge_base + (diag0 + k) * 8 + r) * L_diag[k * 8 + j];
                }
                *(f32x4*)(L_col + r) = acc * inv_diag;
            }
            for (; r < edge_rows; ++r) {
                f32 acc = P_col[r];
                for (u64 k = 0; k < j; ++k) {
                    acc -= L[edge_base + (diag0 + k) * 8 + r] * L_diag[k * 8 + j];
                }
                L_col[r] = acc * inv_diag;
            }
        }
        return;
    }

    for (u64 j = 0; j < th; ++j) {
        f32 inv_diag = L_diag[j * 16 + j];
        f32* P_col = P + edge_base + (diag0 + j) * 16;
        f32* L_col = L + edge_base + (diag0 + j) * 16;
        u64 r = 0;
        for (; r + 4 <= edge_rows; r += 4) {
            f32x4 acc = *(f32x4*)(P_col + r);
            for (u64 k = 0; k < j; ++k) {
                acc -= *(f32x4*)(L + edge_base + (diag0 + k) * 16 + r) * L_diag[k * 16 + j];
            }
            *(f32x4*)(L_col + r) = acc * inv_diag;
        }
        for (; r < edge_rows; ++r) {
            f32 acc = P_col[r];
            for (u64 k = 0; k < j; ++k) {
                acc -= L[edge_base + (diag0 + k) * 16 + r] * L_diag[k * 16 + j];
            }
            L_col[r] = acc * inv_diag;
        }
    }
}

static void s_solve_edge_panel_th16(f32* L_diag, f32* P_edge, f32* L_edge, u64 edge_rows, u64 TS) {
    for (u64 c = 0; c < 16; ++c) {
        for (u64 r = edge_rows; r < 16; ++r) {
            P_edge[c * 16 + r] = 0.0f;
        }
    }
    s_trsm_right_lower_t_16x16_th16(L_diag, P_edge, L_edge, 1, TS);
}

static void s_solve_edge_panel_th16_r4(f32* L_diag, f32* P_edge, f32* L_edge) {
    f32x4 x[16];

    for (u64 j = 0; j < 16; ++j) {
        f32x4 acc = *(f32x4*)(P_edge + j * 16);
        for (u64 k = 0; k < j; ++k) {
            acc -= x[k] * L_diag[k * 16 + j];
        }
        x[j] = acc * L_diag[j * 16 + j];
        *(f32x4*)(L_edge + j * 16) = x[j];
    }
}

static void s_solve_edge_panel_th16_r8(f32* L_diag, f32* P_edge, f32* L_edge) {
    f32x4 x0[16];
    f32x4 x1[16];

    for (u64 j = 0; j < 16; ++j) {
        f32x4 acc0 = *(f32x4*)(P_edge + j * 16);
        f32x4 acc1 = *(f32x4*)(P_edge + j * 16 + 4);
        for (u64 k = 0; k < j; ++k) {
            f32 diag = L_diag[k * 16 + j];
            acc0 -= x0[k] * diag;
            acc1 -= x1[k] * diag;
        }
        f32 inv_diag = L_diag[j * 16 + j];
        x0[j] = acc0 * inv_diag;
        x1[j] = acc1 * inv_diag;
        *(f32x4*)(L_edge + j * 16) = x0[j];
        *(f32x4*)(L_edge + j * 16 + 4) = x1[j];
    }
}

static void s_solve_edge_panel_th16_r12(f32* L_diag, f32* P_edge, f32* L_edge) {
    f32x4 x0[16];
    f32x4 x1[16];
    f32x4 x2[16];

    for (u64 j = 0; j < 16; ++j) {
        f32x4 acc0 = *(f32x4*)(P_edge + j * 16);
        f32x4 acc1 = *(f32x4*)(P_edge + j * 16 + 4);
        f32x4 acc2 = *(f32x4*)(P_edge + j * 16 + 8);
        for (u64 k = 0; k < j; ++k) {
            f32 diag = L_diag[k * 16 + j];
            acc0 -= x0[k] * diag;
            acc1 -= x1[k] * diag;
            acc2 -= x2[k] * diag;
        }
        f32 inv_diag = L_diag[j * 16 + j];
        x0[j] = acc0 * inv_diag;
        x1[j] = acc1 * inv_diag;
        x2[j] = acc2 * inv_diag;
        *(f32x4*)(L_edge + j * 16) = x0[j];
        *(f32x4*)(L_edge + j * 16 + 4) = x1[j];
        *(f32x4*)(L_edge + j * 16 + 8) = x2[j];
    }
}

static void d_solve_edge_panel(f64* L, f64* P, u64 n, u64 th, u64 diag0, u64 edge0, u64 edge_rows) {
    u64 th_shift = th == 16 ? 4 : 3;
    u64 tile_stride = th * n;
    u64 diag_base = (diag0 >> th_shift) * tile_stride + diag0 * th;
    u64 edge_base = (edge0 >> th_shift) * tile_stride;
    f64* L_diag = L + diag_base;

    for (u64 j = 0; j < 8; ++j) {
        f64 inv_diag = L_diag[j * 8 + j];
        f64* P_col = P + edge_base + (diag0 + j) * 8;
        f64* L_col = L + edge_base + (diag0 + j) * 8;
        u64 r = 0;
        for (; r + 2 <= edge_rows; r += 2) {
            f64x2 acc = *(f64x2*)(P_col + r);
            for (u64 k = 0; k < j; ++k) {
                acc -= *(f64x2*)(L + edge_base + (diag0 + k) * 8 + r) * L_diag[k * 8 + j];
            }
            *(f64x2*)(L_col + r) = acc * inv_diag;
        }
        for (; r < edge_rows; ++r) {
            f64 acc = P_col[r];
            for (u64 k = 0; k < j; ++k) {
                acc -= L[edge_base + (diag0 + k) * 8 + r] * L_diag[k * 8 + j];
            }
            L_col[r] = acc * inv_diag;
        }
    }
}

static void s_update_edge_trailing_th16(f32* L, f32* P, u64 n, u64 panel0, u64 trailing0, u64 edge0, u64 edge_rows) {
    u64 tile_stride = 16 * n;
    u64 edge_base = (edge0 >> 4) * tile_stride;
    u64 col = trailing0;
    u64 col_end = edge0 + edge_rows;

    for (; col + 4 <= col_end; col += 4) {
        u64 col_tile_base = (col >> 4) * tile_stride;
        u64 col_rem = col & 15;
        for (u64 r = 0; r < edge_rows; r += 4) {
            f32x4 acc0 = *(f32x4*)(P + edge_base + (col + 0) * 16 + r);
            f32x4 acc1 = *(f32x4*)(P + edge_base + (col + 1) * 16 + r);
            f32x4 acc2 = *(f32x4*)(P + edge_base + (col + 2) * 16 + r);
            f32x4 acc3 = *(f32x4*)(P + edge_base + (col + 3) * 16 + r);

            for (u64 k = 0; k < 16; ++k) {
                f32* L_col = L + edge_base + (panel0 + k) * 16;
                f32x4 l_rows = *(f32x4*)(L_col + r);
                f32x4 l_cols = *(f32x4*)(L + col_tile_base + (panel0 + k) * 16 + col_rem);
                acc0 -= l_rows * l_cols[0];
                acc1 -= l_rows * l_cols[1];
                acc2 -= l_rows * l_cols[2];
                acc3 -= l_rows * l_cols[3];
            }

            *(f32x4*)(P + edge_base + (col + 0) * 16 + r) = acc0;
            *(f32x4*)(P + edge_base + (col + 1) * 16 + r) = acc1;
            *(f32x4*)(P + edge_base + (col + 2) * 16 + r) = acc2;
            *(f32x4*)(P + edge_base + (col + 3) * 16 + r) = acc3;
        }
    }

    for (; col < col_end; ++col) {
        u64 col_panel_base = (col >> 4) * tile_stride + panel0 * 16 + (col & 15);
        for (u64 r = 0; r < edge_rows; r += 4) {
            f32x4 acc = *(f32x4*)(P + edge_base + col * 16 + r);
            u64 row_panel_base = edge_base + panel0 * 16 + r;
            acc -= *(f32x4*)(L + row_panel_base + 0)   * L[col_panel_base + 0];
            acc -= *(f32x4*)(L + row_panel_base + 16)  * L[col_panel_base + 16];
            acc -= *(f32x4*)(L + row_panel_base + 32)  * L[col_panel_base + 32];
            acc -= *(f32x4*)(L + row_panel_base + 48)  * L[col_panel_base + 48];
            acc -= *(f32x4*)(L + row_panel_base + 64)  * L[col_panel_base + 64];
            acc -= *(f32x4*)(L + row_panel_base + 80)  * L[col_panel_base + 80];
            acc -= *(f32x4*)(L + row_panel_base + 96)  * L[col_panel_base + 96];
            acc -= *(f32x4*)(L + row_panel_base + 112) * L[col_panel_base + 112];
            acc -= *(f32x4*)(L + row_panel_base + 128) * L[col_panel_base + 128];
            acc -= *(f32x4*)(L + row_panel_base + 144) * L[col_panel_base + 144];
            acc -= *(f32x4*)(L + row_panel_base + 160) * L[col_panel_base + 160];
            acc -= *(f32x4*)(L + row_panel_base + 176) * L[col_panel_base + 176];
            acc -= *(f32x4*)(L + row_panel_base + 192) * L[col_panel_base + 192];
            acc -= *(f32x4*)(L + row_panel_base + 208) * L[col_panel_base + 208];
            acc -= *(f32x4*)(L + row_panel_base + 224) * L[col_panel_base + 224];
            acc -= *(f32x4*)(L + row_panel_base + 240) * L[col_panel_base + 240];
            *(f32x4*)(P + edge_base + col * 16 + r) = acc;
        }
    }
}

static void s_update_edge_trailing(f32* L, f32* P, u64 n, u64 th, u64 panel0, u64 trailing0, u64 edge0, u64 edge_rows) {
    u64 th_mask = th - 1;
    u64 tile_stride = th * n;
    u64 th_shift = th == 16 ? 4 : 3;
    u64 edge_base = (edge0 >> th_shift) * tile_stride;

    if (th == 16) {
        s_update_edge_trailing_th16(L, P, n, panel0, trailing0, edge0, edge_rows);
        return;
    }

    if (th == 8) {
        for (u64 col = trailing0; col < edge0; ++col) {
            u64 col_panel_base = (col >> 3) * tile_stride + panel0 * 8 + (col & th_mask);
            u64 r = 0;
            for (; r + 4 <= edge_rows; r += 4) {
                f32x4 acc = *(f32x4*)(P + edge_base + col * 8 + r);
                u64 row_panel_base = edge_base + panel0 * 8 + r;
                acc -= *(f32x4*)(L + row_panel_base + 0)  * L[col_panel_base + 0];
                acc -= *(f32x4*)(L + row_panel_base + 8)  * L[col_panel_base + 8];
                acc -= *(f32x4*)(L + row_panel_base + 16) * L[col_panel_base + 16];
                acc -= *(f32x4*)(L + row_panel_base + 24) * L[col_panel_base + 24];
                acc -= *(f32x4*)(L + row_panel_base + 32) * L[col_panel_base + 32];
                acc -= *(f32x4*)(L + row_panel_base + 40) * L[col_panel_base + 40];
                acc -= *(f32x4*)(L + row_panel_base + 48) * L[col_panel_base + 48];
                acc -= *(f32x4*)(L + row_panel_base + 56) * L[col_panel_base + 56];
                *(f32x4*)(P + edge_base + col * 8 + r) = acc;
            }
            for (; r < edge_rows; ++r) {
                f32* P_rc = P + edge_base + col * 8 + r;
                u64 row_panel_base = edge_base + panel0 * 8 + r;
                f32 acc = *P_rc;
                acc -= L[row_panel_base + 0]  * L[col_panel_base + 0];
                acc -= L[row_panel_base + 8]  * L[col_panel_base + 8];
                acc -= L[row_panel_base + 16] * L[col_panel_base + 16];
                acc -= L[row_panel_base + 24] * L[col_panel_base + 24];
                acc -= L[row_panel_base + 32] * L[col_panel_base + 32];
                acc -= L[row_panel_base + 40] * L[col_panel_base + 40];
                acc -= L[row_panel_base + 48] * L[col_panel_base + 48];
                acc -= L[row_panel_base + 56] * L[col_panel_base + 56];
                *P_rc = acc;
            }
        }

        for (u64 r = 0; r < edge_rows; ++r) {
            u64 row = edge0 + r;
            u64 row_panel_base = edge_base + panel0 * 8 + r;
            for (u64 col = edge0; col <= row; ++col) {
                f32* P_rc = P + edge_base + col * 8 + r;
                f32 acc = *P_rc;
                u64 col_panel_base = edge_base + panel0 * 8 + (col - edge0);
                acc -= L[row_panel_base + 0]  * L[col_panel_base + 0];
                acc -= L[row_panel_base + 8]  * L[col_panel_base + 8];
                acc -= L[row_panel_base + 16] * L[col_panel_base + 16];
                acc -= L[row_panel_base + 24] * L[col_panel_base + 24];
                acc -= L[row_panel_base + 32] * L[col_panel_base + 32];
                acc -= L[row_panel_base + 40] * L[col_panel_base + 40];
                acc -= L[row_panel_base + 48] * L[col_panel_base + 48];
                acc -= L[row_panel_base + 56] * L[col_panel_base + 56];
                *P_rc = acc;
            }
        }
        return;
    }

    for (u64 col = trailing0; col < edge0; ++col) {
        u64 col_panel_base = (col >> 4) * tile_stride + panel0 * 16 + (col & th_mask);
        u64 r = 0;
        for (; r + 4 <= edge_rows; r += 4) {
            f32x4 acc = *(f32x4*)(P + edge_base + col * 16 + r);
            u64 row_panel_base = edge_base + panel0 * 16 + r;
            acc -= *(f32x4*)(L + row_panel_base + 0)   * L[col_panel_base + 0];
            acc -= *(f32x4*)(L + row_panel_base + 16)  * L[col_panel_base + 16];
            acc -= *(f32x4*)(L + row_panel_base + 32)  * L[col_panel_base + 32];
            acc -= *(f32x4*)(L + row_panel_base + 48)  * L[col_panel_base + 48];
            acc -= *(f32x4*)(L + row_panel_base + 64)  * L[col_panel_base + 64];
            acc -= *(f32x4*)(L + row_panel_base + 80)  * L[col_panel_base + 80];
            acc -= *(f32x4*)(L + row_panel_base + 96)  * L[col_panel_base + 96];
            acc -= *(f32x4*)(L + row_panel_base + 112) * L[col_panel_base + 112];
            acc -= *(f32x4*)(L + row_panel_base + 128) * L[col_panel_base + 128];
            acc -= *(f32x4*)(L + row_panel_base + 144) * L[col_panel_base + 144];
            acc -= *(f32x4*)(L + row_panel_base + 160) * L[col_panel_base + 160];
            acc -= *(f32x4*)(L + row_panel_base + 176) * L[col_panel_base + 176];
            acc -= *(f32x4*)(L + row_panel_base + 192) * L[col_panel_base + 192];
            acc -= *(f32x4*)(L + row_panel_base + 208) * L[col_panel_base + 208];
            acc -= *(f32x4*)(L + row_panel_base + 224) * L[col_panel_base + 224];
            acc -= *(f32x4*)(L + row_panel_base + 240) * L[col_panel_base + 240];
            *(f32x4*)(P + edge_base + col * 16 + r) = acc;
        }
        for (; r < edge_rows; ++r) {
            f32* P_rc = P + edge_base + col * 16 + r;
            u64 row_panel_base = edge_base + panel0 * 16 + r;
            f32 acc = *P_rc;
            acc -= L[row_panel_base + 0]   * L[col_panel_base + 0];
            acc -= L[row_panel_base + 16]  * L[col_panel_base + 16];
            acc -= L[row_panel_base + 32]  * L[col_panel_base + 32];
            acc -= L[row_panel_base + 48]  * L[col_panel_base + 48];
            acc -= L[row_panel_base + 64]  * L[col_panel_base + 64];
            acc -= L[row_panel_base + 80]  * L[col_panel_base + 80];
            acc -= L[row_panel_base + 96]  * L[col_panel_base + 96];
            acc -= L[row_panel_base + 112] * L[col_panel_base + 112];
            acc -= L[row_panel_base + 128] * L[col_panel_base + 128];
            acc -= L[row_panel_base + 144] * L[col_panel_base + 144];
            acc -= L[row_panel_base + 160] * L[col_panel_base + 160];
            acc -= L[row_panel_base + 176] * L[col_panel_base + 176];
            acc -= L[row_panel_base + 192] * L[col_panel_base + 192];
            acc -= L[row_panel_base + 208] * L[col_panel_base + 208];
            acc -= L[row_panel_base + 224] * L[col_panel_base + 224];
            acc -= L[row_panel_base + 240] * L[col_panel_base + 240];
            *P_rc = acc;
        }
    }

    for (u64 col = edge0; col < edge0 + edge_rows; ++col) {
        u64 col_panel_base = edge_base + panel0 * 16 + (col - edge0);
        u64 r = 0;
        for (; r + 4 <= edge_rows; r += 4) {
            f32x4 acc = *(f32x4*)(P + edge_base + col * 16 + r);
            u64 row_panel_base = edge_base + panel0 * 16 + r;
            acc -= *(f32x4*)(L + row_panel_base + 0)   * L[col_panel_base + 0];
            acc -= *(f32x4*)(L + row_panel_base + 16)  * L[col_panel_base + 16];
            acc -= *(f32x4*)(L + row_panel_base + 32)  * L[col_panel_base + 32];
            acc -= *(f32x4*)(L + row_panel_base + 48)  * L[col_panel_base + 48];
            acc -= *(f32x4*)(L + row_panel_base + 64)  * L[col_panel_base + 64];
            acc -= *(f32x4*)(L + row_panel_base + 80)  * L[col_panel_base + 80];
            acc -= *(f32x4*)(L + row_panel_base + 96)  * L[col_panel_base + 96];
            acc -= *(f32x4*)(L + row_panel_base + 112) * L[col_panel_base + 112];
            acc -= *(f32x4*)(L + row_panel_base + 128) * L[col_panel_base + 128];
            acc -= *(f32x4*)(L + row_panel_base + 144) * L[col_panel_base + 144];
            acc -= *(f32x4*)(L + row_panel_base + 160) * L[col_panel_base + 160];
            acc -= *(f32x4*)(L + row_panel_base + 176) * L[col_panel_base + 176];
            acc -= *(f32x4*)(L + row_panel_base + 192) * L[col_panel_base + 192];
            acc -= *(f32x4*)(L + row_panel_base + 208) * L[col_panel_base + 208];
            acc -= *(f32x4*)(L + row_panel_base + 224) * L[col_panel_base + 224];
            acc -= *(f32x4*)(L + row_panel_base + 240) * L[col_panel_base + 240];
            *(f32x4*)(P + edge_base + col * 16 + r) = acc;
        }
        for (; r < edge_rows; ++r) {
            f32* P_rc = P + edge_base + col * 16 + r;
            u64 row_panel_base = edge_base + panel0 * 16 + r;
            f32 acc = *P_rc;
            acc -= L[row_panel_base + 0]   * L[col_panel_base + 0];
            acc -= L[row_panel_base + 16]  * L[col_panel_base + 16];
            acc -= L[row_panel_base + 32]  * L[col_panel_base + 32];
            acc -= L[row_panel_base + 48]  * L[col_panel_base + 48];
            acc -= L[row_panel_base + 64]  * L[col_panel_base + 64];
            acc -= L[row_panel_base + 80]  * L[col_panel_base + 80];
            acc -= L[row_panel_base + 96]  * L[col_panel_base + 96];
            acc -= L[row_panel_base + 112] * L[col_panel_base + 112];
            acc -= L[row_panel_base + 128] * L[col_panel_base + 128];
            acc -= L[row_panel_base + 144] * L[col_panel_base + 144];
            acc -= L[row_panel_base + 160] * L[col_panel_base + 160];
            acc -= L[row_panel_base + 176] * L[col_panel_base + 176];
            acc -= L[row_panel_base + 192] * L[col_panel_base + 192];
            acc -= L[row_panel_base + 208] * L[col_panel_base + 208];
            acc -= L[row_panel_base + 224] * L[col_panel_base + 224];
            acc -= L[row_panel_base + 240] * L[col_panel_base + 240];
            *P_rc = acc;
        }
    }
}

static void s_cholesky_edge_compact_th16(f32* L, f32* P, u64 n, u64 edge0, u64 edge_rows) {
    u64 edge_base = (edge0 >> 4) * 16 * n;

    if (edge_rows <= 8) {
        f32 S[8 * 8] __attribute__((aligned(64)));
        f32 LS[8 * 8] __attribute__((aligned(64)));

        for (u64 c = 0; c < 8; ++c) {
            for (u64 r = 0; r < 8; ++r) {
                S[c * 8 + r] = (r == c) ? 1.0f : 0.0f;
                LS[c * 8 + r] = 0.0f;
            }
        }

        for (u64 c = 0; c < edge_rows; ++c) {
            for (u64 r = 0; r < edge_rows; ++r) {
                S[c * 8 + r] = P[edge_base + (edge0 + c) * 16 + r];
            }
        }

        s_cholesky_asm_8x8(LS, S);
        for (u64 c = 0; c < edge_rows; ++c) {
            for (u64 r = c; r < edge_rows; ++r) {
                L[edge_base + (edge0 + c) * 16 + r] = LS[c * 8 + r];
            }
        }
        return;
    }

    f32 S[16 * 16] __attribute__((aligned(64)));
    f32 LS[16 * 16] __attribute__((aligned(64)));

    for (u64 c = 0; c < 16; ++c) {
        for (u64 r = 0; r < 16; ++r) {
            S[c * 16 + r] = (r == c) ? 1.0f : 0.0f;
            LS[c * 16 + r] = 0.0f;
        }
    }

    for (u64 c = 0; c < edge_rows; ++c) {
        for (u64 r = 0; r < edge_rows; ++r) {
            S[c * 16 + r] = P[edge_base + (edge0 + c) * 16 + r];
        }
    }

    s_cholesky_blocked_16x16(LS, S);
    for (u64 c = 0; c < edge_rows; ++c) {
        for (u64 r = c; r < edge_rows; ++r) {
            L[edge_base + (edge0 + c) * 16 + r] = LS[c * 16 + r];
        }
    }
}

static void d_update_edge_trailing(f64* L, f64* P, u64 n, u64 th, u64 panel0, u64 trailing0, u64 edge0, u64 edge_rows) {
    u64 th_mask = th - 1;
    u64 tile_stride = th * n;
    u64 th_shift = th == 16 ? 4 : 3;
    u64 edge_base = (edge0 >> th_shift) * tile_stride;

    for (u64 col = trailing0; col < edge0; ++col) {
        u64 col_panel_base = (col >> 3) * tile_stride + panel0 * 8 + (col & th_mask);
        u64 r = 0;
        for (; r + 2 <= edge_rows; r += 2) {
            f64x2 acc = *(f64x2*)(P + edge_base + col * 8 + r);
            u64 row_panel_base = edge_base + panel0 * 8 + r;
            acc -= *(f64x2*)(L + row_panel_base + 0)  * L[col_panel_base + 0];
            acc -= *(f64x2*)(L + row_panel_base + 8)  * L[col_panel_base + 8];
            acc -= *(f64x2*)(L + row_panel_base + 16) * L[col_panel_base + 16];
            acc -= *(f64x2*)(L + row_panel_base + 24) * L[col_panel_base + 24];
            acc -= *(f64x2*)(L + row_panel_base + 32) * L[col_panel_base + 32];
            acc -= *(f64x2*)(L + row_panel_base + 40) * L[col_panel_base + 40];
            acc -= *(f64x2*)(L + row_panel_base + 48) * L[col_panel_base + 48];
            acc -= *(f64x2*)(L + row_panel_base + 56) * L[col_panel_base + 56];
            *(f64x2*)(P + edge_base + col * 8 + r) = acc;
        }
        for (; r < edge_rows; ++r) {
            f64* P_rc = P + edge_base + col * 8 + r;
            u64 row_panel_base = edge_base + panel0 * 8 + r;
            f64 acc = *P_rc;
            acc -= L[row_panel_base + 0]  * L[col_panel_base + 0];
            acc -= L[row_panel_base + 8]  * L[col_panel_base + 8];
            acc -= L[row_panel_base + 16] * L[col_panel_base + 16];
            acc -= L[row_panel_base + 24] * L[col_panel_base + 24];
            acc -= L[row_panel_base + 32] * L[col_panel_base + 32];
            acc -= L[row_panel_base + 40] * L[col_panel_base + 40];
            acc -= L[row_panel_base + 48] * L[col_panel_base + 48];
            acc -= L[row_panel_base + 56] * L[col_panel_base + 56];
            *P_rc = acc;
        }
    }

    for (u64 r = 0; r < edge_rows; ++r) {
        u64 row = edge0 + r;
        u64 row_panel_base = edge_base + panel0 * 8 + r;
        for (u64 col = edge0; col <= row; ++col) {
            f64* P_rc = P + edge_base + col * 8 + r;
            f64 acc = *P_rc;
            u64 col_panel_base = edge_base + panel0 * 8 + (col - edge0);
            acc -= L[row_panel_base + 0]  * L[col_panel_base + 0];
            acc -= L[row_panel_base + 8]  * L[col_panel_base + 8];
            acc -= L[row_panel_base + 16] * L[col_panel_base + 16];
            acc -= L[row_panel_base + 24] * L[col_panel_base + 24];
            acc -= L[row_panel_base + 32] * L[col_panel_base + 32];
            acc -= L[row_panel_base + 40] * L[col_panel_base + 40];
            acc -= L[row_panel_base + 48] * L[col_panel_base + 48];
            acc -= L[row_panel_base + 56] * L[col_panel_base + 56];
            *P_rc = acc;
        }
    }
}

static void s_cholesky_edge_diag(f32* L, f32* P, u64 n, u64 th, u64 diag0, u64 diag_rows) {
    u64 th_shift = th == 16 ? 4 : 3;
    u64 base = (diag0 >> th_shift) * th * n;

    for (u64 j = 0; j < diag_rows; ++j) {
        for (u64 i = j; i < diag_rows; ++i) {
            f32 sum = 0.0f;
            for (u64 k = 0; k < j; ++k) {
                sum += L[base + (diag0 + k) * th + i] *
                       L[base + (diag0 + k) * th + j];
            }

            u64 idx = base + (diag0 + j) * th + i;
            f32 val = P[idx] - sum;
            if (i == j) {
                if (val <= 0.0f) val = 1e-6f;
                L[idx] = 1.0f / sqrtf(val);
            } else {
                L[idx] = val * L[base + (diag0 + j) * th + j];
            }
        }
    }
}

static void d_cholesky_edge_diag(f64* L, f64* P, u64 n, u64 th, u64 diag0, u64 diag_rows) {
    u64 th_shift = th == 16 ? 4 : 3;
    u64 base = (diag0 >> th_shift) * th * n;

    for (u64 j = 0; j < diag_rows; ++j) {
        for (u64 i = j; i < diag_rows; ++i) {
            f64 sum = 0.0;
            for (u64 k = 0; k < j; ++k) {
                sum += L[base + (diag0 + k) * th + i] *
                       L[base + (diag0 + k) * th + j];
            }

            u64 idx = base + (diag0 + j) * th + i;
            f64 val = P[idx] - sum;
            if (i == j) {
                if (val <= 0.0) val = 1e-12;
                L[idx] = 1.0 / sqrt(val);
            } else {
                L[idx] = val * L[base + (diag0 + j) * th + j];
            }
        }
    }
}

void s_cholesky_th8(f32* L, f32* P, u64 n) {
    if (n == 0) return;

    if (n & 7) {
        u64 TH = 8;
        u64 TS = n << 3;
        u64 n_full = n >> 3;
        u64 edge_rows = n & 7;
        u64 edge0 = n_full << 3;

        for (u64 i = 0; i < n_full; ++i) {
            u64 diag_offset = i * TS + i * TH * TH;
            f32* L_diag = L + diag_offset;
            f32* P_diag = P + diag_offset;
            s_cholesky_asm_8x8(L_diag, P_diag);

            u64 nb = n_full - i - 1;
            if (nb) {
                s_trsm_cholesky_th8(L_diag, P_diag + TS, nb, TS);
                s_cholesky_rank8_update(L_diag + TS, P_diag + TS + TH * TH, nb, TS);
            }

            s_solve_edge_panel(L, P, n, TH, i << 3, edge0, edge_rows);
            s_update_edge_trailing(L, P, n, TH, i << 3, (i + 1) << 3, edge0, edge_rows);
        }

        s_cholesky_edge_diag(L, P, n, TH, edge0, edge_rows);
        return;
    }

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
    if (n == 0) return;

    if (n & 15) {
        u64 TH = 16;
        u64 TS = n << 4;
        u64 n_full = n >> 4;
        u64 edge_rows = n & 15;
        u64 edge0 = n_full << 4;
        u64 edge_base = n_full * TS;

        for (u64 i = 0; i < n_full; ++i) {
            u64 diag_offset = i * TS + i * TH * TH;
            f32* L_diag = L + diag_offset;
            f32* P_diag = P + diag_offset;
            s_cholesky_blocked_16x16(L_diag, P_diag);

            u64 nb = n_full - i - 1;
            if (nb) {
                s_trsm_right_lower_t_16x16_th16(L_diag, P_diag + TS, L_diag + TS, nb, TS);
                s_cholesky_rank16_update(L_diag + TS, P_diag + TS + TH * TH, nb, TS);
            }

            if (edge_rows <= 4) {
                s_solve_edge_panel_th16_r4(L_diag, P + edge_base + (i << 8), L + edge_base + (i << 8));
            } else if (edge_rows <= 8) {
                s_solve_edge_panel_th16_r8(L_diag, P + edge_base + (i << 8), L + edge_base + (i << 8));
            } else if (edge_rows <= 12) {
                s_solve_edge_panel_th16_r12(L_diag, P + edge_base + (i << 8), L + edge_base + (i << 8));
            } else {
                s_solve_edge_panel_th16(L_diag, P + edge_base + (i << 8), L + edge_base + (i << 8), edge_rows, TS);
            }
            s_update_edge_trailing(L, P, n, TH, i << 4, (i + 1) << 4, edge0, edge_rows);
        }

        if (n_full == 0 || edge_rows != 8) {
            s_cholesky_edge_diag(L, P, n, TH, edge0, edge_rows);
        } else {
            s_cholesky_edge_compact_th16(L, P, n, edge0, edge_rows);
        }
        return;
    }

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
    if (n == 0) return;

    if (n & 7) {
        u64 TH = 8;
        u64 TS = n << 3;
        u64 n_full = n >> 3;
        u64 edge_rows = n & 7;
        u64 edge0 = n_full << 3;

        for (u64 i = 0; i < n_full; ++i) {
            u64 diag_offset = i * TS + i * TH * TH;
            f64* L_diag = L + diag_offset;
            f64* P_diag = P + diag_offset;
            d_cholesky_blocked_8x8(L_diag, P_diag);

            u64 nb = n_full - i - 1;
            if (nb) {
                d_trsm_right_lower_t_8x8_th8(L_diag, P_diag + TS, L_diag + TS, nb, TS);
                d_cholesky_rank8_update(L_diag + TS, P_diag + TS + TH * TH, nb, TS);
            }

            d_solve_edge_panel(L, P, n, TH, i << 3, edge0, edge_rows);
            d_update_edge_trailing(L, P, n, TH, i << 3, (i + 1) << 3, edge0, edge_rows);
        }

        d_cholesky_edge_diag(L, P, n, TH, edge0, edge_rows);
        return;
    }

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
