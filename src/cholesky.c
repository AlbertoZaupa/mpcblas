#include <defs.h>
#include <math.h>
#include <misc.h>

extern void s_trsm_cholesky_th8(f32* Li, f32* Pi, u64 nb, u64 TS);
extern void s_cholesky_rank8_update(f32* Li, f32* Pi, u64 nb, u64 TS);
extern void s_cholesky_asm_8x8(f32* L, f32* P);
extern void d_cholesky_asm_8x8(f64* L, f64* P);
extern void d_cholesky_blocked_8x8(f64* L, f64* P);
extern void d_trsm_rlt_8x8_th8(f64* L_diag, f64* P_panel, f64* L_panel, u64 nb, u64 TS);
extern void d_cholesky_rank8_update(f64* Li, f64* Pi, u64 nb, u64 TS);

extern void s_cholesky_blocked_16x16(f32* L, f32* P);
extern void s_trsm_rlt_16x16_th16(f32* L_diag, f32* P_panel, f32* L_panel, u64 nb, u64 TS);
extern void s_cholesky_rank16_update(f32* L, f32* P, u64 nb, u64 TS);

extern void s_cholesky_solve_edge_panel_th8(f32* L_diag, f32* P_edge, f32* L_edge, u64 edge_rows);
extern void d_cholesky_solve_edge_panel_th8(f64* L_diag, f64* P_edge, f64* L_edge, u64 edge_rows);
extern void s_cholesky_solve_edge_panel_th16(f32* L_diag, f32* P_edge, f32* L_edge, u64 edge_rows, u64 TS);
extern void s_cholesky_update_edge_trailing_th8(f32* L, f32* P, u64 n, u64 panel0, u64 trailing0, u64 edge0, u64 edge_rows);
extern void d_cholesky_update_edge_trailing_th8(f64* L, f64* P, u64 n, u64 panel0, u64 trailing0, u64 edge0, u64 edge_rows);
extern void s_cholesky_update_edge_trailing_th16(f32* L, f32* P, u64 n, u64 panel0, u64 trailing0, u64 edge0, u64 edge_rows);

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

static void s_cholesky_edge_compact_th8(f32* L, f32* P, u64 n, u64 edge0, u64 edge_rows) {
    u64 edge_base = (edge0 >> 3) * 8 * n;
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
            S[c * 8 + r] = P[edge_base + (edge0 + c) * 8 + r];
        }
    }

    s_cholesky_asm_8x8(LS, S);
    for (u64 c = 0; c < edge_rows; ++c) {
        for (u64 r = c; r < edge_rows; ++r) {
            L[edge_base + (edge0 + c) * 8 + r] = LS[c * 8 + r];
        }
    }
}

static void d_cholesky_edge_compact_th8(f64* L, f64* P, u64 n, u64 edge0, u64 edge_rows) {
    u64 edge_base = (edge0 >> 3) * 8 * n;
    f64 S[8 * 8] __attribute__((aligned(64)));
    f64 LS[8 * 8] __attribute__((aligned(64)));

    for (u64 c = 0; c < 8; ++c) {
        for (u64 r = 0; r < 8; ++r) {
            S[c * 8 + r] = (r == c) ? 1.0 : 0.0;
            LS[c * 8 + r] = 0.0;
        }
    }

    for (u64 c = 0; c < edge_rows; ++c) {
        for (u64 r = 0; r < edge_rows; ++r) {
            S[c * 8 + r] = P[edge_base + (edge0 + c) * 8 + r];
        }
    }

    d_cholesky_blocked_8x8(LS, S);
    for (u64 c = 0; c < edge_rows; ++c) {
        for (u64 r = c; r < edge_rows; ++r) {
            L[edge_base + (edge0 + c) * 8 + r] = LS[c * 8 + r];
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

void s_cholesky_th8(f32* L, f32* P, u64 n) {
    if (n == 0) return;

    if (n & 7) {
        u64 TH = 8;
        u64 TS = n << 3;
        u64 n_full = n >> 3;
        u64 edge_rows = n & 7;
        u64 edge0 = n_full << 3;
        u64 edge_base = n_full * TS;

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

            s_cholesky_solve_edge_panel_th8(L_diag, P + edge_base + (i << 6), L + edge_base + (i << 6), edge_rows);
            s_cholesky_update_edge_trailing_th8(L, P, n, i << 3, (i + 1) << 3, edge0, edge_rows);
        }

        if (n_full == 0 || edge_rows < 5) {
            s_cholesky_edge_diag(L, P, n, TH, edge0, edge_rows);
        } else {
            s_cholesky_edge_compact_th8(L, P, n, edge0, edge_rows);
        }
        return;
    }

    u64 TS = n << 3;
    u64 n_bar = n >> 3;

    for (u64 i = 0; i < n_bar - 1; ++i) {
        s_cholesky_asm_8x8(L, P);

        P += TS;
        u64 nb = n_bar - i - 1;
        s_trsm_cholesky_th8(L, P, nb, TS);

        P += 8 * 8;
        L += TS;
        s_cholesky_rank8_update(L, P, nb, TS);

        L += 8 * 8;
    }

    s_cholesky_asm_8x8(L, P);
}

void s_cholesky_noinvd_th8(f32* L, f32* P, u64 n) {
    if (n == 0) return;

    if (n & 7) {
        u64 TH = 8;
        u64 TS = n << 3;
        u64 n_full = n >> 3;
        u64 edge_rows = n & 7;
        u64 edge0 = n_full << 3;
        u64 edge_base = n_full * TS;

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

            s_cholesky_solve_edge_panel_th8(L_diag, P + edge_base + (i << 6), L + edge_base + (i << 6), edge_rows);
            s_patch_chol_diag_th8(L_diag, 8);
            s_cholesky_update_edge_trailing_th8(L, P, n, i << 3, (i + 1) << 3, edge0, edge_rows);
        }

        if (n_full == 0 || edge_rows < 5) {
            s_cholesky_edge_diag(L, P, n, TH, edge0, edge_rows);
        } else {
            s_cholesky_edge_compact_th8(L, P, n, edge0, edge_rows);
        }
        s_patch_chol_diag_th8(L + edge_base + 8*edge0, n - edge0);
        return;
    }

    u64 TS = n << 3;
    u64 n_bar = n >> 3;

    for (u64 i = 0; i < n_bar - 1; ++i) {
        s_cholesky_asm_8x8(L, P);

        P += TS;
        u64 nb = n_bar - i - 1;
        s_trsm_cholesky_th8(L, P, nb, TS);
        s_patch_chol_diag_th8(L, 8);

        P += 8 * 8;
        L += TS;
        s_cholesky_rank8_update(L, P, nb, TS);

        L += 8 * 8;
    }

    s_cholesky_asm_8x8(L, P);
    s_patch_chol_diag_th8(L, 8);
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
                s_trsm_rlt_16x16_th16(L_diag, P_diag + TS, L_diag + TS, nb, TS);
                s_cholesky_rank16_update(L_diag + TS, P_diag + TS + TH * TH, nb, TS);
            }

            s_cholesky_solve_edge_panel_th16(L_diag, P + edge_base + (i << 8), L + edge_base + (i << 8), edge_rows, TS);
            s_cholesky_update_edge_trailing_th16(L, P, n, i << 4, (i + 1) << 4, edge0, edge_rows);
        }

        if (n_full == 0 || edge_rows != 8) {
            s_cholesky_edge_diag(L, P, n, TH, edge0, edge_rows);
        } else {
            s_cholesky_edge_compact_th16(L, P, n, edge0, edge_rows);
        }
        return;
    }

    u64 TS = n << 4;
    u64 n_bar = n >> 4;

    for (u64 i = 0; i < n_bar - 1; ++i) {
        s_cholesky_blocked_16x16(L, P);

        P += TS;
        f32* L_diag = L;
        f32* L_panel = L + TS;
        u64 nb = n_bar - i - 1;
        s_trsm_rlt_16x16_th16(L_diag, P, L_panel, nb, TS);

        P += 16 * 16;
        L += TS;
        s_cholesky_rank16_update(L, P, nb, TS);

        L += 16 * 16;
    }

    s_cholesky_blocked_16x16(L, P);
}

void s_cholesky_noinvd_th16(f32* L, f32* P, u64 n) {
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
                s_trsm_rlt_16x16_th16(L_diag, P_diag + TS, L_diag + TS, nb, TS);
                s_cholesky_rank16_update(L_diag + TS, P_diag + TS + TH * TH, nb, TS);
            }

            s_cholesky_solve_edge_panel_th16(L_diag, P + edge_base + (i << 8), L + edge_base + (i << 8), edge_rows, TS);
            s_patch_chol_diag_th16(L_diag, 16);
            s_cholesky_update_edge_trailing_th16(L, P, n, i << 4, (i + 1) << 4, edge0, edge_rows);
        }

        if (n_full == 0 || edge_rows != 8) {
            s_cholesky_edge_diag(L, P, n, TH, edge0, edge_rows);
        } else {
            s_cholesky_edge_compact_th16(L, P, n, edge0, edge_rows);
        }
        s_patch_chol_diag_th16(L + edge_base + 16*edge0, n - edge0);
        return;
    }

    u64 TS = n << 4;
    u64 n_bar = n >> 4;

    for (u64 i = 0; i < n_bar - 1; ++i) {
        s_cholesky_blocked_16x16(L, P);

        P += TS;
        f32* L_diag = L;
        f32* L_panel = L + TS;
        u64 nb = n_bar - i - 1;
        s_trsm_rlt_16x16_th16(L_diag, P, L_panel, nb, TS);
        s_patch_chol_diag_th16(L_diag, 16);

        P += 16 * 16;
        L += TS;
        s_cholesky_rank16_update(L, P, nb, TS);

        L += 16 * 16;
    }

    s_cholesky_blocked_16x16(L, P);
    s_patch_chol_diag_th16(L, 16);
}

void d_cholesky_th8(f64* L, f64* P, u64 n) {
    if (n == 0) return;

    if (n & 7) {
        u64 TH = 8;
        u64 TS = n << 3;
        u64 n_full = n >> 3;
        u64 edge_rows = n & 7;
        u64 edge0 = n_full << 3;
        u64 edge_base = n_full * TS;

        for (u64 i = 0; i < n_full; ++i) {
            u64 diag_offset = i * TS + i * TH * TH;
            f64* L_diag = L + diag_offset;
            f64* P_diag = P + diag_offset;
            d_cholesky_blocked_8x8(L_diag, P_diag);

            u64 nb = n_full - i - 1;
            if (nb) {
                d_trsm_rlt_8x8_th8(L_diag, P_diag + TS, L_diag + TS, nb, TS);
                d_cholesky_rank8_update(L_diag + TS, P_diag + TS + TH * TH, nb, TS);
            }

            d_cholesky_solve_edge_panel_th8(L_diag, P + edge_base + (i << 6), L + edge_base + (i << 6), edge_rows);
            d_cholesky_update_edge_trailing_th8(L, P, n, i << 3, (i + 1) << 3, edge0, edge_rows);
        }

        if (n_full == 0 || edge_rows < 5) {
            d_cholesky_edge_diag(L, P, n, TH, edge0, edge_rows);
        } else {
            d_cholesky_edge_compact_th8(L, P, n, edge0, edge_rows);
        }
        return;
    }

    u64 TS = n << 3;
    u64 n_bar = n >> 3;

    for (u64 i = 0; i < n_bar - 1; ++i) {
        d_cholesky_blocked_8x8(L, P);

        P += TS;
        u64 nb = n_bar - i - 1;
        d_trsm_rlt_8x8_th8(L, P, L + TS, nb, TS);

        P += 8 * 8;
        L += TS;
        d_cholesky_rank8_update(L, P, nb, TS);

        L += 8 * 8;
    }

    d_cholesky_blocked_8x8(L, P);
}

void d_cholesky_noinvd_th8(f64* L, f64* P, u64 n) {
    if (n == 0) return;

    if (n & 7) {
        u64 TH = 8;
        u64 TS = n << 3;
        u64 n_full = n >> 3;
        u64 edge_rows = n & 7;
        u64 edge0 = n_full << 3;
        u64 edge_base = n_full * TS;

        for (u64 i = 0; i < n_full; ++i) {
            u64 diag_offset = i * TS + i * TH * TH;
            f64* L_diag = L + diag_offset;
            f64* P_diag = P + diag_offset;
            d_cholesky_blocked_8x8(L_diag, P_diag);

            u64 nb = n_full - i - 1;
            if (nb) {
                d_trsm_rlt_8x8_th8(L_diag, P_diag + TS, L_diag + TS, nb, TS);
                d_cholesky_rank8_update(L_diag + TS, P_diag + TS + TH * TH, nb, TS);
            }

            d_cholesky_solve_edge_panel_th8(L_diag, P + edge_base + (i << 6), L + edge_base + (i << 6), edge_rows);
            d_patch_chol_diag_th8(L_diag, 8);
            d_cholesky_update_edge_trailing_th8(L, P, n, i << 3, (i + 1) << 3, edge0, edge_rows);
        }

        if (n_full == 0 || edge_rows < 5) {
            d_cholesky_edge_diag(L, P, n, TH, edge0, edge_rows);
        } else {
            d_cholesky_edge_compact_th8(L, P, n, edge0, edge_rows);
        }
        d_patch_chol_diag_th8(L + edge_base + 8*edge0, n - edge0);
        return;
    }

    u64 TS = n << 3;
    u64 n_bar = n >> 3;

    for (u64 i = 0; i < n_bar - 1; ++i) {
        d_cholesky_blocked_8x8(L, P);

        P += TS;
        u64 nb = n_bar - i - 1;
        d_trsm_rlt_8x8_th8(L, P, L + TS, nb, TS);
        d_patch_chol_diag_th8(L, 8);

        P += 8 * 8;
        L += TS;
        d_cholesky_rank8_update(L, P, nb, TS);

        L += 8 * 8;
    }

    d_cholesky_blocked_8x8(L, P);
    d_patch_chol_diag_th8(L, 8);
}
