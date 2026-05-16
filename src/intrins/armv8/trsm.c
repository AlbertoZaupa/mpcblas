#include <arm_neon.h>
#include <defs.h>

void s_trsm_rlt_th16_solve_tail_edge(
    f32* B, f32* X, f32* L, u64 n, u64 m,
    u64 col_start, u64 width
) {
    const u64 th = 16;
    u64 n_tiles = (n + 15) >> 4;

    for (u64 jj = 0; jj < width; jj++) {
        u64 col = col_start + jj;
        f32* L_row = L + (col >> 4) * th * m + (col & 15);
        float32x4_t diag = vdupq_n_f32(L_row[col * th]);

        for (u64 row_tile = 0; row_tile < n_tiles; row_tile++) {
            f32* B_tile = B + row_tile * th * m;
            f32* X_tile = X + row_tile * th * m;
            f32* B_col = B_tile + col * th;

            float32x4_t acc0 = vld1q_f32(B_col);
            float32x4_t acc1 = vld1q_f32(B_col + 4);
            float32x4_t acc2 = vld1q_f32(B_col + 8);
            float32x4_t acc3 = vld1q_f32(B_col + 12);

            for (u64 kk = col_start; kk < col; kk++) {
                f32* X_col = X_tile + kk * th;
                float32x4_t l = vdupq_n_f32(L_row[kk * th]);
                acc0 = vfmsq_f32(acc0, vld1q_f32(X_col), l);
                acc1 = vfmsq_f32(acc1, vld1q_f32(X_col + 4), l);
                acc2 = vfmsq_f32(acc2, vld1q_f32(X_col + 8), l);
                acc3 = vfmsq_f32(acc3, vld1q_f32(X_col + 12), l);
            }

            f32* X_col = X_tile + col * th;
            vst1q_f32(X_col, vmulq_f32(acc0, diag));
            vst1q_f32(X_col + 4, vmulq_f32(acc1, diag));
            vst1q_f32(X_col + 8, vmulq_f32(acc2, diag));
            vst1q_f32(X_col + 12, vmulq_f32(acc3, diag));
        }
    }
}

void d_trsm_rlt_th8_solve_tail_edge(
    f64* B, f64* X, f64* L, u64 n, u64 m,
    u64 col_start, u64 width
) {
    const u64 th = 8;
    u64 n_tiles = (n + 7) >> 3;

    for (u64 jj = 0; jj < width; jj++) {
        u64 col = col_start + jj;
        f64* L_row = L + (col >> 3) * th * m + (col & 7);
        float64x2_t diag = vdupq_n_f64(L_row[col * th]);

        for (u64 row_tile = 0; row_tile < n_tiles; row_tile++) {
            f64* B_tile = B + row_tile * th * m;
            f64* X_tile = X + row_tile * th * m;
            f64* B_col = B_tile + col * th;

            float64x2_t acc0 = vld1q_f64(B_col);
            float64x2_t acc1 = vld1q_f64(B_col + 2);
            float64x2_t acc2 = vld1q_f64(B_col + 4);
            float64x2_t acc3 = vld1q_f64(B_col + 6);

            for (u64 kk = col_start; kk < col; kk++) {
                f64* X_col = X_tile + kk * th;
                float64x2_t l = vdupq_n_f64(L_row[kk * th]);
                acc0 = vfmsq_f64(acc0, vld1q_f64(X_col), l);
                acc1 = vfmsq_f64(acc1, vld1q_f64(X_col + 2), l);
                acc2 = vfmsq_f64(acc2, vld1q_f64(X_col + 4), l);
                acc3 = vfmsq_f64(acc3, vld1q_f64(X_col + 6), l);
            }

            f64* X_col = X_tile + col * th;
            vst1q_f64(X_col, vmulq_f64(acc0, diag));
            vst1q_f64(X_col + 2, vmulq_f64(acc1, diag));
            vst1q_f64(X_col + 4, vmulq_f64(acc2, diag));
            vst1q_f64(X_col + 6, vmulq_f64(acc3, diag));
        }
    }
}
