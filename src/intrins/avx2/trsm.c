#include <immintrin.h>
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
        __m256 diag = _mm256_set1_ps(L_row[col * th]);

        for (u64 row_tile = 0; row_tile < n_tiles; row_tile++) {
            f32* B_tile = B + row_tile * th * m;
            f32* X_tile = X + row_tile * th * m;
            f32* B_col = B_tile + col * th;

            __m256 acc0 = _mm256_loadu_ps(B_col);
            __m256 acc1 = _mm256_loadu_ps(B_col + 8);

            for (u64 kk = col_start; kk < col; kk++) {
                f32* X_col = X_tile + kk * th;
                __m256 l = _mm256_set1_ps(L_row[kk * th]);
                acc0 = _mm256_sub_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(X_col), l));
                acc1 = _mm256_sub_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(X_col + 8), l));
            }

            f32* X_col = X_tile + col * th;
            _mm256_storeu_ps(X_col, _mm256_mul_ps(acc0, diag));
            _mm256_storeu_ps(X_col + 8, _mm256_mul_ps(acc1, diag));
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
        __m256d diag = _mm256_set1_pd(L_row[col * th]);

        for (u64 row_tile = 0; row_tile < n_tiles; row_tile++) {
            f64* B_tile = B + row_tile * th * m;
            f64* X_tile = X + row_tile * th * m;
            f64* B_col = B_tile + col * th;

            __m256d acc0 = _mm256_loadu_pd(B_col);
            __m256d acc1 = _mm256_loadu_pd(B_col + 4);

            for (u64 kk = col_start; kk < col; kk++) {
                f64* X_col = X_tile + kk * th;
                __m256d l = _mm256_set1_pd(L_row[kk * th]);
                acc0 = _mm256_sub_pd(acc0, _mm256_mul_pd(_mm256_loadu_pd(X_col), l));
                acc1 = _mm256_sub_pd(acc1, _mm256_mul_pd(_mm256_loadu_pd(X_col + 4), l));
            }

            f64* X_col = X_tile + col * th;
            _mm256_storeu_pd(X_col, _mm256_mul_pd(acc0, diag));
            _mm256_storeu_pd(X_col + 4, _mm256_mul_pd(acc1, diag));
        }
    }
}
