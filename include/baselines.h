#ifndef BASELINES_H
#define BASELINES_H

#include <defs.h>

void s_fma_mm_nt_baseline(f32* dst, f32* C, f32* A, f32* B, u64 n, u64 m, u64 k, u64 TH);
void d_fma_mm_nt_baseline(f64* dst, f64* C, f64* A, f64* B, u64 n, u64 m, u64 k, u64 TH);
void s_syrk_nt_baseline(f32* dst, f32* B, f32* A, u64 n, u64 k, u64 TH);
void s_cholesky_reference(f32* L, f32* P, u64 n, u64 th);
void d_cholesky_reference(f64* L, f64* P, u64 n, u64 th);
void s_fma_mv_t_baseline(f32* dst, f32* y, f32* A, f32* x, u64 rows, u64 cols, u64 tile_height);
void s_fma_mv_n_baseline(f32* dst, f32* y, f32* A, f32* x, u64 rows, u64 cols, u64 tile_height);
void d_fma_mv_t_baseline(f64* dst, f64* y, f64* A, f64* x, u64 rows, u64 cols, u64 tile_height);
void d_fma_mv_n_baseline(f64* dst, f64* y, f64* A, f64* x, u64 rows, u64 cols, u64 tile_height);
void s_spdinv_UUt_reference(f32* dst, f32* U, u64 n, u64 th);
void s_spdinv_reference(f32* dst, f32* P, f32* tmp, u64 n, u64 th);
void d_spdinv_UUt_reference(f64* dst, f64* U, u64 n, u64 th);
void d_spdinv_reference(f64* dst, f64* P, f64* tmp, u64 n, u64 th);
void s_trsm_right_lower_t_reference(f32* B, f32* X, f32* L, u64 n, u64 m, u64 th);
void d_trsm_right_lower_t_reference(f64* B, f64* X, f64* L, u64 n, u64 m, u64 th);
void s_trsv_lower_t_baseline(f32* y, f32* x, f32* L, u64 n, u64 th);
void s_transpose_reference(f32* dst, f32* src, u64 nrows, u64 ncols, u64 th);

#endif
