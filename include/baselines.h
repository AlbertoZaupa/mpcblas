#ifndef BASELINES_H
#define BASELINES_H

#include <defs.h>

void fma_mm_nt_baseline(f32* dst, f32* C, f32* A, f32* B, u64 n, u64 m, u64 k, u64 TH);
void syrk_nt_baseline(f32* dst, f32* B, f32* A, u64 n, u64 k, u64 TH);
void cholesky_reference(f32* L, f32* P, u64 n, u64 th);
void fma_mv_t_baseline(f32* dst, f32* y, f32* A, f32* x, u64 rows, u64 cols, u64 tile_height);
void fma_mv_n_baseline(f32* dst, f32* y, f32* A, f32* x, u64 rows, u64 cols, u64 tile_height);
void spdinv_UUt_reference(f32* dst, f32* U, u64 n, u64 th);
void spdinv_reference(f32* dst, f32* P, f32* tmp, u64 n, u64 th);
void trsm_right_lower_t_reference(f32* B, f32* X, f32* L, u64 n, u64 m, u64 th);
void trsv_lower_t_baseline(f32* y, f32* x, f32* L, u64 n, u64 th);
void transpose_reference(f32* dst, f32* src, u64 nrows, u64 ncols, u64 th);

#endif