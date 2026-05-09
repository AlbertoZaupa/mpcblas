#ifndef MISC_H
#define MISC_H

#include <defs.h>

#ifdef __cplusplus
extern "C" {
#endif

void s_materialize_identity_th8(f32* dst, u64 n);
void s_materialize_identity_th16(f32* dst, u64 n);
void d_materialize_identity_th8(f64* dst, u64 n);
void s_zero(f32* dst, u64 n);
void d_zero(f64* dst, u64 n);
void mask_out_upper_triangular_part(f32* L, u64 n, u64 th);
u32 get_mat_numel(u32 rows, u32 cols, u32 TH);
u64 to_tiled_idx(u64 th, u64 ncols, u64 row, u64 col);
void linear_tiled_idx_to_row_major(u64 th, u64 ncols, u64 idx, u64* row, u64* col);
void row_major_to_tiled(f32* src, f32* dst, u64 n, u64 m, u64 th);
void tiled_to_row_major(f32* src, f32* dst, u64 n, u64 m, u64 th);
void s_add(f32* x, f32* y, u64 n);
void d_add(f64* x, f64* y, u64 n);
void s_axpy(f32* x, f32* y, f32 a, f32 b, u64 n);
void d_axpy(f64* x, f64* y, f64 a, f64 b, u64 n);
void s_transpose_th16(f32* dst, f32* src, u64 nrows, u64 ncols);
void d_transpose_th8(f64* dst, f64* src, u64 nrows, u64 ncols);
void s_patch_chol_diag_th16(f32* dst, u64 n);
void d_patch_chol_diag_th8(f64* dst, u64 n);
void s_memcpy(f32* dst, f32* src, u64 n);
void d_memcpy(f64* dst, f64* src, u64 n);
void s_scalar_multiply(f32* dst, f32 a, u64 n);
void d_scalar_multiply(f64* dst, f64 a, u64 n);

#ifdef __cplusplus
}
#endif

#endif
