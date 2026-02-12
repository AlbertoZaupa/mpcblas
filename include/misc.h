#ifndef MISC_H
#define MISC_H

#include <defs.h>

#ifdef __cplusplus
extern "C" {
#endif

void materialize_identity_th8(f32* dst, u64 n);
void materialize_identity_th16(f32* dst, u64 n);
void zero_64(f32* dst, u64 n);
void mask_out_upper_triangular_part(f32* L, u64 n, u64 th);
u64 to_tiled_idx(u64 th, u64 ncols, u64 row, u64 col);
void linear_tiled_idx_to_row_major(u64 th, u64 ncols, u64 idx, u64* row, u64* col);
void row_major_to_tiled(f32* src, f32* dst, u64 n, u64 m, u64 th);
void tiled_to_row_major(f32* src, f32* dst, u64 n, u64 m, u64 th);
void add_32(f32* x, f32* y, u64 n);
void axpy_32(f32* x, f32* y, f32 a, f32 b, u64 n);
void transpose_th16(f32* dst, f32* src, u64 nrows, u64 ncols);
void memcpy_32(f32* dst, f32* src, u64 n);
void memcpy_64(f32* dst, f32* src, u64 n);
void scalar_multiply_64(f32* dst, f32 a, u64 n);

#ifdef __cplusplus
}
#endif

#endif