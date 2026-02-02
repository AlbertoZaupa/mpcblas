#ifndef COMMON_H
#define COMMON_H

#include <stdlib.h>
#include <defs.h>

#ifdef __cplusplus
extern "C" {
#endif

#include <target.h>
#include <fma_mv.h>
#include <fma_mm.h>
#include <cholesky.h>

void mask_out_upper_triangular_part(f32* L, u32 n, u32 th);
u32 to_tiled_idx(u32 th, u32 ncols, u32 row, u32 col);
void linear_tiled_idx_to_row_major(u32 th, u32 ncols, u32 idx, u32* row, u32* col);
void row_major_to_tiled(f32* src, f32* dst, u32 n, u32 m, u32 th);
void tiled_to_row_major(f32* src, f32* dst, u32 n, u32 m, u32 th);

#ifdef __cplusplus
}
#endif

#endif