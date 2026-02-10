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
#include <identity.h>
#include <trsm.h>
#include <zero.h>
#include <pinv.h>

void mask_out_upper_triangular_part(f32* L, u64 n, u64 th);
u64 to_tiled_idx(u64 th, u64 ncols, u64 row, u64 col);
void linear_tiled_idx_to_row_major(u64 th, u64 ncols, u64 idx, u64* row, u64* col);
void row_major_to_tiled(f32* src, f32* dst, u64 n, u64 m, u64 th);
void tiled_to_row_major(f32* src, f32* dst, u64 n, u64 m, u64 th);

#ifdef __cplusplus
}
#endif

#endif