#ifndef UTILS_H
#define UTILS_H

#include <defs.h>

extern f32 tol;

#ifdef __cplusplus
extern "C" {
#endif

// Helper macro for tiled access
// idx_tiled8 = (i // 8) * 8 * ncols  + 8 * j + rem(i / 8)
#define idx_tiled8(ncols, row, col) (((row >> 3) << 3) * ncols + (col << 3) + (row & 0x7))
f32 myabs(f32 a);
i32 equal_within_tol(f32* x, f32* y, u64 size);
void linear_tiled8_idx_to_row_major(u32 ncols, u32 idx, u32* row, u32* col);

#ifdef __cplusplus
}
#endif

#endif