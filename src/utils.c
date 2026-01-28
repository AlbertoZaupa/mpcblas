#include <utils.h>
#include <defs.h>

f64 CLOCK_RATE = 5.29; // Dell laptop
u64 L1_size = 1 << 15; // Dell laptop
u64 L2_size = 1 << 21; // Dell Laptop
f32 tol = 1e-4;

/*
Routines taking care of conversion between row-major format and 
the tiled format, where a matrix A nxm is stored as a set of contiguous
tiles A = [a1; a2; ... ; ak], with ai being 8xm, column-major.
*/

void row_major_to_tiled8(f32* src, f32* dst, u32 n, u32 m) {
    for (u32 i=0; i<n; ++i) 
        for (u32 j=0; j<m; ++j)
            dst[idx_tiled8(m, i, j)] = src[i*m + j]; 
}

void tiled8_to_row_major(f32* src, f32* dst, u32 n, u32 m) {
    for (u32 i=0; i<n; ++i)
        for (u32 j=0; j<m; ++j)
            dst[i*m + j] = src[idx_tiled8(m, i, j)];
}

f32 myabs(f32 a) {return a > 0 ? a : -a;}
i32 equal_within_tol(f32* x, f32* y, u64 size) {
    for (u64 i=0; i<size; i++) {
        if (myabs(x[i] - y[i]) > tol) return i;
    }
    return -1;
}

void linear_tiled8_idx_to_row_major(u32 ncols, u32 idx, u32* row, u32* col) {
    u32 tile_idx = idx / (ncols << 3); // = idx / (8*ncols)
    u32 tile_rem = idx % (ncols << 3); 
    *col = tile_rem >> 3; // = tile_rem / 8
    *row = (tile_idx << 3) + (tile_rem & 7); // tile_idx * 8 + tile_rem % 8
}

