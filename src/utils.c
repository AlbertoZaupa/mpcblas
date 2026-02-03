#include <defs.h>

f64 CLOCK_RATE = 5.29; // Dell laptop
u64 L1_size = 1 << 15; // Dell laptop
u64 L2_size = 1 << 21; // Dell Laptop
f32 tol = 1e-4;

void linear_tiled_idx_to_row_major(u64 th, u64 ncols, u64 idx, u64* row, u64* col) {
    u64 tile_idx = idx / (ncols * th);
    u64 tile_rem = idx % (ncols * th);
    *col = tile_rem / th;
    *row = (tile_idx * th) + (tile_rem % th);
}

u64 to_tiled_idx(u64 th, u64 ncols, u64 row, u64 col) {
    u64 tile_idx = row / th;
    u64 row_rem = row % th;
    
    return (tile_idx * th * ncols) + (col * th) + row_rem;
}

/*
Routines taking care of conversion between row-major format and 
the tiled format, where a matrix A nxm is stored as a set of contiguous
tiles A = [a1; a2; ... ; ak], with ai being thxm, column-major.
*/

void row_major_to_tiled(f32* src, f32* dst, u64 n, u64 m, u64 th) {
    for (u64 i=0; i<n; ++i) 
        for (u64 j=0; j<m; ++j)
            dst[to_tiled_idx(th, m, i, j)] = src[i*m + j]; 
}

void tiled_to_row_major(f32* src, f32* dst, u64 n, u64 m, u64 th) {
    for (u64 i=0; i<n; ++i)
        for (u64 j=0; j<m; ++j)
            dst[i*m + j] = src[to_tiled_idx(th, m, i, j)];
}

void mask_out_upper_triangular_part(f32* L, u64 n, u64 th) {
    for (u64 i=0; i<n; i++) 
        for (u64 j=i+1; j<n; j++) L[to_tiled_idx(th, n, i, j)] = 0.0f;
}

f32 myabs(f32 a) {return a > 0 ? a : -a;}
i32 equal_within_tol(f32* x, f32* y, u64 size) {
    for (u64 i=0; i<size; i++) {
        if (myabs(x[i] - y[i]) > tol) return i;
    }
    return -1;
}