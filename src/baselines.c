#include <defs.h>

// y += A * x
// A: rows x cols. Tiled (tile_height).
// y: rows. x: cols.
void fma_mv_n_baseline(f32* y, f32* A, f32* x, u64 rows, u64 cols, u64 tile_height) {
    // Iterate over vertical tiles
    for (u64 r = 0; r < rows; r += tile_height) {
        u64 tile_offset = r * cols; // (r / TH) * (TH * cols)
        
        for (u64 c = 0; c < cols; c++) {
            for (u64 tr = 0; tr < tile_height; tr++) {
                u64 i = r + tr;
                // check bounds if rows not multiple of tile_height (implied multiple however)
                if (i < rows) {
                    y[i] += A[tile_offset + c * tile_height + tr] * x[c];
                }
            }
        }
    }
}

// y += A^T * x
// A: rows x cols. Tiled (tile_height).
// y: cols. x: rows.
void fma_mv_t_baseline(f32* y, f32* A, f32* x, u64 rows, u64 cols, u64 tile_height) {
    // Iterate over vertical tiles
    for (u64 r = 0; r < rows; r += tile_height) {
        u64 tile_offset = r * cols;
        
        for (u64 c = 0; c < cols; c++) {
            for (u64 tr = 0; tr < tile_height; tr++) {
                u64 i = r + tr;
                if (i < rows) {
                    y[c] += A[tile_offset + c * tile_height + tr] * x[i];
                }
            }
        }
    }
}

void fma_mm_nt_baseline(f32* C, f32* A, f32* B, u32 n, u32 m, u32 k) {
    for (u32 i=0; i<n; i+= 8)
        for (u32 j=0; j<m; j+=8)
            for (u32 l=0; l<k; l++)
                for (u32 iB=0; iB<8; iB++)
                    for (u32 iA=0; iA<8; iA++) 
                        C[i*m + j*8 + iB*8 + iA] += A[i*k + l*8 + iA] * B[j*k + l*8 + iB];
}