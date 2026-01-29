#include <defs.h>
#include <utils.h>
#include <math.h>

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

// C+= A @ B.T
// A, B, C tiled with configurable tile height
void fma_mm_nt_baseline(f32* C, f32* A, f32* B, u32 n, u32 m, u32 k, u32 TH) {
    for (u32 i=0; i<n; i+= TH)
        for (u32 j=0; j<m; j+=TH)
            for (u32 l=0; l<k; l++)
                for (u32 iB=0; iB<TH; iB++)
                    for (u32 iA=0; iA<TH; iA++) 
                        C[i*m + j*TH + iB*TH + iA] += A[i*k + l*TH + iA] * B[j*k + l*TH + iB];
}

void add_identity(f32* P, u32 n, u32 TH) {
    for (u32 i=0; i < n; i+=TH) {
        for (u32 j=0; j<TH; j++) P[i*n + i*TH + j*TH + j] += 1.0f;
    }
}

// Reference Triple Loop Cholesky for Tiled Format with TH = 8
// Computes L such that L * L^T = P.
void cholesky_reference_th8(f32* L, f32* P, u32 n) {
    // Initialize L to 0
    for (u32 i = 0; i < n * n; ++i) L[i] = 0.0f;

    for (u32 i = 0; i < n; ++i) {
        for (u32 j = 0; j <= i; ++j) {
            f32 sum = 0.0f;
            for (u32 k = 0; k < j; ++k) {
                f32 Lik = L[idx_tiled8(n, i, k)];
                f32 Ljk = L[idx_tiled8(n, j, k)];
                sum += Lik * Ljk;
            }

            if (i == j) {
                f32 val = P[idx_tiled8(n, i, i)] - sum;
                if (val <= 0.0f) {
                    // Force positive to avoid NaN in case of numerical noise on random PD
                   val = 1e-6; 
                }
                // Implementation stores 1/sqrt(val) on diagonal
                L[idx_tiled8(n, i, i)] = 1.0f / sqrt(val);
            } else {
                f32 val = P[idx_tiled8(n, i, j)] - sum;
                // L[j,j] is already inverted: L[i,j] = val * L[j,j]
                L[idx_tiled8(n, i, j)] = val * L[idx_tiled8(n, j, j)];
            }
        }
    }
}