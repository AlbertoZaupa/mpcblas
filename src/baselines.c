#include <common.h>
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
void fma_mm_nt_baseline(f32* C, f32* A, f32* B, u64 n, u64 m, u64 k, u64 TH) {
    for (u64 i=0; i<n; i+= TH)
        for (u64 j=0; j<m; j+=TH)
            for (u64 l=0; l<k; l++)
                for (u64 iB=0; iB<TH; iB++)
                    for (u64 iA=0; iA<TH; iA++) 
                        C[i*m + j*TH + iB*TH + iA] += A[i*k + l*TH + iA] * B[j*k + l*TH + iB];
}

void add_identity(f32* P, u64 n, u64 TH) {
    for (u64 i=0; i < n; i+=TH) {
        for (u64 j=0; j<TH; j++) P[i*n + i*TH + j*TH + j] += 1.0f;
    }
}

void cholesky_reference(f32* L, f32* P, u64 n, u64 th) {
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j <= i; ++j) {
            f32 sum = 0.0f;
            for (u64 k = 0; k < j; ++k) {
                f32 Lik = L[to_tiled_idx(th, n, i, k)];
                f32 Ljk = L[to_tiled_idx(th, n, j, k)];
                sum += Lik * Ljk;
            }

            if (i == j) {
                f32 val = P[to_tiled_idx(th, n, i, i)] - sum;
                if (val <= 0.0f) {
                   val = 1e-6; 
                }
                L[to_tiled_idx(th, n, i, i)] = 1.0f / sqrt(val);
            } else {
                f32 val = P[to_tiled_idx(th, n, i, j)] - sum;
                L[to_tiled_idx(th, n, i, j)] = val * L[to_tiled_idx(th, n, j, j)];
            }
        }
    }
}

void trsm_right_reference(f32* B, f32* X, f32* L, u64 n, u64 m, u64 th) {
    // Solves X L^T = B via forward substitution (column j from 0 to m-1).
    // L is m x m lower-triangular Cholesky factor (tiled, diag stores 1/L_jj).
    // B, X are n x m (tiled with tile height th, m columns).
    for (u64 j = 0; j < m; j++) {
        for (u64 i = 0; i < n; i++) {
            f32 sum = B[to_tiled_idx(th, m, i, j)];
            for (u64 k = 0; k < j; k++) {
                sum -= X[to_tiled_idx(th, m, i, k)] * L[to_tiled_idx(th, m, j, k)];
            }
            X[to_tiled_idx(th, m, i, j)] = sum * L[to_tiled_idx(th, m, j, j)];
        }
    }
}