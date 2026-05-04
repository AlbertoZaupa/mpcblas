#include <misc.h>
#include <math.h>

// dst = y + A * x
// A: rows x cols. Tiled (tile_height).
// y,dst: rows. x: cols.
void s_fma_mv_n_baseline(f32* dst, f32* y, f32* A, f32* x, u64 rows, u64 cols, u64 tile_height) {
    for (u64 i = 0; i < rows; i++) dst[i] = y[i];
    // Iterate over vertical tiles
    for (u64 r = 0; r < rows; r += tile_height) {
        u64 tile_offset = r * cols;

        for (u64 c = 0; c < cols; c++) {
            for (u64 tr = 0; tr < tile_height; tr++) {
                u64 i = r + tr;
                if (i < rows) {
                    dst[i] += A[tile_offset + c * tile_height + tr] * x[c];
                }
            }
        }
    }
}

// dst = y + A^T * x
// A: rows x cols. Tiled (tile_height).
// y,dst: cols. x: rows.
void s_fma_mv_t_baseline(f32* dst, f32* y, f32* A, f32* x, u64 rows, u64 cols, u64 tile_height) {
    for (u64 i = 0; i < cols; i++) dst[i] = y[i];
    // Iterate over vertical tiles
    for (u64 r = 0; r < rows; r += tile_height) {
        u64 tile_offset = r * cols;

        for (u64 c = 0; c < cols; c++) {
            for (u64 tr = 0; tr < tile_height; tr++) {
                u64 i = r + tr;
                if (i < rows) {
                    dst[c] += A[tile_offset + c * tile_height + tr] * x[i];
                }
            }
        }
    }
}

// dst = y + A * x
// A: rows x cols. Tiled (tile_height).
// y,dst: rows. x: cols.
void d_fma_mv_n_baseline(f64* dst, f64* y, f64* A, f64* x, u64 rows, u64 cols, u64 tile_height) {
    for (u64 i = 0; i < rows; i++) dst[i] = y[i];
    for (u64 r = 0; r < rows; r += tile_height) {
        u64 tile_offset = r * cols;

        for (u64 c = 0; c < cols; c++) {
            for (u64 tr = 0; tr < tile_height; tr++) {
                u64 i = r + tr;
                if (i < rows) {
                    dst[i] += A[tile_offset + c * tile_height + tr] * x[c];
                }
            }
        }
    }
}

// dst = y + A^T * x
// A: rows x cols. Tiled (tile_height).
// y,dst: cols. x: rows.
void d_fma_mv_t_baseline(f64* dst, f64* y, f64* A, f64* x, u64 rows, u64 cols, u64 tile_height) {
    for (u64 i = 0; i < cols; i++) dst[i] = y[i];
    for (u64 r = 0; r < rows; r += tile_height) {
        u64 tile_offset = r * cols;

        for (u64 c = 0; c < cols; c++) {
            for (u64 tr = 0; tr < tile_height; tr++) {
                u64 i = r + tr;
                if (i < rows) {
                    dst[c] += A[tile_offset + c * tile_height + tr] * x[i];
                }
            }
        }
    }
}

static u64 tiled_numel(u64 rows, u64 cols, u64 TH) {
    return ((rows + TH - 1) / TH) * TH * cols;
}

// dst = C + A @ B.T
// A, B, C tiled with configurable tile height
void s_fma_mm_nt_baseline(f32* dst, f32* C, f32* A, f32* B, u64 n, u64 m, u64 k, u64 TH) {
    u64 C_elems = tiled_numel(n, m, TH);
    for (u64 i = 0; i < C_elems; i++) dst[i] = C[i];
    for (u64 i = 0; i < n; i++) {
        for (u64 j = 0; j < m; j++) {
            u64 dst_idx = to_tiled_idx(TH, m, i, j);
            f32 acc = C[dst_idx];
            for (u64 l = 0; l < k; l++) {
                acc += A[to_tiled_idx(TH, k, i, l)] * B[to_tiled_idx(TH, k, j, l)];
            }
            dst[dst_idx] = acc;
        }
    }
}

void d_fma_mm_nt_baseline(f64* dst, f64* C, f64* A, f64* B, u64 n, u64 m, u64 k, u64 TH) {
    u64 C_elems = tiled_numel(n, m, TH);
    for (u64 i = 0; i < C_elems; i++) dst[i] = C[i];
    for (u64 i = 0; i < n; i++) {
        for (u64 j = 0; j < m; j++) {
            u64 dst_idx = to_tiled_idx(TH, m, i, j);
            f64 acc = C[dst_idx];
            for (u64 l = 0; l < k; l++) {
                acc += A[to_tiled_idx(TH, k, i, l)] * B[to_tiled_idx(TH, k, j, l)];
            }
            dst[dst_idx] = acc;
        }
    }
}

void s_fma_mm_nt_edge_th16_c(f32* dst, f32* C, f32* A, f32* B, u64 n, u64 m, u64 k) {
    s_fma_mm_nt_baseline(dst, C, A, B, n, m, k, 16);
}

void s_fma_mm_nt_edge_th8_c(f32* dst, f32* C, f32* A, f32* B, u64 n, u64 m, u64 k) {
    s_fma_mm_nt_baseline(dst, C, A, B, n, m, k, 8);
}

void d_fma_mm_nt_edge_th8_c(f64* dst, f64* C, f64* A, f64* B, u64 n, u64 m, u64 k) {
    d_fma_mm_nt_baseline(dst, C, A, B, n, m, k, 8);
}

// dst = B - A @ A'
// A is n x k, B and dst are n x n, all in tiled format with tile height TH.
void s_syrk_nt_baseline(f32* dst, f32* B, f32* A, u64 n, u64 k, u64 TH) {
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j <= i; ++j) {
            f32 acc = B[to_tiled_idx(TH, n, i, j)];
            for (u64 l = 0; l < k; ++l) {
                acc -= A[to_tiled_idx(TH, k, i, l)] * A[to_tiled_idx(TH, k, j, l)];
            }
            dst[to_tiled_idx(TH, n, i, j)] = acc;
            if (i != j) dst[to_tiled_idx(TH, n, j, i)] = acc;
        }
    }
}

void s_cholesky_reference(f32* L, f32* P, u64 n, u64 th) {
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

void d_cholesky_reference(f64* L, f64* P, u64 n, u64 th) {
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j <= i; ++j) {
            f64 sum = 0.0;
            for (u64 k = 0; k < j; ++k) {
                f64 Lik = L[to_tiled_idx(th, n, i, k)];
                f64 Ljk = L[to_tiled_idx(th, n, j, k)];
                sum += Lik * Ljk;
            }

            if (i == j) {
                f64 val = P[to_tiled_idx(th, n, i, i)] - sum;
                if (val <= 0.0) val = 1e-12;
                L[to_tiled_idx(th, n, i, i)] = 1.0 / sqrt(val);
            } else {
                f64 val = P[to_tiled_idx(th, n, i, j)] - sum;
                L[to_tiled_idx(th, n, i, j)] = val * L[to_tiled_idx(th, n, j, j)];
            }
        }
    }
}

void s_trsm_right_lower_t_reference(f32* B, f32* X, f32* L, u64 n, u64 m, u64 th) {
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

void d_trsm_right_lower_t_reference(f64* B, f64* X, f64* L, u64 n, u64 m, u64 th) {
    for (u64 j = 0; j < m; j++) {
        for (u64 i = 0; i < n; i++) {
            f64 sum = B[to_tiled_idx(th, m, i, j)];
            for (u64 k = 0; k < j; k++) {
                sum -= X[to_tiled_idx(th, m, i, k)] * L[to_tiled_idx(th, m, j, k)];
            }
            X[to_tiled_idx(th, m, i, j)] = sum * L[to_tiled_idx(th, m, j, j)];
        }
    }
}

// Solves L^T x = y, where L is lower triangular and stored in tiled format
// with tile height th. For transpose handling we interpret memory as an
// horizontal stacking of vertical tiles of L^T, each tile being n x th in
// row-major order.
//
// Diagonal elements are assumed to store their inverse.
//
// This routine updates y in place during the blocked back-substitution.
void s_trsv_lower_t_baseline(f32* y, f32* x, f32* L, u64 n, u64 th) {
    if (n == 0 || th == 0) return;

    u64 ntiles = n / th;

    for (u64 b = ntiles; b-- > 0;) {
        u64 start = b * th;

        // One vertical tile-strip of L^T: dimensions n x th, row-major.
        f32* strip = L + b * (n * th);
        f32* x_local = x + start;

        // Solve the diagonal th x th block (upper-triangular in L^T view).
        for (i64 kk = (i64)th - 1; kk >= 0; --kk) {
            u64 k = (u64)kk;
            f32 acc = y[start + k];
            f32* row_k = strip + (start + k) * th;

            for (u64 j = k + 1; j < th; ++j) {
                acc -= row_k[j] * x_local[j];
            }

            x_local[k] = acc * row_k[k];
        }

        // Update previous rows: y_top -= U_top * x_local
        for (u64 r = 0; r < start; ++r) {
            f32* row_r = strip + r * th;
            f32 acc = y[r];
            for (u64 j = 0; j < th; ++j) {
                acc -= row_r[j] * x_local[j];
            }
            y[r] = acc;
        }
    }
}

// dst = U * U' where U is upper triangular (stored in TH-tiled format).
// C[i,j] = sum_k U[i,k] * U[j,k]
// U upper triangular: U[i,k] != 0 only when k >= i, U[j,k] != 0 only when k >= j.
void s_spdinv_UUt_reference(f32* dst, f32* U, u64 n, u64 th) {
    for (u64 i = 0; i < n; i++) {
        for (u64 j = 0; j < n; j++) {
            f32 sum = 0.0f;
            u64 kmin = (i > j) ? i : j;  // k >= max(i, j)
            for (u64 k = kmin; k < n; k++) {
                sum += U[to_tiled_idx(th, n, i, k)] * U[to_tiled_idx(th, n, j, k)];
            }
            dst[to_tiled_idx(th, n, i, j)] = sum;
        }
    }
}

void d_spdinv_UUt_reference(f64* dst, f64* U, u64 n, u64 th) {
    for (u64 i = 0; i < n; i++) {
        for (u64 j = 0; j < n; j++) {
            f64 sum = 0.0;
            u64 kmin = (i > j) ? i : j;
            for (u64 k = kmin; k < n; k++) {
                sum += U[to_tiled_idx(th, n, i, k)] * U[to_tiled_idx(th, n, j, k)];
            }
            dst[to_tiled_idx(th, n, i, j)] = sum;
        }
    }
}

// Reference implementation of the full spdinv routine.
// Computes dst = P^{-1} where P is symmetric positive definite.
// Uses scratch buffer (tmp) which must be n*n floats, 64-byte aligned.
// P is destroyed during the computation.
void s_spdinv_reference(f32* dst, f32* P, f32* tmp, u64 n, u64 th) {
    u64 nn = n * n;

    // Step 1: Cholesky factorization P = L L'
    // L goes into dst (zeroed first).
    for (u64 i=0; i<nn; ++i) dst[i] = 0.0f;
    s_cholesky_reference(dst, P, n, th);

    // Step 2: Solve X L' = I  =>  X = L^{-1}
    // Materialize identity into tmp, then solve into tmp.
    // We build identity manually in tiled format.
    for (u64 i=0; i<nn; ++i) tmp[i] = 0.0f;
    for (u64 i = 0; i < n; i++) {
        tmp[to_tiled_idx(th, n, i, i)] = 1.0f;
    }
    // tmp = I, dst = L. Solve X L' = I => X into P (reuse as scratch)
    s_trsm_right_lower_t_reference(tmp, P, dst, n, n, th);
    // Now P = L^{-1} = X (an upper triangular matrix)

    // Step 3: dst = X * X' = P^{-1}
    s_spdinv_UUt_reference(dst, P, n, th);
}

void d_spdinv_reference(f64* dst, f64* P, f64* tmp, u64 n, u64 th) {
    u64 nn = n * n;

    for (u64 i = 0; i < nn; ++i) dst[i] = 0.0;
    d_cholesky_reference(dst, P, n, th);

    for (u64 i = 0; i < nn; ++i) tmp[i] = 0.0;
    for (u64 i = 0; i < n; i++) {
        tmp[to_tiled_idx(th, n, i, i)] = 1.0;
    }

    d_trsm_right_lower_t_reference(tmp, P, dst, n, n, th);
    d_spdinv_UUt_reference(dst, P, n, th);
}

void s_transpose_reference(f32* dst, f32* src, u64 nrows, u64 ncols, u64 th) {
    for (u64 i = 0; i < nrows; i++)
        for (u64 j = 0; j < ncols; j++)
            dst[to_tiled_idx(th, nrows, j, i)] = src[to_tiled_idx(th, ncols, i, j)];
}
