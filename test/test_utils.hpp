#ifndef TEST_UTILS_HPP
#define TEST_UTILS_HPP

#include <defs.h>
#include <cmath>
#include <type_traits>
#include <misc.h>

#define TOL 1e-3
#define STATIC_ASSERT_IS_REAL(T) (static_assert(std::is_same(T, f32) || std::is_same(T, f64), "template type parameter must be either f32 or f64"))

template<typename real_t>
real_t myabs(real_t a) {
    return a > 0 ? a : -a;
}

template <typename real_t>
real_t myrandom(u32 scale, real_t u) {
    real_t r = (real_t) rand() / scale;
    return r > u ? u : r;
}

template<typename real_t>
void equal_within_tol(real_t* x, real_t* y, u32 n, u32 m, u32 TH, i32 &row, i32 &col) {
    for (u32 i=0; i<n; ++i)
        for (u32 j=0; j<m; ++j)
            if (myabs<real_t>(x[to_tiled_idx(TH, m, i, j)] - y[to_tiled_idx(TH, m, i, j)]) > TOL) {
                row = i;
                col = j;
                return;
            }
    row = -1;
    col = -1;
}

template<typename real_t>
void check_equal_within_tol(real_t* A, real_t* ref, u32 n, u32 m, u32 TH, const char* name) {
    i32 mismatch_row;
    i32 mismatch_col;
    equal_within_tol<real_t>(A, ref, n, m, TH, mismatch_row, mismatch_col);
    if (mismatch_row >= 0 && mismatch_col >= 0) {
        std::cerr << "\nCorrectness check failed for " << name << "\n";
        std::cerr << "First mismatch at row = " << mismatch_row << ", col = " << mismatch_col << "\n";
        u32 mismatch_idx = to_tiled_idx(TH, m, mismatch_row, mismatch_col);
        std::cerr << "got " << A[mismatch_idx] << " expected " << ref[mismatch_idx] << "\n";
        exit(1);
    }
}

bool not_in(const std::string& str, const std::string *array, u32 length) {
    for (u32 i=0; i<length; ++i) 
        if (array[i] == str) return false;
    return true;
}

void check_valid_id(u32 n_kernels, u32 id, const char* kernel_name) {
    if (id >= n_kernels) {
        std::cout << "Unknown " << kernel_name << " id: " << id << "\n";
        exit(1);
    }
}

template<typename real_t>
void mask_out_upper_triangular_part(real_t* L, u64 n, u64 th) {
    for (u64 i=0; i<n; i++) 
        for (u64 j=i+1; j<n; j++) L[to_tiled_idx(th, n, i, j)] = 0.0f;
}

// dst = y + A * x
// A: rows x cols. Tiled (tile_height).
// y,dst: rows. x: cols.
template<typename real_t>
void fma_mv_n_ref(real_t* dst, real_t* y, real_t* A, real_t* x, u64 rows, u64 cols, u64 tile_height) {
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
template<typename real_t>
void fma_mv_t_ref(real_t* dst, real_t* y, real_t* A, real_t* x, u64 rows, u64 cols, u64 tile_height) {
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

// dst = y - A * x
// A: rows x cols. Tiled (tile_height).
// y,dst: rows. x: cols.
template<typename real_t>
void fms_mv_n_ref(real_t* dst, real_t* y, real_t* A, real_t* x, u64 rows, u64 cols, u64 tile_height) {
    for (u64 i = 0; i < rows; i++) dst[i] = y[i];
    // Iterate over vertical tiles
    for (u64 r = 0; r < rows; r += tile_height) {
        u64 tile_offset = r * cols;

        for (u64 c = 0; c < cols; c++) {
            for (u64 tr = 0; tr < tile_height; tr++) {
                u64 i = r + tr;
                if (i < rows) {
                    dst[i] -= A[tile_offset + c * tile_height + tr] * x[c];
                }
            }
        }
    }
}

// dst = y - A^T * x
// A: rows x cols. Tiled (tile_height).
// y,dst: cols. x: rows.
template<typename real_t>
void fms_mv_t_ref(real_t* dst, real_t* y, real_t* A, real_t* x, u64 rows, u64 cols, u64 tile_height) {
    for (u64 i = 0; i < cols; i++) dst[i] = y[i];
    // Iterate over vertical tiles
    for (u64 r = 0; r < rows; r += tile_height) {
        u64 tile_offset = r * cols;

        for (u64 c = 0; c < cols; c++) {
            for (u64 tr = 0; tr < tile_height; tr++) {
                u64 i = r + tr;
                if (i < rows) {
                    dst[c] -= A[tile_offset + c * tile_height + tr] * x[i];
                }
            }
        }
    }
}

// dst = C + A @ B.T
// A, B, C tiled with configurable tile height
template <typename real_t>
void fma_mm_nt_ref(real_t* dst, real_t* C, real_t* A, real_t* B, u64 n, u64 m, u64 k, u64 TH) {
    u32 C_elems = get_mat_numel(n, m, TH);
    for (u64 i = 0; i < C_elems; i++) dst[i] = C[i];
    for (u64 i = 0; i < n; i++) {
        for (u64 j = 0; j < m; j++) {
            u64 dst_idx = to_tiled_idx(TH, m, i, j);
            real_t acc = C[dst_idx];
            for (u64 l = 0; l < k; l++) {
                acc += A[to_tiled_idx(TH, k, i, l)] * B[to_tiled_idx(TH, k, j, l)];
            }
            dst[dst_idx] = acc;
        }
    }
}

// dst = B + A @ A'
// A is n x k, B and dst are n x n, all in tiled format with tile height TH.
template<typename real_t>
void syrk_nt_ref(real_t* dst, real_t* B, real_t* A, u64 n, u64 k, u64 TH) {
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j <= i; ++j) {
            real_t acc = B[to_tiled_idx(TH, n, i, j)];
            for (u64 l = 0; l < k; ++l) {
                acc += A[to_tiled_idx(TH, k, i, l)] * A[to_tiled_idx(TH, k, j, l)];
            }
            dst[to_tiled_idx(TH, n, i, j)] = acc;
            if (i != j) dst[to_tiled_idx(TH, n, j, i)] = acc;
        }
    }
}
// dst = B - A @ A'
template<typename real_t>
void synrk_nt_ref(real_t* dst, real_t* B, real_t* A, u64 n, u64 k, u64 TH) {
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j <= i; ++j) {
            real_t acc = B[to_tiled_idx(TH, n, i, j)];
            for (u64 l = 0; l < k; ++l) {
                acc -= A[to_tiled_idx(TH, k, i, l)] * A[to_tiled_idx(TH, k, j, l)];
            }
            dst[to_tiled_idx(TH, n, i, j)] = acc;
            if (i != j) dst[to_tiled_idx(TH, n, j, i)] = acc;
        }
    }
}

template <typename real_t, bool noinvd=false>
void cholesky_ref(real_t* L, real_t* P, u64 n, u64 th) {
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j <= i; ++j) {
            real_t sum = 0.0f;
            for (u64 k = 0; k < j; ++k) {
                real_t Lik = L[to_tiled_idx(th, n, i, k)];
                real_t Ljk = L[to_tiled_idx(th, n, j, k)];
                sum += Lik * Ljk;
            }

            if (i == j) {
                real_t val = P[to_tiled_idx(th, n, i, i)] - sum;
                if (val <= 0.0f) {
                   val = 1e-6; 
                }
                if constexpr (noinvd) L[to_tiled_idx(th, n, i, i)] = sqrt(val);
                else L[to_tiled_idx(th, n, i, i)] = 1.0 / sqrt(val);
            } else {
                real_t val = P[to_tiled_idx(th, n, i, j)] - sum;
                if constexpr (noinvd) L[to_tiled_idx(th, n, i, j)] = val / L[to_tiled_idx(th, n, j, j)];
                else L[to_tiled_idx(th, n, i, j)] = val * L[to_tiled_idx(th, n, j, j)];
            }
        }
    }
}

template <typename real_t>
void lu_spd_ref(real_t* L, real_t* U, real_t* H, u64 n, u64 th) {
    static_assert(std::is_same<real_t, f32>::value || std::is_same<real_t, f64>::value,
                  "template type parameter must be either f32 or f64");

    for (u64 k = 0; k < n; ++k) {
        real_t pivot = H[to_tiled_idx(th, n, k, k)];
        for (u64 p = 0; p < k; ++p) {
            pivot -= L[to_tiled_idx(th, n, k, p)] * U[to_tiled_idx(th, n, k, p)];
        }

        real_t inv_diag = static_cast<real_t>(1.0) / static_cast<real_t>(std::sqrt(pivot));
        L[to_tiled_idx(th, n, k, k)] = inv_diag;
        U[to_tiled_idx(th, n, k, k)] = inv_diag;

        for (u64 i = k + 1; i < n; ++i) {
            real_t val = H[to_tiled_idx(th, n, i, k)];
            for (u64 p = 0; p < k; ++p) {
                val -= L[to_tiled_idx(th, n, i, p)] * U[to_tiled_idx(th, n, k, p)];
            }
            L[to_tiled_idx(th, n, i, k)] = val * inv_diag;
        }

        for (u64 j = k + 1; j < n; ++j) {
            real_t val = H[to_tiled_idx(th, n, k, j)];
            for (u64 p = 0; p < k; ++p) {
                val -= L[to_tiled_idx(th, n, k, p)] * U[to_tiled_idx(th, n, j, p)];
            }
            U[to_tiled_idx(th, n, j, k)] = val * inv_diag;
        }
    }
}

template<typename real_t>
void trsm_rlt_ref(real_t* B, real_t* X, real_t* L, u64 n, u64 m, u64 th) {
    // Solves X L^T = B via forward substitution (column j from 0 to m-1).
    // L is m x m lower-triangular Cholesky factor (tiled, diag stores 1/L_jj).
    // B, X are n x m (tiled with tile height th, m columns).
    for (u64 j = 0; j < m; j++) {
        for (u64 i = 0; i < n; i++) {
            real_t sum = B[to_tiled_idx(th, m, i, j)];
            for (u64 k = 0; k < j; k++) {
                sum -= X[to_tiled_idx(th, m, i, k)] * L[to_tiled_idx(th, m, j, k)];
            }
            X[to_tiled_idx(th, m, i, j)] = sum * L[to_tiled_idx(th, m, j, j)];
        }
    }
}

// Solves L^T x = y, where L is lower triangular and stored in tiled format
// with tile height th.
// Diagonal elements are assumed to store their inverse.
// This routine updates y in place during the blocked back-substitution.
template<typename real_t>
void trsv_lt_ref(real_t* y, real_t* x, real_t* L, u64 n, u64 th) {
    for (i32 i=n-1; i>=0; --i) {
        // solve
        x[i] = y[i] * L[to_tiled_idx(th, n, i, i)];
        
        // update right-hand side
        for (i32 j=i-1; j>=0; --j) 
            y[j] -= L[to_tiled_idx(th, n, i, j)] * x[i];
    }
}

template<typename real_t>
void trsv_ln_ref(real_t* y, real_t* x, real_t* L, u64 n, u64 th) {
    for (u32 i=0; i<n; ++i) {
        // solve (L stores inverse of diag)
        x[i] = y[i] * L[to_tiled_idx(th, n, i, i)];

        // update right-hand side
        for (u32 j=i+1; j<n; j++) 
            y[j] -= x[i] * L[to_tiled_idx(th, n, j, i)];
    }
}

// dst = U * U' where U is upper triangular (stored in TH-tiled format).
// C[i,j] = sum_k U[i,k] * U[j,k]
// U upper triangular: U[i,k] != 0 only when k >= i, U[j,k] != 0 only when k >= j.
template<typename real_t>
void spdinv_UUt_ref(real_t* dst, real_t* U, u64 n, u64 th) {
    for (u64 i = 0; i < n; i++) {
        for (u64 j = 0; j < n; j++) {
            real_t sum = 0.0f;
            u64 kmin = (i > j) ? i : j;  // k >= max(i, j)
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
template<typename real_t>
void spdinv_ref(real_t* dst, real_t* P, u64 n, u64 th) {
    u64 numel = get_mat_numel(n, n, th);

    // Step 1: Cholesky factorization P = L L'
    // L goes into dst (zeroed first).
    for (u64 i=0; i<numel; ++i) dst[i] = 0.0f;
    cholesky_ref<real_t>(dst, P, n, th);

    // Step 2: Solve X L' = I  =>  X = L^{-1}
    // Materialize identity into tmp, then solve into tmp.
    // We build identity manually in tiled format.
    for (u64 i=0; i<numel; ++i) P[i] = 0.0f;
    for (u64 i = 0; i < n; i++) {
        P[to_tiled_idx(th, n, i, i)] = 1.0f;
    }
    // tmp = I, dst = L. Solve X L' = I => X into P (reuse as scratch)
    trsm_rlt_ref<real_t>(P, P, dst, n, n, th);
    // Now P = L^{-1} = X (an upper triangular matrix)

    // Step 3: dst = X * X' = P^{-1}
    spdinv_UUt_ref<real_t>(dst, P, n, th);
}

template<typename real_t>
void transpose_ref(real_t* dst, real_t* src, u64 nrows, u64 ncols, u64 th) {
    for (u64 i = 0; i < nrows; i++)
        for (u64 j = 0; j < ncols; j++)
            dst[to_tiled_idx(th, nrows, j, i)] = src[to_tiled_idx(th, ncols, i, j)];
}

// Computes dst = A @ L, where L is lower triangular
template<typename real_t>
void trmm_rl_ref(real_t* dst, real_t* A, real_t* L, u64 n, u64 k, u64 TH) {
    u32 numel = get_mat_numel(n, k, TH);
    for (u32 i=0; i<numel; ++i) dst[i] = 0.0f;

    for (u32 i=0; i<n; ++i)
        for (u32 j=0; j<k; ++j)
            for (u32 l=j; l<k; ++l) 
                dst[to_tiled_idx(TH, k, i, j)] += A[to_tiled_idx(TH, k, i, l)] *
                                                L[to_tiled_idx(TH, k, l, j)];
}

template<typename real_t>
void right_diag_ref(real_t* dst, real_t* A, real_t* d, u64 n, u64 m, u64 TH) {
    u64 numel = get_mat_numel(n, m, TH);
    for (u64 i=0; i<numel; ++i) dst[i] = 0.0;

    for (u64 i=0; i<n; ++i) {
        for (u64 j=0; j<m; ++j) {
            u64 idx = to_tiled_idx(TH, m, i, j);
            dst[idx] = A[idx] * d[j];
        }
    }
}

// Builds a symmetric positive definite matrix
// as P = I + H @ H', where H is a random matrix
template<typename real_t>
void build_spd_mat(real_t* dst, u32 n, u32 TH) {
    u32 numel = get_mat_numel(n, n, TH);
    for (u32 i=0; i<numel; ++i) dst[i] = 0.0f;
    for (u32 i=0; i<n; ++i) dst[to_tiled_idx(TH, n, i, i)] = 1.0f;

    real_t* H = new real_t[numel];
    for (u32 i=0; i<numel; ++i) H[i] = ((real_t) rand()) / RAND_MAX;
    fma_mm_nt_ref<real_t>(dst, dst, H, H, n, n, n, TH);
    
    delete[] H;
}

// Builds H such that H + H' is positive definite.
// Computes H = H1 + H2, with H1 = H1' positive definite,
// and H2 = A - A', where A is randomly generated.
template<typename real_t>
void build_symm_pd(real_t* dst, u32 n, u32 TH) {
    u32 numel = get_mat_numel(n, n, TH);
    build_spd_mat(dst, n, TH);

    real_t* A = new real_t[numel];
    real_t* At = new real_t[numel];

    for (u32 i=0; i<numel; ++i) A[i] = myrandom(numel, 1e2);
    transpose_ref<real_t>(At, A, n, n, TH);
    for (u32 i=0; i<numel; ++i) dst[i] = dst[i] + A[i] - At[i];

    delete[] A;
    delete[] At;
}

#endif
