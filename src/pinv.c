#include <common.h>
#include <cholesky.h>
#include <identity.h>
#include <trsm.h>
#include <fma_mm.h>

// Routine for computing the inverse of a positive definite matrix P.
// It computes P = (L⁻1)' L⁻1, where LL' = P is the cholesky factorization
// of P.
// The routine takes ownership of Ps memory.
void pinv_th16(f32* dst, f32* P, u64 n) {
    u64 n_bar = n >> 4; // n_bar = n / 16

    // We start by computing the cholesky factorization of P
    zero(dst, n*n); // cholesky assumes zeroed out L
    cholesky_th16(dst, P, n);

    // We compute (L⁻1) by solving X L' = I
    materialize_identity_th16(P, n); // Materialize the identiy matrix.
    trsm_right_th16(P, P, dst, n, n);

    // Compute the matmul P = (L⁻1)' L⁻1
    matmul_nt_16x16_th16(dst, P, P, n, n, n);
}