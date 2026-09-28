#include <trsm.h>
#include <cholesky.h>
#include <misc.h>
#include <fma_mm.h>

extern void s_spdinv_UUt_kernel_th16(f32* dst, f32* L_inv_t, u64 n);
extern void d_spdinv_UUt_kernel_th8(f64* dst, f64* U, u64 n);

// Routine for computing the inverse of a positive definite matrix P.
// It computes P = (L⁻1)' L⁻1, where LL' = P is the cholesky factorization
// of P.
// The routine takes ownership of Ps memory.
void s_spdinv_th16(f32* dst, f32* P, u64 n) {
    // We start by computing the cholesky factorization of P
    s_zero(dst, ((n + 15) / 16) * 16 * n); // cholesky assumes zeroed out L
    s_cholesky_th16(dst, P, n);

    // We compute (L⁻1)' by solving X L' = I
    s_materialize_identity_th16(P, n); // Materialize the identiy matrix.
    s_trsm_rlt_th16(P, P, dst, n, n);

    // Compute the matmul P = (L⁻1)' L⁻1
    s_spdinv_UUt_kernel_th16(dst, P, n);
}

// Routine for computing the inverse of a positive definite matrix P (TH=8, fp64).
// It computes P = (L⁻1)' L⁻1, where LL' = P is the cholesky factorization of P.
// The routine takes ownership of P's memory.
void d_spdinv_th8(f64* dst, f64* P, u64 n) {
    // Cholesky factorization of P
    // NOTE: double precision version does not require dst to be zeroed out.
    //d_zero(dst, n*n); // cholesky assumes zeroed out L
    d_cholesky_th8(dst, P, n);

    // Compute (L^-1)' by solving X L' = I
    d_materialize_identity_th8(P, n);
    d_trsm_rlt_th8(P, P, dst, n, n);

    // Compute P^-1 = (L')^-1 L'
    d_spdinv_UUt_kernel_th8(dst, P, n);
}
