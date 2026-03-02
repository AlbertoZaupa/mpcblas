#include <trsm.h>
#include <cholesky.h>
#include <misc.h>

extern void s_spdinv_UUt_kernel_th16(f32* dst, f32* L_inv_t, u64 n);

// Routine for computing the inverse of a positive definite matrix P.
// It computes P = (L⁻1)' L⁻1, where LL' = P is the cholesky factorization
// of P.
// The routine takes ownership of Ps memory.
void s_spdinv_th16(f32* dst, f32* P, u64 n) {
    u64 n_bar = n >> 4; // n_bar = n / 16

    // We start by computing the cholesky factorization of P
    s_zero(dst, n*n); // cholesky assumes zeroed out L
    s_cholesky_th16(dst, P, n);

    // We compute (L⁻1) by solving X L' = I
    s_materialize_identity_th16(P, n); // Materialize the identiy matrix.
    s_trsm_right_lower_t_th16(P, P, dst, n, n);

    // Compute the matmul P = (L⁻1)' L⁻1
    s_spdinv_UUt_kernel_th16(dst, P, n);
}