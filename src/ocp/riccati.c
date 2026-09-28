#include <ocp/riccati.h>
#include "stride.h"
#ifndef OCP_TH
#define OCP_TH 16
#endif

void init_riccati_ws(struct riccatiws* ws, f32* A, f32* B,
                    f32* Q, f32* R, u64 n, u64 m, u64 N)
{
    u64 M = n > m ? n : m;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mn = ocp_matrix_elems(m, n, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    u64 tmp_elems = ocp_matrix_elems(M, M, OCP_TH);
    ws->N = N;
    ws->n = n;
    ws->m = m;
    u64 n_elems = N * (2*nm + mn + 2*nn + 2*mm) + 5*tmp_elems;
    mempool_init(&ws->pool, n_elems * sizeof(f32) + 12 * 64, 1);

    ws->Ft = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*nn*sizeof(f32));
    ws->Bt = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*mn*sizeof(f32));
    ws->B = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*nm*sizeof(f32));
    ws->S = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*mm*sizeof(f32));
    ws->Kt = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*nm*sizeof(f32));
    ws->Q = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*nn*sizeof(f32));
    ws->R = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*mm*sizeof(f32));
    ws->tmp1 = (f32*) mempool_alloc_64B_aligned(&ws->pool, tmp_elems*sizeof(f32));
    ws->tmp2 = (f32*) mempool_alloc_64B_aligned(&ws->pool, tmp_elems*sizeof(f32));
    ws->tmp3 = (f32*) mempool_alloc_64B_aligned(&ws->pool, tmp_elems*sizeof(f32));
    ws->tmp4 = (f32*) mempool_alloc_64B_aligned(&ws->pool, tmp_elems*sizeof(f32));
    ws->zeros = (f32*) mempool_alloc_64B_aligned(&ws->pool, tmp_elems*sizeof(f32));
    
    for (u64 t=0; t < N; ++t)
        transpose(ws->Ft + t*nn, A + t*nn, n, n);
    s_memcpy(ws->B, B, N*nm);
    for (u64 t=0; t<N; ++t)
        transpose(ws->Bt + t*mn, B + t*nm, n, m);
    s_memcpy(ws->Q, Q, N*nn);
    s_memcpy(ws->R, R, N*mm);
}

void riccati_ws_dealloc(struct riccatiws* ws) {
    mempool_free(&ws->pool); 
}

/*
Recall the Riccati:
P[k] = Q[k] + A[k]' P[k+1] A[k] - 
       A[k]' P[k+1] B[k] (R[k] + B[k]' P[k+1] B[k])⁻1 B[k]' P[k] A[k]
where P[N] = Q[N]

Defining:
S[k] = - (R[k] + B[k]' P[k+1] B[k])⁻1
K[k] = - S[k] B[k]' P[k] A[k]
Ft[k] = (A[k] + B[k] K[k])'
=> P[k] = Q[k] + A[k]' P[k+1] F[k]
*/
void riccati_solve_inv(struct riccatiws* ws) {
    enable_ftz_daz();

    u64 n = ws->n;
    u64 m = ws->m;
    u64 N = ws->N;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mn = ocp_matrix_elems(m, n, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    f32* Bt = ws->Bt;
    f32* B = ws->B;
    f32* Ft = ws->Ft;
    f32* S = ws->S;
    f32* Kt = ws->Kt;
    f32* tmp1 = ws->tmp1;
    f32* tmp2 = ws->tmp2;
    f32* tmp3 = ws->tmp3;
    f32* zeros = ws->zeros;
    f32* R = ws->R;
    f32* Q = ws->Q;

    for (i64 t = N-1; t>=1; t--) {
        fma_mm_nt(tmp1, zeros, Bt + t*mn, Q + t*nn, m, n, n);
        fma_mm_nt(tmp2, zeros, Ft + t*nn, Q + t*nn, n, n, n);
        fma_mm_nt(tmp3, R + t*mm, tmp1, Bt + t*mn, m, m, n);
        spdinv(S + t*mm, tmp3, m);
        s_scalar_multiply(S + t*mm, -1.0f, mm);
        fma_mm_nt(tmp3, zeros, S + t*mm, B + t*nm, m, n, m);
        fma_mm_nt(Kt + t*nm, zeros, tmp2, tmp3, n, m, n);
        fma_mm_nt(Ft + t*nn, Ft + t*nn, Kt + t*nm, B + t*nm, n, n, m);
        fma_mm_nt(Q + (t-1)*nn, Q + (t-1)*nn, tmp2, Ft + t*nn, n, n, n);
        transpose(tmp2, Q + (t-1)*nn, n, n);
        s_axpy(tmp2, Q + (t-1)*nn, 0.5, 0.5, nn);
    }

    fma_mm_nt(tmp1, zeros, Bt, Q, m, n, n);
    fma_mm_nt(tmp2, zeros, Ft, Q, n, n, n);
    fma_mm_nt(tmp3, R, tmp1, Bt, m, m, n);
    spdinv(S, tmp3, m);
    s_scalar_multiply(S, -1.0f, mm);
    fma_mm_nt(tmp3, zeros, S, B, m, n, m);
    fma_mm_nt(Kt, zeros, tmp2, tmp3, n, m, n);
    fma_mm_nt(Ft, Ft, Kt, B, n, n, m);
}

void riccati_solve_inv_time_invariant(struct riccatiws* ws) {
    enable_ftz_daz();

    u64 n = ws->n;
    u64 m = ws->m;
    u64 N = ws->N;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mn = ocp_matrix_elems(m, n, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    f32* Bt = ws->Bt;
    f32* B = ws->B;
    f32* Ft = ws->Ft;
    f32* S = ws->S;
    f32* Kt = ws->Kt;
    f32* tmp1 = ws->tmp1;
    f32* tmp2 = ws->tmp2;
    f32* tmp3 = ws->tmp3;
    f32* zeros = ws->zeros;
    f32* R = ws->R;
    f32* Q = ws->Q;

    for (i64 t = N-1; t>=1; t--) {
        fma_mm_nt(tmp1, zeros, Bt, Q + t*nn, m, n, n);
        fma_mm_nt(tmp2, zeros, Ft + t*nn, Q + t*nn, n, n, n);
        fma_mm_nt(tmp3, R + t*mm, tmp1, Bt + t*mn, m, m, n);
        spdinv(S + t*mm, tmp3, m);
        s_scalar_multiply(S + t*mm, -1.0f, mm);
        fma_mm_nt(tmp3, zeros, S + t*mm, B, m, n, m);
        fma_mm_nt(Kt + t*nm, zeros, tmp2, tmp3, n, m, n);
        fma_mm_nt(Ft + t*nn, Ft + t*nn, Kt + t*nm, B, n, n, m);
        fma_mm_nt(Q + (t-1)*nn, Q + (t-1)*nn, tmp2, Ft + t*nn, n, n, n);
        transpose(tmp2, Q + (t-1)*nn, n, n);
        s_axpy(tmp2, Q + (t-1)*nn, 0.5, 0.5, nn);
    }

    fma_mm_nt(tmp1, zeros, Bt, Q, m, n, n);
    fma_mm_nt(tmp2, zeros, Ft, Q, n, n, n);
    fma_mm_nt(tmp3, R, tmp1, Bt, m, m, n);
    spdinv(S, tmp3, m);
    s_scalar_multiply(S, -1.0f, mm);
    fma_mm_nt(tmp3, zeros, S, B, m, n, m);
    fma_mm_nt(Kt, zeros, tmp2, tmp3, n, m, n);
    fma_mm_nt(Ft, Ft, Kt, B, n, n, m);
}

/*
We define:
Lam[k] = chol(R[k] + B[k]' P[k+1] B[k])
L[k] = A[k]' P[k+1] B[k] Lam[k]⁻1
=> P[k] = Q[k] + A[k]' P[k+1] A[k] - L[k] L[k]'

Ops:
tmp1 = 0 + A[k]' P[k+1]
tmp2 = 0 + B[k]' P[k+1]
tmp3 = R[k] + tmp2 B[k]
Lam[k] = chol(tmp3)
tmp3 = 0 + tmp1 B[k]
L[k] = tmp3 Lam[k]⁻1
tmp2 = Q[k] + tmp1 A[k]
P[k] = tmp2 - L[k] L[k]'
*/

void riccati_solve_chol(struct riccatiws* ws) {
    enable_ftz_daz();

    // Reusing riccatiws for now, just renaming fields.
    u64 N = ws->N;
    u64 n = ws->n;
    u64 m = ws->m;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mn = ocp_matrix_elems(m, n, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    f32* Q = ws->Q;
    f32* R = ws->R;
    f32* At = ws->Ft;
    f32* B = ws->B;
    f32* Bt = ws->Bt;
    f32* Lam = ws->S;
    f32* L = ws->Kt;
    f32* tmp1 = ws->tmp1;
    f32* tmp2 = ws->tmp2;
    f32* tmp3 = ws->tmp3;
    f32* zeros = ws->zeros;

    for (i32 t = N-1; t>=1; t--) {
        fma_mm_nt(tmp1, zeros, At + t*nn, Q + t*nn, n, n, n);
        fma_mm_nt(tmp2, zeros, Bt + t*mn, Q + t*nn, m, n, n);
        fma_mm_nt(tmp3, R + t*mm, tmp2, Bt + t*mn, m, m, n);
        s_zero(Lam + t*mm, mm);
        cholesky(Lam + t*mm, tmp3, m);
        fma_mm_nt(L + t*nm, zeros, tmp1, Bt + t*mn, n, m, n);
        trsm_right_lower_t(L + t*nm, L + t*nm, Lam + t*mm, n, m);
        fma_mm_nt(Q + (t-1)*nn, Q + (t-1)*nn, tmp1, At + t*nn, n, n, n);
        synrk_nt(Q + (t-1)*nn, Q + (t-1)*nn, L + t*nm, n, m);
        transpose(tmp2, Q + (t-1)*nn, n, n);
        s_axpy(tmp2, Q + (t-1)*nn, 0.5, 0.5, nn);
    }

    fma_mm_nt(tmp1, zeros, At, Q, n, n, n);
    fma_mm_nt(tmp2, zeros, Bt, Q, m, n, n);
    fma_mm_nt(tmp3, R, tmp2, Bt, m, m, n);
    s_zero(Lam, mm);
    cholesky(Lam, tmp3, m);
    fma_mm_nt(L, zeros, tmp1, Bt, n, m, n);
    trsm_right_lower_t(L, L, Lam, n, m);
}

void riccati_solve_chol_time_invariant(struct riccatiws* ws) {
    enable_ftz_daz();

    // Reusing riccatiws for now, just renaming fields.
    u64 N = ws->N;
    u64 n = ws->n;
    u64 m = ws->m;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mn = ocp_matrix_elems(m, n, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    f32* Q = ws->Q;
    f32* R = ws->R;
    f32* At = ws->Ft;
    f32* B = ws->B;
    f32* Bt = ws->Bt;
    f32* Lam = ws->S;
    f32* L = ws->Kt;
    f32* tmp1 = ws->tmp1;
    f32* tmp2 = ws->tmp2;
    f32* tmp3 = ws->tmp3;
    f32* zeros = ws->zeros;

    for (i32 t = N-1; t>=1; t--) {
        fma_mm_nt(tmp1, zeros, At, Q + t*nn, n, n, n);
        fma_mm_nt(tmp2, zeros, Bt, Q + t*nn, m, n, n);
        fma_mm_nt(tmp3, R + t*mm, tmp2, Bt, m, m, n);
        s_zero(Lam + t*mm, mm);
        cholesky(Lam + t*mm, tmp3, m);
        fma_mm_nt(L + t*nm, zeros, tmp1, Bt, n, m, n);
        trsm_right_lower_t(L + t*nm, L + t*nm, Lam + t*mm, n, m);
        fma_mm_nt(Q + (t-1)*nn, Q + (t-1)*nn, tmp1, At, n, n, n);
        synrk_nt(Q + (t-1)*nn, Q + (t-1)*nn, L + t*nm, n, m);
        transpose(tmp2, Q + (t-1)*nn, n, n);
        s_axpy(tmp2, Q + (t-1)*nn, 0.5, 0.5, nn);
    }

    fma_mm_nt(tmp1, zeros, At, Q, n, n, n);
    fma_mm_nt(tmp2, zeros, Bt, Q, m, n, n);
    fma_mm_nt(tmp3, R, tmp2, Bt, m, m, n);
    s_zero(Lam, mm);
    cholesky(Lam, tmp3, m);
    fma_mm_nt(L, zeros, tmp1, Bt, n, m, n);
    trsm_right_lower_t(L, L, Lam, n, m);
}

/*
Same overall algorithm as riccati_solve_chol, with the only
difference being that here we want to output
S[k] = - (R[k] + B[k]' P[k+1] B[k])⁻1
K[k]' = - A[k]' P[k+1] B[k] (R[k] + B[k]' P[k+1] B[k])⁻1
Differently from riccati_solve_inv, we won't compute (A[k] - B[k]K[k])'.

We must perform some extra computation compared to riccati_solve_inv. 
Specifically, we first compute (Lam[k]')⁻1, and then we obtain:
K[k]' = - L[k] ((Lam[k]')⁻1)'
we then compute S[k] = - (Lam[k]')⁻1 ((Lam[k]')⁻1)'
*/

void riccati_solve_hybrid(struct riccatiws* ws) {
    enable_ftz_daz();

    u64 N = ws->N;
    u64 n = ws->n;
    u64 m = ws->m;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mn = ocp_matrix_elems(m, n, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    f32* Q = ws->Q;
    f32* R = ws->R;
    f32* At = ws->Ft;
    f32* B = ws->B;
    f32* Bt = ws->Bt;
    f32* S = ws->S;
    f32* Kt = ws->Kt;
    f32* tmp1 = ws->tmp1;
    f32* tmp2 = ws->tmp2;
    f32* tmp3 = ws->tmp3;
    f32* zeros = ws->zeros;

    for (i32 t = N-1; t>=1; t--) {
        fma_mm_nt(tmp1, zeros, At + t*nn, Q + t*nn, n, n, n);
        fma_mm_nt(tmp2, zeros, Bt + t*mn, Q + t*nn, m, n, n);
        fma_mm_nt(tmp3, R + t*mm, tmp2, Bt + t*mn, m, m, n);
        s_zero(S + t*mm, mm);
        cholesky(S + t*mm, tmp3, m);
        fma_mm_nt(tmp3, zeros, tmp1, Bt + t*mn, n, m, n);
        trsm_right_lower_t(tmp3, tmp3, S + t*mm, n, m);
        fma_mm_nt(Q + (t-1)*nn, Q + (t-1)*nn, tmp1, At + t*nn, n, n, n);
        synrk_nt(Q + (t-1)*nn, Q + (t-1)*nn, tmp3, n, m);
        transpose(tmp2, Q + (t-1)*nn, n, n);
        s_axpy(tmp2, Q + (t-1)*nn, 0.5, 0.5, nn);
        
        materialize_identity(tmp2, m);
        trsm_right_lower_t(tmp2, tmp2, S + t*mm, m, m);
        s_scalar_multiply(tmp2, -1.0f, mm);
        fma_mm_nt(Kt + t*nm, zeros, tmp3, tmp2, n, m, m);
        spdinv_UUt_kernel(S + t*mm, tmp2, m);
        s_scalar_multiply(S + t*mm, -1.0f, mm);
    }

    fma_mm_nt(tmp1, zeros, At, Q, n, n, n);
    fma_mm_nt(tmp2, zeros, Bt, Q, m, n, n);
    fma_mm_nt(tmp3, R, tmp2, Bt, m, m, n);
    s_zero(S, mm);
    cholesky(S, tmp3, m);
    fma_mm_nt(tmp3, zeros, tmp1, Bt, n, m, n);
    trsm_right_lower_t(tmp3, tmp3, S, n, m);
    
    materialize_identity(tmp2, m);
    trsm_right_lower_t(tmp2, tmp2, S, m, m);
    s_scalar_multiply(tmp2, -1.0f, mm);
    fma_mm_nt(Kt, zeros, tmp3, tmp2, n, m, m);
    spdinv_UUt_kernel(S, tmp2, m);
    s_scalar_multiply(S, -1.0f, mm);
}

void riccati_solve_hybrid_time_invariant(struct riccatiws* ws) {
    enable_ftz_daz();

    u64 N = ws->N;
    u64 n = ws->n;
    u64 m = ws->m;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mn = ocp_matrix_elems(m, n, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    f32* Q = ws->Q;
    f32* R = ws->R;
    f32* At = ws->Ft;
    f32* B = ws->B;
    f32* Bt = ws->Bt;
    f32* S = ws->S;
    f32* Kt = ws->Kt;
    f32* tmp1 = ws->tmp1;
    f32* tmp2 = ws->tmp2;
    f32* tmp3 = ws->tmp3;
    f32* zeros = ws->zeros;

    for (i32 t = N-1; t>=1; t--) {
        fma_mm_nt(tmp1, zeros, At, Q + t*nn, n, n, n);
        fma_mm_nt(tmp2, zeros, Bt, Q + t*nn, m, n, n);
        fma_mm_nt(tmp3, R + t*mm, tmp2, Bt, m, m, n);
        s_zero(S + t*mm, mm);
        cholesky(S + t*mm, tmp3, m);
        fma_mm_nt(tmp3, zeros, tmp1, Bt, n, m, n);
        trsm_right_lower_t(tmp3, tmp3, S + t*mm, n, m);
        fma_mm_nt(Q + (t-1)*nn, Q + (t-1)*nn, tmp1, At, n, n, n);
        synrk_nt(Q + (t-1)*nn, Q + (t-1)*nn, tmp3, n, m);
        transpose(tmp2, Q + (t-1)*nn, n, n);
        s_axpy(tmp2, Q + (t-1)*nn, 0.5, 0.5, nn);
        
        materialize_identity(tmp2, m);
        trsm_right_lower_t(tmp2, tmp2, S + t*mm, m, m);
        s_scalar_multiply(tmp2, -1.0f, mm);
        fma_mm_nt(Kt + t*nm, zeros, tmp3, tmp2, n, m, m);
        spdinv_UUt_kernel(S + t*mm, tmp2, m);
        s_scalar_multiply(S + t*mm, -1.0f, mm);
    }

    fma_mm_nt(tmp1, zeros, At, Q, n, n, n);
    fma_mm_nt(tmp2, zeros, Bt, Q, m, n, n);
    fma_mm_nt(tmp3, R, tmp2, Bt, m, m, n);
    s_zero(S, mm);
    cholesky(S, tmp3, m);
    fma_mm_nt(tmp3, zeros, tmp1, Bt, n, m, n);
    trsm_right_lower_t(tmp3, tmp3, S, n, m);
    
    materialize_identity(tmp2, m);
    trsm_right_lower_t(tmp2, tmp2, S, m, m);
    s_scalar_multiply(tmp2, -1.0f, mm);
    fma_mm_nt(Kt, zeros, tmp3, tmp2, n, m, m);
    spdinv_UUt_kernel(S, tmp2, m);
    s_scalar_multiply(S, -1.0f, mm);
}

/*
Based on the sqrt version of the Riccati recursion, where:
LP = chol(P[t+1]) (called cholP in the code)
AL = A[t]' LP
BL = B[t]' LP
Lam[t] = chol(R[t] + BL BL')
L[t] = (AL LB')(Lam[t]')⁻1 

P[t] = Q[t] + AL AL' - L[t] L[t]'
*/
void riccati_solve_sqrt(struct riccatiws* ws) {
    enable_ftz_daz();

    u64 N = ws->N;
    u64 n = ws->n;
    u64 m = ws->m;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mn = ocp_matrix_elems(m, n, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    f32* Q = ws->Q;
    f32* R = ws->R;
    f32* At = ws->Ft;
    f32* Bt = ws->Bt;
    f32* Lam = ws->S;
    f32* L = ws->Kt;
    f32* tmp1 = ws->tmp1;
    f32* tmp2 = ws->tmp2;
    f32* tmp3 = ws->tmp3;
    f32* tmp4 = ws->tmp4;
    f32* zeros = ws->zeros;

    s_zero(tmp4, nn);
    cholesky(tmp4, Q + (N-1)*nn, n);
    patch_chol_diag(tmp4, n);
    for (i32 t = N-1; t>=1; t--) {
        trmm_right_lower(tmp1, Bt + t*mn, tmp4, m, n);
        trmm_right_lower(tmp2, At + t*nn, tmp4, n, n);
        syrk_nt(tmp3, R + t*mm, tmp1, m, n);
        s_zero(Lam + t*mm, mm);
        cholesky(Lam + t*mm, tmp3, m);

        fma_mm_nt(L + t*nm, zeros, tmp2, tmp1, n, m, n);
        trsm_right_lower_t(L + t*nm, L + t*nm, Lam + t*mm, n, m);
        syrk_nt(Q + (t-1)*nn, Q + (t-1)*nn, tmp2, n, n);
        synrk_nt(Q + (t-1)*nn, Q + (t-1)*nn, L + t*nm, n, m);
        s_zero(tmp4, nn);
        cholesky(tmp4, Q + (t-1)*nn, n);
        patch_chol_diag(tmp4, n);
    }

    trmm_right_lower(tmp1, Bt, tmp4, m, n);
    trmm_right_lower(tmp2, At, tmp4, n, n);
    syrk_nt(tmp3, R, tmp1, m, n);
    s_zero(Lam, mm);
    cholesky(Lam, tmp3, m);

    fma_mm_nt(L, zeros, tmp2, tmp1, n, m, n);
    trsm_right_lower_t(L, L, Lam, n, m);
}

void riccati_solve_sqrt_time_invariant(struct riccatiws* ws) {
    enable_ftz_daz();

    u64 N = ws->N;
    u64 n = ws->n;
    u64 m = ws->m;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mn = ocp_matrix_elems(m, n, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    f32* Q = ws->Q;
    f32* R = ws->R;
    f32* At = ws->Ft;
    f32* Bt = ws->Bt;
    f32* Lam = ws->S;
    f32* L = ws->Kt;
    f32* tmp1 = ws->tmp1;
    f32* tmp2 = ws->tmp2;
    f32* tmp3 = ws->tmp3;
    f32* tmp4 = ws->tmp4;
    f32* zeros = ws->zeros;

    s_zero(tmp4, nn);
    cholesky(tmp4, Q + (N-1)*nn, n);
    patch_chol_diag(tmp4, n);
    for (i32 t = N-1; t>=1; t--) {
        trmm_right_lower(tmp1, Bt, tmp4, m, n);
        trmm_right_lower(tmp2, At, tmp4, n, n);
        syrk_nt(tmp3, R + t*mm, tmp1, m, n);
        s_zero(Lam + t*mm, mm);
        cholesky(Lam + t*mm, tmp3, m);

        fma_mm_nt(L + t*nm, zeros, tmp2, tmp1, n, m, n);
        trsm_right_lower_t(L + t*nm, L + t*nm, Lam + t*mm, n, m);
        syrk_nt(Q + (t-1)*nn, Q + (t-1)*nn, tmp2, n, n);
        synrk_nt(Q + (t-1)*nn, Q + (t-1)*nn, L + t*nm, n, m);
        s_zero(tmp4, nn);
        cholesky(tmp4, Q + (t-1)*nn, n);
        patch_chol_diag(tmp4, n);
    }

    trmm_right_lower(tmp1, Bt, tmp4, m, n);
    trmm_right_lower(tmp2, At, tmp4, n, n);
    syrk_nt(tmp3, R, tmp1, m, n);
    s_zero(Lam, mm);
    cholesky(Lam, tmp3, m);

    fma_mm_nt(L, zeros, tmp2, tmp1, n, m, n);
    trsm_right_lower_t(L, L, Lam, n, m);
}
