#include <ocp/riccati.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
static inline void enable_ftz_daz(void) {
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
}
#elif defined(__aarch64__)
static inline void enable_ftz_daz(void) {
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    fpcr |= (1ULL << 24); // FZ: flush single/double-precision subnormals to s_zero
    fpcr |= (1ULL << 19); // FZ16: flush half-precision subnormals to s_zero
    __asm__ volatile("msr fpcr, %0" :: "r"(fpcr));
    __asm__ volatile("isb");
}
#else
static inline void enable_ftz_daz(void) {}
#endif

void init_riccati_ws(struct riccatiws* ws, f32* A, f32* B,
                    f32* Q, f32* R, u64 n, u64 m, u64 N)
{
    u64 M = n > m ? n : m;
    ws->N = N;
    ws->n = n;
    ws->m = m;
    u64 n_f32s = 3 * N * n * m + // B, Bt, K
        2 * N * n * n + // Ft, Q
        2 * N * m * m + // S, R
        5 * M * M; // tmp1, tmp2, tmp3, zeros
    mempool_init(&ws->pool, n_f32s << 2, 1);

    ws->Ft = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*n*sizeof(f32));
    ws->Bt = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*m*sizeof(f32));
    ws->B = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*m*sizeof(f32));
    ws->S = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*m*m*sizeof(f32));
    ws->Kt = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*m*sizeof(f32));
    ws->Q = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*n*sizeof(f32));
    ws->R = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*m*m*sizeof(f32));
    ws->tmp1 = (f32*) mempool_alloc_64B_aligned(&ws->pool, M*M*sizeof(f32));
    ws->tmp2 = (f32*) mempool_alloc_64B_aligned(&ws->pool, M*M*sizeof(f32));
    ws->tmp3 = (f32*) mempool_alloc_64B_aligned(&ws->pool, M*M*sizeof(f32));
    ws->tmp4 = (f32*) mempool_alloc_64B_aligned(&ws->pool, M*M*sizeof(f32));
    ws->zeros = (f32*) mempool_alloc_64B_aligned(&ws->pool, n*n*sizeof(f32));
    
    for (u64 t=0; t < N; ++t)
        transpose(ws->Ft + t*n*n, A + t*n*n, n, n);
    s_memcpy(ws->B, B, N*n*m);
    for (u64 t=0; t<N; ++t)
        transpose(ws->Bt + t*n*m, B + t*n*m, n, m);
    s_memcpy(ws->Q, Q, N*n*n);
    s_memcpy(ws->R, R, N*m*m);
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
        fma_mm_nt(tmp1, zeros, Bt + t*n*m, Q + t*n*n, m, n, n);
        fma_mm_nt(tmp2, zeros, Ft + t*n*n, Q + t*n*n, n, n, n);
        fma_mm_nt(tmp3, R + t*m*m, tmp1, Bt + t*n*m, m, m, n);
        spdinv(S + t*m*m, tmp3, m);
        s_scalar_multiply(S + t*m*m, -1.0f, m*m);
        fma_mm_nt(tmp3, zeros, S + t*m*m, B + t*n*m, m, n, m);
        fma_mm_nt(Kt + t*n*m, zeros, tmp2, tmp3, n, m, n);
        fma_mm_nt(Ft + t*n*n, Ft + t*n*n, Kt + t*n*m, B + t*n*m, n, n, m);
        fma_mm_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, tmp2, Ft + t*n*n, n, n, n);
        transpose(tmp2, Q + (t-1)*n*n, n, n);
        s_axpy(tmp2, Q + (t-1)*n*n, 0.5, 0.5, n*n);
    }

    fma_mm_nt(tmp1, zeros, Bt, Q, m, n, n);
    fma_mm_nt(tmp2, zeros, Ft, Q, n, n, n);
    fma_mm_nt(tmp3, R, tmp1, Bt, m, m, n);
    spdinv(S, tmp3, m);
    s_scalar_multiply(S, -1.0f, m*m);
    fma_mm_nt(tmp3, zeros, S, B, m, n, m);
    fma_mm_nt(Kt, zeros, tmp2, tmp3, n, m, n);
    fma_mm_nt(Ft, Ft, Kt, B, n, n, m);
}

void riccati_solve_inv_time_invariant(struct riccatiws* ws) {
    enable_ftz_daz();

    u64 n = ws->n;
    u64 m = ws->m;
    u64 N = ws->N;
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
        fma_mm_nt(tmp1, zeros, Bt, Q + t*n*n, m, n, n);
        fma_mm_nt(tmp2, zeros, Ft + t*n*n, Q + t*n*n, n, n, n);
        fma_mm_nt(tmp3, R + t*m*m, tmp1, Bt + t*n*m, m, m, n);
        spdinv(S + t*m*m, tmp3, m);
        s_scalar_multiply(S + t*m*m, -1.0f, m*m);
        fma_mm_nt(tmp3, zeros, S + t*m*m, B, m, n, m);
        fma_mm_nt(Kt + t*n*m, zeros, tmp2, tmp3, n, m, n);
        fma_mm_nt(Ft + t*n*n, Ft + t*n*n, Kt + t*n*m, B, n, n, m);
        fma_mm_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, tmp2, Ft + t*n*n, n, n, n);
        transpose(tmp2, Q + (t-1)*n*n, n, n);
        s_axpy(tmp2, Q + (t-1)*n*n, 0.5, 0.5, n*n);
    }

    fma_mm_nt(tmp1, zeros, Bt, Q, m, n, n);
    fma_mm_nt(tmp2, zeros, Ft, Q, n, n, n);
    fma_mm_nt(tmp3, R, tmp1, Bt, m, m, n);
    spdinv(S, tmp3, m);
    s_scalar_multiply(S, -1.0f, m*m);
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
        fma_mm_nt(tmp1, zeros, At + t*n*n, Q + t*n*n, n, n, n);
        fma_mm_nt(tmp2, zeros, Bt + t*n*m, Q + t*n*n, m, n, n);
        fma_mm_nt(tmp3, R + t*m*m, tmp2, Bt + t*n*m, m, m, n);
        s_zero(Lam + t*m*m, m*m);
        cholesky(Lam + t*m*m, tmp3, m);
        fma_mm_nt(L + t*n*m, zeros, tmp1, Bt + t*n*m, n, m, n);
        trsm_right_lower_t(L + t*n*m, L + t*n*m, Lam + t*m*m, n, m);
        fma_mm_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, tmp1, At + t*n*n, n, n, n);
        synrk_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, L + t*n*m, n, m);
        transpose(tmp2, Q + (t-1)*n*n, n, n);
        s_axpy(tmp2, Q + (t-1)*n*n, 0.5, 0.5, n*n);
    }

    fma_mm_nt(tmp1, zeros, At, Q, n, n, n);
    fma_mm_nt(tmp2, zeros, Bt, Q, m, n, n);
    fma_mm_nt(tmp3, R, tmp2, Bt, m, m, n);
    s_zero(Lam, m*m);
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
        fma_mm_nt(tmp1, zeros, At, Q + t*n*n, n, n, n);
        fma_mm_nt(tmp2, zeros, Bt, Q + t*n*n, m, n, n);
        fma_mm_nt(tmp3, R + t*m*m, tmp2, Bt, m, m, n);
        s_zero(Lam + t*m*m, m*m);
        cholesky(Lam + t*m*m, tmp3, m);
        fma_mm_nt(L + t*n*m, zeros, tmp1, Bt, n, m, n);
        trsm_right_lower_t(L + t*n*m, L + t*n*m, Lam + t*m*m, n, m);
        fma_mm_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, tmp1, At, n, n, n);
        synrk_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, L + t*n*m, n, m);
        transpose(tmp2, Q + (t-1)*n*n, n, n);
        s_axpy(tmp2, Q + (t-1)*n*n, 0.5, 0.5, n*n);
    }

    fma_mm_nt(tmp1, zeros, At, Q, n, n, n);
    fma_mm_nt(tmp2, zeros, Bt, Q, m, n, n);
    fma_mm_nt(tmp3, R, tmp2, Bt, m, m, n);
    s_zero(Lam, m*m);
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
        fma_mm_nt(tmp1, zeros, At + t*n*n, Q + t*n*n, n, n, n);
        fma_mm_nt(tmp2, zeros, Bt + t*n*m, Q + t*n*n, m, n, n);
        fma_mm_nt(tmp3, R + t*m*m, tmp2, Bt + t*n*m, m, m, n);
        s_zero(S + t*m*m, m*m);
        cholesky(S + t*m*m, tmp3, m);
        fma_mm_nt(tmp3, zeros, tmp1, Bt + t*n*m, n, m, n);
        trsm_right_lower_t(tmp3, tmp3, S + t*m*m, n, m);
        fma_mm_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, tmp1, At + t*n*n, n, n, n);
        synrk_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, tmp3, n, m);
        transpose(tmp2, Q + (t-1)*n*n, n, n);
        s_axpy(tmp2, Q + (t-1)*n*n, 0.5, 0.5, n*n);
        
        materialize_identity(tmp2, m);
        trsm_right_lower_t(tmp2, tmp2, S + t*m*m, m, m);
        s_scalar_multiply(tmp2, -1.0f, m*m);
        fma_mm_nt(Kt + t*n*m, zeros, tmp3, tmp2, n, m, m);
        spdinv_UUt_kernel(S + t*m*m, tmp2, m);
        s_scalar_multiply(S + t*m*m, -1.0f, m*m);
    }

    fma_mm_nt(tmp1, zeros, At, Q, n, n, n);
    fma_mm_nt(tmp2, zeros, Bt, Q, m, n, n);
    fma_mm_nt(tmp3, R, tmp2, Bt, m, m, n);
    s_zero(S, m*m);
    cholesky(S, tmp3, m);
    fma_mm_nt(tmp3, zeros, tmp1, Bt, n, m, n);
    trsm_right_lower_t(tmp3, tmp3, S, n, m);
    
    materialize_identity(tmp2, m);
    trsm_right_lower_t(tmp2, tmp2, S, m, m);
    s_scalar_multiply(tmp2, -1.0f, m*m);
    fma_mm_nt(Kt, zeros, tmp3, tmp2, n, m, m);
    spdinv_UUt_kernel(S, tmp2, m);
    s_scalar_multiply(S, -1.0f, m*m);
}

void riccati_solve_hybrid_time_invariant(struct riccatiws* ws) {
    enable_ftz_daz();

    u64 N = ws->N;
    u64 n = ws->n;
    u64 m = ws->m;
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
        fma_mm_nt(tmp1, zeros, At, Q + t*n*n, n, n, n);
        fma_mm_nt(tmp2, zeros, Bt, Q + t*n*n, m, n, n);
        fma_mm_nt(tmp3, R + t*m*m, tmp2, Bt, m, m, n);
        s_zero(S + t*m*m, m*m);
        cholesky(S + t*m*m, tmp3, m);
        fma_mm_nt(tmp3, zeros, tmp1, Bt, n, m, n);
        trsm_right_lower_t(tmp3, tmp3, S + t*m*m, n, m);
        fma_mm_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, tmp1, At, n, n, n);
        synrk_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, tmp3, n, m);
        transpose(tmp2, Q + (t-1)*n*n, n, n);
        s_axpy(tmp2, Q + (t-1)*n*n, 0.5, 0.5, n*n);
        
        materialize_identity(tmp2, m);
        trsm_right_lower_t(tmp2, tmp2, S + t*m*m, m, m);
        s_scalar_multiply(tmp2, -1.0f, m*m);
        fma_mm_nt(Kt + t*n*m, zeros, tmp3, tmp2, n, m, m);
        spdinv_UUt_kernel(S + t*m*m, tmp2, m);
        s_scalar_multiply(S + t*m*m, -1.0f, m*m);
    }

    fma_mm_nt(tmp1, zeros, At, Q, n, n, n);
    fma_mm_nt(tmp2, zeros, Bt, Q, m, n, n);
    fma_mm_nt(tmp3, R, tmp2, Bt, m, m, n);
    s_zero(S, m*m);
    cholesky(S, tmp3, m);
    fma_mm_nt(tmp3, zeros, tmp1, Bt, n, m, n);
    trsm_right_lower_t(tmp3, tmp3, S, n, m);
    
    materialize_identity(tmp2, m);
    trsm_right_lower_t(tmp2, tmp2, S, m, m);
    s_scalar_multiply(tmp2, -1.0f, m*m);
    fma_mm_nt(Kt, zeros, tmp3, tmp2, n, m, m);
    spdinv_UUt_kernel(S, tmp2, m);
    s_scalar_multiply(S, -1.0f, m*m);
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

    s_zero(tmp4, n*n);
    cholesky(tmp4, Q + (N-1)*n*n, n);
    patch_chol_diag(tmp4, n);
    for (i32 t = N-1; t>=1; t--) {
        trmm_right_lower(tmp1, Bt + t*n*m, tmp4, m, n);
        trmm_right_lower(tmp2, At + t*n*n, tmp4, n, n);
        syrk_nt(tmp3, R + t*m*m, tmp1, m, n);
        s_zero(Lam + t*m*m, m*m);
        cholesky(Lam + t*m*m, tmp3, m);

        fma_mm_nt(L + t*n*m, zeros, tmp2, tmp1, n, m, n);
        trsm_right_lower_t(L + t*n*m, L + t*n*m, Lam + t*m*m, n, m);
        syrk_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, tmp2, n, n);
        synrk_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, L + t*n*m, n, m);
        s_zero(tmp4, n*n);
        cholesky(tmp4, Q + (t-1)*n*n, n);
        patch_chol_diag(tmp4, n);
    }

    trmm_right_lower(tmp1, Bt, tmp4, m, n);
    trmm_right_lower(tmp2, At, tmp4, n, n);
    syrk_nt(tmp3, R, tmp1, m, n);
    s_zero(Lam, m*m);
    cholesky(Lam, tmp3, m);

    fma_mm_nt(L, zeros, tmp2, tmp1, n, m, n);
    trsm_right_lower_t(L, L, Lam, n, m);
}

void riccati_solve_sqrt_time_invariant(struct riccatiws* ws) {
    enable_ftz_daz();

    u64 N = ws->N;
    u64 n = ws->n;
    u64 m = ws->m;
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

    s_zero(tmp4, n*n);
    cholesky(tmp4, Q + (N-1)*n*n, n);
    patch_chol_diag(tmp4, n);
    for (i32 t = N-1; t>=1; t--) {
        trmm_right_lower(tmp1, Bt, tmp4, m, n);
        trmm_right_lower(tmp2, At, tmp4, n, n);
        syrk_nt(tmp3, R + t*m*m, tmp1, m, n);
        s_zero(Lam + t*m*m, m*m);
        cholesky(Lam + t*m*m, tmp3, m);

        fma_mm_nt(L + t*n*m, zeros, tmp2, tmp1, n, m, n);
        trsm_right_lower_t(L + t*n*m, L + t*n*m, Lam + t*m*m, n, m);
        syrk_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, tmp2, n, n);
        synrk_nt(Q + (t-1)*n*n, Q + (t-1)*n*n, L + t*n*m, n, m);
        s_zero(tmp4, n*n);
        cholesky(tmp4, Q + (t-1)*n*n, n);
        patch_chol_diag(tmp4, n);
    }

    trmm_right_lower(tmp1, Bt, tmp4, m, n);
    trmm_right_lower(tmp2, At, tmp4, n, n);
    syrk_nt(tmp3, R, tmp1, m, n);
    s_zero(Lam, m*m);
    cholesky(Lam, tmp3, m);

    fma_mm_nt(L, zeros, tmp2, tmp1, n, m, n);
    trsm_right_lower_t(L, L, Lam, n, m);
}
