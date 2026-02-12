#include <linalg.h>
#include <misc.h>
#include <ocp/riccati.h>

static inline void matrix_fma_nt_16x16_th16(
    f32* dst,
    f32* init,
    f32* A,
    f32* B,
    u64 n,
    u64 m,
    u64 k)
{
    memcpy_64(dst, init, n * m);
    fma_mm_nt_16x4_th16(dst, A, B, n, m, k);
}

void init_riccati_ws(struct riccatiws* ws, f32* A, f32* B,
                    f32* Q, f32* R, u64 n, u64 m, u64 N)
{
    ws->N = N;
    ws->n = n;
    ws->m = m;
    u64 n_f32s = 4 * N * n * m + // B, Bt, D, K
        2 * N * n * n + // Ft, Q
        2 * N * m * m + // S, R
        4 * n * n; // tmp1, tmp2, tmp3, zeros
    mempool_init(&ws->pool, n_f32s << 2, 1);

    ws->Ft = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*n*sizeof(f32));
    ws->Bt = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*m*sizeof(f32));
    ws->B = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*m*sizeof(f32));
    ws->S = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*m*m*sizeof(f32));
    ws->D = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*m*sizeof(f32));
    ws->Kt = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*m*sizeof(f32));
    ws->Q = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*n*sizeof(f32));
    ws->R = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*m*m*sizeof(f32));
    ws->tmp1 = (f32*) mempool_alloc_64B_aligned(&ws->pool, n*n*sizeof(f32));
    ws->tmp2 = (f32*) mempool_alloc_64B_aligned(&ws->pool, n*n*sizeof(f32));
    ws->tmp3 = (f32*) mempool_alloc_64B_aligned(&ws->pool, n*n*sizeof(f32));
    ws->zeros = (f32*) mempool_alloc_64B_aligned(&ws->pool, n*n*sizeof(f32));
    
    for (u64 t=0; t < N; ++t)
        transpose_th16(ws->Ft + t*n*n, A + t*n*n, n, n);
    memcpy_64(ws->B, B, N*n*m);
    for (u64 t=0; t<N; ++t)
        transpose_th16(ws->Bt + t*n*m, B + t*n*m, n, m);
    memcpy_64(ws->Q, Q, N*n*n);
    memcpy_64(ws->R, R, N*m*m);
}

void riccati_ws_dealloc(struct riccatiws* ws) {
    mempool_free(&ws->pool); 
}

void riccati_solve(struct riccatiws* ws) {
    u64 n = ws->n;
    u64 m = ws->m;
    u64 N = ws->N;
    f32* Bt = ws->Bt;
    f32* B = ws->B;
    f32* Ft = ws->Ft;
    f32* S = ws->S;
    f32* D = ws->D;
    f32* Kt = ws->Kt;
    f32* tmp1 = ws->tmp1;
    f32* tmp2 = ws->tmp2;
    f32* tmp3 = ws->tmp3;
    f32* zeros = ws->zeros;
    f32* R = ws->R;
    f32* Q = ws->Q;

    for (i64 t = N-1; t>=1; t--) {
        matrix_fma_nt_16x16_th16(tmp1, zeros, Bt + t*n*m, Q + t*n*n, m, n, n);
        matrix_fma_nt_16x16_th16(tmp2, zeros, Ft + t*n*n, Q + t*n*n, n, n, n);
        matrix_fma_nt_16x16_th16(tmp3, R + t*m*m, tmp1, Bt + t*n*m, m, n, m);
        spdinv_th16(S + t*m*m, tmp3, m);
        scalar_multiply_64(S + t*m*m, -1.0f, m*m);
        matrix_fma_nt_16x16_th16(D + t*n*m, zeros, S + t*m*m, B + t*n*m, m, m, n);
        matrix_fma_nt_16x16_th16(Kt + t*n*m, zeros, tmp2, D + t*n*m, n, n, m);
        matrix_fma_nt_16x16_th16(Ft + t*n*n, Ft + t*n*n, Kt + t*n*m, B + t*n*m, n, m, n);
        matrix_fma_nt_16x16_th16(Q + (t-1)*n*n, Q + (t-1)*n*n, tmp2, Ft + t*n*n, n, n, n);
        transpose_th16(tmp2, Q + (t-1)*n*n, n, n);
        axpy_32(tmp2, Q + (t-1)*n*n, 0.5, 0.5, n*n);
    }

    matrix_fma_nt_16x16_th16(tmp1, zeros, Bt, Q, m, n, n);
    matrix_fma_nt_16x16_th16(tmp2, zeros, Ft, Q, n, n, n);
    matrix_fma_nt_16x16_th16(tmp3, R, tmp1, Bt, m, n, m);
    spdinv_th16(S, tmp3, m);
    scalar_multiply_64(S, -1.0f, m*m);
    matrix_fma_nt_16x16_th16(D, zeros, S, B, m, m, n);
    matrix_fma_nt_16x16_th16(Kt, zeros, tmp2, D, n, n, m);
}