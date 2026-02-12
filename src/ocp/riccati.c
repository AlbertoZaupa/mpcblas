#include <linalg.h>
#include <misc.h>
#include <ocp/riccati.h>

void init_riccati_ws(struct riccatiws* ws, f32* A, f32* B,
                    f32* Q, f32* R, u32 n, u32 m, u32 N)
{
    ws->N = N;
    ws->n = n;
    ws->m = m;
    u64 n_f32s = 4 * N * n * m + // B, Bt, D, K
        2 * N * n * n + // Ft, Q
        2 * N * m * m + // S, R
        4 * n * n; // tmp1, tmp2, tmp3, zeros
    mempool_init(&ws->pool, n_f32s << 2, 1);

    ws->Ft = mempool_alloc_64B_aligned(&ws->pool, N*n*n);
    ws->Bt = mempool_alloc_64B_aligned(&ws->pool, N*n*m);
    ws->B = mempool_alloc_64B_aligned(&ws->pool, N*n*m);
    ws->S = mempool_alloc_64B_aligned(&ws->pool, N*m*m);
    ws->D = mempool_alloc_64B_aligned(&ws->pool, N*n*m);
    ws->Kt = mempool_alloc_64B_aligned(&ws->pool, N*n*m);
    ws->Q = mempool_alloc_64B_aligned(&ws->pool, N*n*n);
    ws->R = mempool_alloc_64B_aligned(&ws->pool, N*m*m);
    ws->tmp1 = mempool_alloc_64B_aligned(&ws->pool, n*n);
    ws->tmp2 = mempool_alloc_64B_aligned(&ws->pool, n*n);
    ws->tmp3 = mempool_alloc_64B_aligned(&ws->pool, n*n);
    ws->zeros = mempool_alloc_64B_aligned(&ws->pool, n*n);
    
    for (u32 t=0; t < N; ++t)
        transpose_th16(ws->Ft + t*n*n, A + t*n*n, n, n);
    memcpy_64(ws->B, B, N*n*m);
    for (u32 t=0; t<N; ++t)
        transpose_th16(ws->Bt + t*n*m, B + t*n*m, n, m);
    memcpy_64(ws->Q, Q, N*n*n);
    memcpy_64(ws->R, R, N*m*m);
}

void riccati_ws_dealloc(struct riccatiws* ws) {
    mempool_free(&ws->pool); 
}

void riccati_solve(struct riccatiws* ws) {
    u32 n = ws->n;
    u32 m = ws->m;
    u32 N = ws->N;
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

    for (i32 t = N-1; t>=1; t--) {
        matrix_fma_nt_16x16_th16(tmp1, zeros, Bt + t*n*m, Q + t*n*n, m, n, n);
        matrix_fma_nt_16x16_th16(tmp2, zeros, Ft + t*n*n, Q + t*n*n, n, n, n);
        matrix_fma_nt_16x16_th16(tmp3, R + t*m*m, tmp1, Bt + t*n*m, m, n, m);
        invpd_th16(S + t*m*m, tmp3, tmp1, m);
        scalar_multiply(S + t*m*m, m*m, -1.0);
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
    invpd_th16(S, tmp3, tmp1, m);
    scalar_multiply(S, m*m, -1);
    matrix_fma_nt_16x16_th16(D, zeros, S, B, m, m, n);
    matrix_fma_nt_16x16_th16(Kt, zeros, tmp2, D, n, n, m);
}