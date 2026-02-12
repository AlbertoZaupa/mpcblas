#include <linalg.h>
#include <misc.h>
#include <ocp/lqr.h>

void init_lqrws(struct lqrws *ws, f32* A, f32* B,
                f32* Ft, f32* Kt, f32* S, 
                f32* q, f32* r, f32* x0,
                u64 n, u64 m, u64 N)
{
    ws->n = n;
    ws->m = m;
    ws->N = N;

    u64 n_floats = N*(n*n + n*m) + // AB
        N*(n*n + n*m) + // KF
        N*n*m + // K
        N*n*m + // Bt
        N*m*m + // S
        N*m + (N+1)*n + // xu
        N*m + (N+1)*n + // qr
        n + // tmp
        n;   // zeros 
    mempool_init(&ws->pool, n_floats << 2, 1);
    ws->A = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*n*sizeof(f32));
    ws->B = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*m*sizeof(f32));
    ws->Ft = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*n*sizeof(f32));
    ws->Kt = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*m*sizeof(f32));
    ws->K = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*m*sizeof(f32));
    ws->Bt = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*n*m*sizeof(f32));
    ws->S = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*m*m*sizeof(f32));
    ws->x = (f32*) mempool_alloc_64B_aligned(&ws->pool, (N+1)*n*sizeof(f32));
    ws->u = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*m*sizeof(f32));
    ws->q = (f32*) mempool_alloc_64B_aligned(&ws->pool, (N*n+n)*sizeof(f32));
    ws->r = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*m*sizeof(f32));
    ws->tmp = (f32*) mempool_alloc_64B_aligned(&ws->pool, n*sizeof(f32));
    ws->zeros = (f32*) mempool_alloc_64B_aligned(&ws->pool, n*sizeof(f32));

    memcpy_64(ws->A, A, N*n*n);
    memcpy_64(ws->B, B, N*n*m);
    memcpy_64(ws->Ft, Ft, N*n*n);
    memcpy_64(ws->Kt, Kt, N*n*m);
    for (u64 i=0; i<N; ++i) transpose_th16(ws->K + i*n*m, Kt + i*n*m, n, m);
    for (u64 i=0; i<N; ++i) transpose_th16(ws->Bt + i*n*m, B + i*n*m, n, m);
    memcpy_64(ws->S, S, N*m*m);
    for (u64 i=0; i<n; i++) ws->x[i] = x0[i];
    memcpy_64(ws->q, q, N*n+n);
    memcpy_64(ws->r, r, N*m);
}

void lqrws_dealloc(struct lqrws* ws) {
    mempool_free(&ws->pool);
}

// void lqrsolve(struct lqrws *ws) {
//     u64 n = ws->n;
//     u64 m = ws->m;
//     u64 N = ws->N;
//     f32* x = ws->x;
//     f32* u = ws->u;
//     f32* q = ws->q;
//     f32* r = ws->r;
//     f32* A = ws->A;
//     f32* B = ws->B;
//     f32* Ft = ws->Ft;
//     f32* Kt = ws->Kt;
//     f32* K = ws->K;
//     f32* Bt = ws->Bt;
//     f32* S = ws->S;
//     f32* tmp = ws->tmp;
//     f32* zeros = ws->zeros;

//     u64 idx_m = (N-1)*m;
//     u64 idx_n = (N-1)*n;
//     u64 idx_nm = (N-1)*n*m;
//     u64 idx_mm = (N-1)*m*m;
//     u64 idx_nn = (N-1)*n*n;
//     for (i32 t=N-1; t>0; t--) {
//         fma_mv_n_th16_r32(tmp, r + idx_m, Bt + idx_nm, q + idx_n+n, m, n);
//         fma_mv_n_th16_r32(u + idx_m, zeros, S + idx_mm, tmp, m, m);
//         fma_mv_n_th16_r32(q + idx_n, q + idx_n, Kt + idx_nm, r + idx_m, n, m);
//         fma_mv_n_th16_r32(q + idx_n, q + idx_n, Ft + idx_nn, q + idx_n+n, n, n);
        
//         idx_m -= m;
//         idx_n -= n;
//         idx_nm -= n*m;
//         idx_nn -= n*n;
//         idx_mm -= m*m;
//     } 
//     fma_mv_n_th16_r32(tmp, r, Bt, q + n, m, n);
//     fma_mv_n_th16_r32(u, zeros, S, tmp, m, m);

//     for (u64 t=0; t<N; t++) {
//         fma_mv_n_th16_r32(u + idx_m, u + idx_m, K + idx_nm, x + idx_n, m, n);
//         fma_mv_n_th16_r32(x + idx_n+n, zeros, A + idx_nn, x + idx_n, n, n);
//         fma_mv_n_th16_r32(x + idx_n+n, x + idx_n+n, B + idx_nm, u + idx_m, n, m);

//         idx_m += m;
//         idx_n += n;
//         idx_nm += n*m;
//         idx_mm += m*m;
//         idx_nn += n*n;
//     }
// }

void lqrsolve(struct lqrws *ws) {
    u64 n = ws->n;
    u64 m = ws->m;
    u64 N = ws->N;
    f32* x = ws->x;
    f32* u = ws->u;
    f32* q = ws->q;
    f32* r = ws->r;
    f32* A = ws->A;
    f32* B = ws->B;
    f32* Ft = ws->Ft;
    f32* Kt = ws->Kt;
    f32* K = ws->K;
    f32* Bt = ws->Bt;
    f32* S = ws->S;
    f32* tmp = ws->tmp;
    f32* zeros = ws->zeros;

    u64 idx_m = (N-1)*m;
    u64 idx_n = (N-1)*n;
    u64 idx_nm = (N-1)*n*m;
    u64 idx_mm = (N-1)*m*m;
    u64 idx_nn = (N-1)*n*n;
    for (i32 t=N-1; t>0; t--) {
        fma_mv_t_th16(tmp, r + idx_m, B + idx_nm, q + idx_n+n, m, n);
        fma_mv_n_th16_r32(u + idx_m, zeros, S + idx_mm, tmp, m, m);
        fma_mv_n_th16_r32(x + idx_n + n, zeros, B + idx_nm, u + idx_m, n, m);
        fma_mv_t_th16(q + idx_n, q + idx_n, K + idx_nm, r + idx_m, n, m);
        fma_mv_n_th16_r32(q + idx_n, q + idx_n, Ft + idx_nn, q + idx_n+n, n, n);
        
        idx_m -= m;
        idx_n -= n;
        idx_nm -= n*m;
        idx_nn -= n*n;
        idx_mm -= m*m;
    } 
    fma_mv_t_th16(tmp, r, B, q + n, m, n);
    fma_mv_n_th16_r32(u, zeros, S, tmp, m, m);
    fma_mv_n_th16_r32(x + n, zeros, B, u, n, m);

    for (u64 t=0; t<N; t++) {
        fma_mv_t_th16(x + idx_n+n, x + idx_n+n, Ft + idx_nn, x + idx_n, n, n);
        fma_mv_n_th16_r32(u + idx_m, u + idx_m, K + idx_nm, x + idx_n, m, n);

        idx_m += m;
        idx_n += n;
        idx_nm += n*m;
        idx_nn += n*n;
    }
}