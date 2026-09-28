#include <linalg.h>
#include <misc.h>
#include <ocp/lqr.h>
#include "stride.h"
#ifndef OCP_TH
#define OCP_TH 16
#endif

void init_lqrws_layout(struct lqrws *ws, f32* B,
                f32* Ft, f32* Kt, f32* S, 
                f32* q, f32* r, f32* x0,
                u64 n, u64 m, u64 N, u64 transposed_B)
{
    ws->n = n;
    ws->m = m;
    ws->N = N;
    u64 M = n > m ? n : m;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    u64 bstride = transposed_B ? ocp_matrix_elems(m, n, OCP_TH) : nm;

    u64 n_elems = N*(nn + bstride) + // FtB
        N*nm + // Kt
        N*mm + // S
        N*m + (N+1)*n + // xu
        N*m + (N+1)*n + // qr
        M + // tmp
        M;   // zeros
    mempool_init(&ws->pool, n_elems * sizeof(f32) + 10 * 64, 1);
    ws->B = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*bstride*sizeof(f32));
    ws->Ft = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*nn*sizeof(f32));
    ws->Kt = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*nm*sizeof(f32));
    ws->S = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*mm*sizeof(f32));
    ws->x = (f32*) mempool_alloc_64B_aligned(&ws->pool, (N+1)*n*sizeof(f32));
    ws->u = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*m*sizeof(f32));
    ws->q = (f32*) mempool_alloc_64B_aligned(&ws->pool, (N*n+n)*sizeof(f32));
    ws->r = (f32*) mempool_alloc_64B_aligned(&ws->pool, N*m*sizeof(f32));
    ws->tmp = (f32*) mempool_alloc_64B_aligned(&ws->pool, M*sizeof(f32));
    ws->zeros = (f32*) mempool_alloc_64B_aligned(&ws->pool, M*sizeof(f32));

    s_memcpy(ws->B, B, N*bstride);
    s_memcpy(ws->Ft, Ft, N*nn);
    s_memcpy(ws->Kt, Kt, N*nm);
    s_memcpy(ws->S, S, N*mm);
    for (u64 i=0; i<n; i++) ws->x[i] = x0[i];
    s_memcpy(ws->q, q, N*n+n);
    s_memcpy(ws->r, r, N*m);
}

void init_lqrws(struct lqrws *ws, f32* B, f32* Ft, f32* Kt, f32* S,
                f32* q, f32* r, f32* x0, u64 n, u64 m, u64 N) {
    init_lqrws_layout(ws, B, Ft, Kt, S, q, r, x0, n, m, N, 0);
}

void lqrws_dealloc(struct lqrws* ws) {
    mempool_free(&ws->pool);
}


/*
For an LQ problem minimizing:
sum(
    k=0,...,N-1:
    0.5 x[k]' Q[k] x[k] + q[k]' x[k] + 0.5 u[k]' R[k] u[k] + r[k]' u[k]
)
+ 0.5 x[N]' Q[N] x[N] + q[N]' x[N]

under the dyamics:
x[k+1] = A[k] x[k] + B[k] u[k]

the solution is given by:
l[k] = S[k] (r[k] + B[k]' p[k+1])
p[k] = q[k] + Ft[k]p[k+1] + K[k]' r[k]

u[k] = K[k] x[k] + l[k]
x[k+1] = A[k] x[k] + B[k] u[k]

here we rewrite x[k+1] = Ft[k]' x[k] + B[k] l[k].
*/
void lqrsolve_inv(struct lqrws *ws) {
    u64 n = ws->n;
    u64 m = ws->m;
    u64 N = ws->N;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    u64 bstride = nm;
    f32* x = ws->x;
    f32* u = ws->u;
    f32* q = ws->q;
    f32* r = ws->r;
    f32* B = ws->B;
    f32* Ft = ws->Ft;
    f32* Kt = ws->Kt;
    f32* S = ws->S;
    f32* tmp = ws->tmp;
    f32* zeros = ws->zeros;

    u64 idx_m = (N-1)*m;
    u64 idx_n = (N-1)*n;
    u64 idx_nm = (N-1)*nm;
    u64 idx_b = (N-1)*bstride;
    u64 idx_mm = (N-1)*mm;
    u64 idx_nn = (N-1)*nn;
    for (i32 t=N-1; t>0; t--) {
        fma_mv_t(tmp, r + idx_m, B + idx_b, q + idx_n+n, n, m);
        fma_mv_n(u + idx_m, zeros, S + idx_mm, tmp, m, m);
        fma_mv_n(x + idx_n+n, zeros, B + idx_b, u + idx_m, n, m);
        fma_mv_n(q + idx_n, q + idx_n, Kt + idx_nm, r + idx_m, n, m);
        fma_mv_n(q + idx_n, q + idx_n, Ft + idx_nn, q + idx_n+n, n, n);
        
        idx_m -= m;
        idx_n -= n;
        idx_nm -= nm;
        idx_b -= bstride;
        idx_nn -= nn;
        idx_mm -= mm;
    } 
    fma_mv_t(tmp, r, B, q + n, n, m);
    fma_mv_n(u, zeros, S, tmp, m, m);
    fma_mv_n(x + n, zeros, B, u, n, m);

    for (u64 t=0; t<N; t++) {
        fma_mv_t(u + idx_m, u + idx_m, Kt + idx_nm, x + idx_n, n, m);
        fma_mv_t(x + idx_n+n, x + idx_n+n, Ft + idx_nn, x + idx_n, n, n);

        idx_m += m;
        idx_n += n;
        idx_nm += nm;
        idx_b += bstride;
        idx_nn += nn;
    }
}

void lqrsolve_inv_time_invariant(struct lqrws *ws) {
    u64 n = ws->n;
    u64 m = ws->m;
    u64 N = ws->N;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    u64 bstride = nm;
    f32* x = ws->x;
    f32* u = ws->u;
    f32* q = ws->q;
    f32* r = ws->r;
    f32* B = ws->B;
    f32* Ft = ws->Ft;
    f32* Kt = ws->Kt;
    f32* S = ws->S;
    f32* tmp = ws->tmp;
    f32* zeros = ws->zeros;

    u64 idx_m = (N-1)*m;
    u64 idx_n = (N-1)*n;
    u64 idx_nm = (N-1)*nm;
    u64 idx_b = (N-1)*bstride;
    u64 idx_mm = (N-1)*mm;
    u64 idx_nn = (N-1)*nn;
    for (i32 t=N-1; t>0; t--) {
        fma_mv_t(tmp, r + idx_m, B, q + idx_n+n, n, m);
        fma_mv_n(u + idx_m, zeros, S + idx_mm, tmp, m, m);
        fma_mv_n(x + idx_n+n, zeros, B, u + idx_m, n, m);
        fma_mv_n(q + idx_n, q + idx_n, Kt + idx_nm, r + idx_m, n, m);
        fma_mv_n(q + idx_n, q + idx_n, Ft + idx_nn, q + idx_n+n, n, n);
        
        idx_m -= m;
        idx_n -= n;
        idx_nm -= nm;
        idx_b -= bstride;
        idx_nn -= nn;
        idx_mm -= mm;
    } 
    fma_mv_t(tmp, r, B, q + n, n, m);
    fma_mv_n(u, zeros, S, tmp, m, m);
    fma_mv_n(x + n, zeros, B, u, n, m);

    for (u64 t=0; t<N; t++) {
        fma_mv_t(u + idx_m, u + idx_m, Kt + idx_nm, x + idx_n, n, m);
        fma_mv_t(x + idx_n+n, x + idx_n+n, Ft + idx_nn, x + idx_n, n, n);

        idx_m += m;
        idx_n += n;
        idx_nm += nm;
        idx_b += bstride;
        idx_nn += nn;
    }
}

/*
Here we rewrite the LQR recursion as:

l[k] = r[k] + B[k]' p[k+1]
p[k] = q[k] + A[k]' p[k+1] + K[k]' l[k]

u[k] = K[k] x[k] + S[k] l[k]
x[k+1] = A[k] x[k] + B[k] u[k]
*/
void lqrsolve_hybrid(struct lqrws *ws) {
    // We are reusing lqrws, so we rename some of 
    // it's fields.

    u64 n = ws->n;
    u64 m = ws->m;
    u64 N = ws->N;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    u64 bstride = ocp_matrix_elems(m, n, OCP_TH);
    f32* x = ws->x;
    f32* u = ws->u;
    f32* q = ws->q;
    f32* r = ws->r;
    f32* Bt = ws->B;
    f32* At = ws->Ft;
    f32* Kt = ws->Kt;
    f32* S = ws->S;
    f32* tmp = ws->tmp;
    f32* zeros = ws->zeros;

    u64 idx_m = (N-1)*m;
    u64 idx_n = (N-1)*n;
    u64 idx_nm = (N-1)*nm;
    u64 idx_b = (N-1)*bstride;
    u64 idx_mm = (N-1)*mm;
    u64 idx_nn = (N-1)*nn;
    for (i32 t=N-1; t>0; t--) {
        fma_mv_n(tmp, r + idx_m, Bt + idx_b, q + idx_n+n, m, n);
        fma_mv_n(u + idx_m, zeros, S + idx_mm, tmp, m, m);
        fma_mv_n(q + idx_n, q + idx_n, Kt + idx_nm, tmp, n, m);
        fma_mv_n(q + idx_n, q + idx_n, At + idx_nn, q + idx_n+n, n, n);
        
        idx_m -= m;
        idx_n -= n;
        idx_nm -= nm;
        idx_b -= bstride;
        idx_nn -= nn;
        idx_mm -= mm;
    } 
    fma_mv_n(tmp, r, Bt, q + n, m, n);
    fma_mv_n(u, zeros, S, tmp, m, m);

    for (u64 t=0; t<N; t++) {
        fma_mv_t(u + idx_m, u + idx_m, Kt + idx_nm, x + idx_n, n, m);
        fma_mv_t(x + idx_n+n, zeros, Bt + idx_b, u + idx_m, m, n);
        fma_mv_t(x + idx_n+n, x + idx_n+n, At + idx_nn, x + idx_n, n, n);

        idx_m += m;
        idx_n += n;
        idx_nm += nm;
        idx_b += bstride;
        idx_nn += nn;
    }
}

void lqrsolve_hybrid_time_invariant(struct lqrws *ws) {
    // We are reusing lqrws, so we rename some of 
    // it's fields.

    u64 n = ws->n;
    u64 m = ws->m;
    u64 N = ws->N;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    u64 bstride = ocp_matrix_elems(m, n, OCP_TH);
    f32* x = ws->x;
    f32* u = ws->u;
    f32* q = ws->q;
    f32* r = ws->r;
    f32* Bt = ws->B;
    f32* At = ws->Ft;
    f32* Kt = ws->Kt;
    f32* S = ws->S;
    f32* tmp = ws->tmp;
    f32* zeros = ws->zeros;

    u64 idx_m = (N-1)*m;
    u64 idx_n = (N-1)*n;
    u64 idx_nm = (N-1)*nm;
    u64 idx_b = (N-1)*bstride;
    u64 idx_mm = (N-1)*mm;
    u64 idx_nn = (N-1)*nn;
    for (i32 t=N-1; t>0; t--) {
        fma_mv_n(tmp, r + idx_m, Bt, q + idx_n+n, m, n);
        fma_mv_n(u + idx_m, zeros, S + idx_mm, tmp, m, m);
        fma_mv_n(q + idx_n, q + idx_n, Kt + idx_nm, tmp, n, m);
        fma_mv_n(q + idx_n, q + idx_n, At, q + idx_n+n, n, n);
        
        idx_m -= m;
        idx_n -= n;
        idx_nm -= nm;
        idx_b -= bstride;
        idx_nn -= nn;
        idx_mm -= mm;
    } 
    fma_mv_n(tmp, r, Bt, q + n, m, n);
    fma_mv_n(u, zeros, S, tmp, m, m);

    for (u64 t=0; t<N; t++) {
        fma_mv_t(u + idx_m, u + idx_m, Kt + idx_nm, x + idx_n, n, m);
        fma_mv_t(x + idx_n+n, zeros, Bt, u + idx_m, m, n);
        fma_mv_t(x + idx_n+n, x + idx_n+n, At, x + idx_n, n, n);

        idx_m += m;
        idx_n += n;
        idx_nm += nm;
        idx_b += bstride;
        idx_nn += nn;
    }
}

/*
l[t] = Lam[t]⁻1 (r[t] + B[t]' p[t+1])
p[t] = q[t] + A[t]' p[t+1] - L[t]' l[t]

u[t] = -(Lam[t]')⁻1 (L[t] x[t] + l[t])
x[t+1] = A[t] x[t] + B[t] u[t]
*/

void lqrsolve_chol(struct lqrws *ws) {
    // We are reusing lqrws, so we rename some of 
    // it's fields.

    u64 n = ws->n;
    u64 m = ws->m;
    u64 N = ws->N;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    u64 bstride = ocp_matrix_elems(m, n, OCP_TH);
    f32* x = ws->x;
    f32* u = ws->u;
    f32* q = ws->q;
    f32* r = ws->r;
    f32* Bt = ws->B;
    f32* At = ws->Ft;
    f32* Lt = ws->Kt;
    f32* Lam = ws->S;
    f32* tmp = ws->tmp;
    f32* zeros = ws->zeros;

    u32 idx_m = (N-1)*m;
    u32 idx_n = (N-1)*n;
    u64 idx_nm = (N-1)*nm;
    u64 idx_b = (N-1)*bstride;
    u64 idx_mm = (N-1)*mm;
    u64 idx_nn = (N-1)*nn;
    for (i32 t=N-1; t>0; t--) {
        fma_mv_n(tmp, r + idx_m, Bt + idx_b, q + idx_n + n, m, n);
        s_zero(u + idx_m, m);
        trsv_lower_n(tmp, u + idx_m, Lam + idx_mm, m);
        s_scalar_multiply(u + idx_m, -1.0f, m);
        fma_mv_n(q + idx_n, q + idx_n, Lt + idx_nm, u + idx_m, n, m);
        fma_mv_n(q + idx_n, q + idx_n, At + idx_nn, q + idx_n + n, n, n);
                
        idx_m -= m;
        idx_n -= n;
        idx_nm -= nm;
        idx_b -= bstride;
        idx_nn -= nn;
        idx_mm -= mm;
    } 
    fma_mv_n(tmp, r, Bt, q + n, m, n);
    s_zero(u, m);
    trsv_lower_n(tmp, u, Lam, m);
    s_scalar_multiply(u, -1.0f, m);

    for (u32 t=0; t<N; t++) {
        fma_mv_t(tmp, zeros, Lt + idx_nm, x + idx_n, n, m);
        s_axpy(u + idx_m, tmp, 1.0f, -1.0f, m);
        s_zero(u + idx_m, m);
        trsv_lower_t(tmp, u + idx_m, Lam + idx_mm, m);
        fma_mv_t(x + idx_n+n, zeros, Bt + idx_b, u + idx_m, m, n);
        fma_mv_t(x + idx_n+n, x + idx_n+n, At + idx_nn, x + idx_n, n, n);

        idx_mm += mm;
        idx_m += m;
        idx_n += n;
        idx_nm += nm;
        idx_b += bstride;
        idx_nn += nn;
    }
}

void lqrsolve_chol_time_invariant(struct lqrws *ws) {
    // We are reusing lqrws, so we rename some of 
    // it's fields.

    u64 n = ws->n;
    u64 m = ws->m;
    u64 N = ws->N;
    u64 nn = ocp_matrix_elems(n, n, OCP_TH);
    u64 nm = ocp_matrix_elems(n, m, OCP_TH);
    u64 mm = ocp_matrix_elems(m, m, OCP_TH);
    u64 bstride = ocp_matrix_elems(m, n, OCP_TH);
    f32* x = ws->x;
    f32* u = ws->u;
    f32* q = ws->q;
    f32* r = ws->r;
    f32* Bt = ws->B;
    f32* At = ws->Ft;
    f32* Lt = ws->Kt;
    f32* Lam = ws->S;
    f32* tmp = ws->tmp;
    f32* zeros = ws->zeros;

    u32 idx_m = (N-1)*m;
    u32 idx_n = (N-1)*n;
    u64 idx_nm = (N-1)*nm;
    u64 idx_b = (N-1)*bstride;
    u64 idx_mm = (N-1)*mm;
    u64 idx_nn = (N-1)*nn;
    for (i32 t=N-1; t>0; t--) {
        fma_mv_n(tmp, r + idx_m, Bt, q + idx_n + n, m, n);
        s_zero(u + idx_m, m);
        trsv_lower_n(tmp, u + idx_m, Lam + idx_mm, m);
        s_scalar_multiply(u + idx_m, -1.0f, m);
        fma_mv_n(q + idx_n, q + idx_n, Lt + idx_nm, u + idx_m, n, m);
        fma_mv_n(q + idx_n, q + idx_n, At, q + idx_n + n, n, n);
                
        idx_m -= m;
        idx_n -= n;
        idx_nm -= nm;
        idx_b -= bstride;
        idx_nn -= nn;
        idx_mm -= mm;
    } 
    fma_mv_n(tmp, r, Bt, q + n, m, n);
    s_zero(u, m);
    trsv_lower_n(tmp, u, Lam, m);
    s_scalar_multiply(u, -1.0f, m);

    for (u32 t=0; t<N; t++) {
        fma_mv_t(tmp, zeros, Lt + idx_nm, x + idx_n, n, m);
        s_axpy(u + idx_m, tmp, 1.0f, -1.0f, m);
        s_zero(u + idx_m, m);
        trsv_lower_t(tmp, u + idx_m, Lam + idx_mm, m);
        fma_mv_t(x + idx_n+n, zeros, Bt, u + idx_m, m, n);
        fma_mv_t(x + idx_n+n, x + idx_n+n, At, x + idx_n, n, n);

        idx_mm += mm;
        idx_m += m;
        idx_n += n;
        idx_nm += nm;
        idx_b += bstride;
        idx_nn += nn;
    }
}
