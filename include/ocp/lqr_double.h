#ifndef LQR_DOUBLE_H
#define LQR_DOUBLE_H

#include <ocp/common.h>

#ifdef __cplusplus
extern "C" {
#endif

struct d_lqrws {
    mempool pool;
    u64 n, m, N;
    f64 *x, *u, *q, *r, *B, *Ft, *Kt, *S, *tmp, *zeros;
};

void d_init_lqrws(struct d_lqrws* ws, f64* B, f64* Ft, f64* Kt, f64* S,
                  f64* q, f64* r, f64* x0, u64 n, u64 m, u64 N);
// Set transposed_B when B is supplied as a tiled m x n matrix.
void d_init_lqrws_layout(struct d_lqrws* ws, f64* B, f64* Ft, f64* Kt, f64* S,
                         f64* q, f64* r, f64* x0, u64 n, u64 m, u64 N,
                         u64 transposed_B);
void d_lqrws_dealloc(struct d_lqrws* ws);
void d_lqrsolve_inv(struct d_lqrws* ws);
void d_lqrsolve_inv_time_invariant(struct d_lqrws* ws);
void d_lqrsolve_hybrid(struct d_lqrws* ws);
void d_lqrsolve_hybrid_time_invariant(struct d_lqrws* ws);
void d_lqrsolve_chol(struct d_lqrws* ws);
void d_lqrsolve_chol_time_invariant(struct d_lqrws* ws);

#ifdef __cplusplus
}
#endif

#endif
