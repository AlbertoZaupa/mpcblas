#ifndef RICCATI_DOUBLE_H
#define RICCATI_DOUBLE_H

#include <ocp/common.h>

#ifdef __cplusplus
extern "C" {
#endif

struct d_riccatiws {
    mempool pool;
    u64 n, m, N;
    f64 *Bt, *B, *Ft, *Kt, *S, *R, *Q, *P;
    f64 *tmp1, *tmp2, *tmp3, *tmp4, *zeros;
};

void d_init_riccati_ws(struct d_riccatiws* ws, f64* A, f64* B,
                       f64* Q, f64* R, u64 n, u64 m, u64 N);
void d_riccati_ws_dealloc(struct d_riccatiws* ws);
void d_riccati_solve_inv(struct d_riccatiws* ws);
void d_riccati_solve_inv_time_invariant(struct d_riccatiws* ws);
void d_riccati_solve_chol(struct d_riccatiws* ws);
void d_riccati_solve_chol_time_invariant(struct d_riccatiws* ws);
void d_riccati_solve_hybrid(struct d_riccatiws* ws);
void d_riccati_solve_hybrid_time_invariant(struct d_riccatiws* ws);
void d_riccati_solve_sqrt(struct d_riccatiws* ws);
void d_riccati_solve_sqrt_time_invariant(struct d_riccatiws* ws);

#ifdef __cplusplus
}
#endif

#endif
