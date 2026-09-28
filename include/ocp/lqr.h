#ifndef LQR_H
#define LQR_H

#include <ocp/common.h>

#ifdef __cplusplus
extern "C" {
#endif

struct lqrws {
    mempool pool;
    u64 n;
    u64 m;
    u64 N;
    f32* x;
    f32* u;
    f32* q;
    f32* r;
    f32* B;
    f32* Ft;
    f32* Kt;
    f32* S;
    f32* tmp;
    f32* zeros;
};

void init_lqrws(struct lqrws *ws, f32* B,
                f32* Ft, f32* Kt, f32* S, 
                f32* q, f32* r, f32* x0,
                u64 n, u64 m, u64 N);
// Set transposed_B when B is supplied as a tiled m x n matrix.
void init_lqrws_layout(struct lqrws *ws, f32* B,
                       f32* Ft, f32* Kt, f32* S,
                       f32* q, f32* r, f32* x0,
                       u64 n, u64 m, u64 N, u64 transposed_B);
void lqrws_dealloc(struct lqrws* ws);
void lqrsolve_inv(struct lqrws *ws);
void lqrsolve_inv_time_invariant(struct lqrws *ws);
void lqrsolve_hybrid(struct lqrws *ws);
void lqrsolve_hybrid_time_invariant(struct lqrws *ws);
void lqrsolve_chol(struct lqrws *ws);
void lqrsolve_chol_time_invariant(struct lqrws *ws);

#ifdef __cplusplus
}
#endif

#endif
