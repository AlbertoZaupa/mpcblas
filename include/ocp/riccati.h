#ifndef RICCATI_H
#define RICCATI_H

#include <ocp/common.h>

#ifdef __cplusplus
extern "C" {
#endif

struct riccatiws {
    mempool pool;
    u64 n; 
    u64 m;
    u64 N;
    f32* Bt;
    f32* B;
    f32* Ft;
    f32* Kt;
    f32* S;
    f32* R;
    f32* Q;
    f32* P;
    f32* tmp1;
    f32* tmp2;
    f32* tmp3;
    f32* tmp4;
    f32* zeros;
};


void init_riccati_ws(struct riccatiws* ws, f32* A, f32* B,
                    f32* Q, f32* R, u64 n, u64 m, u64 N);
void riccati_ws_dealloc(struct riccatiws* ws);
void riccati_solve_inv(struct riccatiws* ws);
void riccati_solve_inv_time_invariant(struct riccatiws* ws);
void riccati_solve_chol(struct riccatiws* ws);
void riccati_solve_chol_time_invariant(struct riccatiws* ws);
void riccati_solve_hybrid(struct riccatiws* ws);
void riccati_solve_hybrid_time_invariant(struct riccatiws* ws);
void riccati_solve_sqrt(struct riccatiws* ws);
void riccati_solve_sqrt_time_invariant(struct riccatiws* ws);

#ifdef __cplusplus
}
#endif

#endif
