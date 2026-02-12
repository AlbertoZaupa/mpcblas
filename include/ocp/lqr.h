#ifndef LQR_H
#define LQR_H

#include <ocp/common.h>

struct lqrws_packed {
    mempool pool;
    u64 n;
    u64 m;
    u64 N;
    f32* xu;
    f32* qr;
    f32* AB;
    f32* KF;
    f32* SB;
    f32* K;
    f32* tmp;
    f32* zeros;
};

struct lqrws {
    mempool pool;
    u64 n;
    u64 m;
    u64 N;
    f32* x;
    f32* u;
    f32* q;
    f32* r;
    f32* A;
    f32* B;
    f32* Bt;
    f32* Ft;
    f32* Kt;
    f32* K;
    f32* S;
    f32* tmp;
    f32* zeros;
};

void init_lqrws(struct lqrws *ws, f32* A, f32* B,
                f32* Ft, f32* Kt, f32* Bt, f32* K,
                f32* S, f32* q, f32* r, f32* x0,
                u64 n, u64 m, u64 N);
void lqrws_dealloc(struct lqrws* ws);
void init_lqrws_packed(struct lqrws_packed *ws, f32* AB, f32* KF,
                       f32* SB, f32* K, f32* q, f32* r,
                       f32* x0, u64 n, u64 m, u64 N);
void lqrws_packed_dealloc(struct lqrws_packed* ws);
void lqrsolve(struct lqrws *ws);
void lqrsolve_packed(struct lqrws_packed *ws);

#endif LQR_H