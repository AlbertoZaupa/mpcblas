#ifndef UTILS_H
#define UTILS_H

#include <defs.h>

f32 tol = 1e-4;

#ifdef __cplusplus
extern "C" {
#endif

f32 myabs(f32 a) {return a > 0 ? a : -a;}
u64 equal_within_tol(f32* x, f32* y, u64 size) {
    for (u64 i=0; i<size; i++) {
        if (myabs(x[i] - y[i]) > tol) return 0;
    }
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif