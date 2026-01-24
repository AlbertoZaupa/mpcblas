#ifndef COMMON_H
#define COMMON_H

#include <stdlib.h>
#include <defs.h>

f64 CLOCK_RATE = 5.29;
f32 tol = 1e-4;

#ifdef __cplusplus
extern "C" {
#endif
void fma_mv_rpm_baseline(f32* y, f32* A, f32* x, u32 n);
void fma_mv_cpm_baseline(f32* y, f32* A, f32* x, u32 n);
void fma_mm_nt_baseline(f32* C, f32* A, f32* B, u32 n, u32 m, u32 k);
void fma_mv_rpm(f32* y, f32* A, f32* x, u32 n);
void fma_mv_cpm(f32* y, f32* A, f32* x, u32 n);
void fma_mm_nt(f32* C, f32* A, f32* B, u32 n, u32 m, u32 k);
f32 myabs(f32 a) {return a > 0 ? a : -a;}
u32 equal_within_tol(f32* x, f32* y, u32 size) {
    for (u32 i=0; i<size; i++) {
        if (myabs(x[i] - y[i]) > tol) return 0;
    }
    return 1;
}
#ifdef __cplusplus
}
#endif

#endif