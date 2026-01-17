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
void fma_mv_rpm(f32* y, f32* A, f32* x, u32 n);
void fma_mv_cpm(f32* y, f32* A, f32* x, u32 n);
f32 myabs(f32 a) {return a > 0 ? a : -a;}
#ifdef __cplusplus
}
#endif

#endif