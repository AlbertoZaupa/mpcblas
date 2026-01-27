#ifndef FMA_MV
#define FMA_MV

#include <defs.h>
void fma_mv_rpm_baseline(f32* y, f32* A, f32* x, u64 n);
void fma_mv_cpm_baseline(f32* y, f32* A, f32* x, u64 n);
void fma_mv_rpm(f32* y, f32* A, f32* x, u64 n);
void fma_mv_cpm(f32* y, f32* A, f32* x, u64 n);

#endif