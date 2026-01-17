#include <defs.h>

void fma_mv_rpm_baseline(f32* y, f32* A, f32* x, u32 n) {
    for (u32 ix=0; ix<n; ix+=8) {
        for (u32 i=0; i<n; i++) 
            for (u32 j=0; j<8; j++)
                y[i] += A[ix*n + 8*i + j] * x[ix + j];
    }
}

void fma_mv_cpm_baseline(f32* y, f32* A, f32* x, u32 n) {
    for (u32 iy=0; iy<n; iy+=64) {
        for (u32 j=0; j<n; j++)
            for (u32 i=0; i<64; i++)
                y[i] += A[iy*n + j*64 + i] * x[j];
    }
}