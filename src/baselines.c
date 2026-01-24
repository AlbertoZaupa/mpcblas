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

void fma_mm_nt_baseline(f32* C, f32* A, f32* B, u32 n, u32 m, u32 k) {
    for (u32 i=0; i<n; i+= 8)
        for (u32 j=0; j<m; j+=8)
            for (u32 l=0; l<k; l++)
                for (u32 iB=0; iB<8; iB++)
                    for (u32 iA=0; iA<8; iA++) 
                        C[i*m + j*8 + iB*8 + iA] += A[i*k + l*8 + iA] * B[j*k + l*8 + iB];
}