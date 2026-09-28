#ifndef FMA_MM_H
#define FMA_MM_H

#include <defs.h>

void s_fma_mm_nt_8x8_th8(f32* dst, f32* C, f32* A, f32* B, u64 n, u64 m, u64 k);
void s_fma_mm_nt_16x4_th16(f32* dst, f32* C, f32* A, f32* B, u64 n, u64 m, u64 k);
void d_fma_mm_nt_8x4_th8(f64* dst, f64* C, f64* A, f64* B, u64 n, u64 m, u64 k);

#if defined(__AVX2__) && defined(__linux__)
// AVX2 variants using 6+5+5 columns per 16-column group. Fast path requires
// n % TH == 0, m % 16 == 0, k > 0 and k % 4 == 0; otherwise use the baseline.
void d_fma_mm_nt_8x6_th8(f64* dst, f64* C, f64* A, f64* B, u64 n, u64 m, u64 k);
void s_fma_mm_nt_16x6_th16(f32* dst, f32* C, f32* A, f32* B, u64 n, u64 m, u64 k);
#endif

#endif
