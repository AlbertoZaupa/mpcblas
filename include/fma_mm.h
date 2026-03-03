#ifndef FMA_MM_H
#define FMA_MM_H

#include <defs.h>

void s_fma_mm_nt_8x8_th8(f32* dst, f32* C, f32* A, f32* B, u64 n, u64 m, u64 k);
void s_fma_mm_nt_16x4_th16(f32* dst, f32* C, f32* A, f32* B, u64 n, u64 m, u64 k);
void d_fma_mm_nt_8x4_th8(f64* dst, f64* C, f64* A, f64* B, u64 n, u64 m, u64 k);

#endif
