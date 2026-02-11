#ifndef FMA_MM_H
#define FMA_MM_H

#include <defs.h>

// Baseline with configurable tile height
void fma_mm_nt_baseline(f32* C, f32* A, f32* B, u64 n, u64 m, u64 k, u64 TH);

// TH=8 kernels (original tile height)
void fma_mm_nt_8x8_th8(f32* C, f32* A, f32* B, u64 n, u64 m, u64 k);
void fma_mm_nt_16x4_th16(f32* C, f32* A, f32* B, u64 n, u64 m, u64 k);

#endif