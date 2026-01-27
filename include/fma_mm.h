#ifndef FMA_MM_H
#define FMA_MM_H

#include <defs.h>
void fma_mm_nt_baseline(f32* C, f32* A, f32* B, u64 n, u64 m, u64 k);
void fma_mm_nt(f32* C, f32* A, f32* B, u64 n, u64 m, u64 k);

#endif