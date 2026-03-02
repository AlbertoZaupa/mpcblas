#ifndef SYRK_H
#define SYRK_H

#include <defs.h>

// Compute dst = B - A*A' for TH=16 tiled fp32 matrices.
// A is n x k, B and dst are n x n.
// Assumptions: n is multiple of 16, k is multiple of 4.
void s_synrk_nt_16x4_th16(f32* dst, f32* B, f32* A, u64 n, u64 k);

// Compute dst = B + A*A' for TH=16 tiled fp32 matrices.
// A is n x k, B and dst are n x n.
// Assumptions: n is multiple of 16, k is multiple of 4.
void s_syrk_nt_16x4_th16(f32* dst, f32* B, f32* A, u64 n, u64 k);

#endif
