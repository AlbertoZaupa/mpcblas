#ifndef TRMM_H
#define TRMM_H

#include <defs.h>

// Compute dst = A * L for TH=16 tiled fp32 matrices.
// A is n x k (dense), L is k x k lower triangular, dst is n x k.
// Assumptions: n and k are multiples of 16.
void s_trmm_right_lower_16x4_th16(f32* dst, f32* A, f32* L, u64 n, u64 k);

#endif
