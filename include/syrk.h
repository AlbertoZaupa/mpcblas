#ifndef SYRK_H
#define SYRK_H

#include <defs.h>

// Compute dst = B - A*A' for TH=16 tiled fp32 matrices.
// A is n x k, B and dst are n x n.
// Supports arbitrary n and k; aligned sizes use the full-tile fast path.
void s_synrk_nt_16x4_th16(f32* dst, f32* B, f32* A, u64 n, u64 k);

// Compute dst = B + A*A' for TH=16 tiled fp32 matrices.
// A is n x k, B and dst are n x n.
// Supports arbitrary n and k; aligned sizes use the full-tile fast path.
void s_syrk_nt_16x4_th16(f32* dst, f32* B, f32* A, u64 n, u64 k);

// Compute dst = B - A*A' for TH=8 tiled fp64 matrices.
// A is n x k, B and dst are n x n.
// Supports arbitrary n and k; aligned sizes use the full-tile fast path.
void d_synrk_nt_8x4_th8(f64* dst, f64* B, f64* A, u64 n, u64 k);

// Compute dst = B + A*A' for TH=8 tiled fp64 matrices.
// A is n x k, B and dst are n x n.
// Supports arbitrary n and k; aligned sizes use the full-tile fast path.
void d_syrk_nt_8x4_th8(f64* dst, f64* B, f64* A, u64 n, u64 k);

#endif
