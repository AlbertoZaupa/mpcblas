#ifndef PINV_H
#define PINV_H

#include <defs.h>

#ifdef __cplusplus
extern "C" {
#endif

// Computes dst = U' * U, where U is upper triangular (TH=16 tiled).
// Exploits upper-triangular structure at the 16x16 block level.
// Exploits symmetry of the result: computes lower triangle, copies to upper.
void pinv_UUt_kernel_th16(f32* dst, f32* U, u64 n);

// Same as above but does NOT exploit symmetry of the result.
// Computes all blocks directly.
void pinv_UUt_kernel_nosym_th16(f32* dst, f32* U, u64 n);

// Inverse of symmetric positive definite matrix (TH=16).
void pinv_th16(f32* dst, f32* P, u64 n);

// Reference (scalar) implementation of U * U' for correctness checking.
void pinv_UUt_reference(f32* dst, f32* U, u64 n, u64 th);

// Reference (scalar) implementation of the full pinv routine.
// tmp must be an n*n scratch buffer.
void pinv_reference(f32* dst, f32* P, f32* tmp, u64 n, u64 th);

#ifdef __cplusplus
}
#endif

#endif
