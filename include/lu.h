#ifndef LU_H
#define LU_H

#include <defs.h>

/* Static LU for H + H^T positive definite, with arbitrary n and TH=8.
 * H is overwritten by Schur complements; L may alias H. U stores the
 * transpose of the upper factor. Both factors store reciprocal diagonals;
 * their structurally zero entries and tile row padding are unspecified.
 * Each operand needs ceil(n/8) * 8 * n doubles, aligned to 32 bytes on AVX2.
 */
void d_lu_spd_th8(f64* L, f64* U, f64* H, u64 n);

#endif
