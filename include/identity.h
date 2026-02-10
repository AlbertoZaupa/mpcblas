#ifndef IDENTITY_H
#define IDENTITY_H

#include <defs.h>

// Materialize an n x n identity matrix in tiled format.
// dst must point to a buffer of at least n*n*sizeof(f32) bytes.
// n must be a multiple of the tile height.

void materialize_identity_th8(f32* dst, u64 n);
void materialize_identity_th16(f32* dst, u64 n);

#endif
