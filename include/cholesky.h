#ifndef CHOLESKY_H
#define CHOLESKY_H

#include <defs.h>

#ifdef __cplusplus
extern "C" {
#endif

void cholesky_th8(f32* L, f32* P, u32 n);
void cholesky_reference_th8(f32* L, f32* P, u32 n);
void add_identity(f32* P, u32 n, u32 TH);

#ifdef __cplusplus
}
#endif


#endif