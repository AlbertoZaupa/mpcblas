#ifndef TRSM_H
#define TRSM_H

#include <defs.h>

#ifdef __cplusplus
extern "C" {
#endif

void trsm_right_th16(f32* B, f32* X, f32* L, u64 n, u64 m);
void trsm_right_reference(f32* B, f32* X, f32* L, u64 n, u64 m, u64 th);

#ifdef __cplusplus
}
#endif

#endif