#ifndef TRSM_H
#define TRSM_H

#include <defs.h>

void trsm_right_lower_t_th16(f32* B, f32* X, f32* L, u64 n, u64 m);
void trsm_right_lower_t_reference(f32* B, f32* X, f32* L, u64 n, u64 m, u64 th);

#endif