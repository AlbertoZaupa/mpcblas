#ifndef CHOLESKY_H
#define CHOLESKY_H

#include <defs.h>

#ifdef __cplusplus
extern "C" {
#endif

void s_cholesky_th8(f32* L, f32* P, u64 n);
void s_cholesky_th16(f32* L, f32* P, u64 n);
void d_cholesky_th8(f64* L, f64* P, u64 n);
void s_cholesky_noinvd_th8(f32* L, f32* P, u64 n);
void s_cholesky_noinvd_th16(f32* L, f32* P, u64 n);
void d_cholesky_noinvd_th8(f64* L, f64* P, u64 n);

#ifdef __cplusplus
}
#endif


#endif
