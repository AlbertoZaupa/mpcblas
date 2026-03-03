#ifndef TRSM_H
#define TRSM_H

#include <defs.h>

void s_trsm_right_lower_t_th16(f32* B, f32* X, f32* L, u64 n, u64 m);
void d_trsm_right_lower_t_th8(f64* B, f64* X, f64* L, u64 n, u64 m);
void s_trsv_lower_n_th16(f32* y, f32* x, f32* L, u64 n);
void s_trsv_lower_t_th16(f32* y, f32* x, f32* L, u64 n);
void s_trsv_lower_n_th8(f32* y, f32* x, f32* L, u64 n);
void s_trsv_lower_t_th8(f32* y, f32* x, f32* L, u64 n);
void d_trsv_lower_n_th8(f64* y, f64* x, f64* L, u64 n);
void d_trsv_lower_t_th8(f64* y, f64* x, f64* L, u64 n);

#endif
