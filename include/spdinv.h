#ifndef SPDINV_H
#define SPDINV_H

#include <defs.h>

void s_spdinv_UUt_kernel_th16(f32* dst, f32* U, u64 n);
void s_spdinv_th16(f32* dst, f32* P, u64 n);
void d_spdinv_UUt_kernel_th8(f64* dst, f64* U, u64 n);
void d_spdinv_th8(f64* dst, f64* P, u64 n);

#endif
