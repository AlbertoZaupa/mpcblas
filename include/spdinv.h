#ifndef SPDINV_H
#define SPDINV_H

#include <defs.h>

void spdinv_UUt_kernel_th16(f32* dst, f32* U, u64 n);
void spdinv_th16(f32* dst, f32* P, u64 n);

void spdinv_UUt_reference(f32* dst, f32* U, u64 n, u64 th);
void spdinv_reference(f32* dst, f32* P, f32* tmp, u64 n, u64 th);

#endif
