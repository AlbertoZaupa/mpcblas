#ifndef COMMON_H
#define COMMON_H

#include <stdlib.h>
#include <defs.h>

#ifdef __cplusplus
extern "C" {
#endif

#include <target.h>
#include <fma_mv.h>
#include <fma_mm.h>
#include <cholesky.h>

void row_major_to_tiled8(f32* src, f32* dst, u32 n, u32 m);
void tiled8_to_row_major(f32* src, f32* dst, u32 n, u32 m);

#ifdef __cplusplus
}
#endif

#endif