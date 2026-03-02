#ifndef UTILS_H
#define UTILS_H

#include <defs.h>

extern f32 tol;
extern f64 tol_d;

#ifdef __cplusplus
extern "C" {
#endif

#include <target.h>
#include <baselines.h>
#include <mempool.h>

f32 myabs(f32 a);
i32 equal_within_tol(f32* x, f32* y, u64 size);
f64 myabs_d(f64 a);
i32 equal_within_tol_d(f64* x, f64* y, u64 size);

#ifdef __cplusplus
}
#endif

#endif
