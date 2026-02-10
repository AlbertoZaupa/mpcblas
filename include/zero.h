#ifndef ZERO_H
#define ZERO_H

#include <defs.h>

#ifdef __cplusplus
extern "C" {
#endif

// Zeroes out n floating point numbers starting at dst.
// n must be a multiple of 16.
void zero_16(f32* dst, u64 n);

#ifdef __cplusplus
}
#endif

#endif
