#include <defs.h>

f64 CLOCK_RATE = 5.29; // Dell laptop
u64 L1_size = 1 << 15; // Dell laptop
u64 L2_size = 1 << 21; // Dell Laptop
f32 tol = 1e-4;

f32 myabs(f32 a) {return a > 0 ? a : -a;}
i32 equal_within_tol(f32* x, f32* y, u64 size) {
    for (u64 i=0; i<size; i++) {
        if (myabs(x[i] - y[i]) > tol) return i;
    }
    return -1;
}