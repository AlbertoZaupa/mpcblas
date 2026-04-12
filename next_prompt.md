Recently I added to this repository several implementations of numerical linear algebra routines that operate on f64 arithmetic for (armv8, clang, macos). I would like you to start porting these new implementations to (avx2, gcc, linux). You can see what routines need to be ported by having a look at the header files in include/. Before you start working, please have a look at the instructions in skills/port.md.
Whenever you port a certain set of routines (let's say cholesky factorizations), you should check that your implementation is correct by running the appropriate tests, and you should make sure that the level of performance achieved by the double-precision version of the routine is >= 50% of that of the corresponding single-precision version. In some cases you will be able to achieve slightly higher performance, like with cholesky. This can be the case for example when a certain routine has a hot path that requires scalar operations.
Please implement d_trsv_lower_n_th8 and d_trsv_lower_t_th8 for avx2, gcc_linux.



TRSM, minimal store pressure:
- for each 8x4 output block:
    - load 8x4 B block => 8 vector loads
    - load 8x8 X block => 16 vector loads
    - load 8x4 L' block => 32 scalar loads
    - store 8x4 B block => 8 vector stores
- total per B block:
    - 24 vector loads
    - 8 vector stores
    - 32 scalar loads
- logical registers usage: 11, or 14 depending on how much register renaming pressure we allow.

TRSM, quadruple store pressure:
- X is loaded exactly once, not counted.
- for each 8x4 output block, repeat 4 times:
    - load 8x4 B block => 8 vector loads
    - load 2x4 L' block => 8 scalar loads
    - store 8x4 B block => 8 vector stores
- total per B block:
    - 32 vector loads
    - 32 vector stores
    - 32 scalar loads
- logical register usage: 11.
