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


We recently implemented the key kernels used by the d_trsm routine for avx2, and I am observing a non-trivial performance gap compared to the single precision version of the routine. We would expect the on matrices of the same size the double precision routine should generally achieve 50% of the perfomance observed for the single precision version. However, looking at the timing results measured by the ./build/trsm.out utility, that does not appear to be the case for --n 6 --m 6 and --n 7 --m 7. I would like you to help me pin down the reason for this performance gap. Here are a few relevant considerations:
- it appears to me that the d_rank8_update and s_rank16_update routines are essentially structurally equivalent, while I am not sure about the routines performing the solve step (consider the uncommented version of d_rank8_update).
- an explanation for the perfomance gap that comes to mind is related to fact that double precision routines consume more memory at a fixed matrix size, and thus they make worse use of caches. For example, for --n 6 --m 6 the single precision routine operates on 32KB of memory, which is exactly the size of L1 cache on this machine, while the double precision routine operates on 64KB of memory and thus it will rely more on L2. However, this explanation is not quite convincing to me, because similar considerations about memory/cache usage apply to other routines implemented in this codebase, but in most other cases we do not observe a similar performance gap.

Please get to the bottom of the reason for this gap. In doing that do not modify the code in this codebase, but you can write code in temporary files if you deem that helpful.
