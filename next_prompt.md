Please implement d_spdinv_UUt_kernel_th8 for avx2, gcc_linux.
Make sure that the routine lives in the same assembly file as its single precision counterpart.
Through test/spidnv_UUt.cpp make sure that the routine is achieving >= 50% of the runtime of
s_spdinv_UUt_kernel_th16 on matrices of comparable size (run for n=32,64,128).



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
