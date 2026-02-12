Before addressing what I am asking in this prompt, please have a careful read of README.md, which contains essential information about this project.

I recently implemented a few improved fma_mv routines in avx2, and I would like you to help me port them to armv8 clang macos (which is the platform you are running on). 
Specifically the new routines are fma_mv_n_th16_r32_c2 and fma_mv_n_th16_r32_c4, and the key idea here is to use multiple accumulators per component of the output, therefore increasing instruction level parallelism at the cost of performing a simple reduction at the end.

Use the fma_mv routine to check correctness of your implementation and whether your strategy is actually improving performance.
