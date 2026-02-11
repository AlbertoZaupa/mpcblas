Before addressing the requests in this prompt, have a careful read of README.md, which contains crucial information about the structure, scope and conventions related to this project.

This project broadly contains the following set of key linear algebraic routines:
- fma_mv (y += A x)
- fma_mm (C += A B)
- cholesky
- trsm (solve A X = B)
- spdinv (compute P^-1 with P positive definite)
Currently, avx2 supports an implementation of all of the above for TH = 16 (or at least of all the variants of the above I am most interested in), while armv8 does not (except for cholesky). Your task is therefore simply to port such implementations to armv8, focusing on the clang_macos platform for now (note that you are currently working on such platform). Specifically I want you to implement the following:
- fma_mv_n_th16_r32.
- fma_mv_t_th16.
- fma_mm_nt_16x16_th16.
- the utilities required by trsm_right_lower_t_th16 (only rank16_update is needed, trsm_right_lower_t_16x16_th16 is already implemented, however it is currently called trsm_right_16x16_th16, which is a legacy name).
- the utilities required by spdinv_th16 (zero_64, materialize_identity_th16, spdinv_UUt_kernel_th16).

All of these routines should be implemented in assembly. This may seem like a daunting task, but you job is mostly one of translation. Indeed, you should follow closely the corresponding avx2 implementations, while making sure that you are introducing a few adaptations that are aligned with the different hardware architecture. I am specifically refering to:
- on armv8 simd registers are 128 bits wide, instead of 256, however 32 simd registers are available instead of the 16 of avx2. This means that you can maintain the same blocking patterns of the avx2 implementation, while using roughly double the registers. 
Just make sure that you are complying with the armv8 clang macos ABI, according to which vector registers v8 through v15 should be saved by the callee. Therefore prioritize using other vector registers, or push to the stack.
- armv8 greatly simplifies broadcasting logic, because it allows you to index into specific lanes of vector registers. Therefore shuffle+broadcast or load+broadcast programming patterns should be avoided.

After you are done with your implementation, you should verify its correctness using the utilities described in the README.md file. You should also assess the performance of your code by comparing, when you can, with the corresponding TH=8 implementations. Performance regressions are not acceptable, and they signal that there is something wrong in your translation. At the end, please report on the performance measurements of the new implementations.