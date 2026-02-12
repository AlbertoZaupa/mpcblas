Before addressing the request in this prompt, read carefully README.md, which contains crucial information about this repository.

I would like you to implement a symmetric rank k update routine that computes C = B - A A' (where B is assumed to be symmetric, and therefore so will be C), for fp32 matrices stored in tiled format with TH = 16. The routine should be implemented in avx2 assembly (you are now on an avx2 linux gcc platform).

Note that this routine is essentially a variant of a matrix fused multiply add with negation that can exploit symmetry in the result. In implementing this piece of code your main references will be:
- fma_mm_nt_16x4_th16, which shows you the general structure of the inner loop-over-k (m is the inner dimension).
- spdinv_UUt_kernel_th16, which is an example of how one can exploit symmetry in the result matrix.
As long as you follow closely the implementation of the above, you will find all the information/tricks that you need to maximize performance.
If A is nxk, we will assume that n is a multiple of 16 and k is a multiple of 4, which are the microkernel dimensions.

You should also implement a syrk.cpp utility that allows to test correctness of your code, and to assess it's performance. Here you should compare wall-clock time of your code with fma_mm_nt_16x4_th16, when run on matrices of the same size. If fma_mm performs better than your implementation, it means that your are lacking severely in some aspect, and therefore you should reconsider your design.

