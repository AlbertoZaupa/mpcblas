Before addressing what I am asking in this prompt, please have a careful read of AGENTS.md, which contains essential information about this project.

I would like you to implement a new routine for avx2/gcc_linux, which will be called "void trmm_right_lower_16x4_th16(f32* dst, f32* A, f32* L, u64 n, u64 k)". This routine will compute dst = A L, where A is a nxk dense matrix and L is a kxk lower triangular matrix. All matrices will be stored in tiled format with TH=16, and both n and k are assumed to be multiples of 16.
The goal with this routine is to exploit the sparsity pattern of L. Let's imagine subdividing A and dst in 16x4 blocks, and L in 4x4 blocks. Let n1_bar = n / 16, n2_bar = n / 4, k_bar = k / 4. Then block i, j of dst (with i=1...n1_bar, j=1...n2_bar) is given by: dst_ij = sum(A_il, L_lj, l=j...k_bar). This is the key algebraic fact that allows us to reduce flop count. 
From an implementation point of view, as the reasoning above suggests we are going to implement this routine in a similar style as other matrix-product routines in this repository. That is, we are going to compute each 16x4 dst_ij block by accumulating into registers. However, differently from other routines, the L_lj blocks that we access during accumulation are not contiguos. For this reason you will have to employ slightly more complicated indexing logic.
The inner-body of the register-accumulation loop that computes dst_ij = sum(A_il, L_lj, l=j...k_bar) will be subdivided in two parts. We start by processing the 4x4 diagonal block of L, and then we move on the an unrolled loop with a factor of 4 where we process the rest of the A/L tiles. The processing of the diagonal blocks will look something like this:

v0, v1 accumulators for block colum 0 of dst_ij
v2, v3 accumulators for block column 1 of dst_ij
v4, v5 accumulators for block column 2 of dst_ij
v6, v7 accumulators for block column 3 of dst_ij

a0, a1 will denote the upper and lower part of column 0 of A_ij
a2, a3 will denote the upper and lower part of column 1 of A_ij
... and so on. Remember that these are streamed from memory, not
saved in registers to be reused.

l = vbroadcastss(L_jj[0, 0])
v0 += a0 * l
v1 += a1 * l

l = vbroadcastss(L_jj[1, 0])
v0 += a2 * l
v1 += a3 * l
l = vbroadcastss(L_jj[1, 1])
v2 += a2 * l
v3 += a3 * l

l = vbroadcastss(L_jj[2, 0])
v0 += a4 * l
v1 += a5 * l
l = vbroadcastss(L_jj[2, 1])
v2 += a4 * l
v3 += a5 * l
l = vbroadcastss(L_jj[2, 2])
v4 += a4 * l
v5 += a5 * l

l = vbroadcastss(L_jj[3, 0])
v0 += a6 * l
v1 += a7 * l
l = vbroadcastss(L_jj[3, 1])
v2 += a6 * l
v3 += a7 * l
l = vbroadcastss(L_jj[3, 2])
v4 += a6 * l
v5 += a7 * l
l = vbroadcastss(L_jj[3, 3])
v6 += a6 * l
v7 += a7 * l

while the loop over remaining blocks will employ similar logic, with the only difference being that there won't be lower triangular structure in the L_lj blocks.

After you implemented such routine, you should create test/trmm.cpp, where you test for correctness and you time the routine against fma_mm_nt_16x4_th16 on matrices of the same size Note that you don't need fma_mm_nt_16x4_th16 to compute the same quantity, you just need to see if trmm_right_lower is faster, given that it exploits additional structure. The timing logic / parameters should resemble those of other timing utilities in this repository.