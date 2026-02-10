You find a complete description of the scope and structure of this repository in the README.md file. You will also find there some details about assumptions and conventions on matrix formats that hold throughout the codebase.
I would like you to help me address a key aspect of the cholesky factorization routines that are found in this codebase. You will see that there are two implementations, one for matrices with TH = 8, and one for TH = 16. A couple important details on the implementation of these cholesky algorithms:
- we assume that the memory addressed by L is initially 0.
- we store the inverse of the diagonal elements of L, instead of the actual diagonal elements.

The key isse is that, in the TH=8 case, what is found in the upper triangular part of the diagonal 8x8 blocks of the result matrix L is undefined. To understand how that happens, let's take for simplicity the TH=8 case, where diagonal blocks are 8x8. The basic algorithmic idea that the kernels are based on can be highlighted inspecting the cholesky factorization of a 2x2 block matrix (s.p.d.) P = [P11 P21'; P21 P22]. Let L be it's Cholesky, we have:
- L11 = cholesky(P11)
- L21 = P21 (L11')⁻1
- L22 = cholesky(P22 - L21 L21')
Therefore, the basic steps in computing the Cholesky factorization of an 8x8 block involve:
- computing the diagonal factors lii.
- computing the remaining part of the i-th column as li = pi * (1 / lii)
- performing a low rank update on the trailing submatrix of P as P_trailing -= li li'.
Because the current implementations perform the li computation as a single 8 lanes wide multiplication between the 8 elements in the i-th column of p and (1 / lii), before storing lii in it's location, the upper triangular part of the 8x8 block is corrupted.
The same applies to the 16x16 cholesky computation, with the only difference that in this kernel the top-right block of the result is skipped, because we know it will be equal to zero.

In order to better understand how the kernels are implemented, have a look at cholesky_blocked_16x16 in instrins/avx2/cholesky.c and cholesky_asm_8x8 in asm/.../cholesky.s

One solution for addressing this (on avx2) would involve using masking out the upper triangular part when storing li to memory.