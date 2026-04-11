# SCOPE
This project implements a set of basic linear algebraic routines that are
designed to maximize performance on modern CPUs (i.e. vectorized, pipelined,
superscalar, out-of-order execution architectures) and on matrices that are
small enough to fit in L1. Performance should be OK for matrices that fit in L2 cache.

These routines are primarely designed to be employed within solvers for Riccati recursions and LQR problems. The folder src/ocp contains a few implementations of these solvers.

# MATRIX DATA LAYOUT
All routines assume that matrices are stored in a tiled format, where a matrix A nxm is stored as a sequence of tiles A = [a1; a2; ...; ak], with each tile being THxm, and stored in column-major order. TH is the "tile height", and right now most code assumes either TH=16 or TH=8. It is also always assumed (unless otherwise specified) that the number of rows and columns are multiples of TH.

We also employ a specific convention for (invertible) triangular matrices. We store the inverse of the diagonal elements, in order to accelerate triangular solve routines by eliminating division.

# BASIC PROJECT LAYOUT
Most of the code is found in the "src" folder. The key numerical linear algebra routines are implemented in src/asm, which is further subdivided according to CPU target architecture (i.e. armv8 neon, x86-64 avx2, and more to come), and target toolchain (i.e. compiler + os). Some kernels are also implemented using compiler intrinsics, and they can be found in src/intrins.

# AVAILABLE ROUTINES
We currently support the following routines:
- matrix-vector fused multiply-add operations, where we compute y += A x (fma_mv). We support both y += A x and y += A' x.
- matrix-matrix fused multiply-add operations, that is C += A B. (fma_mm) We currently only support the variant where B is transposed.
- matrix multiplication routines involving traingular matrices, for example C = A L, where L is lower triangular.
- cholesky factorization, where a symmetric positive definite matrix P is factorized as L L', with L lower triangular (cholesky).
- matrix triangular solve routines, that solve linear systems A X = B (trsm). We currently only support the variant X A = B, where A = L', that is where the coefficient matrix is the transpose of a lower triangular matrix.
- inversion of symmetric positive definite matrices (spdinv).
- symmetric rank update routines that perform the operation D = C +- A A', where C is a symmetric matrix.
- vector triangular solve routines. We can solve both Ly = b and L'x = y.

Note that the signature of a routine includes a label of the form "th$TH", which specifies that the code will interpret the operands and the result as being stored with TH=$TH. Unless otherwise specified through special labels in the function signature, the label "th$TH" also implies that the routine assumes all dimensions of the imput matrices to be multiples of $TH. 

# MORE ON NAMING CONVENTIONS
We now give more details on the naming conventions used by the key algebraic routines. The first element of our naming convention is that the names of all routines start with either 's_' or 'd_' as prefix. These prefixes determine the storage format of floating-point numbers assumed for the operands. In particular 's_' means 'single precision (f32)', while 'd_' means 'double precision (f64)'.

fma_mv routines follow the naming convention "fma_mv_$T_th$TH_r$R_c$C", where:
- $T is either "n" (non-transpose) or "t" (transpose), and it specified whether the operation is y += A * x or y += A^T * x.
- $TH is the tile height, i.e. the number of rows in each tile of A.
- $R (optional) imposes an assumption on the number of rows in A (when $T = "n") or in A.T (when $T = "t"). Namely, if $R = r, then the number of rows of the matrix is a multiple of $r.
- $C (optional) imposes an assumption on the number of columns in A (when $T = "n") or in A.T (when $T = "t"). Namely, if $C = c, then the number of columns of the matrix is a multiple of $c.

fma_mm routines follow the naming convention "fma_mm_$T1$T2_$d1x$d2_th$TH", where:
- $T1 and $T2 are either 'n' or 't', and they denote whether A and B (respectively) are transposed or not during the operation.
- $d1 and $d2 are the dimensions of the microkernel, that is the dimensions of the C blocks that are used for registers blocking.
- $TH is the tile height.

trmm routines are labeled "trmm_$pos_$pattern_$d1x$d2_th$TH, where:
- $pos denotes whether the right or left matrix operand is triangular.
- $pattern determines whether the triangular matrix is lower or upper triangular.
- $d1 and $d2 are the dimensions of the microkernel, as in fma_mm routines.
- $TH is the tile height.

trsm routines follow the naming convention "trsm_$pos_$pattern_$T_th$TH", where:
- $pos denotes whether in the linear system the coefficient matrix is found on the left or on the right of the variables matrix.
- $T denotes whether the coefficient matrix should be transposed during the operation. For example, routines that solve X L' = B, where L is a lower triangular matrix, take as input a pointer to L and process the data in a way that allows them to work with L'. More details below.
- $pattern denotes the sparsity pattern of the coefficient matrix. It can either be 'lower' or 'upper' (triangular). Note this parameter should be interpreted jointly with the $T parameter. For example, the routine trsm_right_lower_t_th16 solves the linear system X L' = B, where L' is upper triangular. Therefore $pattern specifies the sparsity pattern of the input "coefficient" matrix, before applying the operation specified by $T.
- $TH is the tile height.

spdinv and cholesky routines only have a label that specifies the tile height.

syrk routines are named "syrk_$O1$O2_$D1x$D2_th$TH", following a similar convention as fma_mm routines. Here:
- $O1 and $O2 determine whether the matrix multiplication is A A' or A' A. If $O1=n and $O2=t we perform the former, while if $O1=t and $O2=n we perform the latter.
- $D1 and $D2 are the dimensions of the loop-over-k microkernel, as in fma_mm routines.
- $TH is the tile height parameter.

trsv routines follow the naming convention "trsv_$pattern_$T_th$TH", where:
- $pattern is either 'lower' or 'upper', with the same meaning as in trsm routines.
- $T denotes whether we work whether the coefficient matrix should be transposed during the operation.
- $TH denotes the tile height parameter.

We also find a set of utility routines, like memcpy, add, transpose and others, which typically adhere to one of the following conventions:
- "routine_name_$TH", where $TH is the tile height parameter.
- "routine_name_$N", where $N is a number. This implies that the routine assumes the input/output data to be tensors with a number of elements that is a multiple of $N.

The codebase also includes some utilities that perform operations on vectors. Tese routines will have a signature that follows the format "routine_name_$N", which should be interpreted as the code assuming that the size of the vectors that it works with is is a multiple of N.

# ON TRANSPOSED MATRICES
In all cases, when a routine involves a transposition operation on a matrix here denoted by A (that is we compute with A') we assume that the routine receives as input A. Moreover, no explicit transposition will be performed, but rather the algorithm is adjusted to work with the given data layout of A. Indeed, given the chosen storage format, if a routine receives A as input but it needs to process A', it can simply assume that it's input is actually A', stored in a layout where A' = [a1 a2 ... ak], that is A' is stored as the horizontal stacking of vertical tiles ai, which are stored in row-major format. The number of vertical tiles is going to be equal to n / TH (where n is the number of rows of A), and each tile is m x TH (with m being the number of columns of A).

# TESTING AND TIMING UTILITIES
The codebase provides a few simple executables/scripts that can be used to probe CPU capabilities (GFLOPS/GFMAs per sec., memory bandwidth at different levels of cache hierarchy), and to measure performance of the linear algebraic routines.

In particular, the executbles/scripts currently provided are:
- build/fptp.out: Tries to estimate peak theoretical GFMAs/s.
- build/membw.out: Estimates memory bandwidth by repeatedly reading an array of specified size.
- build/fma_mm.out: Measures performance and correctness of matrix fused-multiply-add routines.
- build/fma_mv.out: Measures performance and correctness of matrix-vector fused-multiply-add routines.
- build/cholesky.out: Measures performance and correctness of cholesky routines.
- build/trsm.out: Measures performance and correctness of trsm routines.
- build/trmm.out: Measures performance and correctness of trmm routines.
- build/spdinv.out: Measures performance and correctness of spdinv routines.
- build/spdinv_UUt.out: Measures performance and correctness of a matmul kernel that computes the product between an upper triangular matrix and it's transpose. This kernel is used in the implementation of spdinv.
- build/syrk.out: Measures performance and correctness of syrk routines.
- build/transpose.out: Measures performance and correctness of transpose routines.
- build/trsv.out: Measures performance and correctness of trsv routines.
- build/testrunner.out: Runs a series of tests to check correctness of various routines and utilities.
- build/time_riccati.out: Measures performance of Riccati solvers.
- build/time_lqr.out: Measures performance of LQR solvers.
- test/ocp/test.py: Checks correctness of Riccati and LQR solvers.

In the corresponding source files (found within the test/, test/probe/ and test/ocp/ folders) one can find a description of the parameters that the utilities listed above may accept. It is important to read these sources because some of the arguments to the executables are passed in the log2 domain.

Note that to run python scripts one must setup a python environment that includes setuptools, pybind11, numpy and scipy. Moreover, it may be necessary to build a wrapper library through the setup.py file found in the root directory.

## A note on timing
This repository, as stated in the beginning, mostly aims at maximizing performance for rather small matrices. Therefore, when we time to assess the performance of a new implementation, we should especially care about matrix sizes like n=m=32, n=m=64, and possibly n=m=128. 
When timing on these matrix sizes, to probe the CPU for a sufficiently long time we should aim for a number of repetitions that is approximately 2^21 or 2^23 (depending on whether we are considering a level 2 or level 3 operation) for n=m=32, reducing this number by a factor of 4 or 2 (again, depending on the level of the operation) as we increase n and m by a factor of 2.
