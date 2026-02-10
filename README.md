# SCOPE
This project implements a set of basic linear algebraic routines that are
designed to maximize performance on modern CPUs (i.e. vectorized, pipelined,
superscalar, out-of-order execution architectures) and on FP32 matrices that are
small enough to fit in L1 cache, or possibly of size that sits at the frontier of L1
cache dimension.

# MATRIX DATA LAYOUT
All routines assume that matrices are stored in a tiled format, where a matrix A nxm is stored as a sequence of tiles A = [a1; a2; ...; ak], with each tile being THxm, and stored in column-major order. TH is the "tile height", and right now most (although not all) code assumes TH=8. It is also assumed that the number of rows and columns are multiples of TH.

We also employ a specific convention for (invertible) triangular matrices. We store the inverse of the diagonal elements, in order to accelerate triangular solve routines by eliminating division. An example are lower-triangular Cholesky factors.

# CORE UTILITIES
The codebase provides a few simple executables/scripts that can be used to probe CPU capabilities (GFLOPS/GFMAs per sec., memory bandwidth at different levels of cache hierarchy), and to measure performance of the linear algebraic routines.
In particular, the executbles/scripts currently provided are:
- fptp: Tries to estimate peak theoretical GFMAs/s.
- membw: Estimates memory bandwidth by repeatedly reading an array of specified size.
- fma_mm: Measures performance of matrix fused-multiply-add routines.
- fma_mv: Measures performance of matrix-vector fused-multiply-add routines.
- test.py: checks correctness of the cholesky factorization and times it on matrices of different sizes.

In the corresponding source files one can find a description of the parameters that the utilities listed above may accept. It is important to read these sources because some of the arguments to the executables are passed in the log2 domain.

# BASIC PROJECT LAYOUT
Most of the code is found in the "src" folder. The key numerical linear algebra routines are implemented in src/asm, which is further subdivided according to CPU target architecture (i.e. armv8, x86-64 avx2, and more to come), and target toolchain (i.e. compiler + os). 

# MAIN ROUTINES AND NAMING CONVENTION
The main routines implemented right now are:
- fma_mv: different flavours of matrix-vector fused multiply-add routines. They perform operations like y += A * x. The naming convention is "fma_mv_$T_th$TH_r$R_c$C", where:
- - $T is either "n" (non-transpose) or "t" (transpose), and it specified whether the operation is y += A * x or y += A^T * x.
- - $TH is the tile height, i.e. the number of rows in each tile of A.
- - $R (optional) imposes an assumption on the number of rows in A (when $T = "n") or in A.T (when $T = "t"). Namely, if $R = r, then the number of rows of the matrix is a multiple of $r.
- - $C (optional) imposes an assumption on the number of columns in A (when $T = "n") or in A.T (when $T = "t"). Namely, if $C = c, then the number of columns of the matrix is a multiple of $c.
- fma_mm: different flavours of matrix-matrix fused multiply-add routines. They perform operations like C += A * B. Right now the only operation implemented is C += A * B.T, where both A and B are stored in the tiled format, with TH = 8.

# ON TRANSPOSED MATRICES

In all cases, when a routine involves a transposition operation on a matrix here denoted by A (that is we perform compute with A.T) we assume that the routine receives as input A. Moreover, no explicit transposition will be performed, but rather the algorithm is adjusted to work with the given data layout of A-T. Indeed, given the chosen data layout, if a routine receives A as input, but it needs to process A.T, it simply needs to assume that it's input is actually A.T, stored in a data layout where A.T = [a1 a2 ... ak], that is A.T is in a row-tiled format. The number of vertical tiles is going to be equal to n / TH (where n is the number of rows of A), and each tile is m x TH (with m being the number of columns of A), stored in row-major format.