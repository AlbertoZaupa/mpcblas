# SCOPE
This project implemnts a set of basic linear algebraic routines that are
designed to maximize performance on modern CPUs (i.e. vectorized, pipelined,
superscalar, out-of-order execution architectures) and on FP32 matrices that are
small enough to fit in L1 cache, or possibly of size that sits at the frontier of L1
cache dimension.

# MATRIX DATA LAYOUT
All routines assume that matrices are stored in a tiled format, where a matrix A nxm is stored as a sequence of tiles A = [a1; a2; ...; ak], with each tile being THxm, and stored in column-major order. TH is the "tile height", and right now most code assumes TH=8.

# CORE UTILITIES
The codebase provides a few simple executables/scripts that can be used to probe CPU capabilities (GFLOPS/GFMAs per sec., memory bandwidth at different levels of cache hierarchy), and to measure performance of the linear algebraic routines.
In particular, the executbles/scripts currently provided are:
- fptp: Tries to estimate peak theoretical GFMAs/s.
- membw: Estimates memory bandwidth by repeatedly reading an array of specified size.
- fma_mm: Measures performance of matrix fused-multiply-add routines.
- fma_mv: Measures performance of matrix-vector fused-multiply-add routines.