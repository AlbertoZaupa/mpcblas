I would like you to modify the implementation of the three routines:
- s_fma_mm_nt_16x4_th16
- s_fma_mm_nt_8x8_th8
- d_fma_mm_nt_8x4_th8
by introducing the edge logic necessary to handle arbitrary values
of n, m and k. You should start by modifying the assembly implementation
for armv8, clang, macos, which is the platform you are running on. You will
then verify correctness of the routines through the utility test/fma_mm.cpp.
You will also use that same utility in order to verify the performance level
achieved by your implementation. In order to do that you may use the fact that
the utility allows you to pass multiple values of n,m,k and nreps. When you
assess performance you should verify:
- that there are no performance regressions (within noise level) compared
to the current version of the routines, when n,m,k are multiples of TH.
- that the "performance curve" that maps n/m/k to FMAs/s doesn't show
too aggressive zig-zagging. It may happen that when dimensions are not
multiples of TH you will observe a slight performance drop compared to
the nearest multiple, however these drops should not be too significant.
Notice that here you will need to run the routines on several values of 
n, m, k (make sure that the executable is not running for more than ~45 sec).

Once you are done with the changes for armv8, clang, macos, and you verified
correctness and performance, you may carry on to apply the same changes to
the avx2, gcc, linux version of the assembly routines. Here you will not be 
able to run the code, therefore you should consider this as just a first draft
of the code. Still, be careful when you write the code so that this can be a
useful starting point when we go through the same process on a machine running
this platform.