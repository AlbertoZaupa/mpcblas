I would like you to modify the implementation of the 4 routines:
- s_fma_mv_n_th16_c4
- s_fma_mv_t_th16
- d_fma_mv_n_th8_c4
- d_fma_mv_t_th8
by introducing the edge logic necessary to handle arbitrary values
of n and m. You should start by modifying the assembly implementation
for armv8, clang, macos, which is the platform you are running on. You will
then verify correctness of the routines through the utility test/fma_mv.cpp.
You will also use that same utility in order to verify the performance level
achieved by your implementation. In order to do that you may use the fact that
the utility allows you to pass multiple values of n and nreps. When you
assess performance you should verify:
- that there are no performance regressions (within noise level) compared
to the current version of the routines, when n and m are multiples of TH.
- When n and m are not
multiples of TH you will observe a slight performance drop, however these drops should not be too significant.
You may verify performance by running:
./build/fma_mv.out --n 4 8 16 24 32 40 52 64 --m 4 8 16 24 32 40 52 64 --nreps 26 25 25 24 24 24 23 23 --id 0

Once you are done with the changes for armv8, clang, macos, and you verified
correctness and performance, you may carry on to apply the same changes to
the avx2, gcc, linux version of the assembly routines. Here you will not be 
able to run the code, therefore you should consider this as just a first draft.
Still, be careful when you write the code so that this can be a
useful starting point when we go through the same process on a machine running
this platform.