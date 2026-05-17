I would like you to modify the implementation of the 2 routines:
- s_spdinv_UUt_kernel_th16
- d_spdinv_UUt_kernel_th8
by introducing the edge logic necessary to handle arbitrary values
of n. These routines are in assembly in file src/asm/__platform__/spdinv.s. You may start by writing the assembly code
for armv8, clang, macos, which is the platform you are running on. You will
then verify correctness of the routines through the utility test/spdinv_UUt.cpp.
You will also use that same utility in order to verify the performance level
achieved by your implementation. Performance is essentially measured through the
"advantage factor over fma_mm", which is the ratio between the kernel timing and
that of fma_mm_nt. This quantity should approach 1/4 as the value of n increases.
To get a sense of what is the ideal scaling, you may run:
./build/spdinv_UUt.out --n 16 32 64 --nreps 23 21 19 --id 0/1  

Your performance requirements are:
- there should be no performance regressions (within noise level) compared
to the current version of the routines, when n is a multiple of TH.
- When n is not a
multiple of TH you will observe a slight performance drop, however these drops should not be too significant. The "advantage factor" should always be well below 1 (with the
possible exception of very small matrice).
You may verify performance by running the commands:
./build/spdinv_UUt.out --n 4 8 16 24 32 40 52 64 --k 4 8 16 24 32 40 52 64 --nreps 25 24 23 23 22 21 20 19 --id 0
./build/syrk.out --n 5 10 15 21 25 33 47 53 --k 5 10 15 21 25 33 47 53 --nreps 24 23 22 22 21 21 20 19 --id 0
./build/spdinv_UUt.out --n 4 8 16 24 32 40 52 64 --nreps 24 23 22 22 21 20 19 18 --id 1
./build/spdinv_UUt.out --n 5 10 15 21 25 33 47 53 --nreps 23 22 21 21 20 20 19 18 --id 1

Once you are done with the changes for armv8, clang, macos, and you verified
correctness and performance, you may carry on to apply the same changes to
the avx2, gcc, linux version of the assembly routines. Here you will not be 
able to run the code, therefore you should consider this as just a first draft.
Still, be careful when you write the code so that this can be a
useful starting point when we go through the same process on a machine running
this platform.