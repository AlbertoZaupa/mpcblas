I would like you to modify the implementation of the 4 routines:
- s_syrk_nt_16x4_th16
- s_synrk_nt_16x4_th16
- d_syrk_nt_8x4_th8
- d_synrk_nt_8x4_th8
by introducing the edge logic necessary to handle arbitrary values
of n and k. These routines are in assembly in file src/asm/__platform__/syrk.s. You may start by writing the assembly code
for armv8, clang, macos, which is the platform you are running on. You will
then verify correctness of the routines through the utility test/syrk.cpp. You
will notice that the current version of the double precision routines fail the correctness check (for example I see the failure for n = 64, k = 32), thus
there may be a small bug in the current implementation, or in the reference
version of the routines.
You will also use that same utility in order to verify the performance level
achieved by your implementation. In order to do that you may use the fact that
the utility allows you to pass multiple values of n, k and nreps. When you
assess performance you should verify:
- that there are no performance regressions (within noise level) compared
to the current version of the routines, when n and m are multiples of TH.
- When n and m are not
multiples of TH you will observe a slight performance drop, however these drops should not be too significant.
You may verify performance by running the two commands:
./build/syrk.out --n 4 8 16 24 32 40 52 64 --k 4 8 16 24 32 40 52 64 --nreps 25 24 23 23 22 21 20 19 --id 0/1
./build/syrk.out --n 5 10 15 21 25 33 47 53 --k 5 10 15 21 25 33 47 53 --nreps 24 23 22 22 21 21 20 19 --id 0/1
./build/syrk.out --n 4 8 16 24 32 40 52 64 --k 4 8 16 24 32 40 52 64 --nreps 24 23 22 22 21 20 19 18 --id 2/3
./build/syrk.out --n 5 10 15 21 25 33 47 53 --k 5 10 15 21 25 33 47 53 --nreps 23 22 21 21 20 20 19 18 --id 2/3

Once you are done with the changes for armv8, clang, macos, and you verified
correctness and performance, you may carry on to apply the same changes to
the avx2, gcc, linux version of the assembly routines. Here you will not be 
able to run the code, therefore you should consider this as just a first draft.
Still, be careful when you write the code so that this can be a
useful starting point when we go through the same process on a machine running
this platform.