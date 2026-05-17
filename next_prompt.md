I would like you to modify the implementation of the 6 routines:
- s_trsv_ln_th16
- s_trsv_lt_th16
- s_trsv_ln_th8
- s_trsv_lt_th8
- d_trsv_ln_th8
- d_trsv_lt_th8
by introducing the edge logic necessary to handle arbitrary values
of n. These routines are in assembly in file src/asm/__platform__/trsv.s. You may start by writing the assembly code
for armv8, clang, macos, which is the platform you are running on. You will
then verify correctness of the routines through the utility test/trsv.cpp.
You will also use that same utility in order to verify the performance level
achieved by your implementation. Performance is primarely measured by GFLOPs/s.
To get a sense of what is the ideal scaling, you may run:
./build/trsv.out --n 16 32 64 --nreps 24 23 22 --id x

Your performance requirements are:
- there should be no performance regressions (within noise level) compared
to the current version of the routines, when n is a multiple of TH.
- When n is not a
multiple of TH you will observe a slight performance drop, however these drops should not be too significant. Try to match the multiple of TH performance as closely as possible.

You may verify performance by running the commands:
./build/trsv.out --n 4 8 16 24 32 40 52 64 --nreps 25 25 24 24 24 23 22 21 --id x
./build/trsv.out --n 5 10 15 21 25 33 47 53 --nreps 24 24 23 23 23 23 22 21 --id x

Once you are done with the changes for armv8, clang, macos, and you verified
correctness and performance, you may carry on to apply the same changes to
the avx2, gcc, linux version of the assembly routines. Here you will not be 
able to run the code, therefore you should consider this as just a first draft.
Still, be careful when you write the code so that this can be a
useful starting point when we go through the same process on a machine running
this platform.