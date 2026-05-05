I would like you to modify the implementation of the three routines:
- s_cholesky_th16
- s_cholesky_th8
- d_cholesky_th8
by introducing the edge logic necessary to handle arbitrary values
of n. You should start by modifying the assembly implementation
for armv8, clang, macos, which is the platform you are running on. You will
then verify correctness of the routines through the utility test/cholesky.cpp.
You will also use that same utility in order to verify the performance level
achieved by your implementation. In order to do that you may use the fact that
the utility allows you to pass multiple values of n and nreps. When you
assess performance you should verify:
- that there are no performance regressions (within noise level) compared
to the current version of the routines, when n is a multiple of TH.
- that the "performance curve" that maps n to GFLOPs/s doesn't show
too aggressive zig-zagging. It may happen that when n is not
multiples of TH you will observe a slight performance drop compared to
the nearest multiple, however these drops should not be too significant.
You may verify performance by running:
./build/cholesky.out --n 4,8,16,24,32,40,52,64 --nreps 26,25,22,21,21,20,20,19 --id x
for varying ids.

Once you are done with the changes for armv8, clang, macos, and you verified
correctness and performance, you may carry on to apply the same changes to
the avx2, gcc, linux version of the assembly routines. Here you will not be 
able to run the code, therefore you should consider this as just a first draft
of the code. Still, be careful when you write the code so that this can be a
useful starting point when we go through the same process on a machine running
this platform.

If in the process you happen find optimzation opportunities for the armv8, clang, macos 
routines that apply also for n multiple of th, you may go ahead and implement them.