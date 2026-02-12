Before addressing what I am asking in this prompt, please have a careful read of README.md, which contains essential information about this project.

I recently implemented a syrk routine for the avx2 gcc linuc platform, and I would like you to port it to armv8 macos clang, which is the platform you are currently running on.

You can find the avx2 implementation in asm/avx2/gcc_linux/syrk.s. The armv8 version should also be implemented in assembly. Your job is mostly one of translation. Indeed, you should follow closely the avx2 implementation, while making sure that you are introducing a few adaptations that are aligned with the different hardware architecture. I am specifically refering to:
- on armv8 simd registers are 128 bits wide, instead of 256, however 32 simd registers are available instead of the 16 of avx2. This means that you can maintain the same blocking patterns of the avx2 implementation, while using roughly double the registers. 
Just make sure that you are complying with the armv8 clang macos ABI, according to which vector registers v8 through v15 should be saved by the callee. Therefore prioritize using other vector registers, or push to the stack.
- armv8 greatly simplifies broadcasting logic, because it allows you to index into specific lanes of vector registers. Therefore shuffle+broadcast or load+broadcast programming patterns should be avoided.

For a reference on how to deal with on-the-fly transposition (which you will perform to exploit symmetry of the result) you can have a look at:
- transpose_th16 in misc.s, which is the transposition kernel.
- spdinv_UUt_kernel_th16 in spdinv.s.

You can find an utility (syrk.cpp in test) that allows you to check correctness and assess performance of your implementation. Run the utility on the configurations:
- --n 5 --k 5 --nreps 22
- --n 6 --k 6 --nreps 20
syrk should outperform fma_mm in both cases. Note that you should not change the content of the syrk file (i am saying that because you may find things that could be interpreted as bugs, but are actually intentional).