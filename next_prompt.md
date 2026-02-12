Before addressing what I am asking in this prompt, please have a careful read of README.md, which contains essential information about this project.

I need your help in porting an API change involving fma routines to the armv8 clang macos platform (which is the one you are currently running on). Previously such routines would take 3 pointers:
- p1 the destination, as well as the 1 operand in the addition
- p2 one of the tensors involved in the multiplication
- p3 the other tensor involved in the multiplication
After the API change these routines take 4 pointers as inputs, allowing to specify a different memory location for the destination and the first operand in the addition. For example, fma_mv routines that compute y + A x now take the 4 pointers:
- dst, where we store y + Ax
- y
- A
- x
Note that all fma routines were involved in this API change.

The tricky part in making this API change is that we need to modify the register usage of a lot of assembly code (I am refering to integer registers used as pointers or for indexing). Your only concern is to implement the API change for armv8/clang_macos (you can see that the migration has been implemented already for avx2).

After you are done with the port, you should check that you didn't introduce any bugs in the code by running the various utilities in the test folder. At the same time you need to make sure that NO performance regeressions took place. A performance regression is an indication of a mistake in the the process of rewriting the code.