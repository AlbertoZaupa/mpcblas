Before addressing what I am asking in this prompt, please have a careful read of README.md, which contains essential information about this project.

I need your help in making a conceptually very simple refactor to this repository, which involves changing a basic aspect of the API of fused multiply add operations (that is fma_mm and fma_mv). Currently such routines take as arguments 3 pointers:

p1 which is the destination, as well as the 1 operand in the addition
p2 which is one of the tensors involved in the multiplication
p3 which is the other tensor involved in the multiplication I would like to change the API so that these routines take 4 pointers as inputs, allowing to specify a different memory location for the destination and the first operand in the addition. For example, fma_mv routines that compute y + A x should take the 4 pointers:
dst, where we will store y + Ax
y
A
x Note that all fma routines should be involved in this API change.
The tricky part in making this API change is that we need to modify the register usage of a lot of assembly code (I am refering to integer registers used as pointers or for indexing). The codebase has a lot of assembly code, thus we should proceed one step at a time. Now you will only focus on changing the assembly for avx gcc linux (which is the platform you are running on), as well as all the C/C++ code that uses these utilities. We will deal with armv8 code later.

An important note, your job is not to modify the fma kernels by adding an initial loop where you copy the stand-alone operand of the sum into the destination address. This would introduce completely redundant memory traffic.
Basically all fma routines involve the basic pattern of:
- load from memory the first operand (from p1).
- compute and accumulate in registers.
- store to p1.
You simply need to change from which pointer we load into registers. We will load from the standalone operand, and when we are done we save to the destination address.
Instead fma_mv_t routines that accumulate dot products, we employ a slightly different pattern, where we only load from the first operand once the reduction is complete. However, the basic logic above applies here, when you are about to conclude the computation of a given output element you will load from the first operand, but store to the destination pointer.

After you are done with the port, you should check that you didn't introduce any bugs in the code by running the various utilities in the test folder. At the same time you need to make sure that NO performance regeressions took place. A performance regression is an indication of a mistake in the the process of rewriting the code.