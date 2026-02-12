Before addressing the requests in this prompt, have a careful look at the README.md file, which contains crucial information about this codebase.

I would like you to implement a transpose routine for matrices stored in tiled format with TH = 16. The routine should be implemented in avx2 assembly and it should strive to achieve maximal performance. You can find an example of transposition logic for this architecture in asm/avx2/gcc_linux/spdinv.s.

In order to verify correctness and address performance for your implementation, you should implement a simple utility that closely resembles the structure of the ones that you find the "test" directory. 
In order to help you understand whether your implementation is performant, you should write a simple routine that will just read and store back the same amount of memory as the transpose code, without doing any computation. Timing this routine will give you a lower bound on how fast your transpose kernel can be, and a good implementation should be able to get quite close to the lower bound, by interlieving transpose logic with memory accesses. 
The utility (whose source should be called transpose.cpp) should time both the transpose kernel and the comparison code. Focus your performance analysis on nrows = 32,64 and ncolumns = 32,64, running for about 2^24 repetitions.
The utility should allow the user to choose the value of TH through a --th flag, which for now should be constrained to be equal to 16.

You should also implement some tests in testrunner that verify correctness of the transpose kernel for various matrix sizes.
