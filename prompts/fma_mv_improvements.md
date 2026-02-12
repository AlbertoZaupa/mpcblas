Before addressing the request in this prompt, read carefully README.md, which contains crucial information about this repository.

I would like you to narrow down on trying to improve performance of the fma_mv routines for TH = 16. Currently, they are quite far from the theoretical limit, essentially because either:
- reduction logic (in the cast of fma_mv_t routines) adds a significant overhead.
- the fact that tiles are not particularly tall introduces dependency chains in the stream of fma instructions, which prevents us from saturating computational units.
I would like you to try to improve their performance. You can try out different ideas in order to achieve this, I will only give you a hint for the fma_mv_n routines.

The hint is that we can increase ILP by keeping more than one accumulator per component of the output, and performing a simple reduction at the end. An example would be to keep one accumulator for contributions from columns of even index and one for columns of odd index. You may try out this idea for different numbers of accumulators (probly 4 will be best, given that you should assume that the chip executing the code can issue 2 avx2 fmas per cycle, with a latency of 8 cycles, thus 8 independent fmas are needed to saturate). 
If you implement this idea, you will assume that the number of columns of the input is a multiple of the number of accumulators that you are keeping. In order to comply with the naming conventions that hold in this repository, you will therefore have to add the label "c$C" to the name of the routine, where $C is the number of accumulators.

You should implement these changes for the avx2 gcc linux target (this is the platform you are currently running on).

You should use the fma_mv utility to test the correctness of your implementations and assess whether your changes led to performance improvements.