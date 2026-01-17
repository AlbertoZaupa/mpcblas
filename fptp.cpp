#include <iostream>
#include <chrono>
#include <common.h>

using namespace std;

extern "C" void crunchaway(u64 nfmas);

/*
NOTE: on Intel Core Ultra 7 265U, if nfmas ~ 1 << 31, the kernel 
starts swapping out aggressively the process, corrupting the 
estimate of floating point throughput. This is most likely because
the process is not reading from / writing to memory.
It' however pretty clear that the processor has 2 fp ports. Given
the maximum CPU frequency ~5.3 clocks/ns, the peak floating point 
throughput is ~85 Gfmas/s.
*/

int main(i32 argc, char** argv) {
	u64 nfmas = (1 << 30);
    u32 nreps = 1 << 5;
	if (argc >= 2) 
		nfmas = ((u64)1) << ((u64)atoi(argv[1]));
    if (argc >= 3)
        nreps = 1 << atoi(argv[2]);
	
	std::cout << "Estimating floating point throughput.\n" << nfmas << " fused multiply-add operations will be performed.";
	std::cout << "\n"; // Trying to trigget the kernel as much as possible

	auto start = chrono::high_resolution_clock::now();
	for (u32 r=0; r<nreps; r++) crunchaway(nfmas);
	auto end = chrono::high_resolution_clock::now();
	f64 time_ns = chrono::duration<f64, std::nano>(end - start).count() / nreps;

    f64 fmas_ns = nfmas / time_ns;
    f64 fmas_clock = fmas_ns / CLOCK_RATE;
    std::cout << "Estimated G-fmas per second: " << fmas_ns << "\n";
    std::cout << "Estimated fmas per clock: " << fmas_clock << "\n";

	return 0;	
}
