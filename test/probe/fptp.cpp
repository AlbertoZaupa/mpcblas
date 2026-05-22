#include <iostream>
#include <chrono>
#include <defs.h>

using namespace std;

constexpr u32 CLOCK_RATE = 5.0;

extern "C" void crunchaway(u64 nfmas);

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --nfmas <uint>  (log2 of) Total number of fmas to perform.\n"   
              << "  --nruns <uint>  (log2 of) Number of repetitions\n";
}

int main(i32 argc, char** argv) {
	u64 nfmas = (1 << 30);
    u32 nreps = 1 << 3;
	for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } 
        else if (arg == "--nfmas") {
            if (i + 1 < argc) { 
                nfmas = ((u64) 1) << ((u64) std::stoi(argv[++i]));
            } else {
                std::cerr << "--nfmas requires a value argument.\n";
                return 1;
            }
        } 
        else if (arg == "--nreps") {
            if (i + 1 < argc) {
                nreps = ((u64) 1) << ((u64) std::stoi(argv[++i]));
            } else {
                std::cerr << "--nreps requires a value (0 or 1).\n";
                return 1;
            }
        } 
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }
	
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
