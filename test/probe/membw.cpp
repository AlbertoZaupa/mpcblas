#include <iostream>
#include <chrono>
#include <mempool.h>

using namespace std;
constexpr u32 L1_size = 1 << 15;
constexpr u32 L2_size = 1 << 18;

extern "C" void memread(void* p, u64 nbytes);

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --nbytes <uint>  (log2 of) Number of bytes to read.\n"   
              << "  --nruns  <uint>  (log2 of) Number of repetitions\n";
}

int main(i32 argc, char** argv) {
	u64 nbytes = 1 << 16;
	u32 nruns = 1 << 20;
	for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } 
        else if (arg == "--nbytes") {
            if (i + 1 < argc) { 
                nbytes = ((u64) 1) << ((u64) std::stoi(argv[++i]));
            } else {
                std::cerr << "--nbytes requires a value argument.\n";
                return 1;
            }
        } 
        else if (arg == "--nruns") {
            if (i + 1 < argc) {
                nruns = ((u64) 1) << ((u64) std::stoi(argv[++i]));
            } else {
                std::cerr << "--nruns requires a value (0 or 1).\n";
                return 1;
            }
        } 
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }
	
	mempool pool;
	mempool_init(&pool, nbytes, 1);
	f32* data = (f32* ) mempool_alloc_64B_aligned(&pool, nbytes);
	for (u32 i=0; i<(nbytes >> 2); i++) data[i] = i / nbytes;

	std::cout << "Estimating membory bandwidth.\n";
	if (nbytes <= L1_size) 
		std::cout << "Data fits in L1 cache.\n";
	else if (nbytes <= L2_size)
		std::cout << "Data fits in L2 cache.\n";
	else
		std::cout << "Data neither fits in L1 or L2 cache.\n";

	auto start = chrono::high_resolution_clock::now();
	for (u32 r=0; r < nruns; r++)
		memread(data, nbytes);
	auto end = chrono::high_resolution_clock::now();
	f64 total = chrono::duration<f64, std::nano>(end - start).count();

	f64 avg_time_ns = total / nruns;
	std::cout << "Average read time: " << avg_time_ns << " ns\n";
	std::cout << "Estimated memory bandwidth on " << (nbytes >> 10) << " Kb: "<< nbytes / avg_time_ns << " Gib/s\n";

	return 0;	
}
