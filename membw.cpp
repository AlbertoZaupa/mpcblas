#include <iostream>
#include <chrono>
#include <common.h>

using namespace std;

extern "C" void memread(void* p, u64 nbytes);

int main(i32 argc, char** argv) {
	u64 nbytes = 1 << 16;
	u32 nruns = 1 << 20;
	if (argc >= 2)
		nbytes = 1 << atoi(argv[1]);	
	if (argc >= 3)
		nruns = 1 << atoi(argv[2]);
	f32* data = new f32[(nbytes >> 2) + 16];
	data = (f32*) ((((u64) data) >> 6) << 6);
	for (u32 i=0; i<(nbytes >> 2); i++) data[i] = i / nbytes;

	std::cout << "Estimating membory bandwidth.\n";
	if (nbytes < (1 << 15)) 
		std::cout << "Data fits in L1 cache.\n";
	else if (nbytes < (1 << 21))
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
