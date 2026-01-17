#include <chrono>
#include <iostream>
#include "common.h"

extern "C" void fma_mv_rpm_minimal_sw_pipeline(f32* y, f32* A, f32* x, u32 n);
using namespace std;

i32 main(i32 argc, char** argv) {
    u32 n = 64;
    u32 nreps = 1 << 5;
    if (argc >= 2) n = atoi(argv[1]);
    if (argc >= 3) nreps = 1 << atoi(argv[2]);

    u32 nfloats = 2*n + n*n;
    f32* y = new f32[nfloats];
    f32* A = y + n;
    f32* x = A + n*n;
    for (u32 i=0; i<nfloats; i++) y[i] = i / nfloats;

    auto start = chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; r++) fma_mv_rpm_minimal_sw_pipeline(y, A, x, n);
    auto end = chrono::high_resolution_clock::now();

    f64 avg_time_ns = chrono::duration<f64, std::nano>(end - start).count() / nreps;
    u32 nfmas = n*n;
    std::cout << "Estimated Gfma/s on fma_mv: " << avg_time_ns / nfmas << "\n";
}