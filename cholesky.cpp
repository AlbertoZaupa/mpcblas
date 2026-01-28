#include <chrono>
#include <iostream>
#include <cmath>
#include <cstring>
#include <common.h>
#include <utils.h>
#include <mempool.h>

using namespace std;

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --n <uint>      (log2 of) matrix size (nxn)\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --help          Show this message\n";
}

int main(int argc, char** argv) {
    u32 n = 32;
    u64 nreps = 1 << 24;
    bool check_correctness = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--n") {
             if (i + 1 < argc) n = 1 << std::stoi(argv[++i]);
        } else if (arg == "--nreps") {
             if (i + 1 < argc) nreps = ((u64) 1) << ((u64) std::stoi(argv[++i]));
        } else if (arg == "--check") {
             if (i + 1 < argc) check_correctness = std::stoi(argv[++i]) != 0;
        }
    }

    std::cout << "Running Cholesky Benchmark\n";
    std::cout << "n = " << n << ", nreps = " << nreps << "\n";
    if (n % 8 != 0) {
        std::cerr << "Error: n must be a multiple of 8.\n";
        return 1;
    }

    mempool pool;
    mempool_init(&pool, (n*n * 5) * 4 + 64); // Allocate enough space

    // pointers
    f32* H = (f32*) mempool_alloc_64B_aligned(&pool, n*n*sizeof(f32));
    f32* P = (f32*) mempool_alloc_64B_aligned(&pool, n*n*sizeof(f32));
    f32* L = (f32*) mempool_alloc_64B_aligned(&pool, n*n*sizeof(f32));
    f32* P_copy = (f32*) mempool_alloc_64B_aligned(&pool, n*n*sizeof(f32));

    // Initialize H with random values
    for (u32 i = 0; i < n*n; ++i) H[i] = (f32) rand() / RAND_MAX;

    // Construct P = H * H^T + I
    // Zero P first
    memset(P, 0, n*n*sizeof(f32));
    memset(L, 0, n*n*sizeof(f32));
    fma_mm_nt(P, H, H, n, n, n);
    add_identity(P, n, 8);

    // Save P to P_copy because cholesky destroys P
    memcpy(P_copy, P, n*n*sizeof(f32));

    if (check_correctness) {
        std::cout << "Checking correctness ... ";
        
        // Run optimized cholesky (P is modified)
        cholesky_th8(L, P, n);

        // Run reference cholesky on original P (P_copy)
        f32* L_ref = (f32*) mempool_alloc_64B_aligned(&pool, n*n*sizeof(f32));
        memset(L_ref, 0, n*n*sizeof(f32));
        cholesky_reference_th8(L_ref, P_copy, n);

        // Compare L and L_ref
        i32 mismatch_idx;
        if ((mismatch_idx = equal_within_tol(L_ref, L, n*n)) >= 0) {
            std::cerr << "FAILED!\n";
            u32 row, col;
            linear_tiled8_idx_to_row_major(n, mismatch_idx, &row, &col);
            std::cerr << "First mismatch at row = " << row << " col = " << col << "\n";
            std::cerr << "got " << L[mismatch_idx] << " expected " << L_ref[mismatch_idx] << "\n";
            exit(1);
        }
        std::cout << "OK!\n";
    }

    // Benchmark

    // Warmup
    memcpy(P, P_copy, n*n*sizeof(f32));
    cholesky_th8(L, P, n);

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) {
        //memset(L, 0, n*n*sizeof(f32));
        //memcpy(P, P_copy, n*n*sizeof(f32));
        cholesky_th8(L, P, n);
    }
    auto end = chrono::high_resolution_clock::now();

    f64 total_ns = chrono::duration<f64, std::micro>(end - start).count() * 1e3;
    f64 avg_time_ns = total_ns / nreps;

    // Flops: n^3 / 3
    // "cholesky requires n^3/3 flops" (User prompt).
    f64 ops = (f64)n * n * n / 3.0;
    std::cout << "Estimated GFLOPS / s: " << ops / avg_time_ns << "\n";

    return 0;
}
