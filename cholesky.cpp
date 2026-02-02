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
    u64 nreps = 1 << 21;
    u32 th = 8;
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
        } else if (arg == "--th") {
             if (i + 1 < argc) th = std::stoi(argv[++i]);
        }
    }

    std::cout << "Running Cholesky Benchmark\n";
    std::cout << "n = " << n << ", nreps = " << nreps << ", th = " << th << "\n";
    if (n % th != 0) {
        std::cerr << "Error: n must be a multiple of TH (" << th << ").\n";
        return 1;
    }
    if (th != 8 && th != 16) {
        std::cerr << "Error: Only TH=8 and TH=16 are supported.\n";
        return 1;
    }

    // Function pointers for dynamic dispatch
    void (*cholesky_impl)(f32*, f32*, u32) = (th == 8) ? cholesky_th8 : cholesky_th16;

    mempool pool;
    mempool_init(&pool, (n*n * 5) * 4 + 64); // Allocate enough space

    // pointers
    f32* H = (f32*) mempool_alloc_64B_aligned(&pool, n*n*sizeof(f32));
    f32* P = (f32*) mempool_alloc_64B_aligned(&pool, n*n*sizeof(f32));
    f32* L = (f32*) mempool_alloc_64B_aligned(&pool, n*n*sizeof(f32));
    f32* P_copy = (f32*) mempool_alloc_64B_aligned(&pool, n*n*sizeof(f32));

    // Initialize H with random values
    for (u32 i = 0; i < n*n; ++i) H[i] = (f32) rand() / RAND_MAX;
    f32 max = -1.0;
    for (u32 i=0; i<n*n; ++i) 
        if (H[i] > max) max = H[i];
    std::cout << max << "\n";

    // Construct P = H * H^T + I
    // Zero P first
    memset(P, 0, n*n*sizeof(f32));
    memset(L, 0, n*n*sizeof(f32));
    fma_mm_nt_baseline(P, H, H, n, n, n, th); // P is TH=8 here (assumed default from fma)
    add_identity(P, n, th);

    // Save P to P_copy because cholesky destroys P
    memcpy(P_copy, P, n*n*sizeof(f32));

    if (check_correctness) {
        std::cout << "Checking correctness ... ";
        
        // Run optimized cholesky (P is modified)
        cholesky_impl(L, P, n);

        // Run reference cholesky on original P (P_copy)
        f32* L_ref = (f32*) mempool_alloc_64B_aligned(&pool, n*n*sizeof(f32));
        memset(L_ref, 0, n*n*sizeof(f32));
        cholesky_reference(L_ref, P_copy, n, th);

        // Compare L and L_ref
        mask_out_upper_triangular_part(L, n, th);
        i32 mismatch_idx;
        if ((mismatch_idx = equal_within_tol(L_ref, L, n*n)) >= 0) {
            std::cerr << "FAILED!\n";
            u32 row, col;
            linear_tiled_idx_to_row_major(th, n, mismatch_idx, &row, &col);
            std::cerr << "First mismatch at row = " << row << " col = " << col << "\n";
            std::cerr << "got " << L[mismatch_idx] << " expected " << L_ref[mismatch_idx] << "\n";
            exit(1);
        }
        std::cout << "OK!\n";
    }

    // Benchmark

    // Warmup
    memcpy(P, P_copy, n*n*sizeof(f32));
    cholesky_impl(L, P, n);

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) cholesky_impl(L, P, n);
    auto end = chrono::high_resolution_clock::now();

    f64 total_ns = chrono::duration<f64, std::micro>(end - start).count() * 1e3;
    f64 avg_time_ns = total_ns / nreps;

    // Flops: n^3 / 3
    // "cholesky requires n^3/3 flops" (User prompt).
    f64 ops = (f64)n * n * n / 3.0;
    std::cout << "Estimated GFLOPS / s: " << ops / avg_time_ns << "\n";

    return 0;
}
