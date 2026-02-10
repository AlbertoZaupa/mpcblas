/*
 * pinv.cpp – Correctness test and benchmark for pinv_th16.
 *
 * Computes the inverse of a symmetric positive definite matrix P
 * stored in TH=16 tiled format.
 *
 * 1. Generates P = H * H' + I (guaranteed positive definite).
 * 2. Runs pinv_th16 on P and compares against pinv_reference.
 * 3. Optionally benchmarks pinv_th16.
 *
 * Parameters:
 *   --n <uint>      (log2 of) matrix dimension
 *   --N <uint>      Direct matrix dimension (must be multiple of th)
 *   --th <uint>     Tile height (only 16 supported)
 *   --nreps <uint>  (log2 of) repetitions for timing
 *   --check <0/1>   Enable correctness check (default: 1)
 *   --help          Show usage
 */

#include <chrono>
#include <iostream>
#include <cstring>
#include <cmath>
#include <common.h>
#include <utils.h>
#include <mempool.h>

using namespace std;

void printUsage(const char* progName) {
    cout << "Usage: " << progName << " [options]\n"
         << "Options:\n"
         << "  --n <uint>      (log2 of) matrix dimension\n"
         << "  --N <uint>      Direct matrix dimension (must be multiple of th)\n"
         << "  --th <uint>     Tile height (only 16 supported currently)\n"
         << "  --nreps <uint>  (log2 of) repetitions for timing\n"
         << "  --check <0/1>   Enable correctness check (default: 1)\n"
         << "  --help          Show this message\n";
}

int main(int argc, char** argv) {
    u64 n = 32;
    u64 nreps = 1 << 20;
    u64 th = 16;
    bool check_correctness = true;

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--help") { printUsage(argv[0]); return 0; }
        else if (arg == "--n" && i + 1 < argc) n = 1 << stoi(argv[++i]);
        else if (arg == "--N" && i + 1 < argc) n = stoi(argv[++i]);
        else if (arg == "--th" && i + 1 < argc) th = stoi(argv[++i]);
        else if (arg == "--nreps" && i + 1 < argc) nreps = ((u64)1) << ((u64)stoi(argv[++i]));
        else if (arg == "--check" && i + 1 < argc) check_correctness = stoi(argv[++i]) != 0;
        else { cerr << "Unknown argument: " << arg << "\n"; printUsage(argv[0]); return 1; }
    }

    if (th != 16) {
        cerr << "Error: only --th 16 is currently supported.\n";
        return 1;
    }
    if (n % th != 0) {
        cerr << "Error: n must be a multiple of th (" << th << "), got " << n << "\n";
        return 1;
    }

    u64 nn = n * n;

    cout << "=== pinv Benchmark ===\n";
    cout << "n = " << n << ", th = " << th << ", nreps = " << nreps << "\n\n";

    // Allocate memory: H, P, P_copy, dst, ref, tmp
    mempool pool;
    mempool_init(&pool, nn * 7 * sizeof(f32) + 512);

    f32* H      = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* P      = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* P_copy = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* dst    = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* ref    = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* tmp    = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));

    // Generate random H
    for (u64 i = 0; i < nn; ++i) H[i] = (f32)rand() / RAND_MAX;

    // Construct P = H * H' + I (in tiled format)
    memset(P, 0, nn * sizeof(f32));
    fma_mm_nt_baseline(P, H, H, n, n, n, th);
    add_identity(P, n, th);

    // Save P for benchmarking (pinv_th16 destroys P)
    memcpy(P_copy, P, nn * sizeof(f32));

    if (check_correctness) {
        cout << "Checking correctness ... ";

        // Run reference
        f32* P_ref = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
        memcpy(P_ref, P_copy, nn * sizeof(f32));
        pinv_reference(ref, P_ref, tmp, n, th);

        // Run optimized
        memcpy(P, P_copy, nn * sizeof(f32));
        pinv_th16(dst, P, n);

        // Compare
        i32 mismatch_idx = equal_within_tol(ref, dst, nn);
        if (mismatch_idx >= 0) {
            cerr << "FAILED!\n";
            u64 row, col;
            linear_tiled_idx_to_row_major(th, n, (u64)mismatch_idx, &row, &col);
            cerr << "  First mismatch at row=" << row << " col=" << col << "\n";
            cerr << "  got " << dst[mismatch_idx] << " expected " << ref[mismatch_idx] << "\n";
            mempool_free(&pool);
            return 1;
        }
        cout << "OK!\n";
    }

    // Benchmark
    // Warmup
    memcpy(P, P_copy, nn * sizeof(f32));
    pinv_th16(dst, P, n);

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) {
        memcpy(P, P_copy, nn * sizeof(f32));
        pinv_th16(dst, P, n);
    }
    auto end = chrono::high_resolution_clock::now();

    f64 total_ns = chrono::duration<f64, nano>(end - start).count();
    f64 avg_time_ns = total_ns / nreps;

    // pinv involves: cholesky (n^3/3), trsm (n^3), matmul (n^3) ≈ 7n^3/3 total
    f64 ops = 7.0 * (f64)n * n * n / 3.0;
    cout << "Average time: " << avg_time_ns / 1e3 << " us\n";
    cout << "Equivalent Gflop/s: " << ops / avg_time_ns << "\n";

    mempool_free(&pool);
    return 0;
}
