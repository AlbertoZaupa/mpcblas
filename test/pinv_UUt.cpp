/*
 * pinv_UUt.cpp – Correctness test and benchmark for pinv_UUt_kernel_th16.
 *
 * Computes dst = U * U' where U is upper triangular, TH=16 tiled.
 * Compares three kernel variants:
 *   0: pinv_UUt_kernel_th16       (tri-aware + symmetry exploit)
 *   1: pinv_UUt_kernel_nosym_th16 (tri-aware, no symmetry)
 *   2: fma_mm_nt_16x4_th16        (generic matmul, for reference timing)
 *
 * Parameters:
 *   --n <uint>      (log2 of) matrix dimension
 *   --N <uint>      Direct matrix dimension (must be multiple of 16)
 *   --nreps <uint>  (log2 of) repetitions for timing
 *   --check <0/1>   Enable correctness check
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

struct KernelInfo {
    const char* name;
    void (*kernel)(f32*, f32*, u64);
    bool is_mm;  // if true, uses the 6-arg fma_mm_nt signature instead
};

// Wrappers to unify signatures
static void wrap_fma_mm(f32* dst, f32* U, u64 n) {
    // Zero dst first since fma_mm_nt accumulates
    memset(dst, 0, n * n * sizeof(f32));
    fma_mm_nt_16x4_th16(dst, U, U, n, n, n);
}

KernelInfo kernels[] = {
    {"pinv_UUt (sym)",    pinv_UUt_kernel_th16,       false},
    {"pinv_UUt (nosym)",  pinv_UUt_kernel_nosym_th16, false},
    {"fma_mm_nt (generic)", wrap_fma_mm,              false},
};
const int NUM_KERNELS = sizeof(kernels) / sizeof(kernels[0]);

void printUsage(const char* progName) {
    cout << "Usage: " << progName << " [options]\n"
         << "Options:\n"
         << "  --n <uint>      (log2 of) matrix dimension\n"
         << "  --N <uint>      Direct matrix dimension (must be multiple of 16)\n"
         << "  --nreps <uint>  (log2 of) repetitions for timing\n"
         << "  --check <0/1>   Enable correctness check (default: 1)\n"
         << "  --id <uint>     Kernel ID (0-" << (NUM_KERNELS-1) << ")\n"
         << "  --help          Show this message\n"
         << "\nKernel IDs:\n";
    for (int i = 0; i < NUM_KERNELS; i++)
        cout << "  " << i << ": " << kernels[i].name << "\n";
}

int main(int argc, char** argv) {
    u64 n = 32;
    u64 nreps = 1 << 20;
    bool check_correctness = true;
    i32 kernel_id = -1;  // -1 = run all

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--help") { printUsage(argv[0]); return 0; }
        else if (arg == "--n" && i + 1 < argc) n = 1 << stoi(argv[++i]);
        else if (arg == "--N" && i + 1 < argc) n = stoi(argv[++i]);
        else if (arg == "--nreps" && i + 1 < argc) nreps = ((u64)1) << ((u64)stoi(argv[++i]));
        else if (arg == "--check" && i + 1 < argc) check_correctness = stoi(argv[++i]) != 0;
        else if (arg == "--id" && i + 1 < argc) kernel_id = stoi(argv[++i]);
        else { cerr << "Unknown argument: " << arg << "\n"; printUsage(argv[0]); return 1; }
    }

    if (n % 16 != 0) {
        cerr << "Error: n must be a multiple of 16, got " << n << "\n";
        return 1;
    }

    const u64 th = 16;
    u64 nn = n * n;

    cout << "=== pinv_UUt Benchmark ===\n";
    cout << "n = " << n << ", nreps = " << nreps << "\n\n";

    // Allocate memory
    mempool pool;
    mempool_init(&pool, nn * 6 * sizeof(f32) + 512);

    f32* U     = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* dst   = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* ref   = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));

    // Initialize U as random upper triangular in TH=16 tiled format
    memset(U, 0, nn * sizeof(f32));
    for (u64 i = 0; i < n; i++)
        for (u64 j = i; j < n; j++)
            U[to_tiled_idx(th, n, i, j)] = (f32)rand() / RAND_MAX - 0.5f;

    // Compute reference
    if (check_correctness) {
        memset(ref, 0, nn * sizeof(f32));
        pinv_UUt_reference(ref, U, n, th);
    }

    int k_start = (kernel_id >= 0) ? kernel_id : 0;
    int k_end   = (kernel_id >= 0) ? kernel_id + 1 : NUM_KERNELS;

    for (int k = k_start; k < k_end; k++) {
        cout << "--- Kernel " << k << ": " << kernels[k].name << " ---\n";

        if (check_correctness) {
            cout << "Checking correctness ... ";
            memset(dst, 0, nn * sizeof(f32));
            kernels[k].kernel(dst, U, n);

            i32 mismatch_idx = equal_within_tol(ref, dst, nn);
            if (mismatch_idx >= 0) {
                cerr << "FAILED!\n";
                u64 row, col;
                linear_tiled_idx_to_row_major(th, n, (u64)mismatch_idx, &row, &col);
                cerr << "  First mismatch at row=" << row << " col=" << col << "\n";
                cerr << "  got " << dst[mismatch_idx] << " expected " << ref[mismatch_idx] << "\n";
                // Don't return, continue to other kernels
                cout << "\n";
                continue;
            }
            cout << "OK!\n";
        }

        // Benchmark
        // Warmup
        kernels[k].kernel(dst, U, n);

        auto start = chrono::high_resolution_clock::now();
        for (u64 r = 0; r < nreps; r++)
            kernels[k].kernel(dst, U, n);
        auto end = chrono::high_resolution_clock::now();

        f64 avg_time_ns = chrono::duration<f64, nano>(end - start).count() / nreps;
        // Full matmul would be n^3 FMAs; triangular structure halves this
        f64 nfmas_full = (f64)n * n * n;
        cout << "  Avg time: " << avg_time_ns / 1e3 << " us\n";
        cout << "  Equivalent Gfma/s (full n^3): " << nfmas_full / avg_time_ns << "\n\n";
    }

    mempool_free(&pool);
    return 0;
}
