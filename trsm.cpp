/*
 * trsm.cpp – Benchmark and correctness test for trsm_right (X L' = B).
 *
 * Parameters (all in log2 scale unless noted):
 *   --n  <uint>   (log2 of) number of rows of the system
 *   --m  <uint>   (log2 of) number of columns in B
 *   --nreps <uint> (log2 of) number of repetitions for timing
 *   --check <0/1>  Enable correctness check (0=off, 1=on)
 *   --th <uint>    Tile height (only 16 supported right now)
 *   --help         Show usage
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
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --n <uint>      (log2 of) number of rows of X, B\n"
              << "  --m <uint>      (log2 of) number of columns of X, B (= size of L)\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --th <uint>     Tile height (only 16 right now)\n"
              << "  --help          Show this message\n";
}

int main(int argc, char** argv) {
    u64 n     = 64;
    u64 m     = 64;
    u64 nreps = 1 << 16;
    u64 th    = 16;
    bool check_correctness = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--n") {
            if (i + 1 < argc) n = 1 << std::stoi(argv[++i]);
        } else if (arg == "--m") {
            if (i + 1 < argc) m = 1 << std::stoi(argv[++i]);
        } else if (arg == "--nreps") {
            if (i + 1 < argc) nreps = ((u64) 1) << ((u64) std::stoi(argv[++i]));
        } else if (arg == "--check") {
            if (i + 1 < argc) check_correctness = std::stoi(argv[++i]) != 0;
        } else if (arg == "--th") {
            if (i + 1 < argc) th = std::stoi(argv[++i]);
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    std::cout << "Running TRSM Right Benchmark (X L' = B)\n";
    std::cout << "n = " << n << ", m = " << m
              << ", nreps = " << nreps << ", th = " << th << "\n";

    if (th != 16) {
        std::cerr << "Error: Only TH=16 is supported right now.\n";
        return 1;
    }
    if (n % th != 0) {
        std::cerr << "Error: n must be a multiple of TH (" << th << ").\n";
        return 1;
    }
    if (m % th != 0) {
        std::cerr << "Error: m must be a multiple of TH (" << th << ").\n";
        return 1;
    }

    // Function pointer for dispatch (currently only th16)
    void (*trsm_impl)(f32*, f32*, f32*, u64, u64) = trsm_right_th16;

    // Memory: L (m*m), H (m*m), B (n*m), X (n*m), B_copy (n*m), X_ref (n*m)
    u64 L_elems = m * m;
    u64 BX_elems = n * m;
    u64 total_bytes = (L_elems * 2 + BX_elems * 4) * sizeof(f32) + 256;

    mempool pool;
    mempool_init(&pool, total_bytes);

    f32* H      = (f32*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f32));
    f32* L      = (f32*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f32));
    f32* B      = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));
    f32* X      = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));
    f32* B_copy = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));

    // Build a random positive-definite matrix P = H H^T + I, then Cholesky-factor it.
    for (u64 i = 0; i < L_elems; ++i) H[i] = (f32) rand() / RAND_MAX;

    f32* P = L; // reuse L buffer temporarily for P
    memset(P, 0, L_elems * sizeof(f32));
    fma_mm_nt_baseline(P, H, H, m, m, m, th);
    add_identity(P, m, th);

    // Factor: L <- chol(P).  cholesky_th16 overwrites P into L in-place.
    memset(L, 0, L_elems * sizeof(f32));
    cholesky_reference(L, P, m, th);

    // Build random B
    for (u64 i = 0; i < BX_elems; ++i) B[i] = (f32) rand() / RAND_MAX;

    if (check_correctness) {
        std::cout << "Checking correctness ... ";

        // Reference solve
        f32* X_ref = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));
        memset(X_ref, 0, BX_elems * sizeof(f32));
        trsm_right_reference(B, X_ref, L, n, m, th);

        // Optimised solve
        memcpy(B_copy, B, BX_elems * sizeof(f32));
        memset(X, 0, BX_elems * sizeof(f32));
        trsm_impl(B_copy, X, L, n, m);

        i32 mismatch_idx;
        if ((mismatch_idx = equal_within_tol(X_ref, X, BX_elems)) >= 0) {
            std::cerr << "FAILED!\n";
            u64 row, col;
            linear_tiled_idx_to_row_major(th, m, (u64)mismatch_idx, &row, &col);
            std::cerr << "First mismatch at row = " << row << " col = " << col << "\n";
            std::cerr << "got " << X[mismatch_idx]
                      << " expected " << X_ref[mismatch_idx] << "\n";
            exit(1);
        }
        std::cout << "OK!\n";
    } else {
        std::cout << "Skipping correctness check.\n";
    }

    // Benchmark
    // Warmup
    memcpy(B_copy, B, BX_elems * sizeof(f32));
    memset(X, 0, BX_elems * sizeof(f32));
    trsm_impl(B_copy, X, L, n, m);

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) trsm_impl(B_copy, X, L, n, m);
    auto end = chrono::high_resolution_clock::now();

    f64 total_ns = chrono::duration<f64, std::nano>(end - start).count();
    f64 avg_time_ns = total_ns / nreps;

    // Flop count: n * m * (m-1) / 2 FMAs  (forward substitution)
    f64 nfmas = (f64)n * (f64)m * ((f64)m - 1.0) / 2.0;
    std::cout << "Avg time: " << avg_time_ns / 1e3 << " us\n";
    std::cout << "Estimated Gfma/s: " << nfmas / avg_time_ns << "\n";

    mempool_free(&pool);
    return 0;
}
