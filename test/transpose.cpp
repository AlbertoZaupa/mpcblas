#include <chrono>
#include <iostream>
#include <cstring>
#include <cmath>
#include <linalg.h>
#include <utils.h>

using namespace std;

/*
Transpose benchmark utility.

Times the AVX2 transpose_th16 kernel and compares it against
a simple memory read-write baseline (memreadwrite_th16) that
touches the same number of bytes without performing any computation.

Usage:
  transpose.out [options]

Options:
  --n <uint>      (log2 of) number of rows of the source matrix
  --m <uint>      (log2 of) number of columns of the source matrix
  --nreps <uint>  (log2 of) number of repetitions for timing
  --check <0/1>   Enable correctness check (0=off, 1=on)
  --th <uint>     Tile height (only 16 supported currently)
  --help          Show this message

Note: n and m are provided in log2 domain; nreps likewise.
*/

void printUsage(const char* progName) {
    cout << "Usage: " << progName << " [options]\n"
         << "Options:\n"
         << "  --n <uint>      (log2 of) number of rows\n"
         << "  --m <uint>      (log2 of) number of columns\n"
         << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
         << "  --check <0/1>   Enable correctness check (default: 1)\n"
         << "  --th <uint>     Tile height (only 16 right now)\n"
         << "  --help          Show this message\n";
}

int main(int argc, char** argv) {
    u64 n     = 64;
    u64 m     = 64;
    u64 nreps = 1 << 24;
    u64 th    = 16;
    bool check_correctness = true;

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--n") {
            if (i + 1 < argc) n = 1 << stoi(argv[++i]);
        } else if (arg == "--m") {
            if (i + 1 < argc) m = 1 << stoi(argv[++i]);
        } else if (arg == "--nreps") {
            if (i + 1 < argc) nreps = ((u64) 1) << ((u64) stoi(argv[++i]));
        } else if (arg == "--check") {
            if (i + 1 < argc) check_correctness = stoi(argv[++i]) != 0;
        } else if (arg == "--th") {
            if (i + 1 < argc) th = stoi(argv[++i]);
        } else {
            cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    cout << "=== Transpose Benchmark (TH=" << th << ") ===\n";
    cout << "n = " << n << ", m = " << m
         << ", nreps = " << nreps << ", th = " << th << "\n";

    if (th != 16) {
        cerr << "Error: Only TH=16 is supported right now.\n";
        return 1;
    }
    if (n % th != 0) {
        cerr << "Error: n must be a multiple of TH (" << th << ").\n";
        return 1;
    }
    if (m % th != 0) {
        cerr << "Error: m must be a multiple of TH (" << th << ").\n";
        return 1;
    }

    u64 src_elems = n * m;
    u64 dst_elems = m * n;  // same count, but conceptually m x n
    u64 total_bytes = (src_elems + dst_elems * 2) * sizeof(f32) + 64;

    mempool pool;
    mempool_init(&pool, total_bytes);

    f32* src = (f32*) mempool_alloc_64B_aligned(&pool, src_elems * sizeof(f32));
    f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, dst_elems * sizeof(f32));
    f32* dst_baseline = (f32*) mempool_alloc_64B_aligned(&pool, dst_elems * sizeof(f32));

    // Fill source with random data
    for (u64 i = 0; i < src_elems; ++i) src[i] = (f32) rand() / RAND_MAX;

    // ---- Correctness check ----
    if (check_correctness) {
        cout << "Checking correctness ... ";

        f32* ref = (f32*) malloc(dst_elems * sizeof(f32));
        memset(ref, 0, dst_elems * sizeof(f32));
        transpose_reference(ref, src, n, m, th);

        memset(dst, 0, dst_elems * sizeof(f32));
        transpose_th16(dst, src, n, m);

        i32 mismatch_idx = equal_within_tol(ref, dst, dst_elems);
        if (mismatch_idx >= 0) {
            cerr << "FAILED!\n";
            u64 row, col;
            // dst is m x n matrix
            linear_tiled_idx_to_row_major(th, n, (u64)mismatch_idx, &row, &col);
            cerr << "First mismatch at linear idx " << mismatch_idx
                 << " (row=" << row << ", col=" << col << ")\n";
            cerr << "got " << dst[mismatch_idx]
                 << " expected " << ref[mismatch_idx] << "\n";
            free(ref);
            mempool_free(&pool);
            return 1;
        }
        cout << "OK!\n";
        free(ref);
    } else {
        cout << "Skipping correctness check.\n";
    }

    u64 total_data_bytes = src_elems * sizeof(f32) * 2; // read + write

    // ---- Benchmark: memory baseline ----
    {
        // Warmup
        memreadwrite_th16(dst_baseline, src, n, m);

        auto start = chrono::high_resolution_clock::now();
        for (u64 r = 0; r < nreps; ++r)
            memreadwrite_th16(dst_baseline, src, n, m);
        auto end = chrono::high_resolution_clock::now();

        f64 total_ns = chrono::duration<f64, nano>(end - start).count();
        f64 avg_time_ns = total_ns / nreps;

        cout << "\n--- Memory baseline (read+write, no transpose) ---\n";
        cout << "  Avg time:  " << avg_time_ns / 1e3 << " us\n";
        cout << "  Bandwidth: " << (f64)total_data_bytes / avg_time_ns << " GB/s\n";
    }

    // ---- Benchmark: transpose kernel ----
    {
        // Warmup
        transpose_th16(dst, src, n, m);

        auto start = chrono::high_resolution_clock::now();
        for (u64 r = 0; r < nreps; ++r)
            transpose_th16(dst, src, n, m);
        auto end = chrono::high_resolution_clock::now();

        f64 total_ns = chrono::duration<f64, nano>(end - start).count();
        f64 avg_time_ns = total_ns / nreps;

        cout << "\n--- Transpose kernel ---\n";
        cout << "  Avg time:  " << avg_time_ns / 1e3 << " us\n";
        cout << "  Bandwidth: " << (f64)total_data_bytes / avg_time_ns << " GB/s\n";
    }

    mempool_free(&pool);
    return 0;
}
