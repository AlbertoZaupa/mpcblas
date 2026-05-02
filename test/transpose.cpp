#include <chrono>
#include <iostream>
#include <cstring>
#include <cmath>
#include <linalg.h>
#include <utils.h>

using namespace std;

/*
Transpose benchmark utility.

Times the AVX2 s_transpose_th16 or d_transpose_th8 kernel and compares it against
a simple memory read-write baseline that
touches the same number of bytes without performing any computation.

Usage:
  transpose.out [options]

Options:
  --n <uint>      (log2 of) number of rows of the source matrix
  --m <uint>      (log2 of) number of columns of the source matrix
  --nreps <uint>  (log2 of) number of repetitions for timing
  --check <0/1>   Enable correctness check (0=off, 1=on)
  --th <uint>     Tile height / precision selector (16=f32, 8=f64)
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
         << "  --th <uint>     Tile height / precision selector (16=f32, 8=f64)\n"
         << "  --help          Show this message\n";
}

static void d_transpose_reference_local(f64* dst, f64* src, u64 nrows, u64 ncols, u64 th) {
    for (u64 i = 0; i < nrows; i++)
        for (u64 j = 0; j < ncols; j++)
            dst[to_tiled_idx(th, nrows, j, i)] = src[to_tiled_idx(th, ncols, i, j)];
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

    if (th != 16 && th != 8) {
        cerr << "Error: Only TH=16 (f32) and TH=8 (f64) are supported right now.\n";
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

    if (th == 16) {
        u64 total_bytes = (src_elems + dst_elems * 2) * sizeof(f32);

        mempool pool;
        mempool_init(&pool, total_bytes, 1);

        f32* src = (f32*) mempool_alloc_64B_aligned(&pool, src_elems * sizeof(f32));
        f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, dst_elems * sizeof(f32));
        f32* dst_baseline = (f32*) mempool_alloc_64B_aligned(&pool, dst_elems * sizeof(f32));

        for (u64 i = 0; i < src_elems; ++i) src[i] = (f32) rand() / RAND_MAX;

        if (check_correctness) {
            cout << "Checking correctness ... ";

            f32* ref = (f32*) malloc(dst_elems * sizeof(f32));
            memset(ref, 0, dst_elems * sizeof(f32));
            s_transpose_reference(ref, src, n, m, th);

            memset(dst, 0, dst_elems * sizeof(f32));
            s_transpose_th16(dst, src, n, m);

            i32 mismatch_idx = equal_within_tol(ref, dst, dst_elems);
            if (mismatch_idx >= 0) {
                cerr << "FAILED!\n";
                u64 row, col;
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

        u64 total_data_bytes = src_elems * sizeof(f32) * 2;

        {
            s_memcpy(dst_baseline, src, n*m);

            auto start = chrono::high_resolution_clock::now();
            for (u64 r = 0; r < nreps; ++r)
                s_memcpy(dst_baseline, src, n*m);
            auto end = chrono::high_resolution_clock::now();

            f64 total_ns = chrono::duration<f64, nano>(end - start).count();
            f64 avg_time_ns = total_ns / nreps;

            cout << "\n--- Memory baseline (read+write, no transpose) ---\n";
            cout << "  Avg time:  " << avg_time_ns / 1e3 << " us\n";
            cout << "  Bandwidth: " << (f64)total_data_bytes / avg_time_ns << " GB/s\n";
        }

        {
            s_transpose_th16(dst, src, n, m);

            auto start = chrono::high_resolution_clock::now();
            for (u64 r = 0; r < nreps; ++r)
                s_transpose_th16(dst, src, n, m);
            auto end = chrono::high_resolution_clock::now();

            f64 total_ns = chrono::duration<f64, nano>(end - start).count();
            f64 avg_time_ns = total_ns / nreps;

            cout << "\n--- s_transpose_th16 kernel ---\n";
            cout << "  Avg time:  " << avg_time_ns / 1e3 << " us\n";
            cout << "  Bandwidth: " << (f64)total_data_bytes / avg_time_ns << " GB/s\n";
        }

        mempool_free(&pool);
    } else {
        u64 total_bytes = (src_elems + dst_elems * 2) * sizeof(f64);

        mempool pool;
        mempool_init(&pool, total_bytes, 1);

        f64* src = (f64*) mempool_alloc_64B_aligned(&pool, src_elems * sizeof(f64));
        f64* dst = (f64*) mempool_alloc_64B_aligned(&pool, dst_elems * sizeof(f64));
        f64* dst_baseline = (f64*) mempool_alloc_64B_aligned(&pool, dst_elems * sizeof(f64));

        for (u64 i = 0; i < src_elems; ++i) src[i] = (f64) rand() / RAND_MAX;

        if (check_correctness) {
            cout << "Checking correctness ... ";

            f64* ref = (f64*) malloc(dst_elems * sizeof(f64));
            memset(ref, 0, dst_elems * sizeof(f64));
            d_transpose_reference_local(ref, src, n, m, th);

            memset(dst, 0, dst_elems * sizeof(f64));
            d_transpose_th8(dst, src, n, m);

            i32 mismatch_idx = equal_within_tol_d(ref, dst, dst_elems);
            if (mismatch_idx >= 0) {
                cerr << "FAILED!\n";
                u64 row, col;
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

        u64 total_data_bytes = src_elems * sizeof(f64) * 2;

        {
            d_memcpy(dst_baseline, src, n*m);

            auto start = chrono::high_resolution_clock::now();
            for (u64 r = 0; r < nreps; ++r)
                d_memcpy(dst_baseline, src, n*m);
            auto end = chrono::high_resolution_clock::now();

            f64 total_ns = chrono::duration<f64, nano>(end - start).count();
            f64 avg_time_ns = total_ns / nreps;

            cout << "\n--- Memory baseline (read+write, no transpose) ---\n";
            cout << "  Avg time:  " << avg_time_ns / 1e3 << " us\n";
            cout << "  Bandwidth: " << (f64)total_data_bytes / avg_time_ns << " GB/s\n";
        }

        {
            d_transpose_th8(dst, src, n, m);

            auto start = chrono::high_resolution_clock::now();
            for (u64 r = 0; r < nreps; ++r)
                d_transpose_th8(dst, src, n, m);
            auto end = chrono::high_resolution_clock::now();

            f64 total_ns = chrono::duration<f64, nano>(end - start).count();
            f64 avg_time_ns = total_ns / nreps;

            cout << "\n--- d_transpose_th8 kernel ---\n";
            cout << "  Avg time:  " << avg_time_ns / 1e3 << " us\n";
            cout << "  Bandwidth: " << (f64)total_data_bytes / avg_time_ns << " GB/s\n";
        }

        mempool_free(&pool);
    }

    return 0;
}
