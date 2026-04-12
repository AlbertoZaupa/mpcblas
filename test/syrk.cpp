#include <chrono>
#include <iostream>
#include <cstring>
#include <linalg.h>
#include <utils.h>

using namespace std;

static void printUsage(const char* progName) {
    cout << "Usage: " << progName << " [options]\n"
         << "Options:\n"
         << "  --n <uint>      (log2 of) matrix dimension n\n"
         << "  --k <uint>      (log2 of) inner dimension k\n"
         << "  --nreps <uint>  (log2 of) repetitions for timing\n"
         << "  --check <0/1>   Enable correctness check (default: 1)\n"
         << "  --help          Show this message\n";
}

int main(int argc, char** argv) {
    u64 n = 32;
    u64 k = 32;
    u64 nreps = 1 << 20;
    bool check_correctness = true;

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--help") { printUsage(argv[0]); return 0; }
        else if (arg == "--n" && i + 1 < argc) n = 1ULL << stoull(argv[++i]);
        else if (arg == "--k" && i + 1 < argc) k = 1ULL << stoull(argv[++i]);
        else if (arg == "--nreps" && i + 1 < argc) nreps = 1ULL << stoull(argv[++i]);
        else if (arg == "--check" && i + 1 < argc) check_correctness = stoi(argv[++i]) != 0;
        else { cerr << "Unknown argument: " << arg << "\n"; printUsage(argv[0]); return 1; }
    }

    if ((n % 16) != 0) {
        cerr << "Error: n must be a multiple of 16, got " << n << "\n";
        return 1;
    }
    if ((k % 4) != 0) {
        cerr << "Error: k must be a multiple of 4, got " << k << "\n";
        return 1;
    }

    cout << "=== SYRK/SYNRK benchmark ===\n";
    cout << "n=" << n << ", k=" << k << ", nreps=" << nreps << "\n\n";

    u64 nn = n * n;
    u64 nk = n * k;

    mempool pool;
    mempool_init(&pool, (nn * 8 + nk * 2) * sizeof(f32), 1);

    f32* A       = (f32*)mempool_alloc_64B_aligned(&pool, nk * sizeof(f32));
    f32* B       = (f32*)mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* A_neg   = (f32*)mempool_alloc_64B_aligned(&pool, nk * sizeof(f32));
    f32* dst_neg = (f32*)mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* dst_pos = (f32*)mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* ref_neg = (f32*)mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* ref_pos = (f32*)mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* mm_neg  = (f32*)mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* mm_pos  = (f32*)mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));

    s_zero(A, nk);
    s_zero(A_neg, nk);
    s_zero(B, nn);

    // Fill A with deterministic data in tiled layout.
    for (u64 i = 0; i < n; ++i)
        for (u64 j = 0; j < k; ++j)
            A[to_tiled_idx(16, k, i, j)] = ((f32)((i * 131 + j * 17) & 255) / 255.0f) - 0.5f;

    // Fill symmetric B in tiled layout.
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = i; j < n; ++j) {
            f32 v = ((f32)(((i + 3) * 97 + (j + 5) * 57) & 255) / 255.0f) - 0.5f;
            B[to_tiled_idx(16, n, i, j)] = v;
            B[to_tiled_idx(16, n, j, i)] = v;
        }
    }

    s_memcpy(A_neg, A, nk);
    s_scalar_multiply(A_neg, -1.0f, nk);

    if (check_correctness) {
        cout << "Checking correctness (s_synrk_nt_16x4_th16) ... ";
        s_syrk_nt_baseline(ref_neg, B, A, n, k, 16);
        s_synrk_nt_16x4_th16(dst_neg, B, A, n, k);

        i32 mismatch_idx = equal_within_tol(ref_neg, dst_neg, nn);
        if (mismatch_idx >= 0) {
            u64 row = 0, col = 0;
            linear_tiled_idx_to_row_major(16, n, (u64)mismatch_idx, &row, &col);
            cerr << "FAILED (synrk kernel)\n";
            cerr << "  mismatch at row=" << row << " col=" << col
                 << " got=" << dst_neg[mismatch_idx] << " expected=" << ref_neg[mismatch_idx] << "\n";
            return 1;
        }
        cout << "OK\n";

        cout << "Checking correctness (s_syrk_nt_16x4_th16) ... ";
        s_fma_mm_nt_baseline(ref_pos, B, A, A, n, n, k, 16);
        s_syrk_nt_16x4_th16(dst_pos, B, A, n, k);

        mismatch_idx = equal_within_tol(ref_pos, dst_pos, nn);
        if (mismatch_idx >= 0) {
            u64 row = 0, col = 0;
            linear_tiled_idx_to_row_major(16, n, (u64)mismatch_idx, &row, &col);
            cerr << "FAILED (syrk kernel)\n";
            cerr << "  mismatch at row=" << row << " col=" << col
                 << " got=" << dst_pos[mismatch_idx] << " expected=" << ref_pos[mismatch_idx] << "\n";
            return 1;
        }
        cout << "OK\n";
    } else {
        cout << "Skipping correctness check.\n";
    }

    // Warm-up
    s_synrk_nt_16x4_th16(dst_neg, B, A, n, k);
    s_syrk_nt_16x4_th16(dst_pos, B, A, n, k);
    s_fma_mm_nt_16x4_th16(mm_neg, B, A, A_neg, n, n, k);
    s_fma_mm_nt_16x4_th16(mm_pos, B, A, A, n, n, k);

    auto t0 = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) s_synrk_nt_16x4_th16(dst_neg, B, A, n, k);
    auto t1 = chrono::high_resolution_clock::now();

    auto t2 = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) s_syrk_nt_16x4_th16(dst_pos, B, A, n, k);
    auto t3 = chrono::high_resolution_clock::now();

    auto t4 = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) s_fma_mm_nt_16x4_th16(mm_neg, B, A, A_neg, n, n, k);
    auto t5 = chrono::high_resolution_clock::now();

    auto t6 = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) s_fma_mm_nt_16x4_th16(mm_pos, B, A, A, n, n, k);
    auto t7 = chrono::high_resolution_clock::now();

    f64 synrk_ns = chrono::duration<f64, nano>(t1 - t0).count() / nreps;
    f64 syrk_ns  = chrono::duration<f64, nano>(t3 - t2).count() / nreps;
    f64 mm_neg_ns = chrono::duration<f64, nano>(t5 - t4).count() / nreps;
    f64 mm_pos_ns = chrono::duration<f64, nano>(t7 - t6).count() / nreps;

    u64 nfmas = n * n * k;
    cout << "\nResults (fp32, th16):\n";
    cout << "  s_synrk_nt_16x4_th16 (B - A*A'): " << synrk_ns / 1e3
         << " us, " << (nfmas / synrk_ns) << " Gfma/s\n";
    cout << "  s_syrk_nt_16x4_th16  (B + A*A'): " << syrk_ns / 1e3
         << " us, " << (nfmas / syrk_ns) << " Gfma/s\n";
    cout << "  perf ratio (syrk/synrk): " << (syrk_ns / synrk_ns) << "x\n";
    cout << "  s_fma_mm_nt_16x4_th16 (B - A*A'): " << mm_neg_ns / 1e3
         << " us, " << (nfmas / mm_neg_ns) << " Gfma/s\n";
    cout << "  s_fma_mm_nt_16x4_th16 (B + A*A'): " << mm_pos_ns / 1e3
         << " us, " << (nfmas / mm_pos_ns) << " Gfma/s\n";
    cout << "  speedup vs fma_mm (synrk): " << (mm_neg_ns / synrk_ns) << "x\n";
    cout << "  speedup vs fma_mm (syrk):  " << (mm_pos_ns / syrk_ns) << "x\n";

    mempool_free(&pool);

#if defined(__aarch64__) || defined(__arm64__) || defined(__x86_64__)
    if ((n % 8) != 0) {
        cerr << "\nSkipping fp64 kernels: n must be a multiple of 8, got " << n << "\n";
        return 0;
    }
    mempool pool_d;
    mempool_init(&pool_d, (nn * 9 + nk * 2) * sizeof(f64), 1);

    f64* A_d       = (f64*)mempool_alloc_64B_aligned(&pool_d, nk * sizeof(f64));
    f64* B_d       = (f64*)mempool_alloc_64B_aligned(&pool_d, nn * sizeof(f64));
    f64* A_d_neg   = (f64*)mempool_alloc_64B_aligned(&pool_d, nk * sizeof(f64));
    f64* dst_d_neg = (f64*)mempool_alloc_64B_aligned(&pool_d, nn * sizeof(f64));
    f64* dst_d_pos = (f64*)mempool_alloc_64B_aligned(&pool_d, nn * sizeof(f64));
    f64* ref_d_neg = (f64*)mempool_alloc_64B_aligned(&pool_d, nn * sizeof(f64));
    f64* ref_d_pos = (f64*)mempool_alloc_64B_aligned(&pool_d, nn * sizeof(f64));
    f64* mm_d_neg  = (f64*)mempool_alloc_64B_aligned(&pool_d, nn * sizeof(f64));
    f64* mm_d_pos  = (f64*)mempool_alloc_64B_aligned(&pool_d, nn * sizeof(f64));

    for (u64 i = 0; i < nk; ++i) {
        A_d[i] = 0.0;
        A_d_neg[i] = 0.0;
    }
    for (u64 i = 0; i < nn; ++i) B_d[i] = 0.0;

    for (u64 i = 0; i < n; ++i)
        for (u64 j = 0; j < k; ++j)
            A_d[to_tiled_idx(8, k, i, j)] = ((f64)((i * 131 + j * 17) & 255) / 255.0) - 0.5;

    for (u64 i = 0; i < n; ++i) {
        for (u64 j = i; j < n; ++j) {
            f64 v = ((f64)(((i + 3) * 97 + (j + 5) * 57) & 255) / 255.0) - 0.5;
            B_d[to_tiled_idx(8, n, i, j)] = v;
            B_d[to_tiled_idx(8, n, j, i)] = v;
        }
    }

    for (u64 i = 0; i < nk; ++i) A_d_neg[i] = -A_d[i];

    if (check_correctness) {
        cout << "\nChecking correctness (d_synrk_nt_8x4_th8) ... ";
        d_fma_mm_nt_baseline(ref_d_neg, B_d, A_d, A_d_neg, n, n, k, 8);
        d_synrk_nt_8x4_th8(dst_d_neg, B_d, A_d, n, k);

        i32 mismatch_idx = equal_within_tol_d(ref_d_neg, dst_d_neg, nn);
        if (mismatch_idx >= 0) {
            u64 row = 0, col = 0;
            linear_tiled_idx_to_row_major(8, n, (u64)mismatch_idx, &row, &col);
            cerr << "FAILED (d_synrk kernel)\n";
            cerr << "  mismatch at row=" << row << " col=" << col
                 << " got=" << dst_d_neg[mismatch_idx] << " expected=" << ref_d_neg[mismatch_idx] << "\n";
            return 1;
        }
        cout << "OK\n";

        cout << "Checking correctness (d_syrk_nt_8x4_th8) ... ";
        d_fma_mm_nt_baseline(ref_d_pos, B_d, A_d, A_d, n, n, k, 8);
        d_syrk_nt_8x4_th8(dst_d_pos, B_d, A_d, n, k);

        mismatch_idx = equal_within_tol_d(ref_d_pos, dst_d_pos, nn);
        if (mismatch_idx >= 0) {
            u64 row = 0, col = 0;
            linear_tiled_idx_to_row_major(8, n, (u64)mismatch_idx, &row, &col);
            cerr << "FAILED (d_syrk kernel)\n";
            cerr << "  mismatch at row=" << row << " col=" << col
                 << " got=" << dst_d_pos[mismatch_idx] << " expected=" << ref_d_pos[mismatch_idx] << "\n";
            return 1;
        }
        cout << "OK\n";

        // Additional regression case with k != n.
        cout << "Checking correctness (d_syrk/d_synrk regression n=32 k=64) ... ";
        const u64 n_chk = 32;
        const u64 k_chk = 64;
        const u64 nn_chk = n_chk * n_chk;
        const u64 nk_chk = n_chk * k_chk;

        mempool pool_chk;
        mempool_init(&pool_chk, (nn_chk * 5 + nk_chk * 2) * sizeof(f64), 1);

        f64* A_chk = (f64*)mempool_alloc_64B_aligned(&pool_chk, nk_chk * sizeof(f64));
        f64* B_chk = (f64*)mempool_alloc_64B_aligned(&pool_chk, nn_chk * sizeof(f64));
        f64* A_chk_neg = (f64*)mempool_alloc_64B_aligned(&pool_chk, nk_chk * sizeof(f64));
        f64* dst_chk_neg = (f64*)mempool_alloc_64B_aligned(&pool_chk, nn_chk * sizeof(f64));
        f64* dst_chk_pos = (f64*)mempool_alloc_64B_aligned(&pool_chk, nn_chk * sizeof(f64));
        f64* ref_chk_neg = (f64*)mempool_alloc_64B_aligned(&pool_chk, nn_chk * sizeof(f64));
        f64* ref_chk_pos = (f64*)mempool_alloc_64B_aligned(&pool_chk, nn_chk * sizeof(f64));

        for (u64 i = 0; i < nk_chk; ++i) A_chk[i] = 0.0;
        for (u64 i = 0; i < nn_chk; ++i) B_chk[i] = 0.0;
        for (u64 i = 0; i < n_chk; ++i) {
            for (u64 j = 0; j < k_chk; ++j) {
                A_chk[to_tiled_idx(8, k_chk, i, j)] = ((f64)((i * 41 + j * 19) & 255) / 255.0) - 0.5;
            }
        }
        for (u64 i = 0; i < n_chk; ++i) {
            for (u64 j = i; j < n_chk; ++j) {
                f64 v = ((f64)(((i + 11) * 61 + (j + 7) * 23) & 255) / 255.0) - 0.5;
                B_chk[to_tiled_idx(8, n_chk, i, j)] = v;
                B_chk[to_tiled_idx(8, n_chk, j, i)] = v;
            }
        }

        for (u64 i = 0; i < nk_chk; ++i) A_chk_neg[i] = -A_chk[i];

        d_fma_mm_nt_baseline(ref_chk_neg, B_chk, A_chk, A_chk_neg, n_chk, n_chk, k_chk, 8);
        d_synrk_nt_8x4_th8(dst_chk_neg, B_chk, A_chk, n_chk, k_chk);
        i32 mismatch_chk = equal_within_tol_d(ref_chk_neg, dst_chk_neg, nn_chk);

        if (mismatch_chk < 0) {
            d_fma_mm_nt_baseline(ref_chk_pos, B_chk, A_chk, A_chk, n_chk, n_chk, k_chk, 8);
            d_syrk_nt_8x4_th8(dst_chk_pos, B_chk, A_chk, n_chk, k_chk);
            mismatch_chk = equal_within_tol_d(ref_chk_pos, dst_chk_pos, nn_chk);
        }

        mempool_free(&pool_chk);
        if (mismatch_chk >= 0) {
            cerr << "FAILED (fp64 regression case)\n";
            return 1;
        }
        cout << "OK\n";
    }

    // Warm-up
    d_synrk_nt_8x4_th8(dst_d_neg, B_d, A_d, n, k);
    d_syrk_nt_8x4_th8(dst_d_pos, B_d, A_d, n, k);
#if defined(__aarch64__) || defined(__arm64__)
    d_fma_mm_nt_8x4_th8(mm_d_neg, B_d, A_d, A_d_neg, n, n, k);
    d_fma_mm_nt_8x4_th8(mm_d_pos, B_d, A_d, A_d, n, n, k);
#endif

    auto td0 = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) d_synrk_nt_8x4_th8(dst_d_neg, B_d, A_d, n, k);
    auto td1 = chrono::high_resolution_clock::now();

    auto td2 = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) d_syrk_nt_8x4_th8(dst_d_pos, B_d, A_d, n, k);
    auto td3 = chrono::high_resolution_clock::now();

#if defined(__aarch64__) || defined(__arm64__)
    auto td4 = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) d_fma_mm_nt_8x4_th8(mm_d_neg, B_d, A_d, A_d_neg, n, n, k);
    auto td5 = chrono::high_resolution_clock::now();

    auto td6 = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) d_fma_mm_nt_8x4_th8(mm_d_pos, B_d, A_d, A_d, n, n, k);
    auto td7 = chrono::high_resolution_clock::now();
#endif

    f64 d_synrk_ns = chrono::duration<f64, nano>(td1 - td0).count() / nreps;
    f64 d_syrk_ns  = chrono::duration<f64, nano>(td3 - td2).count() / nreps;
#if defined(__aarch64__) || defined(__arm64__)
    f64 d_mm_neg_ns = chrono::duration<f64, nano>(td5 - td4).count() / nreps;
    f64 d_mm_pos_ns = chrono::duration<f64, nano>(td7 - td6).count() / nreps;
#endif

    cout << "\nResults (fp64, th8):\n";
    cout << "  d_synrk_nt_8x4_th8 (B - A*A'): " << d_synrk_ns / 1e3
         << " us, " << (nfmas / d_synrk_ns) << " Gfma/s\n";
    cout << "  d_syrk_nt_8x4_th8  (B + A*A'): " << d_syrk_ns / 1e3
         << " us, " << (nfmas / d_syrk_ns) << " Gfma/s\n";
    cout << "  perf ratio (d_syrk/d_synrk): " << (d_syrk_ns / d_synrk_ns) << "x\n";
    cout << "  fp64/fp32 perf ratio (synrk): " << (synrk_ns / d_synrk_ns) << "x\n";
    cout << "  fp64/fp32 perf ratio (syrk):  " << (syrk_ns / d_syrk_ns) << "x\n";
#if defined(__aarch64__) || defined(__arm64__)
    cout << "  d_fma_mm_nt_8x4_th8 (B - A*A'): " << d_mm_neg_ns / 1e3
         << " us, " << (nfmas / d_mm_neg_ns) << " Gfma/s\n";
    cout << "  d_fma_mm_nt_8x4_th8 (B + A*A'): " << d_mm_pos_ns / 1e3
         << " us, " << (nfmas / d_mm_pos_ns) << " Gfma/s\n";
    cout << "  speedup vs d_fma_mm (synrk): " << (d_mm_neg_ns / d_synrk_ns) << "x\n";
    cout << "  speedup vs d_fma_mm (syrk):  " << (d_mm_pos_ns / d_syrk_ns) << "x\n";
#endif

    mempool_free(&pool_d);
#endif

    return 0;
}
