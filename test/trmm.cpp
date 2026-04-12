#include <chrono>
#include <cstring>
#include <iostream>
#include <linalg.h>
#include <utils.h>

using namespace std;

static void printUsage(const char* progName) {
    cout << "Usage: " << progName << " [options]\n"
         << "Options:\n"
         << "  --n <uint>      (log2 of) matrix rows n\n"
         << "  --k <uint>      (log2 of) inner dimension k\n"
         << "  --N <uint>      Direct n (must be multiple of 16)\n"
         << "  --K <uint>      Direct k (must be multiple of 16)\n"
         << "  --nreps <uint>  (log2 of) repetitions for timing\n"
         << "  --check <0/1>   Enable correctness check (default: 1)\n"
         << "  --help          Show this message\n";
}

static void trmm_right_lower_baseline_th16(f32* dst, f32* A, f32* L, u64 n, u64 k) {
    const u64 th = 16;
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j < k; ++j) {
            f32 acc = 0.0f;
            for (u64 l = j; l < k; ++l) {
                acc += A[to_tiled_idx(th, k, i, l)] * L[to_tiled_idx(th, k, l, j)];
            }
            dst[to_tiled_idx(th, k, i, j)] = acc;
        }
    }
}

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
static void trmm_right_lower_baseline_th8(f64* dst, f64* A, f64* L, u64 n, u64 k) {
    const u64 th = 8;
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j < k; ++j) {
            f64 acc = 0.0;
            for (u64 l = j; l < k; ++l) {
                acc += A[to_tiled_idx(th, k, i, l)] * L[to_tiled_idx(th, k, l, j)];
            }
            dst[to_tiled_idx(th, k, i, j)] = acc;
        }
    }
}
#endif

int main(int argc, char** argv) {
    u64 n = 32;
    u64 k = 32;
    u64 nreps = 1 << 20;
    bool check_correctness = true;

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--n" && i + 1 < argc) {
            n = 1ULL << stoull(argv[++i]);
        } else if (arg == "--k" && i + 1 < argc) {
            k = 1ULL << stoull(argv[++i]);
        } else if (arg == "--N" && i + 1 < argc) {
            n = stoull(argv[++i]);
        } else if (arg == "--K" && i + 1 < argc) {
            k = stoull(argv[++i]);
        } else if (arg == "--nreps" && i + 1 < argc) {
            nreps = 1ULL << stoull(argv[++i]);
        } else if (arg == "--check" && i + 1 < argc) {
            check_correctness = stoi(argv[++i]) != 0;
        } else {
            cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    if ((n % 16) != 0) {
        cerr << "Error: n must be a multiple of 16, got " << n << "\n";
        return 1;
    }
    if ((k % 16) != 0) {
        cerr << "Error: k must be a multiple of 16, got " << k << "\n";
        return 1;
    }

    cout << "=== TRMM right-lower benchmark (TH=16 tiled) ===\n";
    cout << "Computing dst = A*L with n=" << n << ", k=" << k << ", nreps=" << nreps << "\n\n";

    u64 nk = n * k;
    u64 kk = k * k;

    mempool pool;
    mempool_init(&pool, (nk * 6 + kk * 2) * sizeof(f32), 1);

    f32* A      = (f32*)mempool_alloc_64B_aligned(&pool, nk * sizeof(f32));
    f32* L      = (f32*)mempool_alloc_64B_aligned(&pool, kk * sizeof(f32));
    f32* dst    = (f32*)mempool_alloc_64B_aligned(&pool, nk * sizeof(f32));
    f32* ref    = (f32*)mempool_alloc_64B_aligned(&pool, nk * sizeof(f32));
    f32* mm_dst = (f32*)mempool_alloc_64B_aligned(&pool, nk * sizeof(f32));
    f32* mm_C   = (f32*)mempool_alloc_64B_aligned(&pool, nk * sizeof(f32));

    s_zero(A, nk);
    s_zero(L, kk);
    s_zero(mm_C, nk);

    // Deterministic A
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j < k; ++j) {
            A[to_tiled_idx(16, k, i, j)] = ((f32)((i * 97 + j * 29) & 255) / 255.0f) - 0.5f;
        }
    }

    // Deterministic lower-triangular L
    for (u64 i = 0; i < k; ++i) {
        for (u64 j = 0; j <= i; ++j) {
            L[to_tiled_idx(16, k, i, j)] = ((f32)(((i + 5) * 131 + (j + 7) * 43) & 255) / 255.0f) - 0.5f;
        }
    }

    if (check_correctness) {
        cout << "Checking correctness ... ";
        trmm_right_lower_baseline_th16(ref, A, L, n, k);
        s_trmm_right_lower_16x4_th16(dst, A, L, n, k);

        i32 mismatch_idx = equal_within_tol(ref, dst, nk);
        if (mismatch_idx >= 0) {
            u64 row = 0, col = 0;
            linear_tiled_idx_to_row_major(16, k, (u64)mismatch_idx, &row, &col);
            cerr << "FAILED (trmm kernel)\n";
            cerr << "  mismatch at row=" << row << " col=" << col
                 << " got=" << dst[mismatch_idx] << " expected=" << ref[mismatch_idx] << "\n";
            return 1;
        }
        cout << "OK\n";
    } else {
        cout << "Skipping correctness check.\n";
    }

    // Warm-up
    s_trmm_right_lower_16x4_th16(dst, A, L, n, k);
    s_fma_mm_nt_16x4_th16(mm_dst, mm_C, A, L, n, k, k);

    auto t0 = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) s_trmm_right_lower_16x4_th16(dst, A, L, n, k);
    auto t1 = chrono::high_resolution_clock::now();

    auto t2 = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) s_fma_mm_nt_16x4_th16(mm_dst, mm_C, A, L, n, k, k);
    auto t3 = chrono::high_resolution_clock::now();

    f64 trmm_ns = chrono::duration<f64, nano>(t1 - t0).count() / nreps;
    f64 mm_ns = chrono::duration<f64, nano>(t3 - t2).count() / nreps;

    f64 trmm_fmas = 0.5 * (f64)n * (f64)k * ((f64)k + 1.0);
    f64 mm_fmas = (f64)n * (f64)k * (f64)k;

    cout << "\nResults:\n";
    cout << "  s_trmm_right_lower_16x4_th16: " << trmm_ns / 1e3 << " us, "
         << (trmm_fmas / trmm_ns) << " Gfma/s\n";
    cout << "  s_fma_mm_nt_16x4_th16:        " << mm_ns / 1e3 << " us, "
         << (mm_fmas / mm_ns) << " Gfma/s\n";
    cout << "  time ratio (fma_mm / trmm): " << (mm_ns / trmm_ns) << "x\n";

    mempool_free(&pool);

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    if ((n % 8) != 0 || (k % 8) != 0) {
        cerr << "\nSkipping fp64 TRMM: n and k must be multiples of 8.\n";
        return 0;
    }

    cout << "\n=== TRMM right-lower benchmark (TH=8 tiled, fp64) ===\n";
    cout << "Computing dst = A*L with n=" << n << ", k=" << k << ", nreps=" << nreps << "\n\n";

    mempool pool_d;
    mempool_init(&pool_d, (nk * 6 + kk * 2) * sizeof(f64), 1);

    f64* A_d      = (f64*)mempool_alloc_64B_aligned(&pool_d, nk * sizeof(f64));
    f64* L_d      = (f64*)mempool_alloc_64B_aligned(&pool_d, kk * sizeof(f64));
    f64* dst_d    = (f64*)mempool_alloc_64B_aligned(&pool_d, nk * sizeof(f64));
    f64* ref_d    = (f64*)mempool_alloc_64B_aligned(&pool_d, nk * sizeof(f64));
    f64* mm_dst_d = (f64*)mempool_alloc_64B_aligned(&pool_d, nk * sizeof(f64));
    f64* mm_C_d   = (f64*)mempool_alloc_64B_aligned(&pool_d, nk * sizeof(f64));

    memset(A_d, 0, nk * sizeof(f64));
    memset(L_d, 0, kk * sizeof(f64));
    memset(mm_C_d, 0, nk * sizeof(f64));

    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j < k; ++j) {
            A_d[to_tiled_idx(8, k, i, j)] = ((f64)((i * 97 + j * 29) & 255) / 255.0) - 0.5;
        }
    }

    for (u64 i = 0; i < k; ++i) {
        for (u64 j = 0; j <= i; ++j) {
            L_d[to_tiled_idx(8, k, i, j)] = ((f64)(((i + 5) * 131 + (j + 7) * 43) & 255) / 255.0) - 0.5;
        }
    }

    if (check_correctness) {
        cout << "Checking correctness (fp64) ... ";
        trmm_right_lower_baseline_th8(ref_d, A_d, L_d, n, k);
        d_trmm_right_lower_8x4_th8(dst_d, A_d, L_d, n, k);

        i32 mismatch_idx = equal_within_tol_d(ref_d, dst_d, nk);
        if (mismatch_idx >= 0) {
            u64 row = 0, col = 0;
            linear_tiled_idx_to_row_major(8, k, (u64)mismatch_idx, &row, &col);
            cerr << "FAILED (d_trmm kernel)\n";
            cerr << "  mismatch at row=" << row << " col=" << col
                 << " got=" << dst_d[mismatch_idx] << " expected=" << ref_d[mismatch_idx] << "\n";
            return 1;
        }
        cout << "OK\n";
    } else {
        cout << "Skipping fp64 correctness check.\n";
    }

    d_trmm_right_lower_8x4_th8(dst_d, A_d, L_d, n, k);
    d_fma_mm_nt_8x4_th8(mm_dst_d, mm_C_d, A_d, L_d, n, k, k);

    auto td0 = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) d_trmm_right_lower_8x4_th8(dst_d, A_d, L_d, n, k);
    auto td1 = chrono::high_resolution_clock::now();

    auto td2 = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) d_fma_mm_nt_8x4_th8(mm_dst_d, mm_C_d, A_d, L_d, n, k, k);
    auto td3 = chrono::high_resolution_clock::now();

    f64 d_trmm_ns = chrono::duration<f64, nano>(td1 - td0).count() / nreps;
    f64 d_mm_ns = chrono::duration<f64, nano>(td3 - td2).count() / nreps;

    cout << "\nResults:\n";
    cout << "  d_trmm_right_lower_8x4_th8: " << d_trmm_ns / 1e3 << " us, "
         << (trmm_fmas / d_trmm_ns) << " Gfma/s\n";
    cout << "  d_fma_mm_nt_8x4_th8:        " << d_mm_ns / 1e3 << " us, "
         << (mm_fmas / d_mm_ns) << " Gfma/s\n";
    cout << "  time ratio (d_fma_mm / d_trmm): " << (d_mm_ns / d_trmm_ns) << "x\n";

    mempool_free(&pool_d);
#endif

    return 0;
}
