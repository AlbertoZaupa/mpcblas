#include <chrono>
#include <iostream>
#include <cmath>
#include <cstring>
#include <linalg.h>
#include <utils.h>

using namespace std;

struct kernel_info_t {
    const char* name;
    void (*impl_s)(f32*, f32*, u64);
    void (*impl_d)(f64*, f64*, u64);
    u64 th;
    bool is_double;
};

static constexpr kernel_info_t KERNELS[] = {
    {"th8 (f32)", s_cholesky_th8, nullptr, 8, false},
    {"th16 (f32)", s_cholesky_th16, nullptr, 16, false},
#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    {"th8 (f64)", nullptr, d_cholesky_th8, 8, true},
#endif
};

static constexpr u64 NUM_KERNELS = sizeof(KERNELS) / sizeof(KERNELS[0]);

static void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint>     Set kernel ID (0-" << (NUM_KERNELS - 1) << ")\n"
              << "  --n <uint>      (log2 of) matrix size (nxn)\n"
              << "  --N <uint>      Direct matrix size (overrides --n)\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --th <uint>     Legacy selector (8 or 16) for f32 kernels\n"
              << "  --help          Show this message\n"
              << "\nKernel IDs:\n";
    for (u64 i = 0; i < NUM_KERNELS; ++i) {
        std::cout << "  " << i << ": " << KERNELS[i].name
                  << " (TH=" << KERNELS[i].th << ")\n";
    }
}

static void materialize_identity_d(f64* dst, u64 n, u64 th) {
    memset(dst, 0, n * n * sizeof(f64));
    for (u64 i = 0; i < n; ++i) dst[to_tiled_idx(th, n, i, i)] = 1.0;
}

static void mask_out_upper_triangular_part_d(f64* L, u64 n, u64 th) {
    for (u64 i = 0; i < n; ++i)
        for (u64 j = i + 1; j < n; ++j)
            L[to_tiled_idx(th, n, i, j)] = 0.0;
}

int main(int argc, char** argv) {
    u64 n = 32;
    u64 nreps = 1 << 21;
    u64 th_legacy = 8;
    i64 kernel_id = -1;
    bool check_correctness = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--id" && i + 1 < argc) {
            kernel_id = std::stoll(argv[++i]);
        } else if (arg == "--n" && i + 1 < argc) {
            n = ((u64)1) << ((u64)std::stoull(argv[++i]));
        } else if (arg == "--N" && i + 1 < argc) {
            n = std::stoull(argv[++i]);
        } else if (arg == "--nreps" && i + 1 < argc) {
            nreps = ((u64)1) << ((u64)std::stoull(argv[++i]));
        } else if (arg == "--check" && i + 1 < argc) {
            check_correctness = std::stoi(argv[++i]) != 0;
        } else if (arg == "--th" && i + 1 < argc) {
            th_legacy = std::stoull(argv[++i]);
        }
    }

    if (kernel_id < 0) {
        // Backward-compatible behavior.
        kernel_id = (th_legacy == 16) ? 1 : 0;
    }

    if (kernel_id < 0 || (u64)kernel_id >= NUM_KERNELS) {
        std::cerr << "Error: invalid kernel ID " << kernel_id << " (valid range: 0-" << (NUM_KERNELS - 1) << ").\n";
        return 1;
    }

    const kernel_info_t& info = KERNELS[(u64)kernel_id];
    const u64 th = info.th;

    std::cout << "Running Cholesky Benchmark\n";
    std::cout << "Kernel: " << info.name << "\n";
    std::cout << "n = " << n << ", nreps = " << nreps << "\n";

    if (n % th != 0) {
        std::cerr << "Error: n must be a multiple of TH (" << th << ").\n";
        return 1;
    }

    if (!info.is_double) {
        mempool pool;
        mempool_init(&pool, (n * n * 5) * sizeof(f32) + 8 * 64, 1);

        f32* H = (f32*)mempool_alloc_64B_aligned(&pool, n * n * sizeof(f32));
        f32* P = (f32*)mempool_alloc_64B_aligned(&pool, n * n * sizeof(f32));
        f32* L = (f32*)mempool_alloc_64B_aligned(&pool, n * n * sizeof(f32));
        f32* P_copy = (f32*)mempool_alloc_64B_aligned(&pool, n * n * sizeof(f32));

        for (u64 i = 0; i < n * n; ++i) H[i] = (f32)rand() / RAND_MAX;

        if (th == 8) s_materialize_identity_th8(P, n);
        else s_materialize_identity_th16(P, n);

        memset(L, 0, n * n * sizeof(f32));
        s_fma_mm_nt_baseline(P, P, H, H, n, n, n, th);
        memcpy(P_copy, P, n * n * sizeof(f32));

        if (check_correctness) {
            std::cout << "Checking correctness ... ";

            info.impl_s(L, P, n);

            f32* L_ref = (f32*)mempool_alloc_64B_aligned(&pool, n * n * sizeof(f32));
            memset(L_ref, 0, n * n * sizeof(f32));
            s_cholesky_reference(L_ref, P_copy, n, th);

            mask_out_upper_triangular_part(L, n, th);
            i32 mismatch_idx;
            if ((mismatch_idx = equal_within_tol(L_ref, L, n * n)) >= 0) {
                std::cerr << "FAILED!\n";
                u64 row, col;
                linear_tiled_idx_to_row_major(th, n, (u64)mismatch_idx, &row, &col);
                std::cerr << "First mismatch at row = " << row << " col = " << col << "\n";
                std::cerr << "got " << L[mismatch_idx] << " expected " << L_ref[mismatch_idx] << "\n";
                return 1;
            }
            std::cout << "OK!\n";
        }

        memcpy(P, P_copy, n * n * sizeof(f32));
        info.impl_s(L, P, n);

        auto start = chrono::high_resolution_clock::now();
        for (u64 r = 0; r < nreps; ++r) info.impl_s(L, P, n);
        auto end = chrono::high_resolution_clock::now();

        f64 total_ns = chrono::duration<f64, std::micro>(end - start).count() * 1e3;
        f64 avg_time_ns = total_ns / nreps;
        f64 ops = (f64)n * n * n / 3.0;

        std::cout << "Average time: " << avg_time_ns / 1e3 << " us\n";
        std::cout << "Estimated GFLOPS / s: " << ops / avg_time_ns << "\n";
        return 0;
    }

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    mempool pool;
    mempool_init(&pool, (n * n * 5) * sizeof(f64) + 8 * 64, 1);

    f64* H = (f64*)mempool_alloc_64B_aligned(&pool, n * n * sizeof(f64));
    f64* P = (f64*)mempool_alloc_64B_aligned(&pool, n * n * sizeof(f64));
    f64* L = (f64*)mempool_alloc_64B_aligned(&pool, n * n * sizeof(f64));
    f64* P_copy = (f64*)mempool_alloc_64B_aligned(&pool, n * n * sizeof(f64));

    for (u64 i = 0; i < n * n; ++i) H[i] = (f64)rand() / RAND_MAX;

    materialize_identity_d(P, n, th);
    memset(L, 0, n * n * sizeof(f64));
    d_fma_mm_nt_baseline(P, P, H, H, n, n, n, th);
    memcpy(P_copy, P, n * n * sizeof(f64));

    if (check_correctness) {
        std::cout << "Checking correctness ... ";

        info.impl_d(L, P, n);

        f64* L_ref = (f64*)mempool_alloc_64B_aligned(&pool, n * n * sizeof(f64));
        memset(L_ref, 0, n * n * sizeof(f64));
        d_cholesky_reference(L_ref, P_copy, n, th);

        mask_out_upper_triangular_part_d(L, n, th);
        i32 mismatch_idx;
        if ((mismatch_idx = equal_within_tol_d(L_ref, L, n * n)) >= 0) {
            std::cerr << "FAILED!\n";
            u64 row, col;
            linear_tiled_idx_to_row_major(th, n, (u64)mismatch_idx, &row, &col);
            std::cerr << "First mismatch at row = " << row << " col = " << col << "\n";
            std::cerr << "got " << L[mismatch_idx] << " expected " << L_ref[mismatch_idx] << "\n";
            return 1;
        }
        std::cout << "OK!\n";
    }

    memcpy(P, P_copy, n * n * sizeof(f64));
    info.impl_d(L, P, n);

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) info.impl_d(L, P, n);
    auto end = chrono::high_resolution_clock::now();

    f64 total_ns = chrono::duration<f64, std::micro>(end - start).count() * 1e3;
    f64 avg_time_ns = total_ns / nreps;
    f64 ops = (f64)n * n * n / 3.0;

    std::cout << "Average time: " << avg_time_ns / 1e3 << " us\n";
    std::cout << "Estimated GFLOPS / s: " << ops / avg_time_ns << "\n";
    return 0;
#else
    std::cerr << "Error: selected kernel requires double-precision cholesky build support.\n";
    return 1;
#endif
}
