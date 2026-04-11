#include <chrono>
#include <iostream>
#include <cstring>
#include <linalg.h>
#include <utils.h>

using namespace std;

using trsm_f32_kernel = void (*)(f32*, f32*, f32*, u64, u64);
using trsm_f64_kernel = void (*)(f64*, f64*, f64*, u64, u64);

struct KernelInfo {
    const char* name;
    trsm_f32_kernel kernel_f32;
    trsm_f64_kernel kernel_f64;
    u64 th;
    u64 n_div;
    u64 m_div;
    bool is_f64;
};

KernelInfo kernels[] = {
    {"right_lower_t_th16 (f32)", s_trsm_right_lower_t_th16, nullptr, 16, 16, 16, false},
#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    {"right_lower_t_th8 (f64)", nullptr, d_trsm_right_lower_t_th8, 8, 8, 8, true},
#endif
};

const int NUM_KERNELS = sizeof(kernels) / sizeof(kernels[0]);

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
static void materialize_identity_d(f64* dst, u64 n, u64 th) {
    memset(dst, 0, n * n * sizeof(f64));
    for (u64 i = 0; i < n; ++i) dst[to_tiled_idx(th, n, i, i)] = 1.0;
}
#endif

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint>     Set kernel ID (0-" << (NUM_KERNELS - 1) << ")\n"
              << "  --n <uint>      (log2 of) number of rows of X, B\n"
              << "  --m <uint>      (log2 of) number of columns of X, B (= size of L)\n"
              << "  --N, --M        Direct dimension values (not log2)\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --help          Show this message\n"
              << "\nKernel IDs:\n";
    for (int i = 0; i < NUM_KERNELS; i++) {
        std::cout << "  " << i << ": " << kernels[i].name
                  << " (TH=" << kernels[i].th
                  << ", n%" << kernels[i].n_div
                  << "=0, m%" << kernels[i].m_div << "=0)\n";
    }
}

int main(int argc, char** argv) {
    u64 n = 64;
    u64 m = 64;
    u64 nreps = 1 << 16;
    u32 kernel_id = 0;
    bool check_correctness = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--id" && i + 1 < argc) {
            kernel_id = std::stoi(argv[++i]);
        } else if (arg == "--n" && i + 1 < argc) {
            n = 1 << std::stoi(argv[++i]);
        } else if (arg == "--m" && i + 1 < argc) {
            m = 1 << std::stoi(argv[++i]);
        } else if (arg == "--N" && i + 1 < argc) {
            n = std::stoi(argv[++i]);
        } else if (arg == "--M" && i + 1 < argc) {
            m = std::stoi(argv[++i]);
        } else if (arg == "--nreps" && i + 1 < argc) {
            nreps = ((u64) 1) << ((u64) std::stoi(argv[++i]));
        } else if (arg == "--check" && i + 1 < argc) {
            check_correctness = std::stoi(argv[++i]) != 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    if (kernel_id >= NUM_KERNELS) {
        std::cerr << "Unknown kernel ID: " << kernel_id << "\n";
        return 1;
    }

    KernelInfo& info = kernels[kernel_id];

    if (n % info.n_div != 0 || m % info.m_div != 0) {
        std::cerr << "Error: Invalid dimensions for kernel " << info.name << "\n";
        std::cerr << "  n=" << n << " must be divisible by " << info.n_div << "\n";
        std::cerr << "  m=" << m << " must be divisible by " << info.m_div << "\n";
        return 1;
    }

    std::cout << "Running TRSM Right Benchmark (X L' = B)\n";
    std::cout << "Kernel: " << info.name << "\n";
    std::cout << "n = " << n << ", m = " << m << ", nreps = " << nreps << "\n";

    u64 L_elems = m * m;
    u64 BX_elems = n * m;

    if (!info.is_f64) {
        u64 total_bytes = (L_elems * 2 + BX_elems * 4) * sizeof(f32);

        mempool pool;
        mempool_init(&pool, total_bytes, 1);

        f32* H = (f32*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f32));
        f32* L = (f32*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f32));
        f32* B = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));
        f32* X = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));
        f32* B_copy = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));

        for (u64 i = 0; i < L_elems; ++i) H[i] = (f32) rand() / RAND_MAX - 0.5f;

        f32* P = L;
        s_materialize_identity_th16(P, m);
        s_fma_mm_nt_baseline(P, P, H, H, m, m, m, info.th);

        memset(L, 0, L_elems * sizeof(f32));
        s_cholesky_reference(L, P, m, info.th);

        for (u64 i = 0; i < BX_elems; ++i) B[i] = (f32) rand() / RAND_MAX - 0.5f;

        if (check_correctness) {
            std::cout << "Checking correctness ... ";

            f32* X_ref = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));
            memset(X_ref, 0, BX_elems * sizeof(f32));
            s_trsm_right_lower_t_reference(B, X_ref, L, n, m, info.th);

            memcpy(B_copy, B, BX_elems * sizeof(f32));
            memset(X, 0, BX_elems * sizeof(f32));
            info.kernel_f32(B_copy, X, L, n, m);

            i32 mismatch_idx = equal_within_tol(X_ref, X, BX_elems);
            if (mismatch_idx >= 0) {
                u64 row, col;
                linear_tiled_idx_to_row_major(info.th, m, (u64) mismatch_idx, &row, &col);
                std::cerr << "FAILED!\n";
                std::cerr << "First mismatch at row = " << row << " col = " << col << "\n";
                std::cerr << "got " << X[mismatch_idx] << " expected " << X_ref[mismatch_idx] << "\n";
                return 1;
            }
            std::cout << "OK!\n";
        } else {
            std::cout << "Skipping correctness check.\n";
        }

        memcpy(B_copy, B, BX_elems * sizeof(f32));
        memset(X, 0, BX_elems * sizeof(f32));
        info.kernel_f32(B_copy, X, L, n, m);

        auto start = chrono::high_resolution_clock::now();
        for (u64 r = 0; r < nreps; ++r) info.kernel_f32(B_copy, X, L, n, m);
        auto end = chrono::high_resolution_clock::now();

        f64 avg_time_ns = chrono::duration<f64, std::nano>(end - start).count() / nreps;
        std::cout << "Avg time: " << avg_time_ns / 1e3 << " us\n";

        mempool_free(&pool);
    } else {
        u64 total_bytes = (L_elems * 3 + BX_elems * 4) * sizeof(f64);

        mempool pool;
        mempool_init(&pool, total_bytes, 1);

        f64* H = (f64*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f64));
        f64* P = (f64*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f64));
        f64* L = (f64*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f64));
        f64* B = (f64*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f64));
        f64* X = (f64*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f64));
        f64* B_copy = (f64*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f64));

        for (u64 i = 0; i < L_elems; ++i) H[i] = (f64) rand() / RAND_MAX - 0.5;

        materialize_identity_d(P, m, info.th);
        d_fma_mm_nt_baseline(P, P, H, H, m, m, m, info.th);

        memset(L, 0, L_elems * sizeof(f64));
        d_cholesky_reference(L, P, m, info.th);

        for (u64 i = 0; i < BX_elems; ++i) B[i] = (f64) rand() / RAND_MAX - 0.5;

        if (check_correctness) {
            std::cout << "Checking correctness ... ";

            f64* X_ref = (f64*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f64));
            memset(X_ref, 0, BX_elems * sizeof(f64));
            d_trsm_right_lower_t_reference(B, X_ref, L, n, m, info.th);

            memcpy(B_copy, B, BX_elems * sizeof(f64));
            memset(X, 0, BX_elems * sizeof(f64));
            info.kernel_f64(B_copy, X, L, n, m);

            i32 mismatch_idx = equal_within_tol_d(X_ref, X, BX_elems);
            if (mismatch_idx >= 0) {
                u64 row, col;
                linear_tiled_idx_to_row_major(info.th, m, (u64) mismatch_idx, &row, &col);
                std::cerr << "FAILED!\n";
                std::cerr << "First mismatch at row = " << row << " col = " << col << "\n";
                std::cerr << "got " << X[mismatch_idx] << " expected " << X_ref[mismatch_idx] << "\n";
                return 1;
            }
            std::cout << "OK!\n";
        } else {
            std::cout << "Skipping correctness check.\n";
        }

        memcpy(B_copy, B, BX_elems * sizeof(f64));
        memset(X, 0, BX_elems * sizeof(f64));
        info.kernel_f64(B_copy, X, L, n, m);

        auto start = chrono::high_resolution_clock::now();
        for (u64 r = 0; r < nreps; ++r) info.kernel_f64(B_copy, X, L, n, m);
        auto end = chrono::high_resolution_clock::now();

        f64 avg_time_ns = chrono::duration<f64, std::nano>(end - start).count() / nreps;
        std::cout << "Avg time: " << avg_time_ns / 1e3 << " us\n";

        mempool_free(&pool);
    }

    return 0;
}
