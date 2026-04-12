#include <chrono>
#include <iostream>
#include <cstring>
#include <linalg.h>
#include <utils.h>

using namespace std;

using trsv_kernel_t = void (*)(f32*, f32*, f32*, u64);
#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
using d_trsv_kernel_t = void (*)(f64*, f64*, f64*, u64);
#endif

static void trsv_lower_n_reference(f32* y, f32* x, f32* L, u64 n, u64 th) {
    for (u64 i = 0; i < n; ++i) {
        f32 acc = y[i];
        for (u64 j = 0; j < i; ++j) {
            acc -= L[to_tiled_idx(th, n, i, j)] * x[j];
        }
        x[i] = acc * L[to_tiled_idx(th, n, i, i)];
    }
}

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
static void trsv_lower_n_reference_d(f64* y, f64* x, f64* L, u64 n, u64 th) {
    for (u64 i = 0; i < n; ++i) {
        f64 acc = y[i];
        for (u64 j = 0; j < i; ++j) {
            acc -= L[to_tiled_idx(th, n, i, j)] * x[j];
        }
        x[i] = acc * L[to_tiled_idx(th, n, i, i)];
    }
}

static void trsv_lower_t_reference_d(f64* y, f64* x, f64* L, u64 n, u64 th) {
    for (u64 ii = n; ii > 0; --ii) {
        u64 i = ii - 1;
        f64 acc = y[i];
        for (u64 j = i + 1; j < n; ++j) {
            acc -= L[to_tiled_idx(th, n, j, i)] * x[j];
        }
        x[i] = acc * L[to_tiled_idx(th, n, i, i)];
    }
}
#endif

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --n <uint>      (log2 of) vector size\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --op <t/n>      Solve L' x = y (t) or L x = y (n)\n"
              << "  --th <uint>     Tile height (8 or 16)\n"
              << "  --help          Show this message\n";
}

int main(int argc, char** argv) {
    u64 n = 64;
    u64 nreps = 1 << 20;
    u64 th = 16;
    char op = 't';
    bool check_correctness = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--n") {
            if (i + 1 < argc) n = 1ULL << std::stoi(argv[++i]);
        } else if (arg == "--nreps") {
            if (i + 1 < argc) nreps = 1ULL << std::stoi(argv[++i]);
        } else if (arg == "--check") {
            if (i + 1 < argc) check_correctness = std::stoi(argv[++i]) != 0;
        } else if (arg == "--op") {
            if (i + 1 < argc) {
                std::string mode = argv[++i];
                if (mode == "t" || mode == "T") op = 't';
                else if (mode == "n" || mode == "N") op = 'n';
                else {
                    std::cerr << "Error: --op must be either 't' or 'n'.\n";
                    return 1;
                }
            }
        } else if (arg == "--th") {
            if (i + 1 < argc) th = (u64) std::stoi(argv[++i]);
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    trsv_kernel_t trsv_kernel = nullptr;
    if (th == 16 && op == 't') trsv_kernel = s_trsv_lower_t_th16;
    else if (th == 8 && op == 't') trsv_kernel = s_trsv_lower_t_th8;
    else if (th == 16 && op == 'n') trsv_kernel = s_trsv_lower_n_th16;
    else if (th == 8 && op == 'n') trsv_kernel = s_trsv_lower_n_th8;

    std::cout << "Running TRSV Benchmark (" << (op == 't' ? "L' x = y" : "L x = y") << ")\n";
    std::cout << "n = " << n << ", nreps = " << nreps << ", th = " << th << ", op = " << op << "\n";

    if (th != 16 && th != 8) {
        std::cerr << "Error: TH must be either 8 or 16.\n";
        return 1;
    }
    if (trsv_kernel == nullptr) {
        std::cerr << "Error: unsupported (th, op) combination.\n";
        return 1;
    }
    if (n % th != 0) {
        std::cerr << "Error: n must be a multiple of TH (" << th << ").\n";
        return 1;
    }

    u64 nn = n * n;
    u64 total_bytes = (nn + 6 * n) * sizeof(f32);

    mempool pool;
    mempool_init(&pool, total_bytes, 1);

    f32* L      = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* y0     = (f32*) mempool_alloc_64B_aligned(&pool, n * sizeof(f32));
    f32* y_work = (f32*) mempool_alloc_64B_aligned(&pool, n * sizeof(f32));
    f32* y_ref  = (f32*) mempool_alloc_64B_aligned(&pool, n * sizeof(f32));
    f32* x      = (f32*) mempool_alloc_64B_aligned(&pool, n * sizeof(f32));
    f32* x_ref  = (f32*) mempool_alloc_64B_aligned(&pool, n * sizeof(f32));

    // Build random lower-triangular L in tiled layout.
    // Diagonal stores inverse values by project convention.
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j < n; ++j) {
            u64 idx = to_tiled_idx(th, n, i, j);
            if (i < j) {
                L[idx] = 0.0f;
            } else if (i == j) {
                f32 diag = 0.75f + (f32) rand() / RAND_MAX;
                L[idx] = 1.0f / diag;
            } else {
                L[idx] = 0.1f * ((f32) rand() / RAND_MAX - 0.5f);
            }
        }
    }

    for (u64 i = 0; i < n; ++i) y0[i] = (f32) rand() / RAND_MAX;

    if (check_correctness) {
        std::cout << "Checking correctness ... ";

        memcpy(y_ref, y0, n * sizeof(f32));
        memset(x_ref, 0, n * sizeof(f32));
        if (op == 't') s_trsv_lower_t_baseline(y_ref, x_ref, L, n, th);
        else trsv_lower_n_reference(y_ref, x_ref, L, n, th);

        memcpy(y_work, y0, n * sizeof(f32));
        memset(x, 0, n * sizeof(f32));
        trsv_kernel(y_work, x, L, n);

        i32 mismatch_idx;
        if ((mismatch_idx = equal_within_tol(x_ref, x, n)) >= 0) {
            std::cerr << "FAILED!\n";
            std::cerr << "First mismatch at index " << mismatch_idx << "\n";
            std::cerr << "got " << x[mismatch_idx]
                      << " expected " << x_ref[mismatch_idx] << "\n";
            return 1;
        }

        std::cout << "OK!\n";
    } else {
        std::cout << "Skipping correctness check.\n";
    }

    // Warmup
    memcpy(y_work, y0, n * sizeof(f32));
    memset(x, 0, n * sizeof(f32));
    trsv_kernel(y_work, x, L, n);

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) {
        trsv_kernel(y_work, x, L, n);
    }
    auto end = chrono::high_resolution_clock::now();

    f64 total_ns = chrono::duration<f64, std::nano>(end - start).count();
    f64 avg_time_ns = total_ns / nreps;

    f64 nfmuladd = (f64)n * ((f64)n - 1.0) / 2.0;
    std::cout << "Avg time: " << avg_time_ns / 1e3 << " us\n";
    std::cout << "Estimated Gfma/s: " << nfmuladd / avg_time_ns << "\n";

    mempool_free(&pool);

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    if (th == 8) {
        d_trsv_kernel_t d_trsv_kernel = (op == 't') ? d_trsv_lower_t_th8 : d_trsv_lower_n_th8;
        std::cout << "\nRunning FP64 TRSV Benchmark (" << (op == 't' ? "L' x = y" : "L x = y") << ")\n";

        u64 total_bytes_d = (nn + 6 * n) * sizeof(f64);

        mempool pool_d;
        mempool_init(&pool_d, total_bytes_d, 1);

        f64* L_d      = (f64*) mempool_alloc_64B_aligned(&pool_d, nn * sizeof(f64));
        f64* y0_d     = (f64*) mempool_alloc_64B_aligned(&pool_d, n * sizeof(f64));
        f64* y_work_d = (f64*) mempool_alloc_64B_aligned(&pool_d, n * sizeof(f64));
        f64* y_ref_d  = (f64*) mempool_alloc_64B_aligned(&pool_d, n * sizeof(f64));
        f64* x_d      = (f64*) mempool_alloc_64B_aligned(&pool_d, n * sizeof(f64));
        f64* x_ref_d  = (f64*) mempool_alloc_64B_aligned(&pool_d, n * sizeof(f64));

        for (u64 i = 0; i < n; ++i) {
            for (u64 j = 0; j < n; ++j) {
                u64 idx = to_tiled_idx(8, n, i, j);
                if (i < j) L_d[idx] = 0.0;
                else if (i == j) {
                    f64 diag = 0.75 + (f64) rand() / RAND_MAX;
                    L_d[idx] = 1.0 / diag;
                } else {
                    L_d[idx] = 0.1 * ((f64) rand() / RAND_MAX - 0.5);
                }
            }
        }

        for (u64 i = 0; i < n; ++i) y0_d[i] = (f64) rand() / RAND_MAX;

        if (check_correctness) {
            std::cout << "Checking correctness (fp64) ... ";

            memcpy(y_ref_d, y0_d, n * sizeof(f64));
            memset(x_ref_d, 0, n * sizeof(f64));
            if (op == 't') trsv_lower_t_reference_d(y_ref_d, x_ref_d, L_d, n, 8);
            else trsv_lower_n_reference_d(y_ref_d, x_ref_d, L_d, n, 8);

            memcpy(y_work_d, y0_d, n * sizeof(f64));
            memset(x_d, 0, n * sizeof(f64));
            d_trsv_kernel(y_work_d, x_d, L_d, n);

            i32 mismatch_idx = equal_within_tol_d(x_ref_d, x_d, n);
            if (mismatch_idx >= 0) {
                std::cerr << "FAILED!\n";
                std::cerr << "First mismatch at index " << mismatch_idx << "\n";
                std::cerr << "got " << x_d[mismatch_idx]
                          << " expected " << x_ref_d[mismatch_idx] << "\n";
                return 1;
            }
            std::cout << "OK!\n";
        }

        memcpy(y_work_d, y0_d, n * sizeof(f64));
        memset(x_d, 0, n * sizeof(f64));
        d_trsv_kernel(y_work_d, x_d, L_d, n);

        auto dstart = chrono::high_resolution_clock::now();
        for (u64 r = 0; r < nreps; ++r) {
            d_trsv_kernel(y_work_d, x_d, L_d, n);
        }
        auto dend = chrono::high_resolution_clock::now();

        f64 d_total_ns = chrono::duration<f64, std::nano>(dend - dstart).count();
        f64 d_avg_time_ns = d_total_ns / nreps;

        std::cout << "Avg time (fp64): " << d_avg_time_ns / 1e3 << " us\n";
        std::cout << "Estimated Gfma/s (fp64): " << nfmuladd / d_avg_time_ns << "\n";

        mempool_free(&pool_d);
    } else {
        std::cout << "\nSkipping fp64 TRSV benchmark: only available for th=8.\n";
    }
#endif

    return 0;
}
