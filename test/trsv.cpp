#include <chrono>
#include <iostream>
#include <cstring>
#include <linalg.h>
#include <utils.h>

using namespace std;

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --n <uint>      (log2 of) vector size\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --th <uint>     Tile height (only 16 right now)\n"
              << "  --help          Show this message\n";
}

int main(int argc, char** argv) {
    u64 n = 64;
    u64 nreps = 1 << 20;
    u64 th = 16;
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
        } else if (arg == "--th") {
            if (i + 1 < argc) th = (u64) std::stoi(argv[++i]);
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    std::cout << "Running TRSV Lower^T Benchmark (L' x = y)\n";
    std::cout << "n = " << n << ", nreps = " << nreps << ", th = " << th << "\n";

    if (th != 16) {
        std::cerr << "Error: Only TH=16 is supported right now.\n";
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
        trsv_lower_t_baseline(y_ref, x_ref, L, n, th);

        memcpy(y_work, y0, n * sizeof(f32));
        memset(x, 0, n * sizeof(f32));
        trsv_lower_t(y_work, x, L, n);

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
    trsv_lower_t(y_work, x, L, n);

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) {
        trsv_lower_t(y_work, x, L, n);
    }
    auto end = chrono::high_resolution_clock::now();

    f64 total_ns = chrono::duration<f64, std::nano>(end - start).count();
    f64 avg_time_ns = total_ns / nreps;

    f64 nfmuladd = (f64)n * ((f64)n - 1.0) / 2.0;
    std::cout << "Avg time: " << avg_time_ns / 1e3 << " us\n";
    std::cout << "Estimated Gfma/s: " << nfmuladd / avg_time_ns << "\n";

    mempool_free(&pool);
    return 0;
}
