#include <chrono>
#include <iostream>
#include <cstring>
#include <linalg.h>
#include <utils.h>

using namespace std;

using uut_f32_kernel = void (*)(f32*, f32*, u64);
using uut_f64_kernel = void (*)(f64*, f64*, u64);

struct KernelInfo {
    const char* name;
    uut_f32_kernel kernel_f32;
    uut_f64_kernel kernel_f64;
    u64 th;
    bool is_f64;
};

static void wrap_fma_mm_f32(f32* dst, f32* U, u64 n) {
    s_zero(dst, n*n);
    s_fma_mm_nt_16x4_th16(dst, dst, U, U, n, n, n);
}

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
static void wrap_fma_mm_f64(f64* dst, f64* U, u64 n) {
    d_zero(dst, n*n);
    d_fma_mm_nt_8x4_th8(dst, dst, U, U, n, n, n);
}
#endif

static KernelInfo kernels[] = {
    {"pinv_UUt (sym, f32 th16)", s_spdinv_UUt_kernel_th16, nullptr, 16, false},
    {"fma_mm_nt (generic, f32 th16)", wrap_fma_mm_f32, nullptr, 16, false},
#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    {"pinv_UUt (sym, f64 th8)", nullptr, d_spdinv_UUt_kernel_th8, 8, true},
    {"fma_mm_nt (generic, f64 th8)", nullptr, wrap_fma_mm_f64, 8, true},
#endif
};
static const int NUM_KERNELS = sizeof(kernels) / sizeof(kernels[0]);

void printUsage(const char* progName) {
    cout << "Usage: " << progName << " [options]\n"
         << "Options:\n"
         << "  --n <uint>      (log2 of) matrix dimension\n"
         << "  --N <uint>      Direct matrix dimension\n"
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
    i32 kernel_id = -1;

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

    if (kernel_id >= NUM_KERNELS) {
        cerr << "Error: kernel id out of range.\n";
        return 1;
    }

    cout << "=== spdinv_UUt Benchmark ===\n";
    cout << "n = " << n << ", nreps = " << nreps << "\n\n";

    int k_start = (kernel_id >= 0) ? kernel_id : 0;
    int k_end   = (kernel_id >= 0) ? kernel_id + 1 : NUM_KERNELS;

    for (int k = k_start; k < k_end; k++) {
        KernelInfo& info = kernels[k];
        if (n % info.th != 0) {
            cerr << "Error: n must be a multiple of " << info.th
                 << " for kernel " << info.name << "\n";
            return 1;
        }

        cout << "--- Kernel " << k << ": " << info.name << " ---\n";
        u64 nn = n * n;

        if (!info.is_f64) {
            mempool pool;
            mempool_init(&pool, nn * 6 * sizeof(f32), 1);

            f32* U = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
            f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
            f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));

            s_zero(U, nn);
            for (u64 i = 0; i < n; i++)
                for (u64 j = i; j < n; j++)
                    U[to_tiled_idx(info.th, n, i, j)] = (f32) rand() / RAND_MAX - 0.5f;

            if (check_correctness) {
                cout << "Checking correctness ... ";
                s_zero(ref, nn);
                s_spdinv_UUt_reference(ref, U, n, info.th);

                s_zero(dst, nn);
                info.kernel_f32(dst, U, n);

                i32 mismatch_idx = equal_within_tol(ref, dst, nn);
                if (mismatch_idx >= 0) {
                    cerr << "FAILED!\n";
                    u64 row, col;
                    linear_tiled_idx_to_row_major(info.th, n, (u64) mismatch_idx, &row, &col);
                    cerr << "  First mismatch at row=" << row << " col=" << col << "\n";
                    cerr << "  got " << dst[mismatch_idx] << " expected " << ref[mismatch_idx] << "\n";
                    cout << "\n";
                    mempool_free(&pool);
                    continue;
                }
                cout << "OK!\n";
            }

            info.kernel_f32(dst, U, n);
            auto start = chrono::high_resolution_clock::now();
            for (u64 r = 0; r < nreps; r++) info.kernel_f32(dst, U, n);
            auto end = chrono::high_resolution_clock::now();
            f64 avg_time_ns = chrono::duration<f64, nano>(end - start).count() / nreps;
            cout << "  Avg time: " << avg_time_ns / 1e3 << " us\n";
            mempool_free(&pool);
            continue;
        }

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
        mempool pool;
        mempool_init(&pool, nn * 6 * sizeof(f64), 1);

        f64* U = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
        f64* dst = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
        f64* ref = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));

        d_zero(U, nn);
        for (u64 i = 0; i < n; i++)
            for (u64 j = i; j < n; j++)
                U[to_tiled_idx(info.th, n, i, j)] = (f64) rand() / RAND_MAX - 0.5;

        if (check_correctness) {
            cout << "Checking correctness ... ";
            d_zero(ref, nn);
            d_spdinv_UUt_reference(ref, U, n, info.th);

            d_zero(dst, nn);
            info.kernel_f64(dst, U, n);

            i32 mismatch_idx = equal_within_tol_d(ref, dst, nn);
            if (mismatch_idx >= 0) {
                cerr << "FAILED!\n";
                u64 row, col;
                linear_tiled_idx_to_row_major(info.th, n, (u64) mismatch_idx, &row, &col);
                cerr << "  First mismatch at row=" << row << " col=" << col << "\n";
                cerr << "  got " << dst[mismatch_idx] << " expected " << ref[mismatch_idx] << "\n";
                cout << "\n";
                mempool_free(&pool);
                continue;
            }
            cout << "OK!\n";
        }

        info.kernel_f64(dst, U, n);
        auto start = chrono::high_resolution_clock::now();
        for (u64 r = 0; r < nreps; r++) info.kernel_f64(dst, U, n);
        auto end = chrono::high_resolution_clock::now();
        f64 avg_time_ns = chrono::duration<f64, nano>(end - start).count() / nreps;
        cout << "  Avg time: " << avg_time_ns / 1e3 << " us\n";
        mempool_free(&pool);
#endif
    }
    return 0;
}
