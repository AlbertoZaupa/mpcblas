#include <chrono>
#include <iostream>
#include <cstring>
#include <linalg.h>
#include <utils.h>

using namespace std;

using spdinv_f32_kernel = void (*)(f32*, f32*, u64);
using spdinv_f64_kernel = void (*)(f64*, f64*, u64);

struct KernelInfo {
    const char* name;
    spdinv_f32_kernel kernel_f32;
    spdinv_f64_kernel kernel_f64;
    u64 th;
    bool is_f64;
};

static KernelInfo kernels[] = {
    {"spdinv_th16 (f32)", s_spdinv_th16, nullptr, 16, false},
#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    {"spdinv_th8 (f64)", nullptr, d_spdinv_th8, 8, true},
#endif
};

static const int NUM_KERNELS = sizeof(kernels) / sizeof(kernels[0]);

void printUsage(const char* progName) {
    cout << "Usage: " << progName << " [options]\n"
         << "Options:\n"
          << "  --n <uint>      (log2 of) matrix dimension\n"
          << "  --N <uint>      Direct matrix dimension (must be multiple of th)\n"
         << "  --th <uint>     Legacy selector (16=f32, 8=f64 on arm64/AVX2)\n"
         << "  --id <uint>     Kernel ID (0-" << (NUM_KERNELS - 1) << ")\n"
         << "  --nreps <uint>  (log2 of) repetitions for timing\n"
         << "  --check <0/1>   Enable correctness check (default: 1)\n"
         << "  --help          Show this message\n"
         << "\nKernel IDs:\n";
    for (int i = 0; i < NUM_KERNELS; ++i) {
        cout << "  " << i << ": " << kernels[i].name << "\n";
    }
}

int main(int argc, char** argv) {
    u64 n = 32;
    u64 nreps = 1 << 20;
    u64 th = 16;
    i32 kernel_id = -1;
    bool check_correctness = true;

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--help") { printUsage(argv[0]); return 0; }
        else if (arg == "--n" && i + 1 < argc) n = 1 << stoi(argv[++i]);
        else if (arg == "--N" && i + 1 < argc) n = stoi(argv[++i]);
        else if (arg == "--th" && i + 1 < argc) th = stoi(argv[++i]);
        else if (arg == "--id" && i + 1 < argc) kernel_id = stoi(argv[++i]);
        else if (arg == "--nreps" && i + 1 < argc) nreps = ((u64)1) << ((u64)stoi(argv[++i]));
        else if (arg == "--check" && i + 1 < argc) check_correctness = stoi(argv[++i]) != 0;
        else { cerr << "Unknown argument: " << arg << "\n"; printUsage(argv[0]); return 1; }
    }

    if (kernel_id < -1 || kernel_id >= NUM_KERNELS) {
        cerr << "Error: invalid kernel id.\n";
        return 1;
    }

    if (kernel_id < 0) {
        if (th == 16) kernel_id = 0;
#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
        else if (th == 8) kernel_id = 1;
#endif
        else {
            cerr << "Error: unsupported --th " << th << ".\n";
            return 1;
        }
    }

    KernelInfo& info = kernels[kernel_id];
    if (n % info.th != 0) {
        cerr << "Error: n must be a multiple of th (" << info.th << "), got " << n << "\n";
        return 1;
    }

    cout << "=== spdinv Benchmark ===\n";
    cout << "kernel = " << info.name << "\n";
    cout << "n = " << n << ", th = " << info.th << ", nreps = " << nreps << "\n\n";

    u64 nn = n * n;

    if (!info.is_f64) {
        mempool pool;
        mempool_init(&pool, nn * 8 * sizeof(f32), 1);

        f32* H      = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
        f32* P      = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
        f32* P_copy = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
        f32* dst    = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
        f32* ref    = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
        f32* tmp    = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));

        for (u64 i = 0; i < nn; ++i) H[i] = (f32) rand() / RAND_MAX - 0.5f;

        s_materialize_identity_th16(P, n);
        s_fma_mm_nt_baseline(P, P, H, H, n, n, n, info.th);
        memcpy(P_copy, P, nn * sizeof(f32));

        if (check_correctness) {
            cout << "Checking correctness ... ";

            f32* P_ref = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
            memcpy(P_ref, P_copy, nn * sizeof(f32));
            s_spdinv_reference(ref, P_ref, tmp, n, info.th);

            memcpy(P, P_copy, nn * sizeof(f32));
            info.kernel_f32(dst, P, n);

            i32 mismatch_idx = equal_within_tol(ref, dst, nn);
            if (mismatch_idx >= 0) {
                cerr << "FAILED!\n";
                u64 row, col;
                linear_tiled_idx_to_row_major(info.th, n, (u64)mismatch_idx, &row, &col);
                cerr << "  First mismatch at row=" << row << " col=" << col << "\n";
                cerr << "  got " << dst[mismatch_idx] << " expected " << ref[mismatch_idx] << "\n";
                mempool_free(&pool);
                return 1;
            }
            cout << "OK!\n";
        }

        memcpy(P, P_copy, nn * sizeof(f32));
        info.kernel_f32(dst, P, n);

        auto start = chrono::high_resolution_clock::now();
        for (u64 r = 0; r < nreps; ++r) info.kernel_f32(dst, P, n);
        auto end = chrono::high_resolution_clock::now();

        f64 total_ns = chrono::duration<f64, nano>(end - start).count();
        f64 avg_time_ns = total_ns / nreps;
        f64 ops = (f64) n * n * n;

        cout << "Average time: " << avg_time_ns / 1e3 << " us\n";
        cout << "Estimated GFLOPS / s: " << ops / avg_time_ns << "\n";
        mempool_free(&pool);
        return 0;
    }

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    mempool pool;
    mempool_init(&pool, nn * 8 * sizeof(f64), 1);

    f64* H      = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
    f64* P      = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
    f64* P_copy = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
    f64* dst    = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
    f64* ref    = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
    f64* tmp    = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));

    for (u64 i = 0; i < nn; ++i) H[i] = (f64) rand() / RAND_MAX - 0.5;

    d_materialize_identity_th8(P, n);
    d_fma_mm_nt_baseline(P, P, H, H, n, n, n, info.th);
    memcpy(P_copy, P, nn * sizeof(f64));

    if (check_correctness) {
        cout << "Checking correctness ... ";

        f64* P_ref = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
        memcpy(P_ref, P_copy, nn * sizeof(f64));
        d_spdinv_reference(ref, P_ref, tmp, n, info.th);

        memcpy(P, P_copy, nn * sizeof(f64));
        info.kernel_f64(dst, P, n);

        i32 mismatch_idx = equal_within_tol_d(ref, dst, nn);
        if (mismatch_idx >= 0) {
            cerr << "FAILED!\n";
            u64 row, col;
            linear_tiled_idx_to_row_major(info.th, n, (u64)mismatch_idx, &row, &col);
            cerr << "  First mismatch at row=" << row << " col=" << col << "\n";
            cerr << "  got " << dst[mismatch_idx] << " expected " << ref[mismatch_idx] << "\n";
            mempool_free(&pool);
            return 1;
        }
        cout << "OK!\n";
    }

    memcpy(P, P_copy, nn * sizeof(f64));
    info.kernel_f64(dst, P, n);

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) info.kernel_f64(dst, P, n);
    auto end = chrono::high_resolution_clock::now();

    f64 total_ns = chrono::duration<f64, nano>(end - start).count();
    f64 avg_time_ns = total_ns / nreps;
    f64 ops = (f64) n * n * n;

    cout << "Average time: " << avg_time_ns / 1e3 << " us\n";
    cout << "Estimated GFLOPS / s: " << ops / avg_time_ns << "\n";
    mempool_free(&pool);
    return 0;
#else
    cerr << "Error: selected kernel requires arm64 or AVX2 build support.\n";
    return 1;
#endif
}
