#include <chrono>
#include <iostream>
#include <linalg.h>
#include <utils.h>

using namespace std;

struct KernelInfo {
    const char* name;
    void (*kernel)(f32*, f32*, f32*, f32*, u64, u64, u64);
    u32 TH;          // Tile height for this kernel
    u32 n_div;       // n must be divisible by this
    u32 m_div;       // m must be divisible by this
};

KernelInfo kernels[] = {
    {"NT 8x8 (TH=8)",          fma_mm_nt_8x8_th8, 8, 8, 8},
    {"NT 16x4 (TH=16)",        fma_mm_nt_16x4_th16, 16, 16, 4},
};
const int NUM_KERNELS = sizeof(kernels) / sizeof(kernels[0]);

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint>     Set kernel ID (0-" << (NUM_KERNELS-1) << ")\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --n <uint>      (log2 of) number of rows of C\n"
              << "  --m <uint>      (log2 of) number of columns of C\n"
              << "  --k <uint>      (log2 of) inner dimension\n"
              << "  --N, --M, --K   Direct dimension values (not log2)\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --help          Show this message\n"
              << "\nKernel IDs:\n";
    for (int i = 0; i < NUM_KERNELS; i++) {
        std::cout << "  " << i << ": " << kernels[i].name 
                  << " (TH=" << kernels[i].TH 
                  << ", n%" << kernels[i].n_div 
                  << "=0, m%" << kernels[i].m_div << "=0)\n";
    }
}

i32 main(i32 argc, char** argv) {
    u32 n = 32;
    u32 m = 32;
    u32 k = 32;
    u64 nreps = 1 << 20;
    u32 fma_mm_id = 0;
    bool check_correctenss = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } 
        else if (arg == "--id" && i + 1 < argc) fma_mm_id = std::stoi(argv[++i]);
        else if (arg == "--check" && i + 1 < argc) check_correctenss = std::stoi(argv[++i]) != 0;
        else if (arg == "--n" && i + 1 < argc) n = 1 << std::stoi(argv[++i]);
        else if (arg == "--m" && i + 1 < argc) m = 1 << std::stoi(argv[++i]);
        else if (arg == "--k" && i + 1 < argc) k = 1 << std::stoi(argv[++i]);
        else if (arg == "--N" && i + 1 < argc) n = std::stoi(argv[++i]);
        else if (arg == "--M" && i + 1 < argc) m = std::stoi(argv[++i]);
        else if (arg == "--K" && i + 1 < argc) k = std::stoi(argv[++i]);
        else if (arg == "--nreps" && i + 1 < argc) nreps = ((u64) 1) << ((u64) std::stoi(argv[++i]));
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    if (fma_mm_id >= NUM_KERNELS) {
        std::cerr << "Unknown kernel ID: " << fma_mm_id << "\n";
        return 1;
    }

    KernelInfo& info = kernels[fma_mm_id];
    
    // Validate dimensions
    if (n % info.n_div != 0 || m % info.m_div != 0 || k % info.TH != 0) {
        std::cerr << "Error: Invalid dimensions for kernel " << info.name << "\n";
        std::cerr << "  n=" << n << " must be divisible by " << info.n_div << "\n";
        std::cerr << "  m=" << m << " must be divisible by " << info.m_div << "\n";
        std::cerr << "  k=" << k << " must be divisible by " << info.TH << "\n";
        return 1;
    }

    std::cout << "Running benchmark: " << info.name << " (TH=" << info.TH << ")\n";
    std::cout << "n = " << n << ", m = " << m << ", k = " << k << ", nreps = " << nreps << "\n";

    u32 nfloats = 3*n*m + n*k + k*m;
    mempool pool;
    mempool_init(&pool, (nfloats << 2) + 1024, 1);
    f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, n*m*4);
    f32* C = (f32*) mempool_alloc_64B_aligned(&pool, n*m*4);
    f32* A = (f32*) mempool_alloc_64B_aligned(&pool, n*k*4);
    f32* B = (f32*) mempool_alloc_64B_aligned(&pool, m*k*4);
    std::cout << "initializing data \n";
    for (u32 i=0; i<nfloats; i++) ((f32*)pool.data)[i] = (f32) i / nfloats;
    std::cout << "done\n";

    if (check_correctenss) {
        f32* C_cmp = (f32*) mempool_alloc_64B_aligned(&pool, n*m*4);
        std::cout << "C_cmp: " << (u64) C_cmp << "\n";
        std::cout << "C_cmp_end: " << (u64) (C_cmp + n*m) << "\n";
        std::cout << "dst: " << (u64) dst << "\n";
        std::cout << "dst_end: " << (u64) (dst + n*m) << "\n";
        std::cout << "pool: " << (u64) pool.data << "\n";
        std::cout << "pool_end: " << (u64) (pool.data + pool.size) << "\n";
        for (u32 i=0; i<n*m; i++) {
            C_cmp[i] = 0.0f;
            dst[i] = 0.0f;
        }
        std::cout << "zeroed out\n";

        std::cout << "Checking correctness ... ";
        info.kernel(dst, C, A, B, n, m, k);
        std::cout << "running baseline ... \n";
        fma_mm_nt_baseline(C_cmp, C, A, B, n, m, k, info.TH);
        std::cout << "baseline done\n";
        i32 mismatch_idx;
        if ((mismatch_idx = equal_within_tol(C_cmp, dst, n*m)) >= 0) {
            std::cerr << "\nCorrectness check failed for " << info.name << "\n";
            std::cerr << "First mismatch at index " << mismatch_idx << "\n";
            std::cerr << "got " << dst[mismatch_idx] << " expected " << C_cmp[mismatch_idx] << "\n";
            return 1;
        }
        std::cout << "OK!\n";
    }
    else std::cout << "Skipping correctness check.\n";

    auto start = chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; r++) info.kernel(C, C, A, B, n, m, k);
    auto end = chrono::high_resolution_clock::now();

    f64 avg_time_ns = chrono::duration<f64, std::nano>(end - start).count() / nreps;
    u64 nfmas = n*m*k;
    std::cout << "Average time: " << avg_time_ns / 1e3 << " us\n"; 
    std::cout << "Estimated Gfma/s: " << nfmas / avg_time_ns << "\n";
    
    
    return 0;
}