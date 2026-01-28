#include <chrono>
#include <iostream>
#include <common.h>
#include <utils.h>
#include <mempool.h>

using namespace std;
const char* fma_mm_names[] = {
    "NT column-panel major",
};


void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint>     Set fma_mm ID\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --n <uint>      (log2 of) number of rows of C\n"
              << "  --m <uint>      (log2 of) number of columns of C\n"
              << "  --k <uint>      (log2 of) inner dimension\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --help          Show this message\n";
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
        else if (arg == "--id") {
            if (i + 1 < argc) { 
                fma_mm_id = std::stoi(argv[++i]);
            } else {
                std::cerr << "--id requires a value argument.\n";
                return 1;
            }
        } 
        else if (arg == "--check") {
            if (i + 1 < argc) {
                check_correctenss = std::stoi(argv[++i]) != 0; 
            } else {
                std::cerr << "--check requires a value (0 or 1).\n";
                return 1;
            }
        } 
        else if (arg == "--n") {
            if (i + 1 < argc) {
                n = 1 << std::stoi(argv[++i]);
            } else {
                std::cerr << "--n requires a value argument.\n";
                return 1;
            }
        }
        else if (arg == "--m") {
            if (i + 1 < argc) {
                m = 1 << std::stoi(argv[++i]);
            } else {
                std::cerr << "--m requires a value argument.\n";
                return 1;
            }
        } 
        else if (arg == "--k") {
            if (i + 1 < argc) {
                k = 1 << std::stoi(argv[++i]);
            } else {
                std::cerr << "--k requires a value argument.\n";
                return 1;
            }
        } 
        else if (arg == "--nreps") {
            if (i + 1 < argc) {
                nreps = ((u64) 1) << ((u64) std::stoi(argv[++i]));
            } else {
                std::cerr << "--nreps requires a value argument.\n";
                return 1;
            }
        }
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    void (*fma_mm)(f32*, f32*, f32*, u64, u64, u64);
    void (*fma_mm_baseline)(f32*, f32*, f32*, u64, u64, u64);
    switch (fma_mm_id) {
        case 0:
            fma_mm = fma_mm_nt;
            fma_mm_baseline = fma_mm_nt_baseline;
            break;
        default:
            std::cerr << "Unknown fma_mm ID: " << fma_mm_id << "\n";
            exit(1);
            break;
    }
    std::cout << "Running benchmark on " << fma_mm_names[fma_mm_id] << "\n";
    std::cout << "n = " << n << ", m = " << m << ", k = " << k << ", nreps = " << nreps << "\n";

    u32 nfloats = 2*n*m + n*k + k*m;
    mempool pool;
    mempool_init(&pool, (nfloats << 2) + 64);
    f32* C = (f32*) mempool_alloc_64B_aligned(&pool, n*m*4);
    f32* A = (f32*) mempool_alloc_64B_aligned(&pool, n*k*4);
    f32* B = (f32*) mempool_alloc_64B_aligned(&pool, m*k*4);
    for (u32 i=0; i<nfloats; i++) C[i] = (f32) i / nfloats;

    if (check_correctenss) {
        f32* C_cmp = (f32*) mempool_alloc_64B_aligned(&pool, n*m*4);
        for (u32 i=0; i<n*m; i++) C_cmp[i] = C[i];

        std::cout << "Checking correctness ... ";
        fma_mm(C, A, B, n, m, k);
        fma_mm_baseline(C_cmp, A, B, n, m, k);

        i32 mismatch_idx;
        if ((mismatch_idx = equal_within_tol(C_cmp, C, n*m)) >= 0) {
            std::cerr << "\nCorrectness check failed for " << fma_mm_names[fma_mm_id] << "\n";
            u32 row, col;
            linear_tiled8_idx_to_row_major(m, mismatch_idx, &row, &col);
            std::cerr << "First mismatch at row = " << row << " col = " << col << "\n";
            std::cerr << "got " << C[mismatch_idx] << " expected " << C_cmp[mismatch_idx] << "\n";
            exit(1);
        }
        std::cout << "OK!\n";
    }
    else std::cout << "Skipping correctness check.\n";

    auto start = chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; r++) fma_mm(C, A, B, n, m, k);
    auto end = chrono::high_resolution_clock::now();

    f64 avg_time_ns = chrono::duration<f64, std::nano>(end - start).count() / nreps;
    u32 nfmas = n*m*k;
    std::cout << "Estimated Gfma/s of " << fma_mm_names[fma_mm_id] <<": " << nfmas / avg_time_ns << "\n";
}