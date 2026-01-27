#include <chrono>
#include <iostream>
#include <common.h>
#include <utils.h>
#include <mempool.h>

using namespace std;
const char* fma_mv_names[] = {
    "row-panel major",
    "column-panel major"
};


void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint>     Set fma_mv ID\n" // 0 is 'row-panel major', 1 is 'column-panel major'
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --n <uint>      (log2 of) number of rows and columns\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --help          Show this message\n";
}

i32 main(i32 argc, char** argv) {
    u32 n = 64;
    u64 nreps = 1 << 23;
    u32 fma_mv_id = 0;
    bool check_correctenss = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } 
        else if (arg == "--id") {
            if (i + 1 < argc) { 
                fma_mv_id = std::stoi(argv[++i]);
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

    void (*fma_mv)(f32*, f32*, f32*, u64);
    void (*fma_mv_baseline)(f32*, f32*, f32*, u64);
    switch (fma_mv_id) {
        case 0:
            fma_mv = fma_mv_rpm;
            fma_mv_baseline = fma_mv_rpm_baseline;
            break;
        case 1:
            fma_mv = fma_mv_cpm;
            fma_mv_baseline = fma_mv_cpm_baseline;
            break;
        default:
            std::cerr << "Unknown fma_mv ID: " << fma_mv_id << "\n";
            exit(1);
            break;
    }
    std::cout << "Running benchmark on " << fma_mv_names[fma_mv_id] << "\n";
    std::cout << "n = " << n << ", nreps = " << nreps << "\n";

    u32 nfloats = 2*n + n*n;
    mempool pool;
    mempool_init(&pool, nfloats << 2);
    f32* y = (f32*) mempool_alloc_64B_aligned(&pool, n*4);
    f32* A = (f32*) mempool_alloc_64B_aligned(&pool, n*n*4);
    f32* x = (f32*) mempool_alloc_64B_aligned(&pool, n*4);
    for (u32 i=0; i<nfloats; i++) y[i] = (f32) i / nfloats;

    if (check_correctenss) {
        f32* y_cmp = (f32*) mempool_alloc_64B_aligned(&pool, n*4);
        for (u32 i=0; i<n; i++) y_cmp[i] = y[i];

        std::cout << "Checking correctness ... ";
        fma_mv(y, A, x, n);
        fma_mv_baseline(y_cmp, A, x, n);

        if (!equal_within_tol(y_cmp, y, n)) {
            std::cerr << "\nCorrectness check failed for " << fma_mv_names[fma_mv_id] << "\n";
            exit(1);
        }
        std::cout << "OK!\n";
    }
    else std::cout << "Skipping correctness check.\n";

    auto start = chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; r++) fma_mv(y, A, x, n);
    auto end = chrono::high_resolution_clock::now();

    f64 avg_time_ns = chrono::duration<f64, std::nano>(end - start).count() / nreps;
    u32 nfmas = n*n;
    std::cout << "Estimated Gfma/s of " << fma_mv_names[fma_mv_id] <<": " << nfmas / avg_time_ns << "\n";
}