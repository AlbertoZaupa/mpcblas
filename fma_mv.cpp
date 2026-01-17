#include <chrono>
#include <iostream>
#include <common.h>

using namespace std;
const char* fma_mv_names[] = {
    "row-panel major",
    "column-panel major"
};


void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint>     Set fma_mv ID\n"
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

        // 3. Check for specific flags
        if (arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } 
        else if (arg == "--id") {
            // Ensure there is a subsequent argument (the value)
            if (i + 1 < argc) { 
                fma_mv_id = std::stoi(argv[++i]); // Increment 'i' to consume the value
            } else {
                std::cerr << "--id requires a value argument.\n";
                return 1;
            }
        } 
        else if (arg == "--check") {
            if (i + 1 < argc) {
                // Parse 0 or 1 as boolean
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

    void (*fma_mv)(f32*, f32*, f32*, u32);
    void (*fma_mv_baseline)(f32*, f32*, f32*, u32);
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
    f32* y = new f32[nfloats];
    f32* A = y + n;
    f32* x = A + n*n;
    for (u32 i=0; i<nfloats; i++) y[i] = (f32) i / nfloats;

    if (check_correctenss) {
        f32* y_cmp = new f32[n];
        for (u32 i=0; i<n; i++) y_cmp[i] = y[i];

        // Correctness check
        std::cout << "Checking correctness ... ";
        fma_mv(y, A, x, n);
        fma_mv_baseline(y_cmp, A, x, n);

        u32 correct = 1;
        for (u32 i=0; i<n; i++) {
            if (myabs(y_cmp[i] - y[i]) > tol) {
                correct = 0;
                break;
            }
        }
        if (!correct) {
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