#include <chrono>
#include <iostream>
#include <linalg.h>
#include <utils.h>
#include <mempool.h>

using namespace std;
const char* fma_mv_names[] = {
    "s_fma_mv_t_th8_r64",
    "s_fma_mv_n_th64",
    "s_fma_mv_n_th8",
    "s_fma_mv_t_th8",
    "s_fma_mv_n_th8_r32",
    "s_fma_mv_n_th8_r24",
    "s_fma_mv_n_th8_r16",
    "s_fma_mv_n_th16_r32",
    "s_fma_mv_t_th16",
    "s_fma_mv_n_th16_r32_c2",
    "s_fma_mv_n_th16_c4"
};

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint>     Set fma_mv ID\n" 
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --n <uint>      (log2 of) number of rows and columns\n"
              << "  --rows <uint>   Number of rows (can be passed together with cols instead of n)\n"
              << "  --cols <uint>   Number of columns (can be passed together with rows instead of n)\n" 
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --help          Show this message\n";
}

i32 main(i32 argc, char** argv) {
    u64 rows = 64;
    u64 cols = 64;
    u64 nreps = 1 << 24;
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
                u32 val = 1 << std::stoi(argv[++i]);
                rows = val;
                cols = val;
            } else {
                std::cerr << "--n requires a value argument.\n";
                return 1;
            }
        } 
        else if (arg == "--rows") {
            if (i + 1 < argc) {
                rows = std::stoi(argv[++i]);
            } else {
                std::cerr << "--rows requires a value argument.\n";
                return 1;
            }
        }
        else if (arg == "--cols") {
            if (i + 1 < argc) {
                cols = std::stoi(argv[++i]);
            } else {
                std::cerr << "--cols requires a value argument.\n";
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

    void (*fma_mv)(f32*, f32*, f32*, f32*, u64, u64);
    void (*fma_mv_baseline)(f32*, f32*, f32*, f32*, u64, u64, u64);
    u64 tile_height = 8;
    
    // Default assignments
    fma_mv = s_fma_mv_n_th64; 
    fma_mv_baseline = s_fma_mv_n_baseline;
    tile_height = 8;

    switch (fma_mv_id) {
        case 0:
            fma_mv = s_fma_mv_t_th8_r64;
            fma_mv_baseline = s_fma_mv_t_baseline;
            break;
        case 1:
            fma_mv = s_fma_mv_n_th64;
            fma_mv_baseline = s_fma_mv_n_baseline;
            tile_height = 64;
            break;
        case 2:
            fma_mv = s_fma_mv_n_th8;
            fma_mv_baseline = s_fma_mv_n_baseline;
            break;
        case 3:
            fma_mv = s_fma_mv_t_th8;
            fma_mv_baseline = s_fma_mv_t_baseline;
            break;
        case 4:
            fma_mv = s_fma_mv_n_th8_r32;
            fma_mv_baseline = s_fma_mv_n_baseline;
            break;
        case 5:
            fma_mv = s_fma_mv_n_th8_r24;
            fma_mv_baseline = s_fma_mv_n_baseline;
            break;
        case 6:
            fma_mv = s_fma_mv_n_th8_r16;
            fma_mv_baseline = s_fma_mv_n_baseline;
            break;
        case 7:
            fma_mv = s_fma_mv_n_th16_r32;
            fma_mv_baseline = s_fma_mv_n_baseline;
            tile_height = 16;
            break;
        case 8:
            fma_mv = s_fma_mv_t_th16;
            fma_mv_baseline = s_fma_mv_t_baseline;
            tile_height = 16;
            break;
        case 9:
            fma_mv = s_fma_mv_n_th16_r32_c2;
            fma_mv_baseline = s_fma_mv_n_baseline;
            tile_height = 16;
            break;
        case 10:
            fma_mv = s_fma_mv_n_th16_c4;
            fma_mv_baseline = s_fma_mv_n_baseline;
            tile_height = 16;
            break;
        default:
            std::cerr << "Unknown fma_mv ID: " << fma_mv_id << "\n";
            exit(1);
            break;
    }
    std::cout << "Running benchmark on " << fma_mv_names[fma_mv_id] << "\n";
    std::cout << "rows = " << rows << ", cols = " << cols << ", nreps = " << nreps << "\n";

    // Allocate max possible needed. 
    // y max size: rows (for n) or cols (for t).
    u64 max_dim = (rows > cols) ? rows : cols;
    u64 nfloats = 8*max_dim + rows*cols;
    
    mempool pool;
    mempool_init(&pool, (nfloats << 2), 1);
    f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, max_dim*4);
    f32* y = (f32*) mempool_alloc_64B_aligned(&pool, max_dim*4);
    f32* A = (f32*) mempool_alloc_64B_aligned(&pool, rows*cols*4);
    f32* x = (f32*) mempool_alloc_64B_aligned(&pool, max_dim*4);
    for (u32 i=0; i<nfloats; i++) ((f32*)pool.data)[i] = (f32) i / nfloats; // Init all memory in pool roughly

    if (check_correctenss) {
        f32* y_cmp = (f32*) mempool_alloc_64B_aligned(&pool, max_dim*4);
        f32* dst_cmp = (f32*) mempool_alloc_64B_aligned(&pool, max_dim*4);
        // Init y and y_cmp
        for (u32 i=0; i<max_dim; i++) {
             dst[i] = 0.0f;
             y[i] = 1.0f; 
             y_cmp[i] = 1.0f;
             dst_cmp[i] = 0.0f;
        }

        std::cout << "Checking correctness ... ";
        fma_mv(dst, y, A, x, rows, cols);
        fma_mv_baseline(dst_cmp, y_cmp, A, x, rows, cols, tile_height);

        // Result dimension depends on routine. 
        // n routines -> rows. t routines -> cols.
        u64 res_dim = (fma_mv_id == 0 || fma_mv_id == 3 || fma_mv_id == 8) ? cols : rows;
        i32 mismatch_idx;
        if ((mismatch_idx = equal_within_tol(dst_cmp, dst, res_dim)) >= 0) {
            std::cerr << "\nCorrectness check failed for " << fma_mv_names[fma_mv_id] << "\n";
            // Debug info
            std::cerr << "First mismatch at:\n";
            std::cerr << "Index " << mismatch_idx << " got " << dst[mismatch_idx] << " expected " << dst_cmp[mismatch_idx] << "\n";
            exit(1);
        }
        std::cout << "OK!\n";
    }
    else std::cout << "Skipping correctness check.\n";

    auto start = chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; r++) fma_mv(y, y, A, x, rows, cols);
    auto end = chrono::high_resolution_clock::now();

    f64 avg_time_ns = chrono::duration<f64, std::nano>(end - start).count() / nreps;
    u64 nfmas = rows*cols;
    std::cout << "Average time: " << avg_time_ns / 1e3 << " us\n";
    std::cout << "Estimated Gfma/s of " << fma_mv_names[fma_mv_id] <<": " << nfmas / avg_time_ns << "\n";

}