#include <chrono>
#include <vector>
#include <iostream>
#include <linalg.h>
#include <cstring>
#include <utils.h>
#include <parser.hpp>
#include <test_utils.hpp>

using namespace std;

const char* fma_mm_names[] = {
    "s_fma_mm_nt_16x4_th16",
    "s_fma_mm_nt_8x8_th8",
    "d_fma_mm_nt_8x4_th8"
};

const u32 NUM_KERNELS = sizeof(fma_mm_names) / sizeof(fma_mm_names[0]);

u32 TH_id(u32 kernel_id) {
    return kernel_id == 0 ? 16 : 8;
}

bool is_f64_id(u32 kernel_id) {
    return kernel_id == 2;
}

static u64 tiled_numel(u64 rows, u64 cols, u64 TH) {
    return ((rows + TH - 1) / TH) * TH * cols;
}

template <typename real_t>
i32 equal_tiled_logical(real_t* expected, real_t* got, u64 n, u64 m, u64 TH) {
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j < m; ++j) {
            u64 idx = to_tiled_idx(TH, m, i, j);
            if (myabs<real_t>(expected[idx] - got[idx]) > TOL) return (i32) idx;
        }
    }
    return -1;
}

template <typename real_t>
void run_benchmark_and_test(u64 n, u64 m, u64 k, u32 TH, u32 nreps, u32 fma_mm_id,
                            bool check_correctness, void* kernel_ptr, void* baseline_ptr)
{
    using kernel_t = void (*)(real_t*, real_t*, real_t*, real_t*, u64, u64, u64);
    using baseline_t = void (*)(real_t*, real_t*, real_t*, real_t*, u64, u64, u64, u64);
    kernel_t kernel = (kernel_t) kernel_ptr;
    baseline_t baseline = (baseline_t) baseline_ptr;

    u64 C_elems = tiled_numel(n, m, TH);
    u64 A_elems = tiled_numel(n, k, TH);
    u64 B_elems = tiled_numel(m, k, TH);
    u64 nelems = 3*C_elems + A_elems + B_elems;
    u32 elem_size = sizeof(real_t);
    mempool pool;
    mempool_init(&pool, nelems * elem_size + 5 * 64, 1);

    real_t* dst = (real_t*) mempool_alloc_64B_aligned(&pool, C_elems * sizeof(real_t));
    real_t* C = (real_t*) mempool_alloc_64B_aligned(&pool, C_elems * sizeof(real_t));
    real_t* A = (real_t*) mempool_alloc_64B_aligned(&pool, A_elems * sizeof(real_t));
    real_t* B = (real_t*) mempool_alloc_64B_aligned(&pool, B_elems * sizeof(real_t));
    real_t* cmp = (real_t*) mempool_alloc_64B_aligned(&pool, C_elems * sizeof(real_t));
    for (u64 i=0; i<C_elems; ++i) C[i] = (real_t) rand() / (C_elems ? C_elems : 1);
    for (u64 i=0; i<A_elems; ++i) A[i] = (real_t) rand() / (A_elems ? A_elems : 1);
    for (u64 i=0; i<B_elems; ++i) B[i] = (real_t) rand() / (B_elems ? B_elems : 1);
    memset(dst, 0, C_elems*sizeof(real_t));
    memset(cmp, 0, C_elems*sizeof(real_t));

    if (check_correctness) {
        kernel(dst, C, A, B, n, m, k);
        baseline(cmp, C, A, B, n, m, k, TH);

        i32 mismatch_idx;
        if ((mismatch_idx = equal_tiled_logical<real_t>(cmp, dst, n, m, TH)) >= 0) {
            std::cerr << "\nCorrectness check failed for " << fma_mm_names[fma_mm_id] << "\n";
            std::cerr << "First mismatch at index " << mismatch_idx << "\n";
            std::cerr << "got " << dst[mismatch_idx] << " expected " << cmp[mismatch_idx] << "\n";
            exit(1);
        }

    }

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; r++) kernel(dst, C, A, B, n, m, k);
    auto end = chrono::high_resolution_clock::now();

    f64 avg_time_us = chrono::duration<f64, std::micro>(end - start).count() / nreps;
    u64 nfmas = 1ULL * n * m * k;
    std::cout << "Average time: " << avg_time_us << " us,   ";
    std::cout << "Estimated Gfma/s: " << (nfmas / 1e3) / avg_time_us << "\n";

    mempool_free(&pool);
    std::cout << "\n";
}

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint>     Set kernel ID (0-" << (NUM_KERNELS - 1) << ")\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --n <uint>      number of rows of C\n"
              << "  --m <uint>      number of columns of C\n"
              << "  --k <uint>      inner dimension\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --help          Show this message\n"
              << "\nKernel IDs:\n";
    for (int i = 0; i < NUM_KERNELS; i++) {
        std::cout << "  " << i << ": " << fma_mm_names[i] << "\n";
    }
}

const std::string valid_options[] = {
    "--id", "--n", "--m", "--k", 
    "--nreps", "--check", "--help"
};
const u32 n_valid_options = sizeof(valid_options) / sizeof(valid_options[0]);

i32 main(i32 argc, char** argv) {
    vector<u64> n_values = {32};
    vector<u64> m_values = {32};
    vector<u64> k_values = {32};
    vector<u64> nreps_values = {1 << 22};
    u32 fma_mm_id = 0;
    bool check_correctness = true;
    
    test_parser::ParsedArgs args = test_parser::parse(argc, argv);
    if (args.help_requested()) {
        printUsage(argv[0]);
        return 0;
    }
    for (const std::string& opt : args.option_order) {
        if (not_in(opt, valid_options, n_valid_options)) {
            return test_parser::usage_error(
                test_parser::ParseError("Unknown argument: " + opt),
                argv[0],
                printUsage
            );
        }
    }

    test_parser::validate_equal_list_lengths(args, {{"--n"}, {"--m"}, {"--k"}, {"--nreps"}});

    fma_mm_id = args.u64_value("--id", fma_mm_id);
    check_correctness = args.bool_value("--check", check_correctness);
    n_values = args.u64_list("--n", n_values);
    m_values = args.u64_list("--m", m_values);
    k_values = args.u64_list("--k", k_values);
    nreps_values = args.u64_list("--nreps", nreps_values, test_parser::ValueMode::log2);

    if (fma_mm_id >= NUM_KERNELS) {
        std::cerr << "Unknown id: " << fma_mm_id << "\n";
        exit(1);
    } 

    bool is_f64 = is_f64_id(fma_mm_id);
    u32 TH = TH_id(fma_mm_id);
    void* kernel = nullptr;
    void* baseline = nullptr;
    void (*runner)(u64, u64, u64, u32, u32, u32, bool, void*, void*) = is_f64 ? 
        run_benchmark_and_test<f64> : run_benchmark_and_test<f32>;
    switch (fma_mm_id) {
        case 0:
            kernel = (void*) s_fma_mm_nt_16x4_th16;
            baseline = (void*) s_fma_mm_nt_baseline;
            break;
        case 1:
            kernel = (void*) s_fma_mm_nt_8x8_th8;
            baseline = (void*) s_fma_mm_nt_baseline;
            break;
        case 2:
            kernel = (void*) d_fma_mm_nt_8x4_th8;
            baseline = (void*) d_fma_mm_nt_baseline;
            break;
    }

    std::cout << "Running benchmark on " << fma_mm_names[fma_mm_id] << "\n";
    for (u32 run = 0; run < n_values.size(); ++run) {
        u64 n = n_values[run];
        u64 m = m_values[run];
        u64 k = k_values[run];
        u64 nreps = nreps_values[run];

        std::cout << "n = " << n << ", m = " << m << ", k = " << k << ", nreps = " << nreps <<"\n";
        runner(n, m, k, TH, nreps, fma_mm_id, check_correctness, kernel, baseline);
    }

    return 0;
}
