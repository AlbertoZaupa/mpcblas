#include <chrono>
#include <cstring>
#include <iostream>
#include <linalg.h>
#include <mempool.h>
#include <utils.h>
#include <vector>
#include <parser.hpp>
#include <test_utils.hpp>

using namespace std;

const char* fma_mv_names[] = {
    "s_fma_mv_n_th16_c4",
    "s_fma_mv_t_th16",
    "d_fma_mv_n_th8_c4",
    "d_fma_mv_t_th8",
};

static bool is_transpose_id(u32 id) {
    return (id == 1 || id == 3);
}

static bool is_fp64_id(u32 id) {
    return id >= 2;
}

static u32 TH_id(u32 id) {
    return (id <= 1) ? 16 : 8;
}

static u64 tiled_numel(u64 rows, u64 cols, u64 TH) {
    return ((rows + TH - 1) / TH) * TH * cols;
}

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint>     Set fma_mv ID\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --n <uint>      number of rows of A\n"
              << "  --m <uint>      number of column of A\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --help          Show this message\n";
}

const std::string valid_options[] = {
    "--id", "--check", "--n", "--m",
    "--nreps", "--help"
};
const u32 n_valid_options = sizeof(valid_options) / sizeof(valid_options[0]);


template<typename real_t>
void run_benchmark_and_test(u32 n, u32 m, u32 nreps, bool transpose, u32 fma_mv_id, u32 TH, 
                            bool check_correctness, void* kernel, void* baseline) {
    using kernel_t = void (*)(real_t*, real_t*, real_t*, real_t*, u64, u64);
    using baseline_t = void (*)(real_t*, real_t*, real_t*, real_t*, u64, u64, u64);

    u32 max_dim = n > m ? n : m;
    u64 A_elems = tiled_numel(n, m, TH);
    u64 nelems = A_elems + 5ULL * max_dim;
    mempool pool;
    mempool_init(&pool, nelems * sizeof(real_t) + 8*64, 1);

    real_t* dst = (real_t*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(real_t));
    real_t* y = (real_t*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(real_t));
    real_t* x = (real_t*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(real_t));
    real_t* A = (real_t*) mempool_alloc_64B_aligned(&pool, A_elems * sizeof(real_t));
    real_t* y_cmp = (real_t*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(real_t));
    real_t* dst_cmp = (real_t*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(real_t));

    for (u64 i = 0; i < A_elems; i++) A[i] = (real_t) i / (real_t) (A_elems + 1);
    for (u64 i = 0; i < max_dim; i++) {
        y[i] = 1.0;
        x[i] = (real_t) (i + 1) / (real_t) (max_dim + 1);
        dst[i] = 0.0;
    }

    if (check_correctness) {
        memcpy(y_cmp, y, max_dim * sizeof(real_t));
        memset(dst_cmp, 0, max_dim * sizeof(real_t));

        ((kernel_t) kernel)(dst, y, A, x, n, m);
        ((baseline_t) baseline)(dst_cmp, y_cmp, A, x, n, m, TH);

        u64 res_dim = transpose ? m : n;
        i32 mismatch_idx = equal_within_tol<real_t>(dst_cmp, dst, res_dim);
        if (mismatch_idx >= 0) {
            std::cerr << "\nCorrectness check failed for " << fma_mv_names[fma_mv_id] << "\n";
            std::cerr << "Index " << mismatch_idx << " got " << dst[mismatch_idx]
                        << " expected " << dst_cmp[mismatch_idx] << "\n";
            exit(1);
        }
    }

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; r++) ((kernel_t) kernel)(y, y, A, x, n, m);
    auto end = chrono::high_resolution_clock::now();

    f64 avg_time_ns = chrono::duration<f64, std::nano>(end - start).count() / nreps;
    u64 nfmas = n * m;
    std::cout << "Average time: " << avg_time_ns / 1e3 << " us,     ";
    std::cout << "Estimated Gfma/s of " << fma_mv_names[fma_mv_id] << ": " << nfmas / avg_time_ns << "\n";

    mempool_free(&pool);
    std::cout << "\n";
}

int main(int argc, char** argv) {
    u32 fma_mv_id = 0;
    bool check_correctness = true;
    vector<u64> n_values = {64};
    vector<u64> m_values = {64};
    vector<u64> nreps_values = {1ULL << 24};

    test_parser::ParsedArgs args = test_parser::parse(argc, argv);
    if (args.help_requested()) {
        printUsage(argv[0]);
        return 0;
    }
    for (const std::string& opt : args.option_order) {
        if (not_in(opt, valid_options, n_valid_options)) {
            return test_parser::usage_error(
                test_parser::ParseError("Unknown argument: " + opt),
                argv[0], printUsage
            );
        }
    }

    test_parser::validate_equal_list_lengths(args, {{"--n"}, {"--m"}, {"--nreps"}});

    fma_mv_id = (u32) args.u64_value("--id", fma_mv_id);
    check_correctness = args.bool_value("--check", check_correctness);
    nreps_values = args.u64_list("--nreps", nreps_values, test_parser::ValueMode::log2);

    n_values = args.u64_list("--n", n_values, test_parser::ValueMode::direct);
    m_values = args.u64_list("--m", m_values, test_parser::ValueMode::direct);

    const u32 max_id = (u32) (sizeof(fma_mv_names) / sizeof(fma_mv_names[0]));
    if (fma_mv_id >= max_id) {
        std::cerr << "Unknown fma_mv ID: " << fma_mv_id << "\n";
        return 1;
    }

    bool transpose = is_transpose_id(fma_mv_id);
    u32 TH = TH_id(fma_mv_id);
    bool fp64 = is_fp64_id(fma_mv_id);
    void (*runner)(u32, u32, u32, bool, u32, u32, bool, void*, void*) = fp64 ?
        run_benchmark_and_test<f64> : run_benchmark_and_test<f32>;
    void* kernel = nullptr;
    void* baseline = nullptr;
    switch (fma_mv_id) {
        case 0:
            kernel = (void*) s_fma_mv_n_th16_c4;
            baseline = (void*) s_fma_mv_n_baseline;
            break;
        case 1:
            kernel = (void*) s_fma_mv_t_th16;
            baseline = (void*) s_fma_mv_t_baseline;
            break;
        case 2:
            kernel = (void*) d_fma_mv_n_th8_c4;
            baseline = (void*) d_fma_mv_n_baseline;
            break;
        case 3:
            kernel = (void*) d_fma_mv_t_th8;
            baseline = (void*) d_fma_mv_t_baseline;
            break;
    }

    std::cout << "Running benchmark on " << fma_mv_names[fma_mv_id] << "\n";
    for (u64 run = 0; run < n_values.size(); ++run) {
        u64 n = n_values[run];
        u64 m = m_values[run];
        u64 nreps = nreps_values[run];

        std::cout << "n = " << n << ", m = " << m << ", nreps = " << nreps << "\n";
        runner(n, m, nreps, transpose, fma_mv_id, TH, check_correctness, kernel, baseline);
    }
    
    return 0;
}
