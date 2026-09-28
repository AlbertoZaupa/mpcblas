#include <chrono>
#include <cstring>
#include <iostream>
#include <linalg.h>
#include <mempool.h>
#include <vector>
#include <parser.hpp>
#include <test_utils.hpp>

using namespace std;

const char* mv_names[] = {
    "s_fma_mv_n_th16_c4",
    "s_fma_mv_t_th16",
    "d_fma_mv_n_th8_c4",
    "d_fma_mv_t_th8",
    "s_fms_mv_n_th16_c4",
    "s_fms_mv_t_th16",
    "d_fms_mv_n_th8_c4",
    "d_fms_mv_t_th8",
};

void* kernels[] = {
    (void*) s_fma_mv_n_th16_c4,
    (void*) s_fma_mv_t_th16,
    (void*) d_fma_mv_n_th8_c4,
    (void*) d_fma_mv_t_th8,
    (void*) s_fms_mv_n_th16_c4,
    (void*) s_fms_mv_t_th16,
    (void*) d_fms_mv_n_th8_c4,
    (void*) d_fms_mv_t_th8,
};

static bool is_transpose_id(u32 id) {
    return (id % 4 == 1 || id % 4 == 3);
}

static bool is_fp64_id(u32 id) {
    return id % 4 >= 2;
}

static u32 TH_id(u32 id) {
    return (id % 4 <= 1) ? 16 : 8;
}

static bool is_fms_id(u32 id) {
    return id >= 4;
}

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint>     Set fma_mv/fms_mv ID\n"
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
void run_benchmark_and_test(u32 n, u32 m, u32 nreps, bool transpose, u32 mv_id, u32 TH,
                            bool check_correctness, void* kernel) {
    using kernel_t = void (*)(real_t*, real_t*, real_t*, real_t*, u64, u64);
    u32 max_dim = n > m ? n : m;
    u32 A_elems = get_mat_numel(n, m, TH);
    u64 nelems = A_elems + 5ULL * max_dim;
    mempool pool;
    mempool_init(&pool, nelems * sizeof(real_t) + 6*64, 1);

    real_t* dst = (real_t*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(real_t));
    real_t* y = (real_t*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(real_t));
    real_t* x = (real_t*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(real_t));
    real_t* A = (real_t*) mempool_alloc_64B_aligned(&pool, A_elems * sizeof(real_t));
    real_t* y_cmp = (real_t*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(real_t));
    real_t* dst_cmp = (real_t*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(real_t));

    for (u64 i = 0; i < A_elems; i++) A[i] = myrandom<real_t>(A_elems, 1e1);
    for (u64 i = 0; i < max_dim; i++) {
        y[i] = 1.0;
        x[i] = myrandom<real_t>(A_elems, 1e1); 
        dst[i] = 0.0;
    }

    if (check_correctness) {
        memcpy(y_cmp, y, max_dim * sizeof(real_t));
        memset(dst_cmp, 0, max_dim * sizeof(real_t));

        ((kernel_t) kernel)(dst, y, A, x, n, m);
        if (is_fms_id(mv_id)) {
            if (transpose)
                fms_mv_t_ref<real_t>(dst_cmp, y_cmp, A, x, n, m, TH);
            else fms_mv_n_ref<real_t>(dst_cmp, y_cmp, A, x, n, m, TH);
        } else {
            if (transpose)
                fma_mv_t_ref<real_t>(dst_cmp, y_cmp, A, x, n, m, TH);
            else fma_mv_n_ref<real_t>(dst_cmp, y_cmp, A, x, n, m, TH);
        }

        u64 res_dim = transpose ? m : n;
        check_equal_within_tol(dst, dst_cmp, res_dim, 1, TH, mv_names[mv_id]);
    }

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; r++) ((kernel_t) kernel)(y, y, A, x, n, m);
    auto end = chrono::high_resolution_clock::now();

    f64 avg_time_ns = chrono::duration<f64, std::nano>(end - start).count() / nreps;
    u64 nfmas = n * m;
    std::cout << "Average time: " << avg_time_ns / 1e3 << " us,     ";
    std::cout << "Estimated Gfma/s: " << nfmas / avg_time_ns << "\n";

    mempool_free(&pool);
    std::cout << "\n";
}

int main(int argc, char** argv) {
    enable_ftz_daz();
    u32 mv_id = 0;
    bool check_correctness = true;
    vector<u64> n_values = {64};
    vector<u64> m_values = {64};
    vector<u64> nreps_values = {1ULL << 24};

    test_parser::ParsedArgs args = test_parser::parse_and_validate(
        argc, argv, printUsage, valid_options, n_valid_options,
        {{"--n"}, {"--m"}, {"--nreps"}}
    );
    
    mv_id = (u32) args.u64_value("--id", mv_id);
    check_correctness = args.bool_value("--check", check_correctness);
    nreps_values = args.u64_list("--nreps", nreps_values, test_parser::ValueMode::log2);

    n_values = args.u64_list("--n", n_values, test_parser::ValueMode::direct);
    m_values = args.u64_list("--m", m_values, test_parser::ValueMode::direct);

    check_valid_id(sizeof(mv_names) / sizeof(mv_names[0]), mv_id, "fma_mv/fms_mv");

    bool transpose = is_transpose_id(mv_id);
    u32 TH = TH_id(mv_id);
    bool fp64 = is_fp64_id(mv_id);
    void (*runner)(u32, u32, u32, bool, u32, u32, bool, void*) = fp64 ?
        run_benchmark_and_test<f64> : run_benchmark_and_test<f32>;
    void* kernel = kernels[mv_id];
    
    std::cout << "\nRunning benchmark on " << mv_names[mv_id] << "\n";
    for (u64 run = 0; run < n_values.size(); ++run) {
        u64 n = n_values[run];
        u64 m = m_values[run];
        u64 nreps = nreps_values[run];

        std::cout << "n = " << n << ", m = " << m << ", nreps = " << nreps << "\n";
        runner(n, m, nreps, transpose, mv_id, TH, check_correctness, kernel);
    }
    
    return 0;
}
