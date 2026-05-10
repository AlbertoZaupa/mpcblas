#include <chrono>
#include <cstring>
#include <iostream>
#include <linalg.h>
#include <mempool.h>
#include <parser.hpp>
#include <test_utils.hpp>
#include <vector>

using namespace std;

const char* trmm_names[] = {
    "s_trmm_rl_16x4_th16",
    "d_trmm_rl_8x4_th8",
};
void* kernels[] = {
    (void*) s_trmm_rl_16x4_th16,
    (void*) d_trmm_rl_8x4_th8,
};
void* fma_mm_kernels[] = {
    (void*) s_fma_mm_nt_16x4_th16,
    (void*) d_fma_mm_nt_8x4_th8,
};
const u32 n_kernels = sizeof(trmm_names) / sizeof(trmm_names[0]);

static u32 TH_id(u32 kernel_id) {
    return kernel_id == 0 ? 16 : 8;
}

static bool is_f64_id(u32 kernel_id) {
    return kernel_id == 1;
}

static void printUsage(const char* progName) {
    cout << "Usage: " << progName << " [options]\n"
         << "Options:\n"
         << "  --id <uint>     kernel id\n"
         << "  --n <uint>      number of rows of A\n"
         << "  --k <uint>      number of rows of L\n"
         << "  --nreps <uint>  (log2 of) repetitions for timing\n"
         << "  --check <0/1>   Enable correctness check (default: 1)\n"
         << "  --help          Show this message\n";
}

const std::string valid_options[] = {
    "--id", "--n", "--k", "--nreps", "--check", "--help"
};

const u32 n_valid_options = sizeof(valid_options) / sizeof(valid_options[0]);

template<typename real_t>
void run_benchmark_and_test(u64 n, u64 k, u32 nreps, u32 TH, u32 id, bool check_correctness, 
                            void* kernel_ptr, void* fma_mm_ptr)
{
    using kernel_t = void (*)(real_t*, real_t*, real_t*, u64, u64);
    using fma_mm_t = void (*)(real_t*, real_t*, real_t*, real_t*, u64, u64, u64);
    kernel_t kernel = (kernel_t) kernel_ptr;
    fma_mm_t fma_mm = (fma_mm_t) fma_mm_ptr;

    u32 numel_A = get_mat_numel(n, k, TH);
    u32 numel_L = get_mat_numel(k, k, TH);
    mempool pool;

    u32 nbytes = (numel_A * 4 + numel_L) * sizeof(real_t);
    mempool_init(&pool, nbytes + 5*64, 1);
    real_t* A = (real_t*) mempool_alloc_64B_aligned(&pool, numel_A*sizeof(real_t));
    real_t* dst = (real_t*) mempool_alloc_64B_aligned(&pool, numel_A*sizeof(real_t));
    real_t* ref = (real_t*) mempool_alloc_64B_aligned(&pool, numel_A*sizeof(real_t));
    real_t* zeros = (real_t*) mempool_alloc_64B_aligned(&pool, numel_A*sizeof(real_t));
    real_t* L = (real_t*) mempool_alloc_64B_aligned(&pool, numel_L*sizeof(real_t));

    for (u64 i=0; i<numel_A; ++i) A[i] = (real_t) rand() / numel_A;
    build_spd_mat<real_t>(L, k, TH);
    cholesky_ref<real_t>(L, L, k, TH);
    memset((void*)zeros, 0, numel_A*sizeof(real_t));
    if (check_correctness) {
        kernel(dst, A, L, n, k);
        trmm_rl_ref<real_t>(ref, A, L, n, k, TH);

        i32 mismatch_row;
        i32 mismatch_col;
        equal_within_tol<real_t>(dst, ref, n, k, TH, mismatch_row, mismatch_col);
        if (mismatch_row >= 0 && mismatch_col >= 0) {
            std::cerr << "\nCorrectness check failed for " << trmm_names[id] << "\n";
            u32 mismatch_idx = to_tiled_idx(TH, k, mismatch_row, mismatch_col); 
            std::cerr << "Index " << mismatch_idx << " got " << dst[mismatch_idx]
                        << " expected " << ref[mismatch_idx] << "\n";
            exit(1);
        }
    }

    auto start = std::chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; ++r) kernel(dst, A, L, n, k);
    auto end = std::chrono::high_resolution_clock::now();
    f64 avg_time_us_trmm = std::chrono::duration<f64, std::micro>(end - start).count() / nreps; 
    std::cout << "Average time trmm: " << avg_time_us_trmm << " us\n";

    start = std::chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; ++r) fma_mm(dst, zeros, A, L, n, k, k);
    end = std::chrono::high_resolution_clock::now();
    f64 avg_time_us_fma_mm = std::chrono::duration<f64, std::micro>(end - start).count() / nreps; 

    std::cout << "Average time fma_mm: " << avg_time_us_fma_mm << " us\n";
    std::cout << "trmm runtime improvement factor: " << avg_time_us_trmm / avg_time_us_fma_mm << "\n";    

    mempool_free(&pool);
    std::cout << "\n";
}

int main(int argc, char** argv) {
    enable_ftz_daz();
    u64 trmm_id = 0;
    vector<u64> n_values = {32};
    vector<u64> k_values = {32};
    vector<u64> nreps_values = {1 << 20};
    bool check_correctness = true;

    test_parser::ParsedArgs args = test_parser::parse_and_validate(
        argc, argv, printUsage, valid_options, n_valid_options,
        {{"--n"}, {"--k"}, {"--nreps"}}
    );

    trmm_id = args.u64_value("--id", trmm_id);
    n_values = args.u64_list("--n", n_values);
    k_values = args.u64_list("--k", k_values);
    nreps_values = args.u64_list("--nreps", nreps_values, test_parser::ValueMode::log2);
    check_correctness = args.bool_value("--check", check_correctness);
    check_valid_id(sizeof(trmm_names) / sizeof(trmm_names[0]), trmm_id, "trmm");
    void* kernel = kernels[trmm_id];
    void* fma_mm = fma_mm_kernels[trmm_id];
    u32 TH = TH_id(trmm_id);
    void (*runner)(u64, u64, u32, u32, u32, bool, void*, void*) = is_f64_id(trmm_id) ?
        run_benchmark_and_test<f64> :
        run_benchmark_and_test<f32>;

    std::cout << "Running benchmark on " << trmm_names[trmm_id] << "\n";
    for (u32 run=0; run<n_values.size(); ++run) {
        u64 n = n_values[run];
        u64 k = k_values[run];
        u32 nreps = nreps_values[run];

        std::cout << "n = " << n << ", k = " << k << ", nreps = " << nreps <<"\n";
        runner(n, k, nreps, TH, trmm_id, check_correctness, kernel, fma_mm);
    }
    return 0;
}
