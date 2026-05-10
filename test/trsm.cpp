#include <chrono>
#include <iostream>
#include <cstring>
#include <linalg.h>
#include <parser.hpp>
#include <test_utils.hpp>
#include <vector>
#include <mempool.h>

using namespace std;

const char* trsm_names[] = {
    "s_trsm_rlt_th16",
    "d_trsm_rlt_th8"
};
void* kernels[] = {
    (void*) s_trsm_rlt_th16,
    (void*) d_trsm_rlt_th8,
};
void* fma_mm_kernels[] = {
    (void*) s_fma_mm_nt_16x4_th16,
    (void*) d_fma_mm_nt_8x4_th8,
};
const u32 N_KERNELS = sizeof(trsm_names) / sizeof(trsm_names[0]);

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint>     Set kernel ID\n"
              << "  --n <uint>      number of rows of X, B\n"
              << "  --m <uint>      number of columns of X, B (= size of L)\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --help          Show this message\n";
}
const std::string valid_options[] = {
    "--id", "--n", "--m", "--nreps", "--check", "--help"
};
u32 n_valid_options = sizeof(valid_options) / sizeof(valid_options[0]);

u32 TH_id(u32 id) {
    return id == 0 ? 16 : 8;
}

bool is_f64_id(u32 id) {
    return id == 1;
}

template<typename real_t>
void run_benchmark_and_test(u64 n, u64 m, u32 nreps, u32 TH, u32 id, bool check,
                            void* kernel_ptr, void* fma_mm_ptr)
{
    using kernel_t = void (*)(real_t*, real_t*, real_t*, u64, u64);
    using fma_mm_t = void (*)(real_t*, real_t*, real_t*, real_t*, u64, u64, u64);
    kernel_t kernel = (kernel_t) kernel_ptr;
    fma_mm_t fma_mm = (fma_mm_t) fma_mm_ptr;

    u32 B_numel = get_mat_numel(n, m, TH);
    u32 L_numel = get_mat_numel(m, m, TH);
    u32 nbytes = (5*B_numel + L_numel) * sizeof(real_t);
    
    mempool pool;
    mempool_init(&pool, nbytes + 6*64, 1);

    real_t* B = (real_t*) mempool_alloc_64B_aligned(&pool, B_numel*sizeof(real_t));
    real_t* B_ref = (real_t*) mempool_alloc_64B_aligned(&pool, B_numel*sizeof(real_t));
    real_t* X = (real_t*) mempool_alloc_64B_aligned(&pool, B_numel*sizeof(real_t));
    real_t* X_ref = (real_t*) mempool_alloc_64B_aligned(&pool, B_numel*sizeof(real_t));
    real_t* zeros = (real_t*) mempool_alloc_64B_aligned(&pool, B_numel*sizeof(real_t));
    real_t* L = (real_t*) mempool_alloc_64B_aligned(&pool, L_numel*sizeof(real_t));
    memset((void*)zeros, 0, L_numel*sizeof(real_t));
    build_spd_mat<real_t>(L, m, TH);
    cholesky_ref<real_t>(L, L, m, TH);
    for (u32 i=0; i<B_numel; ++i) B_ref[i] = B[i] = ((real_t) rand()) / B_numel;

    if (check) {
        kernel(B, X, L, n, m);
        trsm_rlt_ref<real_t>(B_ref, X_ref, L, n, m, TH);
        i32 mismatch_row;
        i32 mismatch_col;
        equal_within_tol<real_t>(X, X_ref, n, m, TH, mismatch_row, mismatch_col);

        if (mismatch_row >= 0 && mismatch_col >= 0) {
            std::cerr << "\nCorrectness check failed for " << trsm_names[id] << "\n";
            std::cerr << "First mismatch at row = " << mismatch_row << ", col = " << mismatch_col << "\n";
            u32 mismatch_idx = to_tiled_idx(TH, m, mismatch_row, mismatch_col);
            std::cerr << "got " << X[mismatch_idx] << " expected " << X_ref[mismatch_idx] << "\n";
            exit(1);
        }
    }

    auto start = std::chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; ++r) kernel(B, X, L, n, m);
    auto end = std::chrono::high_resolution_clock::now();
    f64 trsm_avg_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;
    std::cout << "Average time trsm: " << trsm_avg_us << " us\n";

    start = std::chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; ++r) fma_mm(X, zeros, B, L, n, m, m);
    end = std::chrono::high_resolution_clock::now();
    f64 fma_mm_avg_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;
    std::cout << "Average time fma_mm: " << fma_mm_avg_us << " us\n";
    std::cout << "Trsm advantage factor over fma_mm: " << trsm_avg_us / fma_mm_avg_us << "\n";

    mempool_free(&pool);
    std::cout << "\n";
}

int main(int argc, char** argv) {
    vector<u64> n = {64};
    vector<u64> m = {64};
    vector<u64> nreps = {1 << 20};
    u32 id = 0;
    bool check = true;

    test_parser::ParsedArgs args = test_parser::parse_and_validate(
        argc, argv, printUsage, valid_options, n_valid_options,
        {{"--n"}, {"--m"}, {"--nreps"}}
    );
    id = args.u64_value("--id", id);
    check = args.bool_value("--check", check);
    n = args.u64_list("--n", n);
    m = args.u64_list("--m", m);
    nreps = args.u64_list("--nreps", nreps, test_parser::ValueMode::log2);
    check_valid_id(N_KERNELS, id, "trsm");

    void* kernel = kernels[id];
    void* fma_mm = fma_mm_kernels[id];
    u32 TH = TH_id(id);
    void (*runner)(u64, u64, u32, u32, u32, bool, void*, void*) = is_f64_id(id) ?
        run_benchmark_and_test<f64> :
        run_benchmark_and_test<f32>;
    std::cout << "Running benchmark on: " << trsm_names[id] << "\n";
    for (u32 run=0; run<n.size(); ++run) {
        u64 n_run = n[run];
        u64 m_run = m[run];
        u32 nreps_run = nreps[run];

        std::cout << "n = " << n_run << ", m = " << m_run << ", nreps = " << nreps_run << "\n";
        runner(n_run, m_run, nreps_run, TH, id, check, kernel, fma_mm);
    }

    return 0;
}
