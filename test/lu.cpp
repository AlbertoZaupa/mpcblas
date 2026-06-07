#include <chrono>
#include <vector>
#include <iostream>
#include <cmath>
#include <cstring>
#include <linalg.h>
#include <mempool.h>
#include <parser.hpp>
#include <test_utils.hpp>

using namespace std;

const char* lu_names[] = {
    "d_lu_spd_th8",
};
void* kernels[] = {
    (void*) d_lu_spd_th8,
};
void* chol_kernels[] = {
    (void*) d_cholesky_th8,
};
const u32 NUM_KERNELS = sizeof(lu_names) / sizeof(lu_names[0]);

u32 TH_id(u32 lu_id) {
    return 8;
}

bool is_f64_id(u32 lu_id) {
    return true;
}

static void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint>     Set kernel ID (0-" << (NUM_KERNELS - 1) << ")\n"
              << "  --n <uint>      matrix size (nxn)\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --help          Show this message\n"
              << "\nKernel IDs:\n";
    for (u64 i = 0; i < NUM_KERNELS; ++i) {
        std::cout << "  " << i << ": " << lu_names[i] << "\n";
    }
}

const std::string valid_options[] = {
    "--id", "--n", "--nreps", "--check",
    "--help"
};
const u32 n_valid_options = sizeof(valid_options) / sizeof(valid_options[0]);

template<typename real_t>
void run_benchmark_and_test(u64 n, u32 nreps, u32 id, u32 TH, bool check_correctness, 
                            void* kernel_ptr, void* chol_ptr) {
    using lu_t = void (*)(real_t*, real_t*, real_t*, u64);
    using cholesky_t = void (*)(real_t*, real_t*, u64);
    lu_t kernel = (lu_t) kernel_ptr;
    cholesky_t chol = (cholesky_t) chol_ptr;

    mempool pool;
    u32 storage_elems = get_mat_numel(n, n, TH);
    mempool_init(&pool, (storage_elems * 6) * sizeof(real_t) + 6 * 64, 1);

    real_t* H = (real_t*)mempool_alloc_64B_aligned(&pool, storage_elems * sizeof(real_t));
    real_t* L = (real_t*)mempool_alloc_64B_aligned(&pool, storage_elems * sizeof(real_t));
    real_t* U = (real_t*)mempool_alloc_64B_aligned(&pool, storage_elems * sizeof(real_t));
    real_t* H_ref = (real_t*)mempool_alloc_64B_aligned(&pool, storage_elems * sizeof(real_t));
    real_t* L_ref = (real_t*)mempool_alloc_64B_aligned(&pool, storage_elems * sizeof(real_t));
    real_t* U_ref = (real_t*)mempool_alloc_64B_aligned(&pool, storage_elems * sizeof(real_t));

    build_symm_pd(H, n, TH);
    memcpy(H_ref, H, storage_elems*sizeof(real_t));
    memset(L, 0, storage_elems * sizeof(real_t));
    memset(U, 0, storage_elems * sizeof(real_t));
    memset(L_ref, 0, storage_elems * sizeof(real_t));
    memset(U_ref, 0, storage_elems * sizeof(real_t));

    if (check_correctness) {
        kernel(L, U, H, n);
        lu_spd_ref<real_t>(L_ref, U_ref, H_ref, n, TH);
        mask_out_upper_triangular_part<real_t>(L, n, TH);
        mask_out_upper_triangular_part<real_t>(U, n, TH);
        mask_out_upper_triangular_part<real_t>(L_ref, n, TH);
        mask_out_upper_triangular_part<real_t>(U_ref, n, TH);
        check_equal_within_tol(L, L_ref, n, n, TH, lu_names[id]);
        check_equal_within_tol(U, U_ref, n, n, TH, lu_names[id]);
    }
    build_spd_mat(H_ref, n, TH);

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) kernel(L, U, H, n);
    auto end = chrono::high_resolution_clock::now();

    f64 total_us = chrono::duration<f64, std::micro>(end - start).count();
    f64 avg_time_lu = total_us / nreps;

    start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) chol(L, H_ref, n);
    end = chrono::high_resolution_clock::now();
    total_us = chrono::duration<f64, std::micro>(end - start).count();
    f64 avg_time_chol = total_us / nreps;

    std::cout << "Average time lu: " << avg_time_lu << " us\n";
    std::cout << "Average time cholesky: " << avg_time_chol << " us\n";
    std::cout << "Advantage factor of cholesky over lu: " << avg_time_chol / avg_time_lu << ".\n";
    
    mempool_free(&pool);
    std::cout << "\n";
}

int main(int argc, char** argv) {
    enable_ftz_daz();
    u32 id = 0;
    vector<u64> n_values = {32};
    vector<u64> nreps_values = {1 << 21};
    bool check_correctness = true;

    test_parser::ParsedArgs args = test_parser::parse_and_validate(
        argc, argv, printUsage, valid_options, n_valid_options,
        {{"--n"}, {"--nreps"}}
    );
    
    id = args.u64_value("--id", id);
    check_correctness = args.bool_value("--check", check_correctness);
    n_values = args.u64_list("--n", n_values);
    nreps_values = args.u64_list("--nreps", nreps_values, test_parser::ValueMode::log2);
    check_valid_id(sizeof(lu_names) / sizeof(lu_names[0]), id, "lu");
    
    u32 TH = TH_id(id);
    bool is_f64 = is_f64_id(id);
    void* kernel = kernels[id];
    void* cholesky = chol_kernels[id];
    void (*runner)(u64, u32, u32, u32, bool, void*, void*) = is_f64 ?
        run_benchmark_and_test<f64> : run_benchmark_and_test<f32>;

    std::cout << "Running benchmark on " << lu_names[id] << "\n";
    for (u32 run = 0; run < n_values.size(); ++run) {
        u32 n = n_values[run];
        u32 nreps = nreps_values[run];
        
        std::cout << "n = " << n << ", nreps = " << nreps << "\n";
        runner(n, nreps, id, TH, check_correctness, kernel, cholesky);
    }

    return 0;
}
