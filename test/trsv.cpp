#include <chrono>
#include <iostream>
#include <cstring>
#include <linalg.h>
#include <parser.hpp>
#include <test_utils.hpp>
#include <mempool.h>
#include <vector>

using namespace std;

const char* kernel_names[] = {
    "s_trsv_ln_th16",
    "s_trsv_lt_th16",
    "s_trsv_ln_th8",
    "s_trsv_lt_th8",
    "d_trsv_ln_th8",
    "d_trsv_lt_th8",
};
const u32 n_kernels = sizeof(kernel_names) / sizeof(kernel_names[0]);
void* kernels[] = {
    (void*) s_trsv_ln_th16,
    (void*) s_trsv_lt_th16,
    (void*) s_trsv_ln_th8,
    (void*) s_trsv_lt_th8,
    (void*) d_trsv_ln_th8,
    (void*) d_trsv_lt_th8,
};

bool is_t_id(u32 id) {
    return id == 1 || id == 3 || id == 5;
}

u32 TH_id(u32 id) {
    return id < 2 ? 16 : 8;
}

bool is_f64_id(u32 id) {
    return id > 3;
}

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "Options:\n"
              << "  --id <uint      kernel id\n"
              << "  --n <uint>      vector size\n"
              << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
              << "  --check <0/1>   Enable correctness check (0=off, 1=on)\n"
              << "  --help          Show this message\n";
}
const std::string valid_opts[] = {
    "--id", "--n", "--nreps", "--check", "--help"
};
const u32 n_valid_opts = sizeof(valid_opts) / sizeof(valid_opts[0]);

template <typename real_t>
void run_benchmark_and_test(u64 n, u32 nreps, u32 TH, bool is_t, bool check,
                            void* kernel_ptr)
{
    using kernel_t = void (*)(real_t*, real_t*, real_t*, u64);
    kernel_t kernel = (kernel_t) kernel_ptr;
    u32 L_elem = get_mat_numel(n, n, TH);
    u32 nbytes = (L_elem + 4*n)*sizeof(real_t);
    mempool pool;
    mempool_init(&pool, nbytes + 5*64, 1);
    real_t* L = (real_t*) mempool_alloc_64B_aligned(&pool, L_elem*sizeof(real_t));
    real_t* b = (real_t*) mempool_alloc_64B_aligned(&pool, n*sizeof(real_t));
    real_t* x = (real_t*) mempool_alloc_64B_aligned(&pool, n*sizeof(real_t));
    real_t* b_ref = (real_t*) mempool_alloc_64B_aligned(&pool, n*sizeof(real_t));
    real_t* x_ref = (real_t*) mempool_alloc_64B_aligned(&pool, n*sizeof(real_t));
    build_spd_mat<real_t>(L, n, TH);
    cholesky_ref<real_t>(L, L, n, TH);
    for (u32 i=0; i<n; ++i) b[i] = b_ref[i] = myrandom(n, 1e2);

    if (check) {
        kernel(b, x, L, n);
        if (is_t) trsv_lt_ref<real_t>(b_ref, x_ref, L, n, TH);
        else trsv_ln_ref<real_t>(b_ref, x_ref, L, n, TH);
        check_equal_within_tol<real_t>(x, x_ref, n, 1, TH, "trsv");
    }

    auto start = std::chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; ++r) kernel(b, x_ref, L, n);
    auto end = std::chrono::high_resolution_clock::now();
    f64 trsv_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;
    f64 gflops = ((f64) n)/2 * n / trsv_us / 1e3;
    std::cout << "Trsv average time: " << trsv_us << " us\n";
    std::cout << "Estimated GFLOPs/s: " << gflops << "\n";

    mempool_free(&pool);
    std::cout << "\n";
}

int main(int argc, char** argv) {
    enable_ftz_daz();
    vector<u64> nvec = {64};
    vector<u64> nrvec = {1 << 23};
    bool check = true;
    u32 id = 0;

    test_parser::ParsedArgs args = test_parser::parse_and_validate(
        argc, argv, printUsage, valid_opts, n_valid_opts,
        {{"--n"}, {"--nreps"}}
    );
    id = args.u64_value("--id", id);
    check = args.bool_value("--check", check);
    nvec = args.u64_list("--n", nvec);
    nrvec = args.u64_list("--nreps", nrvec, test_parser::ValueMode::log2);
    check_valid_id(n_kernels, id, "trsv");

    bool is_t = is_t_id(id);
    u32 TH = TH_id(id);
    bool is_f64 = is_f64_id(id);
    void* kernel = kernels[id];
    void (*runner)(u64, u32, u32, bool, bool, void*) = is_f64 ?
        run_benchmark_and_test<f64> :
        run_benchmark_and_test<f32>;
    
    std::cout << "Running benchmark on " << kernel_names[id] << "\n";
    for (u32 run=0; run<nvec.size(); ++run) {
        u64 n = nvec[run];
        u32 nreps = nrvec[run];
        std::cout << "n = " << n << ", nreps = " << nreps << "\n";
        runner(n, nreps, TH, is_t, check, kernel);
    }
    
    return 0;
}
