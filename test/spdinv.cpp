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
    "s_spdinv_th16",
    "d_spdinv_th8",
};
const u32 n_kernels = sizeof(kernel_names) / sizeof(kernel_names[0]);
void* kernels[] = {
    (void*) s_spdinv_th16,
    (void*) d_spdinv_th8,
};

bool is_f64_id(u32 id) {
    return id == 1;
}

u32 TH_id(u32 id) {
    return id == 0 ? 16 : 8;
}

void printUsage(const char* progName) {
    cout << "Usage: " << progName << " [options]\n"
         << "Options:\n"
         << "  --id <uint>     kernel id\n"
         << "  --n <uint>      matrix dimension\n"
         << "  --nreps <uint>  (log2 of) repetitions for timing\n"
         << "  --check <0/1>   Enable correctness check (default: 1)\n"
         << "  --help          Show this message\n";
}
const std::string valid_opts[] = {
    "--id", "--n", "--nreps", "--check", "--help",
};
const u32 n_valid_opts = sizeof(valid_opts) / sizeof(valid_opts[0]);

template<typename real_t>
void run_benchmark_and_test(u64 n, u32 nreps, u32 TH, bool check, void* kernel_ptr) {
    using kernel_t = void (*)(real_t*, real_t*, u64);
    kernel_t kernel = (kernel_t) kernel_ptr;
    u32 P_numel = get_mat_numel(n, n, TH);
    u32 nbytes = sizeof(real_t)*4*P_numel;
    mempool pool;
    mempool_init(&pool, nbytes + 4*64, 1);

    real_t* P = (real_t*) mempool_alloc_64B_aligned(&pool, P_numel*sizeof(real_t));
    real_t* P_inv = (real_t*) mempool_alloc_64B_aligned(&pool, P_numel*sizeof(real_t));
    real_t* P_ref = (real_t*) mempool_alloc_64B_aligned(&pool, P_numel*sizeof(real_t));
    real_t* P_ref_inv = (real_t*) mempool_alloc_64B_aligned(&pool, P_numel*sizeof(real_t));
    build_spd_mat<real_t>(P, n, TH);
    memcpy((void*)P_ref, (void*)P, P_numel*sizeof(real_t));

    if (check) {
        kernel(P_inv, P, n);
        spdinv_ref<real_t>(P_ref_inv, P_ref, n, TH);
        check_equal_within_tol<real_t>(P_inv, P_ref_inv, n, n, TH, "spdinv");
    }

    auto start = std::chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; ++r) kernel(P_inv, P, n);
    auto end = std::chrono::high_resolution_clock::now();
    f64 spdinv_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;

    std::cout << "Spdinv average time: " << spdinv_us << " us\n";
    mempool_free(&pool);
    std::cout << "\n";
}

int main(int argc, char** argv) {
    enable_ftz_daz();

    vector<u64> nvec = {32};
    vector<u64> reps = {1 << 21};
    bool check = true;
    u32 id = 0;

    test_parser::ParsedArgs args = test_parser::parse_and_validate(
        argc, argv, printUsage, valid_opts, n_valid_opts,
        {{"--n"}, {"--nreps"}}
    );

    id = args.u64_value("--id", id);
    check = args.bool_value("--check", check);
    nvec = args.u64_list("--n", nvec);
    reps = args.u64_list("--nreps", reps, test_parser::ValueMode::log2);
    check_valid_id(n_kernels, id, "spdinv");
    u32 TH = TH_id(id);
    bool is_f64 = is_f64_id(id);
    void* kernel = kernels[id];
    void (*runner)(u64, u32, u32, bool, void*) = is_f64 ?
        run_benchmark_and_test<f64> :
        run_benchmark_and_test<f32>;
    
    std::cout << "Running benchmark on " << kernel_names[id] << "\n";
    for (u32 run=0; run<nvec.size(); ++run) {
        u64 n = nvec[run];
        u32 nreps = reps[run];
        std::cout << "n = " << n << ", nreps = " << nreps << "\n";
        runner(n, nreps, TH, check, kernel); 
    }

    return 0;
}
