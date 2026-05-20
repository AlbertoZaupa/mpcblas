#include <chrono>
#include <iostream>
#include <cstring>
#include <linalg.h>
#include <mempool.h>
#include <vector>
#include <parser.hpp>
#include <test_utils.hpp>

using namespace std;

const char* kernel_names[] = {
    "s_spdinv_UUt_kernel_th16",
    "d_sdpinv_UUt_kernel_th8",
};
void* kernels[] = {
    (void*) s_spdinv_UUt_kernel_th16,
    (void*) d_spdinv_UUt_kernel_th8,
};
void* fma_mm_kernels[] = {
    (void*) s_fma_mm_nt_16x4_th16,
    (void*) d_fma_mm_nt_8x4_th8
};
const u32 n_kernels = sizeof(kernel_names) / sizeof(kernel_names[0]);

u32 TH_id(u32 id) {
    return id == 0 ? 16 : 8;
}

u32 is_f64_id(u32 id) {
    return id == 1;
}

void printUsage(const char* progName) {
    cout << "Usage: " << progName << " [options]\n"
         << "Options:\n"
         << "  --id <uint>     Kernel ID \n"
         << "  --n <uint>      matrix dimension\n"
         << "  --nreps <uint>  (log2 of) repetitions for timing\n"
         << "  --check <0/1>   Enable correctness check (default: 1)\n";
}
const std::string valid_options[] = {
    "--id", "--n", "--nreps", "--check",
};
u32 n_valid_options = sizeof(valid_options) / sizeof(valid_options[0]);

template<typename real_t>
void run_benchmark_and_test(u64 n, u32 nreps, u32 TH, u32 id, bool check,
                            void* kernel_ptr, void* fma_mm_ptr)
{
    using kernel_t = void (*)(real_t*, real_t*, u64);
    using fma_mm_t = void (*)(real_t*, real_t*, real_t*, real_t*, u64, u64, u64);
    kernel_t kernel = (kernel_t) kernel_ptr;
    fma_mm_t fma_mm = (fma_mm_t) fma_mm_ptr;

    u32 U_numel = get_mat_numel(n, n, TH);
    u32 nbytes = 4*U_numel*sizeof(real_t);
    mempool pool;
    mempool_init(&pool, nbytes + 4*64, 1);
    real_t* U = (real_t*) mempool_alloc_64B_aligned(&pool, U_numel*sizeof(real_t));
    real_t* dst = (real_t*) mempool_alloc_64B_aligned(&pool, U_numel*sizeof(real_t));
    real_t* ref = (real_t*) mempool_alloc_64B_aligned(&pool, U_numel*sizeof(real_t));
    real_t* zeros = (real_t*) mempool_alloc_64B_aligned(&pool, U_numel*sizeof(real_t));
    for (u32 i=0; i<n; ++i)
        for (u32 j=i; j<n; ++j) U[to_tiled_idx(TH, n, i, j)] =  myrandom<real_t>(U_numel, 5e1);
    memset((void*) zeros, 0, U_numel*sizeof(real_t));

    if (check) {
        kernel(dst, U, n);
        spdinv_UUt_ref<real_t>(ref, U, n, TH);
        check_equal_within_tol(dst, ref, n, n, TH, kernel_names[id]);
    }

    auto start = std::chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; ++r) kernel(dst, U, n);
    auto end = std::chrono::high_resolution_clock::now();
    f64 kernel_avg_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;
    std::cout << "Average time UUt: " << kernel_avg_us << " us\n";

    start = std::chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; ++r) fma_mm(dst, zeros, U, U, n, n, n);
    end = std::chrono::high_resolution_clock::now();
    f64 fma_mm_avg_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;
    std::cout << "Average time fma_mm: " << fma_mm_avg_us << " us\n";
    std::cout << "UUt advantage factor over fma_mm: " << kernel_avg_us / fma_mm_avg_us << "\n";

    mempool_free(&pool);
    std::cout << "\n";
}

int main(int argc, char** argv) {
    enable_ftz_daz();
    
    vector<u64> n = {32};
    vector<u64> nreps = {1 << 20};
    bool check= true;
    u32 id = 0;

    test_parser::ParsedArgs args = test_parser::parse_and_validate(
        argc, argv, printUsage, valid_options, n_valid_options,
        {{"--n"}, {"--nreps"}}
    );
    id = args.u64_value("--id", id);
    check = args.bool_value("--check", check);
    n = args.u64_list("--n", n);
    nreps = args.u64_list("--nreps", nreps, test_parser::ValueMode::log2);
    check_valid_id(n_kernels, id, "spdinv_UUt");

    void* kernel = kernels[id];
    void* fma_mm = fma_mm_kernels[id];
    u32 TH = TH_id(id);
    void (*runner)(u64, u32, u32, u32, bool, void*, void*) = is_f64_id(id) ?
        run_benchmark_and_test<f64> :
        run_benchmark_and_test<f32>;
    std::cout << "Running benchmark on " << kernel_names[id] << "\n";
    for (u32 run=0; run<n.size(); ++run) {
        u64 n_run = n[run];
        u32 nreps_run = nreps[run];
        std::cout << "n = " << n_run << ", nreps = " << nreps_run << "\n";
        runner(n_run, nreps_run, TH, id, check, kernel, fma_mm);
    }

    return 0;
}
