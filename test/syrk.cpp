#include <chrono>
#include <iostream>
#include <cstring>
#include <linalg.h>
#include <vector>
#include <mempool.h>
#include <parser.hpp>
#include <test_utils.hpp>

using namespace std;

template <typename real_t>
real_t myrandom(u32 scale, real_t u) {
    real_t r = (real_t) rand() / scale;
    return r > u ? u : r;
}

const char* kernel_names[] = {
    "s_synrk_nt_16x4_th16",
    "s_syrk_nt_16x4_th16",
    "d_synrk_nt_8x4_th8",
    "d_syrk_nt_8x4_th8",
};
void* kernels[] = {
    (void*) s_synrk_nt_16x4_th16,
    (void*) s_syrk_nt_16x4_th16,
    (void*) d_synrk_nt_8x4_th8,
    (void*) d_syrk_nt_8x4_th8,
};
void* fma_mms[] = {
    (void*) s_fma_mm_nt_16x4_th16,
    (void*) s_fma_mm_nt_16x4_th16,
    (void*) d_fma_mm_nt_8x4_th8,
    (void*) d_fma_mm_nt_8x4_th8,
};
const u32 n_kernels = sizeof(kernel_names) / sizeof(kernel_names[0]); 

bool is_f64_id(u32 id) {
    return id >= 2;
}

bool is_synrk_id(u32 id) {
    return id == 0 || id == 2;
}

u32 TH_id(u32 id) {
    return id >= 2 ? 8 : 16;
}

static void printUsage(const char* progName) {
    cout << "Usage: " << progName << " [options]\n"
         << "Options:\n"
         << "  --id <uint>     kernel id\n"
         << "  --n <uint>      (log2 of) matrix dimension n\n"
         << "  --k <uint>      (log2 of) inner dimension k\n"
         << "  --nreps <uint>  (log2 of) repetitions for timing\n"
         << "  --check <0/1>   Enable correctness check (default: 1)\n"
         << "  --help          Show this message\n";
}

const std::string valid_opts[] = {
    "--id", "--n", "--k", "--nreps", "--check", "--help",
};
const u32 n_valid_opts = sizeof(valid_opts) / sizeof(valid_opts[0]);

template<typename real_t, bool synrk>
void run_benchmark_and_test(u64 n, u64 k, u32 nreps, u32 TH, u32 id, bool check, 
                            void* kernel_ptr, void* fma_mm_ptr)
{
    using kernel_t = void (*)(real_t*, real_t*, real_t*, u64, u64);
    using fma_mm_t = void (*)(real_t*, real_t*, real_t*, real_t*, u64, u64, u64);
    kernel_t kernel = (kernel_t) kernel_ptr;
    fma_mm_t fma_mm = (fma_mm_t) fma_mm_ptr;

    u32 B_numel = get_mat_numel(n, n, TH);
    u32 A_numel = get_mat_numel(n, k, TH);
    u32 n_bytes = (3*B_numel + A_numel)*sizeof(real_t);
    mempool pool;
    mempool_init(&pool, n_bytes + 4*64, 1);
    real_t* B = (real_t*) mempool_alloc(&pool, B_numel*sizeof(real_t));
    real_t* C = (real_t*) mempool_alloc(&pool, B_numel*sizeof(real_t));
    real_t* C_ref = (real_t*) mempool_alloc(&pool, B_numel*sizeof(real_t));
    real_t* A = (real_t*) mempool_alloc(&pool, A_numel*sizeof(real_t));
    for (u32 i=0; i<B_numel; ++i) B[i] = myrandom(B_numel, 5e1);
    for (u32 i=0; i<A_numel; ++i) A[i] = myrandom(A_numel, 5e1);
    memset((void*) C, 0, B_numel*sizeof(real_t));
    memset((void*) C_ref, 0, B_numel*sizeof(real_t));

    if (check) {
        kernel(C, B, A, n, k);
        if constexpr (synrk) synrk_nt_ref<real_t>(C_ref, B, A, n, k, TH);
        else syrk_nt_ref<real_t>(C_ref, B, A, n, k, TH);
        check_equal_within_tol<real_t>(C, C_ref, n, n, TH, kernel_names[id]);
    }

    auto start = std::chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; ++r) kernel(C, B, A, n, k);
    auto end = std::chrono::high_resolution_clock::now();
    f64 syrk_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;
    std::cout << "Average syrk time: " << syrk_us << " us\n";

    start = std::chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; ++r) fma_mm(C, B, A, A, n, k, n);
    end = std::chrono::high_resolution_clock::now();
    f64 fma_mm_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;
    std::cout << "Average fma_mm time: " << fma_mm_us << " us\n";
    std::cout << "Advantage factor of syrk: " << syrk_us / fma_mm_us << "\n";

    mempool_free(&pool);
    std::cout << "\n";
}

int main(int argc, char** argv) {
    vector<u64> n = {32};
    vector<u64> k = {32};
    vector<u64> nreps = {1 << 20};
    u32 id = 0;
    bool check = true;

    test_parser::ParsedArgs args = test_parser::parse_and_validate(
        argc, argv, printUsage, valid_opts, n_valid_opts,
        {{"--n"}, {"--k"}, {"--nreps"}}
    );
    id = args.u64_value("--id", id);
    check_valid_id(sizeof(kernel_names) / sizeof(kernel_names[0]), id, "syrk");
    n = args.u64_list("--n", n);
    k = args.u64_list("--k", k);
    nreps = args.u64_list("--nreps", nreps, test_parser::ValueMode::log2);
    check = args.bool_value("--check", check);

    u32 TH = TH_id(id);
    bool is_f64 = is_f64_id(id);
    bool is_synrk = is_synrk_id(id);
    void* kernel = kernels[id];
    void* fma_mm = fma_mms[id];
    void (*runner)(u64, u64, u32, u32, u32, bool, void*, void*);
    if (is_f64 && is_synrk)
        runner = run_benchmark_and_test<f64, true>;
    else if (is_f64)
        runner = run_benchmark_and_test<f64, false>;
    else if (is_synrk)
        runner = run_benchmark_and_test<f32, true>;
    else runner = run_benchmark_and_test<f32, false>;

    std::cout << "Running benchmark on " << kernel_names[id] << "\n";
    for (u32 run=0; run<n.size(); ++run) {
        u64 nrun = n[run];
        u64 krun = k[run];
        u32 nreps_run = nreps[run];

        std::cout << "n = " << nrun << ", k = " << krun << ", nreps = " << nreps_run <<"\n";
        runner(nrun, krun, nreps_run, TH, id, check, kernel, fma_mm);
    }

    return 0;
}
