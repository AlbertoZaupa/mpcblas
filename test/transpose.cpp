#include <chrono>
#include <iostream>
#include <cstring>
#include <cmath>
#include <linalg.h>
#include <vector>
#include <mempool.h>
#include <test_utils.hpp>
#include <parser.hpp>

using namespace std;

const char* kernel_names[] = {
    "s_transpose_th16",
    "d_transpose_th8",
};
void* kernels[] = {
    (void*) s_transpose_th16,
    (void*) d_transpose_th8,
};
void* memcpy_kernels[] = {
    (void*) s_memcpy,
    (void*) d_memcpy,
};
const u32 n_kernels = sizeof(kernel_names) / sizeof(kernel_names[0]);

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
         << "  --n <uint>      number of rows\n"
         << "  --m <uint>      number of columns\n"
         << "  --nreps <uint>  (log2 of) number of repetitions for timing\n"
         << "  --check <0/1>   Enable correctness check (default: 1)\n"
         << "  --help          Show this message\n";
}
const std::string valid_opts[] = {
    "--id", "--n", "--m", "--nreps", "--check", "--help",
};
const u32 n_valid_opts = sizeof(valid_opts) / sizeof(valid_opts[0]);

template <typename real_t>
void run_benchmark_and_test(u64 n, u64 m, u32 nreps, u32 TH, bool check, 
                            void* kernel_ptr, void* memcpy_ptr) 
{
    using kernel_t = void (*)(real_t*, real_t*, u64, u64);
    using memcpy_t = void (*)(real_t*, real_t*, u64);
    kernel_t kernel = (kernel_t) kernel_ptr;
    memcpy_t _memcpy = (memcpy_t) memcpy_ptr;

    u32 in_numel = get_mat_numel(n, m, TH);
    u32 out_numel = get_mat_numel(m, n, TH);
    u32 nbytes = sizeof(real_t) * (in_numel + 2*out_numel);
    mempool pool;
    mempool_init(&pool, nbytes + 3*64, 1);

    real_t* src = (real_t*) mempool_alloc_64B_aligned(&pool, sizeof(real_t)*in_numel);
    real_t* dst = (real_t*) mempool_alloc_64B_aligned(&pool, sizeof(real_t)*out_numel);
    real_t* dst_ref = (real_t*) mempool_alloc_64B_aligned(&pool, sizeof(real_t)*out_numel);
    for (u32 i=0; i<in_numel; ++i) src[i] = myrandom(in_numel, 1e2);

    if (check) {
        kernel(dst, src, n, m);
        transpose_ref<real_t>(dst_ref, src, n, m, TH);
        check_equal_within_tol(dst, dst_ref, m, n, TH, "transpose");
    }

    auto start = std::chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; ++r) kernel(dst, src, n, m);
    auto end = std::chrono::high_resolution_clock::now();
    f64 trns_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;
    std::cout << "Transpose average BW: " << 2 * ((f64)sizeof(real_t)*n*m) / trns_us / 1e3 << " GB/s\n";

    start = std::chrono::high_resolution_clock::now();
    for (u32 r=0; r<nreps; ++r) _memcpy(dst, src, n*m);
    end = std::chrono::high_resolution_clock::now();
    f64 memcpy_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;
    std::cout << "Transpose BW / Memcpy BW: " << memcpy_us / trns_us << "\n";

    mempool_free(&pool);
    std::cout << "\n";
}

int main(int argc, char** argv) {
    enable_ftz_daz();
    vector<u64> nvec = {64};
    vector<u64> mvec = {96};
    vector<u64> reps = {1 << 24};
    bool check = true;
    u32 id = 0;

    test_parser::ParsedArgs args = test_parser::parse_and_validate(
        argc, argv, printUsage, valid_opts, n_valid_opts,
        {{"--n"}, {"--m"}, {"--nreps"}}
    );
    id = args.u64_value("--id", id);
    check = args.bool_value("--check", check);
    nvec = args.u64_list("--n", nvec);
    mvec = args.u64_list("--m", mvec);
    reps = args.u64_list("--nreps", reps, test_parser::ValueMode::log2);
    check_valid_id(n_kernels, id, "transpose");

    bool is_f64 = is_f64_id(id);
    u32 TH = TH_id(id);
    void (*runner)(u64, u64, u32, u32, bool, void*, void*) = is_f64 ? 
            run_benchmark_and_test<f64> :
            run_benchmark_and_test<f32>;
    void* kernel = kernels[id];
    void* _memcpy = memcpy_kernels[id];

    std::cout << "Running benchmark on " << kernel_names[id] << "\n";
    for (u32 run=0; run<nvec.size(); ++run) {
        u64 n = nvec[run];
        u64 m = mvec[run];
        u64 nreps = reps[run];
        std::cout << "n = " << n << ", m = " << m << ", nreps = " << nreps << "\n";
        runner(n, m, nreps, TH, check, kernel, _memcpy);
    }

    return 0;
}
