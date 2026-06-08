#include <chrono>
#include <cstring>
#include <iostream>
#include <linalg.h>
#include <mempool.h>
#include <parser.hpp>
#include <test_utils.hpp>
#include <vector>

using namespace std;

const char* kernel_names[] = {
    "s_right_diag_multiply_th16",
    "s_right_diag_multiply_th8",
    "d_right_diag_multiply_th8",
};

void* kernels[] = {
    (void*) s_right_diag_multiply_th16,
    (void*) s_right_diag_multiply_th8,
    (void*) d_right_diag_multiply_th8,
};

void* memcpy_kernels[] = {
    (void*) s_memcpy,
    (void*) s_memcpy,
    (void*) d_memcpy,
};

const u32 n_kernels = sizeof(kernel_names) / sizeof(kernel_names[0]);

static bool is_f64_id(u32 id) {
    return id == 2;
}

static u32 TH_id(u32 id) {
    return id == 0 ? 16 : 8;
}

static void printUsage(const char* progName) {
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
void run_benchmark_and_test(u64 n, u64 m, u64 nreps, u32 TH, u32 id, bool check,
                            void* kernel_ptr, void* memcpy_ptr)
{
    using kernel_t = void (*)(real_t*, real_t*, real_t*, u64, u64);
    using memcpy_t = void (*)(real_t*, real_t*, u64);
    kernel_t kernel = (kernel_t) kernel_ptr;
    memcpy_t _memcpy = (memcpy_t) memcpy_ptr;

    u64 numel = get_mat_numel(n, m, TH);
    u64 nbytes = sizeof(real_t) * (3 * numel + m);
    mempool pool;
    mempool_init(&pool, nbytes + 4*64, 1);

    real_t* A = (real_t*) mempool_alloc_64B_aligned(&pool, sizeof(real_t)*numel);
    real_t* dst = (real_t*) mempool_alloc_64B_aligned(&pool, sizeof(real_t)*numel);
    real_t* dst_ref = (real_t*) mempool_alloc_64B_aligned(&pool, sizeof(real_t)*numel);
    real_t* d = (real_t*) mempool_alloc_64B_aligned(&pool, sizeof(real_t)*m);

    for (u64 i=0; i<numel; ++i) A[i] = myrandom<real_t>(numel + 1, 1e2);
    for (u64 i=0; i<m; ++i) d[i] = myrandom<real_t>(m + 1, 1e2);
    memset(dst, 0, sizeof(real_t)*numel);
    memset(dst_ref, 0, sizeof(real_t)*numel);

    if (check) {
        kernel(dst, A, d, n, m);
        right_diag_ref<real_t>(dst_ref, A, d, n, m, TH);
        check_equal_within_tol(dst, dst_ref, n, m, TH, kernel_names[id]);
    }

    auto start = std::chrono::high_resolution_clock::now();
    for (u64 r=0; r<nreps; ++r) kernel(dst, A, d, n, m);
    auto end = std::chrono::high_resolution_clock::now();
    f64 right_diag_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;
    std::cout << "Right diag average storage BW: "
              << 2 * ((f64)sizeof(real_t)*n*m) / right_diag_us / 1e3
              << " GB/s\n";

    start = std::chrono::high_resolution_clock::now();
    for (u64 r=0; r<nreps; ++r) _memcpy(dst, A, numel);
    end = std::chrono::high_resolution_clock::now();
    f64 memcpy_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;
    std::cout << "Memcpy average storage BW: "
              << 2 * ((f64)sizeof(real_t)*n*m) / memcpy_us / 1e3
              << " GB/s\n";
    std::cout << "Right diag runtime / Memcpy runtime: " << right_diag_us / memcpy_us << "\n";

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
    check_valid_id(n_kernels, id, "right_diag");

    bool is_f64 = is_f64_id(id);
    u32 TH = TH_id(id);
    void (*runner)(u64, u64, u64, u32, u32, bool, void*, void*) = is_f64 ?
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
        runner(n, m, nreps, TH, id, check, kernel, _memcpy);
    }

    return 0;
}
