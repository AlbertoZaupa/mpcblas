#include <chrono>
#include <vector>
#include <iostream>
#include <cmath>
#include <cstring>
#include <linalg.h>
#include <utils.h>
#include <parser.hpp>
#include <test_utils.hpp>

using namespace std;

const char* cholesky_names[] = {
    "s_cholesky_th16",
    "s_cholesky_th8",
    "d_cholesky_th8"
};
const u32 NUM_KERNELS = sizeof(cholesky_names) / sizeof(cholesky_names[0]);

u32 TH_id(u32 chol_id) {
    return chol_id == 0 ? 16 : 8;
}

bool is_f64_id(u32 chol_id) {
    return chol_id == 2;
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
        std::cout << "  " << i << ": " << cholesky_names[i] << "\n";
    }
}

const std::string valid_options[] = {
    "--id", "--n", "--nreps", "--check",
    "--help"
};
const u32 n_valid_options = sizeof(valid_options) / sizeof(valid_options[0]);

static u64 tiled_storage_elems(u64 n, u64 th) {
    u64 padded_rows = ((n + th - 1) / th) * th;
    return padded_rows * n;
}

template<typename real_t>
static void build_spd_input(real_t* P, real_t* H, u64 n, u64 th) {
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j < n; ++j) {
            H[to_tiled_idx(th, n, i, j)] = (real_t)rand() / RAND_MAX;
        }
    }

    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j <= i; ++j) {
            real_t acc = (i == j) ? (real_t)1 : (real_t)0;
            for (u64 k = 0; k < n; ++k) {
                acc += H[to_tiled_idx(th, n, i, k)] * H[to_tiled_idx(th, n, j, k)];
            }
            P[to_tiled_idx(th, n, i, j)] = acc;
            P[to_tiled_idx(th, n, j, i)] = acc;
        }
    }
}

template<typename real_t>
static i32 first_cholesky_mismatch(real_t* ref, real_t* got, u64 n, u64 th, u64* row, u64* col) {
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j <= i; ++j) {
            u64 idx = to_tiled_idx(th, n, i, j);
            if (myabs<real_t>(ref[idx] - got[idx]) > TOL) {
                *row = i;
                *col = j;
                return (i32)idx;
            }
        }
    }
    return -1;
}

template<typename real_t>
void run_benchmark_and_test(u64 n, u32 nreps, u32 id, u32 TH, bool check_correctness, void* kernel_ptr,
                            void* baseline_ptr, void* mat_I_ptr, void* fma_mm_nt_ptr) {
    using kernel_t = void (*)(real_t*, real_t*, u64);
    using baseline_t = void (*)(real_t*, real_t*, u64, u64);
    kernel_t kernel = (kernel_t) kernel_ptr;
    baseline_t baseline = (baseline_t) baseline_ptr;
    (void)mat_I_ptr;
    (void)fma_mm_nt_ptr;

    mempool pool;
    u64 storage_elems = tiled_storage_elems(n, TH);
    mempool_init(&pool, (storage_elems * 5) * sizeof(real_t) + 5 * 64, 1);

    real_t* H = (real_t*)mempool_alloc_64B_aligned(&pool, storage_elems * sizeof(real_t));
    real_t* P = (real_t*)mempool_alloc_64B_aligned(&pool, storage_elems * sizeof(real_t));
    real_t* L = (real_t*)mempool_alloc_64B_aligned(&pool, storage_elems * sizeof(real_t));
    real_t* P_copy = (real_t*)mempool_alloc_64B_aligned(&pool, storage_elems * sizeof(real_t));
    real_t* L_ref = (real_t*)mempool_alloc_64B_aligned(&pool, storage_elems * sizeof(real_t));

    memset(H, 0, storage_elems * sizeof(real_t));
    memset(P, 0, storage_elems * sizeof(real_t));
    memset(L, 0, storage_elems * sizeof(real_t));
    memset(L_ref, 0, storage_elems * sizeof(real_t));
    build_spd_input(P, H, n, TH);
    memcpy(P_copy, P, storage_elems * sizeof(real_t));

    if (check_correctness) {
        kernel(L, P, n);
        baseline(L_ref, P_copy, n, TH);

        u64 row = 0, col = 0;
        i32 mismatch_idx;
        if ((mismatch_idx = first_cholesky_mismatch<real_t>(L_ref, L, n, TH, &row, &col)) >= 0) {
            std::cerr << "Correctness check failed!\n";
            std::cerr << "First mismatch at row = " << row << " col = " << col << "\n";
            std::cerr << "got " << L[mismatch_idx] << " expected " << L_ref[mismatch_idx] << "\n";
            exit(1);
        }
    }

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) kernel(L, P, n);
    auto end = chrono::high_resolution_clock::now();

    f64 total_ns = chrono::duration<f64, std::micro>(end - start).count() * 1e3;
    f64 avg_time_ns = total_ns / nreps;
    f64 ops = (f64)n * n * n / 3.0;

    std::cout << "Average time: " << avg_time_ns / 1e3 << " us,     ";
    std::cout << "Estimated GFLOPS / s: " << ops / avg_time_ns << "\n";
    
    mempool_free(&pool);
    std::cout << "\n";
}

int main(int argc, char** argv) {
    u32 id = 0;
    vector<u64> n_values = {32};
    vector<u64> nreps_values = {1 << 21};
    bool check_correctness = true;

    test_parser::ParsedArgs args = test_parser::parse(argc, argv);
    if (args.help_requested()) {
        printUsage(argv[0]);
        return 0;
    }
    for (const std::string& opt : args.option_order) {
        if (not_in(opt, valid_options, n_valid_options)) {
            return test_parser::usage_error(
                test_parser::ParseError("Unknown argument: " + opt),
                argv[0],
                printUsage
            );
        }
    }

    test_parser::validate_equal_list_lengths(args, {{"--n"}, {"--nreps"}});
    id = args.u64_value("--id", id);
    check_correctness = args.bool_value("--check", check_correctness);
    n_values = args.u64_list("--n", n_values);
    nreps_values = args.u64_list("--nreps", nreps_values, test_parser::ValueMode::log2);

    if (id >= NUM_KERNELS) {
        std::cerr << "Unknown kernel id " << id << "\n";
        return 1;
    }
    u32 TH = TH_id(id);
    bool is_f64 = is_f64_id(id);
    void* kernel = nullptr;
    void* baseline = nullptr;
    void* mat_I = nullptr;
    void* fma_mm_nt = nullptr;
    switch (id) {
        case 0:
            kernel = (void*) s_cholesky_th16;
            baseline = (void*) s_cholesky_reference;
            mat_I = (void*) s_materialize_identity_th16;
            fma_mm_nt = (void*) s_fma_mm_nt_16x4_th16;
            break;
        case 1:
            kernel = (void*) s_cholesky_th8;
            baseline = (void*) s_cholesky_reference;
            mat_I = (void*) s_materialize_identity_th8;
            fma_mm_nt = (void*) s_fma_mm_nt_8x8_th8;
            break;
        case 2:
            kernel = (void*) d_cholesky_th8;
            baseline = (void*) d_cholesky_reference;
            mat_I = (void*) d_materialize_identity_th8;
            fma_mm_nt = (void*) d_fma_mm_nt_8x4_th8;
            break;
    }
    void (*runner)(u64, u32, u32, u32, bool, void*, void*, void*, void*) = is_f64 ?
        run_benchmark_and_test<f64> : run_benchmark_and_test<f32>;

    std::cout << "Running benchmark on " << cholesky_names[id] << "\n";
    for (u32 run = 0; run < n_values.size(); ++run) {
        u32 n = n_values[run];
        u32 nreps = nreps_values[run];
        
        std::cout << "n = " << n << ", nreps = " << nreps << "\n";
        runner(n, nreps, id, TH, check_correctness, kernel, baseline, mat_I, fma_mm_nt);
    }

    return 0;
}
