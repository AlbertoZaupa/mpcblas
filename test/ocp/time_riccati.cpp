#include <chrono>
#include <iostream>
#include <string>
#include <algorithm>
#include <ocp/riccati.h>
#include <misc.h>

using namespace std;

void print_usage(const char* prog_name) {
    cout << "Usage: " << prog_name << " [options]\n"
         << "Options:\n"
         << "  --N <uint>      Horizon length (default: 30)\n"
         << "  --n <uint>      State dimension, multiple of 16 (default: 64)\n"
         << "  --m <uint>      Input dimension, multiple of 16 (default: 32)\n"
         << "  --nreps <uint>  (log2 of) number of repetitions (default: 4096 = 2^12)\n"
         << "  --id <uint>     Identifier of Riccati algorithm (default: 0)\n"
         << "  --ti <0|1>      Use time-invariant A,B kernels (default: 0)\n"
         << "  --help          Show this message\n";
}

int main(int argc, char** argv) {
    u64 N = 30;
    u64 n = 64;
    u64 m = 32;
    u64 nreps = 1ULL << 12;
    u64 id = 0;
    u64 ti = 0;
    void (*riccati_solver)(struct riccatiws*) = riccati_solve_inv;

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--N" && i + 1 < argc) {
            N = (u64) stoull(argv[++i]);
        } else if (arg == "--n" && i + 1 < argc) {
            n = (u64) stoull(argv[++i]);
        } else if (arg == "--m" && i + 1 < argc) {
            m = (u64) stoull(argv[++i]);
        } else if (arg == "--nreps" && i + 1 < argc) {
            nreps = 1 << ((u64) stoull(argv[++i]));
        } else if (arg == "--id" && i + 1 < argc) {
            id = (u64) stoull(argv[++i]);
        } else if (arg == "--ti" && i + 1 < argc) {
            ti = (u64) stoull(argv[++i]);
        } else {
            cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (id > 3) {
        printf("Unknown identifier for riccati solver: %d.\n", (int) id);
        return 1;
    }
    if (ti > 1) {
        printf("Invalid --ti value %d. Expected 0 or 1.\n", (int) ti);
        return 1;
    }

    if (id == 0) riccati_solver = ti ? riccati_solve_inv_time_invariant : riccati_solve_inv;
    else if (id == 1) riccati_solver = ti ? riccati_solve_hybrid_time_invariant : riccati_solve_hybrid;
    else if (id == 2) riccati_solver = ti ? riccati_solve_chol_time_invariant : riccati_solve_chol;
    else if (id == 3) riccati_solver = ti ? riccati_solve_sqrt_time_invariant : riccati_solve_sqrt;

    if (N == 0 || n == 0 || m == 0 || nreps == 0) {
        cerr << "Error: N, n, m, nreps must all be positive.\n";
        return 1;
    }
    if ((n % 16) != 0 || (m % 16) != 0) {
        cerr << "Error: n and m must be multiples of 16 (TH=16).\n";
        return 1;
    }

    cout << "=== Riccati Timing Utility ===\n";
        cout << "N=" << N << ", n=" << n << ", m=" << m << ", nreps=" << nreps
            << ", id=" << id << ", ti=" << ti << "\n";

    u64 a_stage = n * n;
    u64 b_stage = n * m;
    u64 q_stage = n * n;
    u64 r_stage = m * m;
    u64 a_total = N * a_stage;
    u64 b_total = N * b_stage;
    u64 q_total = N * q_stage;
    u64 r_total = N * r_stage;

    u64 n_floats = a_total + b_total + q_total + r_total + a_stage + b_stage;

    mempool pool;
    mempool_init(&pool, n_floats * sizeof(f32), 1);

    f32* A = (f32*) mempool_alloc_64B_aligned(&pool, a_total * sizeof(f32));
    f32* B = (f32*) mempool_alloc_64B_aligned(&pool, b_total * sizeof(f32));
    f32* Q = (f32*) mempool_alloc_64B_aligned(&pool, q_total * sizeof(f32));
    f32* R = (f32*) mempool_alloc_64B_aligned(&pool, r_total * sizeof(f32));
    f32* A_rm = (f32*) mempool_alloc_64B_aligned(&pool, a_stage * sizeof(f32));
    f32* B_rm = (f32*) mempool_alloc_64B_aligned(&pool, b_stage * sizeof(f32));

    for (u64 i = 0; i < a_stage; ++i) A_rm[i] = 0.0f;
    for (u64 i = 0; i < b_stage; ++i) B_rm[i] = 0.0f;

    for (u64 i = 0; i < n; ++i) {
        A_rm[i * n + i] = 0.90f;
        if (i > 0) A_rm[i * n + (i - 1)] = 0.05f;
    }
    if (n > 1) A_rm[n - 1] = 0.02f;

    u64 d = min(n, m);
    for (u64 i = 0; i < d; ++i) B_rm[i * m + i] = 1.0f;

    row_major_to_tiled(A_rm, A, n, n, 16);
    row_major_to_tiled(B_rm, B, n, m, 16);

    materialize_identity_th16(Q, n);
    materialize_identity_th16(R, m);

    for (u64 k = 1; k < N; ++k) {
        fp32memcpy(A + k * a_stage, A, a_stage);
        fp32memcpy(B + k * b_stage, B, b_stage);
        fp32memcpy(Q + k * q_stage, Q, q_stage);
        fp32memcpy(R + k * r_stage, R, r_stage);
    }

    riccatiws ws;
    init_riccati_ws(&ws, A, B, Q, R, n, m, N);

    riccati_solver(&ws);

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r) riccati_solver(&ws);
    auto end = chrono::high_resolution_clock::now();

    f64 total_ns = chrono::duration<f64, micro>(end - start).count() * 1e3;
    f64 avg_ns = total_ns / (f64) nreps;

    cout << "Average time: " << avg_ns / 1e3 << " us\n";

    riccati_ws_dealloc(&ws);
    mempool_free(&pool);

    return 0;
}
