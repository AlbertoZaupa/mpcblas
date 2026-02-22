#include <chrono>
#include <iostream>
#include <string>
#include <algorithm>
#include <ocp/riccati.h>
#include <ocp/lqr.h>
#include <misc.h>

using namespace std;

void print_usage(const char* prog_name) {
    cout << "Usage: " << prog_name << " [options]\n"
         << "Options:\n"
         << "  --N <uint>      Horizon length (default: 30)\n"
         << "  --n <uint>      State dimension, multiple of 16 (default: 64)\n"
         << "  --m <uint>      Input dimension, multiple of 16 (default: 32)\n"
         << "  --nreps <uint>  (log2 of) number of repetitions (default: 4096 = 2^12)\n"
         << "  --id <uint>     Identifier of LQR algorithm (0=inv, 1=hybrid, default: 0)\n"
         << "  --ti <0|1>      Use time-invariant A,B kernels (default: 0)\n"
         << "  --help          Show this message\n";
}

int main(int argc, char** argv) {
    u64 N = 30;
    u64 n = 64;
    u64 m = 32;
    u64 nreps = 1ULL << 16;
    u64 id = 0;
    u64 ti = 0;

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
            nreps = 1ULL << ((u64) stoull(argv[++i]));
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

    if (N == 0 || n == 0 || m == 0 || nreps == 0) {
        cerr << "Error: N, n, m, nreps must all be positive.\n";
        return 1;
    }
    if ((n % 16) != 0 || (m % 16) != 0) {
        cerr << "Error: n and m must be multiples of 16 (TH=16).\n";
        return 1;
    }
    if (id > 2) {
        std::cout << "Unrecognized lqr id " << id << "\n";
        return 1;
    }
    if (ti > 1) {
        std::cout << "Invalid --ti value " << ti << ". Expected 0 or 1.\n";
        return 1;
    }

    void (*lqr_solver)(struct lqrws*);
    void (*riccati_solver)(struct riccatiws*);
    if (id == 0) {
        lqr_solver = ti ? lqrsolve_inv_time_invariant : lqrsolve_inv;
        riccati_solver = ti ? riccati_solve_inv_time_invariant : riccati_solve_inv;
    } else if (id == 1) {
        lqr_solver = ti ? lqrsolve_hybrid_time_invariant : lqrsolve_hybrid;
        riccati_solver = ti ? riccati_solve_hybrid_time_invariant : riccati_solve_hybrid;
    }
    else if (id == 2) {
        lqr_solver = ti ? lqrsolve_chol_time_invariant : lqrsolve_chol;
        riccati_solver = ti ? riccati_solve_chol_time_invariant : riccati_solve_chol;
    }

    cout << "=== LQR Timing Utility ===\n";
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
    u64 qvec_len = (N + 1) * n;
    u64 rvec_len = N * m;

    u64 n_floats = a_total + b_total + q_total + r_total +
                   a_stage + b_stage + qvec_len + rvec_len + n + qvec_len;

    mempool pool;
    mempool_init(&pool, n_floats * sizeof(f32), 1);

    f32* A = (f32*) mempool_alloc_64B_aligned(&pool, a_total * sizeof(f32));
    f32* B = (f32*) mempool_alloc_64B_aligned(&pool, b_total * sizeof(f32));
    f32* Q = (f32*) mempool_alloc_64B_aligned(&pool, q_total * sizeof(f32));
    f32* R = (f32*) mempool_alloc_64B_aligned(&pool, r_total * sizeof(f32));
    f32* A_rm = (f32*) mempool_alloc_64B_aligned(&pool, a_stage * sizeof(f32));
    f32* B_rm = (f32*) mempool_alloc_64B_aligned(&pool, b_stage * sizeof(f32));
    f32* x0 = (f32*) mempool_alloc_64B_aligned(&pool, n * sizeof(f32));
    f32* qv = (f32*) mempool_alloc_64B_aligned(&pool, qvec_len * sizeof(f32));
    f32* rv = (f32*) mempool_alloc_64B_aligned(&pool, rvec_len * sizeof(f32));
    f32* qv_ref = (f32*) mempool_alloc_64B_aligned(&pool, qvec_len * sizeof(f32));

    for (u64 i = 0; i < a_stage; ++i) A_rm[i] = 0.0f;
    for (u64 i = 0; i < b_stage; ++i) B_rm[i] = 0.0f;

    for (u64 i = 0; i < n; ++i) {
        A_rm[i * n + i] = 0.90f;
        if (i > 0) A_rm[i * n + (i - 1)] = 0.05f;
        x0[i] = 1.0f / (f32) (i + 1);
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

    for (u64 i = 0; i < qvec_len; ++i) {
        qv[i] = 0.0f;
        qv_ref[i] = 0.0f;
    }
    for (u64 i = 0; i < rvec_len; ++i) rv[i] = 0.0f;

    riccatiws ric_ws;
    init_riccati_ws(&ric_ws, A, B, Q, R, n, m, N);

    // As requested: run Riccati once to produce Ft/Kt/S used by LQR.
    riccati_solver(&ric_ws);

    lqrws lqr_ws;
    init_lqrws(&lqr_ws, B, ric_ws.Ft, ric_ws.Kt, ric_ws.S,
               qv, rv, x0, n, m, N);

    lqr_solver(&lqr_ws);

    auto start = chrono::high_resolution_clock::now();
    for (u64 r = 0; r < nreps; ++r)
        lqr_solver(&lqr_ws);
    auto end = chrono::high_resolution_clock::now();

    f64 total_ns = chrono::duration<f64, nano>(end - start).count();
    f64 avg_ns = total_ns / (f64) nreps;

    cout << "Average time: " << avg_ns / 1e3 << " us\n";

    lqrws_dealloc(&lqr_ws);
    riccati_ws_dealloc(&ric_ws);
    mempool_free(&pool);

    return 0;
}
