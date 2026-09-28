#ifndef OCP_BENCHMARK_COMMON_HPP
#define OCP_BENCHMARK_COMMON_HPP

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include <ocp/riccati.h>
#include <ocp/riccati_double.h>
#include <ocp/lqr.h>
#include <ocp/lqr_double.h>
#include <parser.hpp>

namespace ocp_bench {

template<typename T> struct Api;

template<> struct Api<f32> {
    using RicWs = riccatiws;
    using LqrWs = lqrws;
    static constexpr u64 TH = 16;
    static void identity(f32* p, u64 n) { s_materialize_identity_th16(p, n); }
    static void init_ric(RicWs* w, f32* A, f32* B, f32* Q, f32* R,
                         u64 n, u64 m, u64 N) { init_riccati_ws(w, A, B, Q, R, n, m, N); }
    static void free_ric(RicWs* w) { riccati_ws_dealloc(w); }
    static void init_lqr(LqrWs* w, f32* B, f32* Ft, f32* Kt, f32* S,
                         f32* q, f32* r, f32* x0, u64 n, u64 m, u64 N, bool transposed_B) {
        init_lqrws_layout(w, B, Ft, Kt, S, q, r, x0, n, m, N, transposed_B);
    }
    static void free_lqr(LqrWs* w) { lqrws_dealloc(w); }
    static void (*ric_solver(u64 id, bool ti))(RicWs*) {
        static void (*const solvers[4][2])(RicWs*) = {
            {riccati_solve_inv, riccati_solve_inv_time_invariant},
            {riccati_solve_hybrid, riccati_solve_hybrid_time_invariant},
            {riccati_solve_chol, riccati_solve_chol_time_invariant},
            {riccati_solve_sqrt, riccati_solve_sqrt_time_invariant}
        };
        return solvers[id][ti];
    }
    static void (*lqr_solver(u64 id, bool ti))(LqrWs*) {
        static void (*const solvers[3][2])(LqrWs*) = {
            {lqrsolve_inv, lqrsolve_inv_time_invariant},
            {lqrsolve_hybrid, lqrsolve_hybrid_time_invariant},
            {lqrsolve_chol, lqrsolve_chol_time_invariant}
        };
        return solvers[id][ti];
    }
};

template<> struct Api<f64> {
    using RicWs = d_riccatiws;
    using LqrWs = d_lqrws;
    static constexpr u64 TH = 8;
    static void identity(f64* p, u64 n) { d_materialize_identity_th8(p, n); }
    static void init_ric(RicWs* w, f64* A, f64* B, f64* Q, f64* R,
                         u64 n, u64 m, u64 N) { d_init_riccati_ws(w, A, B, Q, R, n, m, N); }
    static void free_ric(RicWs* w) { d_riccati_ws_dealloc(w); }
    static void init_lqr(LqrWs* w, f64* B, f64* Ft, f64* Kt, f64* S,
                         f64* q, f64* r, f64* x0, u64 n, u64 m, u64 N, bool transposed_B) {
        d_init_lqrws_layout(w, B, Ft, Kt, S, q, r, x0, n, m, N, transposed_B);
    }
    static void free_lqr(LqrWs* w) { d_lqrws_dealloc(w); }
    static void (*ric_solver(u64 id, bool ti))(RicWs*) {
        static void (*const solvers[4][2])(RicWs*) = {
            {d_riccati_solve_inv, d_riccati_solve_inv_time_invariant},
            {d_riccati_solve_hybrid, d_riccati_solve_hybrid_time_invariant},
            {d_riccati_solve_chol, d_riccati_solve_chol_time_invariant},
            {d_riccati_solve_sqrt, d_riccati_solve_sqrt_time_invariant}
        };
        return solvers[id][ti];
    }
    static void (*lqr_solver(u64 id, bool ti))(LqrWs*) {
        static void (*const solvers[3][2])(LqrWs*) = {
            {d_lqrsolve_inv, d_lqrsolve_inv_time_invariant},
            {d_lqrsolve_hybrid, d_lqrsolve_hybrid_time_invariant},
            {d_lqrsolve_chol, d_lqrsolve_chol_time_invariant}
        };
        return solvers[id][ti];
    }
};

struct Case { u64 N, n, m, nreps; };

inline std::vector<Case> cases(const test_parser::ParsedArgs& args, u64 TH) {
    const auto horizons = args.u64_list("--N", {30});
    const auto states = args.u64_list("--n", {64});
    const auto inputs = args.u64_list("--m", {32});
    const auto reps = args.u64_list("--nreps", {1ULL << 12}, test_parser::ValueMode::log2);
    const std::size_t count = std::max({horizons.size(), states.size(), inputs.size(), reps.size()});
    for (std::size_t length : {horizons.size(), states.size(), inputs.size(), reps.size()}) {
        if (length != 1 && length != count) {
            std::cerr << "N, n, m and nreps lists must have equal lengths or one value.\n";
            std::exit(1);
        }
    }
    std::vector<Case> out;
    for (std::size_t i = 0; i < count; ++i) {
        Case c{horizons[horizons.size() == 1 ? 0 : i],
               states[states.size() == 1 ? 0 : i],
               inputs[inputs.size() == 1 ? 0 : i],
               reps[reps.size() == 1 ? 0 : i]};
        if (!c.N || !c.n || !c.m || !c.nreps ||
            c.N > static_cast<u64>(std::numeric_limits<i32>::max())) {
            std::cerr << "N, n, m and nreps must be positive; N must fit in i32.\n";
            std::exit(1);
        }
        if (c.n > std::numeric_limits<u64>::max() - (TH - 1) ||
            c.m > std::numeric_limits<u64>::max() - (TH - 1)) {
            std::cerr << "n or m is too large for tiled storage.\n";
            std::exit(1);
        }
        out.push_back(c);
    }
    return out;
}

template<typename T> struct Inputs {
    mempool pool;
    T *A, *B, *Q, *R;
    u64 a_stage, b_stage, q_stage, r_stage;
};

template<typename T> Inputs<T> make_inputs(const Case& c) {
    Inputs<T> x{};
    x.a_stage = ((c.n + Api<T>::TH - 1) / Api<T>::TH) * Api<T>::TH * c.n;
    x.b_stage = ((c.n + Api<T>::TH - 1) / Api<T>::TH) * Api<T>::TH * c.m;
    x.q_stage = x.a_stage;
    x.r_stage = ((c.m + Api<T>::TH - 1) / Api<T>::TH) * Api<T>::TH * c.m;
    const u64 aa = c.N*x.a_stage, bb = c.N*x.b_stage;
    const u64 qq = c.N*x.q_stage, rr = c.N*x.r_stage;
    mempool_init(&x.pool, (aa + bb + qq + rr) * sizeof(T) + 4 * 64, 1);
    x.A = reinterpret_cast<T*>(mempool_alloc_64B_aligned(&x.pool, aa * sizeof(T)));
    x.B = reinterpret_cast<T*>(mempool_alloc_64B_aligned(&x.pool, bb * sizeof(T)));
    x.Q = reinterpret_cast<T*>(mempool_alloc_64B_aligned(&x.pool, qq * sizeof(T)));
    x.R = reinterpret_cast<T*>(mempool_alloc_64B_aligned(&x.pool, rr * sizeof(T)));
    for (u64 i = 0; i < c.n; ++i) {
        x.A[to_tiled_idx(Api<T>::TH, c.n, i, i)] = T(0.9);
        if (i) x.A[to_tiled_idx(Api<T>::TH, c.n, i, i - 1)] = T(0.05);
    }
    if (c.n > 1)
        x.A[to_tiled_idx(Api<T>::TH, c.n, 0, c.n - 1)] = T(0.02);
    for (u64 i = 0; i < std::min(c.n, c.m); ++i)
        x.B[to_tiled_idx(Api<T>::TH, c.m, i, i)] = T(1);
    Api<T>::identity(x.Q, c.n);
    Api<T>::identity(x.R, c.m);
    for (u64 t = 1; t < c.N; ++t) {
        std::copy_n(x.A, x.a_stage, x.A + t*x.a_stage);
        std::copy_n(x.B, x.b_stage, x.B + t*x.b_stage);
        std::copy_n(x.Q, x.q_stage, x.Q + t*x.q_stage);
        std::copy_n(x.R, x.r_stage, x.R + t*x.r_stage);
    }
    return x;
}

} // namespace ocp_bench

#endif
