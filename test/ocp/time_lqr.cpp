#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
#include "benchmark_common.hpp"

using namespace ocp_bench;

static const char* variants[] = {"inv", "hybrid", "chol"};
static const std::string options[] = {
    "--id", "--precision", "--N", "--n", "--m", "--nreps", "--ti", "--check", "--help", "-h"
};

static void print_usage(const char* program) {
    std::cout << "Usage: " << program << " [options]\n"
              << "  --id <0..2>       LQR variant: 0=inv, 1=hybrid, 2=chol (default: 0)\n"
              << "  --precision <s|d> Single/TH=16 or double/TH=8 (default: s)\n"
              << "  --N <uint>        Horizon length (default: 30)\n"
              << "  --n <uint>        State dimension (default: 64)\n"
              << "  --m <uint>        Input dimension (default: 32)\n"
              << "  --nreps <uint>    Log2 of repetitions (default: 12)\n"
              << "  --ti <0|1>        Time invariant A,B kernels (default: 0)\n"
              << "  --check <0|1>     Verify repeatability and finite output (default: 1)\n"
              << "  --help            Show this message\n"
              << "N, n, m and nreps accept comma separated lists or space separated values.\n"
              << "Matrices use TH-tiled storage; dimensions are used as given.\n";
}

template<typename T>
static bool same(const T* a, const T* b, u64 size) {
    const T tol = sizeof(T) == sizeof(f32) ? T(2e-5) : T(1e-12);
    for (u64 i = 0; i < size; ++i)
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
            std::abs(a[i] - b[i]) > tol * (T(1) + std::abs(a[i]))) return false;
    return true;
}

template<typename T>
static void run(const Case& c, u64 id, bool ti, bool check) {
    auto input = make_inputs<T>(c);
    typename Api<T>::RicWs ric;
    Api<T>::init_ric(&ric, input.A, input.B, input.Q, input.R, c.n, c.m, c.N);
    Api<T>::ric_solver(id, ti)(&ric);

    std::vector<T> x0(c.n), q((c.N+1)*c.n), r(c.N*c.m);
    for (u64 i = 0; i < c.n; ++i) x0[i] = T(1) / T(i+1);
    for (u64 t = 0; t <= c.N; ++t)
        for (u64 i = 0; i < c.n; ++i)
            q[t*c.n+i] = T(0.001) * T(1 + i % 7);
    for (u64 t = 0; t < c.N; ++t)
        for (u64 i = 0; i < c.m; ++i)
            r[t*c.m+i] = T(0.001) * T(1 + i % 5);

    typename Api<T>::LqrWs ws;
    // Hybrid and Cholesky kernels consume the tiled transpose of B.
    T* lqr_B = id == 0 ? ric.B : ric.Bt;
    Api<T>::init_lqr(&ws, lqr_B, ric.Ft, ric.Kt, ric.S,
                     q.data(), r.data(), x0.data(), c.n, c.m, c.N, id != 0);
    auto solver = Api<T>::lqr_solver(id, ti);
    const std::vector<T> q0(ws.q, ws.q + q.size());
    auto restore = [&] {
        std::copy(q0.begin(), q0.end(), ws.q);
        std::copy(x0.begin(), x0.end(), ws.x);
    };

    solver(&ws);
    if (check) {
        const std::vector<T> x(ws.x, ws.x + (c.N+1)*c.n);
        const std::vector<T> u(ws.u, ws.u + c.N*c.m);
        restore();
        solver(&ws);
        if (!same(x.data(), ws.x, x.size()) || !same(u.data(), ws.u, u.size())) {
            std::cerr << "LQR output is nonfinite or changes between identical runs.\n";
            std::exit(1);
        }
    }

    double total_ns = 0;
    for (u64 rep = 0; rep < c.nreps; ++rep) {
        restore();
        const auto start = std::chrono::steady_clock::now();
        solver(&ws);
        const auto end = std::chrono::steady_clock::now();
        total_ns += std::chrono::duration<double, std::nano>(end - start).count();
    }
    std::cout << "N=" << c.N << ", n=" << c.n << ", m=" << c.m
              << ", nreps=" << c.nreps << ": Average time: "
              << total_ns / c.nreps / 1e3 << " us\n";
    Api<T>::free_lqr(&ws);
    Api<T>::free_ric(&ric);
    mempool_free(&input.pool);
}

int main(int argc, char** argv) {
    enable_ftz_daz();
    auto args = test_parser::parse_and_validate(argc, argv, print_usage,
        options, sizeof(options)/sizeof(options[0]), {});
    const u64 id = args.u64_value("--id", 0);
    const bool ti = args.bool_value("--ti", false);
    const bool check = args.bool_value("--check", true);
    const std::string precision = args.string_value("--precision", "s");
    if (id >= 3 || (precision != "s" && precision != "d")) {
        std::cerr << "Expected --id 0..2 and --precision s or d.\n";
        return 1;
    }
    std::cout << "Running LQR " << variants[id] << (ti ? " time invariant" : "")
              << " (" << precision << ", TH=" << (precision == "s" ? 16 : 8) << ")\n";
    for (const auto& c : cases(args, precision == "s" ? 16 : 8)) {
        if (precision == "s") run<f32>(c, id, ti, check);
        else run<f64>(c, id, ti, check);
    }
}
