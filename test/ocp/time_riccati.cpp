#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
#include "benchmark_common.hpp"

using namespace ocp_bench;

static const char* variants[] = {"inv", "hybrid", "chol", "sqrt"};
static const std::string options[] = {
    "--id", "--precision", "--N", "--n", "--m", "--nreps", "--ti", "--check", "--help", "-h"
};

static void print_usage(const char* program) {
    std::cout << "Usage: " << program << " [options]\n"
              << "  --id <0..3>       Riccati variant: 0=inv, 1=hybrid, 2=chol, 3=sqrt (default: 0)\n"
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
    typename Api<T>::RicWs ws;
    Api<T>::init_ric(&ws, input.A, input.B, input.Q, input.R, c.n, c.m, c.N);
    auto solver = Api<T>::ric_solver(id, ti);
    const u64 qsize = c.N*input.q_stage, fsize = qsize;
    const std::vector<T> q0(ws.Q, ws.Q + qsize), f0(ws.Ft, ws.Ft + fsize);
    auto restore = [&] {
        std::copy(q0.begin(), q0.end(), ws.Q);
        std::copy(f0.begin(), f0.end(), ws.Ft);
    };

    solver(&ws);
    if (check) {
        const std::vector<T> k(ws.Kt, ws.Kt + c.N*input.b_stage);
        const std::vector<T> s(ws.S, ws.S + c.N*input.r_stage);
        restore();
        solver(&ws);
        if (!same(k.data(), ws.Kt, k.size()) || !same(s.data(), ws.S, s.size())) {
            std::cerr << "Riccati output is nonfinite or changes between identical runs.\n";
            std::exit(1);
        }
    }

    double total_ns = 0;
    for (u64 r = 0; r < c.nreps; ++r) {
        restore();
        const auto start = std::chrono::steady_clock::now();
        solver(&ws);
        const auto end = std::chrono::steady_clock::now();
        total_ns += std::chrono::duration<double, std::nano>(end - start).count();
    }
    std::cout << "N=" << c.N << ", n=" << c.n << ", m=" << c.m
              << ", nreps=" << c.nreps << ": Average time: "
              << total_ns / c.nreps / 1e3 << " us\n";
    Api<T>::free_ric(&ws);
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
    if (id >= 4 || (precision != "s" && precision != "d")) {
        std::cerr << "Expected --id 0..3 and --precision s or d.\n";
        return 1;
    }
    std::cout << "Running Riccati " << variants[id] << (ti ? " time invariant" : "")
              << " (" << precision << ", TH=" << (precision == "s" ? 16 : 8) << ")\n";
    for (const auto& c : cases(args, precision == "s" ? 16 : 8)) {
        if (precision == "s") run<f32>(c, id, ti, check);
        else run<f64>(c, id, ti, check);
    }
}
