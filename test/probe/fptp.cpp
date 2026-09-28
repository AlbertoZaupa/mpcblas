#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <defs.h>
#ifdef __linux__
#include <sched.h>
#endif

extern "C" void crunchaway(u64 nfmas);

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n"
              << "  --nfmas <uint>  log2 scalar f32 FMAs per run (7..62, default 30)\n"
              << "  --nreps <uint>  log2 runs (0..20, default 3); --nruns is an alias\n"
#ifdef __linux__
              << "  --cpu <uint>    Pin to this logical CPU before warming up\n"
#endif
              << "  --ghz <float>   Optional assumed GHz for an estimated FMAs/cycle\n"
              << "  --help          Show this message\n";
}

int main(int argc, char** argv) {
    u64 nfmas = u64(1) << 30;
    u32 nreps = 1 << 3;
    double assumed_ghz = 0;
    int cpu = -1;
    try {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--help") { printUsage(argv[0]); return 0; }
            if (i + 1 == argc) throw std::invalid_argument("missing option value");
            std::string value = argv[++i];
            size_t used = 0;
            if (arg == "--ghz") {
                assumed_ghz = std::stod(value, &used);
                if (used != value.size() || !std::isfinite(assumed_ghz) || assumed_ghz <= 0)
                    throw std::invalid_argument("--ghz must be positive and finite");
                continue;
            }
            int number = std::stoi(value, &used);
            if (used != value.size()) throw std::invalid_argument("invalid integer");
            if (arg == "--nfmas") {
                // The AVX2 loop advances by 128 scalar FMAs, ARMv8 by 64.
                if (number < 7 || number > 62) throw std::invalid_argument("--nfmas must be 7..62");
                nfmas = u64(1) << number;
            } else if (arg == "--nreps" || arg == "--nruns") {
                if (number < 0 || number > 20) throw std::invalid_argument("--nreps must be 0..20");
                nreps = u32(1) << number;
#ifdef __linux__
            } else if (arg == "--cpu") {
                if (number < 0 || number >= CPU_SETSIZE) throw std::invalid_argument("invalid CPU");
                cpu = number;
#endif
            } else throw std::invalid_argument("unknown option: " + arg);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
#ifdef __linux__
    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        if (sched_setaffinity(0, sizeof(set), &set)) { perror("sched_setaffinity"); return 1; }
    }
    std::cout << "Starting on logical CPU " << sched_getcpu()
              << (cpu >= 0 ? " (pinned)\n" : " (use --cpu or taskset for repeatable measurements)\n");
#endif
    std::cout << "Estimating f32 throughput: " << nfmas << " scalar FMAs/run, " << nreps << " runs.\n";
    using Clock = std::chrono::steady_clock;
    auto warm_end = Clock::now() + std::chrono::milliseconds(100);
    do { crunchaway(u64(1) << 24); } while (Clock::now() < warm_end);

    std::vector<double> rates;
    rates.reserve(nreps);
    double total_ns = 0;
    for (u32 r = 0; r < nreps; ++r) {
        auto start = Clock::now();
        crunchaway(nfmas);
        double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
        rates.push_back(nfmas / ns);
        total_ns += ns;
    }
    std::sort(rates.begin(), rates.end());
    double average = double(nfmas) * nreps / total_ns;
    double median = (rates[(rates.size()-1)/2] + rates[rates.size()/2]) / 2;
    std::cout << "Estimated G-fmas per second: " << average << '\n'
              << "Per-run GFMA/s min/median/max: " << rates.front() << " / " << median << " / " << rates.back() << '\n';
    if (assumed_ghz > 0)
        std::cout << "Estimated scalar FMAs/cycle at assumed " << assumed_ghz << " GHz: " << average / assumed_ghz << '\n';
    return 0;
}
