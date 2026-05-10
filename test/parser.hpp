#ifndef HARDWARE_PROBING_TEST_PARSER_HPP
#define HARDWARE_PROBING_TEST_PARSER_HPP

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <test_utils.hpp>

namespace test_parser {

using u64 = std::uint64_t;

enum class ValueMode {
    direct,
    log2
};

struct ParseError : public std::runtime_error {
    explicit ParseError(const std::string& msg) : std::runtime_error(msg) {}
};

struct ParsedArgs {
    std::string program_name;
    std::unordered_map<std::string, std::vector<std::string>> values;
    std::vector<std::string> option_order;

    bool has(const std::string& opt) const {
        return values.find(opt) != values.end();
    }

    bool help_requested() const {
        return has("--help") || has("-h");
    }

    const std::vector<std::string>& raw_list(const std::string& opt) const {
        static const std::vector<std::string> empty;
        auto it = values.find(opt);
        return it == values.end() ? empty : it->second;
    }

    std::string string_value(const std::string& opt, const std::string& fallback) const {
        const auto& xs = raw_list(opt);
        require_scalar(opt, xs);
        return xs.empty() ? fallback : xs.back();
    }

    u64 u64_value(const std::string& opt, u64 fallback, ValueMode mode = ValueMode::direct) const {
        const auto& xs = raw_list(opt);
        require_scalar(opt, xs);
        return xs.empty() ? fallback : parse_u64(xs.back(), opt, mode);
    }

    int int_value(const std::string& opt, int fallback, ValueMode mode = ValueMode::direct) const {
        u64 value = u64_value(opt, static_cast<u64>(fallback), mode);
        if (value > static_cast<u64>(std::numeric_limits<int>::max())) {
            std::cerr << opt + " value does not fit in int" << "\n";
            exit(1);
        }
        return static_cast<int>(value);
    }

    bool bool_value(const std::string& opt, bool fallback) const {
        const auto& xs = raw_list(opt);
        require_scalar(opt, xs);
        if (xs.empty()) return fallback;

        std::string value = xs.back();
        for (char& c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        if (value == "1" || value == "true" || value == "yes" || value == "on") return true;
        if (value == "0" || value == "false" || value == "no" || value == "off") return false;

        std::cerr << opt + " expects a boolean value (0/1, true/false)\n";
        exit(1);
    }

    std::vector<u64> u64_list(const std::string& opt,
                              std::vector<u64> fallback = {},
                              ValueMode mode = ValueMode::direct) const {
        const auto& xs = raw_list(opt);
        if (xs.empty()) return fallback;

        std::vector<u64> out;
        out.reserve(xs.size());
        for (const std::string& x : xs) out.push_back(parse_u64(x, opt, mode));
        return out;
    }

    std::vector<u64> dimension_list(const std::string& log_opt,
                                    const std::string& direct_opt,
                                    std::vector<u64> fallback = {}) const {
        if (has(log_opt) && has(direct_opt)) {
            std::cerr << log_opt + " and " + direct_opt + " cannot both be specified\n";
            exit(1);
        }
        if (has(direct_opt)) return u64_list(direct_opt, std::move(fallback), ValueMode::direct);
        return u64_list(log_opt, std::move(fallback), ValueMode::log2);
    }

private:
    static void require_scalar(const std::string& opt, const std::vector<std::string>& xs) {
        if (xs.size() > 1) {
            std::cerr << opt + " expects a single value\n";
            exit(1);
        }
    }

    static u64 parse_u64(const std::string& text, const std::string& opt, ValueMode mode) {
        if (text.empty() || text[0] == '-') {
            std::cerr << opt + " expects an unsigned integer\n";
            exit(1);
        }

        char* end = nullptr;
        unsigned long long parsed = std::strtoull(text.c_str(), &end, 10);
        if (end == text.c_str() || *end != '\0') {
            std::cerr << opt + " expects an unsigned integer, got '" + text + "'\n";
            exit(1);
        }
        if (parsed > std::numeric_limits<u64>::max()) {
            std::cerr << opt + " value is too large\n";
            exit(1);
        }

        u64 value = static_cast<u64>(parsed);
        if (mode == ValueMode::direct) return value;
        if (value >= 64) {
            std::cerr << opt + " log2 value must be smaller than 64\n";
            exit(1);
        } 
        return 1ULL << value;
    }
};

inline bool is_option(const std::string& arg) {
    return arg.size() >= 2 && arg[0] == '-' && arg[1] == '-';
}

inline std::vector<std::string> split_value_token(const std::string& token) {
    std::vector<std::string> out;
    std::size_t begin = 0;
    while (begin <= token.size()) {
        std::size_t end = token.find(',', begin);
        std::string item = token.substr(begin, end == std::string::npos ? end : end - begin);
        if (item.empty()) {
            std::cerr << "empty list element in '" + token + "'\n";    
            exit(1);
        }
        out.push_back(item);
        if (end == std::string::npos) break;
        begin = end + 1;
    }
    return out;
}

inline ParsedArgs parse(int argc, char** argv) {
    ParsedArgs parsed;
    if (argc > 0 && argv != nullptr && argv[0] != nullptr) parsed.program_name = argv[0];

    for (int i = 1; i < argc; ++i) {
        std::string opt = argv[i];
        if (!is_option(opt) && opt != "-h") {
            std::cerr << "unexpected positional argument '" + opt + "'\n";
            exit(1);
        }

        if (opt == "--help" || opt == "-h") {
            parsed.values[opt];
            parsed.option_order.push_back(opt);
            continue;
        }

        if (i + 1 >= argc || is_option(argv[i + 1])) {
            std::cerr << opt + " requires a value argument\n";
            exit(1);
        }

        std::vector<std::string>& dst = parsed.values[opt];
        parsed.option_order.push_back(opt);

        while (i + 1 < argc && !is_option(argv[i + 1])) {
            std::vector<std::string> pieces = split_value_token(argv[++i]);
            dst.insert(dst.end(), pieces.begin(), pieces.end());
        }
    }

    return parsed;
}

inline std::size_t list_count(const ParsedArgs& args, const std::vector<std::string>& opts) {
    std::size_t count = 0;
    for (const std::string& opt : opts) {
        if (!args.has(opt)) continue;
        if (count != 0) {
            std::cerr << "conflicting aliases specified for " + opts.front() << "\n";
        }
        count = args.raw_list(opt).size();
    }
    return count;
}

inline void validate_equal_list_lengths(const ParsedArgs& args,
                                        const std::vector<std::vector<std::string>>& option_groups) {
    std::size_t expected = 0;
    std::string expected_name;

    for (const auto& group : option_groups) {
        std::size_t count = list_count(args, group);
        if (count == 0) continue;

        if (expected == 0) {
            expected = count;
            expected_name = group.front();
        } else if (count != expected) {
            std::cerr << group.front() + " has " + std::to_string(count) +
                             " value(s), but " + expected_name + " has " +
                             std::to_string(expected) << "\n";
            exit(1);
        }
    }
}

inline void validate_benchmark_list_lengths(const ParsedArgs& args) {
    validate_equal_list_lengths(args, {
        {"--n", "--N"},
        {"--m", "--M"},
        {"--k", "--K"},
        {"--nreps"},
    });
}

inline int usage_error(const ParseError& err,
                       const char* prog_name,
                       void (*print_usage)(const char*)) {
    std::cerr << err.what() << "\n";
    if (print_usage != nullptr) print_usage(prog_name);
    return 1;
}

typedef void (*printUsage_t)(const char*);

ParsedArgs parse_and_validate(int argc, char** argv, printUsage_t printUsage, 
                            const std::string *valid_opts, u32 n_valid_opts,
                            const std::vector<std::vector<std::string>>& option_groups) 
{
    ParsedArgs args = parse(argc, argv);
    if (args.help_requested()) {
        printUsage(argv[0]);
        exit(0);
    }

    for (const std::string& opt : args.option_order) {
        if (not_in(opt, valid_opts, n_valid_opts)) {
            usage_error(
                ParseError("Unknown argument: " + opt),
                argv[0], printUsage
            );
            exit(1);
        }
    }

    validate_equal_list_lengths(args, option_groups);

    return args;
}

}  // namespace test_parser

#endif  // HARDWARE_PROBING_TEST_PARSER_HPP
