#ifndef TEST_UTILS_HPP
#define TEST_UTILS_HPP

#define TOL 1e-3

#include <defs.h>

template<typename real_t>
real_t myabs(real_t a) {
    return a > 0 ? a : -a;
}

template<typename real_t>
i32 equal_within_tol(real_t* x, real_t* y, u64 size) {
    for (u64 i=0; i<size; i++) {
        if (myabs<real_t>(x[i] - y[i]) > TOL) return i;
    }
    return -1;
}

bool not_in(const std::string& str, const std::string *array, u32 length) {
    for (u32 i=0; i<length; ++i) 
        if (array[i] == str) return false;
    return true;
}

#endif