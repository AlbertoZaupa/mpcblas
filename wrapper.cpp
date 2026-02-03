#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <common.h>
#include <mempool.h>

namespace py = pybind11;

const u64 TH = 16;
void (*cholesky)(f32* L, f32* P, u64 n) = cholesky_th16;


py::array_t<f32> cholesky_wrapper(py::array_t<f32, py::array::c_style | py::array::forcecast> input_array) {
    py::buffer_info buf = input_array.request();

    // Validate dimensions
    if (buf.ndim != 2 || buf.shape[0] % 8 != 0 || buf.shape[1] != buf.shape[0]) {
        throw std::runtime_error("Input matrix must be nxn with n multiple of 8.");
    }
    u32 n = buf.shape[0];

    // Convert input data in tiled format.
    // We allocate because the C routine takes ownership of this memory.
    // A single pool of memory is allocated for the input and the output.
    // We then ensure 64B alignment.
    mempool pool;
    mempool_init(&pool, (n*n << 3) + 64);
    f32* c_input = (f32*) mempool_alloc_64B_aligned(&pool, n*n << 2);
    f32* c_output = (f32*) mempool_alloc_64B_aligned(&pool, n*n << 2);
    for (u32 i=0; i<n*n; i++) c_output[i] = 0.0f; // C routine requires destination to be zeroed out
    f32* py_data = static_cast<f32*>(buf.ptr);
    row_major_to_tiled(py_data, c_input, n, n, TH);

    // Call C routine
    //cholesky_th8(c_output, c_input, n);
    cholesky(c_output, c_input, n);
    mask_out_upper_triangular_part(c_output, n, TH);

    // Create a numpy array to return to Python.
    auto result = py::array_t<f32>({n, n});
    f32* res_data = static_cast<f32*>(result.request().ptr);

    // Convert the result to row-major, and invert diagonal elements.
    tiled_to_row_major(c_output, res_data, n, n, TH);
    for (u32 i=0; i<n; i++) res_data[i*n + i] = 1 / res_data[i*n + i];

    mempool_free(&pool);

    return result;
}

f64 time_cholesky(py::array_t<f32, py::array::c_style | py::array::forcecast> input_array,
                    u32 nreps) {
    py::buffer_info buf = input_array.request();

    // Validate dimensions
    if (buf.ndim != 2 || buf.shape[0] % 8 != 0 || buf.shape[1] != buf.shape[0]) {
        throw std::runtime_error("Input matrix must be nxn with n multiple of 8.");
    }
    u32 n = buf.shape[0];

    // Convert input data in tiled format.
    // We allocate because the C routine takes ownership of this memory.
    // A single pool of memory is allocated for the input and the output.
    // We then ensure 64B alignment.
    mempool pool;
    mempool_init(&pool, (n*n << 3) + 64);
    f32* c_input = (f32*) mempool_alloc_64B_aligned(&pool, n*n << 2);
    f32* c_output = (f32*) mempool_alloc_64B_aligned(&pool, n*n << 2);
    for (u32 i=0; i<n*n; i++) c_output[i] = 0.0f; // C routine requires destination to be zeroed out
    f32* py_data = static_cast<f32*>(buf.ptr);
    row_major_to_tiled(py_data, c_input, n, n, TH);

    // Time cholesky
    auto start = std::chrono::high_resolution_clock::now();
    for (u32 i=0; i<nreps; i++) cholesky(c_output, c_input, n);
    auto end = std::chrono::high_resolution_clock::now();
    // We return the average time in microseconds.
    f64 avg_time_us = std::chrono::duration<f64, std::micro>(end - start).count() / nreps;

    mempool_free(&pool);
    
    return avg_time_us;

}

// Module definition
PYBIND11_MODULE(chol, m) {
    m.doc() = "Pybind11 wrapper for Cholesky factorization";
    m.def("cholesky_tiled8", &cholesky_wrapper, "");
    m.def("time_cholesky", &time_cholesky, "");
}