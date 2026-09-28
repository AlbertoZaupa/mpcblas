#ifndef MISC_H
#define MISC_H

#include <defs.h>

#ifdef __cplusplus
extern "C" {
#endif

#define row_major_to_tiled(src, dst, n, m, th) { \
    for (u64 i=0; i<n; ++i) \
        for (u64 j=0; j<m; ++j) \
            dst[to_tiled_idx(th, m, i, j)] = src[i*m + j]; \
}

#define tiled_to_row_major(src, dst, n, m, th) { \
    for (u64 i=0; i<n; ++i) \
        for (u64 j=0; j<m; ++j) \
            dst[i*m + j] = src[to_tiled_idx(th, m, i, j)]; \
}

void s_materialize_identity_th8(f32* dst, u64 n);
void s_materialize_identity_th16(f32* dst, u64 n);
void d_materialize_identity_th8(f64* dst, u64 n);
void s_zero(f32* dst, u64 n);
void d_zero(f64* dst, u64 n);
void mask_out_upper_triangular_part(f32* L, u64 n, u64 th);
u32 get_mat_numel(u32 rows, u32 cols, u32 TH);
u64 to_tiled_idx(u64 th, u64 ncols, u64 row, u64 col);
void linear_tiled_idx_to_row_major(u64 th, u64 ncols, u64 idx, u64* row, u64* col);
void s_add(f32* x, f32* y, u64 n);
void d_add(f64* x, f64* y, u64 n);
void s_axpy(f32* x, f32* y, f32 a, f32 b, u64 n);
void d_axpy(f64* x, f64* y, f64 a, f64 b, u64 n);
void s_transpose_th16(f32* dst, f32* src, u64 nrows, u64 ncols);
void d_transpose_th8(f64* dst, f64* src, u64 nrows, u64 ncols);
void s_patch_chol_diag_th8(f32* dst, u64 n);
void s_patch_chol_diag_th16(f32* dst, u64 n);
void d_patch_chol_diag_th8(f64* dst, u64 n);
void s_memcpy(f32* dst, f32* src, u64 n);
void d_memcpy(f64* dst, f64* src, u64 n);
void s_scalar_multiply(f32* dst, f32 a, u64 n);
void d_scalar_multiply(f64* dst, f64 a, u64 n);
void s_right_diag_multiply_th8(f32* dst, f32* A, f32* d, u64 n, u64 m);
void s_right_diag_multiply_th16(f32* dst, f32* A, f32* d, u64 n, u64 m);
void d_right_diag_multiply_th8(f64* dst, f64* A, f64* d, u64 n, u64 m);

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
static inline void enable_ftz_daz(void) {
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
}
#elif defined(__aarch64__)
static inline void enable_ftz_daz(void) {
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    fpcr |= (1ULL << 24); // FZ: flush single/double-precision subnormals to s_zero
    fpcr |= (1ULL << 19); // FZ16: flush half-precision subnormals to s_zero
    __asm__ volatile("msr fpcr, %0" :: "r"(fpcr));
    __asm__ volatile("isb");
}
#else
static inline void enable_ftz_daz(void) {}
#endif

#ifdef __cplusplus
}
#endif

#endif
