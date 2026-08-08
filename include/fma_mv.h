#ifndef FMA_MV
#define FMA_MV

#include <defs.h>

void s_fma_mv_n_th16_c4(f32* dst, f32* y, f32* A, f32* x, u64 rows, u64 cols);
void s_fma_mv_t_th16(f32* dst, f32* y, f32* A, f32* x, u64 rows, u64 cols);
void s_fms_mv_n_th16_c4(f32* dst, f32* y, f32* A, f32* x, u64 rows, u64 cols);
void s_fms_mv_t_th16(f32* dst, f32* y, f32* A, f32* x, u64 rows, u64 cols);

void d_fma_mv_n_th8_c4(f64* dst, f64* y, f64* A, f64* x, u64 rows, u64 cols);
void d_fma_mv_t_th8(f64* dst, f64* y, f64* A, f64* x, u64 rows, u64 cols);
void d_fms_mv_n_th8_c4(f64* dst, f64* y, f64* A, f64* x, u64 rows, u64 cols);
void d_fms_mv_t_th8(f64* dst, f64* y, f64* A, f64* x, u64 rows, u64 cols);

#endif
