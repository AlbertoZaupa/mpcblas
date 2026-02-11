#ifndef FMA_MV
#define FMA_MV

#include <defs.h>

// Baselines
// y += A * x. A is rows x cols. y is rows. x is cols.
// A is tiled with tile_height.
void fma_mv_n_baseline(f32* y, f32* A, f32* x, u64 rows, u64 cols, u64 tile_height);

// y += A^T * x. A is rows x cols. y is cols. x is rows.
// A is tiled with tile_height.
void fma_mv_t_baseline(f32* y, f32* A, f32* x, u64 rows, u64 cols, u64 tile_height);


// Optimized assembly routines
// y += A * x. A is rows x cols.
void fma_mv_n_th64(f32* y, f32* A, f32* x, u64 rows, u64 cols);

// y += A^T * x. A is rows x cols.
// Requires columns (of A.T) % 64 == 0
// So rows % 64 == 0.
void fma_mv_t_th8_r64(f32* y, f32* A, f32* x, u64 rows, u64 cols);

void fma_mv_n_th8(f32* y, f32* A, f32* x, u64 rows, u64 cols);
void fma_mv_t_th8(f32* y, f32* A, f32* x, u64 rows, u64 cols);

// Specialized n_th8 routines
void fma_mv_n_th8_r32(f32* y, f32* A, f32* x, u64 rows, u64 cols);
void fma_mv_n_th8_r24(f32* y, f32* A, f32* x, u64 rows, u64 cols);
void fma_mv_n_th8_r16(f32* y, f32* A, f32* x, u64 rows, u64 cols);

// TH=16 routines
void fma_mv_n_th16_r32(f32* y, f32* A, f32* x, u64 rows, u64 cols);
void fma_mv_t_th16(f32* y, f32* A, f32* x, u64 rows, u64 cols);

#endif