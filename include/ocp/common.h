#ifndef OCP_COMMON_H
#define OCP_COMMON_H

#include <defs.h>
#include <mempool.h>
#include <linalg.h>
#include <misc.h>

// We make the solver implementations agnostic of matrix
// sizes and storage format by aliasing the core routines
// that are size/format dependent.
static void (*transpose)(f32*, f32*, u64, u64) = s_transpose_th16;
static void (*materialize_identity)(f32*, u64) = s_materialize_identity_th16;
static void (*fma_mm_nt)(f32*, f32*, f32*, f32*, u64, u64, u64) = s_fma_mm_nt_16x4_th16;
static void (*cholesky)(f32*, f32*, u64) = s_cholesky_th16;
static void (*spdinv)(f32*, f32*, u64) = s_spdinv_th16;
static void (*spdinv_UUt_kernel)(f32*, f32*, u64) = s_spdinv_UUt_kernel_th16;
static void (*syrk_nt)(f32*, f32*, f32*, u64, u64) = s_syrk_nt_16x4_th16;
static void (*synrk_nt)(f32*, f32*, f32*, u64, u64) = s_synrk_nt_16x4_th16;
static void (*trsm_right_lower_t)(f32*, f32*, f32*, u64, u64) = s_trsm_right_lower_t_th16;
static void (*trmm_right_lower)(f32*, f32*, f32*, u64, u64) = s_trmm_right_lower_16x4_th16;
static void (*fma_mv_n)(f32*, f32*, f32*, f32*, u64, u64) = s_fma_mv_n_th16_r32_c2;
static void (*fma_mv_t)(f32*, f32*, f32*, f32*, u64, u64) = s_fma_mv_t_th16;
static void (*trsv_lower_n)(f32*, f32*, f32*, u64) = s_trsv_lower_n_th16;
static void (*trsv_lower_t)(f32*, f32*, f32*, u64) = s_trsv_lower_t_th16;
static void (*patch_chol_diag)(f32*, u64) = s_patch_chol_diag_th16;

#endif
