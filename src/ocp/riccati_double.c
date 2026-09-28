#include <ocp/riccati.h>
#include <ocp/riccati_double.h>

// Compile the same recursion with f64 storage and TH=8 kernels.
#define f32 f64
#define OCP_TH 8
#define riccatiws d_riccatiws
#define init_riccati_ws d_init_riccati_ws
#define riccati_ws_dealloc d_riccati_ws_dealloc
#define riccati_solve_inv d_riccati_solve_inv
#define riccati_solve_inv_time_invariant d_riccati_solve_inv_time_invariant
#define riccati_solve_chol d_riccati_solve_chol
#define riccati_solve_chol_time_invariant d_riccati_solve_chol_time_invariant
#define riccati_solve_hybrid d_riccati_solve_hybrid
#define riccati_solve_hybrid_time_invariant d_riccati_solve_hybrid_time_invariant
#define riccati_solve_sqrt d_riccati_solve_sqrt
#define riccati_solve_sqrt_time_invariant d_riccati_solve_sqrt_time_invariant
#define transpose d_transpose_th8
#define materialize_identity d_materialize_identity_th8
#define fma_mm_nt d_fma_mm_nt_8x4_th8
#define cholesky d_cholesky_th8
#define spdinv d_spdinv_th8
#define spdinv_UUt_kernel d_spdinv_UUt_kernel_th8
#define syrk_nt d_syrk_nt_8x4_th8
#define synrk_nt d_synrk_nt_8x4_th8
#define trsm_right_lower_t d_trsm_rlt_th8
#define trmm_right_lower d_trmm_rl_8x4_th8
#define patch_chol_diag d_patch_chol_diag_th8
#define s_memcpy d_memcpy
#define s_zero d_zero
#define s_axpy d_axpy
#define s_scalar_multiply d_scalar_multiply

#include "riccati.c"
