#include <ocp/lqr.h>
#include <ocp/lqr_double.h>

// Compile the same recursions with f64 storage and TH=8 kernels.
#define f32 f64
#define OCP_TH 8
#define lqrws d_lqrws
#define init_lqrws d_init_lqrws
#define init_lqrws_layout d_init_lqrws_layout
#define lqrws_dealloc d_lqrws_dealloc
#define lqrsolve_inv d_lqrsolve_inv
#define lqrsolve_inv_time_invariant d_lqrsolve_inv_time_invariant
#define lqrsolve_hybrid d_lqrsolve_hybrid
#define lqrsolve_hybrid_time_invariant d_lqrsolve_hybrid_time_invariant
#define lqrsolve_chol d_lqrsolve_chol
#define lqrsolve_chol_time_invariant d_lqrsolve_chol_time_invariant
#define fma_mv_n d_fma_mv_n_th8_c4
#define fma_mv_t d_fma_mv_t_th8
#define trsv_lower_n d_trsv_ln_th8
#define trsv_lower_t d_trsv_lt_th8
#define s_memcpy d_memcpy
#define s_zero d_zero
#define s_axpy d_axpy
#define s_scalar_multiply d_scalar_multiply

#include "lqr.c"
