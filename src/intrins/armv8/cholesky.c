#include <defs.h>
#include <arm_neon.h>
#include <math.h>

extern void s_trsm_right_lower_t_16x16_th16(f32* L_diag, f32* P_panel, f32* L_panel, u64 nb, u64 TS);

static inline void masked_store4_f32(f32* dst, float32x4_t src, uint32x4_t mask) {
    float32x4_t prev = vld1q_f32(dst);
    vst1q_f32(dst, vbslq_f32(mask, src, prev));
}

static inline void masked_store8_lower_f32(
    f32* dst_lo,
    f32* dst_hi,
    float32x4_t src_lo,
    float32x4_t src_hi,
    i32 col,
    int32x4_t idx_lo,
    int32x4_t idx_hi
) {
    int32x4_t col_idx = vdupq_n_s32(col);
    uint32x4_t mask_lo = vcgeq_s32(idx_lo, col_idx);
    uint32x4_t mask_hi = vcgeq_s32(idx_hi, col_idx);
    masked_store4_f32(dst_lo, src_lo, mask_lo);
    masked_store4_f32(dst_hi, src_hi, mask_hi);
}

void s_cholesky_blocked_16x16(f32* L, f32* P) {
    // =========================================================================
    // STEP 1: Factorize L11 (Top-Left 8x8)
    // =========================================================================
    // NEON uses 128-bit vectors (4 floats), so each column needs 2 vectors
    // We process the top-left 8x8 block where each column has 8 elements
    // but we only need the first 8 (rows 0-7)
    
    // Load upper 8 elements of columns 0-7 (each column is 16 floats apart)
    // col0: rows 0-3, rows 4-7
    float32x4_t l0a = vld1q_f32(P + 0*16 + 0);
    float32x4_t l0b = vld1q_f32(P + 0*16 + 4);
    float32x4_t l1a = vld1q_f32(P + 1*16 + 0);
    float32x4_t l1b = vld1q_f32(P + 1*16 + 4);
    float32x4_t l2a = vld1q_f32(P + 2*16 + 0);
    float32x4_t l2b = vld1q_f32(P + 2*16 + 4);
    float32x4_t l3a = vld1q_f32(P + 3*16 + 0);
    float32x4_t l3b = vld1q_f32(P + 3*16 + 4);
    float32x4_t l4a = vld1q_f32(P + 4*16 + 0);
    float32x4_t l4b = vld1q_f32(P + 4*16 + 4);
    float32x4_t l5a = vld1q_f32(P + 5*16 + 0);
    float32x4_t l5b = vld1q_f32(P + 5*16 + 4);
    float32x4_t l6a = vld1q_f32(P + 6*16 + 0);
    float32x4_t l6b = vld1q_f32(P + 6*16 + 4);
    float32x4_t l7a = vld1q_f32(P + 7*16 + 0);
    float32x4_t l7b = vld1q_f32(P + 7*16 + 4);

    float32x4_t diag_vec, scale;
    f32 diag_val;
    static const i32 idx_lo_vals[4] = {0, 1, 2, 3};
    static const i32 idx_hi_vals[4] = {4, 5, 6, 7};
    const int32x4_t idx_lo = vld1q_s32(idx_lo_vals);
    const int32x4_t idx_hi = vld1q_s32(idx_hi_vals);

    // --- Column 0 ---
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l0a, 0));
    diag_vec = vdupq_n_f32(diag_val);
    l0a = vmulq_f32(l0a, diag_vec);
    l0b = vmulq_f32(l0b, diag_vec);
    
    masked_store8_lower_f32(L + 0*16 + 0, L + 0*16 + 4, l0a, l0b, 0, idx_lo, idx_hi);
    L[0*16 + 0] = diag_val;

    // Update cols 1-7 using col 0
    scale = vdupq_n_f32(vgetq_lane_f32(l0a, 1));
    l1a = vfmsq_f32(l1a, l0a, scale); l1b = vfmsq_f32(l1b, l0b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l0a, 2));
    l2a = vfmsq_f32(l2a, l0a, scale); l2b = vfmsq_f32(l2b, l0b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l0a, 3));
    l3a = vfmsq_f32(l3a, l0a, scale); l3b = vfmsq_f32(l3b, l0b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l0b, 0));
    l4a = vfmsq_f32(l4a, l0a, scale); l4b = vfmsq_f32(l4b, l0b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l0b, 1));
    l5a = vfmsq_f32(l5a, l0a, scale); l5b = vfmsq_f32(l5b, l0b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l0b, 2));
    l6a = vfmsq_f32(l6a, l0a, scale); l6b = vfmsq_f32(l6b, l0b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l0b, 3));
    l7a = vfmsq_f32(l7a, l0a, scale); l7b = vfmsq_f32(l7b, l0b, scale);

    // --- Column 1 ---
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l1a, 1));
    diag_vec = vdupq_n_f32(diag_val);
    l1a = vmulq_f32(l1a, diag_vec);
    l1b = vmulq_f32(l1b, diag_vec);
    
    masked_store8_lower_f32(L + 1*16 + 0, L + 1*16 + 4, l1a, l1b, 1, idx_lo, idx_hi);
    L[1*16 + 1] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l1a, 2));
    l2a = vfmsq_f32(l2a, l1a, scale); l2b = vfmsq_f32(l2b, l1b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l1a, 3));
    l3a = vfmsq_f32(l3a, l1a, scale); l3b = vfmsq_f32(l3b, l1b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l1b, 0));
    l4a = vfmsq_f32(l4a, l1a, scale); l4b = vfmsq_f32(l4b, l1b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l1b, 1));
    l5a = vfmsq_f32(l5a, l1a, scale); l5b = vfmsq_f32(l5b, l1b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l1b, 2));
    l6a = vfmsq_f32(l6a, l1a, scale); l6b = vfmsq_f32(l6b, l1b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l1b, 3));
    l7a = vfmsq_f32(l7a, l1a, scale); l7b = vfmsq_f32(l7b, l1b, scale);

    // --- Column 2 ---
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l2a, 2));
    diag_vec = vdupq_n_f32(diag_val);
    l2a = vmulq_f32(l2a, diag_vec);
    l2b = vmulq_f32(l2b, diag_vec);
    
    masked_store8_lower_f32(L + 2*16 + 0, L + 2*16 + 4, l2a, l2b, 2, idx_lo, idx_hi);
    L[2*16 + 2] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l2a, 3));
    l3a = vfmsq_f32(l3a, l2a, scale); l3b = vfmsq_f32(l3b, l2b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l2b, 0));
    l4a = vfmsq_f32(l4a, l2a, scale); l4b = vfmsq_f32(l4b, l2b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l2b, 1));
    l5a = vfmsq_f32(l5a, l2a, scale); l5b = vfmsq_f32(l5b, l2b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l2b, 2));
    l6a = vfmsq_f32(l6a, l2a, scale); l6b = vfmsq_f32(l6b, l2b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l2b, 3));
    l7a = vfmsq_f32(l7a, l2a, scale); l7b = vfmsq_f32(l7b, l2b, scale);

    // --- Column 3 ---
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l3a, 3));
    diag_vec = vdupq_n_f32(diag_val);
    l3a = vmulq_f32(l3a, diag_vec);
    l3b = vmulq_f32(l3b, diag_vec);
    
    masked_store8_lower_f32(L + 3*16 + 0, L + 3*16 + 4, l3a, l3b, 3, idx_lo, idx_hi);
    L[3*16 + 3] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l3b, 0));
    l4a = vfmsq_f32(l4a, l3a, scale); l4b = vfmsq_f32(l4b, l3b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l3b, 1));
    l5a = vfmsq_f32(l5a, l3a, scale); l5b = vfmsq_f32(l5b, l3b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l3b, 2));
    l6a = vfmsq_f32(l6a, l3a, scale); l6b = vfmsq_f32(l6b, l3b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l3b, 3));
    l7a = vfmsq_f32(l7a, l3a, scale); l7b = vfmsq_f32(l7b, l3b, scale);

    // --- Column 4 ---
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l4b, 0));
    diag_vec = vdupq_n_f32(diag_val);
    l4a = vmulq_f32(l4a, diag_vec);
    l4b = vmulq_f32(l4b, diag_vec);
    
    masked_store8_lower_f32(L + 4*16 + 0, L + 4*16 + 4, l4a, l4b, 4, idx_lo, idx_hi);
    L[4*16 + 4] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l4b, 1));
    l5a = vfmsq_f32(l5a, l4a, scale); l5b = vfmsq_f32(l5b, l4b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l4b, 2));
    l6a = vfmsq_f32(l6a, l4a, scale); l6b = vfmsq_f32(l6b, l4b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l4b, 3));
    l7a = vfmsq_f32(l7a, l4a, scale); l7b = vfmsq_f32(l7b, l4b, scale);

    // --- Column 5 ---
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l5b, 1));
    diag_vec = vdupq_n_f32(diag_val);
    l5a = vmulq_f32(l5a, diag_vec);
    l5b = vmulq_f32(l5b, diag_vec);
    
    masked_store8_lower_f32(L + 5*16 + 0, L + 5*16 + 4, l5a, l5b, 5, idx_lo, idx_hi);
    L[5*16 + 5] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l5b, 2));
    l6a = vfmsq_f32(l6a, l5a, scale); l6b = vfmsq_f32(l6b, l5b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l5b, 3));
    l7a = vfmsq_f32(l7a, l5a, scale); l7b = vfmsq_f32(l7b, l5b, scale);

    // --- Column 6 ---
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l6b, 2));
    diag_vec = vdupq_n_f32(diag_val);
    l6a = vmulq_f32(l6a, diag_vec);
    l6b = vmulq_f32(l6b, diag_vec);
    
    masked_store8_lower_f32(L + 6*16 + 0, L + 6*16 + 4, l6a, l6b, 6, idx_lo, idx_hi);
    L[6*16 + 6] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l6b, 3));
    l7a = vfmsq_f32(l7a, l6a, scale); l7b = vfmsq_f32(l7b, l6b, scale);

    // --- Column 7 ---
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l7b, 3));
    diag_vec = vdupq_n_f32(diag_val);
    l7a = vmulq_f32(l7a, diag_vec);
    l7b = vmulq_f32(l7b, diag_vec);
    
    masked_store8_lower_f32(L + 7*16 + 0, L + 7*16 + 4, l7a, l7b, 7, idx_lo, idx_hi);
    L[7*16 + 7] = diag_val;

    // =========================================================================
    // STEP 2: Solve L21 (Bottom-Left 8x8) via TRSM
    // =========================================================================
    // L21 * L11^T = A21  =>  L21 = A21 * L11^-T
    // Load A21 (rows 8-15 of cols 0-7)
    l0a = vld1q_f32(P + 0*16 + 8);
    l0b = vld1q_f32(P + 0*16 + 12);
    l1a = vld1q_f32(P + 1*16 + 8);
    l1b = vld1q_f32(P + 1*16 + 12);
    l2a = vld1q_f32(P + 2*16 + 8);
    l2b = vld1q_f32(P + 2*16 + 12);
    l3a = vld1q_f32(P + 3*16 + 8);
    l3b = vld1q_f32(P + 3*16 + 12);
    l4a = vld1q_f32(P + 4*16 + 8);
    l4b = vld1q_f32(P + 4*16 + 12);
    l5a = vld1q_f32(P + 5*16 + 8);
    l5b = vld1q_f32(P + 5*16 + 12);
    l6a = vld1q_f32(P + 6*16 + 8);
    l6b = vld1q_f32(P + 6*16 + 12);
    l7a = vld1q_f32(P + 7*16 + 8);
    l7b = vld1q_f32(P + 7*16 + 12);

    // j=0: scale col 0 by 1/L[0,0]
    scale = vdupq_n_f32(L[0*16 + 0]);
    l0a = vmulq_f32(l0a, scale);
    l0b = vmulq_f32(l0b, scale);
    
    // Update subsequent columns using Col 0
    scale = vdupq_n_f32(L[0*16 + 1]);
    l1a = vfmsq_f32(l1a, l0a, scale); l1b = vfmsq_f32(l1b, l0b, scale);
    scale = vdupq_n_f32(L[0*16 + 2]);
    l2a = vfmsq_f32(l2a, l0a, scale); l2b = vfmsq_f32(l2b, l0b, scale);
    scale = vdupq_n_f32(L[0*16 + 3]);
    l3a = vfmsq_f32(l3a, l0a, scale); l3b = vfmsq_f32(l3b, l0b, scale);
    scale = vdupq_n_f32(L[0*16 + 4]);
    l4a = vfmsq_f32(l4a, l0a, scale); l4b = vfmsq_f32(l4b, l0b, scale);
    scale = vdupq_n_f32(L[0*16 + 5]);
    l5a = vfmsq_f32(l5a, l0a, scale); l5b = vfmsq_f32(l5b, l0b, scale);
    scale = vdupq_n_f32(L[0*16 + 6]);
    l6a = vfmsq_f32(l6a, l0a, scale); l6b = vfmsq_f32(l6b, l0b, scale);
    scale = vdupq_n_f32(L[0*16 + 7]);
    l7a = vfmsq_f32(l7a, l0a, scale); l7b = vfmsq_f32(l7b, l0b, scale);

    // j=1
    scale = vdupq_n_f32(L[1*16 + 1]);
    l1a = vmulq_f32(l1a, scale);
    l1b = vmulq_f32(l1b, scale);
    
    scale = vdupq_n_f32(L[1*16 + 2]);
    l2a = vfmsq_f32(l2a, l1a, scale); l2b = vfmsq_f32(l2b, l1b, scale);
    scale = vdupq_n_f32(L[1*16 + 3]);
    l3a = vfmsq_f32(l3a, l1a, scale); l3b = vfmsq_f32(l3b, l1b, scale);
    scale = vdupq_n_f32(L[1*16 + 4]);
    l4a = vfmsq_f32(l4a, l1a, scale); l4b = vfmsq_f32(l4b, l1b, scale);
    scale = vdupq_n_f32(L[1*16 + 5]);
    l5a = vfmsq_f32(l5a, l1a, scale); l5b = vfmsq_f32(l5b, l1b, scale);
    scale = vdupq_n_f32(L[1*16 + 6]);
    l6a = vfmsq_f32(l6a, l1a, scale); l6b = vfmsq_f32(l6b, l1b, scale);
    scale = vdupq_n_f32(L[1*16 + 7]);
    l7a = vfmsq_f32(l7a, l1a, scale); l7b = vfmsq_f32(l7b, l1b, scale);

    // j=2
    scale = vdupq_n_f32(L[2*16 + 2]);
    l2a = vmulq_f32(l2a, scale);
    l2b = vmulq_f32(l2b, scale);
    
    scale = vdupq_n_f32(L[2*16 + 3]);
    l3a = vfmsq_f32(l3a, l2a, scale); l3b = vfmsq_f32(l3b, l2b, scale);
    scale = vdupq_n_f32(L[2*16 + 4]);
    l4a = vfmsq_f32(l4a, l2a, scale); l4b = vfmsq_f32(l4b, l2b, scale);
    scale = vdupq_n_f32(L[2*16 + 5]);
    l5a = vfmsq_f32(l5a, l2a, scale); l5b = vfmsq_f32(l5b, l2b, scale);
    scale = vdupq_n_f32(L[2*16 + 6]);
    l6a = vfmsq_f32(l6a, l2a, scale); l6b = vfmsq_f32(l6b, l2b, scale);
    scale = vdupq_n_f32(L[2*16 + 7]);
    l7a = vfmsq_f32(l7a, l2a, scale); l7b = vfmsq_f32(l7b, l2b, scale);

    // j=3
    scale = vdupq_n_f32(L[3*16 + 3]);
    l3a = vmulq_f32(l3a, scale);
    l3b = vmulq_f32(l3b, scale);
    
    scale = vdupq_n_f32(L[3*16 + 4]);
    l4a = vfmsq_f32(l4a, l3a, scale); l4b = vfmsq_f32(l4b, l3b, scale);
    scale = vdupq_n_f32(L[3*16 + 5]);
    l5a = vfmsq_f32(l5a, l3a, scale); l5b = vfmsq_f32(l5b, l3b, scale);
    scale = vdupq_n_f32(L[3*16 + 6]);
    l6a = vfmsq_f32(l6a, l3a, scale); l6b = vfmsq_f32(l6b, l3b, scale);
    scale = vdupq_n_f32(L[3*16 + 7]);
    l7a = vfmsq_f32(l7a, l3a, scale); l7b = vfmsq_f32(l7b, l3b, scale);

    // j=4
    scale = vdupq_n_f32(L[4*16 + 4]);
    l4a = vmulq_f32(l4a, scale);
    l4b = vmulq_f32(l4b, scale);
    
    scale = vdupq_n_f32(L[4*16 + 5]);
    l5a = vfmsq_f32(l5a, l4a, scale); l5b = vfmsq_f32(l5b, l4b, scale);
    scale = vdupq_n_f32(L[4*16 + 6]);
    l6a = vfmsq_f32(l6a, l4a, scale); l6b = vfmsq_f32(l6b, l4b, scale);
    scale = vdupq_n_f32(L[4*16 + 7]);
    l7a = vfmsq_f32(l7a, l4a, scale); l7b = vfmsq_f32(l7b, l4b, scale);

    // j=5
    scale = vdupq_n_f32(L[5*16 + 5]);
    l5a = vmulq_f32(l5a, scale);
    l5b = vmulq_f32(l5b, scale);
    
    scale = vdupq_n_f32(L[5*16 + 6]);
    l6a = vfmsq_f32(l6a, l5a, scale); l6b = vfmsq_f32(l6b, l5b, scale);
    scale = vdupq_n_f32(L[5*16 + 7]);
    l7a = vfmsq_f32(l7a, l5a, scale); l7b = vfmsq_f32(l7b, l5b, scale);

    // j=6
    scale = vdupq_n_f32(L[6*16 + 6]);
    l6a = vmulq_f32(l6a, scale);
    l6b = vmulq_f32(l6b, scale);
    
    scale = vdupq_n_f32(L[6*16 + 7]);
    l7a = vfmsq_f32(l7a, l6a, scale); l7b = vfmsq_f32(l7b, l6b, scale);

    // j=7
    scale = vdupq_n_f32(L[7*16 + 7]);
    l7a = vmulq_f32(l7a, scale);
    l7b = vmulq_f32(l7b, scale);

    // Store L21
    vst1q_f32(L + 0*16 + 8, l0a);
    vst1q_f32(L + 0*16 + 12, l0b);
    vst1q_f32(L + 1*16 + 8, l1a);
    vst1q_f32(L + 1*16 + 12, l1b);
    vst1q_f32(L + 2*16 + 8, l2a);
    vst1q_f32(L + 2*16 + 12, l2b);
    vst1q_f32(L + 3*16 + 8, l3a);
    vst1q_f32(L + 3*16 + 12, l3b);
    vst1q_f32(L + 4*16 + 8, l4a);
    vst1q_f32(L + 4*16 + 12, l4b);
    vst1q_f32(L + 5*16 + 8, l5a);
    vst1q_f32(L + 5*16 + 12, l5b);
    vst1q_f32(L + 6*16 + 8, l6a);
    vst1q_f32(L + 6*16 + 12, l6b);
    vst1q_f32(L + 7*16 + 8, l7a);
    vst1q_f32(L + 7*16 + 12, l7b);

    // =========================================================================
    // STEP 3: Factorize L22 (Bottom-Right 8x8)
    // =========================================================================
    // A22_updated = A22 - L21 * L21^T
    
    // Load A22 (rows 8-15 of cols 8-15)
    l0a = vld1q_f32(P + 8*16 + 8);
    l0b = vld1q_f32(P + 8*16 + 12);
    l1a = vld1q_f32(P + 9*16 + 8);
    l1b = vld1q_f32(P + 9*16 + 12);
    l2a = vld1q_f32(P + 10*16 + 8);
    l2b = vld1q_f32(P + 10*16 + 12);
    l3a = vld1q_f32(P + 11*16 + 8);
    l3b = vld1q_f32(P + 11*16 + 12);
    l4a = vld1q_f32(P + 12*16 + 8);
    l4b = vld1q_f32(P + 12*16 + 12);
    l5a = vld1q_f32(P + 13*16 + 8);
    l5b = vld1q_f32(P + 13*16 + 12);
    l6a = vld1q_f32(P + 14*16 + 8);
    l6b = vld1q_f32(P + 14*16 + 12);
    l7a = vld1q_f32(P + 15*16 + 8);
    l7b = vld1q_f32(P + 15*16 + 12);

    // External Update (SYRK): A22 -= L21(:,k) * L21(:,k)' for k=0..7
    float32x4_t l21_col_a, l21_col_b, broad;

    for (int k = 0; k < 8; ++k) {
        l21_col_a = vld1q_f32(L + k*16 + 8);
        l21_col_b = vld1q_f32(L + k*16 + 12);

        // Update each column of A22
        // Col 0: broadcast L21[0,k] and subtract
        broad = vdupq_n_f32(vgetq_lane_f32(l21_col_a, 0));
        l0a = vfmsq_f32(l0a, l21_col_a, broad);
        l0b = vfmsq_f32(l0b, l21_col_b, broad);

        // Col 1: broadcast L21[1,k]
        broad = vdupq_n_f32(vgetq_lane_f32(l21_col_a, 1));
        l1a = vfmsq_f32(l1a, l21_col_a, broad);
        l1b = vfmsq_f32(l1b, l21_col_b, broad);

        // Col 2: broadcast L21[2,k]
        broad = vdupq_n_f32(vgetq_lane_f32(l21_col_a, 2));
        l2a = vfmsq_f32(l2a, l21_col_a, broad);
        l2b = vfmsq_f32(l2b, l21_col_b, broad);

        // Col 3: broadcast L21[3,k]
        broad = vdupq_n_f32(vgetq_lane_f32(l21_col_a, 3));
        l3a = vfmsq_f32(l3a, l21_col_a, broad);
        l3b = vfmsq_f32(l3b, l21_col_b, broad);

        // Col 4: broadcast L21[4,k]
        broad = vdupq_n_f32(vgetq_lane_f32(l21_col_b, 0));
        l4a = vfmsq_f32(l4a, l21_col_a, broad);
        l4b = vfmsq_f32(l4b, l21_col_b, broad);

        // Col 5: broadcast L21[5,k]
        broad = vdupq_n_f32(vgetq_lane_f32(l21_col_b, 1));
        l5a = vfmsq_f32(l5a, l21_col_a, broad);
        l5b = vfmsq_f32(l5b, l21_col_b, broad);

        // Col 6: broadcast L21[6,k]
        broad = vdupq_n_f32(vgetq_lane_f32(l21_col_b, 2));
        l6a = vfmsq_f32(l6a, l21_col_a, broad);
        l6b = vfmsq_f32(l6b, l21_col_b, broad);

        // Col 7: broadcast L21[7,k]
        broad = vdupq_n_f32(vgetq_lane_f32(l21_col_b, 3));
        l7a = vfmsq_f32(l7a, l21_col_a, broad);
        l7b = vfmsq_f32(l7b, l21_col_b, broad);
    }

    // Internal Cholesky for L22 (standard 8x8 right-looking on l0..l7)
    // Col 0
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l0a, 0));
    diag_vec = vdupq_n_f32(diag_val);
    l0a = vmulq_f32(l0a, diag_vec);
    l0b = vmulq_f32(l0b, diag_vec);
    masked_store8_lower_f32(L + 8*16 + 8, L + 8*16 + 12, l0a, l0b, 0, idx_lo, idx_hi);
    L[8*16 + 8] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l0a, 1));
    l1a = vfmsq_f32(l1a, l0a, scale); l1b = vfmsq_f32(l1b, l0b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l0a, 2));
    l2a = vfmsq_f32(l2a, l0a, scale); l2b = vfmsq_f32(l2b, l0b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l0a, 3));
    l3a = vfmsq_f32(l3a, l0a, scale); l3b = vfmsq_f32(l3b, l0b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l0b, 0));
    l4a = vfmsq_f32(l4a, l0a, scale); l4b = vfmsq_f32(l4b, l0b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l0b, 1));
    l5a = vfmsq_f32(l5a, l0a, scale); l5b = vfmsq_f32(l5b, l0b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l0b, 2));
    l6a = vfmsq_f32(l6a, l0a, scale); l6b = vfmsq_f32(l6b, l0b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l0b, 3));
    l7a = vfmsq_f32(l7a, l0a, scale); l7b = vfmsq_f32(l7b, l0b, scale);

    // Col 1
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l1a, 1));
    diag_vec = vdupq_n_f32(diag_val);
    l1a = vmulq_f32(l1a, diag_vec);
    l1b = vmulq_f32(l1b, diag_vec);
    masked_store8_lower_f32(L + 9*16 + 8, L + 9*16 + 12, l1a, l1b, 1, idx_lo, idx_hi);
    L[9*16 + 9] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l1a, 2));
    l2a = vfmsq_f32(l2a, l1a, scale); l2b = vfmsq_f32(l2b, l1b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l1a, 3));
    l3a = vfmsq_f32(l3a, l1a, scale); l3b = vfmsq_f32(l3b, l1b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l1b, 0));
    l4a = vfmsq_f32(l4a, l1a, scale); l4b = vfmsq_f32(l4b, l1b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l1b, 1));
    l5a = vfmsq_f32(l5a, l1a, scale); l5b = vfmsq_f32(l5b, l1b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l1b, 2));
    l6a = vfmsq_f32(l6a, l1a, scale); l6b = vfmsq_f32(l6b, l1b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l1b, 3));
    l7a = vfmsq_f32(l7a, l1a, scale); l7b = vfmsq_f32(l7b, l1b, scale);

    // Col 2
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l2a, 2));
    diag_vec = vdupq_n_f32(diag_val);
    l2a = vmulq_f32(l2a, diag_vec);
    l2b = vmulq_f32(l2b, diag_vec);
    masked_store8_lower_f32(L + 10*16 + 8, L + 10*16 + 12, l2a, l2b, 2, idx_lo, idx_hi);
    L[10*16 + 10] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l2a, 3));
    l3a = vfmsq_f32(l3a, l2a, scale); l3b = vfmsq_f32(l3b, l2b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l2b, 0));
    l4a = vfmsq_f32(l4a, l2a, scale); l4b = vfmsq_f32(l4b, l2b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l2b, 1));
    l5a = vfmsq_f32(l5a, l2a, scale); l5b = vfmsq_f32(l5b, l2b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l2b, 2));
    l6a = vfmsq_f32(l6a, l2a, scale); l6b = vfmsq_f32(l6b, l2b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l2b, 3));
    l7a = vfmsq_f32(l7a, l2a, scale); l7b = vfmsq_f32(l7b, l2b, scale);

    // Col 3
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l3a, 3));
    diag_vec = vdupq_n_f32(diag_val);
    l3a = vmulq_f32(l3a, diag_vec);
    l3b = vmulq_f32(l3b, diag_vec);
    masked_store8_lower_f32(L + 11*16 + 8, L + 11*16 + 12, l3a, l3b, 3, idx_lo, idx_hi);
    L[11*16 + 11] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l3b, 0));
    l4a = vfmsq_f32(l4a, l3a, scale); l4b = vfmsq_f32(l4b, l3b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l3b, 1));
    l5a = vfmsq_f32(l5a, l3a, scale); l5b = vfmsq_f32(l5b, l3b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l3b, 2));
    l6a = vfmsq_f32(l6a, l3a, scale); l6b = vfmsq_f32(l6b, l3b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l3b, 3));
    l7a = vfmsq_f32(l7a, l3a, scale); l7b = vfmsq_f32(l7b, l3b, scale);

    // Col 4
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l4b, 0));
    diag_vec = vdupq_n_f32(diag_val);
    l4a = vmulq_f32(l4a, diag_vec);
    l4b = vmulq_f32(l4b, diag_vec);
    masked_store8_lower_f32(L + 12*16 + 8, L + 12*16 + 12, l4a, l4b, 4, idx_lo, idx_hi);
    L[12*16 + 12] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l4b, 1));
    l5a = vfmsq_f32(l5a, l4a, scale); l5b = vfmsq_f32(l5b, l4b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l4b, 2));
    l6a = vfmsq_f32(l6a, l4a, scale); l6b = vfmsq_f32(l6b, l4b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l4b, 3));
    l7a = vfmsq_f32(l7a, l4a, scale); l7b = vfmsq_f32(l7b, l4b, scale);

    // Col 5
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l5b, 1));
    diag_vec = vdupq_n_f32(diag_val);
    l5a = vmulq_f32(l5a, diag_vec);
    l5b = vmulq_f32(l5b, diag_vec);
    masked_store8_lower_f32(L + 13*16 + 8, L + 13*16 + 12, l5a, l5b, 5, idx_lo, idx_hi);
    L[13*16 + 13] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l5b, 2));
    l6a = vfmsq_f32(l6a, l5a, scale); l6b = vfmsq_f32(l6b, l5b, scale);
    scale = vdupq_n_f32(vgetq_lane_f32(l5b, 3));
    l7a = vfmsq_f32(l7a, l5a, scale); l7b = vfmsq_f32(l7b, l5b, scale);

    // Col 6
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l6b, 2));
    diag_vec = vdupq_n_f32(diag_val);
    l6a = vmulq_f32(l6a, diag_vec);
    l6b = vmulq_f32(l6b, diag_vec);
    masked_store8_lower_f32(L + 14*16 + 8, L + 14*16 + 12, l6a, l6b, 6, idx_lo, idx_hi);
    L[14*16 + 14] = diag_val;

    scale = vdupq_n_f32(vgetq_lane_f32(l6b, 3));
    l7a = vfmsq_f32(l7a, l6a, scale); l7b = vfmsq_f32(l7b, l6b, scale);

    // Col 7
    diag_val = 1.0f / sqrtf(vgetq_lane_f32(l7b, 3));
    diag_vec = vdupq_n_f32(diag_val);
    l7a = vmulq_f32(l7a, diag_vec);
    l7b = vmulq_f32(l7b, diag_vec);
    masked_store8_lower_f32(L + 15*16 + 8, L + 15*16 + 12, l7a, l7b, 7, idx_lo, idx_hi);
    L[15*16 + 15] = diag_val;
}

void d_cholesky_blocked_8x8(f64* L, f64* P) {
    // Blocked 8x8 Cholesky:
    // [A11  A21^T] = [L11   0 ][L11^T  L21^T]
    // [A21   A22 ]   [L21  L22][  0      L22^T]
    // with 4x4 blocks and inverse-diagonal convention on L11/L22.
    f64 a11[4][4];
    f64 a21[4][4];
    f64 a22[4][4];

    // Load A11 and A21 from first 4 columns.
    for (u64 c = 0; c < 4; ++c) {
        u64 base = c << 3; // c * 8
        a11[0][c] = P[base + 0];
        a11[1][c] = P[base + 1];
        a11[2][c] = P[base + 2];
        a11[3][c] = P[base + 3];
        a21[0][c] = P[base + 4];
        a21[1][c] = P[base + 5];
        a21[2][c] = P[base + 6];
        a21[3][c] = P[base + 7];
    }

    // Load A22 from columns 4..7, rows 4..7.
    for (u64 c = 0; c < 4; ++c) {
        u64 base = (c + 4) << 3; // (c+4) * 8
        a22[0][c] = P[base + 4];
        a22[1][c] = P[base + 5];
        a22[2][c] = P[base + 6];
        a22[3][c] = P[base + 7];
    }

    // 1) Cholesky on A11 -> L11 (inverse diagonal stored on diag).
    for (u64 j = 0; j < 4; ++j) {
        for (u64 k = 0; k < j; ++k) {
            f64 ljk = a11[j][k];
            for (u64 i = j; i < 4; ++i) a11[i][j] -= a11[i][k] * ljk;
        }
        f64 invd = 1.0 / sqrt(a11[j][j]);
        a11[j][j] = invd;
        for (u64 i = j + 1; i < 4; ++i) a11[i][j] *= invd;
    }

    // 2) TRSM: L21 = A21 * L11^{-T}.
    for (u64 j = 0; j < 4; ++j) {
        for (u64 k = 0; k < j; ++k) {
            f64 ljk = a11[j][k];
            for (u64 i = 0; i < 4; ++i) a21[i][j] -= a21[i][k] * ljk;
        }
        f64 invd = a11[j][j];
        for (u64 i = 0; i < 4; ++i) a21[i][j] *= invd;
    }

    // 3) Schur complement: A22 -= L21 * L21^T (lower triangle only).
    for (u64 j = 0; j < 4; ++j) {
        for (u64 i = j; i < 4; ++i) {
            f64 v = a22[i][j];
            v -= a21[i][0] * a21[j][0];
            v -= a21[i][1] * a21[j][1];
            v -= a21[i][2] * a21[j][2];
            v -= a21[i][3] * a21[j][3];
            a22[i][j] = v;
        }
    }

    // 4) Cholesky on updated A22 -> L22 (inverse diagonal stored on diag).
    for (u64 j = 0; j < 4; ++j) {
        for (u64 k = 0; k < j; ++k) {
            f64 ljk = a22[j][k];
            for (u64 i = j; i < 4; ++i) a22[i][j] -= a22[i][k] * ljk;
        }
        f64 invd = 1.0 / sqrt(a22[j][j]);
        a22[j][j] = invd;
        for (u64 i = j + 1; i < 4; ++i) a22[i][j] *= invd;
    }

    // Store [L11; L21] into columns 0..3.
    for (u64 c = 0; c < 4; ++c) {
        u64 base = c << 3;
        L[base + 0] = (0 >= c) ? a11[0][c] : 0.0;
        L[base + 1] = (1 >= c) ? a11[1][c] : 0.0;
        L[base + 2] = (2 >= c) ? a11[2][c] : 0.0;
        L[base + 3] = (3 >= c) ? a11[3][c] : 0.0;
        L[base + 4] = a21[0][c];
        L[base + 5] = a21[1][c];
        L[base + 6] = a21[2][c];
        L[base + 7] = a21[3][c];
    }

    // Store L22 into columns 4..7. Top half is structurally zero.
    for (u64 c = 0; c < 4; ++c) {
        u64 base = (c + 4) << 3;
        L[base + 0] = 0.0;
        L[base + 1] = 0.0;
        L[base + 2] = 0.0;
        L[base + 3] = 0.0;
        L[base + 4] = (0 >= c) ? a22[0][c] : 0.0;
        L[base + 5] = (1 >= c) ? a22[1][c] : 0.0;
        L[base + 6] = (2 >= c) ? a22[2][c] : 0.0;
        L[base + 7] = (3 >= c) ? a22[3][c] : 0.0;
    }
}

static inline float32x4_t fmsq_n_f32(float32x4_t acc, float32x4_t x, f32 a) {
    return vfmsq_f32(acc, x, vdupq_n_f32(a));
}

static inline float64x2_t fmsq_n_f64(float64x2_t acc, float64x2_t x, f64 a) {
    return vfmsq_f64(acc, x, vdupq_n_f64(a));
}

static void s_solve_edge_panel_th16_r4(f32* L_diag, f32* P_edge, f32* L_edge) {
    float32x4_t x[16];

    for (u64 j = 0; j < 16; ++j) {
        float32x4_t acc = vld1q_f32(P_edge + j * 16);
        for (u64 k = 0; k < j; ++k) {
            acc = fmsq_n_f32(acc, x[k], L_diag[k * 16 + j]);
        }
        x[j] = vmulq_n_f32(acc, L_diag[j * 16 + j]);
        vst1q_f32(L_edge + j * 16, x[j]);
    }
}

static void s_solve_edge_panel_th16_r8(f32* L_diag, f32* P_edge, f32* L_edge) {
    float32x4_t x0[16];
    float32x4_t x1[16];

    for (u64 j = 0; j < 16; ++j) {
        float32x4_t acc0 = vld1q_f32(P_edge + j * 16);
        float32x4_t acc1 = vld1q_f32(P_edge + j * 16 + 4);
        for (u64 k = 0; k < j; ++k) {
            f32 diag = L_diag[k * 16 + j];
            acc0 = fmsq_n_f32(acc0, x0[k], diag);
            acc1 = fmsq_n_f32(acc1, x1[k], diag);
        }
        f32 inv_diag = L_diag[j * 16 + j];
        x0[j] = vmulq_n_f32(acc0, inv_diag);
        x1[j] = vmulq_n_f32(acc1, inv_diag);
        vst1q_f32(L_edge + j * 16, x0[j]);
        vst1q_f32(L_edge + j * 16 + 4, x1[j]);
    }
}

static void s_solve_edge_panel_th16_r12(f32* L_diag, f32* P_edge, f32* L_edge) {
    float32x4_t x0[16];
    float32x4_t x1[16];
    float32x4_t x2[16];

    for (u64 j = 0; j < 16; ++j) {
        float32x4_t acc0 = vld1q_f32(P_edge + j * 16);
        float32x4_t acc1 = vld1q_f32(P_edge + j * 16 + 4);
        float32x4_t acc2 = vld1q_f32(P_edge + j * 16 + 8);
        for (u64 k = 0; k < j; ++k) {
            f32 diag = L_diag[k * 16 + j];
            acc0 = fmsq_n_f32(acc0, x0[k], diag);
            acc1 = fmsq_n_f32(acc1, x1[k], diag);
            acc2 = fmsq_n_f32(acc2, x2[k], diag);
        }
        f32 inv_diag = L_diag[j * 16 + j];
        x0[j] = vmulq_n_f32(acc0, inv_diag);
        x1[j] = vmulq_n_f32(acc1, inv_diag);
        x2[j] = vmulq_n_f32(acc2, inv_diag);
        vst1q_f32(L_edge + j * 16, x0[j]);
        vst1q_f32(L_edge + j * 16 + 4, x1[j]);
        vst1q_f32(L_edge + j * 16 + 8, x2[j]);
    }
}

void s_cholesky_solve_edge_panel_th16(f32* L_diag, f32* P_edge, f32* L_edge, u64 edge_rows, u64 TS) {
    if (edge_rows <= 4) {
        s_solve_edge_panel_th16_r4(L_diag, P_edge, L_edge);
    } else if (edge_rows <= 8) {
        s_solve_edge_panel_th16_r8(L_diag, P_edge, L_edge);
    } else if (edge_rows <= 12) {
        s_solve_edge_panel_th16_r12(L_diag, P_edge, L_edge);
    } else {
        for (u64 c = 0; c < 16; ++c) {
            for (u64 r = edge_rows; r < 16; ++r) {
                P_edge[c * 16 + r] = 0.0f;
            }
        }
        s_trsm_right_lower_t_16x16_th16(L_diag, P_edge, L_edge, 1, TS);
    }
}

void s_cholesky_update_edge_trailing_th16(f32* L, f32* P, u64 n, u64 panel0, u64 trailing0, u64 edge0, u64 edge_rows) {
    u64 tile_stride = 16 * n;
    u64 edge_base = (edge0 >> 4) * tile_stride;
    u64 col = trailing0;
    u64 col_end = edge0 + edge_rows;

    for (; col + 4 <= col_end; col += 4) {
        u64 col_tile_base = (col >> 4) * tile_stride;
        u64 col_rem = col & 15;
        for (u64 r = 0; r < edge_rows; r += 4) {
            float32x4_t acc0 = vld1q_f32(P + edge_base + (col + 0) * 16 + r);
            float32x4_t acc1 = vld1q_f32(P + edge_base + (col + 1) * 16 + r);
            float32x4_t acc2 = vld1q_f32(P + edge_base + (col + 2) * 16 + r);
            float32x4_t acc3 = vld1q_f32(P + edge_base + (col + 3) * 16 + r);

            for (u64 k = 0; k < 16; ++k) {
                float32x4_t l_rows = vld1q_f32(L + edge_base + (panel0 + k) * 16 + r);
                float32x4_t l_cols = vld1q_f32(L + col_tile_base + (panel0 + k) * 16 + col_rem);
                acc0 = fmsq_n_f32(acc0, l_rows, vgetq_lane_f32(l_cols, 0));
                acc1 = fmsq_n_f32(acc1, l_rows, vgetq_lane_f32(l_cols, 1));
                acc2 = fmsq_n_f32(acc2, l_rows, vgetq_lane_f32(l_cols, 2));
                acc3 = fmsq_n_f32(acc3, l_rows, vgetq_lane_f32(l_cols, 3));
            }

            vst1q_f32(P + edge_base + (col + 0) * 16 + r, acc0);
            vst1q_f32(P + edge_base + (col + 1) * 16 + r, acc1);
            vst1q_f32(P + edge_base + (col + 2) * 16 + r, acc2);
            vst1q_f32(P + edge_base + (col + 3) * 16 + r, acc3);
        }
    }

    for (; col < col_end; ++col) {
        u64 col_panel_base = (col >> 4) * tile_stride + panel0 * 16 + (col & 15);
        for (u64 r = 0; r < edge_rows; r += 4) {
            float32x4_t acc = vld1q_f32(P + edge_base + col * 16 + r);
            u64 row_panel_base = edge_base + panel0 * 16 + r;
            for (u64 k = 0; k < 16; ++k) {
                acc = fmsq_n_f32(acc, vld1q_f32(L + row_panel_base + k * 16), L[col_panel_base + k * 16]);
            }
            vst1q_f32(P + edge_base + col * 16 + r, acc);
        }
    }
}

static void s_solve_edge_panel_th8_r4(f32* L_diag, f32* P_edge, f32* L_edge) {
    float32x4_t x[8];

    for (u64 j = 0; j < 8; ++j) {
        float32x4_t acc = vld1q_f32(P_edge + j * 8);
        for (u64 k = 0; k < j; ++k) {
            acc = fmsq_n_f32(acc, x[k], L_diag[k * 8 + j]);
        }
        x[j] = vmulq_n_f32(acc, L_diag[j * 8 + j]);
        vst1q_f32(L_edge + j * 8, x[j]);
    }
}

static void s_solve_edge_panel_th8_r8(f32* L_diag, f32* P_edge, f32* L_edge) {
    float32x4_t x0[8];
    float32x4_t x1[8];

    for (u64 j = 0; j < 8; ++j) {
        float32x4_t acc0 = vld1q_f32(P_edge + j * 8);
        float32x4_t acc1 = vld1q_f32(P_edge + j * 8 + 4);
        for (u64 k = 0; k < j; ++k) {
            f32 diag = L_diag[k * 8 + j];
            acc0 = fmsq_n_f32(acc0, x0[k], diag);
            acc1 = fmsq_n_f32(acc1, x1[k], diag);
        }
        f32 inv_diag = L_diag[j * 8 + j];
        x0[j] = vmulq_n_f32(acc0, inv_diag);
        x1[j] = vmulq_n_f32(acc1, inv_diag);
        vst1q_f32(L_edge + j * 8, x0[j]);
        vst1q_f32(L_edge + j * 8 + 4, x1[j]);
    }
}

void s_cholesky_solve_edge_panel_th8(f32* L_diag, f32* P_edge, f32* L_edge, u64 edge_rows) {
    if (edge_rows <= 4) {
        s_solve_edge_panel_th8_r4(L_diag, P_edge, L_edge);
    } else {
        s_solve_edge_panel_th8_r8(L_diag, P_edge, L_edge);
    }
}

void s_cholesky_update_edge_trailing_th8(f32* L, f32* P, u64 n, u64 panel0, u64 trailing0, u64 edge0, u64 edge_rows) {
    u64 tile_stride = 8 * n;
    u64 edge_base = (edge0 >> 3) * tile_stride;
    u64 col = trailing0;
    u64 col_end = edge0 + edge_rows;
    u64 row_end = (edge_rows + 3) & ~3ULL;

    for (; col + 4 <= col_end; col += 4) {
        u64 col_tile_base = (col >> 3) * tile_stride;
        u64 col_rem = col & 7;
        for (u64 r = 0; r < row_end; r += 4) {
            float32x4_t acc0 = vld1q_f32(P + edge_base + (col + 0) * 8 + r);
            float32x4_t acc1 = vld1q_f32(P + edge_base + (col + 1) * 8 + r);
            float32x4_t acc2 = vld1q_f32(P + edge_base + (col + 2) * 8 + r);
            float32x4_t acc3 = vld1q_f32(P + edge_base + (col + 3) * 8 + r);

            for (u64 k = 0; k < 8; ++k) {
                float32x4_t l_rows = vld1q_f32(L + edge_base + (panel0 + k) * 8 + r);
                float32x4_t l_cols = vld1q_f32(L + col_tile_base + (panel0 + k) * 8 + col_rem);
                acc0 = fmsq_n_f32(acc0, l_rows, vgetq_lane_f32(l_cols, 0));
                acc1 = fmsq_n_f32(acc1, l_rows, vgetq_lane_f32(l_cols, 1));
                acc2 = fmsq_n_f32(acc2, l_rows, vgetq_lane_f32(l_cols, 2));
                acc3 = fmsq_n_f32(acc3, l_rows, vgetq_lane_f32(l_cols, 3));
            }

            vst1q_f32(P + edge_base + (col + 0) * 8 + r, acc0);
            vst1q_f32(P + edge_base + (col + 1) * 8 + r, acc1);
            vst1q_f32(P + edge_base + (col + 2) * 8 + r, acc2);
            vst1q_f32(P + edge_base + (col + 3) * 8 + r, acc3);
        }
    }

    for (; col < col_end; ++col) {
        u64 col_panel_base = (col >> 3) * tile_stride + panel0 * 8 + (col & 7);
        for (u64 r = 0; r < row_end; r += 4) {
            float32x4_t acc = vld1q_f32(P + edge_base + col * 8 + r);
            u64 row_panel_base = edge_base + panel0 * 8 + r;
            for (u64 k = 0; k < 8; ++k) {
                acc = fmsq_n_f32(acc, vld1q_f32(L + row_panel_base + k * 8), L[col_panel_base + k * 8]);
            }
            vst1q_f32(P + edge_base + col * 8 + r, acc);
        }
    }
}

static void d_solve_edge_panel_th8_r2(f64* L_diag, f64* P_edge, f64* L_edge) {
    float64x2_t x[8];

    for (u64 j = 0; j < 8; ++j) {
        float64x2_t acc = vld1q_f64(P_edge + j * 8);
        for (u64 k = 0; k < j; ++k) {
            acc = fmsq_n_f64(acc, x[k], L_diag[k * 8 + j]);
        }
        x[j] = vmulq_n_f64(acc, L_diag[j * 8 + j]);
        vst1q_f64(L_edge + j * 8, x[j]);
    }
}

static void d_solve_edge_panel_th8_r4(f64* L_diag, f64* P_edge, f64* L_edge) {
    float64x2_t x0[8];
    float64x2_t x1[8];

    for (u64 j = 0; j < 8; ++j) {
        float64x2_t acc0 = vld1q_f64(P_edge + j * 8);
        float64x2_t acc1 = vld1q_f64(P_edge + j * 8 + 2);
        for (u64 k = 0; k < j; ++k) {
            f64 diag = L_diag[k * 8 + j];
            acc0 = fmsq_n_f64(acc0, x0[k], diag);
            acc1 = fmsq_n_f64(acc1, x1[k], diag);
        }
        f64 inv_diag = L_diag[j * 8 + j];
        x0[j] = vmulq_n_f64(acc0, inv_diag);
        x1[j] = vmulq_n_f64(acc1, inv_diag);
        vst1q_f64(L_edge + j * 8, x0[j]);
        vst1q_f64(L_edge + j * 8 + 2, x1[j]);
    }
}

static void d_solve_edge_panel_th8_r6(f64* L_diag, f64* P_edge, f64* L_edge) {
    float64x2_t x0[8];
    float64x2_t x1[8];
    float64x2_t x2[8];

    for (u64 j = 0; j < 8; ++j) {
        float64x2_t acc0 = vld1q_f64(P_edge + j * 8);
        float64x2_t acc1 = vld1q_f64(P_edge + j * 8 + 2);
        float64x2_t acc2 = vld1q_f64(P_edge + j * 8 + 4);
        for (u64 k = 0; k < j; ++k) {
            f64 diag = L_diag[k * 8 + j];
            acc0 = fmsq_n_f64(acc0, x0[k], diag);
            acc1 = fmsq_n_f64(acc1, x1[k], diag);
            acc2 = fmsq_n_f64(acc2, x2[k], diag);
        }
        f64 inv_diag = L_diag[j * 8 + j];
        x0[j] = vmulq_n_f64(acc0, inv_diag);
        x1[j] = vmulq_n_f64(acc1, inv_diag);
        x2[j] = vmulq_n_f64(acc2, inv_diag);
        vst1q_f64(L_edge + j * 8, x0[j]);
        vst1q_f64(L_edge + j * 8 + 2, x1[j]);
        vst1q_f64(L_edge + j * 8 + 4, x2[j]);
    }
}

static void d_solve_edge_panel_th8_r8(f64* L_diag, f64* P_edge, f64* L_edge) {
    float64x2_t x0[8];
    float64x2_t x1[8];
    float64x2_t x2[8];
    float64x2_t x3[8];

    for (u64 j = 0; j < 8; ++j) {
        float64x2_t acc0 = vld1q_f64(P_edge + j * 8);
        float64x2_t acc1 = vld1q_f64(P_edge + j * 8 + 2);
        float64x2_t acc2 = vld1q_f64(P_edge + j * 8 + 4);
        float64x2_t acc3 = vld1q_f64(P_edge + j * 8 + 6);
        for (u64 k = 0; k < j; ++k) {
            f64 diag = L_diag[k * 8 + j];
            acc0 = fmsq_n_f64(acc0, x0[k], diag);
            acc1 = fmsq_n_f64(acc1, x1[k], diag);
            acc2 = fmsq_n_f64(acc2, x2[k], diag);
            acc3 = fmsq_n_f64(acc3, x3[k], diag);
        }
        f64 inv_diag = L_diag[j * 8 + j];
        x0[j] = vmulq_n_f64(acc0, inv_diag);
        x1[j] = vmulq_n_f64(acc1, inv_diag);
        x2[j] = vmulq_n_f64(acc2, inv_diag);
        x3[j] = vmulq_n_f64(acc3, inv_diag);
        vst1q_f64(L_edge + j * 8, x0[j]);
        vst1q_f64(L_edge + j * 8 + 2, x1[j]);
        vst1q_f64(L_edge + j * 8 + 4, x2[j]);
        vst1q_f64(L_edge + j * 8 + 6, x3[j]);
    }
}

void d_cholesky_solve_edge_panel_th8(f64* L_diag, f64* P_edge, f64* L_edge, u64 edge_rows) {
    if (edge_rows <= 2) {
        d_solve_edge_panel_th8_r2(L_diag, P_edge, L_edge);
    } else if (edge_rows <= 4) {
        d_solve_edge_panel_th8_r4(L_diag, P_edge, L_edge);
    } else if (edge_rows <= 6) {
        d_solve_edge_panel_th8_r6(L_diag, P_edge, L_edge);
    } else {
        d_solve_edge_panel_th8_r8(L_diag, P_edge, L_edge);
    }
}

void d_cholesky_update_edge_trailing_th8(f64* L, f64* P, u64 n, u64 panel0, u64 trailing0, u64 edge0, u64 edge_rows) {
    u64 tile_stride = 8 * n;
    u64 edge_base = (edge0 >> 3) * tile_stride;
    u64 col = trailing0;
    u64 col_end = edge0 + edge_rows;
    u64 row_end = (edge_rows + 1) & ~1ULL;

    for (; col + 4 <= col_end; col += 4) {
        u64 col_tile_base = (col >> 3) * tile_stride;
        u64 col_rem = col & 7;
        for (u64 r = 0; r < row_end; r += 2) {
            float64x2_t acc0 = vld1q_f64(P + edge_base + (col + 0) * 8 + r);
            float64x2_t acc1 = vld1q_f64(P + edge_base + (col + 1) * 8 + r);
            float64x2_t acc2 = vld1q_f64(P + edge_base + (col + 2) * 8 + r);
            float64x2_t acc3 = vld1q_f64(P + edge_base + (col + 3) * 8 + r);

            for (u64 k = 0; k < 8; ++k) {
                float64x2_t l_rows = vld1q_f64(L + edge_base + (panel0 + k) * 8 + r);
                float64x2_t l_cols01 = vld1q_f64(L + col_tile_base + (panel0 + k) * 8 + col_rem);
                float64x2_t l_cols23 = vld1q_f64(L + col_tile_base + (panel0 + k) * 8 + col_rem + 2);
                acc0 = fmsq_n_f64(acc0, l_rows, vgetq_lane_f64(l_cols01, 0));
                acc1 = fmsq_n_f64(acc1, l_rows, vgetq_lane_f64(l_cols01, 1));
                acc2 = fmsq_n_f64(acc2, l_rows, vgetq_lane_f64(l_cols23, 0));
                acc3 = fmsq_n_f64(acc3, l_rows, vgetq_lane_f64(l_cols23, 1));
            }

            vst1q_f64(P + edge_base + (col + 0) * 8 + r, acc0);
            vst1q_f64(P + edge_base + (col + 1) * 8 + r, acc1);
            vst1q_f64(P + edge_base + (col + 2) * 8 + r, acc2);
            vst1q_f64(P + edge_base + (col + 3) * 8 + r, acc3);
        }
    }

    for (; col + 2 <= col_end; col += 2) {
        u64 col_tile_base = (col >> 3) * tile_stride;
        u64 col_rem = col & 7;
        for (u64 r = 0; r < row_end; r += 2) {
            float64x2_t acc0 = vld1q_f64(P + edge_base + (col + 0) * 8 + r);
            float64x2_t acc1 = vld1q_f64(P + edge_base + (col + 1) * 8 + r);

            for (u64 k = 0; k < 8; ++k) {
                float64x2_t l_rows = vld1q_f64(L + edge_base + (panel0 + k) * 8 + r);
                float64x2_t l_cols = vld1q_f64(L + col_tile_base + (panel0 + k) * 8 + col_rem);
                acc0 = fmsq_n_f64(acc0, l_rows, vgetq_lane_f64(l_cols, 0));
                acc1 = fmsq_n_f64(acc1, l_rows, vgetq_lane_f64(l_cols, 1));
            }

            vst1q_f64(P + edge_base + (col + 0) * 8 + r, acc0);
            vst1q_f64(P + edge_base + (col + 1) * 8 + r, acc1);
        }
    }

    for (; col < col_end; ++col) {
        u64 col_panel_base = (col >> 3) * tile_stride + panel0 * 8 + (col & 7);
        for (u64 r = 0; r < row_end; r += 2) {
            float64x2_t acc = vld1q_f64(P + edge_base + col * 8 + r);
            u64 row_panel_base = edge_base + panel0 * 8 + r;
            for (u64 k = 0; k < 8; ++k) {
                acc = fmsq_n_f64(acc, vld1q_f64(L + row_panel_base + k * 8), L[col_panel_base + k * 8]);
            }
            vst1q_f64(P + edge_base + col * 8 + r, acc);
        }
    }
}
