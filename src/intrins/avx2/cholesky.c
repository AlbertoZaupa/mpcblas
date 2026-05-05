#include <defs.h>
#include <immintrin.h>
#include <math.h>

extern void s_trsm_right_lower_t_16x16_th16(f32* L_diag, f32* P_panel, f32* L_panel, u64 nb, u64 TS);

void s_cholesky_blocked_16x16(f32* L, f32* P) {
    // =========================================================================
    // STEP 1: Factorize L11 (Top-Left 8x8) - SIMPLIFIED
    // =========================================================================
    
    // Load Data
    __m256 l0 = _mm256_loadu_ps(P + 0*16);
    __m256 l1 = _mm256_loadu_ps(P + 1*16);
    __m256 l2 = _mm256_loadu_ps(P + 2*16);
    __m256 l3 = _mm256_loadu_ps(P + 3*16);
    __m256 l4 = _mm256_loadu_ps(P + 4*16);
    __m256 l5 = _mm256_loadu_ps(P + 5*16);
    __m256 l6 = _mm256_loadu_ps(P + 6*16);
    __m256 l7 = _mm256_loadu_ps(P + 7*16);

    __m256 diag_vec, scale;
    f32 diag_val;

    // Helpers for Mask Generation [0, 1, 2, 3, 4, 5, 6, 7]
    const __m256i idx_vec = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i mask_thresh, mask;

    // --- Column 0 ---
    diag_val = 1.0f / sqrtf(((f32*)&l0)[0]);
    diag_vec = _mm256_set1_ps(diag_val);
    l0 = _mm256_mul_ps(l0, diag_vec);

    mask_thresh = _mm256_set1_epi32(-1);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 0*16, mask, l0);
    L[0*16 + 0] = diag_val;           // Store Inverse Diagonal (Standard convention in your ref)

    // Update 1..7
    scale = _mm256_set1_ps(((f32*)&l0)[1]); l1 = _mm256_fnmadd_ps(l0, scale, l1);
    scale = _mm256_set1_ps(((f32*)&l0)[2]); l2 = _mm256_fnmadd_ps(l0, scale, l2);
    scale = _mm256_set1_ps(((f32*)&l0)[3]); l3 = _mm256_fnmadd_ps(l0, scale, l3);
    scale = _mm256_set1_ps(((f32*)&l0)[4]); l4 = _mm256_fnmadd_ps(l0, scale, l4);
    scale = _mm256_set1_ps(((f32*)&l0)[5]); l5 = _mm256_fnmadd_ps(l0, scale, l5);
    scale = _mm256_set1_ps(((f32*)&l0)[6]); l6 = _mm256_fnmadd_ps(l0, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l0)[7]); l7 = _mm256_fnmadd_ps(l0, scale, l7);

    // --- Column 1 ---
    diag_val = 1.0f / sqrtf(((f32*)&l1)[1]);
    diag_vec = _mm256_set1_ps(diag_val);
    l1 = _mm256_mul_ps(l1, diag_vec);
    
    // Masked Store: Only write indices > 0 (Rows 1-7)
    // The upper element (Row 0) is skipped, preserving the 0.0 in memory.
    mask_thresh = _mm256_set1_epi32(0);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 1*16, mask, l1); 
    L[1*16 + 1] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l1)[2]); l2 = _mm256_fnmadd_ps(l1, scale, l2);
    scale = _mm256_set1_ps(((f32*)&l1)[3]); l3 = _mm256_fnmadd_ps(l1, scale, l3);
    scale = _mm256_set1_ps(((f32*)&l1)[4]); l4 = _mm256_fnmadd_ps(l1, scale, l4);
    scale = _mm256_set1_ps(((f32*)&l1)[5]); l5 = _mm256_fnmadd_ps(l1, scale, l5);
    scale = _mm256_set1_ps(((f32*)&l1)[6]); l6 = _mm256_fnmadd_ps(l1, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l1)[7]); l7 = _mm256_fnmadd_ps(l1, scale, l7);

    // --- Column 2 ---
    diag_val = 1.0f / sqrtf(((f32*)&l2)[2]);
    diag_vec = _mm256_set1_ps(diag_val);
    l2 = _mm256_mul_ps(l2, diag_vec);

    mask_thresh = _mm256_set1_epi32(1);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 2*16, mask, l2);
    L[2*16 + 2] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l2)[3]); l3 = _mm256_fnmadd_ps(l2, scale, l3);
    scale = _mm256_set1_ps(((f32*)&l2)[4]); l4 = _mm256_fnmadd_ps(l2, scale, l4);
    scale = _mm256_set1_ps(((f32*)&l2)[5]); l5 = _mm256_fnmadd_ps(l2, scale, l5);
    scale = _mm256_set1_ps(((f32*)&l2)[6]); l6 = _mm256_fnmadd_ps(l2, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l2)[7]); l7 = _mm256_fnmadd_ps(l2, scale, l7);

    // --- Column 3 ---
    diag_val = 1.0f / sqrtf(((f32*)&l3)[3]);
    diag_vec = _mm256_set1_ps(diag_val);
    l3 = _mm256_mul_ps(l3, diag_vec);

    mask_thresh = _mm256_set1_epi32(2);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 3*16, mask, l3);
    L[3*16 + 3] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l3)[4]); l4 = _mm256_fnmadd_ps(l3, scale, l4);
    scale = _mm256_set1_ps(((f32*)&l3)[5]); l5 = _mm256_fnmadd_ps(l3, scale, l5);
    scale = _mm256_set1_ps(((f32*)&l3)[6]); l6 = _mm256_fnmadd_ps(l3, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l3)[7]); l7 = _mm256_fnmadd_ps(l3, scale, l7);

    // --- Column 4 ---
    diag_val = 1.0f / sqrtf(((f32*)&l4)[4]);
    diag_vec = _mm256_set1_ps(diag_val);
    l4 = _mm256_mul_ps(l4, diag_vec);

    mask_thresh = _mm256_set1_epi32(3);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 4*16, mask, l4);
    L[4*16 + 4] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l4)[5]); l5 = _mm256_fnmadd_ps(l4, scale, l5);
    scale = _mm256_set1_ps(((f32*)&l4)[6]); l6 = _mm256_fnmadd_ps(l4, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l4)[7]); l7 = _mm256_fnmadd_ps(l4, scale, l7);

    // --- Column 5 ---
    diag_val = 1.0f / sqrtf(((f32*)&l5)[5]);
    diag_vec = _mm256_set1_ps(diag_val);
    l5 = _mm256_mul_ps(l5, diag_vec);

    mask_thresh = _mm256_set1_epi32(4);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 5*16, mask, l5);
    L[5*16 + 5] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l5)[6]); l6 = _mm256_fnmadd_ps(l5, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l5)[7]); l7 = _mm256_fnmadd_ps(l5, scale, l7);

    // --- Column 6 ---
    diag_val = 1.0f / sqrtf(((f32*)&l6)[6]);
    diag_vec = _mm256_set1_ps(diag_val);
    l6 = _mm256_mul_ps(l6, diag_vec);

    mask_thresh = _mm256_set1_epi32(5);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 6*16, mask, l6);
    L[6*16 + 6] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l6)[7]); l7 = _mm256_fnmadd_ps(l6, scale, l7);

    // --- Column 7 ---
    diag_val = 1.0f / sqrtf(((f32*)&l7)[7]);
    diag_vec = _mm256_set1_ps(diag_val);
    l7 = _mm256_mul_ps(l7, diag_vec);

    mask_thresh = _mm256_set1_epi32(6);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 7*16, mask, l7);
    L[7*16 + 7] = diag_val;


    // -------------------------------------------------------------------------
    // STEP 2: Solve L21 (Bottom-Left 8x8) via TRSM
    // -------------------------------------------------------------------------
    // L21 * L11^T = A21  =>  L21 = A21 * L11^-T
    // We compute L21 column by column (Right-Looking TRSM)
    // We recycle l0..l7 to hold L21 columns now.
    
    // -------------------------------------------------------------------------
    // STEP 2: Solve L21 (Bottom-Left 8x8) via TRSM (CORRECTED)
    // -------------------------------------------------------------------------
    // L21 * L11^T = A21  =>  L21 = A21 * L11^-T
    
    // Load A21 (rows 8-15 of cols 0-7)
    l0 = _mm256_loadu_ps(P + 0*16 + 8);
    l1 = _mm256_loadu_ps(P + 1*16 + 8);
    l2 = _mm256_loadu_ps(P + 2*16 + 8);
    l3 = _mm256_loadu_ps(P + 3*16 + 8);
    l4 = _mm256_loadu_ps(P + 4*16 + 8);
    l5 = _mm256_loadu_ps(P + 5*16 + 8);
    l6 = _mm256_loadu_ps(P + 6*16 + 8);
    l7 = _mm256_loadu_ps(P + 7*16 + 8);

    // j=0
    // Scale col 0 by 1/L[0,0]
    scale = _mm256_set1_ps(L[0*16 + 0]); 
    l0 = _mm256_mul_ps(l0, scale);       

    // Update subsequent columns using Col 0
    // Multipliers are L[k, 0] -> Memory: L[0*16 + k]
    scale = _mm256_set1_ps(L[0*16 + 1]); l1 = _mm256_fnmadd_ps(l0, scale, l1);
    scale = _mm256_set1_ps(L[0*16 + 2]); l2 = _mm256_fnmadd_ps(l0, scale, l2);
    scale = _mm256_set1_ps(L[0*16 + 3]); l3 = _mm256_fnmadd_ps(l0, scale, l3);
    scale = _mm256_set1_ps(L[0*16 + 4]); l4 = _mm256_fnmadd_ps(l0, scale, l4);
    scale = _mm256_set1_ps(L[0*16 + 5]); l5 = _mm256_fnmadd_ps(l0, scale, l5);
    scale = _mm256_set1_ps(L[0*16 + 6]); l6 = _mm256_fnmadd_ps(l0, scale, l6);
    scale = _mm256_set1_ps(L[0*16 + 7]); l7 = _mm256_fnmadd_ps(l0, scale, l7);

    // j=1
    scale = _mm256_set1_ps(L[1*16 + 1]); l1 = _mm256_mul_ps(l1, scale);
    
    // Multipliers are L[k, 1] -> Memory: L[1*16 + k]
    scale = _mm256_set1_ps(L[1*16 + 2]); l2 = _mm256_fnmadd_ps(l1, scale, l2);
    scale = _mm256_set1_ps(L[1*16 + 3]); l3 = _mm256_fnmadd_ps(l1, scale, l3);
    scale = _mm256_set1_ps(L[1*16 + 4]); l4 = _mm256_fnmadd_ps(l1, scale, l4);
    scale = _mm256_set1_ps(L[1*16 + 5]); l5 = _mm256_fnmadd_ps(l1, scale, l5);
    scale = _mm256_set1_ps(L[1*16 + 6]); l6 = _mm256_fnmadd_ps(l1, scale, l6);
    scale = _mm256_set1_ps(L[1*16 + 7]); l7 = _mm256_fnmadd_ps(l1, scale, l7);

    // j=2
    scale = _mm256_set1_ps(L[2*16 + 2]); l2 = _mm256_mul_ps(l2, scale);
    
    scale = _mm256_set1_ps(L[2*16 + 3]); l3 = _mm256_fnmadd_ps(l2, scale, l3);
    scale = _mm256_set1_ps(L[2*16 + 4]); l4 = _mm256_fnmadd_ps(l2, scale, l4);
    scale = _mm256_set1_ps(L[2*16 + 5]); l5 = _mm256_fnmadd_ps(l2, scale, l5);
    scale = _mm256_set1_ps(L[2*16 + 6]); l6 = _mm256_fnmadd_ps(l2, scale, l6);
    scale = _mm256_set1_ps(L[2*16 + 7]); l7 = _mm256_fnmadd_ps(l2, scale, l7);

    // j=3
    scale = _mm256_set1_ps(L[3*16 + 3]); l3 = _mm256_mul_ps(l3, scale);
    
    scale = _mm256_set1_ps(L[3*16 + 4]); l4 = _mm256_fnmadd_ps(l3, scale, l4);
    scale = _mm256_set1_ps(L[3*16 + 5]); l5 = _mm256_fnmadd_ps(l3, scale, l5);
    scale = _mm256_set1_ps(L[3*16 + 6]); l6 = _mm256_fnmadd_ps(l3, scale, l6);
    scale = _mm256_set1_ps(L[3*16 + 7]); l7 = _mm256_fnmadd_ps(l3, scale, l7);

    // j=4
    scale = _mm256_set1_ps(L[4*16 + 4]); l4 = _mm256_mul_ps(l4, scale);
    
    scale = _mm256_set1_ps(L[4*16 + 5]); l5 = _mm256_fnmadd_ps(l4, scale, l5);
    scale = _mm256_set1_ps(L[4*16 + 6]); l6 = _mm256_fnmadd_ps(l4, scale, l6);
    scale = _mm256_set1_ps(L[4*16 + 7]); l7 = _mm256_fnmadd_ps(l4, scale, l7);

    // j=5
    scale = _mm256_set1_ps(L[5*16 + 5]); l5 = _mm256_mul_ps(l5, scale);
    
    scale = _mm256_set1_ps(L[5*16 + 6]); l6 = _mm256_fnmadd_ps(l5, scale, l6);
    scale = _mm256_set1_ps(L[5*16 + 7]); l7 = _mm256_fnmadd_ps(l5, scale, l7);

    // j=6
    scale = _mm256_set1_ps(L[6*16 + 6]); l6 = _mm256_mul_ps(l6, scale);
    
    scale = _mm256_set1_ps(L[6*16 + 7]); l7 = _mm256_fnmadd_ps(l6, scale, l7);

    // j=7
    scale = _mm256_set1_ps(L[7*16 + 7]); l7 = _mm256_mul_ps(l7, scale);

    // Store L21
    _mm256_storeu_ps(L + 0*16 + 8, l0);
    _mm256_storeu_ps(L + 1*16 + 8, l1);
    _mm256_storeu_ps(L + 2*16 + 8, l2);
    _mm256_storeu_ps(L + 3*16 + 8, l3);
    _mm256_storeu_ps(L + 4*16 + 8, l4);
    _mm256_storeu_ps(L + 5*16 + 8, l5);
    _mm256_storeu_ps(L + 6*16 + 8, l6);
    _mm256_storeu_ps(L + 7*16 + 8, l7);

    // -------------------------------------------------------------------------
    // STEP 3: Factorize L22 (Bottom-Right 8x8)
    // -------------------------------------------------------------------------
    // A22_updated = A22 - L21 * L21^T
    // We reuse l0..l7 to act as the accumulators for A22
    
    // Load A22 (rows 8-15 of cols 8-15)
    l0 = _mm256_loadu_ps(P + 8*16 + 8);
    l1 = _mm256_loadu_ps(P + 9*16 + 8);
    l2 = _mm256_loadu_ps(P + 10*16 + 8);
    l3 = _mm256_loadu_ps(P + 11*16 + 8);
    l4 = _mm256_loadu_ps(P + 12*16 + 8);
    l5 = _mm256_loadu_ps(P + 13*16 + 8);
    l6 = _mm256_loadu_ps(P + 14*16 + 8);
    l7 = _mm256_loadu_ps(P + 15*16 + 8);

    // External Update (SYRK): A22 -= L21(:,k) * L21(:,k)' for k=0..7
    __m256 l21_col, broad;

    for (int k = 0; k < 8; ++k) {
        l21_col = _mm256_loadu_ps(L + k*16 + 8); 

        // --- Broadcast elements 0, 1, 2, 3 (From Low Lane) ---
        
        // Broadcast L21[0, k] -> Update l0
        broad = _mm256_permute_ps(l21_col, 0x00);         // [0,0,0,0 | 4,4,4,4]
        broad = _mm256_permute2f128_ps(broad, broad, 0x00); // Duplicate Low Lane -> [0,0,0,0 | 0,0,0,0]
        l0 = _mm256_fnmadd_ps(l21_col, broad, l0);

        // Broadcast L21[1, k] -> Update l1
        broad = _mm256_permute_ps(l21_col, 0x55);         // [1,1,1,1 | 5,5,5,5]
        broad = _mm256_permute2f128_ps(broad, broad, 0x00); 
        l1 = _mm256_fnmadd_ps(l21_col, broad, l1);

        // Broadcast L21[2, k] -> Update l2
        broad = _mm256_permute_ps(l21_col, 0xAA);         // [2,2,2,2 | 6,6,6,6]
        broad = _mm256_permute2f128_ps(broad, broad, 0x00); 
        l2 = _mm256_fnmadd_ps(l21_col, broad, l2);

        // Broadcast L21[3, k] -> Update l3
        broad = _mm256_permute_ps(l21_col, 0xFF);         // [3,3,3,3 | 7,7,7,7]
        broad = _mm256_permute2f128_ps(broad, broad, 0x00); 
        l3 = _mm256_fnmadd_ps(l21_col, broad, l3);

        // --- Broadcast elements 4, 5, 6, 7 (From High Lane) ---
        
        // Broadcast L21[4, k] -> Update l4
        broad = _mm256_permute_ps(l21_col, 0x00);         // [0,0,0,0 | 4,4,4,4]
        broad = _mm256_permute2f128_ps(broad, broad, 0x11); // Duplicate High Lane -> [4,4,4,4 | 4,4,4,4]
        l4 = _mm256_fnmadd_ps(l21_col, broad, l4);

        // Broadcast L21[5, k] -> Update l5
        broad = _mm256_permute_ps(l21_col, 0x55);         // [1,1,1,1 | 5,5,5,5]
        broad = _mm256_permute2f128_ps(broad, broad, 0x11); 
        l5 = _mm256_fnmadd_ps(l21_col, broad, l5);

        // Broadcast L21[6, k] -> Update l6
        broad = _mm256_permute_ps(l21_col, 0xAA);         // [2,2,2,2 | 6,6,6,6]
        broad = _mm256_permute2f128_ps(broad, broad, 0x11); 
        l6 = _mm256_fnmadd_ps(l21_col, broad, l6);

        // Broadcast L21[7, k] -> Update l7
        broad = _mm256_permute_ps(l21_col, 0xFF);         // [3,3,3,3 | 7,7,7,7]
        broad = _mm256_permute2f128_ps(broad, broad, 0x11); 
        l7 = _mm256_fnmadd_ps(l21_col, broad, l7);
    }

    // Internal Cholesky for L22 (standard 8x8 right-looking on l0..l7)
    // Same logic as Step 1
    
    // Col 0
    diag_val = 1.0f / sqrtf(((f32*)&l0)[0]);
    diag_vec = _mm256_set1_ps(diag_val);
    l0 = _mm256_mul_ps(l0, diag_vec);
    mask_thresh = _mm256_set1_epi32(-1);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 8*16 + 8, mask, l0);
    ((f32*)(L + 8*16 + 8))[0] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l0)[1]); l1 = _mm256_fnmadd_ps(l0, scale, l1);
    scale = _mm256_set1_ps(((f32*)&l0)[2]); l2 = _mm256_fnmadd_ps(l0, scale, l2);
    scale = _mm256_set1_ps(((f32*)&l0)[3]); l3 = _mm256_fnmadd_ps(l0, scale, l3);
    scale = _mm256_set1_ps(((f32*)&l0)[4]); l4 = _mm256_fnmadd_ps(l0, scale, l4);
    scale = _mm256_set1_ps(((f32*)&l0)[5]); l5 = _mm256_fnmadd_ps(l0, scale, l5);
    scale = _mm256_set1_ps(((f32*)&l0)[6]); l6 = _mm256_fnmadd_ps(l0, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l0)[7]); l7 = _mm256_fnmadd_ps(l0, scale, l7);

    // Col 1
    diag_val = 1.0f / sqrtf(((f32*)&l1)[1]);
    diag_vec = _mm256_set1_ps(diag_val);
    l1 = _mm256_mul_ps(l1, diag_vec);
    mask_thresh = _mm256_set1_epi32(0);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 9*16 + 8, mask, l1);
    ((f32*)(L + 9*16 + 8))[1] = diag_val;
    
    scale = _mm256_set1_ps(((f32*)&l1)[2]); l2 = _mm256_fnmadd_ps(l1, scale, l2);
    scale = _mm256_set1_ps(((f32*)&l1)[3]); l3 = _mm256_fnmadd_ps(l1, scale, l3);
    scale = _mm256_set1_ps(((f32*)&l1)[4]); l4 = _mm256_fnmadd_ps(l1, scale, l4);
    scale = _mm256_set1_ps(((f32*)&l1)[5]); l5 = _mm256_fnmadd_ps(l1, scale, l5);
    scale = _mm256_set1_ps(((f32*)&l1)[6]); l6 = _mm256_fnmadd_ps(l1, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l1)[7]); l7 = _mm256_fnmadd_ps(l1, scale, l7);

    // Col 2
    diag_val = 1.0f / sqrtf(((f32*)&l2)[2]);
    diag_vec = _mm256_set1_ps(diag_val);
    l2 = _mm256_mul_ps(l2, diag_vec);
    mask_thresh = _mm256_set1_epi32(1);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 10*16 + 8, mask, l2);
    ((f32*)(L + 10*16 + 8))[2] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l2)[3]); l3 = _mm256_fnmadd_ps(l2, scale, l3);
    scale = _mm256_set1_ps(((f32*)&l2)[4]); l4 = _mm256_fnmadd_ps(l2, scale, l4);
    scale = _mm256_set1_ps(((f32*)&l2)[5]); l5 = _mm256_fnmadd_ps(l2, scale, l5);
    scale = _mm256_set1_ps(((f32*)&l2)[6]); l6 = _mm256_fnmadd_ps(l2, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l2)[7]); l7 = _mm256_fnmadd_ps(l2, scale, l7);

    // Col 3
    diag_val = 1.0f / sqrtf(((f32*)&l3)[3]);
    diag_vec = _mm256_set1_ps(diag_val);
    l3 = _mm256_mul_ps(l3, diag_vec);
    mask_thresh = _mm256_set1_epi32(2);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 11*16 + 8, mask, l3);
    ((f32*)(L + 11*16 + 8))[3] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l3)[4]); l4 = _mm256_fnmadd_ps(l3, scale, l4);
    scale = _mm256_set1_ps(((f32*)&l3)[5]); l5 = _mm256_fnmadd_ps(l3, scale, l5);
    scale = _mm256_set1_ps(((f32*)&l3)[6]); l6 = _mm256_fnmadd_ps(l3, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l3)[7]); l7 = _mm256_fnmadd_ps(l3, scale, l7);

    // Col 4
    diag_val = 1.0f / sqrtf(((f32*)&l4)[4]);
    diag_vec = _mm256_set1_ps(diag_val);
    l4 = _mm256_mul_ps(l4, diag_vec);
    mask_thresh = _mm256_set1_epi32(3);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 12*16 + 8, mask, l4);
    ((f32*)(L + 12*16 + 8))[4] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l4)[5]); l5 = _mm256_fnmadd_ps(l4, scale, l5);
    scale = _mm256_set1_ps(((f32*)&l4)[6]); l6 = _mm256_fnmadd_ps(l4, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l4)[7]); l7 = _mm256_fnmadd_ps(l4, scale, l7);

    // Col 5
    diag_val = 1.0f / sqrtf(((f32*)&l5)[5]);
    diag_vec = _mm256_set1_ps(diag_val);
    l5 = _mm256_mul_ps(l5, diag_vec);
    mask_thresh = _mm256_set1_epi32(4);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 13*16 + 8, mask, l5);
    ((f32*)(L + 13*16 + 8))[5] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l5)[6]); l6 = _mm256_fnmadd_ps(l5, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l5)[7]); l7 = _mm256_fnmadd_ps(l5, scale, l7);

    // Col 6
    diag_val = 1.0f / sqrtf(((f32*)&l6)[6]);
    diag_vec = _mm256_set1_ps(diag_val);
    l6 = _mm256_mul_ps(l6, diag_vec);
    mask_thresh = _mm256_set1_epi32(5);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 14*16 + 8, mask, l6);
    ((f32*)(L + 14*16 + 8))[6] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l6)[7]); l7 = _mm256_fnmadd_ps(l6, scale, l7);

    // Col 7
    diag_val = 1.0f / sqrtf(((f32*)&l7)[7]);
    diag_vec = _mm256_set1_ps(diag_val);
    l7 = _mm256_mul_ps(l7, diag_vec);
    mask_thresh = _mm256_set1_epi32(6);
    mask = _mm256_cmpgt_epi32(idx_vec, mask_thresh);
    _mm256_maskstore_ps(L + 15*16 + 8, mask, l7);
    ((f32*)(L + 15*16 + 8))[7] = diag_val;
}

void d_cholesky_blocked_8x8(f64* L, f64* P) {
    f64 a11[4][4];
    f64 a21[4][4];
    f64 a22[4][4];

    for (u64 c = 0; c < 4; ++c) {
        u64 base = c << 3;
        a11[0][c] = P[base + 0];
        a11[1][c] = P[base + 1];
        a11[2][c] = P[base + 2];
        a11[3][c] = P[base + 3];
        a21[0][c] = P[base + 4];
        a21[1][c] = P[base + 5];
        a21[2][c] = P[base + 6];
        a21[3][c] = P[base + 7];
    }

    for (u64 c = 0; c < 4; ++c) {
        u64 base = (c + 4) << 3;
        a22[0][c] = P[base + 4];
        a22[1][c] = P[base + 5];
        a22[2][c] = P[base + 6];
        a22[3][c] = P[base + 7];
    }

    for (u64 j = 0; j < 4; ++j) {
        for (u64 k = 0; k < j; ++k) {
            f64 ljk = a11[j][k];
            for (u64 i = j; i < 4; ++i) a11[i][j] -= a11[i][k] * ljk;
        }
        f64 invd = 1.0 / sqrt(a11[j][j]);
        a11[j][j] = invd;
        for (u64 i = j + 1; i < 4; ++i) a11[i][j] *= invd;
    }

    for (u64 j = 0; j < 4; ++j) {
        for (u64 k = 0; k < j; ++k) {
            f64 ljk = a11[j][k];
            for (u64 i = 0; i < 4; ++i) a21[i][j] -= a21[i][k] * ljk;
        }
        f64 invd = a11[j][j];
        for (u64 i = 0; i < 4; ++i) a21[i][j] *= invd;
    }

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

    for (u64 j = 0; j < 4; ++j) {
        for (u64 k = 0; k < j; ++k) {
            f64 ljk = a22[j][k];
            for (u64 i = j; i < 4; ++i) a22[i][j] -= a22[i][k] * ljk;
        }
        f64 invd = 1.0 / sqrt(a22[j][j]);
        a22[j][j] = invd;
        for (u64 i = j + 1; i < 4; ++i) a22[i][j] *= invd;
    }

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

static inline __m128 fms_n_f32(__m128 acc, __m128 x, f32 a) {
    return _mm_sub_ps(acc, _mm_mul_ps(x, _mm_set1_ps(a)));
}

static inline __m128d fms_n_f64(__m128d acc, __m128d x, f64 a) {
    return _mm_sub_pd(acc, _mm_mul_pd(x, _mm_set1_pd(a)));
}

static inline f32 lane_f32(__m128 v, int lane) {
    switch (lane) {
        case 0: return _mm_cvtss_f32(v);
        case 1: return _mm_cvtss_f32(_mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 1, 1, 1)));
        case 2: return _mm_cvtss_f32(_mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 2, 2, 2)));
        default: return _mm_cvtss_f32(_mm_shuffle_ps(v, v, _MM_SHUFFLE(3, 3, 3, 3)));
    }
}

static inline f64 lane_f64(__m128d v, int lane) {
    return lane == 0 ? _mm_cvtsd_f64(v) : _mm_cvtsd_f64(_mm_unpackhi_pd(v, v));
}

static void s_solve_edge_panel_th16_r4(f32* L_diag, f32* P_edge, f32* L_edge) {
    __m128 x[16];

    for (u64 j = 0; j < 16; ++j) {
        __m128 acc = _mm_loadu_ps(P_edge + j * 16);
        for (u64 k = 0; k < j; ++k) {
            acc = fms_n_f32(acc, x[k], L_diag[k * 16 + j]);
        }
        x[j] = _mm_mul_ps(acc, _mm_set1_ps(L_diag[j * 16 + j]));
        _mm_storeu_ps(L_edge + j * 16, x[j]);
    }
}

static void s_solve_edge_panel_th16_r8(f32* L_diag, f32* P_edge, f32* L_edge) {
    __m128 x0[16];
    __m128 x1[16];

    for (u64 j = 0; j < 16; ++j) {
        __m128 acc0 = _mm_loadu_ps(P_edge + j * 16);
        __m128 acc1 = _mm_loadu_ps(P_edge + j * 16 + 4);
        for (u64 k = 0; k < j; ++k) {
            f32 diag = L_diag[k * 16 + j];
            acc0 = fms_n_f32(acc0, x0[k], diag);
            acc1 = fms_n_f32(acc1, x1[k], diag);
        }
        __m128 inv_diag = _mm_set1_ps(L_diag[j * 16 + j]);
        x0[j] = _mm_mul_ps(acc0, inv_diag);
        x1[j] = _mm_mul_ps(acc1, inv_diag);
        _mm_storeu_ps(L_edge + j * 16, x0[j]);
        _mm_storeu_ps(L_edge + j * 16 + 4, x1[j]);
    }
}

static void s_solve_edge_panel_th16_r12(f32* L_diag, f32* P_edge, f32* L_edge) {
    __m128 x0[16];
    __m128 x1[16];
    __m128 x2[16];

    for (u64 j = 0; j < 16; ++j) {
        __m128 acc0 = _mm_loadu_ps(P_edge + j * 16);
        __m128 acc1 = _mm_loadu_ps(P_edge + j * 16 + 4);
        __m128 acc2 = _mm_loadu_ps(P_edge + j * 16 + 8);
        for (u64 k = 0; k < j; ++k) {
            f32 diag = L_diag[k * 16 + j];
            acc0 = fms_n_f32(acc0, x0[k], diag);
            acc1 = fms_n_f32(acc1, x1[k], diag);
            acc2 = fms_n_f32(acc2, x2[k], diag);
        }
        __m128 inv_diag = _mm_set1_ps(L_diag[j * 16 + j]);
        x0[j] = _mm_mul_ps(acc0, inv_diag);
        x1[j] = _mm_mul_ps(acc1, inv_diag);
        x2[j] = _mm_mul_ps(acc2, inv_diag);
        _mm_storeu_ps(L_edge + j * 16, x0[j]);
        _mm_storeu_ps(L_edge + j * 16 + 4, x1[j]);
        _mm_storeu_ps(L_edge + j * 16 + 8, x2[j]);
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
            __m128 acc0 = _mm_loadu_ps(P + edge_base + (col + 0) * 16 + r);
            __m128 acc1 = _mm_loadu_ps(P + edge_base + (col + 1) * 16 + r);
            __m128 acc2 = _mm_loadu_ps(P + edge_base + (col + 2) * 16 + r);
            __m128 acc3 = _mm_loadu_ps(P + edge_base + (col + 3) * 16 + r);

            for (u64 k = 0; k < 16; ++k) {
                __m128 l_rows = _mm_loadu_ps(L + edge_base + (panel0 + k) * 16 + r);
                __m128 l_cols = _mm_loadu_ps(L + col_tile_base + (panel0 + k) * 16 + col_rem);
                acc0 = fms_n_f32(acc0, l_rows, lane_f32(l_cols, 0));
                acc1 = fms_n_f32(acc1, l_rows, lane_f32(l_cols, 1));
                acc2 = fms_n_f32(acc2, l_rows, lane_f32(l_cols, 2));
                acc3 = fms_n_f32(acc3, l_rows, lane_f32(l_cols, 3));
            }

            _mm_storeu_ps(P + edge_base + (col + 0) * 16 + r, acc0);
            _mm_storeu_ps(P + edge_base + (col + 1) * 16 + r, acc1);
            _mm_storeu_ps(P + edge_base + (col + 2) * 16 + r, acc2);
            _mm_storeu_ps(P + edge_base + (col + 3) * 16 + r, acc3);
        }
    }

    for (; col < col_end; ++col) {
        u64 col_panel_base = (col >> 4) * tile_stride + panel0 * 16 + (col & 15);
        for (u64 r = 0; r < edge_rows; r += 4) {
            __m128 acc = _mm_loadu_ps(P + edge_base + col * 16 + r);
            u64 row_panel_base = edge_base + panel0 * 16 + r;
            for (u64 k = 0; k < 16; ++k) {
                acc = fms_n_f32(acc, _mm_loadu_ps(L + row_panel_base + k * 16), L[col_panel_base + k * 16]);
            }
            _mm_storeu_ps(P + edge_base + col * 16 + r, acc);
        }
    }
}

static void s_solve_edge_panel_th8_r4(f32* L_diag, f32* P_edge, f32* L_edge) {
    __m128 x[8];

    for (u64 j = 0; j < 8; ++j) {
        __m128 acc = _mm_loadu_ps(P_edge + j * 8);
        for (u64 k = 0; k < j; ++k) {
            acc = fms_n_f32(acc, x[k], L_diag[k * 8 + j]);
        }
        x[j] = _mm_mul_ps(acc, _mm_set1_ps(L_diag[j * 8 + j]));
        _mm_storeu_ps(L_edge + j * 8, x[j]);
    }
}

static void s_solve_edge_panel_th8_r8(f32* L_diag, f32* P_edge, f32* L_edge) {
    __m128 x0[8];
    __m128 x1[8];

    for (u64 j = 0; j < 8; ++j) {
        __m128 acc0 = _mm_loadu_ps(P_edge + j * 8);
        __m128 acc1 = _mm_loadu_ps(P_edge + j * 8 + 4);
        for (u64 k = 0; k < j; ++k) {
            f32 diag = L_diag[k * 8 + j];
            acc0 = fms_n_f32(acc0, x0[k], diag);
            acc1 = fms_n_f32(acc1, x1[k], diag);
        }
        __m128 inv_diag = _mm_set1_ps(L_diag[j * 8 + j]);
        x0[j] = _mm_mul_ps(acc0, inv_diag);
        x1[j] = _mm_mul_ps(acc1, inv_diag);
        _mm_storeu_ps(L_edge + j * 8, x0[j]);
        _mm_storeu_ps(L_edge + j * 8 + 4, x1[j]);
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
            __m128 acc0 = _mm_loadu_ps(P + edge_base + (col + 0) * 8 + r);
            __m128 acc1 = _mm_loadu_ps(P + edge_base + (col + 1) * 8 + r);
            __m128 acc2 = _mm_loadu_ps(P + edge_base + (col + 2) * 8 + r);
            __m128 acc3 = _mm_loadu_ps(P + edge_base + (col + 3) * 8 + r);

            for (u64 k = 0; k < 8; ++k) {
                __m128 l_rows = _mm_loadu_ps(L + edge_base + (panel0 + k) * 8 + r);
                __m128 l_cols = _mm_loadu_ps(L + col_tile_base + (panel0 + k) * 8 + col_rem);
                acc0 = fms_n_f32(acc0, l_rows, lane_f32(l_cols, 0));
                acc1 = fms_n_f32(acc1, l_rows, lane_f32(l_cols, 1));
                acc2 = fms_n_f32(acc2, l_rows, lane_f32(l_cols, 2));
                acc3 = fms_n_f32(acc3, l_rows, lane_f32(l_cols, 3));
            }

            _mm_storeu_ps(P + edge_base + (col + 0) * 8 + r, acc0);
            _mm_storeu_ps(P + edge_base + (col + 1) * 8 + r, acc1);
            _mm_storeu_ps(P + edge_base + (col + 2) * 8 + r, acc2);
            _mm_storeu_ps(P + edge_base + (col + 3) * 8 + r, acc3);
        }
    }

    for (; col < col_end; ++col) {
        u64 col_panel_base = (col >> 3) * tile_stride + panel0 * 8 + (col & 7);
        for (u64 r = 0; r < row_end; r += 4) {
            __m128 acc = _mm_loadu_ps(P + edge_base + col * 8 + r);
            u64 row_panel_base = edge_base + panel0 * 8 + r;
            for (u64 k = 0; k < 8; ++k) {
                acc = fms_n_f32(acc, _mm_loadu_ps(L + row_panel_base + k * 8), L[col_panel_base + k * 8]);
            }
            _mm_storeu_ps(P + edge_base + col * 8 + r, acc);
        }
    }
}

static void d_solve_edge_panel_th8_r2(f64* L_diag, f64* P_edge, f64* L_edge) {
    __m128d x[8];

    for (u64 j = 0; j < 8; ++j) {
        __m128d acc = _mm_loadu_pd(P_edge + j * 8);
        for (u64 k = 0; k < j; ++k) {
            acc = fms_n_f64(acc, x[k], L_diag[k * 8 + j]);
        }
        x[j] = _mm_mul_pd(acc, _mm_set1_pd(L_diag[j * 8 + j]));
        _mm_storeu_pd(L_edge + j * 8, x[j]);
    }
}

static void d_solve_edge_panel_th8_r4(f64* L_diag, f64* P_edge, f64* L_edge) {
    __m128d x0[8];
    __m128d x1[8];

    for (u64 j = 0; j < 8; ++j) {
        __m128d acc0 = _mm_loadu_pd(P_edge + j * 8);
        __m128d acc1 = _mm_loadu_pd(P_edge + j * 8 + 2);
        for (u64 k = 0; k < j; ++k) {
            f64 diag = L_diag[k * 8 + j];
            acc0 = fms_n_f64(acc0, x0[k], diag);
            acc1 = fms_n_f64(acc1, x1[k], diag);
        }
        __m128d inv_diag = _mm_set1_pd(L_diag[j * 8 + j]);
        x0[j] = _mm_mul_pd(acc0, inv_diag);
        x1[j] = _mm_mul_pd(acc1, inv_diag);
        _mm_storeu_pd(L_edge + j * 8, x0[j]);
        _mm_storeu_pd(L_edge + j * 8 + 2, x1[j]);
    }
}

static void d_solve_edge_panel_th8_r6(f64* L_diag, f64* P_edge, f64* L_edge) {
    __m128d x0[8];
    __m128d x1[8];
    __m128d x2[8];

    for (u64 j = 0; j < 8; ++j) {
        __m128d acc0 = _mm_loadu_pd(P_edge + j * 8);
        __m128d acc1 = _mm_loadu_pd(P_edge + j * 8 + 2);
        __m128d acc2 = _mm_loadu_pd(P_edge + j * 8 + 4);
        for (u64 k = 0; k < j; ++k) {
            f64 diag = L_diag[k * 8 + j];
            acc0 = fms_n_f64(acc0, x0[k], diag);
            acc1 = fms_n_f64(acc1, x1[k], diag);
            acc2 = fms_n_f64(acc2, x2[k], diag);
        }
        __m128d inv_diag = _mm_set1_pd(L_diag[j * 8 + j]);
        x0[j] = _mm_mul_pd(acc0, inv_diag);
        x1[j] = _mm_mul_pd(acc1, inv_diag);
        x2[j] = _mm_mul_pd(acc2, inv_diag);
        _mm_storeu_pd(L_edge + j * 8, x0[j]);
        _mm_storeu_pd(L_edge + j * 8 + 2, x1[j]);
        _mm_storeu_pd(L_edge + j * 8 + 4, x2[j]);
    }
}

static void d_solve_edge_panel_th8_r8(f64* L_diag, f64* P_edge, f64* L_edge) {
    __m128d x0[8];
    __m128d x1[8];
    __m128d x2[8];
    __m128d x3[8];

    for (u64 j = 0; j < 8; ++j) {
        __m128d acc0 = _mm_loadu_pd(P_edge + j * 8);
        __m128d acc1 = _mm_loadu_pd(P_edge + j * 8 + 2);
        __m128d acc2 = _mm_loadu_pd(P_edge + j * 8 + 4);
        __m128d acc3 = _mm_loadu_pd(P_edge + j * 8 + 6);
        for (u64 k = 0; k < j; ++k) {
            f64 diag = L_diag[k * 8 + j];
            acc0 = fms_n_f64(acc0, x0[k], diag);
            acc1 = fms_n_f64(acc1, x1[k], diag);
            acc2 = fms_n_f64(acc2, x2[k], diag);
            acc3 = fms_n_f64(acc3, x3[k], diag);
        }
        __m128d inv_diag = _mm_set1_pd(L_diag[j * 8 + j]);
        x0[j] = _mm_mul_pd(acc0, inv_diag);
        x1[j] = _mm_mul_pd(acc1, inv_diag);
        x2[j] = _mm_mul_pd(acc2, inv_diag);
        x3[j] = _mm_mul_pd(acc3, inv_diag);
        _mm_storeu_pd(L_edge + j * 8, x0[j]);
        _mm_storeu_pd(L_edge + j * 8 + 2, x1[j]);
        _mm_storeu_pd(L_edge + j * 8 + 4, x2[j]);
        _mm_storeu_pd(L_edge + j * 8 + 6, x3[j]);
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
            __m128d acc0 = _mm_loadu_pd(P + edge_base + (col + 0) * 8 + r);
            __m128d acc1 = _mm_loadu_pd(P + edge_base + (col + 1) * 8 + r);
            __m128d acc2 = _mm_loadu_pd(P + edge_base + (col + 2) * 8 + r);
            __m128d acc3 = _mm_loadu_pd(P + edge_base + (col + 3) * 8 + r);

            for (u64 k = 0; k < 8; ++k) {
                __m128d l_rows = _mm_loadu_pd(L + edge_base + (panel0 + k) * 8 + r);
                __m128d l_cols01 = _mm_loadu_pd(L + col_tile_base + (panel0 + k) * 8 + col_rem);
                __m128d l_cols23 = _mm_loadu_pd(L + col_tile_base + (panel0 + k) * 8 + col_rem + 2);
                acc0 = fms_n_f64(acc0, l_rows, lane_f64(l_cols01, 0));
                acc1 = fms_n_f64(acc1, l_rows, lane_f64(l_cols01, 1));
                acc2 = fms_n_f64(acc2, l_rows, lane_f64(l_cols23, 0));
                acc3 = fms_n_f64(acc3, l_rows, lane_f64(l_cols23, 1));
            }

            _mm_storeu_pd(P + edge_base + (col + 0) * 8 + r, acc0);
            _mm_storeu_pd(P + edge_base + (col + 1) * 8 + r, acc1);
            _mm_storeu_pd(P + edge_base + (col + 2) * 8 + r, acc2);
            _mm_storeu_pd(P + edge_base + (col + 3) * 8 + r, acc3);
        }
    }

    for (; col + 2 <= col_end; col += 2) {
        u64 col_tile_base = (col >> 3) * tile_stride;
        u64 col_rem = col & 7;
        for (u64 r = 0; r < row_end; r += 2) {
            __m128d acc0 = _mm_loadu_pd(P + edge_base + (col + 0) * 8 + r);
            __m128d acc1 = _mm_loadu_pd(P + edge_base + (col + 1) * 8 + r);

            for (u64 k = 0; k < 8; ++k) {
                __m128d l_rows = _mm_loadu_pd(L + edge_base + (panel0 + k) * 8 + r);
                __m128d l_cols = _mm_loadu_pd(L + col_tile_base + (panel0 + k) * 8 + col_rem);
                acc0 = fms_n_f64(acc0, l_rows, lane_f64(l_cols, 0));
                acc1 = fms_n_f64(acc1, l_rows, lane_f64(l_cols, 1));
            }

            _mm_storeu_pd(P + edge_base + (col + 0) * 8 + r, acc0);
            _mm_storeu_pd(P + edge_base + (col + 1) * 8 + r, acc1);
        }
    }

    for (; col < col_end; ++col) {
        u64 col_panel_base = (col >> 3) * tile_stride + panel0 * 8 + (col & 7);
        for (u64 r = 0; r < row_end; r += 2) {
            __m128d acc = _mm_loadu_pd(P + edge_base + col * 8 + r);
            u64 row_panel_base = edge_base + panel0 * 8 + r;
            for (u64 k = 0; k < 8; ++k) {
                acc = fms_n_f64(acc, _mm_loadu_pd(L + row_panel_base + k * 8), L[col_panel_base + k * 8]);
            }
            _mm_storeu_pd(P + edge_base + col * 8 + r, acc);
        }
    }
}
