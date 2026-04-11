#include <defs.h>
#include <immintrin.h>
#include <math.h>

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
