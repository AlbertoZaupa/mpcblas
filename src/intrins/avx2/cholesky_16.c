#include <defs.h>
#include <immintrin.h>
#include <math.h>

// L: 16x16 block (256 floats). Column-major.
// ============================================================================
void cholesky_intrin_16x16(f32* L, f32* P) {
    // Left-Looking Cholesky 16x16
    const __m256i idx_lo = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i idx_hi = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    
    // 4-Column Blocking Strategy
    // Iterate in strips of 4 columns: j=0, 4, 8, 12
    for (int j = 0; j < 16; j += 4) {
        
        // -----------------------------------------------------------
        // Phase 1: External Update
        // Update the current strip L[:, j:j+4] using previous columns k < j.
        // For k = 0 to j-1:
        //   L[:, c] -= L[:, k] * L[c, k]  for c in {j, j+1, j+2, j+3}
        // -----------------------------------------------------------
        
        // Load Accumulators (Current strip columns)
        // c=0 -> j, c=1 -> j+1, etc.
        __m256 col0_lo = _mm256_load_ps(P + (j + 0) * 16);
        __m256 col0_hi = _mm256_load_ps(P + (j + 0) * 16 + 8);
        
        __m256 col1_lo = _mm256_load_ps(P + (j + 1) * 16);
        __m256 col1_hi = _mm256_load_ps(P + (j + 1) * 16 + 8);

        __m256 col2_lo = _mm256_load_ps(P + (j + 2) * 16);
        __m256 col2_hi = _mm256_load_ps(P + (j + 2) * 16 + 8);

        __m256 col3_lo = _mm256_load_ps(P + (j + 3) * 16);
        __m256 col3_hi = _mm256_load_ps(P + (j + 3) * 16 + 8);

        // Iterate k < j (Previous strips)
        for (int k = 0; k < j; ++k) {
            // Load L[:, k] (Source column) - Reused for all 4 targets
            __m256 lk_lo = _mm256_load_ps(L + k * 16);
            __m256 lk_hi = _mm256_load_ps(L + k * 16 + 8);
            
            // Update Col 0 (j)
            f32 m0 = L[k * 16 + (j + 0)]; // L[j, k] -> Col k, Row j
            __m256 mv0 = _mm256_set1_ps(m0);
            col0_lo = _mm256_fnmadd_ps(lk_lo, mv0, col0_lo);
            col0_hi = _mm256_fnmadd_ps(lk_hi, mv0, col0_hi);
            
            // Update Col 1 (j+1)
            f32 m1 = L[k * 16 + (j + 1)]; // L[j+1, k] -> Col k, Row j+1
            __m256 mv1 = _mm256_set1_ps(m1);
            col1_lo = _mm256_fnmadd_ps(lk_lo, mv1, col1_lo);
            col1_hi = _mm256_fnmadd_ps(lk_hi, mv1, col1_hi);

            // Update Col 2 (j+2)
            f32 m2 = L[k * 16 + (j + 2)]; // L[j+2, k] -> Col k, Row j+2
            __m256 mv2 = _mm256_set1_ps(m2);
            col2_lo = _mm256_fnmadd_ps(lk_lo, mv2, col2_lo);
            col2_hi = _mm256_fnmadd_ps(lk_hi, mv2, col2_hi);

            // Update Col 3 (j+3)
            f32 m3 = L[k * 16 + (j + 3)]; // L[j+3, k] -> Col k, Row j+3
            __m256 mv3 = _mm256_set1_ps(m3);
            col3_lo = _mm256_fnmadd_ps(lk_lo, mv3, col3_lo);
            col3_hi = _mm256_fnmadd_ps(lk_hi, mv3, col3_hi);
        }

        // -----------------------------------------------------------
        // Phase 2: Internal Factorization of the 4x4 block + 12x4 tail
        // Sequential updates within the strip.
        // -----------------------------------------------------------
        
        // --- Column 0 (j) ---
        // No internal updates (k < j handled in Phase 1).
        // Just store back, zero upper, compute diag, scale.
        
        // Store updated col 0
        _mm256_store_ps(L + (j + 0) * 16, col0_lo);
        _mm256_store_ps(L + (j + 0) * 16 + 8, col0_hi);

        // Diag
        f32 val0 = L[(j + 0) * 16 + (j + 0)];
        f32 inv0 = 1.0f / sqrtf(val0);
        L[(j + 0) * 16 + (j + 0)] = inv0;
        
        // Scale col 0
        __m256 inv0_v = _mm256_set1_ps(inv0);
        col0_lo = _mm256_mul_ps(col0_lo, inv0_v);
        col0_hi = _mm256_mul_ps(col0_hi, inv0_v);
        {
            __m256i thr0 = _mm256_set1_epi32(j - 1);
            __m256 mask0_lo = _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx_lo, thr0));
            __m256 mask0_hi = _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx_hi, thr0));
            col0_lo = _mm256_and_ps(col0_lo, mask0_lo);
            col0_hi = _mm256_and_ps(col0_hi, mask0_hi);
        }
        _mm256_store_ps(L + (j + 0) * 16, col0_lo);
        _mm256_store_ps(L + (j + 0) * 16 + 8, col0_hi);
        L[(j + 0) * 16 + (j + 0)] = inv0; // Restore correct diag

        // --- Column 1 (j+1) ---
        // Propagate col 0 to col 1
        // L[:, j+1] -= L[:, j] * L[j+1, j].
        // L[j+1, j] is in col 0 (row j+1).
        f32 m10 = L[(j + 0) * 16 + (j + 1)]; // Col j, Row j+1
        __m256 mv10 = _mm256_set1_ps(m10);
        col1_lo = _mm256_fnmadd_ps(col0_lo, mv10, col1_lo);
        col1_hi = _mm256_fnmadd_ps(col0_hi, mv10, col1_hi);
        
        // Finish Col 1
        _mm256_store_ps(L + (j + 1) * 16, col1_lo);
        _mm256_store_ps(L + (j + 1) * 16 + 8, col1_hi);
        // Zeroing moved
        
        f32 val1 = L[(j + 1) * 16 + (j + 1)];
        f32 inv1 = 1.0f / sqrtf(val1);
        L[(j + 1) * 16 + (j + 1)] = inv1;
        
        __m256 inv1_v = _mm256_set1_ps(inv1);
        col1_lo = _mm256_mul_ps(col1_lo, inv1_v);
        col1_hi = _mm256_mul_ps(col1_hi, inv1_v);
        {
            __m256i thr1 = _mm256_set1_epi32(j);
            __m256 mask1_lo = _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx_lo, thr1));
            __m256 mask1_hi = _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx_hi, thr1));
            col1_lo = _mm256_and_ps(col1_lo, mask1_lo);
            col1_hi = _mm256_and_ps(col1_hi, mask1_hi);
        }
        _mm256_store_ps(L + (j + 1) * 16, col1_lo);
        _mm256_store_ps(L + (j + 1) * 16 + 8, col1_hi);
        L[(j + 1) * 16 + (j + 1)] = inv1;

        // --- Column 2 (j+2) ---
        // Propagate col 0, 1 -> col 2
        f32 m20 = L[(j + 0) * 16 + (j + 2)];
        __m256 mv20 = _mm256_set1_ps(m20);
        col2_lo = _mm256_fnmadd_ps(col0_lo, mv20, col2_lo);
        col2_hi = _mm256_fnmadd_ps(col0_hi, mv20, col2_hi);

        f32 m21 = L[(j + 1) * 16 + (j + 2)];
        __m256 mv21 = _mm256_set1_ps(m21);
        col2_lo = _mm256_fnmadd_ps(col1_lo, mv21, col2_lo);
        col2_hi = _mm256_fnmadd_ps(col1_hi, mv21, col2_hi);

        // Finish Col 2
        _mm256_store_ps(L + (j + 2) * 16, col2_lo);
        _mm256_store_ps(L + (j + 2) * 16 + 8, col2_hi);

        f32 val2 = L[(j + 2) * 16 + (j + 2)];
        f32 inv2 = 1.0f / sqrtf(val2);
        L[(j + 2) * 16 + (j + 2)] = inv2;

        __m256 inv2_v = _mm256_set1_ps(inv2);
        col2_lo = _mm256_mul_ps(col2_lo, inv2_v);
        col2_hi = _mm256_mul_ps(col2_hi, inv2_v);
        {
            __m256i thr2 = _mm256_set1_epi32(j + 1);
            __m256 mask2_lo = _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx_lo, thr2));
            __m256 mask2_hi = _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx_hi, thr2));
            col2_lo = _mm256_and_ps(col2_lo, mask2_lo);
            col2_hi = _mm256_and_ps(col2_hi, mask2_hi);
        }
        _mm256_store_ps(L + (j + 2) * 16, col2_lo);
        _mm256_store_ps(L + (j + 2) * 16 + 8, col2_hi);
        L[(j + 2) * 16 + (j + 2)] = inv2;

        // --- Column 3 (j+3) ---
        // Propagate col 0, 1, 2 -> col 3
        f32 m30 = L[(j + 0) * 16 + (j + 3)];
        __m256 mv30 = _mm256_set1_ps(m30);
        col3_lo = _mm256_fnmadd_ps(col0_lo, mv30, col3_lo);
        col3_hi = _mm256_fnmadd_ps(col0_hi, mv30, col3_hi);

        f32 m31 = L[(j + 1) * 16 + (j + 3)];
        __m256 mv31 = _mm256_set1_ps(m31);
        col3_lo = _mm256_fnmadd_ps(col1_lo, mv31, col3_lo);
        col3_hi = _mm256_fnmadd_ps(col1_hi, mv31, col3_hi);

        f32 m32 = L[(j + 2) * 16 + (j + 3)];
        __m256 mv32 = _mm256_set1_ps(m32);
        col3_lo = _mm256_fnmadd_ps(col2_lo, mv32, col3_lo);
        col3_hi = _mm256_fnmadd_ps(col2_hi, mv32, col3_hi);

        // Finish Col 3
        _mm256_store_ps(L + (j + 3) * 16, col3_lo);
        _mm256_store_ps(L + (j + 3) * 16 + 8, col3_hi);

        f32 val3 = L[(j + 3) * 16 + (j + 3)];
        f32 inv3 = 1.0f / sqrtf(val3);
        L[(j + 3) * 16 + (j + 3)] = inv3;

        __m256 inv3_v = _mm256_set1_ps(inv3);
        col3_lo = _mm256_mul_ps(col3_lo, inv3_v);
        col3_hi = _mm256_mul_ps(col3_hi, inv3_v);
        {
            __m256i thr3 = _mm256_set1_epi32(j + 2);
            __m256 mask3_lo = _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx_lo, thr3));
            __m256 mask3_hi = _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx_hi, thr3));
            col3_lo = _mm256_and_ps(col3_lo, mask3_lo);
            col3_hi = _mm256_and_ps(col3_hi, mask3_hi);
        }
        _mm256_store_ps(L + (j + 3) * 16, col3_lo);
        _mm256_store_ps(L + (j + 3) * 16 + 8, col3_hi);
        L[(j + 3) * 16 + (j + 3)] = inv3;
    }
}

void cholesky_blocked_16x16(f32* L, f32* P) {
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
    // Full column is valid, can use standard store or maskstore (mask is all 1s)
    diag_val = 1.0f / sqrtf(((f32*)&l0)[0]);
    diag_vec = _mm256_set1_ps(diag_val);
    l0 = _mm256_mul_ps(l0, diag_vec);
    
    _mm256_storeu_ps(L + 0*16, l0);   // Col 0 is full, standard store is fine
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
    _mm256_storeu_ps(L + 8*16 + 8, l0);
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
    _mm256_storeu_ps(L + 9*16 + 8, l1);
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
    _mm256_storeu_ps(L + 10*16 + 8, l2);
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
    _mm256_storeu_ps(L + 11*16 + 8, l3);
    ((f32*)(L + 11*16 + 8))[3] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l3)[4]); l4 = _mm256_fnmadd_ps(l3, scale, l4);
    scale = _mm256_set1_ps(((f32*)&l3)[5]); l5 = _mm256_fnmadd_ps(l3, scale, l5);
    scale = _mm256_set1_ps(((f32*)&l3)[6]); l6 = _mm256_fnmadd_ps(l3, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l3)[7]); l7 = _mm256_fnmadd_ps(l3, scale, l7);

    // Col 4
    diag_val = 1.0f / sqrtf(((f32*)&l4)[4]);
    diag_vec = _mm256_set1_ps(diag_val);
    l4 = _mm256_mul_ps(l4, diag_vec);
    _mm256_storeu_ps(L + 12*16 + 8, l4);
    ((f32*)(L + 12*16 + 8))[4] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l4)[5]); l5 = _mm256_fnmadd_ps(l4, scale, l5);
    scale = _mm256_set1_ps(((f32*)&l4)[6]); l6 = _mm256_fnmadd_ps(l4, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l4)[7]); l7 = _mm256_fnmadd_ps(l4, scale, l7);

    // Col 5
    diag_val = 1.0f / sqrtf(((f32*)&l5)[5]);
    diag_vec = _mm256_set1_ps(diag_val);
    l5 = _mm256_mul_ps(l5, diag_vec);
    _mm256_storeu_ps(L + 13*16 + 8, l5);
    ((f32*)(L + 13*16 + 8))[5] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l5)[6]); l6 = _mm256_fnmadd_ps(l5, scale, l6);
    scale = _mm256_set1_ps(((f32*)&l5)[7]); l7 = _mm256_fnmadd_ps(l5, scale, l7);

    // Col 6
    diag_val = 1.0f / sqrtf(((f32*)&l6)[6]);
    diag_vec = _mm256_set1_ps(diag_val);
    l6 = _mm256_mul_ps(l6, diag_vec);
    _mm256_storeu_ps(L + 14*16 + 8, l6);
    ((f32*)(L + 14*16 + 8))[6] = diag_val;

    scale = _mm256_set1_ps(((f32*)&l6)[7]); l7 = _mm256_fnmadd_ps(l6, scale, l7);

    // Col 7
    diag_val = 1.0f / sqrtf(((f32*)&l7)[7]);
    diag_vec = _mm256_set1_ps(diag_val);
    l7 = _mm256_mul_ps(l7, diag_vec);
    _mm256_storeu_ps(L + 15*16 + 8, l7);
    ((f32*)(L + 15*16 + 8))[7] = diag_val;
}

// ============================================================================

void trsm_cholesky_th16(f32* L_diag, f32* P_panel, f32* L_panel, u32 nb, u32 TS) {
    // Left-Looking TRSM
    // For each block b in panel:
    //   Copy Pb to Lb.
    //   For each column j=0..15 in Lb:
    //     Load Lb[:, j] (Target)
    //     For k=0..j-1:
    //       Load Lb[:, k] (Source)
    //       Multiplier L_diag[j, k] (Row j, Col k of L_diag)
    //       Update Lb[:, j]
    //     Scale Lb[:, j] by L_diag[j, j]
    //     Store
    
    for (u32 b = 0; b < nb; ++b) {
        f32* pb = P_panel + b * TS;
        f32* lb = L_panel + b * TS;
        
        // 4-Column Blocking Strategy
        // Iterate in strips of 4 columns: j=0, 4, 8, 12
        for (int j = 0; j < 16; j += 4) {
            
            // Unroll inputs (Load 4 cols of lb)
            __m256 col0_lo = _mm256_load_ps(pb + (j + 0) * 16);
            __m256 col0_hi = _mm256_load_ps(pb + (j + 0) * 16 + 8);
            
            __m256 col1_lo = _mm256_load_ps(pb + (j + 1) * 16);
            __m256 col1_hi = _mm256_load_ps(pb + (j + 1) * 16 + 8);

            __m256 col2_lo = _mm256_load_ps(pb + (j + 2) * 16);
            __m256 col2_hi = _mm256_load_ps(pb + (j + 2) * 16 + 8);

            __m256 col3_lo = _mm256_load_ps(pb + (j + 3) * 16);
            __m256 col3_hi = _mm256_load_ps(pb + (j + 3) * 16 + 8);

            // Phase 1: Update from previous columns k < j
            for (int k = 0; k < j; ++k) {
                // Load lb[:, k] (Known source)
                __m256 lk_lo = _mm256_load_ps(lb + k * 16);
                __m256 lk_hi = _mm256_load_ps(lb + k * 16 + 8);
                
                // Update Col 0: lb[:, j] -= lb[:, k] * L[j, k]
                f32 m0 = L_diag[k * 16 + (j + 0)]; // Col k, Row j
                __m256 mv0 = _mm256_set1_ps(m0);
                col0_lo = _mm256_fnmadd_ps(lk_lo, mv0, col0_lo);
                col0_hi = _mm256_fnmadd_ps(lk_hi, mv0, col0_hi);
                
                // Update Col 1
                f32 m1 = L_diag[k * 16 + (j + 1)];
                __m256 mv1 = _mm256_set1_ps(m1);
                col1_lo = _mm256_fnmadd_ps(lk_lo, mv1, col1_lo);
                col1_hi = _mm256_fnmadd_ps(lk_hi, mv1, col1_hi);

                // Update Col 2
                f32 m2 = L_diag[k * 16 + (j + 2)];
                __m256 mv2 = _mm256_set1_ps(m2);
                col2_lo = _mm256_fnmadd_ps(lk_lo, mv2, col2_lo);
                col2_hi = _mm256_fnmadd_ps(lk_hi, mv2, col2_hi);

                // Update Col 3
                f32 m3 = L_diag[k * 16 + (j + 3)];
                __m256 mv3 = _mm256_set1_ps(m3);
                col3_lo = _mm256_fnmadd_ps(lk_lo, mv3, col3_lo);
                col3_hi = _mm256_fnmadd_ps(lk_hi, mv3, col3_hi);
            }

            // Phase 2: Internal Solve (j..j+3)
            // Left-Looking TRSM within the block.
            // X[:, c] = (B[:, c] - sum_{k=j..c-1} X[:, k] * L[c, k]) * inv_L[c, c]
            
            // --- Col 0 ---
            // No internal updates. Scale.
            f32 inv0 = L_diag[(j + 0) * 16 + (j + 0)];
            __m256 inv0_v = _mm256_set1_ps(inv0);
            col0_lo = _mm256_mul_ps(col0_lo, inv0_v);
            col0_hi = _mm256_mul_ps(col0_hi, inv0_v);
            // Store Col 0 is not strictly needed until end if we keep it in regs, but we need it for next updates.
            // Actually we are using col0_lo/hi directly. 

            // --- Col 1 ---
            // Update from Col 0
            f32 m10 = L_diag[(j + 0) * 16 + (j + 1)]; // Col j, Row j+1
            __m256 mv10 = _mm256_set1_ps(m10);
            col1_lo = _mm256_fnmadd_ps(col0_lo, mv10, col1_lo);
            col1_hi = _mm256_fnmadd_ps(col0_hi, mv10, col1_hi);
            // Scale Col 1
            f32 inv1 = L_diag[(j + 1) * 16 + (j + 1)];
            __m256 inv1_v = _mm256_set1_ps(inv1);
            col1_lo = _mm256_mul_ps(col1_lo, inv1_v);
            col1_hi = _mm256_mul_ps(col1_hi, inv1_v);

            // --- Col 2 ---
            // Update from Col 0, 1
            f32 m20 = L_diag[(j + 0) * 16 + (j + 2)];
            __m256 mv20 = _mm256_set1_ps(m20);
            col2_lo = _mm256_fnmadd_ps(col0_lo, mv20, col2_lo);
            col2_hi = _mm256_fnmadd_ps(col0_hi, mv20, col2_hi);

            f32 m21 = L_diag[(j + 1) * 16 + (j + 2)];
            __m256 mv21 = _mm256_set1_ps(m21);
            col2_lo = _mm256_fnmadd_ps(col1_lo, mv21, col2_lo);
            col2_hi = _mm256_fnmadd_ps(col1_hi, mv21, col2_hi);
            // Scale Col 2
            f32 inv2 = L_diag[(j + 2) * 16 + (j + 2)];
            __m256 inv2_v = _mm256_set1_ps(inv2);
            col2_lo = _mm256_mul_ps(col2_lo, inv2_v);
            col2_hi = _mm256_mul_ps(col2_hi, inv2_v);

            // --- Col 3 ---
            // Update from Col 0, 1, 2
            f32 m30 = L_diag[(j + 0) * 16 + (j + 3)];
            __m256 mv30 = _mm256_set1_ps(m30);
            col3_lo = _mm256_fnmadd_ps(col0_lo, mv30, col3_lo);
            col3_hi = _mm256_fnmadd_ps(col0_hi, mv30, col3_hi);

            f32 m31 = L_diag[(j + 1) * 16 + (j + 3)];
            __m256 mv31 = _mm256_set1_ps(m31);
            col3_lo = _mm256_fnmadd_ps(col1_lo, mv31, col3_lo);
            col3_hi = _mm256_fnmadd_ps(col1_hi, mv31, col3_hi);

            f32 m32 = L_diag[(j + 2) * 16 + (j + 3)];
            __m256 mv32 = _mm256_set1_ps(m32);
            col3_lo = _mm256_fnmadd_ps(col2_lo, mv32, col3_lo);
            col3_hi = _mm256_fnmadd_ps(col2_hi, mv32, col3_hi);
            // Scale Col 3
            f32 inv3 = L_diag[(j + 3) * 16 + (j + 3)];
            __m256 inv3_v = _mm256_set1_ps(inv3);
            col3_lo = _mm256_mul_ps(col3_lo, inv3_v);
            col3_hi = _mm256_mul_ps(col3_hi, inv3_v);
            
            // Store Back
            _mm256_store_ps(lb + (j + 0) * 16, col0_lo);
            _mm256_store_ps(lb + (j + 0) * 16 + 8, col0_hi);

            _mm256_store_ps(lb + (j + 1) * 16, col1_lo);
            _mm256_store_ps(lb + (j + 1) * 16 + 8, col1_hi);

            _mm256_store_ps(lb + (j + 2) * 16, col2_lo);
            _mm256_store_ps(lb + (j + 2) * 16 + 8, col2_hi);

            _mm256_store_ps(lb + (j + 3) * 16, col3_lo);
            _mm256_store_ps(lb + (j + 3) * 16 + 8, col3_hi);
        }
    }
}

// Helper macros for broadcasting single float from a YMM register
// Note: These expect AVX2. 
// Accessing index i from a YMM register containing 8 floats.
// Since we can't easily variable-index permute, we use immediate shuffling.

#define BROADCAST_0(vec) _mm256_permute2f128_ps(_mm256_permute_ps(vec, 0x00), _mm256_permute_ps(vec, 0x00), 0x00)
#define BROADCAST_1(vec) _mm256_permute2f128_ps(_mm256_permute_ps(vec, 0x55), _mm256_permute_ps(vec, 0x55), 0x00)
#define BROADCAST_2(vec) _mm256_permute2f128_ps(_mm256_permute_ps(vec, 0xAA), _mm256_permute_ps(vec, 0xAA), 0x00)
#define BROADCAST_3(vec) _mm256_permute2f128_ps(_mm256_permute_ps(vec, 0xFF), _mm256_permute_ps(vec, 0xFF), 0x00)
// For indices 4-7, we permute the high lane
#define BROADCAST_4(vec) _mm256_permute2f128_ps(_mm256_permute_ps(vec, 0x00), _mm256_permute_ps(vec, 0x00), 0x11)
#define BROADCAST_5(vec) _mm256_permute2f128_ps(_mm256_permute_ps(vec, 0x55), _mm256_permute_ps(vec, 0x55), 0x11)
#define BROADCAST_6(vec) _mm256_permute2f128_ps(_mm256_permute_ps(vec, 0xAA), _mm256_permute_ps(vec, 0xAA), 0x11)
#define BROADCAST_7(vec) _mm256_permute2f128_ps(_mm256_permute_ps(vec, 0xFF), _mm256_permute_ps(vec, 0xFF), 0x11)

// Helper for the 8x8 TRSM kernel to avoid code duplication
// Solves X * L^T = P for an 8x8 block
// x0..x7 are the row vectors of X (mapped to YMM regs)
// L_base is the pointer to the 16x16 diagonal block L
// row_offset selects Top-Left (0) or Bottom-Right (0 for cols 8-15 relative to start)
// col_offset selects global column start (0 or 8)
static inline void solve_8x8_block(
    __m256 *x0, __m256 *x1, __m256 *x2, __m256 *x3, 
    __m256 *x4, __m256 *x5, __m256 *x6, __m256 *x7,
    f32* L_base, int L_col_offset, int L_row_offset) 
{
    __m256 l_col, scale;

    // We iterate columns j=0..7 of the L block
    // Since L is column major, we load column j from memory.
    // L[row, col] -> L[(L_row_offset + k) + (L_col_offset + j)*16]
    
    // --- Col 0 ---
    l_col = _mm256_loadu_ps(L_base + (L_col_offset + 0)*16 + L_row_offset); 
    // Scale X0 by inverse diagonal L[0,0]
    scale = BROADCAST_0(l_col); 
    *x0 = _mm256_mul_ps(*x0, scale);
    // Update X1..X7
    scale = BROADCAST_1(l_col); *x1 = _mm256_fnmadd_ps(*x0, scale, *x1);
    scale = BROADCAST_2(l_col); *x2 = _mm256_fnmadd_ps(*x0, scale, *x2);
    scale = BROADCAST_3(l_col); *x3 = _mm256_fnmadd_ps(*x0, scale, *x3);
    scale = BROADCAST_4(l_col); *x4 = _mm256_fnmadd_ps(*x0, scale, *x4);
    scale = BROADCAST_5(l_col); *x5 = _mm256_fnmadd_ps(*x0, scale, *x5);
    scale = BROADCAST_6(l_col); *x6 = _mm256_fnmadd_ps(*x0, scale, *x6);
    scale = BROADCAST_7(l_col); *x7 = _mm256_fnmadd_ps(*x0, scale, *x7);

    // --- Col 1 ---
    l_col = _mm256_loadu_ps(L_base + (L_col_offset + 1)*16 + L_row_offset);
    scale = BROADCAST_1(l_col); *x1 = _mm256_mul_ps(*x1, scale);
    scale = BROADCAST_2(l_col); *x2 = _mm256_fnmadd_ps(*x1, scale, *x2);
    scale = BROADCAST_3(l_col); *x3 = _mm256_fnmadd_ps(*x1, scale, *x3);
    scale = BROADCAST_4(l_col); *x4 = _mm256_fnmadd_ps(*x1, scale, *x4);
    scale = BROADCAST_5(l_col); *x5 = _mm256_fnmadd_ps(*x1, scale, *x5);
    scale = BROADCAST_6(l_col); *x6 = _mm256_fnmadd_ps(*x1, scale, *x6);
    scale = BROADCAST_7(l_col); *x7 = _mm256_fnmadd_ps(*x1, scale, *x7);

    // --- Col 2 ---
    l_col = _mm256_loadu_ps(L_base + (L_col_offset + 2)*16 + L_row_offset);
    scale = BROADCAST_2(l_col); *x2 = _mm256_mul_ps(*x2, scale);
    scale = BROADCAST_3(l_col); *x3 = _mm256_fnmadd_ps(*x2, scale, *x3);
    scale = BROADCAST_4(l_col); *x4 = _mm256_fnmadd_ps(*x2, scale, *x4);
    scale = BROADCAST_5(l_col); *x5 = _mm256_fnmadd_ps(*x2, scale, *x5);
    scale = BROADCAST_6(l_col); *x6 = _mm256_fnmadd_ps(*x2, scale, *x6);
    scale = BROADCAST_7(l_col); *x7 = _mm256_fnmadd_ps(*x2, scale, *x7);

    // --- Col 3 ---
    l_col = _mm256_loadu_ps(L_base + (L_col_offset + 3)*16 + L_row_offset);
    scale = BROADCAST_3(l_col); *x3 = _mm256_mul_ps(*x3, scale);
    scale = BROADCAST_4(l_col); *x4 = _mm256_fnmadd_ps(*x3, scale, *x4);
    scale = BROADCAST_5(l_col); *x5 = _mm256_fnmadd_ps(*x3, scale, *x5);
    scale = BROADCAST_6(l_col); *x6 = _mm256_fnmadd_ps(*x3, scale, *x6);
    scale = BROADCAST_7(l_col); *x7 = _mm256_fnmadd_ps(*x3, scale, *x7);

    // --- Col 4 ---
    l_col = _mm256_loadu_ps(L_base + (L_col_offset + 4)*16 + L_row_offset);
    scale = BROADCAST_4(l_col); *x4 = _mm256_mul_ps(*x4, scale);
    scale = BROADCAST_5(l_col); *x5 = _mm256_fnmadd_ps(*x4, scale, *x5);
    scale = BROADCAST_6(l_col); *x6 = _mm256_fnmadd_ps(*x4, scale, *x6);
    scale = BROADCAST_7(l_col); *x7 = _mm256_fnmadd_ps(*x4, scale, *x7);

    // --- Col 5 ---
    l_col = _mm256_loadu_ps(L_base + (L_col_offset + 5)*16 + L_row_offset);
    scale = BROADCAST_5(l_col); *x5 = _mm256_mul_ps(*x5, scale);
    scale = BROADCAST_6(l_col); *x6 = _mm256_fnmadd_ps(*x5, scale, *x6);
    scale = BROADCAST_7(l_col); *x7 = _mm256_fnmadd_ps(*x5, scale, *x7);

    // --- Col 6 ---
    l_col = _mm256_loadu_ps(L_base + (L_col_offset + 6)*16 + L_row_offset);
    scale = BROADCAST_6(l_col); *x6 = _mm256_mul_ps(*x6, scale);
    scale = BROADCAST_7(l_col); *x7 = _mm256_fnmadd_ps(*x6, scale, *x7);

    // --- Col 7 ---
    l_col = _mm256_loadu_ps(L_base + (L_col_offset + 7)*16 + L_row_offset);
    scale = BROADCAST_7(l_col); *x7 = _mm256_mul_ps(*x7, scale);
}


void trsm_cholesky_blocked_16(f32* L_diag, f32* P_panel, f32* L_panel, u32 nb, u32 TS) {
    // Optimized 16x16 TRSM using 8x8 Register Blocking and Vertical Slicing
    
    // We solve for X in: X * L^T = P
    // The panel P is split into nb blocks. Each block is 16x16 (stride TS).
    // We process each block by splitting it vertically into Top Half (Rows 0-7) and Bottom Half (Rows 8-15).
    
    for (u32 b = 0; b < nb; ++b) {
        f32* p_block = P_panel + b * TS;
        f32* l_block = L_panel + b * TS;

        // =========================================================
        // PART 1: TOP HALF (Rows 0-7)
        // =========================================================
        // Load P_Left (Rows 0-7, Cols 0-7)
        __m256 x0 = _mm256_loadu_ps(p_block + 0*16); 
        __m256 x1 = _mm256_loadu_ps(p_block + 1*16);
        __m256 x2 = _mm256_loadu_ps(p_block + 2*16);
        __m256 x3 = _mm256_loadu_ps(p_block + 3*16);
        __m256 x4 = _mm256_loadu_ps(p_block + 4*16);
        __m256 x5 = _mm256_loadu_ps(p_block + 5*16);
        __m256 x6 = _mm256_loadu_ps(p_block + 6*16);
        __m256 x7 = _mm256_loadu_ps(p_block + 7*16);

        // 1.1 Solve Left Half: X_L * L_TL^T = P_L
        // We use L_diag (TL block: rows 0-7, cols 0-7)
        solve_8x8_block(&x0, &x1, &x2, &x3, &x4, &x5, &x6, &x7, L_diag, 0, 0);

        // Store Left Result
        _mm256_storeu_ps(l_block + 0*16, x0);
        _mm256_storeu_ps(l_block + 1*16, x1);
        _mm256_storeu_ps(l_block + 2*16, x2);
        _mm256_storeu_ps(l_block + 3*16, x3);
        _mm256_storeu_ps(l_block + 4*16, x4);
        _mm256_storeu_ps(l_block + 5*16, x5);
        _mm256_storeu_ps(l_block + 6*16, x6);
        _mm256_storeu_ps(l_block + 7*16, x7);

        // 1.2 Update Right Half: P_R = P_R - X_L * L_BL^T
        // Load P_Right (Rows 0-7, Cols 8-15) into registers to prepare for next solve
        __m256 y0 = _mm256_loadu_ps(p_block + 8*16); 
        __m256 y1 = _mm256_loadu_ps(p_block + 9*16);
        __m256 y2 = _mm256_loadu_ps(p_block + 10*16);
        __m256 y3 = _mm256_loadu_ps(p_block + 11*16);
        __m256 y4 = _mm256_loadu_ps(p_block + 12*16);
        __m256 y5 = _mm256_loadu_ps(p_block + 13*16);
        __m256 y6 = _mm256_loadu_ps(p_block + 14*16);
        __m256 y7 = _mm256_loadu_ps(p_block + 15*16);

        __m256 l_vec, scale;
        
        // Loop k=0..7 (columns of X_L / rows of L_BL^T)
        // Update all columns of P_R simultaneously
        // L_BL is stored at rows 8-15, cols 0-7 of L_diag.
        // We access Column k of L_BL: L_diag[ (0+k)*16 + 8 ... ]
        
        // Unrolling this loop manually or trusting compiler. Manual for clarity/consistency.
        #define UPDATE_RIGHT(k, x_reg) \
            l_vec = _mm256_loadu_ps(L_diag + k*16 + 8); \
            scale = BROADCAST_0(l_vec); y0 = _mm256_fnmadd_ps(x_reg, scale, y0); \
            scale = BROADCAST_1(l_vec); y1 = _mm256_fnmadd_ps(x_reg, scale, y1); \
            scale = BROADCAST_2(l_vec); y2 = _mm256_fnmadd_ps(x_reg, scale, y2); \
            scale = BROADCAST_3(l_vec); y3 = _mm256_fnmadd_ps(x_reg, scale, y3); \
            scale = BROADCAST_4(l_vec); y4 = _mm256_fnmadd_ps(x_reg, scale, y4); \
            scale = BROADCAST_5(l_vec); y5 = _mm256_fnmadd_ps(x_reg, scale, y5); \
            scale = BROADCAST_6(l_vec); y6 = _mm256_fnmadd_ps(x_reg, scale, y6); \
            scale = BROADCAST_7(l_vec); y7 = _mm256_fnmadd_ps(x_reg, scale, y7);

        UPDATE_RIGHT(0, x0);
        UPDATE_RIGHT(1, x1);
        UPDATE_RIGHT(2, x2);
        UPDATE_RIGHT(3, x3);
        UPDATE_RIGHT(4, x4);
        UPDATE_RIGHT(5, x5);
        UPDATE_RIGHT(6, x6);
        UPDATE_RIGHT(7, x7);

        // 1.3 Solve Right Half: X_R * L_BR^T = P_R'
        // We use L_BR (rows 8-15, cols 8-15 of L_diag)
        solve_8x8_block(&y0, &y1, &y2, &y3, &y4, &y5, &y6, &y7, L_diag, 8, 8);

        // Store Right Result
        _mm256_storeu_ps(l_block + 8*16, y0);
        _mm256_storeu_ps(l_block + 9*16, y1);
        _mm256_storeu_ps(l_block + 10*16, y2);
        _mm256_storeu_ps(l_block + 11*16, y3);
        _mm256_storeu_ps(l_block + 12*16, y4);
        _mm256_storeu_ps(l_block + 13*16, y5);
        _mm256_storeu_ps(l_block + 14*16, y6);
        _mm256_storeu_ps(l_block + 15*16, y7);


        // =========================================================
        // PART 2: BOTTOM HALF (Rows 8-15)
        // =========================================================
        // Logic is identical, but loading from +8 offset in P/L
        
        // Load P_Left (Rows 8-15, Cols 0-7)
        x0 = _mm256_loadu_ps(p_block + 0*16 + 8); 
        x1 = _mm256_loadu_ps(p_block + 1*16 + 8);
        x2 = _mm256_loadu_ps(p_block + 2*16 + 8);
        x3 = _mm256_loadu_ps(p_block + 3*16 + 8);
        x4 = _mm256_loadu_ps(p_block + 4*16 + 8);
        x5 = _mm256_loadu_ps(p_block + 5*16 + 8);
        x6 = _mm256_loadu_ps(p_block + 6*16 + 8);
        x7 = _mm256_loadu_ps(p_block + 7*16 + 8);

        // 2.1 Solve Left
        solve_8x8_block(&x0, &x1, &x2, &x3, &x4, &x5, &x6, &x7, L_diag, 0, 0);

        _mm256_storeu_ps(l_block + 0*16 + 8, x0);
        _mm256_storeu_ps(l_block + 1*16 + 8, x1);
        _mm256_storeu_ps(l_block + 2*16 + 8, x2);
        _mm256_storeu_ps(l_block + 3*16 + 8, x3);
        _mm256_storeu_ps(l_block + 4*16 + 8, x4);
        _mm256_storeu_ps(l_block + 5*16 + 8, x5);
        _mm256_storeu_ps(l_block + 6*16 + 8, x6);
        _mm256_storeu_ps(l_block + 7*16 + 8, x7);

        // 2.2 Update Right
        y0 = _mm256_loadu_ps(p_block + 8*16 + 8); 
        y1 = _mm256_loadu_ps(p_block + 9*16 + 8);
        y2 = _mm256_loadu_ps(p_block + 10*16 + 8);
        y3 = _mm256_loadu_ps(p_block + 11*16 + 8);
        y4 = _mm256_loadu_ps(p_block + 12*16 + 8);
        y5 = _mm256_loadu_ps(p_block + 13*16 + 8);
        y6 = _mm256_loadu_ps(p_block + 14*16 + 8);
        y7 = _mm256_loadu_ps(p_block + 15*16 + 8);

        UPDATE_RIGHT(0, x0);
        UPDATE_RIGHT(1, x1);
        UPDATE_RIGHT(2, x2);
        UPDATE_RIGHT(3, x3);
        UPDATE_RIGHT(4, x4);
        UPDATE_RIGHT(5, x5);
        UPDATE_RIGHT(6, x6);
        UPDATE_RIGHT(7, x7);

        // 2.3 Solve Right
        solve_8x8_block(&y0, &y1, &y2, &y3, &y4, &y5, &y6, &y7, L_diag, 8, 8);

        _mm256_storeu_ps(l_block + 8*16 + 8, y0);
        _mm256_storeu_ps(l_block + 9*16 + 8, y1);
        _mm256_storeu_ps(l_block + 10*16 + 8, y2);
        _mm256_storeu_ps(l_block + 11*16 + 8, y3);
        _mm256_storeu_ps(l_block + 12*16 + 8, y4);
        _mm256_storeu_ps(l_block + 13*16 + 8, y5);
        _mm256_storeu_ps(l_block + 14*16 + 8, y6);
        _mm256_storeu_ps(l_block + 15*16 + 8, y7);
    }
}

// ============================================================================

void cholesky_rank16_update(f32* L_panel, f32* P_trailing, u32 nb, u32 TS) {
    // Loop blocking could be useful, but let's stick to simple block-by-block GEMM.
    
    u32 block_sz = 16 * 16; // 256 elements
    
    for (u32 j = 0; j < nb; ++j) {
        // L_j block
        f32* lj = L_panel + j * TS;
        
        for (u32 i = j; i < nb; ++i) {
            // L_i block
            f32* li = L_panel + i * TS;
            
            // P_{i, j} block
            f32* pij = P_trailing + i * TS + j * block_sz;
            
            // Optimize: Process 4 columns of P (and Lj) at a time.
            // P_{ij} columns c, c+1, c+2, c+3.
            // Each column takes 2 YMMs (16 rows).
            // Total accumulators: 8 YMMs.
            
            for (int c = 0; c < 16; c += 4) {
                // Load accumulators for 4 columns
                // Col 0
                __m256 acc0_lo = _mm256_load_ps(pij + (c + 0) * 16);
                __m256 acc0_hi = _mm256_load_ps(pij + (c + 0) * 16 + 8);
                // Col 1
                __m256 acc1_lo = _mm256_load_ps(pij + (c + 1) * 16);
                __m256 acc1_hi = _mm256_load_ps(pij + (c + 1) * 16 + 8);
                // Col 2
                __m256 acc2_lo = _mm256_load_ps(pij + (c + 2) * 16);
                __m256 acc2_hi = _mm256_load_ps(pij + (c + 2) * 16 + 8);
                // Col 3
                __m256 acc3_lo = _mm256_load_ps(pij + (c + 3) * 16);
                __m256 acc3_hi = _mm256_load_ps(pij + (c + 3) * 16 + 8);
                
                // Iterate k (0..15) - Columns of A (Li) / Rows of B (Lj)
                for (int k = 0; k < 16; ++k) {
                    // Load A_{:, k} (Column k of Li). Shared across all 4 columns of P.
                    __m256 a_lo = _mm256_load_ps(li + k * 16);
                    __m256 a_hi = _mm256_load_ps(li + k * 16 + 8);
                    
                    // Update Col 0: P_{:, c} -= A_{:, k} * Lj[k, c]
                    f32 b0 = lj[k * 16 + c + 0];
                    __m256 b0_v = _mm256_set1_ps(b0);
                    acc0_lo = _mm256_fnmadd_ps(a_lo, b0_v, acc0_lo);
                    acc0_hi = _mm256_fnmadd_ps(a_hi, b0_v, acc0_hi);

                    // Update Col 1: P_{:, c+1} -= A_{:, k} * Lj[k, c+1]
                    f32 b1 = lj[k * 16 + c + 1];
                    __m256 b1_v = _mm256_set1_ps(b1);
                    acc1_lo = _mm256_fnmadd_ps(a_lo, b1_v, acc1_lo);
                    acc1_hi = _mm256_fnmadd_ps(a_hi, b1_v, acc1_hi);

                    // Update Col 2: P_{:, c+2} -= A_{:, k} * Lj[k, c+2]
                    f32 b2 = lj[k * 16 + c + 2];
                    __m256 b2_v = _mm256_set1_ps(b2);
                    acc2_lo = _mm256_fnmadd_ps(a_lo, b2_v, acc2_lo);
                    acc2_hi = _mm256_fnmadd_ps(a_hi, b2_v, acc2_hi);

                    // Update Col 3: P_{:, c+3} -= A_{:, k} * Lj[k, c+3]
                    f32 b3 = lj[k * 16 + c + 3];
                    __m256 b3_v = _mm256_set1_ps(b3);
                    acc3_lo = _mm256_fnmadd_ps(a_lo, b3_v, acc3_lo);
                    acc3_hi = _mm256_fnmadd_ps(a_hi, b3_v, acc3_hi);
                }
                
                // Store back 4 columns
                _mm256_store_ps(pij + (c + 0) * 16, acc0_lo);
                _mm256_store_ps(pij + (c + 0) * 16 + 8, acc0_hi);

                _mm256_store_ps(pij + (c + 1) * 16, acc1_lo);
                _mm256_store_ps(pij + (c + 1) * 16 + 8, acc1_hi);

                _mm256_store_ps(pij + (c + 2) * 16, acc2_lo);
                _mm256_store_ps(pij + (c + 2) * 16 + 8, acc2_hi);

                _mm256_store_ps(pij + (c + 3) * 16, acc3_lo);
                _mm256_store_ps(pij + (c + 3) * 16 + 8, acc3_hi);
            }
        }
    }
}