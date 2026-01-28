#include <defs.h>
#include <immintrin.h>

// AVX2 vectorized 8x8 Cholesky factorization
// The 8x8 block is stored column-major: column i starts at offset i*8
// Each column has 8 floats, which fits perfectly in a YMM register (256 bits)
void cholesky_vectorized_8x8(f32* L, f32* P) {
    // Load all 8 columns of P into registers
    __m256 p0 = _mm256_loadu_ps(P + 0);
    __m256 p1 = _mm256_loadu_ps(P + 8);
    __m256 p2 = _mm256_loadu_ps(P + 16);
    __m256 p3 = _mm256_loadu_ps(P + 24);
    __m256 p4 = _mm256_loadu_ps(P + 32);
    __m256 p5 = _mm256_loadu_ps(P + 40);
    __m256 p6 = _mm256_loadu_ps(P + 48);
    __m256 p7 = _mm256_loadu_ps(P + 56);
    
    __m256 l0, l1, l2, l3, l4, l5, l6, l7;
    __m256 diag_vec, scale;
    f32 diag_val;
    
    // Column 0: L[0,0] = 1/sqrt(P[0,0]), L[0,j] = L[0,0] * P[0,j]
    diag_val = 1.0f / sqrtf(P[0]);
    diag_vec = _mm256_set1_ps(diag_val);
    l0 = _mm256_mul_ps(p0, diag_vec);
    _mm256_storeu_ps(L + 0, l0);
    L[0] = diag_val;  // Fix diagonal
    
    // Update columns 1-7: P[k,j] -= L[0,j] * L[0,k]
    scale = _mm256_set1_ps(L[1]);
    p1 = _mm256_fnmadd_ps(l0, scale, p1);
    scale = _mm256_set1_ps(L[2]);
    p2 = _mm256_fnmadd_ps(l0, scale, p2);
    scale = _mm256_set1_ps(L[3]);
    p3 = _mm256_fnmadd_ps(l0, scale, p3);
    scale = _mm256_set1_ps(L[4]);
    p4 = _mm256_fnmadd_ps(l0, scale, p4);
    scale = _mm256_set1_ps(L[5]);
    p5 = _mm256_fnmadd_ps(l0, scale, p5);
    scale = _mm256_set1_ps(L[6]);
    p6 = _mm256_fnmadd_ps(l0, scale, p6);
    scale = _mm256_set1_ps(L[7]);
    p7 = _mm256_fnmadd_ps(l0, scale, p7);
    
    // Column 1
    f32 p1_arr[8]; _mm256_storeu_ps(p1_arr, p1);
    diag_val = 1.0f / sqrtf(p1_arr[1]);
    diag_vec = _mm256_set1_ps(diag_val);
    l1 = _mm256_mul_ps(p1, diag_vec);
    _mm256_storeu_ps(L + 8, l1);
    L[9] = diag_val;  // Fix diagonal (8+1)
    
    scale = _mm256_set1_ps(L[8+2]);
    p2 = _mm256_fnmadd_ps(l1, scale, p2);
    scale = _mm256_set1_ps(L[8+3]);
    p3 = _mm256_fnmadd_ps(l1, scale, p3);
    scale = _mm256_set1_ps(L[8+4]);
    p4 = _mm256_fnmadd_ps(l1, scale, p4);
    scale = _mm256_set1_ps(L[8+5]);
    p5 = _mm256_fnmadd_ps(l1, scale, p5);
    scale = _mm256_set1_ps(L[8+6]);
    p6 = _mm256_fnmadd_ps(l1, scale, p6);
    scale = _mm256_set1_ps(L[8+7]);
    p7 = _mm256_fnmadd_ps(l1, scale, p7);
    
    // Column 2
    f32 p2_arr[8]; _mm256_storeu_ps(p2_arr, p2);
    diag_val = 1.0f / sqrtf(p2_arr[2]);
    diag_vec = _mm256_set1_ps(diag_val);
    l2 = _mm256_mul_ps(p2, diag_vec);
    _mm256_storeu_ps(L + 16, l2);
    L[18] = diag_val;  // Fix diagonal (16+2)
    
    scale = _mm256_set1_ps(L[16+3]);
    p3 = _mm256_fnmadd_ps(l2, scale, p3);
    scale = _mm256_set1_ps(L[16+4]);
    p4 = _mm256_fnmadd_ps(l2, scale, p4);
    scale = _mm256_set1_ps(L[16+5]);
    p5 = _mm256_fnmadd_ps(l2, scale, p5);
    scale = _mm256_set1_ps(L[16+6]);
    p6 = _mm256_fnmadd_ps(l2, scale, p6);
    scale = _mm256_set1_ps(L[16+7]);
    p7 = _mm256_fnmadd_ps(l2, scale, p7);
    
    // Column 3
    f32 p3_arr[8]; _mm256_storeu_ps(p3_arr, p3);
    diag_val = 1.0f / sqrtf(p3_arr[3]);
    diag_vec = _mm256_set1_ps(diag_val);
    l3 = _mm256_mul_ps(p3, diag_vec);
    _mm256_storeu_ps(L + 24, l3);
    L[27] = diag_val;  // Fix diagonal (24+3)
    
    scale = _mm256_set1_ps(L[24+4]);
    p4 = _mm256_fnmadd_ps(l3, scale, p4);
    scale = _mm256_set1_ps(L[24+5]);
    p5 = _mm256_fnmadd_ps(l3, scale, p5);
    scale = _mm256_set1_ps(L[24+6]);
    p6 = _mm256_fnmadd_ps(l3, scale, p6);
    scale = _mm256_set1_ps(L[24+7]);
    p7 = _mm256_fnmadd_ps(l3, scale, p7);
    
    // Column 4
    f32 p4_arr[8]; _mm256_storeu_ps(p4_arr, p4);
    diag_val = 1.0f / sqrtf(p4_arr[4]);
    diag_vec = _mm256_set1_ps(diag_val);
    l4 = _mm256_mul_ps(p4, diag_vec);
    _mm256_storeu_ps(L + 32, l4);
    L[36] = diag_val;  // Fix diagonal (32+4)
    
    scale = _mm256_set1_ps(L[32+5]);
    p5 = _mm256_fnmadd_ps(l4, scale, p5);
    scale = _mm256_set1_ps(L[32+6]);
    p6 = _mm256_fnmadd_ps(l4, scale, p6);
    scale = _mm256_set1_ps(L[32+7]);
    p7 = _mm256_fnmadd_ps(l4, scale, p7);
    
    // Column 5
    f32 p5_arr[8]; _mm256_storeu_ps(p5_arr, p5);
    diag_val = 1.0f / sqrtf(p5_arr[5]);
    diag_vec = _mm256_set1_ps(diag_val);
    l5 = _mm256_mul_ps(p5, diag_vec);
    _mm256_storeu_ps(L + 40, l5);
    L[45] = diag_val;  // Fix diagonal (40+5)
    
    scale = _mm256_set1_ps(L[40+6]);
    p6 = _mm256_fnmadd_ps(l5, scale, p6);
    scale = _mm256_set1_ps(L[40+7]);
    p7 = _mm256_fnmadd_ps(l5, scale, p7);
    
    // Column 6
    f32 p6_arr[8]; _mm256_storeu_ps(p6_arr, p6);
    diag_val = 1.0f / sqrtf(p6_arr[6]);
    diag_vec = _mm256_set1_ps(diag_val);
    l6 = _mm256_mul_ps(p6, diag_vec);
    _mm256_storeu_ps(L + 48, l6);
    L[54] = diag_val;  // Fix diagonal (48+6)
    
    scale = _mm256_set1_ps(L[48+7]);
    p7 = _mm256_fnmadd_ps(l6, scale, p7);
    
    // Column 7
    f32 p7_arr[8]; _mm256_storeu_ps(p7_arr, p7);
    diag_val = 1.0f / sqrtf(p7_arr[7]);
    diag_vec = _mm256_set1_ps(diag_val);
    l7 = _mm256_mul_ps(p7, diag_vec);
    _mm256_storeu_ps(L + 56, l7);
    L[63] = diag_val;  // Fix diagonal (56+7)
}