    .text
    .globl _fma_mv_t_th8_r64
    .globl _fma_mv_n_th64
    .globl _fma_mv_n_th8
    .globl _fma_mv_t_th8
    .globl _fma_mv_n_th8_r32
    .globl _fma_mv_n_th8_r24
    .globl _fma_mv_n_th8_r16
    .p2align 2

// ==========================================
// _fma_mv_t_th8_r64 / _fma_mv_t_th8
// Accumulators: v0-v7, v16-v23 (Total 16)
// Scratch: v24-v31
// ==========================================
_fma_mv_t_th8_r64:
_fma_mv_t_th8:
    lsl x8, x4, #5
    lsl x9, x4, #2
    add x9, x0, x9
    .p2align 4
L_Rloop_t:
    mov x10, x1         
    mov x11, x2         
    mov x12, xzr        
    // Clear accumulators v0-v7, v16-v23
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0

    .p2align 4
L_Cloop_t:
    ldp q24, q25, [x11] // x data (using v24, v25)
    
    ldp q26, q27, [x10] // A data
    fmla v0.4s, v26.4s, v24.4s
    fmla v1.4s, v27.4s, v25.4s
    
    ldp q26, q27, [x10, #32] 
    fmla v2.4s, v26.4s, v24.4s
    fmla v3.4s, v27.4s, v25.4s
    
    ldp q26, q27, [x10, #64] 
    fmla v4.4s, v26.4s, v24.4s
    fmla v5.4s, v27.4s, v25.4s
    
    ldp q26, q27, [x10, #96] 
    fmla v6.4s, v26.4s, v24.4s
    fmla v7.4s, v27.4s, v25.4s
    
    ldp q26, q27, [x10, #128] 
    fmla v16.4s, v26.4s, v24.4s
    fmla v17.4s, v27.4s, v25.4s
    
    ldp q26, q27, [x10, #160] 
    fmla v18.4s, v26.4s, v24.4s
    fmla v19.4s, v27.4s, v25.4s
    
    ldp q26, q27, [x10, #192] 
    fmla v20.4s, v26.4s, v24.4s
    fmla v21.4s, v27.4s, v25.4s
    
    ldp q26, q27, [x10, #224] 
    fmla v22.4s, v26.4s, v24.4s
    fmla v23.4s, v27.4s, v25.4s
    
    add x10, x10, x8   
    add x12, x12, #8   
    add x11, x11, #32  
    cmp x12, x3        
    b.ne L_Cloop_t

    // Reduction
    fadd v0.4s, v0.4s, v1.4s
    fadd v2.4s, v2.4s, v3.4s
    fadd v4.4s, v4.4s, v5.4s
    fadd v6.4s, v6.4s, v7.4s
    fadd v16.4s, v16.4s, v17.4s
    fadd v18.4s, v18.4s, v19.4s
    fadd v20.4s, v20.4s, v21.4s
    fadd v22.4s, v22.4s, v23.4s

    fadd v0.4s, v0.4s, v16.4s
    fadd v2.4s, v2.4s, v18.4s
    fadd v4.4s, v4.4s, v20.4s
    fadd v6.4s, v6.4s, v22.4s // 4 left

    faddp v0.4s, v0.4s, v2.4s // 0+1, 2+3
    faddp v4.4s, v4.4s, v6.4s // 4+5, 6+7
    faddp v0.4s, v0.4s, v4.4s // Final reduction

    faddp v0.4s, v0.4s, v0.4s // Reduce across lanes? No pairwise adds reduce vector to vector.
    // Wait, original reduction:
    // faddp v0, v0, v2
    // faddp v4, v4, v6 ...
    // faddp v0, v0, v4
    // ldp q16, q17 [x0]. 
    // Wait, q16, q17 were y.
    
    // We ended up with v0.4s containing 4 sums? No.
    // faddp vAd.4s, vA.4s, vB.4s -> vAd[0] = vA[0]+vA[1], vAd[1]=vA[2]+vA[3], vAd[2]=vB[0]+vB[1]...
    // We need 8 results for 8 columns?
    // t_th8 means y += A^T x. y is of size cols.
    // We process 1 col of y (8 floats) at a time? No.
    // L_Cloop sums over K dimension. 
    // We maintain 16 accs. That's 64 floats.
    // We load x[k...k+7]. 
    // We load A... wait.
    // t_th8: Each iteration of CLoop processes 8 rows of A (which are 8 cols of A^T).
    // And 8 elements of x.
    // But we are accumulating into WHAT?
    // We are computing 8 elements of y?
    // Stride x8 is cols. A is stored in tiles.
    // If we process 8 rows of A...
    // A[0] is Tile 0 (8x8).
    // So we are computing partial sums for 8 columns of y?
    // Yes. But we are iterating K.
    // So we need to reduce the 16 accumulators into 8 final values (stored in 2 q-regs).
    
    // Previous Code:
    // fadd v0, v0, v1 (Sum pairs)
    // ...
    // faddp v0, v0, v2 
    // ...
    // faddp v0, v0, v4 (Final)
    // ldp q16, q17, [x0] (Load y)
    // fadd v16, v16, v0
    // fadd v17, v17, v8
    
    // New registers:
    // Pairs: (0,1), (2,3), (4,5), (6,7), (16,17), (18,19), (20,21), (22,23).
    // Sums in: 0, 2, 4, 6, 16, 18, 20, 22.
    // faddp v0, v0, v2
    // faddp v4, v4, v6
    // faddp v16, v16, v18
    // faddp v20, v20, v22
    //
    // faddp v0, v0, v4
    // faddp v16, v16, v20
    //
    // Result in v0, v16.
    
    faddp v0.4s, v0.4s, v2.4s
    faddp v4.4s, v4.4s, v6.4s
    faddp v16.4s, v16.4s, v18.4s
    faddp v20.4s, v20.4s, v22.4s
    
    faddp v0.4s, v0.4s, v4.4s
    faddp v16.4s, v16.4s, v20.4s
    
    ldp q24, q25, [x0]
    fadd v24.4s, v24.4s, v0.4s
    fadd v25.4s, v25.4s, v16.4s
    stp q24, q25, [x0]

    add x0, x0, #32    
    add x1, x1, #256   
    cmp x0, x9
    b.ne L_Rloop_t
    ret

// ==========================================
// _fma_mv_n_th64
// Accumulators: v0-v7, v16-v23
// ==========================================
_fma_mv_n_th64:
    lsl x9, x3, #2
    add x9, x0, x9
    .p2align 4
L_Rloop_n64:
    mov x11, x2         
    mov x12, xzr        
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q16, q17, [x0, #128] // Was v8, v9
    ldp q18, q19, [x0, #160] // Was v10, v11
    ldp q20, q21, [x0, #192] // Was v12, v13
    ldp q22, q23, [x0, #224] // Was v14, v15
    .p2align 4
L_Cloop_n64:
    ldr q24, [x11] // x loaded into v24
    
    // x[0]
    ldp q26, q27, [x1] // A loaded into v26, v27
    fmla v0.4s, v26.4s, v24.s[0]
    fmla v1.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x1, #32]
    fmla v2.4s, v26.4s, v24.s[0]
    fmla v3.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x1, #64]
    fmla v4.4s, v26.4s, v24.s[0]
    fmla v5.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x1, #96]
    fmla v6.4s, v26.4s, v24.s[0]
    fmla v7.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x1, #128]
    fmla v16.4s, v26.4s, v24.s[0]
    fmla v17.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x1, #160]
    fmla v18.4s, v26.4s, v24.s[0]
    fmla v19.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x1, #192]
    fmla v20.4s, v26.4s, v24.s[0]
    fmla v21.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x1, #224]
    fmla v22.4s, v26.4s, v24.s[0]
    fmla v23.4s, v27.4s, v24.s[0]
    add x1, x1, #256

    // x[1]
    ldp q26, q27, [x1]
    fmla v0.4s, v26.4s, v24.s[1]
    fmla v1.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x1, #32]
    fmla v2.4s, v26.4s, v24.s[1]
    fmla v3.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x1, #64]
    fmla v4.4s, v26.4s, v24.s[1]
    fmla v5.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x1, #96]
    fmla v6.4s, v26.4s, v24.s[1]
    fmla v7.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x1, #128]
    fmla v16.4s, v26.4s, v24.s[1]
    fmla v17.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x1, #160]
    fmla v18.4s, v26.4s, v24.s[1]
    fmla v19.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x1, #192]
    fmla v20.4s, v26.4s, v24.s[1]
    fmla v21.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x1, #224]
    fmla v22.4s, v26.4s, v24.s[1]
    fmla v23.4s, v27.4s, v24.s[1]
    add x1, x1, #256

    // x[2]
    ldp q26, q27, [x1]
    fmla v0.4s, v26.4s, v24.s[2]
    fmla v1.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x1, #32]
    fmla v2.4s, v26.4s, v24.s[2]
    fmla v3.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x1, #64]
    fmla v4.4s, v26.4s, v24.s[2]
    fmla v5.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x1, #96]
    fmla v6.4s, v26.4s, v24.s[2]
    fmla v7.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x1, #128]
    fmla v16.4s, v26.4s, v24.s[2]
    fmla v17.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x1, #160]
    fmla v18.4s, v26.4s, v24.s[2]
    fmla v19.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x1, #192]
    fmla v20.4s, v26.4s, v24.s[2]
    fmla v21.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x1, #224]
    fmla v22.4s, v26.4s, v24.s[2]
    fmla v23.4s, v27.4s, v24.s[2]
    add x1, x1, #256

    // x[3]
    ldp q26, q27, [x1]
    fmla v0.4s, v26.4s, v24.s[3]
    fmla v1.4s, v27.4s, v24.s[3]
    ldp q26, q27, [x1, #32]
    fmla v2.4s, v26.4s, v24.s[3]
    fmla v3.4s, v27.4s, v24.s[3]
    ldp q26, q27, [x1, #64]
    fmla v4.4s, v26.4s, v24.s[3]
    fmla v5.4s, v27.4s, v24.s[3]
    ldp q26, q27, [x1, #96]
    fmla v6.4s, v26.4s, v24.s[3]
    fmla v7.4s, v27.4s, v24.s[3]
    ldp q26, q27, [x1, #128]
    fmla v16.4s, v26.4s, v24.s[3]
    fmla v17.4s, v27.4s, v24.s[3]
    ldp q26, q27, [x1, #160]
    fmla v18.4s, v26.4s, v24.s[3]
    fmla v19.4s, v27.4s, v24.s[3]
    ldp q26, q27, [x1, #192]
    fmla v20.4s, v26.4s, v24.s[3]
    fmla v21.4s, v27.4s, v24.s[3]
    ldp q26, q27, [x1, #224]
    fmla v22.4s, v26.4s, v24.s[3]
    fmla v23.4s, v27.4s, v24.s[3]
    add x1, x1, #256

    add x12, x12, #4
    add x11, x11, #16
    cmp x12, x4         
    b.ne L_Cloop_n64
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q16, q17, [x0, #128]
    stp q18, q19, [x0, #160]
    stp q20, q21, [x0, #192]
    stp q22, q23, [x0, #224]
    add x0, x0, #256
    cmp x0, x9
    b.ne L_Rloop_n64
    ret

// _fma_mv_n_th8
_fma_mv_n_th8:
    lsl x9, x3, #2
    add x9, x0, x9 
    lsl x8, x4, #5
    .p2align 4
L_Rloop_n8:
    mov x11, x2 
    mov x12, xzr 
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q16, q17, [x0, #128]
    ldp q18, q19, [x0, #160]
    ldp q20, q21, [x0, #192]
    ldp q22, q23, [x0, #224]

    mov x5, x1 
    add x10, x5, #0         
    add x13, x5, x8         
    add x14, x5, x8, lsl #1 
    add x15, x13, x8, lsl #1 
    add x16, x5, x8, lsl #2 
    add x17, x13, x8, lsl #2 
    add x5, x14, x8, lsl #2 
    add x6, x15, x8, lsl #2 

    .p2align 4
L_Cloop_n8:
    ldr q24, [x11], #16 

    // Tile 0 (v0, v1)
    ldp q26, q27, [x10]
    fmla v0.4s, v26.4s, v24.s[0]
    fmla v1.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x10, #32]
    fmla v0.4s, v26.4s, v24.s[1]
    fmla v1.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x10, #64]
    fmla v0.4s, v26.4s, v24.s[2]
    fmla v1.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x10, #96]
    fmla v0.4s, v26.4s, v24.s[3]
    fmla v1.4s, v27.4s, v24.s[3]
    add x10, x10, #128

    // Tile 1 (v2, v3)
    ldp q26, q27, [x13]
    fmla v2.4s, v26.4s, v24.s[0]
    fmla v3.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x13, #32]
    fmla v2.4s, v26.4s, v24.s[1]
    fmla v3.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x13, #64]
    fmla v2.4s, v26.4s, v24.s[2]
    fmla v3.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x13, #96]
    fmla v2.4s, v26.4s, v24.s[3]
    fmla v3.4s, v27.4s, v24.s[3]
    add x13, x13, #128

    // Tile 2 (v4, v5)
    ldp q26, q27, [x14]
    fmla v4.4s, v26.4s, v24.s[0]
    fmla v5.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x14, #32]
    fmla v4.4s, v26.4s, v24.s[1]
    fmla v5.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x14, #64]
    fmla v4.4s, v26.4s, v24.s[2]
    fmla v5.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x14, #96]
    fmla v4.4s, v26.4s, v24.s[3]
    fmla v5.4s, v27.4s, v24.s[3]
    add x14, x14, #128

    // Tile 3 (v6, v7)
    ldp q26, q27, [x15]
    fmla v6.4s, v26.4s, v24.s[0]
    fmla v7.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x15, #32]
    fmla v6.4s, v26.4s, v24.s[1]
    fmla v7.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x15, #64]
    fmla v6.4s, v26.4s, v24.s[2]
    fmla v7.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x15, #96]
    fmla v6.4s, v26.4s, v24.s[3]
    fmla v7.4s, v27.4s, v24.s[3]
    add x15, x15, #128

    // Tile 4 (v16, v17)
    ldp q26, q27, [x16]
    fmla v16.4s, v26.4s, v24.s[0]
    fmla v17.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x16, #32]
    fmla v16.4s, v26.4s, v24.s[1]
    fmla v17.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x16, #64]
    fmla v16.4s, v26.4s, v24.s[2]
    fmla v17.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x16, #96]
    fmla v16.4s, v26.4s, v24.s[3]
    fmla v17.4s, v27.4s, v24.s[3]
    add x16, x16, #128

    // Tile 5 (v18, v19)
    ldp q26, q27, [x17]
    fmla v18.4s, v26.4s, v24.s[0]
    fmla v19.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x17, #32]
    fmla v18.4s, v26.4s, v24.s[1]
    fmla v19.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x17, #64]
    fmla v18.4s, v26.4s, v24.s[2]
    fmla v19.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x17, #96]
    fmla v18.4s, v26.4s, v24.s[3]
    fmla v19.4s, v27.4s, v24.s[3]
    add x17, x17, #128

    // Tile 6 (v20, v21)
    ldp q26, q27, [x5]
    fmla v20.4s, v26.4s, v24.s[0]
    fmla v21.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x5, #32]
    fmla v20.4s, v26.4s, v24.s[1]
    fmla v21.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x5, #64]
    fmla v20.4s, v26.4s, v24.s[2]
    fmla v21.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x5, #96]
    fmla v20.4s, v26.4s, v24.s[3]
    fmla v21.4s, v27.4s, v24.s[3]
    add x5, x5, #128

    // Tile 7 (v22, v23)
    ldp q26, q27, [x6]
    fmla v22.4s, v26.4s, v24.s[0]
    fmla v23.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x6, #32]
    fmla v22.4s, v26.4s, v24.s[1]
    fmla v23.4s, v27.4s, v24.s[1]
    ldp q26, q27, [x6, #64]
    fmla v22.4s, v26.4s, v24.s[2]
    fmla v23.4s, v27.4s, v24.s[2]
    ldp q26, q27, [x6, #96]
    fmla v22.4s, v26.4s, v24.s[3]
    fmla v23.4s, v27.4s, v24.s[3]
    add x6, x6, #128

    add x12, x12, #4
    cmp x12, x4
    b.ne L_Cloop_n8

    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q16, q17, [x0, #128]
    stp q18, q19, [x0, #160]
    stp q20, q21, [x0, #192]
    stp q22, q23, [x0, #224]

    add x0, x0, #256
    add x7, x8, x8 
    lsl x7, x7, #2 
    add x1, x1, x7
    cmp x0, x9
    b.ne L_Rloop_n8
    ret

// _fma_mv_n_th8_r32
_fma_mv_n_th8_r32:
    lsl x9, x3, #2
    add x9, x0, x9
    lsl x8, x4, #5
    .p2align 4
L_Rloop_n8_32:
    mov x11, x2 
    mov x12, xzr
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    // Accumulators for second update: v16-v23 (instead of v8-v15)
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    mov x10, x1
    add x13, x10, x8
    add x14, x10, x8, lsl #1
    add x15, x13, x8, lsl #1
    .p2align 4
L_Cloop_n8_32:
    ldr s24, [x11]
    ldr s25, [x11, #4]
    add x11, x11, #8

    // Tile 0
    ldp q26, q27, [x10]
    fmla v0.4s, v26.4s, v24.s[0]
    fmla v1.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x10, #32]
    fmla v16.4s, v26.4s, v25.s[0]
    fmla v17.4s, v27.4s, v25.s[0]
    add x10, x10, #64

    // Tile 1
    ldp q26, q27, [x13]
    fmla v2.4s, v26.4s, v24.s[0]
    fmla v3.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x13, #32]
    fmla v18.4s, v26.4s, v25.s[0]
    fmla v19.4s, v27.4s, v25.s[0]
    add x13, x13, #64

    // Tile 2
    ldp q26, q27, [x14]
    fmla v4.4s, v26.4s, v24.s[0]
    fmla v5.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x14, #32]
    fmla v20.4s, v26.4s, v25.s[0]
    fmla v21.4s, v27.4s, v25.s[0]
    add x14, x14, #64

    // Tile 3
    ldp q26, q27, [x15]
    fmla v6.4s, v26.4s, v24.s[0]
    fmla v7.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x15, #32]
    fmla v22.4s, v26.4s, v25.s[0]
    fmla v23.4s, v27.4s, v25.s[0]
    add x15, x15, #64

    add x12, x12, #2
    cmp x12, x4
    b.ne L_Cloop_n8_32
    fadd v0.4s, v0.4s, v16.4s
    fadd v1.4s, v1.4s, v17.4s
    fadd v2.4s, v2.4s, v18.4s
    fadd v3.4s, v3.4s, v19.4s
    fadd v4.4s, v4.4s, v20.4s
    fadd v5.4s, v5.4s, v21.4s
    fadd v6.4s, v6.4s, v22.4s
    fadd v7.4s, v7.4s, v23.4s
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    add x0, x0, #128
    lsl x7, x8, #2
    add x1, x1, x7
    cmp x0, x9
    b.ne L_Rloop_n8_32
    ret

// _fma_mv_n_th8_r24
_fma_mv_n_th8_r24:
    lsl x9, x3, #2
    add x9, x0, x9
    lsl x8, x4, #5
    .p2align 4
L_Rloop_n8_24:
    mov x11, x2 
    mov x12, xzr
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    // Use v16-v21 for C1, v22-v23+v28-v31 for C2? No.
    // 24 rows = 3 tiles => 6 vectors.
    // C0: v0-v5.
    // C1: v16-v21.
    // C2: v22-v23 (out), need 4 more. v28-v31?
    // We can use v6, v7 since they are free (we only load 6 vectors for y).
    // So:
    // C0 (y): v0-v5.
    // C1: v16-v21.
    // C2: v22-v23, v6-v7 (from low bank), v28-v29?
    // Wait, let's keep it simple.
    // Free: v6, v7, (v8-v15 NO), v22, v23, v28, v29, v30, v31.
    // C2: v6, v7, v22, v23, v28, v29.
    
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    
    movi v6.4s, #0 // Using lower regs
    movi v7.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    movi v28.4s, #0
    movi v29.4s, #0
    
    mov x10, x1
    add x13, x10, x8 
    add x14, x10, x8, lsl #1
    .p2align 4
L_Cloop_n8_24:
    ldr s24, [x11]
    ldr s25, [x11, #4]
    ldr s26, [x11, #8]
    add x11, x11, #12

    // Tile 0
    ldp q26, q27, [x10] // v0, v1 (C0)
    fmla v0.4s, v26.4s, v24.s[0]
    fmla v1.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x10, #32] // v16, v17 (C1)
    fmla v16.4s, v26.4s, v25.s[0]
    fmla v17.4s, v27.4s, v25.s[0]
    ldp q26, q27, [x10, #64] // v6, v7 (C2)
    fmla v6.4s, v26.4s, v26.s[0]
    fmla v7.4s, v27.4s, v26.s[0]
    add x10, x10, #96

    // Tile 1
    ldp q26, q27, [x13] // v2, v3
    fmla v2.4s, v26.4s, v24.s[0]
    fmla v3.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x13, #32] // v18, v19
    fmla v18.4s, v26.4s, v25.s[0]
    fmla v19.4s, v27.4s, v25.s[0]
    ldp q26, q27, [x13, #64] // v22, v23
    fmla v22.4s, v26.4s, v26.s[0]
    fmla v23.4s, v27.4s, v26.s[0]
    add x13, x13, #96

    // Tile 2
    ldp q26, q27, [x14] // v4, v5
    fmla v4.4s, v26.4s, v24.s[0]
    fmla v5.4s, v27.4s, v24.s[0]
    ldp q26, q27, [x14, #32] // v20, v21
    fmla v20.4s, v26.4s, v25.s[0]
    fmla v21.4s, v27.4s, v25.s[0]
    ldp q26, q27, [x14, #64] // v28, v29
    fmla v28.4s, v26.4s, v26.s[0]
    fmla v29.4s, v27.4s, v26.s[0]
    add x14, x14, #96

    add x12, x12, #3
    cmp x12, x4
    b.ne L_Cloop_n8_24
    fadd v0.4s, v0.4s, v16.4s
    fadd v1.4s, v1.4s, v17.4s
    fadd v2.4s, v2.4s, v18.4s
    fadd v3.4s, v3.4s, v19.4s
    fadd v4.4s, v4.4s, v20.4s
    fadd v5.4s, v5.4s, v21.4s
    fadd v0.4s, v0.4s, v6.4s
    fadd v1.4s, v1.4s, v7.4s
    fadd v2.4s, v2.4s, v22.4s
    fadd v3.4s, v3.4s, v23.4s
    fadd v4.4s, v4.4s, v28.4s
    fadd v5.4s, v5.4s, v29.4s
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    add x0, x0, #96
    add x1, x1, x8
    add x1, x1, x8
    add x1, x1, x8
    cmp x0, x9
    b.ne L_Rloop_n8_24
    ret

// _fma_mv_n_th8_r16
_fma_mv_n_th8_r16:
    lsl x9, x3, #2
    add x9, x0, x9
    lsl x8, x4, #5
    .p2align 4
L_Rloop_n8_16:
    mov x11, x2 
    mov x12, xzr
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    mov x10, x1
    add x13, x10, x8 
    .p2align 4
L_Cloop_n8_16:
    ldp s24, s25, [x11]
    ldp s26, s27, [x11, #8]
    add x11, x11, #16
    ldp q28, q29, [x10]       
    fmla v0.4s, v28.4s, v24.s[0]
    fmla v1.4s, v29.4s, v24.s[0]
    ldp q28, q29, [x10, #32]  
    fmla v4.4s, v28.4s, v25.s[0]
    fmla v5.4s, v29.4s, v25.s[0]
    ldp q28, q29, [x10, #64]  
    fmla v6.4s, v28.4s, v26.s[0]
    fmla v7.4s, v29.4s, v26.s[0]
    ldp q28, q29, [x10, #96]  
    fmla v16.4s, v28.4s, v27.s[0]
    fmla v17.4s, v29.4s, v27.s[0]
    add x10, x10, #128
    ldp q28, q29, [x13]       
    fmla v2.4s, v28.4s, v24.s[0]
    fmla v3.4s, v29.4s, v24.s[0]
    ldp q28, q29, [x13, #32]  
    fmla v18.4s, v28.4s, v25.s[0]
    fmla v19.4s, v29.4s, v25.s[0]
    ldp q28, q29, [x13, #64]  
    fmla v20.4s, v28.4s, v26.s[0]
    fmla v21.4s, v29.4s, v26.s[0]
    ldp q28, q29, [x13, #96]  
    fmla v22.4s, v28.4s, v27.s[0]
    fmla v23.4s, v29.4s, v27.s[0]
    add x13, x13, #128
    add x12, x12, #4
    cmp x12, x4
    b.ne L_Cloop_n8_16
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v0.4s, v0.4s, v6.4s
    fadd v1.4s, v1.4s, v7.4s
    fadd v0.4s, v0.4s, v16.4s
    fadd v1.4s, v1.4s, v17.4s
    fadd v2.4s, v2.4s, v18.4s
    fadd v3.4s, v3.4s, v19.4s
    fadd v2.4s, v2.4s, v20.4s
    fadd v3.4s, v3.4s, v21.4s
    fadd v2.4s, v2.4s, v22.4s
    fadd v3.4s, v3.4s, v23.4s
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    add x1, x1, x8
    add x1, x1, x8 
    cmp x0, x9
    b.ne L_Rloop_n8_16
    ret