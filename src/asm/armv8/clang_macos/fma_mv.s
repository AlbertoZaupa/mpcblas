    .text
    .globl _fma_mv_t_th8_r64
    .globl _fma_mv_n_th64
    .globl _fma_mv_n_th8
    .globl _fma_mv_t_th8
    .globl _fma_mv_n_th8_r32
    .globl _fma_mv_n_th8_r24
    .globl _fma_mv_n_th8_r16
    .p2align 2

// _fma_mv_t_th8_r64 (unchanged)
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
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
    .p2align 4
L_Cloop_t:
    ldp q16, q17, [x11] 
    ldp q18, q19, [x10] 
    fmla v0.4s, v18.4s, v16.4s
    fmla v1.4s, v19.4s, v17.4s
    ldp q18, q19, [x10, #32] 
    fmla v2.4s, v18.4s, v16.4s
    fmla v3.4s, v19.4s, v17.4s
    ldp q18, q19, [x10, #64] 
    fmla v4.4s, v18.4s, v16.4s
    fmla v5.4s, v19.4s, v17.4s
    ldp q18, q19, [x10, #96] 
    fmla v6.4s, v18.4s, v16.4s
    fmla v7.4s, v19.4s, v17.4s
    ldp q18, q19, [x10, #128] 
    fmla v8.4s, v18.4s, v16.4s
    fmla v9.4s, v19.4s, v17.4s
    ldp q18, q19, [x10, #160] 
    fmla v10.4s, v18.4s, v16.4s
    fmla v11.4s, v19.4s, v17.4s
    ldp q18, q19, [x10, #192] 
    fmla v12.4s, v18.4s, v16.4s
    fmla v13.4s, v19.4s, v17.4s
    ldp q18, q19, [x10, #224] 
    fmla v14.4s, v18.4s, v16.4s
    fmla v15.4s, v19.4s, v17.4s
    add x10, x10, x8   
    add x12, x12, #8   
    add x11, x11, #32  
    cmp x12, x3        
    b.ne L_Cloop_t
    fadd v0.4s, v0.4s, v1.4s
    fadd v2.4s, v2.4s, v3.4s
    fadd v4.4s, v4.4s, v5.4s
    fadd v6.4s, v6.4s, v7.4s
    fadd v8.4s, v8.4s, v9.4s
    fadd v10.4s, v10.4s, v11.4s
    fadd v12.4s, v12.4s, v13.4s
    fadd v14.4s, v14.4s, v15.4s
    faddp v0.4s, v0.4s, v2.4s
    faddp v4.4s, v4.4s, v6.4s
    faddp v8.4s, v8.4s, v10.4s
    faddp v12.4s, v12.4s, v14.4s
    faddp v0.4s, v0.4s, v4.4s
    faddp v8.4s, v8.4s, v12.4s
    ldp q16, q17, [x0]
    fadd v16.4s, v16.4s, v0.4s
    fadd v17.4s, v17.4s, v8.4s
    stp q16, q17, [x0]
    add x0, x0, #32    
    add x1, x1, #256   
    cmp x0, x9
    b.ne L_Rloop_t
    ret

// _fma_mv_n_th64 (unchanged)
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
    ldp q8, q9, [x0, #128]
    ldp q10, q11, [x0, #160]
    ldp q12, q13, [x0, #192]
    ldp q14, q15, [x0, #224]
    .p2align 4
L_Cloop_n64:
    ldr q24, [x11] 
    ldp q16, q17, [x1]
    fmla v0.4s, v16.4s, v24.s[0]
    fmla v1.4s, v17.4s, v24.s[0]
    ldp q16, q17, [x1, #32]
    fmla v2.4s, v16.4s, v24.s[0]
    fmla v3.4s, v17.4s, v24.s[0]
    ldp q16, q17, [x1, #64]
    fmla v4.4s, v16.4s, v24.s[0]
    fmla v5.4s, v17.4s, v24.s[0]
    ldp q16, q17, [x1, #96]
    fmla v6.4s, v16.4s, v24.s[0]
    fmla v7.4s, v17.4s, v24.s[0]
    ldp q16, q17, [x1, #128]
    fmla v8.4s, v16.4s, v24.s[0]
    fmla v9.4s, v17.4s, v24.s[0]
    ldp q16, q17, [x1, #160]
    fmla v10.4s, v16.4s, v24.s[0]
    fmla v11.4s, v17.4s, v24.s[0]
    ldp q16, q17, [x1, #192]
    fmla v12.4s, v16.4s, v24.s[0]
    fmla v13.4s, v17.4s, v24.s[0]
    ldp q16, q17, [x1, #224]
    fmla v14.4s, v16.4s, v24.s[0]
    fmla v15.4s, v17.4s, v24.s[0]
    add x1, x1, #256
    ldp q16, q17, [x1]
    fmla v0.4s, v16.4s, v24.s[1]
    fmla v1.4s, v17.4s, v24.s[1]
    ldp q16, q17, [x1, #32]
    fmla v2.4s, v16.4s, v24.s[1]
    fmla v3.4s, v17.4s, v24.s[1]
    ldp q16, q17, [x1, #64]
    fmla v4.4s, v16.4s, v24.s[1]
    fmla v5.4s, v17.4s, v24.s[1]
    ldp q16, q17, [x1, #96]
    fmla v6.4s, v16.4s, v24.s[1]
    fmla v7.4s, v17.4s, v24.s[1]
    ldp q16, q17, [x1, #128]
    fmla v8.4s, v16.4s, v24.s[1]
    fmla v9.4s, v17.4s, v24.s[1]
    ldp q16, q17, [x1, #160]
    fmla v10.4s, v16.4s, v24.s[1]
    fmla v11.4s, v17.4s, v24.s[1]
    ldp q16, q17, [x1, #192]
    fmla v12.4s, v16.4s, v24.s[1]
    fmla v13.4s, v17.4s, v24.s[1]
    ldp q16, q17, [x1, #224]
    fmla v14.4s, v16.4s, v24.s[1]
    fmla v15.4s, v17.4s, v24.s[1]
    add x1, x1, #256
    ldp q16, q17, [x1]
    fmla v0.4s, v16.4s, v24.s[2]
    fmla v1.4s, v17.4s, v24.s[2]
    ldp q16, q17, [x1, #32]
    fmla v2.4s, v16.4s, v24.s[2]
    fmla v3.4s, v17.4s, v24.s[2]
    ldp q16, q17, [x1, #64]
    fmla v4.4s, v16.4s, v24.s[2]
    fmla v5.4s, v17.4s, v24.s[2]
    ldp q16, q17, [x1, #96]
    fmla v6.4s, v16.4s, v24.s[2]
    fmla v7.4s, v17.4s, v24.s[2]
    ldp q16, q17, [x1, #128]
    fmla v8.4s, v16.4s, v24.s[2]
    fmla v9.4s, v17.4s, v24.s[2]
    ldp q16, q17, [x1, #160]
    fmla v10.4s, v16.4s, v24.s[2]
    fmla v11.4s, v17.4s, v24.s[2]
    ldp q16, q17, [x1, #192]
    fmla v12.4s, v16.4s, v24.s[2]
    fmla v13.4s, v17.4s, v24.s[2]
    ldp q16, q17, [x1, #224]
    fmla v14.4s, v16.4s, v24.s[2]
    fmla v15.4s, v17.4s, v24.s[2]
    add x1, x1, #256
    ldp q16, q17, [x1]
    fmla v0.4s, v16.4s, v24.s[3]
    fmla v1.4s, v17.4s, v24.s[3]
    ldp q16, q17, [x1, #32]
    fmla v2.4s, v16.4s, v24.s[3]
    fmla v3.4s, v17.4s, v24.s[3]
    ldp q16, q17, [x1, #64]
    fmla v4.4s, v16.4s, v24.s[3]
    fmla v5.4s, v17.4s, v24.s[3]
    ldp q16, q17, [x1, #96]
    fmla v6.4s, v16.4s, v24.s[3]
    fmla v7.4s, v17.4s, v24.s[3]
    ldp q16, q17, [x1, #128]
    fmla v8.4s, v16.4s, v24.s[3]
    fmla v9.4s, v17.4s, v24.s[3]
    ldp q16, q17, [x1, #160]
    fmla v10.4s, v16.4s, v24.s[3]
    fmla v11.4s, v17.4s, v24.s[3]
    ldp q16, q17, [x1, #192]
    fmla v12.4s, v16.4s, v24.s[3]
    fmla v13.4s, v17.4s, v24.s[3]
    ldp q16, q17, [x1, #224]
    fmla v14.4s, v16.4s, v24.s[3]
    fmla v15.4s, v17.4s, v24.s[3]
    add x1, x1, #256
    add x12, x12, #4
    add x11, x11, #16
    cmp x12, x4         
    b.ne L_Cloop_n64
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q8, q9, [x0, #128]
    stp q10, q11, [x0, #160]
    stp q12, q13, [x0, #192]
    stp q14, q15, [x0, #224]
    add x0, x0, #256
    cmp x0, x9
    b.ne L_Rloop_n64
    ret

// _fma_mv_n_th8 (Tile-Major Optimization)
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
    ldp q8, q9, [x0, #128]
    ldp q10, q11, [x0, #160]
    ldp q12, q13, [x0, #192]
    ldp q14, q15, [x0, #224]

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

    // Tile 0
    ldp q21, q22, [x10]
    fmla v0.4s, v21.4s, v24.s[0]
    fmla v1.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x10, #32]
    fmla v0.4s, v21.4s, v24.s[1]
    fmla v1.4s, v22.4s, v24.s[1]
    ldp q21, q22, [x10, #64]
    fmla v0.4s, v21.4s, v24.s[2]
    fmla v1.4s, v22.4s, v24.s[2]
    ldp q21, q22, [x10, #96]
    fmla v0.4s, v21.4s, v24.s[3]
    fmla v1.4s, v22.4s, v24.s[3]
    add x10, x10, #128

    // Tile 1
    ldp q21, q22, [x13]
    fmla v2.4s, v21.4s, v24.s[0]
    fmla v3.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x13, #32]
    fmla v2.4s, v21.4s, v24.s[1]
    fmla v3.4s, v22.4s, v24.s[1]
    ldp q21, q22, [x13, #64]
    fmla v2.4s, v21.4s, v24.s[2]
    fmla v3.4s, v22.4s, v24.s[2]
    ldp q21, q22, [x13, #96]
    fmla v2.4s, v21.4s, v24.s[3]
    fmla v3.4s, v22.4s, v24.s[3]
    add x13, x13, #128

    // Tile 2
    ldp q21, q22, [x14]
    fmla v4.4s, v21.4s, v24.s[0]
    fmla v5.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x14, #32]
    fmla v4.4s, v21.4s, v24.s[1]
    fmla v5.4s, v22.4s, v24.s[1]
    ldp q21, q22, [x14, #64]
    fmla v4.4s, v21.4s, v24.s[2]
    fmla v5.4s, v22.4s, v24.s[2]
    ldp q21, q22, [x14, #96]
    fmla v4.4s, v21.4s, v24.s[3]
    fmla v5.4s, v22.4s, v24.s[3]
    add x14, x14, #128

    // Tile 3
    ldp q21, q22, [x15]
    fmla v6.4s, v21.4s, v24.s[0]
    fmla v7.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x15, #32]
    fmla v6.4s, v21.4s, v24.s[1]
    fmla v7.4s, v22.4s, v24.s[1]
    ldp q21, q22, [x15, #64]
    fmla v6.4s, v21.4s, v24.s[2]
    fmla v7.4s, v22.4s, v24.s[2]
    ldp q21, q22, [x15, #96]
    fmla v6.4s, v21.4s, v24.s[3]
    fmla v7.4s, v22.4s, v24.s[3]
    add x15, x15, #128

    // Tile 4
    ldp q21, q22, [x16]
    fmla v8.4s, v21.4s, v24.s[0]
    fmla v9.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x16, #32]
    fmla v8.4s, v21.4s, v24.s[1]
    fmla v9.4s, v22.4s, v24.s[1]
    ldp q21, q22, [x16, #64]
    fmla v8.4s, v21.4s, v24.s[2]
    fmla v9.4s, v22.4s, v24.s[2]
    ldp q21, q22, [x16, #96]
    fmla v8.4s, v21.4s, v24.s[3]
    fmla v9.4s, v22.4s, v24.s[3]
    add x16, x16, #128

    // Tile 5
    ldp q21, q22, [x17]
    fmla v10.4s, v21.4s, v24.s[0]
    fmla v11.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x17, #32]
    fmla v10.4s, v21.4s, v24.s[1]
    fmla v11.4s, v22.4s, v24.s[1]
    ldp q21, q22, [x17, #64]
    fmla v10.4s, v21.4s, v24.s[2]
    fmla v11.4s, v22.4s, v24.s[2]
    ldp q21, q22, [x17, #96]
    fmla v10.4s, v21.4s, v24.s[3]
    fmla v11.4s, v22.4s, v24.s[3]
    add x17, x17, #128

    // Tile 6 (x5)
    ldp q21, q22, [x5]
    fmla v12.4s, v21.4s, v24.s[0]
    fmla v13.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x5, #32]
    fmla v12.4s, v21.4s, v24.s[1]
    fmla v13.4s, v22.4s, v24.s[1]
    ldp q21, q22, [x5, #64]
    fmla v12.4s, v21.4s, v24.s[2]
    fmla v13.4s, v22.4s, v24.s[2]
    ldp q21, q22, [x5, #96]
    fmla v12.4s, v21.4s, v24.s[3]
    fmla v13.4s, v22.4s, v24.s[3]
    add x5, x5, #128

    // Tile 7 (x6)
    ldp q21, q22, [x6]
    fmla v14.4s, v21.4s, v24.s[0]
    fmla v15.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x6, #32]
    fmla v14.4s, v21.4s, v24.s[1]
    fmla v15.4s, v22.4s, v24.s[1]
    ldp q21, q22, [x6, #64]
    fmla v14.4s, v21.4s, v24.s[2]
    fmla v15.4s, v22.4s, v24.s[2]
    ldp q21, q22, [x6, #96]
    fmla v14.4s, v21.4s, v24.s[3]
    fmla v15.4s, v22.4s, v24.s[3]
    add x6, x6, #128

    add x12, x12, #4
    cmp x12, x4
    b.ne L_Cloop_n8

    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q8, q9, [x0, #128]
    stp q10, q11, [x0, #160]
    stp q12, q13, [x0, #192]
    stp q14, q15, [x0, #224]

    add x0, x0, #256
    add x7, x8, x8 
    lsl x7, x7, #2 
    add x1, x1, x7
    cmp x0, x9
    b.ne L_Rloop_n8
    ret

// _fma_mv_n_th8_r32 (Tile Optimize)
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
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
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
    ldp q21, q22, [x10]
    fmla v0.4s, v21.4s, v24.s[0]
    fmla v1.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x10, #32]
    fmla v8.4s, v21.4s, v25.s[0]
    fmla v9.4s, v22.4s, v25.s[0]
    add x10, x10, #64

    // Tile 1
    ldp q21, q22, [x13]
    fmla v2.4s, v21.4s, v24.s[0]
    fmla v3.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x13, #32]
    fmla v10.4s, v21.4s, v25.s[0]
    fmla v11.4s, v22.4s, v25.s[0]
    add x13, x13, #64

    // Tile 2
    ldp q21, q22, [x14]
    fmla v4.4s, v21.4s, v24.s[0]
    fmla v5.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x14, #32]
    fmla v12.4s, v21.4s, v25.s[0]
    fmla v13.4s, v22.4s, v25.s[0]
    add x14, x14, #64

    // Tile 3
    ldp q21, q22, [x15]
    fmla v6.4s, v21.4s, v24.s[0]
    fmla v7.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x15, #32]
    fmla v14.4s, v21.4s, v25.s[0]
    fmla v15.4s, v22.4s, v25.s[0]
    add x15, x15, #64

    add x12, x12, #2
    cmp x12, x4
    b.ne L_Cloop_n8_32
    fadd v0.4s, v0.4s, v8.4s
    fadd v1.4s, v1.4s, v9.4s
    fadd v2.4s, v2.4s, v10.4s
    fadd v3.4s, v3.4s, v11.4s
    fadd v4.4s, v4.4s, v12.4s
    fadd v5.4s, v5.4s, v13.4s
    fadd v6.4s, v6.4s, v14.4s
    fadd v7.4s, v7.4s, v15.4s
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

// _fma_mv_n_th8_r24 (Tile optimize)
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
    movi v6.4s, #0
    movi v7.4s, #0
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
    movi v16.4s, #0
    movi v17.4s, #0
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
    ldp q21, q22, [x10] 
    fmla v0.4s, v21.4s, v24.s[0]
    fmla v1.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x10, #32] 
    fmla v6.4s, v21.4s, v25.s[0]
    fmla v7.4s, v22.4s, v25.s[0]
    ldp q21, q22, [x10, #64] 
    fmla v12.4s, v21.4s, v26.s[0]
    fmla v13.4s, v22.4s, v26.s[0]
    add x10, x10, #96

    // Tile 1
    ldp q21, q22, [x13]
    fmla v2.4s, v21.4s, v24.s[0]
    fmla v3.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x13, #32]
    fmla v8.4s, v21.4s, v25.s[0]
    fmla v9.4s, v22.4s, v25.s[0]
    ldp q21, q22, [x13, #64]
    fmla v14.4s, v21.4s, v26.s[0]
    fmla v15.4s, v22.4s, v26.s[0]
    add x13, x13, #96

    // Tile 2
    ldp q21, q22, [x14]
    fmla v4.4s, v21.4s, v24.s[0]
    fmla v5.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x14, #32]
    fmla v10.4s, v21.4s, v25.s[0]
    fmla v11.4s, v22.4s, v25.s[0]
    ldp q21, q22, [x14, #64]
    fmla v16.4s, v21.4s, v26.s[0]
    fmla v17.4s, v22.4s, v26.s[0]
    add x14, x14, #96

    add x12, x12, #3
    cmp x12, x4
    b.ne L_Cloop_n8_24
    fadd v0.4s, v0.4s, v6.4s
    fadd v1.4s, v1.4s, v7.4s
    fadd v2.4s, v2.4s, v8.4s
    fadd v3.4s, v3.4s, v9.4s
    fadd v4.4s, v4.4s, v10.4s
    fadd v5.4s, v5.4s, v11.4s
    fadd v0.4s, v0.4s, v12.4s
    fadd v1.4s, v1.4s, v13.4s
    fadd v2.4s, v2.4s, v14.4s
    fadd v3.4s, v3.4s, v15.4s
    fadd v4.4s, v4.4s, v16.4s
    fadd v5.4s, v5.4s, v17.4s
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

// _fma_mv_n_th8_r16 (unchanged and works fine)
// (omitted for brevity in mind, but must be present in file. I will just leave it as is from previous)
// Wait, I must include it or I break the file. The previous file had it.
// I will just copy it.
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
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
    mov x10, x1
    add x13, x10, x8 
    .p2align 4
L_Cloop_n8_16:
    ldp s24, s25, [x11]
    ldp s26, s27, [x11, #8]
    add x11, x11, #16
    ldp q21, q22, [x10]       
    fmla v0.4s, v21.4s, v24.s[0]
    fmla v1.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x10, #32]  
    fmla v4.4s, v21.4s, v25.s[0]
    fmla v5.4s, v22.4s, v25.s[0]
    ldp q21, q22, [x10, #64]  
    fmla v8.4s, v21.4s, v26.s[0]
    fmla v9.4s, v22.4s, v26.s[0]
    ldp q21, q22, [x10, #96]  
    fmla v12.4s, v21.4s, v27.s[0]
    fmla v13.4s, v22.4s, v27.s[0]
    add x10, x10, #128
    ldp q21, q22, [x13]       
    fmla v2.4s, v21.4s, v24.s[0]
    fmla v3.4s, v22.4s, v24.s[0]
    ldp q21, q22, [x13, #32]  
    fmla v6.4s, v21.4s, v25.s[0]
    fmla v7.4s, v22.4s, v25.s[0]
    ldp q21, q22, [x13, #64]  
    fmla v10.4s, v21.4s, v26.s[0]
    fmla v11.4s, v22.4s, v26.s[0]
    ldp q21, q22, [x13, #96]  
    fmla v14.4s, v21.4s, v27.s[0]
    fmla v15.4s, v22.4s, v27.s[0]
    add x13, x13, #128
    add x12, x12, #4
    cmp x12, x4
    b.ne L_Cloop_n8_16
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v2.4s, v2.4s, v6.4s
    fadd v3.4s, v3.4s, v7.4s
    fadd v8.4s, v8.4s, v12.4s
    fadd v9.4s, v9.4s, v13.4s
    fadd v10.4s, v10.4s, v14.4s
    fadd v11.4s, v11.4s, v15.4s
    fadd v0.4s, v0.4s, v8.4s
    fadd v1.4s, v1.4s, v9.4s
    fadd v2.4s, v2.4s, v10.4s
    fadd v3.4s, v3.4s, v11.4s
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    add x1, x1, x8
    add x1, x1, x8 
    cmp x0, x9
    b.ne L_Rloop_n8_16
    ret