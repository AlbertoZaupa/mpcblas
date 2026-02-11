.text
    .globl _fma_mm_nt_8x8_th8
    .globl _fma_mm_nt_16x4_th16
    .p2align 2

_fma_mm_nt_16x4_th16:
    ret

_fma_mm_nt_8x8_th8:
    // C += A * B'
    // Registers mapping: x0=C, x1=A, x2=B, x3=n, x4=m, x5=k

    mul x6, x3, x4      
    lsl x6, x6, #2      
    add x6, x0, x6      // x6 = C_end

    mul x7, x5, x4      
    lsl x7, x7, #2      
    add x7, x2, x7      // x7 = B_end

    lsl x5, x5, #2      // x5 = k * 4 
    lsl x9, x5, #3      // x9 = k * 32 

L_RowloopA:
    mov x10, x2         // Reset B_ptr

L_RowloopB:
    // Load C
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q16, q17, [x0, #128]
    ldp q18, q19, [x0, #160]
    ldp q20, q21, [x0, #192]
    ldp q22, q23, [x0, #224]

    mov x11, x1         // Reset A_ptr 
    mov x12, xzr        // K loop counter

L_Kloop_unrolled_4:
    // --- K = 0 ---
    ldp q24, q25, [x11]
    ldp q26, q27, [x10]

    fmla v0.4s, v24.4s, v26.s[0]
    fmla v1.4s, v25.4s, v26.s[0]
    fmla v2.4s, v24.4s, v26.s[1]
    fmla v3.4s, v25.4s, v26.s[1]
    fmla v4.4s, v24.4s, v26.s[2]
    fmla v5.4s, v25.4s, v26.s[2]
    fmla v6.4s, v24.4s, v26.s[3]
    fmla v7.4s, v25.4s, v26.s[3]
    fmla v16.4s, v24.4s, v27.s[0]
    fmla v17.4s, v25.4s, v27.s[0]
    fmla v18.4s, v24.4s, v27.s[1]
    fmla v19.4s, v25.4s, v27.s[1]
    fmla v20.4s, v24.4s, v27.s[2]
    fmla v21.4s, v25.4s, v27.s[2]
    fmla v22.4s, v24.4s, v27.s[3]
    fmla v23.4s, v25.4s, v27.s[3]

    // --- K = 1 ---
    ldp q24, q25, [x11, #32]
    ldp q26, q27, [x10, #32]

    fmla v0.4s, v24.4s, v26.s[0]
    fmla v1.4s, v25.4s, v26.s[0]
    fmla v2.4s, v24.4s, v26.s[1]
    fmla v3.4s, v25.4s, v26.s[1]
    fmla v4.4s, v24.4s, v26.s[2]
    fmla v5.4s, v25.4s, v26.s[2]
    fmla v6.4s, v24.4s, v26.s[3]
    fmla v7.4s, v25.4s, v26.s[3]
    fmla v16.4s, v24.4s, v27.s[0]
    fmla v17.4s, v25.4s, v27.s[0]
    fmla v18.4s, v24.4s, v27.s[1]
    fmla v19.4s, v25.4s, v27.s[1]
    fmla v20.4s, v24.4s, v27.s[2]
    fmla v21.4s, v25.4s, v27.s[2]
    fmla v22.4s, v24.4s, v27.s[3]
    fmla v23.4s, v25.4s, v27.s[3]

    // --- K = 2 ---
    ldp q24, q25, [x11, #64]
    ldp q26, q27, [x10, #64]

    fmla v0.4s, v24.4s, v26.s[0]
    fmla v1.4s, v25.4s, v26.s[0]
    fmla v2.4s, v24.4s, v26.s[1]
    fmla v3.4s, v25.4s, v26.s[1]
    fmla v4.4s, v24.4s, v26.s[2]
    fmla v5.4s, v25.4s, v26.s[2]
    fmla v6.4s, v24.4s, v26.s[3]
    fmla v7.4s, v25.4s, v26.s[3]
    fmla v16.4s, v24.4s, v27.s[0]
    fmla v17.4s, v25.4s, v27.s[0]
    fmla v18.4s, v24.4s, v27.s[1]
    fmla v19.4s, v25.4s, v27.s[1]
    fmla v20.4s, v24.4s, v27.s[2]
    fmla v21.4s, v25.4s, v27.s[2]
    fmla v22.4s, v24.4s, v27.s[3]
    fmla v23.4s, v25.4s, v27.s[3]

    // --- K = 3 ---
    ldp q24, q25, [x11, #96]
    ldp q26, q27, [x10, #96]

    fmla v0.4s, v24.4s, v26.s[0]
    fmla v1.4s, v25.4s, v26.s[0]
    fmla v2.4s, v24.4s, v26.s[1]
    fmla v3.4s, v25.4s, v26.s[1]
    fmla v4.4s, v24.4s, v26.s[2]
    fmla v5.4s, v25.4s, v26.s[2]
    fmla v6.4s, v24.4s, v26.s[3]
    fmla v7.4s, v25.4s, v26.s[3]
    fmla v16.4s, v24.4s, v27.s[0]
    fmla v17.4s, v25.4s, v27.s[0]
    fmla v18.4s, v24.4s, v27.s[1]
    fmla v19.4s, v25.4s, v27.s[1]
    fmla v20.4s, v24.4s, v27.s[2]
    fmla v21.4s, v25.4s, v27.s[2]
    fmla v22.4s, v24.4s, v27.s[3]
    fmla v23.4s, v25.4s, v27.s[3]

    add x10, x10, #128  
    add x11, x11, #128  
    add x12, x12, #16   
    cmp x12, x5         
    b.ne L_Kloop_unrolled_4

    // Store C
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q16, q17, [x0, #128]
    stp q18, q19, [x0, #160]
    stp q20, q21, [x0, #192]
    stp q22, q23, [x0, #224]
    add x0, x0, #256

    cmp x10, x7
    b.ne L_RowloopB

    add x1, x1, x9      
    cmp x0, x6
    b.ne L_RowloopA

    ret