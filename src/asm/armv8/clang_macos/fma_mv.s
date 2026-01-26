.text
    .globl _fma_mv_rpm
    .globl _fma_mv_cpm
    .p2align 2

// ==========================================
// _fma_mv_rpm
// ==========================================
_fma_mv_rpm:
    lsl x8, x3, #5
    lsl x9, x3, #2
    add x9, x0, x9

    .p2align 4
L_Rloop0:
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
L_Cloop0:
    ldp q16, q17, [x11]
    
    ldp q18, q19, [x10]
    fmla v0.4s, v18.4s, v16.s[0]
    fmla v1.4s, v19.4s, v16.s[0]
    add x10, x10, x8

    ldp q18, q19, [x10]
    fmla v2.4s, v18.4s, v16.s[1]
    fmla v3.4s, v19.4s, v16.s[1]
    add x10, x10, x8

    ldp q18, q19, [x10]
    fmla v4.4s, v18.4s, v16.s[2]
    fmla v5.4s, v19.4s, v16.s[2]
    add x10, x10, x8

    ldp q18, q19, [x10]
    fmla v6.4s, v18.4s, v16.s[3]
    fmla v7.4s, v19.4s, v16.s[3]
    add x10, x10, x8

    ldp q18, q19, [x10]
    fmla v8.4s, v18.4s, v17.s[0]
    fmla v9.4s, v19.4s, v17.s[0]
    add x10, x10, x8

    ldp q18, q19, [x10]
    fmla v10.4s, v18.4s, v17.s[1]
    fmla v11.4s, v19.4s, v17.s[1]
    add x10, x10, x8

    ldp q18, q19, [x10]
    fmla v12.4s, v18.4s, v17.s[2]
    fmla v13.4s, v19.4s, v17.s[2]
    add x10, x10, x8

    ldp q18, q19, [x10]
    fmla v14.4s, v18.4s, v17.s[3]
    fmla v15.4s, v19.4s, v17.s[3]
    add x10, x10, x8

    add x12, x12, #8   
    add x11, x11, #32  
    cmp x12, x3         
    b.ne L_Cloop0

    fadd v0.4s, v0.4s, v2.4s
    fadd v1.4s, v1.4s, v3.4s
    fadd v4.4s, v4.4s, v6.4s
    fadd v5.4s, v5.4s, v7.4s
    fadd v8.4s, v8.4s, v10.4s
    fadd v9.4s, v9.4s, v11.4s
    fadd v12.4s, v12.4s, v14.4s
    fadd v13.4s, v13.4s, v15.4s

    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v8.4s, v8.4s, v12.4s
    fadd v9.4s, v9.4s, v13.4s

    fadd v0.4s, v0.4s, v8.4s
    fadd v1.4s, v1.4s, v9.4s

    ldp q16, q17, [x0]
    fadd v0.4s, v0.4s, v16.4s
    fadd v1.4s, v1.4s, v17.4s
    stp q0, q1, [x0]

    add x0, x0, #32    
    add x1, x1, #256   
    cmp x0, x9
    b.ne L_Rloop0
    ret

// ==========================================
// _fma_mv_cpm
// ==========================================
_fma_mv_cpm:
    lsl x9, x3, #2
    add x9, x0, x9

    .p2align 4
L_Rloop1:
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

    .p2align 4
L_Cloop1:
    ldp q24, q25, [x11]

    ldp q26, q27, [x1]
    fmla v0.4s, v26.4s, v24.s[0]
    fmla v1.4s, v27.4s, v24.s[0]
    add x1, x1, #256

    ldp q26, q27, [x1]
    fmla v2.4s, v26.4s, v24.s[1]
    fmla v3.4s, v27.4s, v24.s[1]
    add x1, x1, #256

    ldp q26, q27, [x1]
    fmla v4.4s, v26.4s, v24.s[2]
    fmla v5.4s, v27.4s, v24.s[2]
    add x1, x1, #256

    ldp q26, q27, [x1]
    fmla v6.4s, v26.4s, v24.s[3]
    fmla v7.4s, v27.4s, v24.s[3]
    add x1, x1, #256

    ldp q26, q27, [x1]
    fmla v16.4s, v26.4s, v25.s[0]
    fmla v17.4s, v27.4s, v25.s[0]
    add x1, x1, #256

    ldp q26, q27, [x1]
    fmla v18.4s, v26.4s, v25.s[1]
    fmla v19.4s, v27.4s, v25.s[1]
    add x1, x1, #256

    ldp q26, q27, [x1]
    fmla v20.4s, v26.4s, v25.s[2]
    fmla v21.4s, v27.4s, v25.s[2]
    add x1, x1, #256

    ldp q26, q27, [x1]
    fmla v22.4s, v26.4s, v25.s[3]
    fmla v23.4s, v27.4s, v25.s[3]
    add x1, x1, #256

    add x12, x12, #8
    add x11, x11, #32
    cmp x12, x3
    b.ne L_Cloop1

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
    b.ne L_Rloop1
    ret