.section .text
    .global fma_mv_rpm
    .global fma_mv_cpm
    .type fma_mv_rpm, %function
    .type fma_mv_cpm, %function

// ==========================================
// y += A * x (Row-centric processing)
// x0 = y, x1 = A, x2 = x, x3 = n
// ==========================================
fma_mv_rpm:
    // x8 = vertical stride (n * 32 bytes for an 8-row tile)
    lsl x8, x3, #5

    // x9 = end of y = y_ptr + n * 4 bytes
    lsl x9, x3, #2
    add x9, x0, x9

    .p2align 4
.Rloop0:
    mov x10, x1         // A_ptr for this row block
    mov x11, x2         // x_ptr
    mov x12, xzr        // col_counter = 0

    // Zero out 16 accumulators (v0-v15) corresponding to ymm0-ymm7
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
.Cloop0:
    // Load 8 elements of x into v16, v17
    ldp q16, q17, [x11]
    
    // Process unrolled tile of A (8x8)
    // Note: Since A is col-major within the tile, we step by x8 (stride) 
    // to go from col 0 to col 1 in the conceptual matrix.
    
    // Col 0
    ldp q18, q19, [x10]
    fmla v0.4s, v18.4s, v16.s[0]
    fmla v1.4s, v19.4s, v16.s[0]
    add x10, x10, x8

    // Col 1
    ldp q18, q19, [x10]
    fmla v2.4s, v18.4s, v16.s[1]
    fmla v3.4s, v19.4s, v16.s[1]
    add x10, x10, x8

    // Col 2
    ldp q18, q19, [x10]
    fmla v4.4s, v18.4s, v16.s[2]
    fmla v5.4s, v19.4s, v16.s[2]
    add x10, x10, x8

    // Col 3
    ldp q18, q19, [x10]
    fmla v6.4s, v18.4s, v16.s[3]
    fmla v7.4s, v19.4s, v16.s[3]
    add x10, x10, x8

    // Col 4
    ldp q18, q19, [x10]
    fmla v8.4s, v18.4s, v17.s[0]
    fmla v9.4s, v19.4s, v17.s[0]
    add x10, x10, x8

    // Col 5
    ldp q18, q19, [x10]
    fmla v10.4s, v18.4s, v17.s[1]
    fmla v11.4s, v19.4s, v17.s[1]
    add x10, x10, x8

    // Col 6
    ldp q18, q19, [x10]
    fmla v12.4s, v18.4s, v17.s[2]
    fmla v13.4s, v19.4s, v17.s[2]
    add x10, x10, x8

    // Col 7
    ldp q18, q19, [x10]
    fmla v14.4s, v18.4s, v17.s[3]
    fmla v15.4s, v19.4s, v17.s[3]
    add x10, x10, x8

    add x12, x12, #8    // col_counter += 8
    add x11, x11, #32   // x_ptr += 32 bytes
    cmp x12, x3         // compare with n
    b.ne .Cloop0

    // Epilogue: Horizontal Reduction
    // We sum pairs of registers to get final 8x1 result for this row block.
    // Summing columns 0-7 into a single 8-element vector (v0, v1).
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

    // Load y, add, and store back
    ldp q16, q17, [x0]
    fadd v0.4s, v0.4s, v16.4s
    fadd v1.4s, v1.4s, v17.4s
    stp q0, q1, [x0]

    add x0, x0, #32     // y += 8 floats
    add x1, x1, #256    // A += 8*8 floats
    cmp x0, x9
    b.ne .Rloop0
    ret

// ==========================================
// y += A * x (Column-centric processing)
// x0 = y, x1 = A, x2 = x, x3 = n
// ==========================================
fma_mv_cpm:
    // x9 = end of y = y_ptr + n * 4 bytes
    lsl x9, x3, #2
    add x9, x0, x9

    .p2align 4
.Rloop1:
    mov x11, x2         // x_ptr
    mov x12, xzr        // col_counter = 0

    // Load 64 floats of y into 16 registers
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q16, q17, [x0, #128]
    ldp q18, q19, [x0, #160]
    ldp q20, q21, [x0, #192]
    ldp q22, q23, [x0, #224]

    .p2align 4
.Cloop1:
    // Load 8 floats of x into v24, v25
    ldp q24, q25, [x11]

    // Lane 0
    ldp q26, q27, [x1]
    fmla v0.4s, v26.4s, v24.s[0]
    fmla v1.4s, v27.4s, v24.s[0]
    add x1, x1, #256

    // Lane 1
    ldp q26, q27, [x1]
    fmla v2.4s, v26.4s, v24.s[1]
    fmla v3.4s, v27.4s, v24.s[1]
    add x1, x1, #256

    // Lane 2
    ldp q26, q27, [x1]
    fmla v4.4s, v26.4s, v24.s[2]
    fmla v5.4s, v27.4s, v24.s[2]
    add x1, x1, #256

    // Lane 3
    ldp q26, q27, [x1]
    fmla v6.4s, v26.4s, v24.s[3]
    fmla v7.4s, v27.4s, v24.s[3]
    add x1, x1, #256

    // Lane 4
    ldp q26, q27, [x1]
    fmla v16.4s, v26.4s, v25.s[0]
    fmla v17.4s, v27.4s, v25.s[0]
    add x1, x1, #256

    // Lane 5
    ldp q26, q27, [x1]
    fmla v18.4s, v26.4s, v25.s[1]
    fmla v19.4s, v27.4s, v25.s[1]
    add x1, x1, #256

    // Lane 6
    ldp q26, q27, [x1]
    fmla v20.4s, v26.4s, v25.s[2]
    fmla v21.4s, v27.4s, v25.s[2]
    add x1, x1, #256

    // Lane 7
    ldp q26, q27, [x1]
    fmla v22.4s, v26.4s, v25.s[3]
    fmla v23.4s, v27.4s, v25.s[3]
    add x1, x1, #256

    add x12, x12, #8
    add x11, x11, #32
    cmp x12, x3
    b.ne .Cloop1

    // Store updated y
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
    b.ne .Rloop1
    ret

    .size fma_mv_rpm, .-fma_mv_rpm
    .size fma_mv_cpm, .-fma_mv_cpm