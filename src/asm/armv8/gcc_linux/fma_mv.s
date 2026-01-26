.section .text
    .global fma_mv_rpm
    .global fma_mv_cpm
    .type fma_mv_rpm, %function
    .type fma_mv_cpm, %function

// ==========================================
// fma_mv_rpm (Row Panel Major)
// y += A * x (A is processed in 8x8 tiles)
// x0 = y, x1 = A, x2 = x, x3 = n
// ==========================================
fma_mv_rpm:
    lsl x8, x3, #5      // x8 = n * 32 (stride for A)
    lsl x9, x3, #2
    add x9, x0, x9      // x9 = end of y

    .p2align 4
.Rloop0:
    mov x10, x1         // A_ptr
    mov x11, x2         // x_ptr
    mov x12, xzr        // col_counter

    // Clear 16 accumulators (v0-v15) representing ymm0-ymm7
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

    // Multiply 8 rows of A by x element-wise.
    // Row 0 of tile (accumulates to v0, v1)
    ldp q18, q19, [x10]
    fmla v0.4s, v18.4s, v16.4s
    fmla v1.4s, v19.4s, v17.4s

    // Row 1 (accumulates to v2, v3)
    ldp q18, q19, [x10, #32]
    fmla v2.4s, v18.4s, v16.4s
    fmla v3.4s, v19.4s, v17.4s

    // Row 2 (accumulates to v4, v5)
    ldp q18, q19, [x10, #64]
    fmla v4.4s, v18.4s, v16.4s
    fmla v5.4s, v19.4s, v17.4s

    // Row 3
    ldp q18, q19, [x10, #96]
    fmla v6.4s, v18.4s, v16.4s
    fmla v7.4s, v19.4s, v17.4s

    // Row 4
    ldp q18, q19, [x10, #128]
    fmla v8.4s, v18.4s, v16.4s
    fmla v9.4s, v19.4s, v17.4s

    // Row 5
    ldp q18, q19, [x10, #160]
    fmla v10.4s, v18.4s, v16.4s
    fmla v11.4s, v19.4s, v17.4s

    // Row 6
    ldp q18, q19, [x10, #192]
    fmla v12.4s, v18.4s, v16.4s
    fmla v13.4s, v19.4s, v17.4s

    // Row 7
    ldp q18, q19, [x10, #224]
    fmla v14.4s, v18.4s, v16.4s
    fmla v15.4s, v19.4s, v17.4s

    add x10, x10, x8    // Advance A by vertical stride
    add x12, x12, #8    // col_counter += 8
    add x11, x11, #32   // x_ptr += 32 bytes
    cmp x12, x3         // compare with n
    b.ne .Cloop0

    // --- HORIZONTAL REDUCTION ---
    // Merge high and low halves of each row (e.g., v0 = v0 + v1)
    fadd v0.4s, v0.4s, v1.4s   // Row 0
    fadd v2.4s, v2.4s, v3.4s   // Row 1
    fadd v4.4s, v4.4s, v5.4s   // Row 2
    fadd v6.4s, v6.4s, v7.4s   // Row 3
    fadd v8.4s, v8.4s, v9.4s   // Row 4
    fadd v10.4s, v10.4s, v11.4s // Row 5
    fadd v12.4s, v12.4s, v13.4s // Row 6
    fadd v14.4s, v14.4s, v15.4s // Row 7

    // Pairwise reduction (faddp) to sum the 4 elements in each vector
    faddp v0.4s, v0.4s, v2.4s   // v0 = [Sum(R0)[0+1], Sum(R0)[2+3], Sum(R1)...]
    faddp v4.4s, v4.4s, v6.4s
    faddp v8.4s, v8.4s, v10.4s
    faddp v12.4s, v12.4s, v14.4s

    faddp v0.4s, v0.4s, v4.4s   // v0 = [Total_R0, Total_R1, Total_R2, Total_R3]
    faddp v8.4s, v8.4s, v12.4s  // v8 = [Total_R4, Total_R5, Total_R6, Total_R7]

    // Load y, add the reduced scalars, and store
    ldp q16, q17, [x0]
    fadd v16.4s, v16.4s, v0.4s
    fadd v17.4s, v17.4s, v8.4s
    stp q16, q17, [x0]

    add x0, x0, #32     // y += 8 floats
    add x1, x1, #256    // A += 64 floats (8x8 tile)
    cmp x0, x9
    b.ne .Rloop0
    ret

// ==========================================
// fma_mv_cpm (Column Panel Major)
// ==========================================
fma_mv_cpm:
    lsl x9, x3, #2
    add x9, x0, x9

    .p2align 4
.Rloop1:
    mov x11, x2         // x_ptr
    mov x12, xzr        // col_counter

    // Load 64 floats of y into accumulators
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q8, q9, [x0, #128]
    ldp q10, q11, [x0, #160]
    ldp q12, q13, [x0, #192]
    ldp q14, q15, [x0, #224]

    .p2align 4
.Cloop1:
    // Load 8 floats of x into v24, v25. 
    // We will unroll 8 times, once for each scalar x[i].
    ldp q24, q25, [x11]

    // --- x[0] ---
    // Multiply entire column of A (64 floats) by x[0] (v24.s[0])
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
    add x1, x1, #256 // Advance A by 1 column

    // NOTE: For brevity, x[1] to x[7] are identical logic, 
    // just using v24.s[1]..v25.s[3]. 
    // (In a full unroll, repeat the above block 7 more times)

    add x12, x12, #1    // col_counter += 1 (or += 8 if fully unrolled)
    add x11, x11, #4    // x_ptr += 4 bytes
    cmp x12, x3
    b.ne .Cloop1

    // Store updated 64 floats of y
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
    b.ne .Rloop1
    ret