.section .text
    .global fma_mm_nt_8x8_th8
    .global fma_mm_nt_16x4_th16
    .type fma_mm_nt_8x8_th8, %function

fma_mm_nt_16x4_th16:
    ret

// C += A * B'
// Dimensions are multiples of 8. A is tiled (8xm, col-major).
// x0 = C_ptr
// x1 = A_ptr
// x2 = B_ptr
// x3 = n
// x4 = m
// x5 = k

fma_mm_nt_8x8_th8:
    // Calculate barrier for C: C_end = C_ptr + n * m * 4
    mul x6, x3, x4      // x6 = n * m
    lsl x6, x6, #2      // x6 = (n * m) * sizeof(float)
    add x6, x0, x6      // x6 = C_end

    // Calculate barrier for B: B_end = B_ptr + k * m * 4
    mul x7, x5, x4      // x7 = k * m
    lsl x7, x7, #2      // x7 = (k * m) * sizeof(float)
    add x7, x2, x7      // x7 = B_end

    // Pre-calculate tile sizes
    lsl x5, x5, #2      // x5 = k * 4 (bytes per k-stride of single float)
    lsl x9, x5, #3      // x9 = k * 32 (bytes per 8-row tile of A)

.RowloopA:
    mov x10, x2         // Reset B_ptr (x10) to start of B

.RowloopB:
    // Load 8x8 block of C into 16 NEON registers (v0-v7, v16-v23)
    // Each pair covers one 8-element column of C.
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q16, q17, [x0, #128]
    ldp q18, q19, [x0, #160]
    ldp q20, q21, [x0, #192]
    ldp q22, q23, [x0, #224]

    mov x11, x1         // Reset A_ptr (x11) for this K-loop
    mov x12, xzr        // K loop counter (x12 = 0)

.Kloop_unrolled_4:
    // --- K = 0 ---
    // Load 8 elements of A (two 128-bit regs)
    ldp q24, q25, [x11]
    // Load 8 elements of B (two 128-bit regs, representing 1 row in B' or 1 col in B)
    ldp q26, q27, [x10]

    // Multiply-add using lane indexing for B
    // Col 0 of B block (in q26, lane 0)
    fmla v0.4s, v24.4s, v26.s[0]
    fmla v1.4s, v25.4s, v26.s[0]
    // Col 1 of B block (in q26, lane 1)
    fmla v2.4s, v24.4s, v26.s[1]
    fmla v3.4s, v25.4s, v26.s[1]
    // Col 2
    fmla v4.4s, v24.4s, v26.s[2]
    fmla v5.4s, v25.4s, v26.s[2]
    // Col 3
    fmla v6.4s, v24.4s, v26.s[3]
    fmla v7.4s, v25.4s, v26.s[3]
    // Col 4 (in q27, lane 0)
    fmla v16.4s, v24.4s, v27.s[0]
    fmla v17.4s, v25.4s, v27.s[0]
    // Col 5
    fmla v18.4s, v24.4s, v27.s[1]
    fmla v19.4s, v25.4s, v27.s[1]
    // Col 6
    fmla v20.4s, v24.4s, v27.s[2]
    fmla v21.4s, v25.4s, v27.s[2]
    // Col 7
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

    // Pointers and Loop condition
    add x10, x10, #128  // B_ptr += 32 floats
    add x11, x11, #128  // A_ptr += 32 floats
    add x12, x12, #16   // k_counter += 4 * 4 (bytes)
    cmp x12, x5         // compare against k * 4
    b.ne .Kloop_unrolled_4

    // Store the 8x8 block of C back to memory
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q16, q17, [x0, #128]
    stp q18, q19, [x0, #160]
    stp q20, q21, [x0, #192]
    stp q22, q23, [x0, #224]
    add x0, x0, #256

    // End of row loop for B
    cmp x10, x7
    b.ne .RowloopB

    // Increment A tile pointer and check end of C
    add x1, x1, x9      // A_ptr += k * 32
    cmp x0, x6
    b.ne .RowloopA

    ret
    .size fma_mm_nt_8x8_th8, .-fma_mm_nt_8x8_th8
    .size fma_mm_nt_16x4_th16, .-fma_mm_nt_16x4_th16