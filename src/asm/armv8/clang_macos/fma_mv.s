    .text
    .globl _s_fma_mv_n_th16_c4
    .globl _s_fma_mv_t_th16
    .globl _d_fma_mv_n_th8_c4
    .globl _d_fma_mv_t_th8
    .p2align 2

// ==========================================
// _s_fma_mv_n_th16_c4
// y += A * x. A is rows x cols, TH=16, rows multiple of 16.
// Assumption: cols is a multiple of 4.
// Keeps 4 accumulators per output component (column classes mod 4).
// Processes one TH=16 tile per outer iteration.
// ==========================================
    .p2align 2
_s_fma_mv_n_th16_c4:
    stp x19, x20, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5

    // Stride = cols * 64
    lsl x8, x4, #6

    // y end pointer
    lsl x9, x3, #2
    add x9, x0, x9

    .p2align 4
L_n_th16_c4_Rloop:
    mov x10, x1
    mov x11, x2
    mov x12, xzr
    ldp q12, q13, [x19]
    ldp q14, q15, [x19, #32]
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

    .p2align 4
L_n_th16_c4_ColLoop:
    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmla v0.4s, v25.4s, v24.s[0]
    fmla v1.4s, v26.4s, v24.s[0]
    fmla v2.4s, v27.4s, v24.s[0]
    fmla v3.4s, v28.4s, v24.s[0]
    add x10, x10, #64

    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmla v4.4s, v25.4s, v24.s[0]
    fmla v5.4s, v26.4s, v24.s[0]
    fmla v6.4s, v27.4s, v24.s[0]
    fmla v7.4s, v28.4s, v24.s[0]
    add x10, x10, #64

    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmla v8.4s, v25.4s, v24.s[0]
    fmla v9.4s, v26.4s, v24.s[0]
    fmla v10.4s, v27.4s, v24.s[0]
    fmla v11.4s, v28.4s, v24.s[0]
    add x10, x10, #64

    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmla v12.4s, v25.4s, v24.s[0]
    fmla v13.4s, v26.4s, v24.s[0]
    fmla v14.4s, v27.4s, v24.s[0]
    fmla v15.4s, v28.4s, v24.s[0]
    add x10, x10, #64

    add x12, x12, #4
    cmp x12, x4
    b.lt L_n_th16_c4_ColLoop

    // Reduce 4 accumulators per vector
    fadd v0.4s, v0.4s, v4.4s
    fadd v8.4s, v8.4s, v12.4s
    fadd v0.4s, v0.4s, v8.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v9.4s, v9.4s, v13.4s
    fadd v1.4s, v1.4s, v9.4s
    fadd v2.4s, v2.4s, v6.4s
    fadd v10.4s, v10.4s, v14.4s
    fadd v2.4s, v2.4s, v10.4s
    fadd v3.4s, v3.4s, v7.4s
    fadd v11.4s, v11.4s, v15.4s
    fadd v3.4s, v3.4s, v11.4s

    // Store rows 0..15
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]

    add x0, x0, #64
    add x19, x19, #64
    add x1, x1, x8

    cmp x0, x9
    b.lt L_n_th16_c4_Rloop
    ldp x19, x20, [sp], #16
    ret

// ==========================================
// _s_fma_mv_t_th16
// y += A^T * x.  A is rows x cols, TH=16.
// x0=y, x1=A, x2=x, x3=rows, x4=cols
// Processes 8 output y elements per outer iteration.
// Inner loop processes 16 rows (1 tile) per iteration.
// Stride = cols * 64
// ==========================================
    .p2align 2
_s_fma_mv_t_th16:
    stp x19, x20, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5
    // Stride = cols * 64
    lsl x8, x4, #6           // x8 = Stride

    // Y end pointer
    lsl x9, x4, #2
    add x9, x0, x9           // x9 = y + cols * 4

    .p2align 4
L_t_th16_Rloop:
    mov x10, x1              // A ptr
    mov x11, x2              // x ptr
    mov x12, xzr             // counter

    // Zero 16 accumulators: v0-v7, v16-v23
    // Each pair (v0,v1) accumulates partial dot products for one y element,
    // using NEON 128-bit (4 f32) regs to handle the 16-wide tile row.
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
L_t_th16_Cloop:
    // Load x[k..k+15] into v24-v27 (4 q-regs = 16 floats)
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]

    // 8 columns of A tile (8 output y elements)
    // Each column is 64 bytes = 16 floats = 4 q-regs
    // We load column data and multiply element-wise with x

    // Column 0: A[k..k+15, col+0]
    ldp q28, q29, [x10]
    fmla v0.4s, v28.4s, v24.4s
    fmla v1.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #32]
    fmla v0.4s, v28.4s, v26.4s
    fmla v1.4s, v29.4s, v27.4s

    // Column 1: A[k..k+15, col+1]
    ldp q28, q29, [x10, #64]
    fmla v2.4s, v28.4s, v24.4s
    fmla v3.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #96]
    fmla v2.4s, v28.4s, v26.4s
    fmla v3.4s, v29.4s, v27.4s

    // Column 2: A[k..k+15, col+2]
    ldp q28, q29, [x10, #128]
    fmla v4.4s, v28.4s, v24.4s
    fmla v5.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #160]
    fmla v4.4s, v28.4s, v26.4s
    fmla v5.4s, v29.4s, v27.4s

    // Column 3: A[k..k+15, col+3]
    ldp q28, q29, [x10, #192]
    fmla v6.4s, v28.4s, v24.4s
    fmla v7.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #224]
    fmla v6.4s, v28.4s, v26.4s
    fmla v7.4s, v29.4s, v27.4s

    // Column 4: A[k..k+15, col+4]
    ldp q28, q29, [x10, #256]
    fmla v16.4s, v28.4s, v24.4s
    fmla v17.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #288]
    fmla v16.4s, v28.4s, v26.4s
    fmla v17.4s, v29.4s, v27.4s

    // Column 5: A[k..k+15, col+5]
    ldp q28, q29, [x10, #320]
    fmla v18.4s, v28.4s, v24.4s
    fmla v19.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #352]
    fmla v18.4s, v28.4s, v26.4s
    fmla v19.4s, v29.4s, v27.4s

    // Column 6: A[k..k+15, col+6]
    ldp q28, q29, [x10, #384]
    fmla v20.4s, v28.4s, v24.4s
    fmla v21.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #416]
    fmla v20.4s, v28.4s, v26.4s
    fmla v21.4s, v29.4s, v27.4s

    // Column 7: A[k..k+15, col+7]
    ldp q28, q29, [x10, #448]
    fmla v22.4s, v28.4s, v24.4s
    fmla v23.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #480]
    fmla v22.4s, v28.4s, v26.4s
    fmla v23.4s, v29.4s, v27.4s

    add x10, x10, x8         // A += Stride (next tile)
    add x12, x12, #16
    add x11, x11, #64        // x += 16 floats
    cmp x12, x3
    b.lt L_t_th16_Cloop

    // Horizontal reduction for 8 y elements.
    // Each y[i] is the sum of all elements in a pair of accumulators.
    // Step 1: Pairwise add each pair
    fadd v0.4s, v0.4s, v1.4s
    fadd v2.4s, v2.4s, v3.4s
    fadd v4.4s, v4.4s, v5.4s
    fadd v6.4s, v6.4s, v7.4s
    fadd v16.4s, v16.4s, v17.4s
    fadd v18.4s, v18.4s, v19.4s
    fadd v20.4s, v20.4s, v21.4s
    fadd v22.4s, v22.4s, v23.4s

    // Step 2: faddp to reduce 4->2->1 per accumulator, combining into 8 scalars
    faddp v0.4s, v0.4s, v2.4s     // [sum0_01, sum0_23, sum1_01, sum1_23]
    faddp v4.4s, v4.4s, v6.4s
    faddp v16.4s, v16.4s, v18.4s
    faddp v20.4s, v20.4s, v22.4s

    faddp v0.4s, v0.4s, v4.4s     // [y0, y1, y2, y3]
    faddp v16.4s, v16.4s, v20.4s  // [y4, y5, y6, y7]

    // Add to existing y values and store
    ldp q24, q25, [x19]
    fadd v24.4s, v24.4s, v0.4s
    fadd v25.4s, v25.4s, v16.4s
    stp q24, q25, [x0]

    add x0, x0, #32           // y += 8 floats
    add x19, x19, #32
    add x1, x1, #512          // A += 8 columns * 64 bytes

    cmp x0, x9
    b.lt L_t_th16_Rloop
    ldp x19, x20, [sp], #16
    ret

// ==========================================
// _d_fma_mv_t_th8
// y += A^T * x. A is rows x cols, TH=8 (f64).
// x0=dst, x1=y, x2=A, x3=x, x4=rows, x5=cols
// ==========================================
    .p2align 2
_d_fma_mv_t_th8:
    stp x19, x20, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5

    // strip stride bytes = cols * TH * sizeof(f64) = cols * 64
    lsl x8, x4, #6

    // dst end = dst + cols * sizeof(f64)
    lsl x9, x4, #3
    add x9, x0, x9

    .p2align 4
L_d_t8_Rloop:
    mov x10, x1                  // A pointer for current 8-column block
    mov x11, x2                  // x pointer
    mov x12, xzr                 // processed rows

    movi v0.16b, #0
    movi v1.16b, #0
    movi v2.16b, #0
    movi v3.16b, #0
    movi v4.16b, #0
    movi v5.16b, #0
    movi v6.16b, #0
    movi v7.16b, #0

    .p2align 4
L_d_t8_Cloop:
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]

    // Column 0
    ldp q28, q29, [x10, #0]
    ldp q30, q31, [x10, #32]
    fmla v0.2d, v28.2d, v24.2d
    fmla v0.2d, v29.2d, v25.2d
    fmla v0.2d, v30.2d, v26.2d
    fmla v0.2d, v31.2d, v27.2d

    // Column 1
    ldp q28, q29, [x10, #64]
    ldp q30, q31, [x10, #96]
    fmla v1.2d, v28.2d, v24.2d
    fmla v1.2d, v29.2d, v25.2d
    fmla v1.2d, v30.2d, v26.2d
    fmla v1.2d, v31.2d, v27.2d

    // Column 2
    ldp q28, q29, [x10, #128]
    ldp q30, q31, [x10, #160]
    fmla v2.2d, v28.2d, v24.2d
    fmla v2.2d, v29.2d, v25.2d
    fmla v2.2d, v30.2d, v26.2d
    fmla v2.2d, v31.2d, v27.2d

    // Column 3
    ldp q28, q29, [x10, #192]
    ldp q30, q31, [x10, #224]
    fmla v3.2d, v28.2d, v24.2d
    fmla v3.2d, v29.2d, v25.2d
    fmla v3.2d, v30.2d, v26.2d
    fmla v3.2d, v31.2d, v27.2d

    // Column 4
    ldp q28, q29, [x10, #256]
    ldp q30, q31, [x10, #288]
    fmla v4.2d, v28.2d, v24.2d
    fmla v4.2d, v29.2d, v25.2d
    fmla v4.2d, v30.2d, v26.2d
    fmla v4.2d, v31.2d, v27.2d

    // Column 5
    ldp q28, q29, [x10, #320]
    ldp q30, q31, [x10, #352]
    fmla v5.2d, v28.2d, v24.2d
    fmla v5.2d, v29.2d, v25.2d
    fmla v5.2d, v30.2d, v26.2d
    fmla v5.2d, v31.2d, v27.2d

    // Column 6
    ldp q28, q29, [x10, #384]
    ldp q30, q31, [x10, #416]
    fmla v6.2d, v28.2d, v24.2d
    fmla v6.2d, v29.2d, v25.2d
    fmla v6.2d, v30.2d, v26.2d
    fmla v6.2d, v31.2d, v27.2d

    // Column 7
    ldp q28, q29, [x10, #448]
    ldp q30, q31, [x10, #480]
    fmla v7.2d, v28.2d, v24.2d
    fmla v7.2d, v29.2d, v25.2d
    fmla v7.2d, v30.2d, v26.2d
    fmla v7.2d, v31.2d, v27.2d

    add x10, x10, x8
    add x11, x11, #64
    add x12, x12, #8
    cmp x12, x3
    b.lt L_d_t8_Cloop

    // Horizontal reduce and add y
    faddp v24.2d, v0.2d, v1.2d
    faddp v25.2d, v2.2d, v3.2d
    faddp v26.2d, v4.2d, v5.2d
    faddp v27.2d, v6.2d, v7.2d

    ldp q28, q29, [x19]
    ldp q30, q31, [x19, #32]
    fadd v24.2d, v24.2d, v28.2d
    fadd v25.2d, v25.2d, v29.2d
    fadd v26.2d, v26.2d, v30.2d
    fadd v27.2d, v27.2d, v31.2d
    stp q24, q25, [x0]
    stp q26, q27, [x0, #32]

    add x0, x0, #64
    add x19, x19, #64
    add x1, x1, #512
    cmp x0, x9
    b.lt L_d_t8_Rloop

    ldp x19, x20, [sp], #16
    ret

// ==========================================
// _d_fma_mv_n_th8_c4
// y += A * x. A is rows x cols, TH=8 (f64).
// Assumption: cols multiple of 4.
// x0=dst, x1=y, x2=A, x3=x, x4=rows, x5=cols
// ==========================================
    .p2align 2
_d_fma_mv_n_th8_c4:
    stp x19, x20, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5

    // strip stride bytes = cols * TH * sizeof(f64) = cols * 64
    lsl x8, x4, #6

    // dst end = dst + rows * sizeof(f64)
    lsl x9, x3, #3
    add x9, x0, x9

    .p2align 4
L_d_n8_c4_Rloop:
    mov x10, x1
    mov x11, x2
    mov x12, xzr

    // Class 3 starts from y; classes 0..2 start from zero.
    ldp q12, q13, [x19]
    ldp q14, q15, [x19, #32]

    movi v0.16b, #0
    movi v1.16b, #0
    movi v2.16b, #0
    movi v3.16b, #0
    movi v4.16b, #0
    movi v5.16b, #0
    movi v6.16b, #0
    movi v7.16b, #0
    movi v8.16b, #0
    movi v9.16b, #0
    movi v10.16b, #0
    movi v11.16b, #0

    .p2align 4
L_d_n8_c4_Cloop:
    ldp q24, q25, [x11], #32

    // Column class 0
    ldp q28, q29, [x10, #0]
    ldp q30, q31, [x10, #32]
    fmla v0.2d, v28.2d, v24.d[0]
    fmla v1.2d, v29.2d, v24.d[0]
    fmla v2.2d, v30.2d, v24.d[0]
    fmla v3.2d, v31.2d, v24.d[0]

    // Column class 1
    ldp q28, q29, [x10, #64]
    ldp q30, q31, [x10, #96]
    fmla v4.2d, v28.2d, v24.d[1]
    fmla v5.2d, v29.2d, v24.d[1]
    fmla v6.2d, v30.2d, v24.d[1]
    fmla v7.2d, v31.2d, v24.d[1]

    // Column class 2
    ldp q28, q29, [x10, #128]
    ldp q30, q31, [x10, #160]
    fmla v8.2d, v28.2d, v25.d[0]
    fmla v9.2d, v29.2d, v25.d[0]
    fmla v10.2d, v30.2d, v25.d[0]
    fmla v11.2d, v31.2d, v25.d[0]

    // Column class 3 (accumulate into y-preloaded vectors)
    ldp q28, q29, [x10, #192]
    ldp q30, q31, [x10, #224]
    fmla v12.2d, v28.2d, v25.d[1]
    fmla v13.2d, v29.2d, v25.d[1]
    fmla v14.2d, v30.2d, v25.d[1]
    fmla v15.2d, v31.2d, v25.d[1]

    add x10, x10, #256
    add x12, x12, #4
    cmp x12, x4
    b.lt L_d_n8_c4_Cloop

    // Reduce 4 classes.
    fadd v0.2d, v0.2d, v4.2d
    fadd v1.2d, v1.2d, v5.2d
    fadd v2.2d, v2.2d, v6.2d
    fadd v3.2d, v3.2d, v7.2d
    fadd v0.2d, v0.2d, v8.2d
    fadd v1.2d, v1.2d, v9.2d
    fadd v2.2d, v2.2d, v10.2d
    fadd v3.2d, v3.2d, v11.2d
    fadd v0.2d, v0.2d, v12.2d
    fadd v1.2d, v1.2d, v13.2d
    fadd v2.2d, v2.2d, v14.2d
    fadd v3.2d, v3.2d, v15.2d

    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]

    add x0, x0, #64
    add x19, x19, #64
    add x1, x1, x8
    cmp x0, x9
    b.lt L_d_n8_c4_Rloop

    ldp x19, x20, [sp], #16
    ret
