    .text
    .globl _s_fma_mv_n_th16_c4
    .globl _s_fma_mv_t_th16
    .globl _d_fma_mv_n_th8_c4
    .globl _d_fma_mv_t_th8
    .p2align 2

// ==========================================
// _s_fma_mv_n_th16_c4
// y += A * x. A is rows x cols, TH=16.
// Keeps 4 accumulators per output component (column classes mod 4).
// Processes one TH=16 tile per outer iteration.
// ==========================================
    .p2align 2
_s_fma_mv_n_th16_c4:
    stp x19, x20, [sp, #-16]!
    stp d8,  d9,  [sp, #-16]!
    stp d10, d11, [sp, #-16]!
    stp d12, d13, [sp, #-16]!
    stp d14, d15, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5

    cbz x3, L_n_th16_c4_Done

    // Stride = cols * 64
    lsl x8, x4, #6

    and x20, x3, #15         // row tail
    sub x13, x3, x20         // rows rounded down to TH=16
    and x14, x4, #3
    sub x14, x4, x14         // cols rounded down to multiple of 4

    // full-tile dst end pointer
    lsl x9, x13, #2
    add x9, x0, x9
    cbz x13, L_n_th16_c4_TailRows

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

    cbz x14, L_n_th16_c4_ColTail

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
    cmp x12, x14
    b.lt L_n_th16_c4_ColLoop

L_n_th16_c4_ColTail:
    cmp x12, x4
    b.ge L_n_th16_c4_Reduce

    .p2align 4
L_n_th16_c4_ColTailLoop:
    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmla v12.4s, v25.4s, v24.s[0]
    fmla v13.4s, v26.4s, v24.s[0]
    fmla v14.4s, v27.4s, v24.s[0]
    fmla v15.4s, v28.4s, v24.s[0]
    add x10, x10, #64
    add x12, x12, #1
    cmp x12, x4
    b.lt L_n_th16_c4_ColTailLoop

L_n_th16_c4_Reduce:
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

L_n_th16_c4_TailRows:
    cbz x20, L_n_th16_c4_Done

    mov x10, x1
    mov x11, x2
    mov x12, xzr

    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
    mov x15, x19
    ld1 {v12.s}[0], [x15], #4
    cmp x20, #1
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v12.s}[1], [x15], #4
    cmp x20, #2
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v12.s}[2], [x15], #4
    cmp x20, #3
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v12.s}[3], [x15], #4
    cmp x20, #4
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v13.s}[0], [x15], #4
    cmp x20, #5
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v13.s}[1], [x15], #4
    cmp x20, #6
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v13.s}[2], [x15], #4
    cmp x20, #7
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v13.s}[3], [x15], #4
    cmp x20, #8
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v14.s}[0], [x15], #4
    cmp x20, #9
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v14.s}[1], [x15], #4
    cmp x20, #10
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v14.s}[2], [x15], #4
    cmp x20, #11
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v14.s}[3], [x15], #4
    cmp x20, #12
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v15.s}[0], [x15], #4
    cmp x20, #13
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v15.s}[1], [x15], #4
    cmp x20, #14
    b.eq L_n_th16_c4_TailYLoaded
    ld1 {v15.s}[2], [x15], #4

L_n_th16_c4_TailYLoaded:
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

    cbz x14, L_n_th16_c4_TailColTail

    .p2align 4
L_n_th16_c4_TailColLoop:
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
    cmp x12, x14
    b.lt L_n_th16_c4_TailColLoop

L_n_th16_c4_TailColTail:
    cmp x12, x4
    b.ge L_n_th16_c4_TailReduce

    .p2align 4
L_n_th16_c4_TailColTailLoop:
    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmla v12.4s, v25.4s, v24.s[0]
    fmla v13.4s, v26.4s, v24.s[0]
    fmla v14.4s, v27.4s, v24.s[0]
    fmla v15.4s, v28.4s, v24.s[0]
    add x10, x10, #64
    add x12, x12, #1
    cmp x12, x4
    b.lt L_n_th16_c4_TailColTailLoop

L_n_th16_c4_TailReduce:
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

    mov x15, x0
    st1 {v0.s}[0], [x15], #4
    cmp x20, #1
    b.eq L_n_th16_c4_Done
    st1 {v0.s}[1], [x15], #4
    cmp x20, #2
    b.eq L_n_th16_c4_Done
    st1 {v0.s}[2], [x15], #4
    cmp x20, #3
    b.eq L_n_th16_c4_Done
    st1 {v0.s}[3], [x15], #4
    cmp x20, #4
    b.eq L_n_th16_c4_Done
    st1 {v1.s}[0], [x15], #4
    cmp x20, #5
    b.eq L_n_th16_c4_Done
    st1 {v1.s}[1], [x15], #4
    cmp x20, #6
    b.eq L_n_th16_c4_Done
    st1 {v1.s}[2], [x15], #4
    cmp x20, #7
    b.eq L_n_th16_c4_Done
    st1 {v1.s}[3], [x15], #4
    cmp x20, #8
    b.eq L_n_th16_c4_Done
    st1 {v2.s}[0], [x15], #4
    cmp x20, #9
    b.eq L_n_th16_c4_Done
    st1 {v2.s}[1], [x15], #4
    cmp x20, #10
    b.eq L_n_th16_c4_Done
    st1 {v2.s}[2], [x15], #4
    cmp x20, #11
    b.eq L_n_th16_c4_Done
    st1 {v2.s}[3], [x15], #4
    cmp x20, #12
    b.eq L_n_th16_c4_Done
    st1 {v3.s}[0], [x15], #4
    cmp x20, #13
    b.eq L_n_th16_c4_Done
    st1 {v3.s}[1], [x15], #4
    cmp x20, #14
    b.eq L_n_th16_c4_Done
    st1 {v3.s}[2], [x15], #4

L_n_th16_c4_Done:
    ldp d14, d15, [sp], #16
    ldp d12, d13, [sp], #16
    ldp d10, d11, [sp], #16
    ldp d8,  d9,  [sp], #16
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

    and x20, x3, #15         // row tail
    sub x13, x3, x20         // rows rounded down to TH=16
    and x16, x4, #7          // output-column tail
    sub x14, x4, x16         // cols rounded down to multiple of 8

    // End pointer for full 8-column output blocks.
    lsl x15, x14, #2
    add x15, x0, x15
    cbz x14, L_t_th16_ColTail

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

    cbz x13, L_t_th16_RowTail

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
    cmp x12, x13
    b.lt L_t_th16_Cloop

L_t_th16_RowTail:
    cbz x20, L_t_th16_Reduce

    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    mov x17, x11
    ld1 {v24.s}[0], [x17], #4
    cmp x20, #1
    b.eq L_t_th16_XTailLoaded
    ld1 {v24.s}[1], [x17], #4
    cmp x20, #2
    b.eq L_t_th16_XTailLoaded
    ld1 {v24.s}[2], [x17], #4
    cmp x20, #3
    b.eq L_t_th16_XTailLoaded
    ld1 {v24.s}[3], [x17], #4
    cmp x20, #4
    b.eq L_t_th16_XTailLoaded
    ld1 {v25.s}[0], [x17], #4
    cmp x20, #5
    b.eq L_t_th16_XTailLoaded
    ld1 {v25.s}[1], [x17], #4
    cmp x20, #6
    b.eq L_t_th16_XTailLoaded
    ld1 {v25.s}[2], [x17], #4
    cmp x20, #7
    b.eq L_t_th16_XTailLoaded
    ld1 {v25.s}[3], [x17], #4
    cmp x20, #8
    b.eq L_t_th16_XTailLoaded
    ld1 {v26.s}[0], [x17], #4
    cmp x20, #9
    b.eq L_t_th16_XTailLoaded
    ld1 {v26.s}[1], [x17], #4
    cmp x20, #10
    b.eq L_t_th16_XTailLoaded
    ld1 {v26.s}[2], [x17], #4
    cmp x20, #11
    b.eq L_t_th16_XTailLoaded
    ld1 {v26.s}[3], [x17], #4
    cmp x20, #12
    b.eq L_t_th16_XTailLoaded
    ld1 {v27.s}[0], [x17], #4
    cmp x20, #13
    b.eq L_t_th16_XTailLoaded
    ld1 {v27.s}[1], [x17], #4
    cmp x20, #14
    b.eq L_t_th16_XTailLoaded
    ld1 {v27.s}[2], [x17], #4

L_t_th16_XTailLoaded:
    ldp q28, q29, [x10]
    fmla v0.4s, v28.4s, v24.4s
    fmla v1.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #32]
    fmla v0.4s, v28.4s, v26.4s
    fmla v1.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #64]
    fmla v2.4s, v28.4s, v24.4s
    fmla v3.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #96]
    fmla v2.4s, v28.4s, v26.4s
    fmla v3.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #128]
    fmla v4.4s, v28.4s, v24.4s
    fmla v5.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #160]
    fmla v4.4s, v28.4s, v26.4s
    fmla v5.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #192]
    fmla v6.4s, v28.4s, v24.4s
    fmla v7.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #224]
    fmla v6.4s, v28.4s, v26.4s
    fmla v7.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #256]
    fmla v16.4s, v28.4s, v24.4s
    fmla v17.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #288]
    fmla v16.4s, v28.4s, v26.4s
    fmla v17.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #320]
    fmla v18.4s, v28.4s, v24.4s
    fmla v19.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #352]
    fmla v18.4s, v28.4s, v26.4s
    fmla v19.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #384]
    fmla v20.4s, v28.4s, v24.4s
    fmla v21.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #416]
    fmla v20.4s, v28.4s, v26.4s
    fmla v21.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #448]
    fmla v22.4s, v28.4s, v24.4s
    fmla v23.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #480]
    fmla v22.4s, v28.4s, v26.4s
    fmla v23.4s, v29.4s, v27.4s

L_t_th16_Reduce:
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

    cmp x0, x15
    b.lt L_t_th16_Rloop

L_t_th16_ColTail:
    cbz x16, L_t_th16_Done

    .p2align 4
L_t_th16_ColTailLoop:
    mov x10, x1
    mov x11, x2
    mov x12, xzr
    movi v0.4s, #0
    movi v1.4s, #0

    cbz x13, L_t_th16_ColTailRowTail

    .p2align 4
L_t_th16_ColTailCloop:
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]

    ldp q28, q29, [x10]
    fmla v0.4s, v28.4s, v24.4s
    fmla v1.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #32]
    fmla v0.4s, v28.4s, v26.4s
    fmla v1.4s, v29.4s, v27.4s

    add x10, x10, x8
    add x11, x11, #64
    add x12, x12, #16
    cmp x12, x13
    b.lt L_t_th16_ColTailCloop

L_t_th16_ColTailRowTail:
    cbz x20, L_t_th16_ColTailReduce

    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    mov x17, x11
    ld1 {v24.s}[0], [x17], #4
    cmp x20, #1
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v24.s}[1], [x17], #4
    cmp x20, #2
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v24.s}[2], [x17], #4
    cmp x20, #3
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v24.s}[3], [x17], #4
    cmp x20, #4
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v25.s}[0], [x17], #4
    cmp x20, #5
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v25.s}[1], [x17], #4
    cmp x20, #6
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v25.s}[2], [x17], #4
    cmp x20, #7
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v25.s}[3], [x17], #4
    cmp x20, #8
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v26.s}[0], [x17], #4
    cmp x20, #9
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v26.s}[1], [x17], #4
    cmp x20, #10
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v26.s}[2], [x17], #4
    cmp x20, #11
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v26.s}[3], [x17], #4
    cmp x20, #12
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v27.s}[0], [x17], #4
    cmp x20, #13
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v27.s}[1], [x17], #4
    cmp x20, #14
    b.eq L_t_th16_ColTailXTailLoaded
    ld1 {v27.s}[2], [x17], #4

L_t_th16_ColTailXTailLoaded:
    ldp q28, q29, [x10]
    fmla v0.4s, v28.4s, v24.4s
    fmla v1.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #32]
    fmla v0.4s, v28.4s, v26.4s
    fmla v1.4s, v29.4s, v27.4s

L_t_th16_ColTailReduce:
    fadd v0.4s, v0.4s, v1.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp v0.4s, v0.4s, v0.4s
    ldr s24, [x19]
    fadd s0, s0, s24
    str s0, [x0]

    add x0, x0, #4
    add x19, x19, #4
    add x1, x1, #64
    subs x16, x16, #1
    b.ne L_t_th16_ColTailLoop

L_t_th16_Done:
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

    and x20, x3, #7          // row tail
    sub x13, x3, x20         // rows rounded down to TH=8
    and x16, x4, #7          // output-column tail
    sub x14, x4, x16         // cols rounded down to multiple of 8

    // End pointer for full 8-column output blocks.
    lsl x15, x14, #3
    add x15, x0, x15
    cbz x14, L_d_t8_ColTail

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

    cbz x13, L_d_t8_RowTail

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
    cmp x12, x13
    b.lt L_d_t8_Cloop

L_d_t8_RowTail:
    cbz x20, L_d_t8_Reduce

    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
    movi v27.16b, #0
    mov x17, x11
    ld1 {v24.d}[0], [x17], #8
    cmp x20, #1
    b.eq L_d_t8_XTailLoaded
    ld1 {v24.d}[1], [x17], #8
    cmp x20, #2
    b.eq L_d_t8_XTailLoaded
    ld1 {v25.d}[0], [x17], #8
    cmp x20, #3
    b.eq L_d_t8_XTailLoaded
    ld1 {v25.d}[1], [x17], #8
    cmp x20, #4
    b.eq L_d_t8_XTailLoaded
    ld1 {v26.d}[0], [x17], #8
    cmp x20, #5
    b.eq L_d_t8_XTailLoaded
    ld1 {v26.d}[1], [x17], #8
    cmp x20, #6
    b.eq L_d_t8_XTailLoaded
    ld1 {v27.d}[0], [x17], #8

L_d_t8_XTailLoaded:
    ldp q28, q29, [x10, #0]
    ldp q30, q31, [x10, #32]
    fmla v0.2d, v28.2d, v24.2d
    fmla v0.2d, v29.2d, v25.2d
    fmla v0.2d, v30.2d, v26.2d
    fmla v0.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #64]
    ldp q30, q31, [x10, #96]
    fmla v1.2d, v28.2d, v24.2d
    fmla v1.2d, v29.2d, v25.2d
    fmla v1.2d, v30.2d, v26.2d
    fmla v1.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #128]
    ldp q30, q31, [x10, #160]
    fmla v2.2d, v28.2d, v24.2d
    fmla v2.2d, v29.2d, v25.2d
    fmla v2.2d, v30.2d, v26.2d
    fmla v2.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #192]
    ldp q30, q31, [x10, #224]
    fmla v3.2d, v28.2d, v24.2d
    fmla v3.2d, v29.2d, v25.2d
    fmla v3.2d, v30.2d, v26.2d
    fmla v3.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #256]
    ldp q30, q31, [x10, #288]
    fmla v4.2d, v28.2d, v24.2d
    fmla v4.2d, v29.2d, v25.2d
    fmla v4.2d, v30.2d, v26.2d
    fmla v4.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #320]
    ldp q30, q31, [x10, #352]
    fmla v5.2d, v28.2d, v24.2d
    fmla v5.2d, v29.2d, v25.2d
    fmla v5.2d, v30.2d, v26.2d
    fmla v5.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #384]
    ldp q30, q31, [x10, #416]
    fmla v6.2d, v28.2d, v24.2d
    fmla v6.2d, v29.2d, v25.2d
    fmla v6.2d, v30.2d, v26.2d
    fmla v6.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #448]
    ldp q30, q31, [x10, #480]
    fmla v7.2d, v28.2d, v24.2d
    fmla v7.2d, v29.2d, v25.2d
    fmla v7.2d, v30.2d, v26.2d
    fmla v7.2d, v31.2d, v27.2d

L_d_t8_Reduce:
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
    cmp x0, x15
    b.lt L_d_t8_Rloop

L_d_t8_ColTail:
    cbz x16, L_d_t8_Done

    .p2align 4
L_d_t8_ColTailLoop:
    mov x10, x1
    mov x11, x2
    mov x12, xzr
    movi v0.16b, #0

    cbz x13, L_d_t8_ColTailRowTail

    .p2align 4
L_d_t8_ColTailCloop:
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]

    ldp q28, q29, [x10]
    ldp q30, q31, [x10, #32]
    fmla v0.2d, v28.2d, v24.2d
    fmla v0.2d, v29.2d, v25.2d
    fmla v0.2d, v30.2d, v26.2d
    fmla v0.2d, v31.2d, v27.2d

    add x10, x10, x8
    add x11, x11, #64
    add x12, x12, #8
    cmp x12, x13
    b.lt L_d_t8_ColTailCloop

L_d_t8_ColTailRowTail:
    cbz x20, L_d_t8_ColTailReduce

    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
    movi v27.16b, #0
    mov x17, x11
    ld1 {v24.d}[0], [x17], #8
    cmp x20, #1
    b.eq L_d_t8_ColTailXTailLoaded
    ld1 {v24.d}[1], [x17], #8
    cmp x20, #2
    b.eq L_d_t8_ColTailXTailLoaded
    ld1 {v25.d}[0], [x17], #8
    cmp x20, #3
    b.eq L_d_t8_ColTailXTailLoaded
    ld1 {v25.d}[1], [x17], #8
    cmp x20, #4
    b.eq L_d_t8_ColTailXTailLoaded
    ld1 {v26.d}[0], [x17], #8
    cmp x20, #5
    b.eq L_d_t8_ColTailXTailLoaded
    ld1 {v26.d}[1], [x17], #8
    cmp x20, #6
    b.eq L_d_t8_ColTailXTailLoaded
    ld1 {v27.d}[0], [x17], #8

L_d_t8_ColTailXTailLoaded:
    ldp q28, q29, [x10]
    ldp q30, q31, [x10, #32]
    fmla v0.2d, v28.2d, v24.2d
    fmla v0.2d, v29.2d, v25.2d
    fmla v0.2d, v30.2d, v26.2d
    fmla v0.2d, v31.2d, v27.2d

L_d_t8_ColTailReduce:
    faddp v0.2d, v0.2d, v0.2d
    ldr d24, [x19]
    fadd d0, d0, d24
    str d0, [x0]

    add x0, x0, #8
    add x19, x19, #8
    add x1, x1, #64
    subs x16, x16, #1
    b.ne L_d_t8_ColTailLoop

L_d_t8_Done:
    ldp x19, x20, [sp], #16
    ret

// ==========================================
// _d_fma_mv_n_th8_c4
// y += A * x. A is rows x cols, TH=8 (f64).
// x0=dst, x1=y, x2=A, x3=x, x4=rows, x5=cols
// ==========================================
    .p2align 2
_d_fma_mv_n_th8_c4:
    stp x19, x20, [sp, #-16]!
    stp d8,  d9,  [sp, #-16]!
    stp d10, d11, [sp, #-16]!
    stp d12, d13, [sp, #-16]!
    stp d14, d15, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5

    cbz x3, L_d_n8_c4_Done

    // strip stride bytes = cols * TH * sizeof(f64) = cols * 64
    lsl x8, x4, #6

    and x20, x3, #7          // row tail
    sub x13, x3, x20         // rows rounded down to TH=8
    and x14, x4, #3
    sub x14, x4, x14         // cols rounded down to multiple of 4

    // full-tile dst end pointer
    lsl x9, x13, #3
    add x9, x0, x9
    cbz x13, L_d_n8_c4_TailRows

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

    cbz x14, L_d_n8_c4_ColTail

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
    cmp x12, x14
    b.lt L_d_n8_c4_Cloop

L_d_n8_c4_ColTail:
    cmp x12, x4
    b.ge L_d_n8_c4_Reduce

    .p2align 4
L_d_n8_c4_ColTailLoop:
    ldr d24, [x11], #8
    ldp q28, q29, [x10]
    ldp q30, q31, [x10, #32]
    fmla v12.2d, v28.2d, v24.d[0]
    fmla v13.2d, v29.2d, v24.d[0]
    fmla v14.2d, v30.2d, v24.d[0]
    fmla v15.2d, v31.2d, v24.d[0]
    add x10, x10, #64
    add x12, x12, #1
    cmp x12, x4
    b.lt L_d_n8_c4_ColTailLoop

L_d_n8_c4_Reduce:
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

L_d_n8_c4_TailRows:
    cbz x20, L_d_n8_c4_Done

    mov x10, x1
    mov x11, x2
    mov x12, xzr

    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
    mov x15, x19
    ld1 {v12.d}[0], [x15], #8
    cmp x20, #1
    b.eq L_d_n8_c4_TailYLoaded
    ld1 {v12.d}[1], [x15], #8
    cmp x20, #2
    b.eq L_d_n8_c4_TailYLoaded
    ld1 {v13.d}[0], [x15], #8
    cmp x20, #3
    b.eq L_d_n8_c4_TailYLoaded
    ld1 {v13.d}[1], [x15], #8
    cmp x20, #4
    b.eq L_d_n8_c4_TailYLoaded
    ld1 {v14.d}[0], [x15], #8
    cmp x20, #5
    b.eq L_d_n8_c4_TailYLoaded
    ld1 {v14.d}[1], [x15], #8
    cmp x20, #6
    b.eq L_d_n8_c4_TailYLoaded
    ld1 {v15.d}[0], [x15], #8

L_d_n8_c4_TailYLoaded:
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

    cbz x14, L_d_n8_c4_TailColTail

    .p2align 4
L_d_n8_c4_TailColLoop:
    ldp q24, q25, [x11], #32

    ldp q28, q29, [x10, #0]
    ldp q30, q31, [x10, #32]
    fmla v0.2d, v28.2d, v24.d[0]
    fmla v1.2d, v29.2d, v24.d[0]
    fmla v2.2d, v30.2d, v24.d[0]
    fmla v3.2d, v31.2d, v24.d[0]

    ldp q28, q29, [x10, #64]
    ldp q30, q31, [x10, #96]
    fmla v4.2d, v28.2d, v24.d[1]
    fmla v5.2d, v29.2d, v24.d[1]
    fmla v6.2d, v30.2d, v24.d[1]
    fmla v7.2d, v31.2d, v24.d[1]

    ldp q28, q29, [x10, #128]
    ldp q30, q31, [x10, #160]
    fmla v8.2d, v28.2d, v25.d[0]
    fmla v9.2d, v29.2d, v25.d[0]
    fmla v10.2d, v30.2d, v25.d[0]
    fmla v11.2d, v31.2d, v25.d[0]

    ldp q28, q29, [x10, #192]
    ldp q30, q31, [x10, #224]
    fmla v12.2d, v28.2d, v25.d[1]
    fmla v13.2d, v29.2d, v25.d[1]
    fmla v14.2d, v30.2d, v25.d[1]
    fmla v15.2d, v31.2d, v25.d[1]

    add x10, x10, #256
    add x12, x12, #4
    cmp x12, x14
    b.lt L_d_n8_c4_TailColLoop

L_d_n8_c4_TailColTail:
    cmp x12, x4
    b.ge L_d_n8_c4_TailReduce

    .p2align 4
L_d_n8_c4_TailColTailLoop:
    ldr d24, [x11], #8
    ldp q28, q29, [x10]
    ldp q30, q31, [x10, #32]
    fmla v12.2d, v28.2d, v24.d[0]
    fmla v13.2d, v29.2d, v24.d[0]
    fmla v14.2d, v30.2d, v24.d[0]
    fmla v15.2d, v31.2d, v24.d[0]
    add x10, x10, #64
    add x12, x12, #1
    cmp x12, x4
    b.lt L_d_n8_c4_TailColTailLoop

L_d_n8_c4_TailReduce:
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

    mov x15, x0
    st1 {v0.d}[0], [x15], #8
    cmp x20, #1
    b.eq L_d_n8_c4_Done
    st1 {v0.d}[1], [x15], #8
    cmp x20, #2
    b.eq L_d_n8_c4_Done
    st1 {v1.d}[0], [x15], #8
    cmp x20, #3
    b.eq L_d_n8_c4_Done
    st1 {v1.d}[1], [x15], #8
    cmp x20, #4
    b.eq L_d_n8_c4_Done
    st1 {v2.d}[0], [x15], #8
    cmp x20, #5
    b.eq L_d_n8_c4_Done
    st1 {v2.d}[1], [x15], #8
    cmp x20, #6
    b.eq L_d_n8_c4_Done
    st1 {v3.d}[0], [x15], #8

L_d_n8_c4_Done:
    ldp d14, d15, [sp], #16
    ldp d12, d13, [sp], #16
    ldp d10, d11, [sp], #16
    ldp d8,  d9,  [sp], #16
    ldp x19, x20, [sp], #16
    ret

    .text
    .globl _s_fms_mv_n_th16_c4
    .globl _s_fms_mv_t_th16
    .globl _d_fms_mv_n_th8_c4
    .globl _d_fms_mv_t_th8
    .p2align 2

// ==========================================
// _s_fms_mv_n_th16_c4
// y -= A * x. A is rows x cols, TH=16.
// Keeps 4 accumulators per output component (column classes mod 4).
// Processes one TH=16 tile per outer iteration.
// ==========================================
    .p2align 2
_s_fms_mv_n_th16_c4:
    stp x19, x20, [sp, #-16]!
    stp d8,  d9,  [sp, #-16]!
    stp d10, d11, [sp, #-16]!
    stp d12, d13, [sp, #-16]!
    stp d14, d15, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5

    cbz x3, L_fms_n_th16_c4_Done

    // Stride = cols * 64
    lsl x8, x4, #6

    and x20, x3, #15         // row tail
    sub x13, x3, x20         // rows rounded down to TH=16
    and x14, x4, #3
    sub x14, x4, x14         // cols rounded down to multiple of 4

    // full-tile dst end pointer
    lsl x9, x13, #2
    add x9, x0, x9
    cbz x13, L_fms_n_th16_c4_TailRows

    .p2align 4
L_fms_n_th16_c4_Rloop:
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

    cbz x14, L_fms_n_th16_c4_ColTail

    .p2align 4
L_fms_n_th16_c4_ColLoop:
    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmls v0.4s, v25.4s, v24.s[0]
    fmls v1.4s, v26.4s, v24.s[0]
    fmls v2.4s, v27.4s, v24.s[0]
    fmls v3.4s, v28.4s, v24.s[0]
    add x10, x10, #64

    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmls v4.4s, v25.4s, v24.s[0]
    fmls v5.4s, v26.4s, v24.s[0]
    fmls v6.4s, v27.4s, v24.s[0]
    fmls v7.4s, v28.4s, v24.s[0]
    add x10, x10, #64

    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmls v8.4s, v25.4s, v24.s[0]
    fmls v9.4s, v26.4s, v24.s[0]
    fmls v10.4s, v27.4s, v24.s[0]
    fmls v11.4s, v28.4s, v24.s[0]
    add x10, x10, #64

    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmls v12.4s, v25.4s, v24.s[0]
    fmls v13.4s, v26.4s, v24.s[0]
    fmls v14.4s, v27.4s, v24.s[0]
    fmls v15.4s, v28.4s, v24.s[0]
    add x10, x10, #64

    add x12, x12, #4
    cmp x12, x14
    b.lt L_fms_n_th16_c4_ColLoop

L_fms_n_th16_c4_ColTail:
    cmp x12, x4
    b.ge L_fms_n_th16_c4_Reduce

    .p2align 4
L_fms_n_th16_c4_ColTailLoop:
    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmls v12.4s, v25.4s, v24.s[0]
    fmls v13.4s, v26.4s, v24.s[0]
    fmls v14.4s, v27.4s, v24.s[0]
    fmls v15.4s, v28.4s, v24.s[0]
    add x10, x10, #64
    add x12, x12, #1
    cmp x12, x4
    b.lt L_fms_n_th16_c4_ColTailLoop

L_fms_n_th16_c4_Reduce:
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
    b.lt L_fms_n_th16_c4_Rloop

L_fms_n_th16_c4_TailRows:
    cbz x20, L_fms_n_th16_c4_Done

    mov x10, x1
    mov x11, x2
    mov x12, xzr

    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
    mov x15, x19
    ld1 {v12.s}[0], [x15], #4
    cmp x20, #1
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v12.s}[1], [x15], #4
    cmp x20, #2
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v12.s}[2], [x15], #4
    cmp x20, #3
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v12.s}[3], [x15], #4
    cmp x20, #4
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v13.s}[0], [x15], #4
    cmp x20, #5
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v13.s}[1], [x15], #4
    cmp x20, #6
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v13.s}[2], [x15], #4
    cmp x20, #7
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v13.s}[3], [x15], #4
    cmp x20, #8
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v14.s}[0], [x15], #4
    cmp x20, #9
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v14.s}[1], [x15], #4
    cmp x20, #10
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v14.s}[2], [x15], #4
    cmp x20, #11
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v14.s}[3], [x15], #4
    cmp x20, #12
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v15.s}[0], [x15], #4
    cmp x20, #13
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v15.s}[1], [x15], #4
    cmp x20, #14
    b.eq L_fms_n_th16_c4_TailYLoaded
    ld1 {v15.s}[2], [x15], #4

L_fms_n_th16_c4_TailYLoaded:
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

    cbz x14, L_fms_n_th16_c4_TailColTail

    .p2align 4
L_fms_n_th16_c4_TailColLoop:
    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmls v0.4s, v25.4s, v24.s[0]
    fmls v1.4s, v26.4s, v24.s[0]
    fmls v2.4s, v27.4s, v24.s[0]
    fmls v3.4s, v28.4s, v24.s[0]
    add x10, x10, #64

    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmls v4.4s, v25.4s, v24.s[0]
    fmls v5.4s, v26.4s, v24.s[0]
    fmls v6.4s, v27.4s, v24.s[0]
    fmls v7.4s, v28.4s, v24.s[0]
    add x10, x10, #64

    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmls v8.4s, v25.4s, v24.s[0]
    fmls v9.4s, v26.4s, v24.s[0]
    fmls v10.4s, v27.4s, v24.s[0]
    fmls v11.4s, v28.4s, v24.s[0]
    add x10, x10, #64

    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmls v12.4s, v25.4s, v24.s[0]
    fmls v13.4s, v26.4s, v24.s[0]
    fmls v14.4s, v27.4s, v24.s[0]
    fmls v15.4s, v28.4s, v24.s[0]
    add x10, x10, #64

    add x12, x12, #4
    cmp x12, x14
    b.lt L_fms_n_th16_c4_TailColLoop

L_fms_n_th16_c4_TailColTail:
    cmp x12, x4
    b.ge L_fms_n_th16_c4_TailReduce

    .p2align 4
L_fms_n_th16_c4_TailColTailLoop:
    ldr s24, [x11], #4
    ldp q25, q26, [x10]
    ldp q27, q28, [x10, #32]
    fmls v12.4s, v25.4s, v24.s[0]
    fmls v13.4s, v26.4s, v24.s[0]
    fmls v14.4s, v27.4s, v24.s[0]
    fmls v15.4s, v28.4s, v24.s[0]
    add x10, x10, #64
    add x12, x12, #1
    cmp x12, x4
    b.lt L_fms_n_th16_c4_TailColTailLoop

L_fms_n_th16_c4_TailReduce:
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

    mov x15, x0
    st1 {v0.s}[0], [x15], #4
    cmp x20, #1
    b.eq L_fms_n_th16_c4_Done
    st1 {v0.s}[1], [x15], #4
    cmp x20, #2
    b.eq L_fms_n_th16_c4_Done
    st1 {v0.s}[2], [x15], #4
    cmp x20, #3
    b.eq L_fms_n_th16_c4_Done
    st1 {v0.s}[3], [x15], #4
    cmp x20, #4
    b.eq L_fms_n_th16_c4_Done
    st1 {v1.s}[0], [x15], #4
    cmp x20, #5
    b.eq L_fms_n_th16_c4_Done
    st1 {v1.s}[1], [x15], #4
    cmp x20, #6
    b.eq L_fms_n_th16_c4_Done
    st1 {v1.s}[2], [x15], #4
    cmp x20, #7
    b.eq L_fms_n_th16_c4_Done
    st1 {v1.s}[3], [x15], #4
    cmp x20, #8
    b.eq L_fms_n_th16_c4_Done
    st1 {v2.s}[0], [x15], #4
    cmp x20, #9
    b.eq L_fms_n_th16_c4_Done
    st1 {v2.s}[1], [x15], #4
    cmp x20, #10
    b.eq L_fms_n_th16_c4_Done
    st1 {v2.s}[2], [x15], #4
    cmp x20, #11
    b.eq L_fms_n_th16_c4_Done
    st1 {v2.s}[3], [x15], #4
    cmp x20, #12
    b.eq L_fms_n_th16_c4_Done
    st1 {v3.s}[0], [x15], #4
    cmp x20, #13
    b.eq L_fms_n_th16_c4_Done
    st1 {v3.s}[1], [x15], #4
    cmp x20, #14
    b.eq L_fms_n_th16_c4_Done
    st1 {v3.s}[2], [x15], #4

L_fms_n_th16_c4_Done:
    ldp d14, d15, [sp], #16
    ldp d12, d13, [sp], #16
    ldp d10, d11, [sp], #16
    ldp d8,  d9,  [sp], #16
    ldp x19, x20, [sp], #16
    ret

// ==========================================
// _s_fms_mv_t_th16
// y -= A^T * x.  A is rows x cols, TH=16.
// x0=y, x1=A, x2=x, x3=rows, x4=cols
// Processes 8 output y elements per outer iteration.
// Inner loop processes 16 rows (1 tile) per iteration.
// Stride = cols * 64
// ==========================================
    .p2align 2
_s_fms_mv_t_th16:
    stp x19, x20, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5

    // Stride = cols * 64
    lsl x8, x4, #6           // x8 = Stride

    and x20, x3, #15         // row tail
    sub x13, x3, x20         // rows rounded down to TH=16
    and x16, x4, #7          // output-column tail
    sub x14, x4, x16         // cols rounded down to multiple of 8

    // End pointer for full 8-column output blocks.
    lsl x15, x14, #2
    add x15, x0, x15
    cbz x14, L_fms_t_th16_ColTail

    .p2align 4
L_fms_t_th16_Rloop:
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

    cbz x13, L_fms_t_th16_RowTail

    .p2align 4
L_fms_t_th16_Cloop:
    // Load x[k..k+15] into v24-v27 (4 q-regs = 16 floats)
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]

    // 8 columns of A tile (8 output y elements)
    // Each column is 64 bytes = 16 floats = 4 q-regs
    // We load column data and multiply element-wise with x

    // Column 0: A[k..k+15, col+0]
    ldp q28, q29, [x10]
    fmls v0.4s, v28.4s, v24.4s
    fmls v1.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #32]
    fmls v0.4s, v28.4s, v26.4s
    fmls v1.4s, v29.4s, v27.4s

    // Column 1: A[k..k+15, col+1]
    ldp q28, q29, [x10, #64]
    fmls v2.4s, v28.4s, v24.4s
    fmls v3.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #96]
    fmls v2.4s, v28.4s, v26.4s
    fmls v3.4s, v29.4s, v27.4s

    // Column 2: A[k..k+15, col+2]
    ldp q28, q29, [x10, #128]
    fmls v4.4s, v28.4s, v24.4s
    fmls v5.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #160]
    fmls v4.4s, v28.4s, v26.4s
    fmls v5.4s, v29.4s, v27.4s

    // Column 3: A[k..k+15, col+3]
    ldp q28, q29, [x10, #192]
    fmls v6.4s, v28.4s, v24.4s
    fmls v7.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #224]
    fmls v6.4s, v28.4s, v26.4s
    fmls v7.4s, v29.4s, v27.4s

    // Column 4: A[k..k+15, col+4]
    ldp q28, q29, [x10, #256]
    fmls v16.4s, v28.4s, v24.4s
    fmls v17.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #288]
    fmls v16.4s, v28.4s, v26.4s
    fmls v17.4s, v29.4s, v27.4s

    // Column 5: A[k..k+15, col+5]
    ldp q28, q29, [x10, #320]
    fmls v18.4s, v28.4s, v24.4s
    fmls v19.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #352]
    fmls v18.4s, v28.4s, v26.4s
    fmls v19.4s, v29.4s, v27.4s

    // Column 6: A[k..k+15, col+6]
    ldp q28, q29, [x10, #384]
    fmls v20.4s, v28.4s, v24.4s
    fmls v21.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #416]
    fmls v20.4s, v28.4s, v26.4s
    fmls v21.4s, v29.4s, v27.4s

    // Column 7: A[k..k+15, col+7]
    ldp q28, q29, [x10, #448]
    fmls v22.4s, v28.4s, v24.4s
    fmls v23.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #480]
    fmls v22.4s, v28.4s, v26.4s
    fmls v23.4s, v29.4s, v27.4s

    add x10, x10, x8         // A += Stride (next tile)
    add x12, x12, #16
    add x11, x11, #64        // x += 16 floats
    cmp x12, x13
    b.lt L_fms_t_th16_Cloop

L_fms_t_th16_RowTail:
    cbz x20, L_fms_t_th16_Reduce

    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    mov x17, x11
    ld1 {v24.s}[0], [x17], #4
    cmp x20, #1
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v24.s}[1], [x17], #4
    cmp x20, #2
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v24.s}[2], [x17], #4
    cmp x20, #3
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v24.s}[3], [x17], #4
    cmp x20, #4
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v25.s}[0], [x17], #4
    cmp x20, #5
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v25.s}[1], [x17], #4
    cmp x20, #6
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v25.s}[2], [x17], #4
    cmp x20, #7
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v25.s}[3], [x17], #4
    cmp x20, #8
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v26.s}[0], [x17], #4
    cmp x20, #9
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v26.s}[1], [x17], #4
    cmp x20, #10
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v26.s}[2], [x17], #4
    cmp x20, #11
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v26.s}[3], [x17], #4
    cmp x20, #12
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v27.s}[0], [x17], #4
    cmp x20, #13
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v27.s}[1], [x17], #4
    cmp x20, #14
    b.eq L_fms_t_th16_XTailLoaded
    ld1 {v27.s}[2], [x17], #4

L_fms_t_th16_XTailLoaded:
    ldp q28, q29, [x10]
    fmls v0.4s, v28.4s, v24.4s
    fmls v1.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #32]
    fmls v0.4s, v28.4s, v26.4s
    fmls v1.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #64]
    fmls v2.4s, v28.4s, v24.4s
    fmls v3.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #96]
    fmls v2.4s, v28.4s, v26.4s
    fmls v3.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #128]
    fmls v4.4s, v28.4s, v24.4s
    fmls v5.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #160]
    fmls v4.4s, v28.4s, v26.4s
    fmls v5.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #192]
    fmls v6.4s, v28.4s, v24.4s
    fmls v7.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #224]
    fmls v6.4s, v28.4s, v26.4s
    fmls v7.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #256]
    fmls v16.4s, v28.4s, v24.4s
    fmls v17.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #288]
    fmls v16.4s, v28.4s, v26.4s
    fmls v17.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #320]
    fmls v18.4s, v28.4s, v24.4s
    fmls v19.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #352]
    fmls v18.4s, v28.4s, v26.4s
    fmls v19.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #384]
    fmls v20.4s, v28.4s, v24.4s
    fmls v21.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #416]
    fmls v20.4s, v28.4s, v26.4s
    fmls v21.4s, v29.4s, v27.4s

    ldp q28, q29, [x10, #448]
    fmls v22.4s, v28.4s, v24.4s
    fmls v23.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #480]
    fmls v22.4s, v28.4s, v26.4s
    fmls v23.4s, v29.4s, v27.4s

L_fms_t_th16_Reduce:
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

    add x0, x0, #32           // y -= 8 floats
    add x19, x19, #32
    add x1, x1, #512          // A += 8 columns * 64 bytes

    cmp x0, x15
    b.lt L_fms_t_th16_Rloop

L_fms_t_th16_ColTail:
    cbz x16, L_fms_t_th16_Done

    .p2align 4
L_fms_t_th16_ColTailLoop:
    mov x10, x1
    mov x11, x2
    mov x12, xzr
    movi v0.4s, #0
    movi v1.4s, #0

    cbz x13, L_fms_t_th16_ColTailRowTail

    .p2align 4
L_fms_t_th16_ColTailCloop:
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]

    ldp q28, q29, [x10]
    fmls v0.4s, v28.4s, v24.4s
    fmls v1.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #32]
    fmls v0.4s, v28.4s, v26.4s
    fmls v1.4s, v29.4s, v27.4s

    add x10, x10, x8
    add x11, x11, #64
    add x12, x12, #16
    cmp x12, x13
    b.lt L_fms_t_th16_ColTailCloop

L_fms_t_th16_ColTailRowTail:
    cbz x20, L_fms_t_th16_ColTailReduce

    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    mov x17, x11
    ld1 {v24.s}[0], [x17], #4
    cmp x20, #1
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v24.s}[1], [x17], #4
    cmp x20, #2
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v24.s}[2], [x17], #4
    cmp x20, #3
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v24.s}[3], [x17], #4
    cmp x20, #4
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v25.s}[0], [x17], #4
    cmp x20, #5
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v25.s}[1], [x17], #4
    cmp x20, #6
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v25.s}[2], [x17], #4
    cmp x20, #7
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v25.s}[3], [x17], #4
    cmp x20, #8
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v26.s}[0], [x17], #4
    cmp x20, #9
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v26.s}[1], [x17], #4
    cmp x20, #10
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v26.s}[2], [x17], #4
    cmp x20, #11
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v26.s}[3], [x17], #4
    cmp x20, #12
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v27.s}[0], [x17], #4
    cmp x20, #13
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v27.s}[1], [x17], #4
    cmp x20, #14
    b.eq L_fms_t_th16_ColTailXTailLoaded
    ld1 {v27.s}[2], [x17], #4

L_fms_t_th16_ColTailXTailLoaded:
    ldp q28, q29, [x10]
    fmls v0.4s, v28.4s, v24.4s
    fmls v1.4s, v29.4s, v25.4s
    ldp q28, q29, [x10, #32]
    fmls v0.4s, v28.4s, v26.4s
    fmls v1.4s, v29.4s, v27.4s

L_fms_t_th16_ColTailReduce:
    fadd v0.4s, v0.4s, v1.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp v0.4s, v0.4s, v0.4s
    ldr s24, [x19]
    fadd s0, s0, s24
    str s0, [x0]

    add x0, x0, #4
    add x19, x19, #4
    add x1, x1, #64
    subs x16, x16, #1
    b.ne L_fms_t_th16_ColTailLoop

L_fms_t_th16_Done:
    ldp x19, x20, [sp], #16
    ret

// ==========================================
// _d_fms_mv_t_th8
// y -= A^T * x. A is rows x cols, TH=8 (f64).
// x0=dst, x1=y, x2=A, x3=x, x4=rows, x5=cols
// ==========================================
    .p2align 2
_d_fms_mv_t_th8:
    stp x19, x20, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5

    // strip stride bytes = cols * TH * sizeof(f64) = cols * 64
    lsl x8, x4, #6

    and x20, x3, #7          // row tail
    sub x13, x3, x20         // rows rounded down to TH=8
    and x16, x4, #7          // output-column tail
    sub x14, x4, x16         // cols rounded down to multiple of 8

    // End pointer for full 8-column output blocks.
    lsl x15, x14, #3
    add x15, x0, x15
    cbz x14, L_fms_d_t8_ColTail

    .p2align 4
L_fms_d_t8_Rloop:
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

    cbz x13, L_fms_d_t8_RowTail

    .p2align 4
L_fms_d_t8_Cloop:
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]

    // Column 0
    ldp q28, q29, [x10, #0]
    ldp q30, q31, [x10, #32]
    fmls v0.2d, v28.2d, v24.2d
    fmls v0.2d, v29.2d, v25.2d
    fmls v0.2d, v30.2d, v26.2d
    fmls v0.2d, v31.2d, v27.2d

    // Column 1
    ldp q28, q29, [x10, #64]
    ldp q30, q31, [x10, #96]
    fmls v1.2d, v28.2d, v24.2d
    fmls v1.2d, v29.2d, v25.2d
    fmls v1.2d, v30.2d, v26.2d
    fmls v1.2d, v31.2d, v27.2d

    // Column 2
    ldp q28, q29, [x10, #128]
    ldp q30, q31, [x10, #160]
    fmls v2.2d, v28.2d, v24.2d
    fmls v2.2d, v29.2d, v25.2d
    fmls v2.2d, v30.2d, v26.2d
    fmls v2.2d, v31.2d, v27.2d

    // Column 3
    ldp q28, q29, [x10, #192]
    ldp q30, q31, [x10, #224]
    fmls v3.2d, v28.2d, v24.2d
    fmls v3.2d, v29.2d, v25.2d
    fmls v3.2d, v30.2d, v26.2d
    fmls v3.2d, v31.2d, v27.2d

    // Column 4
    ldp q28, q29, [x10, #256]
    ldp q30, q31, [x10, #288]
    fmls v4.2d, v28.2d, v24.2d
    fmls v4.2d, v29.2d, v25.2d
    fmls v4.2d, v30.2d, v26.2d
    fmls v4.2d, v31.2d, v27.2d

    // Column 5
    ldp q28, q29, [x10, #320]
    ldp q30, q31, [x10, #352]
    fmls v5.2d, v28.2d, v24.2d
    fmls v5.2d, v29.2d, v25.2d
    fmls v5.2d, v30.2d, v26.2d
    fmls v5.2d, v31.2d, v27.2d

    // Column 6
    ldp q28, q29, [x10, #384]
    ldp q30, q31, [x10, #416]
    fmls v6.2d, v28.2d, v24.2d
    fmls v6.2d, v29.2d, v25.2d
    fmls v6.2d, v30.2d, v26.2d
    fmls v6.2d, v31.2d, v27.2d

    // Column 7
    ldp q28, q29, [x10, #448]
    ldp q30, q31, [x10, #480]
    fmls v7.2d, v28.2d, v24.2d
    fmls v7.2d, v29.2d, v25.2d
    fmls v7.2d, v30.2d, v26.2d
    fmls v7.2d, v31.2d, v27.2d

    add x10, x10, x8
    add x11, x11, #64
    add x12, x12, #8
    cmp x12, x13
    b.lt L_fms_d_t8_Cloop

L_fms_d_t8_RowTail:
    cbz x20, L_fms_d_t8_Reduce

    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
    movi v27.16b, #0
    mov x17, x11
    ld1 {v24.d}[0], [x17], #8
    cmp x20, #1
    b.eq L_fms_d_t8_XTailLoaded
    ld1 {v24.d}[1], [x17], #8
    cmp x20, #2
    b.eq L_fms_d_t8_XTailLoaded
    ld1 {v25.d}[0], [x17], #8
    cmp x20, #3
    b.eq L_fms_d_t8_XTailLoaded
    ld1 {v25.d}[1], [x17], #8
    cmp x20, #4
    b.eq L_fms_d_t8_XTailLoaded
    ld1 {v26.d}[0], [x17], #8
    cmp x20, #5
    b.eq L_fms_d_t8_XTailLoaded
    ld1 {v26.d}[1], [x17], #8
    cmp x20, #6
    b.eq L_fms_d_t8_XTailLoaded
    ld1 {v27.d}[0], [x17], #8

L_fms_d_t8_XTailLoaded:
    ldp q28, q29, [x10, #0]
    ldp q30, q31, [x10, #32]
    fmls v0.2d, v28.2d, v24.2d
    fmls v0.2d, v29.2d, v25.2d
    fmls v0.2d, v30.2d, v26.2d
    fmls v0.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #64]
    ldp q30, q31, [x10, #96]
    fmls v1.2d, v28.2d, v24.2d
    fmls v1.2d, v29.2d, v25.2d
    fmls v1.2d, v30.2d, v26.2d
    fmls v1.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #128]
    ldp q30, q31, [x10, #160]
    fmls v2.2d, v28.2d, v24.2d
    fmls v2.2d, v29.2d, v25.2d
    fmls v2.2d, v30.2d, v26.2d
    fmls v2.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #192]
    ldp q30, q31, [x10, #224]
    fmls v3.2d, v28.2d, v24.2d
    fmls v3.2d, v29.2d, v25.2d
    fmls v3.2d, v30.2d, v26.2d
    fmls v3.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #256]
    ldp q30, q31, [x10, #288]
    fmls v4.2d, v28.2d, v24.2d
    fmls v4.2d, v29.2d, v25.2d
    fmls v4.2d, v30.2d, v26.2d
    fmls v4.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #320]
    ldp q30, q31, [x10, #352]
    fmls v5.2d, v28.2d, v24.2d
    fmls v5.2d, v29.2d, v25.2d
    fmls v5.2d, v30.2d, v26.2d
    fmls v5.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #384]
    ldp q30, q31, [x10, #416]
    fmls v6.2d, v28.2d, v24.2d
    fmls v6.2d, v29.2d, v25.2d
    fmls v6.2d, v30.2d, v26.2d
    fmls v6.2d, v31.2d, v27.2d

    ldp q28, q29, [x10, #448]
    ldp q30, q31, [x10, #480]
    fmls v7.2d, v28.2d, v24.2d
    fmls v7.2d, v29.2d, v25.2d
    fmls v7.2d, v30.2d, v26.2d
    fmls v7.2d, v31.2d, v27.2d

L_fms_d_t8_Reduce:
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
    cmp x0, x15
    b.lt L_fms_d_t8_Rloop

L_fms_d_t8_ColTail:
    cbz x16, L_fms_d_t8_Done

    .p2align 4
L_fms_d_t8_ColTailLoop:
    mov x10, x1
    mov x11, x2
    mov x12, xzr
    movi v0.16b, #0

    cbz x13, L_fms_d_t8_ColTailRowTail

    .p2align 4
L_fms_d_t8_ColTailCloop:
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]

    ldp q28, q29, [x10]
    ldp q30, q31, [x10, #32]
    fmls v0.2d, v28.2d, v24.2d
    fmls v0.2d, v29.2d, v25.2d
    fmls v0.2d, v30.2d, v26.2d
    fmls v0.2d, v31.2d, v27.2d

    add x10, x10, x8
    add x11, x11, #64
    add x12, x12, #8
    cmp x12, x13
    b.lt L_fms_d_t8_ColTailCloop

L_fms_d_t8_ColTailRowTail:
    cbz x20, L_fms_d_t8_ColTailReduce

    movi v24.16b, #0
    movi v25.16b, #0
    movi v26.16b, #0
    movi v27.16b, #0
    mov x17, x11
    ld1 {v24.d}[0], [x17], #8
    cmp x20, #1
    b.eq L_fms_d_t8_ColTailXTailLoaded
    ld1 {v24.d}[1], [x17], #8
    cmp x20, #2
    b.eq L_fms_d_t8_ColTailXTailLoaded
    ld1 {v25.d}[0], [x17], #8
    cmp x20, #3
    b.eq L_fms_d_t8_ColTailXTailLoaded
    ld1 {v25.d}[1], [x17], #8
    cmp x20, #4
    b.eq L_fms_d_t8_ColTailXTailLoaded
    ld1 {v26.d}[0], [x17], #8
    cmp x20, #5
    b.eq L_fms_d_t8_ColTailXTailLoaded
    ld1 {v26.d}[1], [x17], #8
    cmp x20, #6
    b.eq L_fms_d_t8_ColTailXTailLoaded
    ld1 {v27.d}[0], [x17], #8

L_fms_d_t8_ColTailXTailLoaded:
    ldp q28, q29, [x10]
    ldp q30, q31, [x10, #32]
    fmls v0.2d, v28.2d, v24.2d
    fmls v0.2d, v29.2d, v25.2d
    fmls v0.2d, v30.2d, v26.2d
    fmls v0.2d, v31.2d, v27.2d

L_fms_d_t8_ColTailReduce:
    faddp v0.2d, v0.2d, v0.2d
    ldr d24, [x19]
    fadd d0, d0, d24
    str d0, [x0]

    add x0, x0, #8
    add x19, x19, #8
    add x1, x1, #64
    subs x16, x16, #1
    b.ne L_fms_d_t8_ColTailLoop

L_fms_d_t8_Done:
    ldp x19, x20, [sp], #16
    ret

// ==========================================
// _d_fms_mv_n_th8_c4
// y -= A * x. A is rows x cols, TH=8 (f64).
// x0=dst, x1=y, x2=A, x3=x, x4=rows, x5=cols
// ==========================================
    .p2align 2
_d_fms_mv_n_th8_c4:
    stp x19, x20, [sp, #-16]!
    stp d8,  d9,  [sp, #-16]!
    stp d10, d11, [sp, #-16]!
    stp d12, d13, [sp, #-16]!
    stp d14, d15, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5

    cbz x3, L_fms_d_n8_c4_Done

    // strip stride bytes = cols * TH * sizeof(f64) = cols * 64
    lsl x8, x4, #6

    and x20, x3, #7          // row tail
    sub x13, x3, x20         // rows rounded down to TH=8
    and x14, x4, #3
    sub x14, x4, x14         // cols rounded down to multiple of 4

    // full-tile dst end pointer
    lsl x9, x13, #3
    add x9, x0, x9
    cbz x13, L_fms_d_n8_c4_TailRows

    .p2align 4
L_fms_d_n8_c4_Rloop:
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

    cbz x14, L_fms_d_n8_c4_ColTail

    .p2align 4
L_fms_d_n8_c4_Cloop:
    ldp q24, q25, [x11], #32

    // Column class 0
    ldp q28, q29, [x10, #0]
    ldp q30, q31, [x10, #32]
    fmls v0.2d, v28.2d, v24.d[0]
    fmls v1.2d, v29.2d, v24.d[0]
    fmls v2.2d, v30.2d, v24.d[0]
    fmls v3.2d, v31.2d, v24.d[0]

    // Column class 1
    ldp q28, q29, [x10, #64]
    ldp q30, q31, [x10, #96]
    fmls v4.2d, v28.2d, v24.d[1]
    fmls v5.2d, v29.2d, v24.d[1]
    fmls v6.2d, v30.2d, v24.d[1]
    fmls v7.2d, v31.2d, v24.d[1]

    // Column class 2
    ldp q28, q29, [x10, #128]
    ldp q30, q31, [x10, #160]
    fmls v8.2d, v28.2d, v25.d[0]
    fmls v9.2d, v29.2d, v25.d[0]
    fmls v10.2d, v30.2d, v25.d[0]
    fmls v11.2d, v31.2d, v25.d[0]

    // Column class 3 (accumulate into y-preloaded vectors)
    ldp q28, q29, [x10, #192]
    ldp q30, q31, [x10, #224]
    fmls v12.2d, v28.2d, v25.d[1]
    fmls v13.2d, v29.2d, v25.d[1]
    fmls v14.2d, v30.2d, v25.d[1]
    fmls v15.2d, v31.2d, v25.d[1]

    add x10, x10, #256
    add x12, x12, #4
    cmp x12, x14
    b.lt L_fms_d_n8_c4_Cloop

L_fms_d_n8_c4_ColTail:
    cmp x12, x4
    b.ge L_fms_d_n8_c4_Reduce

    .p2align 4
L_fms_d_n8_c4_ColTailLoop:
    ldr d24, [x11], #8
    ldp q28, q29, [x10]
    ldp q30, q31, [x10, #32]
    fmls v12.2d, v28.2d, v24.d[0]
    fmls v13.2d, v29.2d, v24.d[0]
    fmls v14.2d, v30.2d, v24.d[0]
    fmls v15.2d, v31.2d, v24.d[0]
    add x10, x10, #64
    add x12, x12, #1
    cmp x12, x4
    b.lt L_fms_d_n8_c4_ColTailLoop

L_fms_d_n8_c4_Reduce:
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
    b.lt L_fms_d_n8_c4_Rloop

L_fms_d_n8_c4_TailRows:
    cbz x20, L_fms_d_n8_c4_Done

    mov x10, x1
    mov x11, x2
    mov x12, xzr

    movi v12.16b, #0
    movi v13.16b, #0
    movi v14.16b, #0
    movi v15.16b, #0
    mov x15, x19
    ld1 {v12.d}[0], [x15], #8
    cmp x20, #1
    b.eq L_fms_d_n8_c4_TailYLoaded
    ld1 {v12.d}[1], [x15], #8
    cmp x20, #2
    b.eq L_fms_d_n8_c4_TailYLoaded
    ld1 {v13.d}[0], [x15], #8
    cmp x20, #3
    b.eq L_fms_d_n8_c4_TailYLoaded
    ld1 {v13.d}[1], [x15], #8
    cmp x20, #4
    b.eq L_fms_d_n8_c4_TailYLoaded
    ld1 {v14.d}[0], [x15], #8
    cmp x20, #5
    b.eq L_fms_d_n8_c4_TailYLoaded
    ld1 {v14.d}[1], [x15], #8
    cmp x20, #6
    b.eq L_fms_d_n8_c4_TailYLoaded
    ld1 {v15.d}[0], [x15], #8

L_fms_d_n8_c4_TailYLoaded:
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

    cbz x14, L_fms_d_n8_c4_TailColTail

    .p2align 4
L_fms_d_n8_c4_TailColLoop:
    ldp q24, q25, [x11], #32

    ldp q28, q29, [x10, #0]
    ldp q30, q31, [x10, #32]
    fmls v0.2d, v28.2d, v24.d[0]
    fmls v1.2d, v29.2d, v24.d[0]
    fmls v2.2d, v30.2d, v24.d[0]
    fmls v3.2d, v31.2d, v24.d[0]

    ldp q28, q29, [x10, #64]
    ldp q30, q31, [x10, #96]
    fmls v4.2d, v28.2d, v24.d[1]
    fmls v5.2d, v29.2d, v24.d[1]
    fmls v6.2d, v30.2d, v24.d[1]
    fmls v7.2d, v31.2d, v24.d[1]

    ldp q28, q29, [x10, #128]
    ldp q30, q31, [x10, #160]
    fmls v8.2d, v28.2d, v25.d[0]
    fmls v9.2d, v29.2d, v25.d[0]
    fmls v10.2d, v30.2d, v25.d[0]
    fmls v11.2d, v31.2d, v25.d[0]

    ldp q28, q29, [x10, #192]
    ldp q30, q31, [x10, #224]
    fmls v12.2d, v28.2d, v25.d[1]
    fmls v13.2d, v29.2d, v25.d[1]
    fmls v14.2d, v30.2d, v25.d[1]
    fmls v15.2d, v31.2d, v25.d[1]

    add x10, x10, #256
    add x12, x12, #4
    cmp x12, x14
    b.lt L_fms_d_n8_c4_TailColLoop

L_fms_d_n8_c4_TailColTail:
    cmp x12, x4
    b.ge L_fms_d_n8_c4_TailReduce

    .p2align 4
L_fms_d_n8_c4_TailColTailLoop:
    ldr d24, [x11], #8
    ldp q28, q29, [x10]
    ldp q30, q31, [x10, #32]
    fmls v12.2d, v28.2d, v24.d[0]
    fmls v13.2d, v29.2d, v24.d[0]
    fmls v14.2d, v30.2d, v24.d[0]
    fmls v15.2d, v31.2d, v24.d[0]
    add x10, x10, #64
    add x12, x12, #1
    cmp x12, x4
    b.lt L_fms_d_n8_c4_TailColTailLoop

L_fms_d_n8_c4_TailReduce:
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

    mov x15, x0
    st1 {v0.d}[0], [x15], #8
    cmp x20, #1
    b.eq L_fms_d_n8_c4_Done
    st1 {v0.d}[1], [x15], #8
    cmp x20, #2
    b.eq L_fms_d_n8_c4_Done
    st1 {v1.d}[0], [x15], #8
    cmp x20, #3
    b.eq L_fms_d_n8_c4_Done
    st1 {v1.d}[1], [x15], #8
    cmp x20, #4
    b.eq L_fms_d_n8_c4_Done
    st1 {v2.d}[0], [x15], #8
    cmp x20, #5
    b.eq L_fms_d_n8_c4_Done
    st1 {v2.d}[1], [x15], #8
    cmp x20, #6
    b.eq L_fms_d_n8_c4_Done
    st1 {v3.d}[0], [x15], #8

L_fms_d_n8_c4_Done:
    ldp d14, d15, [sp], #16
    ldp d12, d13, [sp], #16
    ldp d10, d11, [sp], #16
    ldp d8,  d9,  [sp], #16
    ldp x19, x20, [sp], #16
    ret
