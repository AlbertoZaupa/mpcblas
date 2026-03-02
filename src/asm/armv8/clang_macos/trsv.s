.text
    .globl _s_trsv_lower_n_th16
    .globl _s_trsv_lower_t_th16
    .globl _s_trsv_lower_n_th8
    .globl _s_trsv_lower_t_th8
    .p2align 2

// -----------------------------------------------------------------------------
// Shared macros
// -----------------------------------------------------------------------------

// 4x4 lower solve for TH{8,16} non-transposed path.
// Data layout: columns are contiguous blocks (col stride = TH*4 bytes).
// xptr points to 4 consecutive rhs/solution entries.
.macro TRSV4N_SOLVE_COL_STRIDE cstride, xptr, aptr
    ldr q0, [\xptr]

    ldr q24, [\aptr, #0]
    ldr s16, [\aptr, #0]
    fmul v17.4s, v0.4s, v16.s[0]
    fmls v0.4s, v24.4s, v17.s[0]

    ldr q25, [\aptr, #(\cstride)]
    ldr s16, [\aptr, #(\cstride + 4)]
    fmul v18.4s, v0.4s, v16.s[0]
    fmls v0.4s, v25.4s, v18.s[1]

    ldr q26, [\aptr, #(2 * \cstride)]
    ldr s16, [\aptr, #(2 * \cstride + 8)]
    fmul v19.4s, v0.4s, v16.s[0]
    fmls v0.4s, v26.4s, v19.s[2]

    ldr s16, [\aptr, #(3 * \cstride + 12)]
    fmul v20.4s, v0.4s, v16.s[0]

    ins v0.s[0], v17.s[0]
    ins v0.s[1], v18.s[1]
    ins v0.s[2], v19.s[2]
    ins v0.s[3], v20.s[3]

    str q0, [\xptr]
.endm

// Update 4 rows (packed in one vector) from 4 solved columns.
// Layout is same as TRSV4N_SOLVE_COL_STRIDE.
.macro TRSV4N_UPDATE4_COL_STRIDE cstride, xptr, aptr, roff, c0
    ldr q2, [\xptr, #(\roff)]

    ldr s4, [\xptr, #((\c0 + 0) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 0) * (\cstride))]
    fmls v2.4s, v20.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 1) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 1) * (\cstride))]
    fmls v2.4s, v20.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 2) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 2) * (\cstride))]
    fmls v2.4s, v20.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 3) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 3) * (\cstride))]
    fmls v2.4s, v20.4s, v4.s[0]

    str q2, [\xptr, #(\roff)]
.endm

// 4x4 upper solve for TH{8,16} transposed path (row-major rows, fixed row stride).
.macro TRSV4T_SOLVE_ROW_STRIDE rstride, xptr, aptr
    // k = 3
    ldr s0, [\xptr, #12]
    ldr s1, [\aptr, #(3 * \rstride + 12)]
    fmul s0, s0, s1
    str s0, [\xptr, #12]

    // k = 2
    ldr s2, [\xptr, #8]
    ldr s1, [\aptr, #(2 * \rstride + 12)]
    fmsub s2, s1, s0, s2
    ldr s1, [\aptr, #(2 * \rstride + 8)]
    fmul s2, s2, s1
    str s2, [\xptr, #8]

    // k = 1
    ldr s3, [\xptr, #4]
    ldr s1, [\aptr, #(1 * \rstride + 8)]
    fmsub s3, s1, s2, s3
    ldr s1, [\aptr, #(1 * \rstride + 12)]
    fmsub s3, s1, s0, s3
    ldr s1, [\aptr, #(1 * \rstride + 4)]
    fmul s3, s3, s1
    str s3, [\xptr, #4]

    // k = 0
    ldr s4, [\xptr, #0]
    ldr s1, [\aptr, #(0 * \rstride + 4)]
    fmsub s4, s1, s3, s4
    ldr s1, [\aptr, #(0 * \rstride + 8)]
    fmsub s4, s1, s2, s4
    ldr s1, [\aptr, #(0 * \rstride + 12)]
    fmsub s4, s1, s0, s4
    ldr s1, [\aptr, #0]
    fmul s4, s4, s1
    str s4, [\xptr, #0]
.endm

// y4 -= A4x4 * x4, where A rows are row-major and separated by rstride bytes.
.macro TRSV4T_UPDATE4_ROW_STRIDE rstride, rowptr, xptr, yptr
    ldr q30, [\xptr]

    ldr q0, [\rowptr, #0]
    fmul v1.4s, v0.4s, v30.4s
    faddp v1.4s, v1.4s, v1.4s
    faddp v1.4s, v1.4s, v1.4s
    fmov s2, s1
    ldr s3, [\yptr, #0]
    fsub s3, s3, s2
    str s3, [\yptr, #0]

    ldr q0, [\rowptr, #(\rstride)]
    fmul v1.4s, v0.4s, v30.4s
    faddp v1.4s, v1.4s, v1.4s
    faddp v1.4s, v1.4s, v1.4s
    fmov s2, s1
    ldr s3, [\yptr, #4]
    fsub s3, s3, s2
    str s3, [\yptr, #4]

    ldr q0, [\rowptr, #(2 * \rstride)]
    fmul v1.4s, v0.4s, v30.4s
    faddp v1.4s, v1.4s, v1.4s
    faddp v1.4s, v1.4s, v1.4s
    fmov s2, s1
    ldr s3, [\yptr, #8]
    fsub s3, s3, s2
    str s3, [\yptr, #8]

    ldr q0, [\rowptr, #(3 * \rstride)]
    fmul v1.4s, v0.4s, v30.4s
    faddp v1.4s, v1.4s, v1.4s
    faddp v1.4s, v1.4s, v1.4s
    fmov s2, s1
    ldr s3, [\yptr, #12]
    fsub s3, s3, s2
    str s3, [\yptr, #12]
.endm

// -----------------------------------------------------------------------------
// _s_trsv_lower_n_th16(y, x, L, n)
// -----------------------------------------------------------------------------
_s_trsv_lower_n_th16:
    cbz x3, L_trsvn16_done

    lsr x4, x3, #4              // ntiles = n / 16
    cbz x4, L_trsvn16_done

    lsl x9, x3, #6              // row-strip stride bytes = n * 64
    mov x5, #0                  // b = 0

L_trsvn16_block_loop:
    cmp x5, x4
    b.ge L_trsvn16_done

    lsl x6, x5, #4              // start = b * 16
    add x7, x1, x6, lsl #2      // x_local
    add x8, x0, x6, lsl #2      // y_local

    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x8]

    cbz x6, L_trsvn16_skip_prev

    mul x10, x5, x9
    add x10, x2, x10            // block-row base (16 x n view)

    mov x11, #0                 // c = 0
    lsr x14, x6, #2             // 4-col groups
    cbz x14, L_trsvn16_prev_tail
    movi v20.16b, #0
    movi v21.16b, #0
    movi v22.16b, #0
    movi v23.16b, #0

L_trsvn16_prev_loop4:
    add x15, x1, x11, lsl #2
    ldr q24, [x15]              // x[c:c+3]

    lsl x12, x11, #6
    add x13, x10, x12

    ldp q16, q17, [x13, #0]
    ldp q18, q19, [x13, #32]
    fmls v0.4s, v16.4s, v24.s[0]
    fmls v1.4s, v17.4s, v24.s[0]
    fmls v2.4s, v18.4s, v24.s[0]
    fmls v3.4s, v19.4s, v24.s[0]

    ldp q16, q17, [x13, #64]
    ldp q18, q19, [x13, #96]
    fmls v20.4s, v16.4s, v24.s[1]
    fmls v21.4s, v17.4s, v24.s[1]
    fmls v22.4s, v18.4s, v24.s[1]
    fmls v23.4s, v19.4s, v24.s[1]

    ldp q16, q17, [x13, #128]
    ldp q18, q19, [x13, #160]
    fmls v0.4s, v16.4s, v24.s[2]
    fmls v1.4s, v17.4s, v24.s[2]
    fmls v2.4s, v18.4s, v24.s[2]
    fmls v3.4s, v19.4s, v24.s[2]

    ldp q16, q17, [x13, #192]
    ldp q18, q19, [x13, #224]
    fmls v20.4s, v16.4s, v24.s[3]
    fmls v21.4s, v17.4s, v24.s[3]
    fmls v22.4s, v18.4s, v24.s[3]
    fmls v23.4s, v19.4s, v24.s[3]

    add x11, x11, #4
    subs x14, x14, #1
    b.ne L_trsvn16_prev_loop4

    fadd v0.4s, v0.4s, v20.4s
    fadd v1.4s, v1.4s, v21.4s
    fadd v2.4s, v2.4s, v22.4s
    fadd v3.4s, v3.4s, v23.4s

L_trsvn16_prev_tail:
    cmp x11, x6
    b.ge L_trsvn16_skip_prev

L_trsvn16_prev_loop1:
    ldr s4, [x1, x11, lsl #2]
    lsl x12, x11, #6
    add x13, x10, x12
    ldp q16, q17, [x13, #0]
    ldp q18, q19, [x13, #32]
    fmls v0.4s, v16.4s, v4.s[0]
    fmls v1.4s, v17.4s, v4.s[0]
    fmls v2.4s, v18.4s, v4.s[0]
    fmls v3.4s, v19.4s, v4.s[0]
    add x11, x11, #1
    cmp x11, x6
    b.lt L_trsvn16_prev_loop1

L_trsvn16_skip_prev:
    st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x7]

    // Diagonal block pointer
    mul x10, x5, x9
    add x10, x2, x10
    lsl x12, x6, #6
    add x10, x10, x12

    // 4x4 block solve sequence (reference-style microkernel blocking).
    TRSV4N_SOLVE_COL_STRIDE 64, x7, x10

    // rows 4..15 -= A[:,0:4] * x[0:4]
    TRSV4N_UPDATE4_COL_STRIDE 64, x7, x10, 16, 0
    TRSV4N_UPDATE4_COL_STRIDE 64, x7, x10, 32, 0
    TRSV4N_UPDATE4_COL_STRIDE 64, x7, x10, 48, 0

    add x11, x10, #272          // sub-block (4,4)
    add x12, x7, #16
    TRSV4N_SOLVE_COL_STRIDE 64, x12, x11

    // rows 8..15 -= A[:,4:8] * x[4:8]
    TRSV4N_UPDATE4_COL_STRIDE 64, x7, x10, 32, 4
    TRSV4N_UPDATE4_COL_STRIDE 64, x7, x10, 48, 4

    add x11, x10, #544          // sub-block (8,8)
    add x12, x7, #32
    TRSV4N_SOLVE_COL_STRIDE 64, x12, x11

    // rows 12..15 -= A[:,8:12] * x[8:12]
    TRSV4N_UPDATE4_COL_STRIDE 64, x7, x10, 48, 8

    add x11, x10, #816          // sub-block (12,12)
    add x12, x7, #48
    TRSV4N_SOLVE_COL_STRIDE 64, x12, x11

    add x5, x5, #1
    b L_trsvn16_block_loop

L_trsvn16_done:
    ret

// -----------------------------------------------------------------------------
// _s_trsv_lower_t_th16(y, x, L, n)
// -----------------------------------------------------------------------------
_s_trsv_lower_t_th16:
    cbz x3, L_trsvt16_done

    lsr x4, x3, #4              // ntiles = n / 16
    cbz x4, L_trsvt16_done
    sub x4, x4, #1              // b = ntiles - 1

    lsl x9, x3, #6              // strip stride bytes = n * 64

L_trsvt16_block_loop:
    lsl x6, x4, #4              // start = b * 16

    mul x10, x4, x9
    add x10, x2, x10            // strip base (n x 16, row-major view)

    lsl x12, x6, #6
    add x13, x10, x12           // diagonal 16x16 base

    add x7, x1, x6, lsl #2      // x_local
    add x8, x0, x6, lsl #2      // y_local

    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x8]
    st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x7]

    // 4x4 block solve sequence from bottom to top (reference-style).
    add x11, x13, #816          // sub-block (12,12)
    add x12, x7, #48
    TRSV4T_SOLVE_ROW_STRIDE 64, x12, x11

    // block(8,8) update from solved block(12,12)
    add x14, x13, #560          // rows 8..11, cols 12..15
    add x12, x7, #48
    add x15, x7, #32
    TRSV4T_UPDATE4_ROW_STRIDE 64, x14, x12, x15

    add x11, x13, #544          // sub-block (8,8)
    add x12, x7, #32
    TRSV4T_SOLVE_ROW_STRIDE 64, x12, x11

    // block(4,4) update from solved blocks(8,8) and(12,12)
    add x14, x13, #288          // rows 4..7, cols 8..11
    add x12, x7, #32
    add x15, x7, #16
    TRSV4T_UPDATE4_ROW_STRIDE 64, x14, x12, x15

    add x14, x13, #304          // rows 4..7, cols 12..15
    add x12, x7, #48
    add x15, x7, #16
    TRSV4T_UPDATE4_ROW_STRIDE 64, x14, x12, x15

    add x11, x13, #272          // sub-block (4,4)
    add x12, x7, #16
    TRSV4T_SOLVE_ROW_STRIDE 64, x12, x11

    // block(0,0) update from solved blocks(4,4),(8,8),(12,12)
    add x14, x13, #16           // rows 0..3, cols 4..7
    add x12, x7, #16
    mov x15, x7
    TRSV4T_UPDATE4_ROW_STRIDE 64, x14, x12, x15

    add x14, x13, #32           // rows 0..3, cols 8..11
    add x12, x7, #32
    mov x15, x7
    TRSV4T_UPDATE4_ROW_STRIDE 64, x14, x12, x15

    add x14, x13, #48           // rows 0..3, cols 12..15
    add x12, x7, #48
    mov x15, x7
    TRSV4T_UPDATE4_ROW_STRIDE 64, x14, x12, x15

    TRSV4T_SOLVE_ROW_STRIDE 64, x7, x13

    cbz x6, L_trsvt16_next_block

    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x7]

    mov x11, x6
    mov x14, x10                // row pointer in strip
    mov x15, x0                 // y top pointer

L_trsvt16_update_top_loop:
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x14]

    fmul v4.4s, v0.4s, v16.4s
    fmla v4.4s, v1.4s, v17.4s
    fmla v4.4s, v2.4s, v18.4s
    fmla v4.4s, v3.4s, v19.4s
    faddp v4.4s, v4.4s, v4.4s
    faddp v4.4s, v4.4s, v4.4s
    fmov s20, s4

    ldr s21, [x15]
    fsub s21, s21, s20
    str s21, [x15]

    add x14, x14, #64
    add x15, x15, #4
    subs x11, x11, #1
    b.ne L_trsvt16_update_top_loop

L_trsvt16_next_block:
    subs x4, x4, #1
    b.ge L_trsvt16_block_loop

L_trsvt16_done:
    ret

// -----------------------------------------------------------------------------
// _s_trsv_lower_n_th8(y, x, L, n)
// -----------------------------------------------------------------------------
_s_trsv_lower_n_th8:
    cbz x3, L_trsvn8_done

    lsr x4, x3, #3              // ntiles = n / 8
    cbz x4, L_trsvn8_done

    lsl x9, x3, #5              // row-strip stride bytes = n * 32
    mov x5, #0                  // b = 0

L_trsvn8_block_loop:
    cmp x5, x4
    b.ge L_trsvn8_done

    lsl x6, x5, #3              // start = b * 8
    add x7, x1, x6, lsl #2      // x_local
    add x8, x0, x6, lsl #2      // y_local

    ld1 {v0.4s, v1.4s}, [x8]

    cbz x6, L_trsvn8_skip_prev

    mul x10, x5, x9
    add x10, x2, x10            // block-row base (8 x n view)

    mov x11, #0
    lsr x14, x6, #2             // 4-col groups
    cbz x14, L_trsvn8_prev_tail
    movi v20.16b, #0
    movi v21.16b, #0

L_trsvn8_prev_loop4:
    add x15, x1, x11, lsl #2
    ldr q24, [x15]              // x[c:c+3]

    lsl x12, x11, #5
    add x13, x10, x12

    ldp q16, q17, [x13, #0]
    fmls v0.4s, v16.4s, v24.s[0]
    fmls v1.4s, v17.4s, v24.s[0]

    ldp q16, q17, [x13, #32]
    fmls v20.4s, v16.4s, v24.s[1]
    fmls v21.4s, v17.4s, v24.s[1]

    ldp q16, q17, [x13, #64]
    fmls v0.4s, v16.4s, v24.s[2]
    fmls v1.4s, v17.4s, v24.s[2]

    ldp q16, q17, [x13, #96]
    fmls v20.4s, v16.4s, v24.s[3]
    fmls v21.4s, v17.4s, v24.s[3]

    add x11, x11, #4
    subs x14, x14, #1
    b.ne L_trsvn8_prev_loop4

    fadd v0.4s, v0.4s, v20.4s
    fadd v1.4s, v1.4s, v21.4s

L_trsvn8_prev_tail:
    cmp x11, x6
    b.ge L_trsvn8_skip_prev

L_trsvn8_prev_loop1:
    ldr s4, [x1, x11, lsl #2]
    lsl x12, x11, #5
    add x13, x10, x12
    ldp q16, q17, [x13, #0]
    fmls v0.4s, v16.4s, v4.s[0]
    fmls v1.4s, v17.4s, v4.s[0]
    add x11, x11, #1
    cmp x11, x6
    b.lt L_trsvn8_prev_loop1

L_trsvn8_skip_prev:
    st1 {v0.4s, v1.4s}, [x7]

    mul x10, x5, x9
    add x10, x2, x10
    lsl x12, x6, #5
    add x10, x10, x12           // diagonal 8x8 block base

    TRSV4N_SOLVE_COL_STRIDE 32, x7, x10

    // rows 4..7 -= A[:,0:4] * x[0:4]
    TRSV4N_UPDATE4_COL_STRIDE 32, x7, x10, 16, 0

    add x11, x10, #144          // sub-block (4,4)
    add x12, x7, #16
    TRSV4N_SOLVE_COL_STRIDE 32, x12, x11

    add x5, x5, #1
    b L_trsvn8_block_loop

L_trsvn8_done:
    ret

// -----------------------------------------------------------------------------
// _s_trsv_lower_t_th8(y, x, L, n)
// -----------------------------------------------------------------------------
_s_trsv_lower_t_th8:
    cbz x3, L_trsvt8_done

    lsr x4, x3, #3              // ntiles = n / 8
    cbz x4, L_trsvt8_done
    sub x4, x4, #1              // b = ntiles - 1

    lsl x9, x3, #5              // strip stride bytes = n * 32

L_trsvt8_block_loop:
    lsl x6, x4, #3              // start = b * 8

    mul x10, x4, x9
    add x10, x2, x10            // strip base (n x 8, row-major view)

    lsl x12, x6, #5
    add x13, x10, x12           // diagonal 8x8 block base

    add x7, x1, x6, lsl #2      // x_local
    add x8, x0, x6, lsl #2      // y_local

    ld1 {v0.4s, v1.4s}, [x8]
    st1 {v0.4s, v1.4s}, [x7]

    // Solve block(4,4), update block(0,0), solve block(0,0).
    add x11, x13, #144          // sub-block (4,4)
    add x12, x7, #16
    TRSV4T_SOLVE_ROW_STRIDE 32, x12, x11

    add x14, x13, #16           // rows 0..3, cols 4..7
    add x12, x7, #16
    mov x15, x7
    TRSV4T_UPDATE4_ROW_STRIDE 32, x14, x12, x15

    TRSV4T_SOLVE_ROW_STRIDE 32, x7, x13

    cbz x6, L_trsvt8_next_block

    ld1 {v16.4s, v17.4s}, [x7]
    mov x11, x6
    mov x14, x10                // row pointer
    mov x15, x0                 // y top pointer

L_trsvt8_update_top_loop:
    ld1 {v0.4s, v1.4s}, [x14]
    fmul v2.4s, v0.4s, v16.4s
    fmul v3.4s, v1.4s, v17.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v3.4s, v3.4s, v3.4s
    faddp v3.4s, v3.4s, v3.4s
    fmov s4, s2
    fmov s5, s3
    fadd s4, s4, s5

    ldr s6, [x15]
    fsub s6, s6, s4
    str s6, [x15]

    add x14, x14, #32
    add x15, x15, #4
    subs x11, x11, #1
    b.ne L_trsvt8_update_top_loop

L_trsvt8_next_block:
    subs x4, x4, #1
    b.ge L_trsvt8_block_loop

L_trsvt8_done:
    ret
