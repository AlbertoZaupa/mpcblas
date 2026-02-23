.text
    .global trmm_right_lower_16x4_th16
    .type trmm_right_lower_16x4_th16, %function
    .p2align 2

// -----------------------------------------------------------------------------
// trmm_right_lower_16x4_th16(dst, A, L, n, k)
//
// Computes dst = A * L for TH=16 tiled matrices, where:
// - A is n x k (dense)
// - L is k x k lower-triangular
// - dst is n x k
// - n, k are multiples of 16
//
// Blocking follows the AVX2 kernel:
// - Outer block rows of 16 rows (bi loop)
// - Inner output blocks of 4 columns (j loop)
// - 16x4 microkernel, with explicit diagonal 4x4 triangular step
//   then dense tail over l > j.
//
// Register usage:
// - Accumulators: v0-v7, v16-v23
// - A row chunks: v24-v27
// - L coefficients: v28-v31
//
// We intentionally avoid v8-v15 so AAPCS64 callee-saved SIMD registers
// do not require save/restore overhead.
// -----------------------------------------------------------------------------

.macro TRMM_ZERO_ACCUM
    eor v0.16b, v0.16b, v0.16b
    mov v1.16b, v0.16b
    mov v2.16b, v0.16b
    mov v3.16b, v0.16b
    mov v4.16b, v0.16b
    mov v5.16b, v0.16b
    mov v6.16b, v0.16b
    mov v7.16b, v0.16b
    mov v16.16b, v0.16b
    mov v17.16b, v0.16b
    mov v18.16b, v0.16b
    mov v19.16b, v0.16b
    mov v20.16b, v0.16b
    mov v21.16b, v0.16b
    mov v22.16b, v0.16b
    mov v23.16b, v0.16b
.endm

.macro TRMM_ACCUM_ROW lane
    fmla v0.4s,  v24.4s, v28.s[\lane]
    fmla v1.4s,  v25.4s, v28.s[\lane]
    fmla v2.4s,  v26.4s, v28.s[\lane]
    fmla v3.4s,  v27.4s, v28.s[\lane]

    fmla v4.4s,  v24.4s, v29.s[\lane]
    fmla v5.4s,  v25.4s, v29.s[\lane]
    fmla v6.4s,  v26.4s, v29.s[\lane]
    fmla v7.4s,  v27.4s, v29.s[\lane]

    fmla v16.4s, v24.4s, v30.s[\lane]
    fmla v17.4s, v25.4s, v30.s[\lane]
    fmla v18.4s, v26.4s, v30.s[\lane]
    fmla v19.4s, v27.4s, v30.s[\lane]

    fmla v20.4s, v24.4s, v31.s[\lane]
    fmla v21.4s, v25.4s, v31.s[\lane]
    fmla v22.4s, v26.4s, v31.s[\lane]
    fmla v23.4s, v27.4s, v31.s[\lane]
.endm

.macro TRMM_DENSE_STEP
    // Load one dense 4x4 L block columns as lane vectors:
    // v28 = col0 rows[0..3], v29 = col1, v30 = col2, v31 = col3.
    ldr q28, [x14]
    ldr q29, [x14, #64]
    ldr q30, [x14, #128]
    ldr q31, [x14, #192]

    ldp q24, q25, [x13]
    ldp q26, q27, [x13, #32]
    TRMM_ACCUM_ROW 0

    ldp q24, q25, [x13, #64]
    ldp q26, q27, [x13, #96]
    TRMM_ACCUM_ROW 1

    ldp q24, q25, [x13, #128]
    ldp q26, q27, [x13, #160]
    TRMM_ACCUM_ROW 2

    ldp q24, q25, [x13, #192]
    ldp q26, q27, [x13, #224]
    TRMM_ACCUM_ROW 3

    // Advance A/L pointers to next l-block.
    add x13, x13, #256
    add x16, x16, #1
    cmp x16, #4
    b.ne 1f
    mov x16, xzr
    add x14, x14, x17
    b 2f
1:
    add x14, x14, #16
2:
.endm

trmm_right_lower_16x4_th16:
    cbz x3, L_trmm_done
    cbz x4, L_trmm_done

    // stride_bytes = k * 64, stride_minus48 = stride_bytes - 48
    lsl x5, x4, #6
    sub x17, x5, #48

    // k_bar = k / 4, n_bar = n / 16
    lsr x6, x4, #2
    lsr x7, x3, #4
    cbz x6, L_trmm_done
    cbz x7, L_trmm_done

    mov x8, xzr                  // bi = 0

    .p2align 4
L_trmm_bi_loop:
    cmp x8, x7
    b.ge L_trmm_done

    // A_row_base  = A   + bi * stride_bytes
    // dst_row_base= dst + bi * stride_bytes
    mul x15, x8, x5
    add x10, x1, x15
    add x11, x0, x15

    mov x9, xzr                  // j = 0 (4-column blocks)

    .p2align 4
L_trmm_j_loop:
    cmp x9, x6
    b.ge L_trmm_next_bi

    // dst_ptr = dst_row_base + j * 256
    // A_ptr   = A_row_base   + j * 256
    lsl x15, x9, #8
    add x12, x11, x15
    add x13, x10, x15

    TRMM_ZERO_ACCUM

    // L_diag_ptr for l=j:
    // L + (j>>2)*stride + j*256 + (j&3)*16
    lsr x15, x9, #2
    mul x14, x15, x5
    add x14, x2, x14
    lsl x15, x9, #8
    add x14, x14, x15
    and x15, x9, #3
    lsl x15, x15, #4
    add x14, x14, x15

    // -----------------------------------------------------------------
    // Diagonal 4x4 lower-triangular block.
    // Load the four block columns once and use lane indexing.
    // -----------------------------------------------------------------
    ldr q28, [x14]
    ldr q29, [x14, #64]
    ldr q30, [x14, #128]
    ldr q31, [x14, #192]

    // row 0: contributes only to output col 0
    ldp q24, q25, [x13]
    ldp q26, q27, [x13, #32]
    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]

    // row 1: contributes to cols 0..1
    ldp q24, q25, [x13, #64]
    ldp q26, q27, [x13, #96]
    fmla v0.4s, v24.4s, v28.s[1]
    fmla v1.4s, v25.4s, v28.s[1]
    fmla v2.4s, v26.4s, v28.s[1]
    fmla v3.4s, v27.4s, v28.s[1]
    fmla v4.4s, v24.4s, v29.s[1]
    fmla v5.4s, v25.4s, v29.s[1]
    fmla v6.4s, v26.4s, v29.s[1]
    fmla v7.4s, v27.4s, v29.s[1]

    // row 2: contributes to cols 0..2
    ldp q24, q25, [x13, #128]
    ldp q26, q27, [x13, #160]
    fmla v0.4s,  v24.4s, v28.s[2]
    fmla v1.4s,  v25.4s, v28.s[2]
    fmla v2.4s,  v26.4s, v28.s[2]
    fmla v3.4s,  v27.4s, v28.s[2]
    fmla v4.4s,  v24.4s, v29.s[2]
    fmla v5.4s,  v25.4s, v29.s[2]
    fmla v6.4s,  v26.4s, v29.s[2]
    fmla v7.4s,  v27.4s, v29.s[2]
    fmla v16.4s, v24.4s, v30.s[2]
    fmla v17.4s, v25.4s, v30.s[2]
    fmla v18.4s, v26.4s, v30.s[2]
    fmla v19.4s, v27.4s, v30.s[2]

    // row 3: contributes to cols 0..3
    ldp q24, q25, [x13, #192]
    ldp q26, q27, [x13, #224]
    fmla v0.4s,  v24.4s, v28.s[3]
    fmla v1.4s,  v25.4s, v28.s[3]
    fmla v2.4s,  v26.4s, v28.s[3]
    fmla v3.4s,  v27.4s, v28.s[3]
    fmla v4.4s,  v24.4s, v29.s[3]
    fmla v5.4s,  v25.4s, v29.s[3]
    fmla v6.4s,  v26.4s, v29.s[3]
    fmla v7.4s,  v27.4s, v29.s[3]
    fmla v16.4s, v24.4s, v30.s[3]
    fmla v17.4s, v25.4s, v30.s[3]
    fmla v18.4s, v26.4s, v30.s[3]
    fmla v19.4s, v27.4s, v30.s[3]
    fmla v20.4s, v24.4s, v31.s[3]
    fmla v21.4s, v25.4s, v31.s[3]
    fmla v22.4s, v26.4s, v31.s[3]
    fmla v23.4s, v27.4s, v31.s[3]

    // rem = k_bar - (j + 1)
    sub x15, x6, x9
    subs x15, x15, #1
    b.le L_trmm_store_block

    // Advance to l = j+1
    add x13, x13, #256

    // rowgrp = (j + 1) & 3; advance L pointer accordingly.
    add x16, x9, #1
    and x16, x16, #3
    cbnz x16, L_trmm_lptr_init_nowrap
    add x14, x14, x17
    b L_trmm_lptr_init_done
L_trmm_lptr_init_nowrap:
    add x14, x14, #16
L_trmm_lptr_init_done:

    // q = rem / 4
    lsr x4, x15, #2
    cbz x4, L_trmm_tail_loop

    .p2align 4
L_trmm_unroll4_loop:
    TRMM_DENSE_STEP
    TRMM_DENSE_STEP
    TRMM_DENSE_STEP
    TRMM_DENSE_STEP
    subs x4, x4, #1
    b.ne L_trmm_unroll4_loop

L_trmm_tail_loop:
    and x15, x15, #3
    cbz x15, L_trmm_store_block

L_trmm_tail_iter:
    TRMM_DENSE_STEP
    subs x15, x15, #1
    b.ne L_trmm_tail_iter

L_trmm_store_block:
    stp q0, q1, [x12]
    stp q2, q3, [x12, #32]
    stp q4, q5, [x12, #64]
    stp q6, q7, [x12, #96]
    stp q16, q17, [x12, #128]
    stp q18, q19, [x12, #160]
    stp q20, q21, [x12, #192]
    stp q22, q23, [x12, #224]

    add x9, x9, #1
    b L_trmm_j_loop

L_trmm_next_bi:
    add x8, x8, #1
    b L_trmm_bi_loop

L_trmm_done:
    ret

    .size trmm_right_lower_16x4_th16, .-trmm_right_lower_16x4_th16
    .section .note.GNU-stack,"",@progbits
