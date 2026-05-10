.text
    .globl _s_trmm_rl_16x4_th16
    .globl _d_trmm_rl_8x4_th8
    .p2align 2

// -----------------------------------------------------------------------------
// _s_trmm_rl_16x4_th16(dst, A, L, n, k)
//
// Computes dst = A * L for TH=16 tiled matrices, where:
// - A is n x k (dense)
// - L is k x k lower-triangular
// - dst is n x k
// - n, k are arbitrary positive dimensions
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
// We intentionally avoid v8-v15 so the macOS arm64 callee-saved SIMD
// register rule does not require save/restore of vector state.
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

.macro TRMM_DENSE_K_TAIL
    // Dense contribution from the final partial k block.  The output column
    // block is full-width, so all four L columns are valid; only x3 rows are.
    ldr q28, [x14]
    ldr q29, [x14, #64]
    ldr q30, [x14, #128]
    ldr q31, [x14, #192]

    ldp q24, q25, [x13]
    ldp q26, q27, [x13, #32]
    TRMM_ACCUM_ROW 0

    cmp x3, #1
    b.eq 1f
    ldp q24, q25, [x13, #64]
    ldp q26, q27, [x13, #96]
    TRMM_ACCUM_ROW 1

    cmp x3, #2
    b.eq 1f
    ldp q24, q25, [x13, #128]
    ldp q26, q27, [x13, #160]
    TRMM_ACCUM_ROW 2
1:
.endm

.macro TRMM_FINAL_K_TAIL_BLOCK
    // Final output block with x3 valid columns.  This is also the diagonal
    // block, so row r contributes only to columns 0..r.
    ldr q28, [x14]
    ldp q24, q25, [x13]
    ldp q26, q27, [x13, #32]
    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]

    cmp x3, #1
    b.eq 1f
    ldr q29, [x14, #64]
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

    cmp x3, #2
    b.eq 1f
    ldr q30, [x14, #128]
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
1:
    stp q0, q1, [x12]
    stp q2, q3, [x12, #32]
    cmp x3, #1
    b.eq 2f
    stp q4, q5, [x12, #64]
    stp q6, q7, [x12, #96]
    cmp x3, #2
    b.eq 2f
    stp q16, q17, [x12, #128]
    stp q18, q19, [x12, #160]
2:
.endm

_s_trmm_rl_16x4_th16:
    cbz x3, L_trmm_done
    cbz x4, L_trmm_done

    // stride_bytes = k * 64, stride_minus48 = stride_bytes - 48
    lsl x5, x4, #6
    sub x17, x5, #48

    // k_bar = floor(k / 4), k_tail = k % 4, n_bar = ceil(n / 16)
    lsr x6, x4, #2
    add x7, x3, #15
    lsr x7, x7, #4
    and x3, x4, #3
    orr x15, x6, x3
    cbz x15, L_trmm_done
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
    b.ge L_trmm_after_full_j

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
    b.le L_trmm_after_dense_full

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
    cbz x15, L_trmm_after_dense_full

L_trmm_tail_iter:
    TRMM_DENSE_STEP
    subs x15, x15, #1
    b.ne L_trmm_tail_iter

L_trmm_after_dense_full:
    cbz x3, L_trmm_store_block

    // Add dense contribution from l = 4*k_bar .. k-1.
    lsl x15, x6, #8
    add x13, x10, x15

    lsr x15, x6, #2
    mul x14, x15, x5
    add x14, x2, x14
    lsl x15, x9, #8
    add x14, x14, x15
    and x15, x6, #3
    lsl x15, x15, #4
    add x14, x14, x15

    TRMM_DENSE_K_TAIL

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

L_trmm_after_full_j:
    cbz x3, L_trmm_next_bi

    // Final partial output block starts at column 4*k_bar.
    lsl x15, x6, #8
    add x12, x11, x15
    add x13, x10, x15

    TRMM_ZERO_ACCUM

    lsr x15, x6, #2
    mul x14, x15, x5
    add x14, x2, x14
    lsl x15, x6, #8
    add x14, x14, x15
    and x15, x6, #3
    lsl x15, x15, #4
    add x14, x14, x15

    TRMM_FINAL_K_TAIL_BLOCK

L_trmm_next_bi:
    add x8, x8, #1
    b L_trmm_bi_loop

L_trmm_done:
    ret


// -----------------------------------------------------------------------------
// _d_trmm_rl_8x4_th8(dst, A, L, n, k)
//
// Computes dst = A * L for TH=8 tiled fp64 matrices, where:
// - A is n x k (dense)
// - L is k x k lower-triangular
// - dst is n x k
// - n, k are arbitrary positive dimensions
//
// Blocking:
// - Outer block rows of 8 rows (bi loop)
// - Inner output blocks of 4 columns (j loop)
// - 8x4 microkernel, with explicit diagonal 4x4 triangular step
//   then dense tail over l > j.
//
// Register usage:
// - Accumulators: v0-v7, v16-v23
// - A row chunks: v24-v27
// - L scalars:    v28-v31 (lane 0 used)
//
// We intentionally avoid v8-v15 so the macOS arm64 callee-saved SIMD
// register rule does not require save/restore of vector state.
// -----------------------------------------------------------------------------

.macro DTRMM_ZERO_ACCUM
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

.macro DTRMM_DENSE_STEP
    // row 0
    ldp q24, q25, [x13]
    ldp q26, q27, [x13, #32]
    ldr d28, [x14]
    ldr d29, [x14, #64]
    ldr d30, [x14, #128]
    ldr d31, [x14, #192]

    fmla v0.2d,  v24.2d, v28.d[0]
    fmla v1.2d,  v25.2d, v28.d[0]
    fmla v2.2d,  v26.2d, v28.d[0]
    fmla v3.2d,  v27.2d, v28.d[0]
    fmla v4.2d,  v24.2d, v29.d[0]
    fmla v5.2d,  v25.2d, v29.d[0]
    fmla v6.2d,  v26.2d, v29.d[0]
    fmla v7.2d,  v27.2d, v29.d[0]
    fmla v16.2d, v24.2d, v30.d[0]
    fmla v17.2d, v25.2d, v30.d[0]
    fmla v18.2d, v26.2d, v30.d[0]
    fmla v19.2d, v27.2d, v30.d[0]
    fmla v20.2d, v24.2d, v31.d[0]
    fmla v21.2d, v25.2d, v31.d[0]
    fmla v22.2d, v26.2d, v31.d[0]
    fmla v23.2d, v27.2d, v31.d[0]

    // row 1
    ldp q24, q25, [x13, #64]
    ldp q26, q27, [x13, #96]
    ldr d28, [x14, #8]
    ldr d29, [x14, #72]
    ldr d30, [x14, #136]
    ldr d31, [x14, #200]

    fmla v0.2d,  v24.2d, v28.d[0]
    fmla v1.2d,  v25.2d, v28.d[0]
    fmla v2.2d,  v26.2d, v28.d[0]
    fmla v3.2d,  v27.2d, v28.d[0]
    fmla v4.2d,  v24.2d, v29.d[0]
    fmla v5.2d,  v25.2d, v29.d[0]
    fmla v6.2d,  v26.2d, v29.d[0]
    fmla v7.2d,  v27.2d, v29.d[0]
    fmla v16.2d, v24.2d, v30.d[0]
    fmla v17.2d, v25.2d, v30.d[0]
    fmla v18.2d, v26.2d, v30.d[0]
    fmla v19.2d, v27.2d, v30.d[0]
    fmla v20.2d, v24.2d, v31.d[0]
    fmla v21.2d, v25.2d, v31.d[0]
    fmla v22.2d, v26.2d, v31.d[0]
    fmla v23.2d, v27.2d, v31.d[0]

    // row 2
    ldp q24, q25, [x13, #128]
    ldp q26, q27, [x13, #160]
    ldr d28, [x14, #16]
    ldr d29, [x14, #80]
    ldr d30, [x14, #144]
    ldr d31, [x14, #208]

    fmla v0.2d,  v24.2d, v28.d[0]
    fmla v1.2d,  v25.2d, v28.d[0]
    fmla v2.2d,  v26.2d, v28.d[0]
    fmla v3.2d,  v27.2d, v28.d[0]
    fmla v4.2d,  v24.2d, v29.d[0]
    fmla v5.2d,  v25.2d, v29.d[0]
    fmla v6.2d,  v26.2d, v29.d[0]
    fmla v7.2d,  v27.2d, v29.d[0]
    fmla v16.2d, v24.2d, v30.d[0]
    fmla v17.2d, v25.2d, v30.d[0]
    fmla v18.2d, v26.2d, v30.d[0]
    fmla v19.2d, v27.2d, v30.d[0]
    fmla v20.2d, v24.2d, v31.d[0]
    fmla v21.2d, v25.2d, v31.d[0]
    fmla v22.2d, v26.2d, v31.d[0]
    fmla v23.2d, v27.2d, v31.d[0]

    // row 3
    ldp q24, q25, [x13, #192]
    ldp q26, q27, [x13, #224]
    ldr d28, [x14, #24]
    ldr d29, [x14, #88]
    ldr d30, [x14, #152]
    ldr d31, [x14, #216]

    fmla v0.2d,  v24.2d, v28.d[0]
    fmla v1.2d,  v25.2d, v28.d[0]
    fmla v2.2d,  v26.2d, v28.d[0]
    fmla v3.2d,  v27.2d, v28.d[0]
    fmla v4.2d,  v24.2d, v29.d[0]
    fmla v5.2d,  v25.2d, v29.d[0]
    fmla v6.2d,  v26.2d, v29.d[0]
    fmla v7.2d,  v27.2d, v29.d[0]
    fmla v16.2d, v24.2d, v30.d[0]
    fmla v17.2d, v25.2d, v30.d[0]
    fmla v18.2d, v26.2d, v30.d[0]
    fmla v19.2d, v27.2d, v30.d[0]
    fmla v20.2d, v24.2d, v31.d[0]
    fmla v21.2d, v25.2d, v31.d[0]
    fmla v22.2d, v26.2d, v31.d[0]
    fmla v23.2d, v27.2d, v31.d[0]

    // Advance A/L pointers to next l-block.
    add x13, x13, #256
    add x16, x16, #1
    cmp x16, #2
    b.ne 1f
    mov x16, xzr
    add x14, x14, x17
    b 2f
1:
    add x14, x14, #32
2:
.endm

.macro DTRMM_DENSE_K_TAIL
    // Dense contribution from the final partial k block.  The output column
    // block is full-width, so all four L columns are valid; only x3 rows are.
    ldp q24, q25, [x13]
    ldp q26, q27, [x13, #32]
    ldr d28, [x14]
    ldr d29, [x14, #64]
    ldr d30, [x14, #128]
    ldr d31, [x14, #192]

    fmla v0.2d,  v24.2d, v28.d[0]
    fmla v1.2d,  v25.2d, v28.d[0]
    fmla v2.2d,  v26.2d, v28.d[0]
    fmla v3.2d,  v27.2d, v28.d[0]
    fmla v4.2d,  v24.2d, v29.d[0]
    fmla v5.2d,  v25.2d, v29.d[0]
    fmla v6.2d,  v26.2d, v29.d[0]
    fmla v7.2d,  v27.2d, v29.d[0]
    fmla v16.2d, v24.2d, v30.d[0]
    fmla v17.2d, v25.2d, v30.d[0]
    fmla v18.2d, v26.2d, v30.d[0]
    fmla v19.2d, v27.2d, v30.d[0]
    fmla v20.2d, v24.2d, v31.d[0]
    fmla v21.2d, v25.2d, v31.d[0]
    fmla v22.2d, v26.2d, v31.d[0]
    fmla v23.2d, v27.2d, v31.d[0]

    cmp x3, #1
    b.eq 1f
    ldp q24, q25, [x13, #64]
    ldp q26, q27, [x13, #96]
    ldr d28, [x14, #8]
    ldr d29, [x14, #72]
    ldr d30, [x14, #136]
    ldr d31, [x14, #200]

    fmla v0.2d,  v24.2d, v28.d[0]
    fmla v1.2d,  v25.2d, v28.d[0]
    fmla v2.2d,  v26.2d, v28.d[0]
    fmla v3.2d,  v27.2d, v28.d[0]
    fmla v4.2d,  v24.2d, v29.d[0]
    fmla v5.2d,  v25.2d, v29.d[0]
    fmla v6.2d,  v26.2d, v29.d[0]
    fmla v7.2d,  v27.2d, v29.d[0]
    fmla v16.2d, v24.2d, v30.d[0]
    fmla v17.2d, v25.2d, v30.d[0]
    fmla v18.2d, v26.2d, v30.d[0]
    fmla v19.2d, v27.2d, v30.d[0]
    fmla v20.2d, v24.2d, v31.d[0]
    fmla v21.2d, v25.2d, v31.d[0]
    fmla v22.2d, v26.2d, v31.d[0]
    fmla v23.2d, v27.2d, v31.d[0]

    cmp x3, #2
    b.eq 1f
    ldp q24, q25, [x13, #128]
    ldp q26, q27, [x13, #160]
    ldr d28, [x14, #16]
    ldr d29, [x14, #80]
    ldr d30, [x14, #144]
    ldr d31, [x14, #208]

    fmla v0.2d,  v24.2d, v28.d[0]
    fmla v1.2d,  v25.2d, v28.d[0]
    fmla v2.2d,  v26.2d, v28.d[0]
    fmla v3.2d,  v27.2d, v28.d[0]
    fmla v4.2d,  v24.2d, v29.d[0]
    fmla v5.2d,  v25.2d, v29.d[0]
    fmla v6.2d,  v26.2d, v29.d[0]
    fmla v7.2d,  v27.2d, v29.d[0]
    fmla v16.2d, v24.2d, v30.d[0]
    fmla v17.2d, v25.2d, v30.d[0]
    fmla v18.2d, v26.2d, v30.d[0]
    fmla v19.2d, v27.2d, v30.d[0]
    fmla v20.2d, v24.2d, v31.d[0]
    fmla v21.2d, v25.2d, v31.d[0]
    fmla v22.2d, v26.2d, v31.d[0]
    fmla v23.2d, v27.2d, v31.d[0]
1:
.endm

.macro DTRMM_FINAL_K_TAIL_BLOCK
    // Final output block with x3 valid columns.  This is also the diagonal
    // block, so row r contributes only to columns 0..r.
    ldp q24, q25, [x13]
    ldp q26, q27, [x13, #32]
    ldr d28, [x14]
    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]
    fmla v2.2d, v26.2d, v28.d[0]
    fmla v3.2d, v27.2d, v28.d[0]

    cmp x3, #1
    b.eq 1f
    ldp q24, q25, [x13, #64]
    ldp q26, q27, [x13, #96]
    ldr d28, [x14, #8]
    ldr d29, [x14, #72]
    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]
    fmla v2.2d, v26.2d, v28.d[0]
    fmla v3.2d, v27.2d, v28.d[0]
    fmla v4.2d, v24.2d, v29.d[0]
    fmla v5.2d, v25.2d, v29.d[0]
    fmla v6.2d, v26.2d, v29.d[0]
    fmla v7.2d, v27.2d, v29.d[0]

    cmp x3, #2
    b.eq 1f
    ldp q24, q25, [x13, #128]
    ldp q26, q27, [x13, #160]
    ldr d28, [x14, #16]
    ldr d29, [x14, #80]
    ldr d30, [x14, #144]
    fmla v0.2d,  v24.2d, v28.d[0]
    fmla v1.2d,  v25.2d, v28.d[0]
    fmla v2.2d,  v26.2d, v28.d[0]
    fmla v3.2d,  v27.2d, v28.d[0]
    fmla v4.2d,  v24.2d, v29.d[0]
    fmla v5.2d,  v25.2d, v29.d[0]
    fmla v6.2d,  v26.2d, v29.d[0]
    fmla v7.2d,  v27.2d, v29.d[0]
    fmla v16.2d, v24.2d, v30.d[0]
    fmla v17.2d, v25.2d, v30.d[0]
    fmla v18.2d, v26.2d, v30.d[0]
    fmla v19.2d, v27.2d, v30.d[0]
1:
    stp q0, q1, [x12]
    stp q2, q3, [x12, #32]
    cmp x3, #1
    b.eq 2f
    stp q4, q5, [x12, #64]
    stp q6, q7, [x12, #96]
    cmp x3, #2
    b.eq 2f
    stp q16, q17, [x12, #128]
    stp q18, q19, [x12, #160]
2:
.endm

    .p2align 2
_d_trmm_rl_8x4_th8:
    cbz x3, L_dtrmm_done
    cbz x4, L_dtrmm_done

    // stride_bytes = k * 64, stride_minus32 = stride_bytes - 32
    lsl x5, x4, #6
    sub x17, x5, #32

    // k_bar = floor(k / 4), k_tail = k % 4, n_bar = ceil(n / 8)
    lsr x6, x4, #2
    add x7, x3, #7
    lsr x7, x7, #3
    and x3, x4, #3
    orr x15, x6, x3
    cbz x15, L_dtrmm_done
    cbz x7, L_dtrmm_done

    mov x8, xzr                  // bi = 0

    .p2align 4
L_dtrmm_bi_loop:
    cmp x8, x7
    b.ge L_dtrmm_done

    // A_row_base  = A   + bi * stride_bytes
    // dst_row_base= dst + bi * stride_bytes
    mul x15, x8, x5
    add x10, x1, x15
    add x11, x0, x15

    mov x9, xzr                  // j = 0 (4-column blocks)

    .p2align 4
L_dtrmm_j_loop:
    cmp x9, x6
    b.ge L_dtrmm_after_full_j

    // dst_ptr = dst_row_base + j * 256
    // A_ptr   = A_row_base   + j * 256
    lsl x15, x9, #8
    add x12, x11, x15
    add x13, x10, x15

    DTRMM_ZERO_ACCUM

    // L_diag_ptr for l=j:
    // L + (j>>1)*stride + j*256 + (j&1)*32
    lsr x15, x9, #1
    mul x14, x15, x5
    add x14, x2, x14
    lsl x15, x9, #8
    add x14, x14, x15
    and x15, x9, #1
    lsl x15, x15, #5
    add x14, x14, x15

    // -----------------------------------------------------------------
    // Diagonal 4x4 lower-triangular block.
    // -----------------------------------------------------------------
    // row 0: contributes only to output col 0
    ldp q24, q25, [x13]
    ldp q26, q27, [x13, #32]
    ldr d28, [x14]
    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]
    fmla v2.2d, v26.2d, v28.d[0]
    fmla v3.2d, v27.2d, v28.d[0]

    // row 1: contributes to cols 0..1
    ldp q24, q25, [x13, #64]
    ldp q26, q27, [x13, #96]
    ldr d28, [x14, #8]
    ldr d29, [x14, #72]
    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]
    fmla v2.2d, v26.2d, v28.d[0]
    fmla v3.2d, v27.2d, v28.d[0]
    fmla v4.2d, v24.2d, v29.d[0]
    fmla v5.2d, v25.2d, v29.d[0]
    fmla v6.2d, v26.2d, v29.d[0]
    fmla v7.2d, v27.2d, v29.d[0]

    // row 2: contributes to cols 0..2
    ldp q24, q25, [x13, #128]
    ldp q26, q27, [x13, #160]
    ldr d28, [x14, #16]
    ldr d29, [x14, #80]
    ldr d30, [x14, #144]
    fmla v0.2d,  v24.2d, v28.d[0]
    fmla v1.2d,  v25.2d, v28.d[0]
    fmla v2.2d,  v26.2d, v28.d[0]
    fmla v3.2d,  v27.2d, v28.d[0]
    fmla v4.2d,  v24.2d, v29.d[0]
    fmla v5.2d,  v25.2d, v29.d[0]
    fmla v6.2d,  v26.2d, v29.d[0]
    fmla v7.2d,  v27.2d, v29.d[0]
    fmla v16.2d, v24.2d, v30.d[0]
    fmla v17.2d, v25.2d, v30.d[0]
    fmla v18.2d, v26.2d, v30.d[0]
    fmla v19.2d, v27.2d, v30.d[0]

    // row 3: contributes to cols 0..3
    ldp q24, q25, [x13, #192]
    ldp q26, q27, [x13, #224]
    ldr d28, [x14, #24]
    ldr d29, [x14, #88]
    ldr d30, [x14, #152]
    ldr d31, [x14, #216]
    fmla v0.2d,  v24.2d, v28.d[0]
    fmla v1.2d,  v25.2d, v28.d[0]
    fmla v2.2d,  v26.2d, v28.d[0]
    fmla v3.2d,  v27.2d, v28.d[0]
    fmla v4.2d,  v24.2d, v29.d[0]
    fmla v5.2d,  v25.2d, v29.d[0]
    fmla v6.2d,  v26.2d, v29.d[0]
    fmla v7.2d,  v27.2d, v29.d[0]
    fmla v16.2d, v24.2d, v30.d[0]
    fmla v17.2d, v25.2d, v30.d[0]
    fmla v18.2d, v26.2d, v30.d[0]
    fmla v19.2d, v27.2d, v30.d[0]
    fmla v20.2d, v24.2d, v31.d[0]
    fmla v21.2d, v25.2d, v31.d[0]
    fmla v22.2d, v26.2d, v31.d[0]
    fmla v23.2d, v27.2d, v31.d[0]

    // rem = k_bar - (j + 1)
    sub x15, x6, x9
    subs x15, x15, #1
    b.le L_dtrmm_after_dense_full

    // Advance to l = j+1
    add x13, x13, #256

    // rowgrp = (j + 1) & 1; advance L pointer accordingly.
    add x16, x9, #1
    and x16, x16, #1
    cbnz x16, L_dtrmm_lptr_init_nowrap
    add x14, x14, x17
    b L_dtrmm_lptr_init_done
L_dtrmm_lptr_init_nowrap:
    add x14, x14, #32
L_dtrmm_lptr_init_done:

    // q = rem / 4
    lsr x4, x15, #2
    cbz x4, L_dtrmm_tail_loop

    .p2align 4
L_dtrmm_unroll4_loop:
    DTRMM_DENSE_STEP
    DTRMM_DENSE_STEP
    DTRMM_DENSE_STEP
    DTRMM_DENSE_STEP
    subs x4, x4, #1
    b.ne L_dtrmm_unroll4_loop

L_dtrmm_tail_loop:
    and x15, x15, #3
    cbz x15, L_dtrmm_after_dense_full

L_dtrmm_tail_iter:
    DTRMM_DENSE_STEP
    subs x15, x15, #1
    b.ne L_dtrmm_tail_iter

L_dtrmm_after_dense_full:
    cbz x3, L_dtrmm_store_block

    // Add dense contribution from l = 4*k_bar .. k-1.
    lsl x15, x6, #8
    add x13, x10, x15

    lsr x15, x6, #1
    mul x14, x15, x5
    add x14, x2, x14
    lsl x15, x9, #8
    add x14, x14, x15
    and x15, x6, #1
    lsl x15, x15, #5
    add x14, x14, x15

    DTRMM_DENSE_K_TAIL

L_dtrmm_store_block:
    stp q0, q1, [x12]
    stp q2, q3, [x12, #32]
    stp q4, q5, [x12, #64]
    stp q6, q7, [x12, #96]
    stp q16, q17, [x12, #128]
    stp q18, q19, [x12, #160]
    stp q20, q21, [x12, #192]
    stp q22, q23, [x12, #224]

    add x9, x9, #1
    b L_dtrmm_j_loop

L_dtrmm_after_full_j:
    cbz x3, L_dtrmm_next_bi

    // Final partial output block starts at column 4*k_bar.
    lsl x15, x6, #8
    add x12, x11, x15
    add x13, x10, x15

    DTRMM_ZERO_ACCUM

    lsr x15, x6, #1
    mul x14, x15, x5
    add x14, x2, x14
    lsl x15, x6, #8
    add x14, x14, x15
    and x15, x6, #1
    lsl x15, x15, #5
    add x14, x14, x15

    DTRMM_FINAL_K_TAIL_BLOCK

L_dtrmm_next_bi:
    add x8, x8, #1
    b L_dtrmm_bi_loop

L_dtrmm_done:
    ret
