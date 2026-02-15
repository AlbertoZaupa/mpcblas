.text
    .globl _trsv_lower_n_th16
    .globl _trsv_lower_t_th16
    .globl _trsv_lower_n_th8
    .globl _trsv_lower_t_th8
    .p2align 2

// ============================================================================
// _trsv_lower_n_th16(y, x, L, n)
// Solves L x = y for TH=16.
// x0 = y, x1 = x, x2 = L, x3 = n
// ============================================================================
_trsv_lower_n_th16:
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
L_trsvn16_prev_loop:
    cmp x11, x6
    b.ge L_trsvn16_skip_prev

    ldr s4, [x1, x11, lsl #2]
    dup v4.4s, v4.s[0]

    lsl x12, x11, #6
    add x13, x10, x12
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x13]

    fmls v0.4s, v16.4s, v4.s[0]
    fmls v1.4s, v17.4s, v4.s[0]
    fmls v2.4s, v18.4s, v4.s[0]
    fmls v3.4s, v19.4s, v4.s[0]

    add x11, x11, #1
    b L_trsvn16_prev_loop

L_trsvn16_skip_prev:
    st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x7]

    mul x10, x5, x9
    add x10, x2, x10
    lsl x12, x6, #6
    add x10, x10, x12           // diagonal 16x16 block base

    mov x11, #0                 // k = 0..15
L_trsvn16_diag_k_loop:
    cmp x11, #16
    b.ge L_trsvn16_next_block

    ldr s0, [x7, x11, lsl #2]   // acc
    mov x12, #0                 // j = 0..k-1

L_trsvn16_diag_j_loop:
    cmp x12, x11
    b.ge L_trsvn16_diag_apply

    lsl x13, x12, #4
    add x13, x13, x11           // idx = j*16 + k
    ldr s1, [x10, x13, lsl #2]
    ldr s2, [x7, x12, lsl #2]
    fmsub s0, s1, s2, s0        // acc -= L * xj

    add x12, x12, #1
    b L_trsvn16_diag_j_loop

L_trsvn16_diag_apply:
    lsl x13, x11, #4
    add x13, x13, x11           // idx = k*16 + k
    ldr s1, [x10, x13, lsl #2]
    fmul s0, s0, s1
    str s0, [x7, x11, lsl #2]

    add x11, x11, #1
    b L_trsvn16_diag_k_loop

L_trsvn16_next_block:
    add x5, x5, #1
    b L_trsvn16_block_loop

L_trsvn16_done:
    ret

// ============================================================================
// _trsv_lower_t_th16(y, x, L, n)
// Solves L^T x = y for TH=16.
// x0 = y (updated), x1 = x, x2 = L, x3 = n
// ============================================================================
_trsv_lower_t_th16:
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

    mov x11, #15                // k = 15..0
L_trsvt16_diag_k_loop:
    ldr s0, [x7, x11, lsl #2]   // acc
    add x12, x11, #1            // j = k+1..15

L_trsvt16_diag_j_loop:
    cmp x12, #16
    b.ge L_trsvt16_diag_apply

    lsl x14, x11, #4
    add x14, x14, x12           // idx = k*16 + j
    ldr s1, [x13, x14, lsl #2]
    ldr s2, [x7, x12, lsl #2]
    fmsub s0, s1, s2, s0

    add x12, x12, #1
    b L_trsvt16_diag_j_loop

L_trsvt16_diag_apply:
    lsl x14, x11, #4
    add x14, x14, x11           // idx = k*16 + k
    ldr s1, [x13, x14, lsl #2]
    fmul s0, s0, s1
    str s0, [x7, x11, lsl #2]

    subs x11, x11, #1
    b.ge L_trsvt16_diag_k_loop

    cbz x6, L_trsvt16_next_block

    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x7]

    mov x11, x6
    mov x14, x10                // row pointer in strip
    mov x15, x0                 // y top pointer

L_trsvt16_update_top_loop:
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x14]

    fmul v4.4s, v0.4s, v16.4s
    fmul v5.4s, v1.4s, v17.4s
    fmul v6.4s, v2.4s, v18.4s
    fmul v7.4s, v3.4s, v19.4s

    fadd v4.4s, v4.4s, v5.4s
    fadd v6.4s, v6.4s, v7.4s
    fadd v4.4s, v4.4s, v6.4s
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

// ============================================================================
// _trsv_lower_n_th8(y, x, L, n)
// Solves L x = y for TH=8.
// x0 = y, x1 = x, x2 = L, x3 = n
// ============================================================================
_trsv_lower_n_th8:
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

    mov x11, #0                 // c = 0
L_trsvn8_prev_loop:
    cmp x11, x6
    b.ge L_trsvn8_skip_prev

    ldr s2, [x1, x11, lsl #2]
    dup v2.4s, v2.s[0]

    lsl x12, x11, #5
    add x13, x10, x12
    ld1 {v3.4s, v4.4s}, [x13]

    fmls v0.4s, v3.4s, v2.s[0]
    fmls v1.4s, v4.4s, v2.s[0]

    add x11, x11, #1
    b L_trsvn8_prev_loop

L_trsvn8_skip_prev:
    st1 {v0.4s, v1.4s}, [x7]

    mul x10, x5, x9
    add x10, x2, x10
    lsl x12, x6, #5
    add x10, x10, x12           // diagonal 8x8 block base

    mov x11, #0                 // k = 0..7
L_trsvn8_diag_k_loop:
    cmp x11, #8
    b.ge L_trsvn8_next_block

    ldr s0, [x7, x11, lsl #2]
    mov x12, #0                 // j = 0..k-1

L_trsvn8_diag_j_loop:
    cmp x12, x11
    b.ge L_trsvn8_diag_apply

    lsl x13, x12, #3
    add x13, x13, x11           // idx = j*8 + k
    ldr s1, [x10, x13, lsl #2]
    ldr s2, [x7, x12, lsl #2]
    fmsub s0, s1, s2, s0

    add x12, x12, #1
    b L_trsvn8_diag_j_loop

L_trsvn8_diag_apply:
    lsl x13, x11, #3
    add x13, x13, x11           // idx = k*8 + k
    ldr s1, [x10, x13, lsl #2]
    fmul s0, s0, s1
    str s0, [x7, x11, lsl #2]

    add x11, x11, #1
    b L_trsvn8_diag_k_loop

L_trsvn8_next_block:
    add x5, x5, #1
    b L_trsvn8_block_loop

L_trsvn8_done:
    ret

// ============================================================================
// _trsv_lower_t_th8(y, x, L, n)
// Solves L^T x = y for TH=8.
// x0 = y (updated), x1 = x, x2 = L, x3 = n
// ============================================================================
_trsv_lower_t_th8:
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

    mov x11, #7                 // k = 7..0
L_trsvt8_diag_k_loop:
    ldr s0, [x7, x11, lsl #2]
    add x12, x11, #1            // j = k+1..7

L_trsvt8_diag_j_loop:
    cmp x12, #8
    b.ge L_trsvt8_diag_apply

    lsl x14, x11, #3
    add x14, x14, x12           // idx = k*8 + j
    ldr s1, [x13, x14, lsl #2]
    ldr s2, [x7, x12, lsl #2]
    fmsub s0, s1, s2, s0

    add x12, x12, #1
    b L_trsvt8_diag_j_loop

L_trsvt8_diag_apply:
    lsl x14, x11, #3
    add x14, x14, x11           // idx = k*8 + k
    ldr s1, [x13, x14, lsl #2]
    fmul s0, s0, s1
    str s0, [x7, x11, lsl #2]

    subs x11, x11, #1
    b.ge L_trsvt8_diag_k_loop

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