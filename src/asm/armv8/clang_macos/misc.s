.text
    .globl _s_materialize_identity_th16
    .globl _s_materialize_identity_th8
    .globl _s_zero
    .globl _s_axpy
    .globl _s_add
    .globl _s_transpose_th16
    .globl _s_memreadwrite_th16
    .globl _s_memcpy
    .globl _s_right_diag_multiply_th8
    .globl _s_right_diag_multiply_th16
    .globl _s_scalar_multiply
    .globl _s_patch_chol_diag_th8
    .globl _s_patch_chol_diag_th16
    .globl _d_materialize_identity_th8
    .globl _d_zero
    .globl _d_add
    .globl _d_axpy
    .globl _d_transpose_th8
    .globl _d_transpose_dst_strided_th8
    .globl _d_patch_chol_diag_th8
    .globl _d_memcpy
    .globl _d_right_diag_multiply_th8
    .globl _d_scalar_multiply
    .p2align 2

// ============================================================================
// _s_memcpy
// Copies n fp32 elements from src to dst.
// Main body: 16 floats per iteration (2+2 vector moves).
// Tail: compact scalar copy for n % 16.
// ============================================================================
_s_memcpy:
    // x0 = dst
    // x1 = src
    // x2 = n

    cbz x2, L_s_memcpy_done

    lsr x3, x2, #4
    cbz x3, L_s_memcpy_tail

L_s_memcpy_loop16:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]

    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_s_memcpy_loop16

L_s_memcpy_tail:
    and x2, x2, #15
    cbz x2, L_s_memcpy_done

L_s_memcpy_tail_loop:
    ldr s0, [x1], #4
    str s0, [x0], #4
    subs x2, x2, #1
    b.ne L_s_memcpy_tail_loop

L_s_memcpy_done:
    ret
// ============================================================================
// _s_zero
// Zeroes out n f32 elements at dst.
// Main body: 16 floats per iteration (2 vector stores).
// Tail: scalar stores for n % 16.
// x0 = f32* dst, x1 = u64 n
// ============================================================================
_s_zero:
    cbz x1, L_s_zero_done

    movi v0.4s, #0

    lsr x3, x1, #4
    cbz x3, L_s_zero_tail

    .p2align 4
L_s_zero_loop16:
    // 64 bytes per iteration (16 floats * 4 bytes)
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    add x0, x0, #64
    subs x3, x3, #1
    b.ne L_s_zero_loop16

L_s_zero_tail:
    and x1, x1, #15
    cbz x1, L_s_zero_done

L_s_zero_tail_loop:
    str wzr, [x0], #4
    subs x1, x1, #1
    b.ne L_s_zero_tail_loop

L_s_zero_done:
    ret


// ============================================================================
// _s_axpy
// Computes y = a * x + b * y
// x0 = f32* x, x1 = f32* y, s0 = a, s1 = b, x2 = u64 n
// Main body: 16 fp32 / iter. Tail handles n % 16.
// ============================================================================
    .p2align 2
_s_axpy:
    cbz x2, L_s_axpy_done

    dup v30.4s, v0.s[0]            // a
    dup v31.4s, v1.s[0]            // b

    lsr x3, x2, #4
    cbz x3, L_s_axpy_tail

    .p2align 4
L_s_axpy_loop16:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x1]
    ldp q6, q7, [x1, #32]
    fmul v0.4s, v0.4s, v30.4s
    fmul v1.4s, v1.4s, v30.4s
    fmla v0.4s, v4.4s, v31.4s
    fmla v1.4s, v5.4s, v31.4s
    fmul v2.4s, v2.4s, v30.4s
    fmul v3.4s, v3.4s, v30.4s
    fmla v2.4s, v6.4s, v31.4s
    fmla v3.4s, v7.4s, v31.4s
    stp q0, q1, [x1]
    stp q2, q3, [x1, #32]

    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_s_axpy_loop16

L_s_axpy_tail:
    and x2, x2, #15
    cbz x2, L_s_axpy_done

L_s_axpy_tail_loop:
    ldr s2, [x0], #4
    ldr s3, [x1]
    fmul s2, s2, s0
    fmul s3, s3, s1
    fadd s2, s2, s3
    str s2, [x1], #4
    subs x2, x2, #1
    b.ne L_s_axpy_tail_loop

L_s_axpy_done:
    ret


// ============================================================================
// _s_add
// Computes x = x + y
// x0 = f32* x, x1 = f32* y, x2 = u64 n
// Main body: 16 fp32 / iter. Tail handles n % 16.
// ============================================================================
    .p2align 2
_s_add:
    cbz x2, L_s_add_done

    lsr x3, x2, #4
    cbz x3, L_s_add_tail

    .p2align 4
L_s_add_loop16:
    ldp q0, q1, [x0]
    ldp q2, q3, [x1]
    fadd v0.4s, v0.4s, v2.4s
    fadd v1.4s, v1.4s, v3.4s
    stp q0, q1, [x0]

    ldp q0, q1, [x0, #32]
    ldp q2, q3, [x1, #32]
    fadd v0.4s, v0.4s, v2.4s
    fadd v1.4s, v1.4s, v3.4s
    stp q0, q1, [x0, #32]

    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_s_add_loop16

L_s_add_tail:
    and x2, x2, #15
    cbz x2, L_s_add_done

L_s_add_tail_loop:
    ldr s0, [x0]
    ldr s1, [x1], #4
    fadd s0, s0, s1
    str s0, [x0], #4
    subs x2, x2, #1
    b.ne L_s_add_tail_loop

L_s_add_done:
    ret


// ============================================================================
// _s_materialize_identity_th16
// Write TH=16 tiled identity matrix.
// x0 = f32* dst, x1 = u64 n
// Storage is ceil(n / 16) row tiles, each 16 x n elements.
// ============================================================================
    .p2align 2
_s_materialize_identity_th16:
    cbz x1, L_s_id16_done

    movi v0.4s, #0
    mov x8, x0

    add x2, x1, #15
    lsr x2, x2, #4            // x2 = ceil(n / 16)
    mul x2, x2, x1            // x2 = number of 64-byte column chunks

    .p2align 4
    lsr x3, x2, #2            // 4 chunks = 256 bytes per main iteration
    cbz x3, L_s_id16_zero_tail
L_s_id16_zero_256:
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    stp q0, q0, [x0, #64]
    stp q0, q0, [x0, #96]
    stp q0, q0, [x0, #128]
    stp q0, q0, [x0, #160]
    stp q0, q0, [x0, #192]
    stp q0, q0, [x0, #224]
    add x0, x0, #256
    subs x3, x3, #1
    b.ne L_s_id16_zero_256

L_s_id16_zero_tail:
    and x2, x2, #3
    cbz x2, L_s_id16_diag
L_s_id16_zero_64:
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    add x0, x0, #64
    subs x2, x2, #1
    b.ne L_s_id16_zero_64

L_s_id16_diag:
    mov w2, #0x3f800000       // IEEE-754 1.0f
    mov x0, x8
    mov x3, x1
    mov x4, #0                // row index within the current tile
    lsl x5, x1, #6
    add x5, x5, #4            // stride from row 15 to row 16 on the diagonal

L_s_id16_diag_loop:
    str w2, [x0]
    subs x3, x3, #1
    b.eq L_s_id16_done
    cmp x4, #15
    b.eq L_s_id16_diag_next_tile
    add x0, x0, #68
    add x4, x4, #1
    b L_s_id16_diag_loop

L_s_id16_diag_next_tile:
    add x0, x0, x5
    mov x4, #0
    b L_s_id16_diag_loop

L_s_id16_done:
    ret


// ============================================================================
// _s_materialize_identity_th8
// Write TH=8 tiled identity matrix.
// x0 = f32* dst, x1 = u64 n (must be multiple of 8)
// Block size = 8x8 = 256 bytes
// ============================================================================
    .p2align 2
_s_materialize_identity_th8:
    movi v0.4s, #0

    // Zero out first 8x8 block (256 bytes)
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    stp q0, q0, [x0, #64]
    stp q0, q0, [x0, #96]
    stp q0, q0, [x0, #128]
    stp q0, q0, [x0, #160]
    stp q0, q0, [x0, #192]
    stp q0, q0, [x0, #224]

    // Store 1.0f on diagonal: element (i,i) at offset i*(TH*4 + 4) = i*36
    mov w2, #0x3f800000
    str w2, [x0]              // (0,0)
    str w2, [x0, #36]         // (1,1)
    str w2, [x0, #72]         // (2,2)
    str w2, [x0, #108]        // (3,3)
    str w2, [x0, #144]        // (4,4)
    str w2, [x0, #180]        // (5,5)
    str w2, [x0, #216]        // (6,6)
    str w2, [x0, #252]        // (7,7)

    mov x8, x0
    add x0, x0, #256

    lsr x9, x1, #3            // n/8
    sub x10, x9, #1
    cbz x10, L_done_th8

    .p2align 4
L_outer_th8:
    mov x3, x9

    .p2align 4
L_s_zero_block_th8:
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    stp q0, q0, [x0, #64]
    stp q0, q0, [x0, #96]
    stp q0, q0, [x0, #128]
    stp q0, q0, [x0, #160]
    stp q0, q0, [x0, #192]
    stp q0, q0, [x0, #224]
    add x0, x0, #256
    sub x3, x3, #1
    cbnz x3, L_s_zero_block_th8

    // Copy reference identity block (256 bytes)
    ldp q1, q2, [x8]
    ldp q3, q4, [x8, #32]
    ldp q5, q6, [x8, #64]
    ldp q7, q16, [x8, #96]
    ldp q17, q18, [x8, #128]
    ldp q19, q20, [x8, #160]
    ldp q21, q22, [x8, #192]
    ldp q23, q24, [x8, #224]
    stp q1, q2, [x0]
    stp q3, q4, [x0, #32]
    stp q5, q6, [x0, #64]
    stp q7, q16, [x0, #96]
    stp q17, q18, [x0, #128]
    stp q19, q20, [x0, #160]
    stp q21, q22, [x0, #192]
    stp q23, q24, [x0, #224]
    add x0, x0, #256

    sub x10, x10, #1
    cbnz x10, L_outer_th8

L_done_th8:
    ret


// ============================================================================
// _s_transpose_th16
//
// Transpose an nrows x ncols matrix stored in TH=16 tiled format.
// The result is ncols x nrows, also in TH=16 tiled format.
//
// x0 = f32* dst
// x1 = f32* src
// x2 = u64 nrows
// x3 = u64 ncols
// ============================================================================
    .p2align 2
_s_transpose_th16:
    // Preserve base pointers
    mov x12, x0                    // dst base
    mov x13, x1                    // src base

    // Tile strides (bytes)
    lsl x4, x3, #6                 // src_tile_stride = ncols * 64
    lsl x5, x2, #6                 // dst_tile_stride = nrows * 64

    // Number of tiles
    lsr x6, x2, #4                 // n_tile_rows = nrows / 16
    lsr x7, x3, #4                 // n_tile_cols = ncols / 16

    mov x8, #0                     // bi = 0

L_t_loop_bi:
    cmp x8, x6
    b.ge L_t_done

    mov x9, #0                     // bj = 0

L_t_loop_bj:
    cmp x9, x7
    b.ge L_t_next_bi

    // x10 = src_ptr = src + bi*src_tile_stride + bj*1024
    madd x10, x8, x4, x13
    add x10, x10, x9, lsl #10

    // x11 = dst_ptr = dst + bj*dst_tile_stride + bi*1024
    madd x11, x9, x5, x12
    add x11, x11, x8, lsl #10

    // ------------------------------------------------------------------------
    // Q00: src rows [0..7], cols [0..7] -> dst rows [0..7], cols [0..7]
    // ------------------------------------------------------------------------
    ldr q0, [x10]
    ldr q1, [x10, #64]
    ldr q2, [x10, #128]
    ldr q3, [x10, #192]
    ldr q4, [x10, #256]
    ldr q5, [x10, #320]
    ldr q6, [x10, #384]
    ldr q7, [x10, #448]

    trn1 v24.4s, v0.4s, v1.4s
    trn1 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn1 v28.4s, v4.4s, v5.4s
    trn1 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x11]
    stp q27, q31, [x11, #128]

    trn2 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn2 v28.4s, v4.4s, v5.4s
    trn2 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x11, #64]
    stp q27, q31, [x11, #192]

    ldr q0, [x10, #16]
    ldr q1, [x10, #80]
    ldr q2, [x10, #144]
    ldr q3, [x10, #208]
    ldr q4, [x10, #272]
    ldr q5, [x10, #336]
    ldr q6, [x10, #400]
    ldr q7, [x10, #464]

    trn1 v24.4s, v0.4s, v1.4s
    trn1 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn1 v28.4s, v4.4s, v5.4s
    trn1 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x11, #256]
    stp q27, q31, [x11, #384]

    trn2 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn2 v28.4s, v4.4s, v5.4s
    trn2 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x11, #320]
    stp q27, q31, [x11, #448]

    // ------------------------------------------------------------------------
    // Q01: src rows [0..7], cols [8..15] -> dst rows [8..15], cols [0..7]
    // ------------------------------------------------------------------------
    add x14, x10, #512
    add x15, x11, #32

    ldr q0, [x14]
    ldr q1, [x14, #64]
    ldr q2, [x14, #128]
    ldr q3, [x14, #192]
    ldr q4, [x14, #256]
    ldr q5, [x14, #320]
    ldr q6, [x14, #384]
    ldr q7, [x14, #448]

    trn1 v24.4s, v0.4s, v1.4s
    trn1 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn1 v28.4s, v4.4s, v5.4s
    trn1 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x15]
    stp q27, q31, [x15, #128]

    trn2 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn2 v28.4s, v4.4s, v5.4s
    trn2 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x15, #64]
    stp q27, q31, [x15, #192]

    ldr q0, [x14, #16]
    ldr q1, [x14, #80]
    ldr q2, [x14, #144]
    ldr q3, [x14, #208]
    ldr q4, [x14, #272]
    ldr q5, [x14, #336]
    ldr q6, [x14, #400]
    ldr q7, [x14, #464]

    trn1 v24.4s, v0.4s, v1.4s
    trn1 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn1 v28.4s, v4.4s, v5.4s
    trn1 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x15, #256]
    stp q27, q31, [x15, #384]

    trn2 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn2 v28.4s, v4.4s, v5.4s
    trn2 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x15, #320]
    stp q27, q31, [x15, #448]

    // ------------------------------------------------------------------------
    // Q10: src rows [8..15], cols [0..7] -> dst rows [0..7], cols [8..15]
    // ------------------------------------------------------------------------
    add x14, x10, #32
    add x15, x11, #512

    ldr q0, [x14]
    ldr q1, [x14, #64]
    ldr q2, [x14, #128]
    ldr q3, [x14, #192]
    ldr q4, [x14, #256]
    ldr q5, [x14, #320]
    ldr q6, [x14, #384]
    ldr q7, [x14, #448]

    trn1 v24.4s, v0.4s, v1.4s
    trn1 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn1 v28.4s, v4.4s, v5.4s
    trn1 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x15]
    stp q27, q31, [x15, #128]

    trn2 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn2 v28.4s, v4.4s, v5.4s
    trn2 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x15, #64]
    stp q27, q31, [x15, #192]

    ldr q0, [x14, #16]
    ldr q1, [x14, #80]
    ldr q2, [x14, #144]
    ldr q3, [x14, #208]
    ldr q4, [x14, #272]
    ldr q5, [x14, #336]
    ldr q6, [x14, #400]
    ldr q7, [x14, #464]

    trn1 v24.4s, v0.4s, v1.4s
    trn1 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn1 v28.4s, v4.4s, v5.4s
    trn1 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x15, #256]
    stp q27, q31, [x15, #384]

    trn2 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn2 v28.4s, v4.4s, v5.4s
    trn2 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x15, #320]
    stp q27, q31, [x15, #448]

    // ------------------------------------------------------------------------
    // Q11: src rows [8..15], cols [8..15] -> dst rows [8..15], cols [8..15]
    // ------------------------------------------------------------------------
    add x14, x10, #544
    add x15, x11, #544

    ldr q0, [x14]
    ldr q1, [x14, #64]
    ldr q2, [x14, #128]
    ldr q3, [x14, #192]
    ldr q4, [x14, #256]
    ldr q5, [x14, #320]
    ldr q6, [x14, #384]
    ldr q7, [x14, #448]

    trn1 v24.4s, v0.4s, v1.4s
    trn1 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn1 v28.4s, v4.4s, v5.4s
    trn1 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x15]
    stp q27, q31, [x15, #128]

    trn2 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn2 v28.4s, v4.4s, v5.4s
    trn2 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x15, #64]
    stp q27, q31, [x15, #192]

    ldr q0, [x14, #16]
    ldr q1, [x14, #80]
    ldr q2, [x14, #144]
    ldr q3, [x14, #208]
    ldr q4, [x14, #272]
    ldr q5, [x14, #336]
    ldr q6, [x14, #400]
    ldr q7, [x14, #464]

    trn1 v24.4s, v0.4s, v1.4s
    trn1 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn1 v28.4s, v4.4s, v5.4s
    trn1 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x15, #256]
    stp q27, q31, [x15, #384]

    trn2 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v2.4s, v3.4s
    trn1 v26.2d, v24.2d, v25.2d
    trn2 v27.2d, v24.2d, v25.2d
    trn2 v28.4s, v4.4s, v5.4s
    trn2 v29.4s, v6.4s, v7.4s
    trn1 v30.2d, v28.2d, v29.2d
    trn2 v31.2d, v28.2d, v29.2d
    stp q26, q30, [x15, #320]
    stp q27, q31, [x15, #448]

    // Next tile column
    add x9, x9, #1
    b L_t_loop_bj

L_t_next_bi:
    add x8, x8, #1
    b L_t_loop_bi

L_t_done:
    // Full 16x16 tiles are complete.  Handle the final partial column tile
    // for every full source row tile.
    and x14, x3, #15                // ncols % 16
    cbz x14, L_s_t_tail_rows

    lsl x15, x7, #4                 // first tail column
    mov x8, #0                      // bi

L_s_t_tail_col_bi:
    cmp x8, x6
    b.ge L_s_t_tail_rows

    madd x10, x8, x4, x13           // src tile-row base
    mov x9, x15                     // j = first tail column

L_s_t_tail_col_j:
    cmp x9, x3
    b.ge L_s_t_tail_col_next_bi

    lsr x14, x9, #4                 // dst tile row = j / 16
    and x16, x9, #15                // dst row within tile
    madd x11, x14, x5, x12          // dst tile-row base
    add x11, x11, x8, lsl #10       // dst column bi*16
    add x11, x11, x16, lsl #2       // dst row offset
    add x14, x10, x9, lsl #6        // src column pointer

    ldr s0, [x14]
    str s0, [x11]
    ldr s0, [x14, #4]
    str s0, [x11, #64]
    ldr s0, [x14, #8]
    str s0, [x11, #128]
    ldr s0, [x14, #12]
    str s0, [x11, #192]
    ldr s0, [x14, #16]
    str s0, [x11, #256]
    ldr s0, [x14, #20]
    str s0, [x11, #320]
    ldr s0, [x14, #24]
    str s0, [x11, #384]
    ldr s0, [x14, #28]
    str s0, [x11, #448]
    ldr s0, [x14, #32]
    str s0, [x11, #512]
    ldr s0, [x14, #36]
    str s0, [x11, #576]
    ldr s0, [x14, #40]
    str s0, [x11, #640]
    ldr s0, [x14, #44]
    str s0, [x11, #704]
    ldr s0, [x14, #48]
    str s0, [x11, #768]
    ldr s0, [x14, #52]
    str s0, [x11, #832]
    ldr s0, [x14, #56]
    str s0, [x11, #896]
    ldr s0, [x14, #60]
    str s0, [x11, #960]

    add x9, x9, #1
    b L_s_t_tail_col_j

L_s_t_tail_col_next_bi:
    add x8, x8, #1
    b L_s_t_tail_col_bi

L_s_t_tail_rows:
    // Handle the final partial source row tile across all columns.
    and x17, x2, #15                // nrows % 16
    cbz x17, L_s_t_all_done

    lsl x8, x6, #4                  // first tail row
    madd x10, x6, x4, x13           // src tail tile-row base
    mov x9, #0                      // j

L_s_t_tail_row_j:
    cmp x9, x3
    b.ge L_s_t_all_done

    lsr x14, x9, #4                 // dst tile row = j / 16
    and x16, x9, #15                // dst row within tile
    madd x11, x14, x5, x12          // dst tile-row base
    add x11, x11, x8, lsl #6        // dst column = first tail row
    add x11, x11, x16, lsl #2       // dst row offset
    add x14, x10, x9, lsl #6        // src column pointer

    ldr s0, [x14]
    str s0, [x11]
    cmp x17, #1
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #4]
    str s0, [x11, #64]
    cmp x17, #2
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #8]
    str s0, [x11, #128]
    cmp x17, #3
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #12]
    str s0, [x11, #192]
    cmp x17, #4
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #16]
    str s0, [x11, #256]
    cmp x17, #5
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #20]
    str s0, [x11, #320]
    cmp x17, #6
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #24]
    str s0, [x11, #384]
    cmp x17, #7
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #28]
    str s0, [x11, #448]
    cmp x17, #8
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #32]
    str s0, [x11, #512]
    cmp x17, #9
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #36]
    str s0, [x11, #576]
    cmp x17, #10
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #40]
    str s0, [x11, #640]
    cmp x17, #11
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #44]
    str s0, [x11, #704]
    cmp x17, #12
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #48]
    str s0, [x11, #768]
    cmp x17, #13
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #52]
    str s0, [x11, #832]
    cmp x17, #14
    b.eq L_s_t_tail_row_next_j
    ldr s0, [x14, #56]
    str s0, [x11, #896]

L_s_t_tail_row_next_j:
    add x9, x9, #1
    b L_s_t_tail_row_j

L_s_t_all_done:
    ret

// ====================================================
// void scalar_multiply(f32* dst, f32 a, u64 n)
// computes dst *= a.
// Main body: 16 fp32 / iter. Tail handles n % 16.
// ====================================================
_s_scalar_multiply:
    // x0 = dst
    // s0 = a
    // x1 = n

    cbz x1, .L_s_scalar_multiply_done
    fmov s24, s0

    lsr x2, x1, #4
    cbz x2, .L_s_scalar_multiply_tail

    // Main loop: 16 floats
.L_s_scalar_multiply_loop16:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    fmul v0.4s, v0.4s, v24.s[0]
    fmul v1.4s, v1.4s, v24.s[0]
    fmul v2.4s, v2.4s, v24.s[0]
    fmul v3.4s, v3.4s, v24.s[0]

    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    subs x2, x2, #1
    b.ne .L_s_scalar_multiply_loop16

.L_s_scalar_multiply_tail:
    and x1, x1, #15
    cbz x1, .L_s_scalar_multiply_done

.L_s_scalar_multiply_tail_loop:
    ldr s0, [x0]
    fmul s0, s0, s24
    str s0, [x0], #4
    subs x1, x1, #1
    b.ne .L_s_scalar_multiply_tail_loop

.L_s_scalar_multiply_done:
    ret

// ====================================================
// void patch_chol_diag_th16(f32* dst, u64 n)
//
// For TH=16 tiled lower-triangular factors, invert diagonal entries in place:
//   dst(i,i) <- 1.0f / dst(i,i)
// Handles arbitrary n.
// ====================================================
_s_patch_chol_diag_th16:
    // x0 = dst
    // x1 = n

    cbz x1, .L_patch_done

    and x4, x1, #15           // tail rows in final partial tile
    lsr x2, x1, #4            // nblocks = n/16

    lsl x3, x1, #6            // n*64
    add x3, x3, #1024         // diagonal-block stride in bytes
    fmov s31, #1.0

    cbz x2, .L_patch_tail

.L_patch_block:
    ldr s0, [x0]
    fdiv s0, s31, s0
    str s0, [x0]

    ldr s0, [x0, #68]
    fdiv s0, s31, s0
    str s0, [x0, #68]

    ldr s0, [x0, #136]
    fdiv s0, s31, s0
    str s0, [x0, #136]

    ldr s0, [x0, #204]
    fdiv s0, s31, s0
    str s0, [x0, #204]

    ldr s0, [x0, #272]
    fdiv s0, s31, s0
    str s0, [x0, #272]

    ldr s0, [x0, #340]
    fdiv s0, s31, s0
    str s0, [x0, #340]

    ldr s0, [x0, #408]
    fdiv s0, s31, s0
    str s0, [x0, #408]

    ldr s0, [x0, #476]
    fdiv s0, s31, s0
    str s0, [x0, #476]

    ldr s0, [x0, #544]
    fdiv s0, s31, s0
    str s0, [x0, #544]

    ldr s0, [x0, #612]
    fdiv s0, s31, s0
    str s0, [x0, #612]

    ldr s0, [x0, #680]
    fdiv s0, s31, s0
    str s0, [x0, #680]

    ldr s0, [x0, #748]
    fdiv s0, s31, s0
    str s0, [x0, #748]

    ldr s0, [x0, #816]
    fdiv s0, s31, s0
    str s0, [x0, #816]

    ldr s0, [x0, #884]
    fdiv s0, s31, s0
    str s0, [x0, #884]

    ldr s0, [x0, #952]
    fdiv s0, s31, s0
    str s0, [x0, #952]

    ldr s0, [x0, #1020]
    fdiv s0, s31, s0
    str s0, [x0, #1020]

    add x0, x0, x3
    subs x2, x2, #1
    b.ne .L_patch_block

.L_patch_tail:
    cbz x4, .L_patch_done

    ldr s0, [x0]
    fdiv s0, s31, s0
    str s0, [x0]
    cmp x4, #1
    b.eq .L_patch_done

    ldr s0, [x0, #68]
    fdiv s0, s31, s0
    str s0, [x0, #68]
    cmp x4, #2
    b.eq .L_patch_done

    ldr s0, [x0, #136]
    fdiv s0, s31, s0
    str s0, [x0, #136]
    cmp x4, #3
    b.eq .L_patch_done

    ldr s0, [x0, #204]
    fdiv s0, s31, s0
    str s0, [x0, #204]
    cmp x4, #4
    b.eq .L_patch_done

    ldr s0, [x0, #272]
    fdiv s0, s31, s0
    str s0, [x0, #272]
    cmp x4, #5
    b.eq .L_patch_done

    ldr s0, [x0, #340]
    fdiv s0, s31, s0
    str s0, [x0, #340]
    cmp x4, #6
    b.eq .L_patch_done

    ldr s0, [x0, #408]
    fdiv s0, s31, s0
    str s0, [x0, #408]
    cmp x4, #7
    b.eq .L_patch_done

    ldr s0, [x0, #476]
    fdiv s0, s31, s0
    str s0, [x0, #476]
    cmp x4, #8
    b.eq .L_patch_done

    ldr s0, [x0, #544]
    fdiv s0, s31, s0
    str s0, [x0, #544]
    cmp x4, #9
    b.eq .L_patch_done

    ldr s0, [x0, #612]
    fdiv s0, s31, s0
    str s0, [x0, #612]
    cmp x4, #10
    b.eq .L_patch_done

    ldr s0, [x0, #680]
    fdiv s0, s31, s0
    str s0, [x0, #680]
    cmp x4, #11
    b.eq .L_patch_done

    ldr s0, [x0, #748]
    fdiv s0, s31, s0
    str s0, [x0, #748]
    cmp x4, #12
    b.eq .L_patch_done

    ldr s0, [x0, #816]
    fdiv s0, s31, s0
    str s0, [x0, #816]
    cmp x4, #13
    b.eq .L_patch_done

    ldr s0, [x0, #884]
    fdiv s0, s31, s0
    str s0, [x0, #884]
    cmp x4, #14
    b.eq .L_patch_done

    ldr s0, [x0, #952]
    fdiv s0, s31, s0
    str s0, [x0, #952]

.L_patch_done:
    ret

// ====================================================
// void patch_chol_diag_th8(f32* dst, u64 n)
//
// For TH=8 tiled lower-triangular factors, invert diagonal entries in place:
//   dst(i,i) <- 1.0f / dst(i,i)
// Handles arbitrary n.
// ====================================================
_s_patch_chol_diag_th8:
    // x0 = dst
    // x1 = n

    cbz x1, .L_s_patch8_done

    and x4, x1, #7            // tail rows in final partial tile
    lsr x2, x1, #3            // nblocks = n/8

    lsl x3, x1, #5            // n*32
    add x3, x3, #256          // diagonal-block stride in bytes
    fmov s31, #1.0

    cbz x2, .L_s_patch8_tail

.L_s_patch8_block:
    ldr s0, [x0]
    fdiv s0, s31, s0
    str s0, [x0]

    ldr s0, [x0, #36]
    fdiv s0, s31, s0
    str s0, [x0, #36]

    ldr s0, [x0, #72]
    fdiv s0, s31, s0
    str s0, [x0, #72]

    ldr s0, [x0, #108]
    fdiv s0, s31, s0
    str s0, [x0, #108]

    ldr s0, [x0, #144]
    fdiv s0, s31, s0
    str s0, [x0, #144]

    ldr s0, [x0, #180]
    fdiv s0, s31, s0
    str s0, [x0, #180]

    ldr s0, [x0, #216]
    fdiv s0, s31, s0
    str s0, [x0, #216]

    ldr s0, [x0, #252]
    fdiv s0, s31, s0
    str s0, [x0, #252]

    add x0, x0, x3
    subs x2, x2, #1
    b.ne .L_s_patch8_block

.L_s_patch8_tail:
    cbz x4, .L_s_patch8_done

    ldr s0, [x0]
    fdiv s0, s31, s0
    str s0, [x0]
    cmp x4, #1
    b.eq .L_s_patch8_done

    ldr s0, [x0, #36]
    fdiv s0, s31, s0
    str s0, [x0, #36]
    cmp x4, #2
    b.eq .L_s_patch8_done

    ldr s0, [x0, #72]
    fdiv s0, s31, s0
    str s0, [x0, #72]
    cmp x4, #3
    b.eq .L_s_patch8_done

    ldr s0, [x0, #108]
    fdiv s0, s31, s0
    str s0, [x0, #108]
    cmp x4, #4
    b.eq .L_s_patch8_done

    ldr s0, [x0, #144]
    fdiv s0, s31, s0
    str s0, [x0, #144]
    cmp x4, #5
    b.eq .L_s_patch8_done

    ldr s0, [x0, #180]
    fdiv s0, s31, s0
    str s0, [x0, #180]
    cmp x4, #6
    b.eq .L_s_patch8_done

    ldr s0, [x0, #216]
    fdiv s0, s31, s0
    str s0, [x0, #216]

.L_s_patch8_done:
    ret

// ============================================================================
// _d_memcpy
// Copies n fp64 elements from src to dst.
// Main body: 8 doubles per iteration (4 q-reg moves).
// Tail: scalar copy for n % 8.
// ============================================================================
_d_memcpy:
    cbz x2, L_d_memcpy_done

    lsr x3, x2, #3
    cbz x3, L_d_memcpy_tail

L_d_memcpy_loop8:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_d_memcpy_loop8

L_d_memcpy_tail:
    and x2, x2, #7
    cbz x2, L_d_memcpy_done

L_d_memcpy_tail_loop:
    ldr d0, [x1], #8
    str d0, [x0], #8
    subs x2, x2, #1
    b.ne L_d_memcpy_tail_loop

L_d_memcpy_done:
    ret

// ============================================================================
// _s_right_diag_multiply_th16
// Computes dst = A * diag(d) for an n x m fp32 matrix in TH=16 tiled format.
// x0 = dst, x1 = A, x2 = d, x3 = n, x4 = m
// Handles arbitrary n and m by operating over padded final row tiles.
// ============================================================================
    .p2align 2
_s_right_diag_multiply_th16:
    cbz x3, L_s_rdiag16_done
    cbz x4, L_s_rdiag16_done

    mov x5, x0                    // dst tile pointer
    mov x6, x1                    // A tile pointer
    add x7, x3, #15
    lsr x7, x7, #4                // number of row tiles
    lsl x8, x4, #6                // tile stride in bytes = m * 16 * sizeof(f32)

L_s_rdiag16_tile_loop:
    mov x9, x5                    // dst column pointer
    mov x10, x6                   // A column pointer
    mov x11, x2                   // d pointer
    mov x12, x4                   // columns remaining

    .p2align 4
L_s_rdiag16_col_loop:
    ldr s31, [x11], #4
    dup v31.4s, v31.s[0]

    ldp q0, q1, [x10]
    ldp q2, q3, [x10, #32]
    fmul v0.4s, v0.4s, v31.4s
    fmul v1.4s, v1.4s, v31.4s
    fmul v2.4s, v2.4s, v31.4s
    fmul v3.4s, v3.4s, v31.4s
    stp q0, q1, [x9]
    stp q2, q3, [x9, #32]

    add x10, x10, #64
    add x9, x9, #64
    subs x12, x12, #1
    b.ne L_s_rdiag16_col_loop

    add x6, x6, x8
    add x5, x5, x8
    subs x7, x7, #1
    b.ne L_s_rdiag16_tile_loop

L_s_rdiag16_done:
    ret


// ============================================================================
// _s_right_diag_multiply_th8
// Computes dst = A * diag(d) for an n x m fp32 matrix in TH=8 tiled format.
// x0 = dst, x1 = A, x2 = d, x3 = n, x4 = m
// ============================================================================
    .p2align 2
_s_right_diag_multiply_th8:
    cbz x3, L_s_rdiag8_done
    cbz x4, L_s_rdiag8_done

    mov x5, x0
    mov x6, x1
    add x7, x3, #7
    lsr x7, x7, #3                // number of row tiles
    lsl x8, x4, #5                // m * 8 * sizeof(f32)

L_s_rdiag8_tile_loop:
    mov x9, x5
    mov x10, x6
    mov x11, x2
    mov x12, x4

    .p2align 4
L_s_rdiag8_col4_loop:
    cmp x12, #4
    b.lo L_s_rdiag8_col_tail

    ldr s31, [x11], #4
    ldr s30, [x11], #4
    ldr s29, [x11], #4
    ldr s28, [x11], #4
    dup v31.4s, v31.s[0]
    dup v30.4s, v30.s[0]
    dup v29.4s, v29.s[0]
    dup v28.4s, v28.s[0]

    ldp q0, q1, [x10]
    ldp q2, q3, [x10, #32]
    ldp q4, q5, [x10, #64]
    ldp q6, q7, [x10, #96]
    fmul v0.4s, v0.4s, v31.4s
    fmul v1.4s, v1.4s, v31.4s
    fmul v2.4s, v2.4s, v30.4s
    fmul v3.4s, v3.4s, v30.4s
    fmul v4.4s, v4.4s, v29.4s
    fmul v5.4s, v5.4s, v29.4s
    fmul v6.4s, v6.4s, v28.4s
    fmul v7.4s, v7.4s, v28.4s
    stp q0, q1, [x9]
    stp q2, q3, [x9, #32]
    stp q4, q5, [x9, #64]
    stp q6, q7, [x9, #96]

    add x10, x10, #128
    add x9, x9, #128
    subs x12, x12, #4
    b.ne L_s_rdiag8_col4_loop

L_s_rdiag8_col_tail:
    cbz x12, L_s_rdiag8_full_tile_done

L_s_rdiag8_col_tail_loop:
    ldr s31, [x11], #4
    dup v31.4s, v31.s[0]

    ldp q0, q1, [x10]
    fmul v0.4s, v0.4s, v31.4s
    fmul v1.4s, v1.4s, v31.4s
    stp q0, q1, [x9]

    add x10, x10, #32
    add x9, x9, #32
    subs x12, x12, #1
    b.ne L_s_rdiag8_col_tail_loop

L_s_rdiag8_full_tile_done:
    add x6, x6, x8
    add x5, x5, x8
    subs x7, x7, #1
    b.ne L_s_rdiag8_tile_loop

L_s_rdiag8_done:
    ret


// ============================================================================
// _d_right_diag_multiply_th8
// Computes dst = A * diag(d) for an n x m fp64 matrix in TH=8 tiled format.
// x0 = dst, x1 = A, x2 = d, x3 = n, x4 = m
// ============================================================================
    .p2align 2
_d_right_diag_multiply_th8:
    cbz x3, L_d_rdiag8_done
    cbz x4, L_d_rdiag8_done

    mov x5, x0
    mov x6, x1
    add x7, x3, #7
    lsr x7, x7, #3                // number of row tiles
    lsl x8, x4, #6                // m * 8 * sizeof(f64)

L_d_rdiag8_tile_loop:
    mov x9, x5
    mov x10, x6
    mov x11, x2
    mov x12, x4

    .p2align 4
L_d_rdiag8_col_loop:
    ldr d31, [x11], #8
    dup v31.2d, v31.d[0]

    ldp q0, q1, [x10]
    ldp q2, q3, [x10, #32]
    fmul v0.2d, v0.2d, v31.2d
    fmul v1.2d, v1.2d, v31.2d
    fmul v2.2d, v2.2d, v31.2d
    fmul v3.2d, v3.2d, v31.2d
    stp q0, q1, [x9]
    stp q2, q3, [x9, #32]

    add x10, x10, #64
    add x9, x9, #64
    subs x12, x12, #1
    b.ne L_d_rdiag8_col_loop

    add x6, x6, x8
    add x5, x5, x8
    subs x7, x7, #1
    b.ne L_d_rdiag8_tile_loop

L_d_rdiag8_done:
    ret


// ============================================================================
// _d_zero
// Zeroes n fp64 elements at dst.
// Main body: 8 doubles per iteration.
// Tail: scalar stores for n % 8.
// x0 = f64* dst, x1 = u64 n
// ============================================================================
_d_zero:
    cbz x1, L_d_zero_done

    movi v0.2d, #0
    lsr x3, x1, #3
    cbz x3, L_d_zero_tail

L_d_zero_loop8:
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    add x0, x0, #64
    subs x3, x3, #1
    b.ne L_d_zero_loop8

L_d_zero_tail:
    and x1, x1, #7
    cbz x1, L_d_zero_done

L_d_zero_tail_loop:
    str xzr, [x0], #8
    subs x1, x1, #1
    b.ne L_d_zero_tail_loop

L_d_zero_done:
    ret

// ============================================================================
// _d_axpy
// Computes y = a * x + b * y
// x0 = f64* x, x1 = f64* y, d0 = a, d1 = b, x2 = u64 n
// Main body: 8 fp64 / iter. Tail handles n % 8.
// ============================================================================
_d_axpy:
    cbz x2, L_d_axpy_done

    dup v30.2d, v0.d[0]
    dup v31.2d, v1.d[0]

    lsr x3, x2, #3
    cbz x3, L_d_axpy_tail

L_d_axpy_loop8:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x1]
    ldp q6, q7, [x1, #32]

    fmul v0.2d, v0.2d, v30.2d
    fmul v1.2d, v1.2d, v30.2d
    fmla v0.2d, v4.2d, v31.2d
    fmla v1.2d, v5.2d, v31.2d

    fmul v2.2d, v2.2d, v30.2d
    fmul v3.2d, v3.2d, v30.2d
    fmla v2.2d, v6.2d, v31.2d
    fmla v3.2d, v7.2d, v31.2d

    stp q0, q1, [x1]
    stp q2, q3, [x1, #32]

    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_d_axpy_loop8

L_d_axpy_tail:
    and x2, x2, #7
    cbz x2, L_d_axpy_done

L_d_axpy_tail_loop:
    ldr d2, [x0], #8
    ldr d3, [x1]
    fmul d2, d2, d30
    fmul d3, d3, d31
    fadd d2, d2, d3
    str d2, [x1], #8
    subs x2, x2, #1
    b.ne L_d_axpy_tail_loop

L_d_axpy_done:
    ret

// ============================================================================
// _d_add
// Computes x = x + y
// x0 = f64* x, x1 = f64* y, x2 = u64 n
// Main body: 8 fp64 / iter. Tail handles n % 8.
// ============================================================================
_d_add:
    cbz x2, L_d_add_done

    lsr x3, x2, #3
    cbz x3, L_d_add_tail

L_d_add_loop8:
    ldp q0, q1, [x0]
    ldp q2, q3, [x1]
    fadd v0.2d, v0.2d, v2.2d
    fadd v1.2d, v1.2d, v3.2d
    stp q0, q1, [x0]

    ldp q0, q1, [x0, #32]
    ldp q2, q3, [x1, #32]
    fadd v0.2d, v0.2d, v2.2d
    fadd v1.2d, v1.2d, v3.2d
    stp q0, q1, [x0, #32]

    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_d_add_loop8

L_d_add_tail:
    and x2, x2, #7
    cbz x2, L_d_add_done

L_d_add_tail_loop:
    ldr d0, [x0]
    ldr d1, [x1], #8
    fadd d0, d0, d1
    str d0, [x0], #8
    subs x2, x2, #1
    b.ne L_d_add_tail_loop

L_d_add_done:
    ret

// ============================================================================
// _d_scalar_multiply
// Computes dst *= a for n fp64 elements.
// x0 = dst, d0 = a, x1 = n
// ============================================================================
_d_scalar_multiply:
    cbz x1, L_d_scalar_mul_done
    dup v24.2d, v0.d[0]

    lsr x2, x1, #3
    cbz x2, L_d_scalar_mul_tail

L_d_scalar_mul_loop8:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    fmul v0.2d, v0.2d, v24.2d
    fmul v1.2d, v1.2d, v24.2d
    fmul v2.2d, v2.2d, v24.2d
    fmul v3.2d, v3.2d, v24.2d
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    subs x2, x2, #1
    b.ne L_d_scalar_mul_loop8

L_d_scalar_mul_tail:
    and x1, x1, #7
    cbz x1, L_d_scalar_mul_done

L_d_scalar_mul_tail_loop:
    ldr d1, [x0]
    fmul d1, d1, d24
    str d1, [x0], #8
    subs x1, x1, #1
    b.ne L_d_scalar_mul_tail_loop

L_d_scalar_mul_done:
    ret

// ============================================================================
// _d_materialize_identity_th8
// Write TH=8 tiled identity matrix for fp64.
// x0 = f64* dst, x1 = u64 n
// Storage is ceil(n / 8) row tiles, each 8 x n elements.
// ============================================================================
_d_materialize_identity_th8:
    cbz x1, L_d_id_done

    movi v0.2d, #0
    mov x8, x0

    add x2, x1, #7
    lsr x2, x2, #3            // x2 = ceil(n / 8)
    mul x2, x2, x1            // x2 = number of 64-byte column chunks

    .p2align 4
    lsr x3, x2, #2            // 4 chunks = 256 bytes per main iteration
    cbz x3, L_d_id_zero_tail
L_d_id_zero_256:
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    stp q0, q0, [x0, #64]
    stp q0, q0, [x0, #96]
    stp q0, q0, [x0, #128]
    stp q0, q0, [x0, #160]
    stp q0, q0, [x0, #192]
    stp q0, q0, [x0, #224]
    add x0, x0, #256
    subs x3, x3, #1
    b.ne L_d_id_zero_256

L_d_id_zero_tail:
    and x2, x2, #3
    cbz x2, L_d_id_diag
L_d_id_zero_64:
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    add x0, x0, #64
    subs x2, x2, #1
    b.ne L_d_id_zero_64

L_d_id_diag:
    fmov d1, #1.0
    mov x0, x8
    mov x3, x1
    mov x4, #0                // row index within the current tile
    lsl x5, x1, #6
    add x5, x5, #8            // stride from row 7 to row 8 on the diagonal

L_d_id_diag_loop:
    str d1, [x0]
    subs x3, x3, #1
    b.eq L_d_id_done
    cmp x4, #7
    b.eq L_d_id_diag_next_tile
    add x0, x0, #72
    add x4, x4, #1
    b L_d_id_diag_loop

L_d_id_diag_next_tile:
    add x0, x0, x5
    mov x4, #0
    b L_d_id_diag_loop

L_d_id_done:
    ret

// ============================================================================
// _d_transpose_th8
// Transpose an nrows x ncols matrix in TH=8 tiled format (fp64).
// x0 = dst, x1 = src, x2 = nrows, x3 = ncols
// ============================================================================
_d_transpose_th8:
    mov x12, x0                    // dst base
    mov x13, x1                    // src base
    lsl x4, x3, #6                 // src tile-row stride in bytes (ncols * 64)
    lsl x5, x2, #6                 // dst tile-row stride in bytes (nrows * 64)
    lsr x6, x2, #3                 // n_tile_rows
    lsr x7, x3, #3                 // n_tile_cols

    mov x8, #0                     // bi
L_d_t_loop_bi:
    cmp x8, x6
    b.ge L_d_t_done

    mov x9, #0                     // bj
L_d_t_loop_bj:
    cmp x9, x7
    b.ge L_d_t_next_bi

    madd x10, x8, x4, x13
    add x10, x10, x9, lsl #9       // + bj * 512
    madd x11, x9, x5, x12
    add x11, x11, x8, lsl #9       // + bi * 512

    // Rows 0-1 -> dst columns 0-1
    ldr q0, [x10]
    ldr q1, [x10, #64]
    ldr q2, [x10, #128]
    ldr q3, [x10, #192]
    ldr q4, [x10, #256]
    ldr q5, [x10, #320]
    ldr q6, [x10, #384]
    ldr q7, [x10, #448]
    trn1 v16.2d, v0.2d, v1.2d
    trn2 v17.2d, v0.2d, v1.2d
    trn1 v18.2d, v2.2d, v3.2d
    trn2 v19.2d, v2.2d, v3.2d
    trn1 v20.2d, v4.2d, v5.2d
    trn2 v21.2d, v4.2d, v5.2d
    trn1 v22.2d, v6.2d, v7.2d
    trn2 v23.2d, v6.2d, v7.2d
    stp q16, q18, [x11]
    stp q20, q22, [x11, #32]
    stp q17, q19, [x11, #64]
    stp q21, q23, [x11, #96]

    // Rows 2-3 -> dst columns 2-3
    ldr q0, [x10, #16]
    ldr q1, [x10, #80]
    ldr q2, [x10, #144]
    ldr q3, [x10, #208]
    ldr q4, [x10, #272]
    ldr q5, [x10, #336]
    ldr q6, [x10, #400]
    ldr q7, [x10, #464]
    trn1 v16.2d, v0.2d, v1.2d
    trn2 v17.2d, v0.2d, v1.2d
    trn1 v18.2d, v2.2d, v3.2d
    trn2 v19.2d, v2.2d, v3.2d
    trn1 v20.2d, v4.2d, v5.2d
    trn2 v21.2d, v4.2d, v5.2d
    trn1 v22.2d, v6.2d, v7.2d
    trn2 v23.2d, v6.2d, v7.2d
    stp q16, q18, [x11, #128]
    stp q20, q22, [x11, #160]
    stp q17, q19, [x11, #192]
    stp q21, q23, [x11, #224]

    // Rows 4-5 -> dst columns 4-5
    ldr q0, [x10, #32]
    ldr q1, [x10, #96]
    ldr q2, [x10, #160]
    ldr q3, [x10, #224]
    ldr q4, [x10, #288]
    ldr q5, [x10, #352]
    ldr q6, [x10, #416]
    ldr q7, [x10, #480]
    trn1 v16.2d, v0.2d, v1.2d
    trn2 v17.2d, v0.2d, v1.2d
    trn1 v18.2d, v2.2d, v3.2d
    trn2 v19.2d, v2.2d, v3.2d
    trn1 v20.2d, v4.2d, v5.2d
    trn2 v21.2d, v4.2d, v5.2d
    trn1 v22.2d, v6.2d, v7.2d
    trn2 v23.2d, v6.2d, v7.2d
    stp q16, q18, [x11, #256]
    stp q20, q22, [x11, #288]
    stp q17, q19, [x11, #320]
    stp q21, q23, [x11, #352]

    // Rows 6-7 -> dst columns 6-7
    ldr q0, [x10, #48]
    ldr q1, [x10, #112]
    ldr q2, [x10, #176]
    ldr q3, [x10, #240]
    ldr q4, [x10, #304]
    ldr q5, [x10, #368]
    ldr q6, [x10, #432]
    ldr q7, [x10, #496]
    trn1 v16.2d, v0.2d, v1.2d
    trn2 v17.2d, v0.2d, v1.2d
    trn1 v18.2d, v2.2d, v3.2d
    trn2 v19.2d, v2.2d, v3.2d
    trn1 v20.2d, v4.2d, v5.2d
    trn2 v21.2d, v4.2d, v5.2d
    trn1 v22.2d, v6.2d, v7.2d
    trn2 v23.2d, v6.2d, v7.2d
    stp q16, q18, [x11, #384]
    stp q20, q22, [x11, #416]
    stp q17, q19, [x11, #448]
    stp q21, q23, [x11, #480]

    add x9, x9, #1
    b L_d_t_loop_bj

L_d_t_next_bi:
    add x8, x8, #1
    b L_d_t_loop_bi

L_d_t_done:
    // Full 8x8 tiles are complete.  Handle the final partial column tile
    // for every full source row tile.
    and x14, x3, #7                 // ncols % 8
    cbz x14, L_d_t_tail_rows

    lsl x15, x7, #3                 // first tail column
    mov x8, #0                      // bi

L_d_t_tail_col_bi:
    cmp x8, x6
    b.ge L_d_t_tail_rows

    madd x10, x8, x4, x13           // src tile-row base
    mov x9, x15                     // j = first tail column

L_d_t_tail_col_j:
    cmp x9, x3
    b.ge L_d_t_tail_col_next_bi

    lsr x14, x9, #3                 // dst tile row = j / 8
    and x16, x9, #7                 // dst row within tile
    madd x11, x14, x5, x12          // dst tile-row base
    add x11, x11, x8, lsl #9        // dst column bi*8
    add x11, x11, x16, lsl #3       // dst row offset
    add x14, x10, x9, lsl #6        // src column pointer

    ldr d0, [x14]
    str d0, [x11]
    ldr d0, [x14, #8]
    str d0, [x11, #64]
    ldr d0, [x14, #16]
    str d0, [x11, #128]
    ldr d0, [x14, #24]
    str d0, [x11, #192]
    ldr d0, [x14, #32]
    str d0, [x11, #256]
    ldr d0, [x14, #40]
    str d0, [x11, #320]
    ldr d0, [x14, #48]
    str d0, [x11, #384]
    ldr d0, [x14, #56]
    str d0, [x11, #448]

    add x9, x9, #1
    b L_d_t_tail_col_j

L_d_t_tail_col_next_bi:
    add x8, x8, #1
    b L_d_t_tail_col_bi

L_d_t_tail_rows:
    // Handle the final partial source row tile across all columns.
    and x17, x2, #7                 // nrows % 8
    cbz x17, L_d_t_all_done

    lsl x8, x6, #3                  // first tail row
    madd x10, x6, x4, x13           // src tail tile-row base
    mov x9, #0                      // j

L_d_t_tail_row_j:
    cmp x9, x3
    b.ge L_d_t_all_done

    lsr x14, x9, #3                 // dst tile row = j / 8
    and x16, x9, #7                 // dst row within tile
    madd x11, x14, x5, x12          // dst tile-row base
    add x11, x11, x8, lsl #6        // dst column = first tail row
    add x11, x11, x16, lsl #3       // dst row offset
    add x14, x10, x9, lsl #6        // src column pointer

    ldr d0, [x14]
    str d0, [x11]
    cmp x17, #1
    b.eq L_d_t_tail_row_next_j
    ldr d0, [x14, #8]
    str d0, [x11, #64]
    cmp x17, #2
    b.eq L_d_t_tail_row_next_j
    ldr d0, [x14, #16]
    str d0, [x11, #128]
    cmp x17, #3
    b.eq L_d_t_tail_row_next_j
    ldr d0, [x14, #24]
    str d0, [x11, #192]
    cmp x17, #4
    b.eq L_d_t_tail_row_next_j
    ldr d0, [x14, #32]
    str d0, [x11, #256]
    cmp x17, #5
    b.eq L_d_t_tail_row_next_j
    ldr d0, [x14, #40]
    str d0, [x11, #320]
    cmp x17, #6
    b.eq L_d_t_tail_row_next_j
    ldr d0, [x14, #48]
    str d0, [x11, #384]

L_d_t_tail_row_next_j:
    add x9, x9, #1
    b L_d_t_tail_row_j

L_d_t_all_done:
    ret

_d_transpose_dst_strided_th8:
    // x0 = dst, x1 = src, x2 = nrows, x3 = ncols, x4 = dst tile stride
    // dst tile stride is expressed in f64 elements.
    mov x12, x0                    // dst base
    mov x13, x1                    // src base
    lsl x5, x4, #3                 // dst tile-row stride in bytes
    lsl x4, x3, #6                 // src tile-row stride in bytes (ncols * 64)
    lsr x6, x2, #3                 // n_tile_rows
    lsr x7, x3, #3                 // n_tile_cols

    mov x8, #0                     // bi
L_d_ts_loop_bi:
    cmp x8, x6
    b.ge L_d_ts_done

    mov x9, #0                     // bj
L_d_ts_loop_bj:
    cmp x9, x7
    b.ge L_d_ts_next_bi

    madd x10, x8, x4, x13
    add x10, x10, x9, lsl #9       // + bj * 512
    madd x11, x9, x5, x12
    add x11, x11, x8, lsl #9       // + bi * 512

    // Rows 0-1 -> dst columns 0-1
    ldr q0, [x10]
    ldr q1, [x10, #64]
    ldr q2, [x10, #128]
    ldr q3, [x10, #192]
    ldr q4, [x10, #256]
    ldr q5, [x10, #320]
    ldr q6, [x10, #384]
    ldr q7, [x10, #448]
    trn1 v16.2d, v0.2d, v1.2d
    trn2 v17.2d, v0.2d, v1.2d
    trn1 v18.2d, v2.2d, v3.2d
    trn2 v19.2d, v2.2d, v3.2d
    trn1 v20.2d, v4.2d, v5.2d
    trn2 v21.2d, v4.2d, v5.2d
    trn1 v22.2d, v6.2d, v7.2d
    trn2 v23.2d, v6.2d, v7.2d
    stp q16, q18, [x11]
    stp q20, q22, [x11, #32]
    stp q17, q19, [x11, #64]
    stp q21, q23, [x11, #96]

    // Rows 2-3 -> dst columns 2-3
    ldr q0, [x10, #16]
    ldr q1, [x10, #80]
    ldr q2, [x10, #144]
    ldr q3, [x10, #208]
    ldr q4, [x10, #272]
    ldr q5, [x10, #336]
    ldr q6, [x10, #400]
    ldr q7, [x10, #464]
    trn1 v16.2d, v0.2d, v1.2d
    trn2 v17.2d, v0.2d, v1.2d
    trn1 v18.2d, v2.2d, v3.2d
    trn2 v19.2d, v2.2d, v3.2d
    trn1 v20.2d, v4.2d, v5.2d
    trn2 v21.2d, v4.2d, v5.2d
    trn1 v22.2d, v6.2d, v7.2d
    trn2 v23.2d, v6.2d, v7.2d
    stp q16, q18, [x11, #128]
    stp q20, q22, [x11, #160]
    stp q17, q19, [x11, #192]
    stp q21, q23, [x11, #224]

    // Rows 4-5 -> dst columns 4-5
    ldr q0, [x10, #32]
    ldr q1, [x10, #96]
    ldr q2, [x10, #160]
    ldr q3, [x10, #224]
    ldr q4, [x10, #288]
    ldr q5, [x10, #352]
    ldr q6, [x10, #416]
    ldr q7, [x10, #480]
    trn1 v16.2d, v0.2d, v1.2d
    trn2 v17.2d, v0.2d, v1.2d
    trn1 v18.2d, v2.2d, v3.2d
    trn2 v19.2d, v2.2d, v3.2d
    trn1 v20.2d, v4.2d, v5.2d
    trn2 v21.2d, v4.2d, v5.2d
    trn1 v22.2d, v6.2d, v7.2d
    trn2 v23.2d, v6.2d, v7.2d
    stp q16, q18, [x11, #256]
    stp q20, q22, [x11, #288]
    stp q17, q19, [x11, #320]
    stp q21, q23, [x11, #352]

    // Rows 6-7 -> dst columns 6-7
    ldr q0, [x10, #48]
    ldr q1, [x10, #112]
    ldr q2, [x10, #176]
    ldr q3, [x10, #240]
    ldr q4, [x10, #304]
    ldr q5, [x10, #368]
    ldr q6, [x10, #432]
    ldr q7, [x10, #496]
    trn1 v16.2d, v0.2d, v1.2d
    trn2 v17.2d, v0.2d, v1.2d
    trn1 v18.2d, v2.2d, v3.2d
    trn2 v19.2d, v2.2d, v3.2d
    trn1 v20.2d, v4.2d, v5.2d
    trn2 v21.2d, v4.2d, v5.2d
    trn1 v22.2d, v6.2d, v7.2d
    trn2 v23.2d, v6.2d, v7.2d
    stp q16, q18, [x11, #384]
    stp q20, q22, [x11, #416]
    stp q17, q19, [x11, #448]
    stp q21, q23, [x11, #480]

    add x9, x9, #1
    b L_d_ts_loop_bj

L_d_ts_next_bi:
    add x8, x8, #1
    b L_d_ts_loop_bi

L_d_ts_done:
    // Full 8x8 tiles are complete. Handle the final partial column tile
    // for every full source row tile.
    and x14, x3, #7                 // ncols % 8
    cbz x14, L_d_ts_tail_rows

    lsl x15, x7, #3                 // first tail column
    mov x8, #0                      // bi

L_d_ts_tail_col_bi:
    cmp x8, x6
    b.ge L_d_ts_tail_rows

    madd x10, x8, x4, x13           // src tile-row base
    mov x9, x15                     // j = first tail column

L_d_ts_tail_col_j:
    cmp x9, x3
    b.ge L_d_ts_tail_col_next_bi

    lsr x14, x9, #3                 // dst tile row = j / 8
    and x16, x9, #7                 // dst row within tile
    madd x11, x14, x5, x12          // dst tile-row base
    add x11, x11, x8, lsl #9        // dst column bi*8
    add x11, x11, x16, lsl #3       // dst row offset
    add x14, x10, x9, lsl #6        // src column pointer

    ldr d0, [x14]
    str d0, [x11]
    ldr d0, [x14, #8]
    str d0, [x11, #64]
    ldr d0, [x14, #16]
    str d0, [x11, #128]
    ldr d0, [x14, #24]
    str d0, [x11, #192]
    ldr d0, [x14, #32]
    str d0, [x11, #256]
    ldr d0, [x14, #40]
    str d0, [x11, #320]
    ldr d0, [x14, #48]
    str d0, [x11, #384]
    ldr d0, [x14, #56]
    str d0, [x11, #448]

    add x9, x9, #1
    b L_d_ts_tail_col_j

L_d_ts_tail_col_next_bi:
    add x8, x8, #1
    b L_d_ts_tail_col_bi

L_d_ts_tail_rows:
    // Handle the final partial source row tile across all columns.
    and x17, x2, #7                 // nrows % 8
    cbz x17, L_d_ts_all_done

    lsl x8, x6, #3                  // first tail row
    madd x10, x6, x4, x13           // src tail tile-row base
    mov x9, #0                      // j

L_d_ts_tail_row_j:
    cmp x9, x3
    b.ge L_d_ts_all_done

    lsr x14, x9, #3                 // dst tile row = j / 8
    and x16, x9, #7                 // dst row within tile
    madd x11, x14, x5, x12          // dst tile-row base
    add x11, x11, x8, lsl #6        // dst column = first tail row
    add x11, x11, x16, lsl #3       // dst row offset
    add x14, x10, x9, lsl #6        // src column pointer

    ldr d0, [x14]
    str d0, [x11]
    cmp x17, #1
    b.eq L_d_ts_tail_row_next_j
    ldr d0, [x14, #8]
    str d0, [x11, #64]
    cmp x17, #2
    b.eq L_d_ts_tail_row_next_j
    ldr d0, [x14, #16]
    str d0, [x11, #128]
    cmp x17, #3
    b.eq L_d_ts_tail_row_next_j
    ldr d0, [x14, #24]
    str d0, [x11, #192]
    cmp x17, #4
    b.eq L_d_ts_tail_row_next_j
    ldr d0, [x14, #32]
    str d0, [x11, #256]
    cmp x17, #5
    b.eq L_d_ts_tail_row_next_j
    ldr d0, [x14, #40]
    str d0, [x11, #320]
    cmp x17, #6
    b.eq L_d_ts_tail_row_next_j
    ldr d0, [x14, #48]
    str d0, [x11, #384]

L_d_ts_tail_row_next_j:
    add x9, x9, #1
    b L_d_ts_tail_row_j

L_d_ts_all_done:

    ret

// ============================================================================
// _d_patch_chol_diag_th8
// Invert diagonal entries in-place for TH=8 tiled fp64 lower factors.
// x0 = dst, x1 = n
// ============================================================================
_d_patch_chol_diag_th8:
    cbz x1, L_d_patch_done

    and x4, x1, #7            // tail rows in final partial tile
    lsr x2, x1, #3            // nblocks = n/8

    lsl x3, x1, #6            // n * 64
    add x3, x3, #512          // diagonal-block stride in bytes
    fmov d31, #1.0

    cbz x2, L_d_patch_tail

L_d_patch_block:
    ldr d0, [x0]
    fdiv d0, d31, d0
    str d0, [x0]

    ldr d0, [x0, #72]
    fdiv d0, d31, d0
    str d0, [x0, #72]

    ldr d0, [x0, #144]
    fdiv d0, d31, d0
    str d0, [x0, #144]

    ldr d0, [x0, #216]
    fdiv d0, d31, d0
    str d0, [x0, #216]

    ldr d0, [x0, #288]
    fdiv d0, d31, d0
    str d0, [x0, #288]

    ldr d0, [x0, #360]
    fdiv d0, d31, d0
    str d0, [x0, #360]

    ldr d0, [x0, #432]
    fdiv d0, d31, d0
    str d0, [x0, #432]

    ldr d0, [x0, #504]
    fdiv d0, d31, d0
    str d0, [x0, #504]

    add x0, x0, x3
    subs x2, x2, #1
    b.ne L_d_patch_block

L_d_patch_tail:
    cbz x4, L_d_patch_done

    ldr d0, [x0]
    fdiv d0, d31, d0
    str d0, [x0]
    cmp x4, #1
    b.eq L_d_patch_done

    ldr d0, [x0, #72]
    fdiv d0, d31, d0
    str d0, [x0, #72]
    cmp x4, #2
    b.eq L_d_patch_done

    ldr d0, [x0, #144]
    fdiv d0, d31, d0
    str d0, [x0, #144]
    cmp x4, #3
    b.eq L_d_patch_done

    ldr d0, [x0, #216]
    fdiv d0, d31, d0
    str d0, [x0, #216]
    cmp x4, #4
    b.eq L_d_patch_done

    ldr d0, [x0, #288]
    fdiv d0, d31, d0
    str d0, [x0, #288]
    cmp x4, #5
    b.eq L_d_patch_done

    ldr d0, [x0, #360]
    fdiv d0, d31, d0
    str d0, [x0, #360]
    cmp x4, #6
    b.eq L_d_patch_done

    ldr d0, [x0, #432]
    fdiv d0, d31, d0
    str d0, [x0, #432]

L_d_patch_done:
    ret
