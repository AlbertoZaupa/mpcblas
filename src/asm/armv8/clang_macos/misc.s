.text
    .globl _materialize_identity_th16
    .globl _materialize_identity_th8
    .globl _zero_64
    .globl _axpy_32
    .globl _add_32
    .globl _transpose_th16
    .globl _memreadwrite_th16
    .globl _memcpy_32
    .globl _memcpy_64
    .globl _scalar_multiply_64
    .p2align 2

// ============================================================================
// _memcpy_32
// Copies an array of floats at a destination address. It assumes that the array
// in question contains a number of elements that is a multiple of 32.
// ============================================================================
_memcpy_32:
    // x0 = dst
    // x1 = src
    // x2 = n

    // Compute end pointer
    lsl x2, x2, #2
    add x2, x0, x2

L_memcpy_32_loop:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldp q4, q5, [x1, #64]
    ldp q6, q7, [x1, #96]
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]

    // Loop epilogue
    add x0, x0, #128
    add x1, x1, #128
    cmp x0, x2
    b.ne L_memcpy_32_loop

    ret

// ============================================================================
// _memcpy_64
// Copies an array of floats at a destination address. It assumes that the array
// in question contains a number of elements that is a multiple of 64.
// ============================================================================
_memcpy_64:
    // x0 = dst
    // x1 = src
    // x2 = n
    
    // Compute end pointer
    lsl x2, x2, #2
    add x2, x0, x2

L_memcpy_64_loop:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldp q4, q5, [x1, #64]
    ldp q6, q7, [x1, #96]
    ldp q16, q17, [x1, #128]
    ldp q18, q19, [x1, #160]
    ldp q20, q21, [x1, #192]
    ldp q22, q23, [x1, #224]
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q16, q17, [x0, #128]
    stp q18, q19, [x0, #160]
    stp q20, q21, [x0, #192]
    stp q22, q23, [x0, #224]

    // Loop epilogue
    add x0, x0, #256
    add x1, x1, #256
    cmp x0, x2
    b.ne L_memcpy_64_loop

    ret
// ============================================================================
// _zero_64
// Zeroes out n f32 elements at dst.  n must be a multiple of 64.
// x0 = f32* dst, x1 = u64 n
// ============================================================================
_zero_64:
    // Compute end pointer
    lsl x1, x1, #2           // n * 4 = byte count
    add x1, x0, x1           // x1 = end pointer

    movi v0.4s, #0

    .p2align 4
L_zero_loop:
    // 256 bytes per iteration (64 floats * 4 bytes)
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    stp q0, q0, [x0, #64]
    stp q0, q0, [x0, #96]
    stp q0, q0, [x0, #128]
    stp q0, q0, [x0, #160]
    stp q0, q0, [x0, #192]
    stp q0, q0, [x0, #224]

    add x0, x0, #256
    cmp x0, x1
    b.lt L_zero_loop

    ret


// ============================================================================
// _axpy_32
// Computes y = a * x + b * y
// x0 = f32* x, x1 = f32* y, s0 = a, s1 = b, x2 = u64 n (multiple of 32)
// ============================================================================
    .p2align 2
_axpy_32:
    // end pointer for x
    lsl x2, x2, #2
    add x2, x0, x2

    dup v30.4s, v0.s[0]            // a
    dup v31.4s, v1.s[0]            // b

    .p2align 4
L_axpy_32_loop:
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

    ldp q0, q1, [x0, #64]
    ldp q2, q3, [x0, #96]
    ldp q4, q5, [x1, #64]
    ldp q6, q7, [x1, #96]
    fmul v0.4s, v0.4s, v30.4s
    fmul v1.4s, v1.4s, v30.4s
    fmla v0.4s, v4.4s, v31.4s
    fmla v1.4s, v5.4s, v31.4s
    fmul v2.4s, v2.4s, v30.4s
    fmul v3.4s, v3.4s, v30.4s
    fmla v2.4s, v6.4s, v31.4s
    fmla v3.4s, v7.4s, v31.4s
    stp q0, q1, [x1, #64]
    stp q2, q3, [x1, #96]

    add x0, x0, #128
    add x1, x1, #128
    cmp x0, x2
    b.ne L_axpy_32_loop

    ret


// ============================================================================
// _add_32
// Computes x = x + y
// x0 = f32* x, x1 = f32* y, x2 = u64 n (multiple of 32)
// ============================================================================
    .p2align 2
_add_32:
    // end pointer for x
    lsl x2, x2, #2
    add x2, x0, x2

    .p2align 4
L_add_32_loop:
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

    ldp q0, q1, [x0, #64]
    ldp q2, q3, [x1, #64]
    fadd v0.4s, v0.4s, v2.4s
    fadd v1.4s, v1.4s, v3.4s
    stp q0, q1, [x0, #64]

    ldp q0, q1, [x0, #96]
    ldp q2, q3, [x1, #96]
    fadd v0.4s, v0.4s, v2.4s
    fadd v1.4s, v1.4s, v3.4s
    stp q0, q1, [x0, #96]

    add x0, x0, #128
    add x1, x1, #128
    cmp x0, x2
    b.ne L_add_32_loop

    ret


// ============================================================================
// _materialize_identity_th16
// Write TH=16 tiled identity matrix.
// x0 = f32* dst, x1 = u64 n (must be multiple of 16)
// Block size = 16x16 = 1024 bytes
// ============================================================================
    .p2align 2
_materialize_identity_th16:
    // Zero register
    movi v0.4s, #0

    // Write first 16x16 identity block (1024 bytes of zeros + diagonal 1.0f)
    // Zero out 1024 bytes = 64 q-regs worth, but we use 32 stp pairs
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    stp q0, q0, [x0, #64]
    stp q0, q0, [x0, #96]
    stp q0, q0, [x0, #128]
    stp q0, q0, [x0, #160]
    stp q0, q0, [x0, #192]
    stp q0, q0, [x0, #224]
    stp q0, q0, [x0, #256]
    stp q0, q0, [x0, #288]
    stp q0, q0, [x0, #320]
    stp q0, q0, [x0, #352]
    stp q0, q0, [x0, #384]
    stp q0, q0, [x0, #416]
    stp q0, q0, [x0, #448]
    stp q0, q0, [x0, #480]
    stp q0, q0, [x0, #512]
    stp q0, q0, [x0, #544]
    stp q0, q0, [x0, #576]
    stp q0, q0, [x0, #608]
    stp q0, q0, [x0, #640]
    stp q0, q0, [x0, #672]
    stp q0, q0, [x0, #704]
    stp q0, q0, [x0, #736]
    stp q0, q0, [x0, #768]
    stp q0, q0, [x0, #800]
    stp q0, q0, [x0, #832]
    stp q0, q0, [x0, #864]
    stp q0, q0, [x0, #896]
    stp q0, q0, [x0, #928]
    stp q0, q0, [x0, #960]
    stp q0, q0, [x0, #992]

    // Store 1.0f on the diagonal
    // Element (i,i) is at byte offset i*(TH*4 + 4) = i*68
    mov w2, #0x3f800000       // IEEE-754 1.0f
    str w2, [x0]              // (0,0)
    str w2, [x0, #68]         // (1,1)
    str w2, [x0, #136]        // (2,2)
    str w2, [x0, #204]        // (3,3)
    str w2, [x0, #272]        // (4,4)
    str w2, [x0, #340]        // (5,5)
    str w2, [x0, #408]        // (6,6)
    str w2, [x0, #476]        // (7,7)
    str w2, [x0, #544]        // (8,8)
    str w2, [x0, #612]        // (9,9)
    str w2, [x0, #680]        // (10,10)
    str w2, [x0, #748]        // (11,11)
    str w2, [x0, #816]        // (12,12)
    str w2, [x0, #884]        // (13,13)
    str w2, [x0, #952]        // (14,14)
    str w2, [x0, #1020]       // (15,15)

    // Save reference pointer & advance dst
    mov x8, x0                // x8 = pointer to reference identity block
    add x0, x0, #1024         // advance past first block

    // Compute loop bounds
    lsr x9, x1, #4            // x9 = n/16 (blocks per tile row)

    sub x10, x9, #1           // x10 = n/16 - 1 (outer loop count)
    cbz x10, L_done_th16      // if n == 16, done

    .p2align 4
L_outer_th16:
    // Write n/16 zero blocks (inner loop)
    mov x3, x9                // inner loop counter

    .p2align 4
L_zero_block_th16:
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    stp q0, q0, [x0, #64]
    stp q0, q0, [x0, #96]
    stp q0, q0, [x0, #128]
    stp q0, q0, [x0, #160]
    stp q0, q0, [x0, #192]
    stp q0, q0, [x0, #224]
    stp q0, q0, [x0, #256]
    stp q0, q0, [x0, #288]
    stp q0, q0, [x0, #320]
    stp q0, q0, [x0, #352]
    stp q0, q0, [x0, #384]
    stp q0, q0, [x0, #416]
    stp q0, q0, [x0, #448]
    stp q0, q0, [x0, #480]
    stp q0, q0, [x0, #512]
    stp q0, q0, [x0, #544]
    stp q0, q0, [x0, #576]
    stp q0, q0, [x0, #608]
    stp q0, q0, [x0, #640]
    stp q0, q0, [x0, #672]
    stp q0, q0, [x0, #704]
    stp q0, q0, [x0, #736]
    stp q0, q0, [x0, #768]
    stp q0, q0, [x0, #800]
    stp q0, q0, [x0, #832]
    stp q0, q0, [x0, #864]
    stp q0, q0, [x0, #896]
    stp q0, q0, [x0, #928]
    stp q0, q0, [x0, #960]
    stp q0, q0, [x0, #992]
    add x0, x0, #1024
    sub x3, x3, #1
    cbnz x3, L_zero_block_th16

    // Copy reference identity block (1024 bytes)
    // Use 8 q-regs at a time, 4 rounds
    // Round 1: bytes 0-255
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

    // Round 2: bytes 256-511
    ldp q1, q2, [x8, #256]
    ldp q3, q4, [x8, #288]
    ldp q5, q6, [x8, #320]
    ldp q7, q16, [x8, #352]
    ldp q17, q18, [x8, #384]
    ldp q19, q20, [x8, #416]
    ldp q21, q22, [x8, #448]
    ldp q23, q24, [x8, #480]
    stp q1, q2, [x0, #256]
    stp q3, q4, [x0, #288]
    stp q5, q6, [x0, #320]
    stp q7, q16, [x0, #352]
    stp q17, q18, [x0, #384]
    stp q19, q20, [x0, #416]
    stp q21, q22, [x0, #448]
    stp q23, q24, [x0, #480]

    // Round 3: bytes 512-767
    ldp q1, q2, [x8, #512]
    ldp q3, q4, [x8, #544]
    ldp q5, q6, [x8, #576]
    ldp q7, q16, [x8, #608]
    ldp q17, q18, [x8, #640]
    ldp q19, q20, [x8, #672]
    ldp q21, q22, [x8, #704]
    ldp q23, q24, [x8, #736]
    stp q1, q2, [x0, #512]
    stp q3, q4, [x0, #544]
    stp q5, q6, [x0, #576]
    stp q7, q16, [x0, #608]
    stp q17, q18, [x0, #640]
    stp q19, q20, [x0, #672]
    stp q21, q22, [x0, #704]
    stp q23, q24, [x0, #736]

    // Round 4: bytes 768-1023
    ldp q1, q2, [x8, #768]
    ldp q3, q4, [x8, #800]
    ldp q5, q6, [x8, #832]
    ldp q7, q16, [x8, #864]
    ldp q17, q18, [x8, #896]
    ldp q19, q20, [x8, #928]
    ldp q21, q22, [x8, #960]
    ldp q23, q24, [x8, #992]
    stp q1, q2, [x0, #768]
    stp q3, q4, [x0, #800]
    stp q5, q6, [x0, #832]
    stp q7, q16, [x0, #864]
    stp q17, q18, [x0, #896]
    stp q19, q20, [x0, #928]
    stp q21, q22, [x0, #960]
    stp q23, q24, [x0, #992]

    add x0, x0, #1024

    sub x10, x10, #1
    cbnz x10, L_outer_th16

L_done_th16:
    ret


// ============================================================================
// _materialize_identity_th8
// Write TH=8 tiled identity matrix.
// x0 = f32* dst, x1 = u64 n (must be multiple of 8)
// Block size = 8x8 = 256 bytes
// ============================================================================
    .p2align 2
_materialize_identity_th8:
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
L_zero_block_th8:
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
    cbnz x3, L_zero_block_th8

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
// _transpose_th16
//
// Transpose an nrows x ncols matrix stored in TH=16 tiled format.
// The result is ncols x nrows, also in TH=16 tiled format.
//
// x0 = f32* dst
// x1 = f32* src
// x2 = u64 nrows (multiple of 16)
// x3 = u64 ncols (multiple of 16)
// ============================================================================
    .p2align 2
_transpose_th16:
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
    ret

// ====================================================
// void scalar_multiply_64(f32* dst, f32 a, u64 n)
// computes dst *= a. It assumes that n is a multiple of 64.
// ====================================================
_scalar_multiply_64:
    // x0 = dst
    // s0 = a
    // x1 = n

    // Compute end of dst memory
    lsl x1, x1, #2
    add x1, x0, x1
    fmov s24, s0

    // Start looping
.L_scalar_multiply_64:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q16, q17, [x0, #128]
    ldp q18, q19, [x0, #160]
    ldp q20, q21, [x0, #192]
    ldp q22, q23, [x0, #224]

    fmul v0.4s, v0.4s, v24.s[0]
    fmul v1.4s, v1.4s, v24.s[0]
    fmul v2.4s, v2.4s, v24.s[0]
    fmul v3.4s, v3.4s, v24.s[0]
    fmul v4.4s, v4.4s, v24.s[0]
    fmul v5.4s, v5.4s, v24.s[0]
    fmul v6.4s, v6.4s, v24.s[0]
    fmul v7.4s, v7.4s, v24.s[0]
    fmul v16.4s, v16.4s, v24.s[0]
    fmul v17.4s, v17.4s, v24.s[0]
    fmul v18.4s, v18.4s, v24.s[0]
    fmul v19.4s, v19.4s, v24.s[0]
    fmul v20.4s, v20.4s, v24.s[0]
    fmul v21.4s, v21.4s, v24.s[0]
    fmul v22.4s, v22.4s, v24.s[0]
    fmul v23.4s, v23.4s, v24.s[0]

    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q16, q17, [x0, #128]
    stp q18, q19, [x0, #160]
    stp q20, q21, [x0, #192]
    stp q22, q23, [x0, #224]

    // Loop epilogue
    add x0, x0, #256
    cmp x0, x1
    b.ne .L_scalar_multiply_64

    ret